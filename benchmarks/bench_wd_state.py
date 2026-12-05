"""Time local WD detection and recovery from a complete SQLite checkpoint.

Run from the checkout with /mnt/AIGC/apps/image-triage/.venv/bin/python -B
benchmarks/bench_wd_state.py --assets 2 --repeats 2. Increase --assets to add
deterministic stills to the Round 7 fixture. The JSON report goes to stdout.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import sys
import tempfile
from unittest.mock import patch

from bench_common import time_call
from bench_wd import MODEL_SHA256, ROOT, SNAPSHOT, THREADS, check_cpu, cpu_environment, make_samples, runtime_versions, sha256


PHASES = ("stateless", "initial_checkpoint", "full_replay")


def prepare_fixture(images: Path, assets: int) -> None:
    from PIL import Image

    make_samples(images)  # Two unique stills, one with a second source path.
    for index in range(2, assets):
        pixels = hashlib.shake_256(f"vqx-wd-state/{index}".encode("ascii")).digest(32 * 24 * 3)
        Image.frombytes("RGB", (32, 24), pixels).save(images / f"extra-{index:06d}.png")


@contextmanager
def count_ort_calls(session_type):
    # Wrap the real methods without retaining model buffers or inference feeds.
    counts = {"session_inits": 0, "inference_runs": 0}
    original_init, original_run = session_type.__init__, session_type.run

    def initialize(session, path_or_bytes, sess_options=None, providers=None, *args, **kwargs):
        counts["session_inits"] += 1
        if providers != ["CPUExecutionProvider"]:
            raise ValueError(f"expected an explicit CPU-only provider list, got {providers}")
        original_init(session, path_or_bytes, sess_options, providers, *args, **kwargs)
        check_cpu(session)

    def run(session, *args, **kwargs):
        counts["inference_runs"] += 1
        return original_run(session, *args, **kwargs)

    with patch.object(session_type, "__init__", initialize), patch.object(session_type, "run", run):
        yield counts


def benchmark(folder: Path, model_dir: Path, assets: int, repeats: int) -> dict:
    versions = runtime_versions()
    import onnxruntime as ort
    from vqx import engine, state, wd

    round_7 = json.loads(Path(__file__).with_name("round-07-wd.json").read_bytes())
    if versions != round_7["versions"]:
        raise ValueError(f"expected the Round 7 runtime {round_7['versions']}, got {versions}")
    if {name: sha256(model_dir / name) for name in MODEL_SHA256} != MODEL_SHA256:
        raise ValueError(f"model files in {model_dir} differ from the pinned Round 7 snapshot")
    code_hashes = {module.__name__: sha256(Path(module.__file__)) for module in (engine, state, wd)}
    images, manifest = folder / "images", folder / "manifest.jsonl"
    prepare_fixture(images, assets)
    scanned = engine.scan(images, manifest)
    if scanned != (assets, assets + 1):
        raise ValueError(f"expected {assets} unique stills and one duplicate source, got {scanned}")

    output = folder / "observations.jsonl"
    reference = None
    samples = []
    durations = {phase: [] for phase in PHASES}
    for index in range(repeats):
        # Each replay consumes its own pair's initial checkpoint. Alternate which
        # side of the checkpoint/replay pair gets the stateless measurement.
        database = folder / f"state-{index}.sqlite"
        order = PHASES if index % 2 == 0 else ("initial_checkpoint", "full_replay", "stateless")
        sample = []
        for phase in order:
            checkpoint = None if phase == "stateless" else database
            with count_ort_calls(ort.InferenceSession) as calls:
                counts, elapsed = time_call(engine.detect_wd, manifest, output, model_dir=model_dir, state=checkpoint)
            if counts != (assets, 0):
                raise ValueError(f"{phase} returned {counts}, expected {(assets, 0)}")
            expected_calls = (0, 0) if phase == "full_replay" else (1, assets)
            if (calls["session_inits"], calls["inference_runs"]) != expected_calls:
                raise ValueError(f"{phase} made unexpected ORT calls: {calls}, expected {expected_calls}")
            content = output.read_bytes()
            if reference is None:
                reference = content  # First sample starts with a real stateless detection.
            elif content != reference:
                raise ValueError(f"sample {index + 1} {phase} differs from the saved stateless JSONL bytes")
            output.unlink()  # Each call must publish the complete file to an absent destination.
            sample.append({"phase": phase, "wall_ns": elapsed, **calls})
            durations[phase].append(elapsed)
        samples.append(sample)

    with count_ort_calls(ort.InferenceSession) as status_calls:
        missing = engine.batch_status(manifest, folder / "missing.sqlite", model_dir=model_dir)
        full = engine.batch_status(manifest, database, model_dir=model_dir)
    if (full["detector"], full["total"], full["ok"], full["pending"], full["status"]) != (
        "wd-tags", assets, assets, 0, "complete",
    ) or missing != {**full, "ok": 0, "pending": assets, "status": "pending"}:
        raise ValueError(f"unexpected checkpoint status: {missing=}, {full=}")
    if any(status_calls.values()):
        raise ValueError(f"status made unexpected ORT calls: {status_calls}")
    return {
        "runtime": {"executable": sys.executable, **versions, "sqlite": sqlite3.sqlite_version,
                    "provider": "CPUExecutionProvider", "execution_mode": "ORT_SEQUENTIAL",
                    "intra_op_threads": THREADS, "inter_op_threads": THREADS},
        "model_dir": str(model_dir), "model_sha256": MODEL_SHA256,
        "model_bytes": (model_dir / "model.onnx").stat().st_size, "source_sha256": code_hashes,
        "scope": "Single process, fresh database per sample, alternating stateless first/last. "
                 "Wall time covers the full detect_wd call, including model/vocabulary hashing on replay, "
                 "JSONL publication, and ORT call counters and provider checks. Imports, fixture scan, "
                 "pin verification, output removal/comparison and status are outside the timer. "
                 "Pin verification reads the model before timing. OS file cache is uncontrolled. "
                 "No inference warmup or timing subtraction.",
        "scratch_parent": str(folder.parent), "assets": assets, "sources": scanned[1], "repeats": repeats,
        "manifest_sha256": sha256(manifest), "observations_sha256": hashlib.sha256(reference).hexdigest(),
        "byte_equal_after_output_removal": True, "checkpoint_status": full,
        "samples": samples, "p50_ms": {phase: round(median(times) / 1e6, 3) for phase, times in durations.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=SNAPSHOT, help="local directory with the pinned ONNX and CSV")
    parser.add_argument("--assets", type=int, default=2, help="unique stills, including the two Round 7 fixtures")
    parser.add_argument("--repeats", type=int, default=2, help="number of measured three-call samples")
    args = parser.parse_args()
    if args.assets < 2 or args.repeats < 1:
        parser.error("--assets must be at least 2 and --repeats must be positive")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update(cpu_environment())
    cpus = sorted(os.sched_getaffinity(0))[:THREADS]
    if len(cpus) != THREADS:
        parser.error(f"the benchmark needs {THREADS} available logical CPUs")
    os.sched_setaffinity(0, cpus)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with tempfile.TemporaryDirectory(prefix="vqx-wd-state-") as temporary:
        report = benchmark(Path(temporary), args.model_dir.resolve(strict=True), args.assets, args.repeats)
    print(json.dumps({"started_utc": started, "cpu_affinity": cpus, **report}))


if __name__ == "__main__":
    main()
