r"""Time WD detection and full checkpoint replay with the Round 8 local model.

Two-asset smoke from the checkout:
  /mnt/AIGC/apps/image-triage/.venv/bin/python -B benchmarks/bench_wd_pin.py \
      --assets 2 --repeats 1 --stateless-repeats 1 --cli-repeats 1

Use --repeats 30 for hot API pairs. --cli-repeats adds fresh interpreter pairs.
The report on stdout includes every measured wall time in execution order.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import subprocess
import sys
import tempfile

from bench_common import p95_ms, time_call
from bench_wd import MODEL_SHA256, ROOT, SNAPSHOT, THREADS, cpu_environment, runtime_versions, sha256
from bench_wd_state import count_ort_calls, prepare_fixture


PIN = MODEL_SHA256["model.onnx"]
DETECT_PAIR = ("unpinned_full", "pinned_full")
STATUS_PAIR = ("unpinned_status", "pinned_status")


def count_file_opens(model_dir: Path) -> dict[str, int]:
    # The detector receives absolute paths. Observe Python opens at either the
    # snapshot names or their symlink targets, including pathlib and os.open.
    counts = {"model_opens": 0, "vocab_opens": 0}
    watched = {}
    for name, field in (("model.onnx", "model_opens"), ("selected_tags.csv", "vocab_opens")):
        path = model_dir / name
        for candidate in (path, path.resolve(strict=True)):
            watched[str(candidate)] = watched[os.fsencode(candidate)] = field

    def audit(event, args):
        if event == "open" and (field := watched.get(args[0])) is not None:
            counts[field] += 1

    sys.addaudithook(audit)
    return counts


def schedule(repeats: int, stateless_repeats: int):
    # Keep selector pairs adjacent, alternate their direction, and rotate which
    # operation runs first. Spread the expensive stateless calls across rounds.
    stateless_rounds = {(2 * i + 1) * repeats // (2 * stateless_repeats): i
                        for i in range(stateless_repeats)}
    for index in range(repeats):
        groups = (DETECT_PAIR, STATUS_PAIR) if index % 4 < 2 else (STATUS_PAIR, DETECT_PAIR)
        phases = [phase for pair in groups for phase in (pair[::-1] if index % 2 else pair)]
        if index in stateless_rounds:
            position = 0 if stateless_rounds[index] % 2 == 0 else len(phases)
            phases.insert(position, "stateless")
        for phase in phases:
            yield index + 1, phase


def summarize(samples: list[dict]) -> dict:
    times = {}
    for row in samples:
        times.setdefault(row["phase"], []).append(row["wall_ns"])
    p50 = {phase: median(values) for phase, values in times.items()}
    ratios = {}
    for unpinned, pinned in (DETECT_PAIR, STATUS_PAIR):
        ratios[f"{unpinned}_over_{pinned}"] = {
            "ratio_of_p50": p50[unpinned] / p50[pinned],
            "median_within_pair_ratio": median(a / b for a, b in zip(times[unpinned], times[pinned], strict=True)),
        }
    if "stateless" in times:
        for phase in DETECT_PAIR:
            ratios[f"stateless_over_{phase}"] = {"ratio_of_p50": p50["stateless"] / p50[phase]}
    return {
        "phases": {phase: {"n": len(ns), "p50_ms": p50[phase] / 1e6,
                           "p95_ms": p95_ms(ns)}
                   for phase, ns in times.items()},
        "speedup": ratios,
    }


def benchmark(folder: Path, model_dir: Path, assets: int, repeats: int, stateless_repeats: int,
              cli_repeats: int, round8: dict) -> dict:
    code = [ROOT / "src" / "vqx" / f"{name}.py" for name in ("engine", "wd", "state", "cli", "__main__")]
    code += [Path(__file__).with_name(name) for name in ("bench_wd.py", "bench_wd_state.py", "bench_wd_pin.py")]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in code}

    versions = runtime_versions()
    import onnxruntime as ort
    from vqx import engine

    runtime = {"executable": sys.executable, **versions, "sqlite": sqlite3.sqlite_version,
               "provider": "CPUExecutionProvider", "execution_mode": "ORT_SEQUENTIAL",
               "intra_op_threads": THREADS, "inter_op_threads": THREADS}
    if runtime != round8["runtime"]:
        raise ValueError(f"expected the Round 8 runtime {round8['runtime']}, got {runtime}")
    digests = {name: sha256(model_dir / name) for name in MODEL_SHA256}
    if digests != MODEL_SHA256 or digests != round8["model_sha256"]:
        raise ValueError(f"model files in {model_dir} differ from the pinned Round 8 model")

    images, manifest = folder / "images", folder / "manifest.jsonl"
    database, output = folder / "state.sqlite", folder / "observations.jsonl"
    prepare_fixture(images, assets)
    if engine.scan(images, manifest) != (assets, assets + 1):
        raise ValueError("fixture scan must find every unique asset and one duplicate source")
    opens = count_file_opens(model_dir)

    def run_api(phase):
        kwargs = {"model_dir": model_dir}
        if phase.startswith("pinned_"):
            kwargs["weights_sha256"] = PIN
        if phase in STATUS_PAIR:
            function, args = engine.batch_status, (manifest, database)
        else:
            function, args = engine.detect_wd, (manifest, output)
            if phase != "stateless":
                kwargs["state"] = database
        before = opens.copy()
        with count_ort_calls(ort.InferenceSession) as calls:
            result, elapsed = time_call(function, *args, **kwargs)
        sample = {"phase": phase, "wall_ns": elapsed, **calls,
                  **{key: value - before[key] for key, value in opens.items()}}
        expected_calls = (1, assets) if phase in ("initial_checkpoint", "stateless") else (0, 0)
        if (sample["session_inits"], sample["inference_runs"]) != expected_calls:
            raise ValueError(f"unexpected ORT work, expected {expected_calls}: {sample}")
        if (sample["model_opens"] == 0) != phase.startswith("pinned_") or sample["vocab_opens"] < 1:
            raise ValueError(f"unexpected model/vocabulary opens: {sample}")
        if phase not in STATUS_PAIR:
            if result != (assets, 0):
                raise ValueError(f"{phase} returned {result}, expected {(assets, 0)}")
            result = output.read_bytes()
            output.unlink()
        return result, sample

    reference, initial = run_api("initial_checkpoint")
    observations_sha = hashlib.sha256(reference).hexdigest()
    manifest_sha = sha256(manifest)
    rows = [json.loads(line) for line in reference.splitlines()]
    if len(rows) != assets or any(row["status"] != "ok" or row["provenance"]["model"] != f"sha256:{PIN}"
                                  or row["provenance"]["vocabulary"] != "sha256:" + digests["selected_tags.csv"]
                                  for row in rows):
        raise ValueError("fresh inference did not produce the expected successful WD rows and provenance")
    previous_match = None
    if assets == round8["assets"]:
        previous_match = manifest_sha == round8["manifest_sha256"] and observations_sha == round8["observations_sha256"]
        if not previous_match:
            raise ValueError("fresh manifest or observations differ from the Round 8 raw output digest")

    status, first_status = run_api("unpinned_status")
    if (status["schema"], status["detector"], status["total"], status["ok"], status["pending"], status["status"]) != (
        "Job/v1", "wd-tags", assets, assets, 0, "complete",
    ):
        raise ValueError(f"fresh unpinned checkpoint has unexpected status: {status}")

    def check(phase, result):
        if result != (status if phase in STATUS_PAIR else reference):
            raise ValueError(f"{phase} differs from the fresh unpinned checkpoint reference")

    warmups = [first_status]
    for phase in ("pinned_status", *DETECT_PAIR):
        result, sample = run_api(phase)
        check(phase, result)
        warmups.append(sample)
    api_samples = []
    for index, phase in schedule(repeats, stateless_repeats):
        result, sample = run_api(phase)
        check(phase, result)
        api_samples.append({"round": index, **sample})

    cli_samples = []
    child_env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for index, phase in schedule(cli_repeats, 0):
        command = "status" if phase in STATUS_PAIR else "detect"
        argv = [sys.executable, "-B", "-m", "vqx", command, "--detector", "wd-tags", "--manifest", str(manifest),
                "--model-dir", str(model_dir), "--state", str(database)]
        if command == "detect":
            argv.extend(["--out", str(output)])
        if phase.startswith("pinned_"):
            argv.extend(["--weights-sha256", PIN])
        process, elapsed = time_call(subprocess.run, argv, cwd=folder, env=child_env, capture_output=True, text=True)
        if process.returncode:
            raise ValueError(f"{phase} CLI exited {process.returncode}: {process.stderr.strip()}")
        if command == "status":
            result = json.loads(process.stdout)
        else:
            if process.stdout.strip() != f"ok={assets} error=0 -> {output}":
                raise ValueError(f"unexpected {phase} CLI output: {process.stdout!r}")
            result = output.read_bytes()
            output.unlink()
        check(phase, result)
        cli_samples.append({"round": index, "phase": phase, "wall_ns": elapsed})

    if any(sha256(path) != source_hashes[str(path.relative_to(ROOT))] for path in code):
        raise ValueError("benchmark or detector sources changed during measurement")
    return {
        "runtime": runtime, "cpu_affinity": sorted(os.sched_getaffinity(0)), "scratch_parent": str(folder.parent),
        "assets": assets, "sources": assets + 1, "model_dir": str(model_dir), "model_sha256": digests,
        "model_bytes": (model_dir / "model.onnx").stat().st_size, "source_sha256": source_hashes,
        "verified": {"manifest_sha256": manifest_sha, "observations_sha256": observations_sha,
                     "observations_bytes": len(reference), "observation_rows": len(rows),
                     "all_detections_byte_equal": True, "all_status_reports_equal": True,
                     "matches_round_08_manifest_and_observations": previous_match, "checkpoint_status": status},
        "scope": {
            "hot_api": "One interpreter, numerical libraries imported, fresh unpinned checkpoint, one full warmup "
                       "per selector and operation. perf_counter_ns around detect_wd or batch_status only. "
                       "Includes manifest, vocabulary, state I/O, JSONL publication for detect and in-call counters.",
            "fresh_cli": "Separate inherited-affinity python -B -m vqx process per sample. Parent wall time spans "
                         "subprocess launch through exit and captured stdout/stderr, including imports. Full hits only.",
            "counters": "API only. Real ORT constructor/run wrappers check CPU provider, threads and execution mode. "
                        "CPython audit open events cover the absolute model/vocabulary paths and symlink targets.",
            "comparison": "Both selectors use the same manifest, checkpoint and model directory. Each detection "
                          "publishes to an absent path. Byte and status checks and output removal are outside timers. "
                          "Offline pin verification reads both files before timing. OS file cache is uncontrolled. "
                          "P95 is nearest-rank. Paired ratios use adjacent selector calls in the same round.",
        },
        "hot_api": summarize(api_samples), "fresh_cli": summarize(cli_samples) if cli_samples else None,
        "initial_checkpoint": initial, "warmup_samples": warmups,
        "hot_api_samples": api_samples, "fresh_cli_samples": cli_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=SNAPSHOT)
    parser.add_argument("--assets", type=int, default=2, help="unique stills in the Round 8 fixture generator")
    parser.add_argument("--repeats", type=int, default=30, help="paired hot API rounds after warmup")
    parser.add_argument("--stateless-repeats", type=int, default=2, help="1 to 3 stateless API calls across rounds")
    parser.add_argument("--cli-repeats", type=int, default=0, help="paired fresh CLI rounds after hot API timing")
    args = parser.parse_args()
    if args.assets < 2 or not 1 <= args.stateless_repeats <= min(3, args.repeats) or args.cli_repeats < 0:
        parser.error("need at least 2 assets, 1–3 stateless calls, at least that many API rounds and nonnegative CLI rounds")
    previous = "round-08-wd-scale.json" if args.assets == 16 else "round-08-wd-state.json"
    round8 = json.loads(Path(__file__).with_name(previous).read_bytes())
    cpus = round8["cpu_affinity"]
    if len(cpus) != THREADS or not set(cpus) <= os.sched_getaffinity(0):
        parser.error(f"Round 8 CPU affinity {cpus} must be available")
    os.sched_setaffinity(0, cpus)
    os.environ.update(cpu_environment())
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with tempfile.TemporaryDirectory(prefix="vqx-wd-pin-") as temporary:
        report = benchmark(Path(temporary), args.model_dir.resolve(strict=True), args.assets, args.repeats,
                           args.stateless_repeats, args.cli_repeats, round8)
    print(json.dumps({"started_utc": started, **report}, indent=2))


if __name__ == "__main__":
    main()
