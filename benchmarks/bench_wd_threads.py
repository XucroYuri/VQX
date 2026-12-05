r"""Compare WD CPU intra-op thread counts on the same generated stills.

Run from the checkout with the pinned local interpreter. Progress goes to stderr
and the complete JSON report goes to stdout.

  /mnt/AIGC/apps/image-triage/.venv/bin/python -B benchmarks/bench_wd_threads.py > smoke.json
  /mnt/AIGC/apps/image-triage/.venv/bin/python -B benchmarks/bench_wd_threads.py \
      --assets 8 --pairs 4 > eight.json
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

from bench_wd import (
    ATOL, MODEL_SHA256, ROOT, SNAPSHOT, TAGS, THREADS, cpu_environment, fingerprint, runtime_versions, sha256, time_inference,
)
from bench_wd_state import prepare_fixture


CPU_IDS = (0, 1, 2, 3)
INTRA_THREADS = (2, 4)
PROVIDER = "CPUExecutionProvider"


def configure_cpu() -> dict:
    available = sorted(os.sched_getaffinity(0))
    if not set(CPU_IDS).issubset(available):
        raise ValueError(f"CPUs {CPU_IDS} must be available, got {available}")
    cores = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_id"):
        cpu = int(path.parents[1].name.removeprefix("cpu"))
        cores[cpu] = (int(path.with_name("physical_package_id").read_text()), int(path.read_text()))
    if len({cores[cpu] for cpu in CPU_IDS}) != len(CPU_IDS):
        raise ValueError(f"CPUs {CPU_IDS} must be on four distinct physical cores, got {cores}")
    os.sched_setaffinity(0, CPU_IDS)
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != list(CPU_IDS):
        raise ValueError(f"unexpected effective affinity {affinity}")
    settings = dict(cpu_environment(), HF_HUB_OFFLINE="1")
    os.environ.update(settings)  # Before importing NumPy, Pillow, ORT or the detector.
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), None)
    return {"model": model, "host_logical_cpus": os.cpu_count(), "host_physical_cores": len(set(cores.values())),
            "available_before_pinning": available, "affinity": affinity,
            "package_core_by_cpu": {cpu: cores[cpu] for cpu in CPU_IDS}, "environment": settings}


def check_runtime(model_dir: Path) -> dict:
    runtime = {"executable": sys.executable, **runtime_versions(), "sqlite": sqlite3.sqlite_version}
    pinned = json.loads(Path(__file__).with_name("round-08-wd-state.json").read_bytes())["runtime"]
    if runtime != {key: pinned[key] for key in runtime}:
        raise ValueError(f"expected the pinned Round 8 environment, got {runtime}")
    if {name: sha256(model_dir / name) for name in MODEL_SHA256} != MODEL_SHA256:
        raise ValueError(f"WD weights or vocabulary in {model_dir} differ from the pinned snapshot")
    return {**runtime, "provider": PROVIDER, "execution_mode": "ORT_SEQUENTIAL", "inter_op_threads": THREADS}


def measure(manifest: Path, output: Path, model_dir: Path, threads: int, assets: int):
    from vqx.engine import detect_wd

    timing, runs, counts = time_inference(
        lambda: detect_wd(manifest, output, model_dir=model_dir, threads=threads), assets,
        threads=threads, clock=perf_counter_ns, explicit_cpu=True, time_session=False,
    )
    if counts != (assets, 0):
        raise ValueError(f"unexpected detection counts {counts}, ORT sessions 1, runs {len(runs)}")
    return {"threads": threads, "detect_wall_ns": timing["call_ns"], "ort_total_ns": timing["run_ns"],
            "ort_run_ns": [ns for ns, _, _ in runs], "session_inits": 1}, runs


def read_output(output: Path, entries: list, runs: list, threads: int, tag_count: int, columns: list):
    import numpy as np

    content = output.read_bytes()
    fields, feeds, scores, vectors = [], [], [], []
    for line, entry, (_, tensor, vector) in zip(content.splitlines(), entries, runs, strict=True):
        row = json.loads(line)
        asset, sources = entry["asset"], entry["sources"]
        expected = {"schema": "Observation/v1", "asset": asset, "source": sources[0], "sources": sources,
                    "detector": "wd-tags", "dimension": "image.tag_signals", "status": "ok"}
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"unexpected observation or asset/source order for {asset}: {row}")
        provenance = row["provenance"]
        intra_threads = provenance.pop("intra_op_threads")
        if (type(intra_threads) is not int or intra_threads != threads or provenance["provider"] != PROVIDER
                or provenance["model"] != "sha256:" + MODEL_SHA256["model.onnx"]
                or provenance["vocabulary"] != "sha256:" + MODEL_SHA256["selected_tags.csv"]):
            raise ValueError(f"unexpected WD provenance for {asset} at {threads} threads")
        size = provenance["input_size"]
        if type(size) is not int or size <= 0 or tensor.dtype != np.float32 or tensor.shape != (1, size, size, 3):
            raise ValueError(f"unexpected input for {asset}: {tensor.dtype} {tensor.shape}")
        if vector.dtype != np.float32 or vector.shape != (1, tag_count) or not np.isfinite(vector).all():
            raise ValueError(f"unexpected or non-finite output for {asset}: {vector.dtype} {vector.shape}")
        values = row.pop("value")
        if set(values) != set(TAGS) or not all(type(v) is float and 0 <= v <= 1 for v in values.values()):
            raise ValueError(f"unexpected selected scores for {asset}: {values}")
        selected = [values[tag] for tag in TAGS]
        if max(abs(value - float(vector[0, col])) for value, col in zip(selected, columns, strict=True)) > ATOL:
            raise ValueError(f"published scores do not match their ONNX output columns for {asset}")
        fields.append(json.dumps(row, sort_keys=True, allow_nan=False))  # All remaining fields, in manifest order.
        feeds.append(fingerprint(tensor))
        scores.append(selected)
        vectors.append(vector)
    evidence = {"fields": fields, "feeds": feeds, "selected": np.array(scores), "full_vector": np.concatenate(vectors)}
    return hashlib.sha256(content).hexdigest(), evidence


def compare(left: dict, right: dict) -> dict:
    import numpy as np

    for key in ("fields", "feeds"):
        if left[key] != right[key]:
            raise ValueError(f"{key} differ between detections of the same inputs")
    delta = {key: float(np.abs(np.subtract(left[key], right[key], dtype=np.float64)).max())
             for key in ("selected", "full_vector")}
    if max(delta.values()) > ATOL:
        raise ValueError(f"WD scores exceed absolute tolerance {ATOL}: {delta}")
    return delta


def summarize(samples: list) -> dict:
    summary = {}
    for metric in ("detect_wall_ns", "ort_total_ns"):
        pairs = [{run["threads"]: run[metric] for run in sample["runs"]} for sample in samples]
        p50 = {threads: median(pair[threads] for pair in pairs) / 1e6 for threads in INTRA_THREADS}
        summary[metric.removesuffix("_ns")] = {
            "p50_ms": p50, "ratio_of_p50_2_over_4": p50[2] / p50[4],
            "median_paired_ratio_2_over_4": median(pair[2] / pair[4] for pair in pairs),
        }
    return summary


def benchmark(folder: Path, model_dir: Path, assets: int, pairs: int) -> dict:
    paths = [ROOT / "src" / "vqx" / f"{name}.py" for name in ("engine", "state", "wd")]
    paths += [Path(__file__).with_name(name) for name in ("bench_wd.py", "bench_wd_state.py", "bench_wd_threads.py")]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    runtime = check_runtime(model_dir)
    from vqx import engine

    images, manifest = folder / "images", folder / "manifest.jsonl"
    prepare_fixture(images, assets)
    if engine.scan(images, manifest) != (assets, assets + 1):
        raise ValueError("expected the requested unique stills and one duplicate source")
    entries = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    with (model_dir / "selected_tags.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = [row["name"] for row in csv.DictReader(stream)]
    columns = [labels.index(tag) for tag in TAGS]
    missing = folder / "missing.sqlite"
    statuses = {n: engine.batch_status(manifest, missing, model_dir=model_dir, threads=n) for n in INTRA_THREADS}
    expected = {"schema": "Job/v1", "detector": "wd-tags", "status": "pending", "pending": assets, "ok": 0,
                "total": assets}
    if (any(any(status[key] != value for key, value in expected.items()) for status in statuses.values())
            or statuses[2]["batch"] == statuses[4]["batch"] or missing.exists()):
        raise ValueError(f"unexpected public WD batch status: {statuses}")
    print(f"Preflight passed for {assets} synthetic assets, {assets + 1} sources, {pairs} pair(s).", file=sys.stderr)

    reference = None
    samples = []
    maxima = {"selected": 0.0, "full_vector": 0.0}
    for index in range(pairs):
        order = INTRA_THREADS if index % 2 == 0 else INTRA_THREADS[::-1]
        evidence, runs = {}, []
        for n in order:
            output = folder / f"pair-{index + 1}-{n}.jsonl"  # Fresh destination for every publication.
            timing, tensors = measure(manifest, output, model_dir, n, assets)
            digest, evidence[n] = read_output(output, entries, tensors, n, len(labels), columns)
            del tensors  # Drop the original ORT arrays before loading the next session.
            if reference is None:
                reference = evidence[n]
            reference_delta = compare(reference, evidence[n])
            runs.append({**timing, "observations_sha256": digest, "max_abs_delta_vs_first": reference_delta})
        delta = compare(evidence[2], evidence[4])
        for key, value in delta.items():
            maxima[key] = max(maxima[key], value)
        samples.append({"pair": index + 1, "runs": runs, "paired_max_abs_delta": delta})
        print(f"Pair {index + 1}/{pairs} order {order} verified, maximum full-vector delta {delta['full_vector']:.3g}.",
              file=sys.stderr, flush=True)

    if any(sha256(path) != source_hashes[str(path.relative_to(ROOT))] for path in paths):
        raise ValueError("benchmark or detector sources changed during measurement")
    return {
        "runtime": runtime, "model_dir": str(model_dir), "model_sha256": MODEL_SHA256, "source_sha256": source_hashes,
        "assets": assets, "sources": assets + 1, "pairs": pairs, "manifest_sha256": sha256(manifest),
        "pending_batch_ids": {n: status["batch"] for n, status in statuses.items()},
        "verification": {"atol": ATOL, "rtol": 0, "tag_order": TAGS, "output_shape_per_run": [1, len(labels)],
                         "same_prepared_input_tensors": True, "same_ordered_non_score_fields_except_intra_op_threads": True,
                         "max_abs_delta_across_pairs": maxima},
        "summary": summarize(samples), "samples": samples,
        "scope": "Only deterministic synthetic stills on this CPU configuration. One process, one shared manifest, "
                 "alternating adjacent pairs, one fresh CPU session per detection, batch size one. Full detect wall time "
                 "includes weights and vocabulary loading, manifest and source I/O, preprocessing, inference, JSONL "
                 "publication and the ORT wrappers. ORT time sums only real InferenceSession.run calls. Wrappers retain "
                 "input and output arrays until the call finishes. Pin, fixture, status and comparison checks run outside "
                 "the timers. Model verification reads weights before timing. OS cache, clock speeds and system load "
                 "are uncontrolled. No inference warmup, checkpoint or GPU. These data measure timing and numerical "
                 "agreement for this fixed input shape, model, runtime and hardware.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=SNAPSHOT, help="local pinned WD snapshot directory")
    parser.add_argument("--assets", type=int, default=2, help="number of unique generated stills (at least 2)")
    parser.add_argument("--pairs", type=int, choices=range(1, 6), default=1, help="number of adjacent 2/4 pairs")
    args = parser.parse_args()
    if args.assets < 2:
        parser.error("--assets must be at least 2")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    cpu = configure_cpu()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print("Checking pinned environment, local weights, fixture and thread-specific status.", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(prefix="vqx-wd-threads-") as temporary:
        report = benchmark(Path(temporary), args.model_dir.resolve(strict=True), args.assets, args.pairs)
    print(json.dumps({"started_utc": started, "cpu": cpu, **report}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
