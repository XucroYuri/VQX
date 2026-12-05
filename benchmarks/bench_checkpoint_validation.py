"""Measure full-hit WD replay of valid synthetic checkpoints from a frozen package."""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from bench_common import scheduled_samples, summarize, time_call
from bench_replay import current, engine_comparison, prepare
from bench_wd import MODEL_SHA256, SNAPSHOT


def measure(folder: Path, before, model_dir: Path, count: int, repeats: int) -> dict:
    import numpy as np
    import onnxruntime as ort
    from PIL import __version__ as pillow_version

    wd = import_module(f"{before.__package__}.wd")
    state_store = import_module(f"{before.__package__}.state")
    # Use the real local vocabulary and configured runtime. No inference scores
    # are required to compare the validation, ordering and publication costs.
    options = {"model_dir": model_dir, "weights_sha256": MODEL_SHA256["model.onnx"]}
    model = wd.WDModel(**options)
    if model.provenance["vocabulary"] != "sha256:" + MODEL_SHA256["selected_tags.csv"]:
        raise ValueError("expected the pinned WD vocabulary")
    images, manifest, output, state = prepare(folder, count, 1)
    if before.scan(images, manifest) != (count, count):
        raise ValueError("unexpected generated sources")
    entries = list(before._manifest_entries(manifest))
    provenance = {**model.provenance, "input_size": 448}
    with state_store.open_batch(state, entries, settings=model.settings) as database:
        database.ensure_schema()
        with database.write_transaction():
            for index, (asset, _, _) in enumerate(entries):
                scores = dict(zip(wd.SIGNALS, (index / count, 0.125, 0.75), strict=True))
                database.checkpoint(asset, ({"scores": scores, "provenance": provenance}, 0))
    checkpoint_sha = hashlib.sha256(state.read_bytes()).hexdigest()

    def detect(version):
        return version.detect_wd(manifest, output, state=state, **options)

    # Conditions of the measured path must hold in both implementations.
    with patch.object(ort, "InferenceSession", side_effect=AssertionError("unexpected WD initialization")):
        if detect(before) != (count, 0):
            raise ValueError("frozen baseline did not replay the entire batch")
        expected = output.read_bytes()
        job = before.batch_status(manifest, state, **options)
        if (detect(current) != (count, 0) or output.read_bytes() != expected
                or current.batch_status(manifest, state, **options) != job):
            raise ValueError("current replay or status differs from the baseline")
        if (job["total"], job["ok"], job["pending"]) != (count, count, 0):
            raise ValueError("expected a complete checkpoint")
        versions = {"before": before, "current": current}
        samples = {name: [] for name in versions}
        order = tuple(versions)
        orders = (order[::(-1 if index % 2 else 1)] for index in range(repeats))
        for name, durations in scheduled_samples(samples, orders, warmups=0):
            result, elapsed = time_call(detect, versions[name])
            if result != (count, 0) or output.read_bytes() != expected:
                raise ValueError(f"{name} changed the emitted JSONL")
            durations.append(elapsed)
    if hashlib.sha256(state.read_bytes()).hexdigest() != checkpoint_sha:
        raise ValueError("checkpoint bytes were modified during replay")
    return {
        "runtime": {"python": sys.version.split()[0], "onnxruntime": ort.__version__, "numpy": np.__version__,
                    "pillow": pillow_version, "sqlite": sqlite3.sqlite_version},
        "assets": count, "repeats": repeats, "checkpoint_status": job,
        "observations_sha256": hashlib.sha256(expected).hexdigest(), "checkpoint_sha256": checkpoint_sha,
        "byte_equal": True, "same_status": True, "session_initializations_during_parity_check": 0,
        "samples": {name: summarize(times) for name, times in samples.items()},
        "scope": "Pinned API replay with simulated valid scores and real model provenance. No model session is "
                 "required. Timings include vocabulary reads, manifest preflight, SQLite reads, validation and "
                 "atomic publication. Both versions share one database, with one parity warm-up and alternating "
                 "orders. File cache and system load are uncontrolled.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-package", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=SNAPSHOT)
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--assets", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.assets <= 65536 or args.repeats < 1:
        parser.error("assets must be 1–65536 and repeats must be positive")
    with (engine_comparison(args.baseline_package) as (versions, hashes),
          tempfile.TemporaryDirectory(prefix="vqx-checkpoint-compare-", dir=args.temp_dir) as temporary):
        report = measure(Path(temporary), versions["before"], args.model_dir.resolve(strict=True), args.assets, args.repeats)
    print(json.dumps({"source_sha256": hashes,
                      "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                      **report}, indent=2))


if __name__ == "__main__":
    main()
