"""Measure dimensions detection or query status with different SQLite states."""

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from bench_common import summarize, time_call
from bench_engine import EXPECTED, ROOT, generate, pillow_version

sys.path.insert(0, str(ROOT / "src"))
from vqx.engine import batch_status, detect_dimensions, scan


MODES = ("stateless", "empty", "partial", "full")


def run_workload(folder: Path, repeats: int, *, status_only: bool = False) -> dict:
    images = folder / "images"
    generate(folder.name, images)
    manifest, output = folder / "manifest.jsonl", folder / "observations.jsonl"
    state = folder / "full.sqlite"
    assets, sources, ok, errors = EXPECTED[folder.name]
    if scan(images, manifest) != (assets, sources):
        raise ValueError(f"{folder.name}: unexpected asset and source counts")
    if status_only:
        return measure_status(manifest, state, output, assets, repeats)
    if detect_dimensions(manifest, output) != (ok, errors):
        raise ValueError(f"{folder.name}: unexpected stateless observation counts")
    expected = output.read_bytes()
    detect_dimensions(manifest, output, state=state)

    # Drop the first asset's checkpoint from a copy to prepare reproducible partial state.
    first_asset = json.loads(expected.split(b"\n", 1)[0])["asset"]
    partial = folder / "partial.sqlite"
    shutil.copyfile(state, partial)
    with closing(sqlite3.connect(partial)) as database, database:
        removed = database.execute("DELETE FROM dimension_success WHERE asset = ?", (first_asset,))
        if removed.rowcount != 1:
            raise ValueError(f"{folder.name}: missing checkpoint for the partial workload")

    durations = {name: [] for name in MODES}
    for repeat in range(repeats + 1):
        partial_run = folder / f"partial-{repeat}.sqlite"
        shutil.copyfile(partial, partial_run)
        states = {"stateless": None, "empty": folder / f"empty-{repeat}.sqlite",
                  "partial": partial_run, "full": state}
        start_mode = repeat % len(MODES)
        for mode in MODES[start_mode:] + MODES[:start_mode]:
            counts, elapsed = time_call(detect_dimensions, manifest, output, state=states[mode])
            if counts != (ok, errors) or output.read_bytes() != expected:
                raise ValueError(f"{folder.name}: {mode} detection output differs")
            if repeat:
                durations[mode].append(elapsed)
    return {mode: {"ns": samples, **summarize(samples)} for mode, samples in durations.items()}


def measure_status(manifest: Path, state: Path, output: Path, total: int, repeats: int) -> dict:
    missing = state.with_name("missing.sqlite")
    partial = state.with_name("partial.sqlite")
    if detect_dimensions(manifest, output, state=state) != (total, 0):
        raise ValueError("expected a full successful batch for status timing")
    shutil.copyfile(state, partial)
    with closing(sqlite3.connect(partial)) as database, database:
        removed = database.execute(
            "DELETE FROM dimension_success WHERE asset IN (SELECT asset FROM dimension_success LIMIT 1)",
        )
        if removed.rowcount != 1:
            raise ValueError("could not construct a partial batch")

    variants = (("missing", missing, 0), ("partial", partial, total - 1), ("full", state, total))
    previous = {path: path.read_bytes() for path in (manifest, output, state, partial)}
    results = {}
    for label, path, count in variants:
        samples = []
        for repetition in range(repeats + 1):
            status, duration = time_call(batch_status, manifest, path)
            if status["total"] != total or status["ok"] != count or status["pending"] != total - count:
                raise ValueError(f"{label}: inconsistent checkpoint counts")
            if repetition:
                samples.append(duration)
        results[label] = {"ns": samples, **summarize(samples)}
    if missing.exists() or any(path.read_bytes() != data for path, data in previous.items()):
        raise ValueError("status timing unexpectedly changed files")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--case", action="append", choices=EXPECTED)
    parser.add_argument("--temp-dir", type=Path, help="place generated images and SQLite files on this filesystem")
    parser.add_argument("--status-only", action="store_true", help="time read-only status on missing, partial and full state")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    with tempfile.TemporaryDirectory(prefix="vqx-state-bench-", dir=args.temp_dir) as temporary:
        report = {
            "python": sys.version.split()[0], "pillow": pillow_version, "sqlite": sqlite3.sqlite_version,
            "repeats": args.repeats, "temp_dir": str(Path(temporary).parent),
            "workloads": {
                name: run_workload(Path(temporary) / name, args.repeats, status_only=args.status_only)
                for name in dict.fromkeys(args.case or EXPECTED)
            },
            "files_unchanged" if args.status_only else "outputs_byte_equal": True,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
