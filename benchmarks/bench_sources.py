"""Compare directory discovery and a known source list for the same PNG batch."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from bench_common import scheduled_samples, summarize, time_call
from bench_engine import archive_package, generate, pillow_version
from bench_replay import current, load_reference, source_digest


def measure(folder: Path, ignored_files: int, repeats: int, baseline=None) -> dict:
    images = folder / "images"
    generate("small", images)
    source_list = folder / "sources.json"
    names = sorted(path.name for path in images.iterdir())
    source_list.write_text(json.dumps(names), encoding="utf-8")
    ignored = images / "other"
    ignored.mkdir()
    for index in range(ignored_files):
        (ignored / f"note-{index}.txt").touch()

    manifest = folder / "manifest.jsonl"
    choices = {"directory": (current.scan, {}), "explicit": (current.scan, {"sources": source_list})}
    if baseline is not None:
        choices["baseline_directory"] = (baseline, {})
    counts = (len(names), len(names))
    if current.scan(images, manifest) != counts:
        raise ValueError("directory scan did not return the expected sources")
    reference = manifest.read_bytes()

    samples = {mode: [] for mode in choices}
    modes = list(choices)
    offsets = (index % len(modes) for index in range(repeats + 1))
    for mode, durations in scheduled_samples(samples, (modes[i:] + modes[:i] for i in offsets)):
        run, options = choices[mode]
        result, elapsed = time_call(run, images, manifest, **options)
        if result != counts or manifest.read_bytes() != reference:
            raise ValueError(f"{mode} scan differs with {ignored_files} ignored files")
        durations.append(elapsed)
    return {
        "images": len(names), "ignored_files": ignored_files,
        "manifest_sha256": hashlib.sha256(reference).hexdigest(), "byte_equal": True,
        "modes": {mode: {"ns": times, **summarize(times)} for mode, times in samples.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ignored", action="append", type=int, help="ignored file count (repeatable)")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--temp-dir", type=Path)
    baseline_source = parser.add_mutually_exclusive_group()
    baseline_source.add_argument("--baseline", help="Git ref for the directory scan to compare")
    baseline_source.add_argument("--baseline-package", type=Path, help="trusted pre-change vqx package snapshot")
    args = parser.parse_args()
    ignored = args.ignored if args.ignored is not None else [0, 4096, 32768]
    if args.repeats < 1 or any(count < 0 for count in ignored):
        parser.error("repeats must be positive and ignored counts nonnegative")
    with tempfile.TemporaryDirectory(prefix="vqx-source-bench-", dir=args.temp_dir) as temporary:
        scratch = Path(temporary)
        baseline = None
        identity = None
        package = args.baseline_package
        if args.baseline:
            identity, package = archive_package(args.baseline, scratch)
        if package is not None:
            baseline = load_reference(package).scan
            identity = {"commit": identity, "source_sha256": source_digest(package)}
        report = {
            "python": sys.version.split()[0], "pillow": pillow_version, "repeats": args.repeats,
            "temp_dir": str(scratch.parent), "baseline": identity,
            "workloads": {count: measure(scratch / str(count), count, args.repeats, baseline) for count in dict.fromkeys(ignored)},
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
