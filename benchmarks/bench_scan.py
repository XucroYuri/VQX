"""Compare complete directory and explicit-list scans against a frozen package."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from itertools import permutations
from pathlib import Path

from PIL import __version__ as pillow_version

from bench_common import summarize, time_call
from bench_engine import generate, noise
from bench_replay import current, engine_comparison, prepare


CASES = ("small", "flat", "nested", "large")


def prepare_case(case: str, folder: Path) -> Path:
    if case == "flat":
        return prepare(folder, 4096, 1)[0]
    images = folder / "images"
    if case == "large":
        images.mkdir(parents=True)
        for index in range(4):
            noise((1536, 1024), index).save(images / f"large-{index}.bmp")
    else:
        generate(case, images)
    return images


def scan_with_sha256sum(command: str, images: Path, manifest: Path, *, sources: Path) -> tuple[int, int]:
    root, manifest = images.resolve(strict=True), manifest.resolve()
    if not root.is_dir() or (manifest.is_relative_to(root) and manifest.suffix.lower() in current.IMAGE_SUFFIXES):
        raise ValueError("invalid image directory or manifest destination")
    names = [source for _, source in current._listed_paths(root, sources, manifest)]
    assets: dict[bytes, list[str]] = {}
    if names:
        content = subprocess.check_output([command, "--zero", "--", *names], cwd=root)
        for raw, name in zip(content.split(b"\0")[:-1], names, strict=True):
            hex_digest = raw[:64].decode("ascii")
            if not current.ASSET_ID.fullmatch("sha256:" + hex_digest) or os.fsdecode(raw[66:]) != name:
                raise ValueError("unexpected sha256sum result")
            assets.setdefault(bytes.fromhex(hex_digest), []).append(name)
    relative_root = Path(os.path.relpath(root, manifest.parent)).as_posix()
    current._write_manifest(manifest, relative_root, assets)
    return len(assets), len(names)


def benchmark_case(folder: Path, case: str, versions: dict, repeats: int, checksum_command: str | None = None) -> dict:
    images = prepare_case(case, folder)
    manifest, selection = (folder / name for name in ("manifest.jsonl", "selection.json"))
    counts = versions["before"].scan(images, manifest)
    expected = manifest.read_bytes()
    names = [source for line in expected.split(b"\n") if line for source in json.loads(line)["sources"]]
    if counts[1] != len(names):
        raise ValueError("baseline scan returned an inconsistent source count")
    selection.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    phases = {"directory": {}, "explicit_list": {"sources": selection}}
    readers = {phase: {name: module.scan for name, module in versions.items()} for phase in phases}
    if checksum_command is not None:
        readers["explicit_list"]["sha256sum"] = lambda *args, **options: scan_with_sha256sum(checksum_command, *args, **options)
    orders = {phase: tuple(permutations(reader)) for phase, reader in readers.items()}
    samples = {phase: {name: [] for name in reader} for phase, reader in readers.items()}
    for index in range(repeats + 1):
        for phase in tuple(phases)[::(-1 if index % 2 else 1)]:
            for name in orders[phase][index % len(orders[phase])]:
                result, elapsed = time_call(readers[phase][name], images, manifest, **phases[phase])
                if result != counts or manifest.read_bytes() != expected:
                    raise ValueError(f"{case}: {name} {phase} changed the count or manifest bytes")
                if index:
                    samples[phase][name].append(elapsed)
    return {"assets": counts[0], "sources": counts[1], "source_bytes": sum((images / name).stat().st_size for name in names),
            "manifest_sha256": hashlib.sha256(expected).hexdigest(), "byte_equal": True,
            "phases": {phase: {name: summarize(times) for name, times in by_name.items()}
                       for phase, by_name in samples.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-package", type=Path, required=True)
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--checksum-command", help="also run this sha256sum executable for explicit-list scans")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with engine_comparison(args.baseline_package) as (versions, hashes):
        checksum_version = None
        if args.checksum_command:
            checksum_version = subprocess.check_output([args.checksum_command, "--version"], text=True).splitlines()[0]
        with tempfile.TemporaryDirectory(prefix="vqx-scan-compare-", dir=args.temp_dir) as temporary:
            workloads = {case: benchmark_case(Path(temporary) / case, case, versions, args.repeats, args.checksum_command)
                         for case in (args.case or CASES)}
    print(json.dumps({"python": sys.version.split()[0], "pillow": pillow_version,
                      "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                      "repeats": args.repeats, "source_sha256": hashes, "checksum_reference": checksum_version,
                      "workloads": workloads,
                      "scope": "Full scan calls with generated valid images, same filesystem and shared inputs. "
                               "One untimed warm-up then rotating orders. File cache and system load are uncontrolled. "
                               "The explicit-list checksum adapter shares current source validation and publication. "
                               "The timed adapter launches sha256sum, consumes all hashes, groups and writes the same manifest."},
                     indent=2))


if __name__ == "__main__":
    main()
