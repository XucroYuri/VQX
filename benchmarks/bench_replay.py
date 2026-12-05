"""Compare scan, cache replay and status on a shared manifest and database.

Pass a trusted saved copy of the previous vqx package with --baseline-package.
The workloads are generated once; initialization and snapshot creation are not timed.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from PIL import Image, __version__ as pillow_version

from bench_common import summarize
from bench_engine import ROOT, source_digest as source_tree_digest

sys.path.insert(0, str(ROOT / "src"))
from vqx import engine as current


def source_digest(package: Path) -> str:
    return source_tree_digest(package, paths=sorted(package.glob("*.py")))


def load_reference(package: Path):
    package = package.resolve(strict=True)
    spec = importlib.util.spec_from_file_location(f"_vqx_reference_{uuid4().hex}", package / "__init__.py")
    if spec is None or spec.loader is None:
        raise ValueError("baseline must be a vqx Python package")
    sys.dont_write_bytecode = True
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return importlib.import_module(f"{spec.name}.engine")


@contextmanager
def engine_comparison(baseline: Path):
    versions = {"before": load_reference(baseline), "current": current}
    packages = {label: Path(module.__file__).parent for label, module in versions.items()}
    hashes = {label: source_digest(path) for label, path in packages.items()}
    yield versions, hashes
    if any(source_digest(path) != hashes[label] for label, path in packages.items()):
        raise ValueError("engine sources changed during measurement")


def prepare(folder: Path, asset_count: int, copies: int):
    images = folder / "images"
    images.mkdir(parents=True)
    for index in range(asset_count):
        with Image.new("RGB", (12, 12), ((index >> 16) & 255, (index >> 8) & 255, index & 255)) as image, BytesIO() as buffer:
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
        for copy in range(copies):
            (images / f"{index:06d}-{copy}.png").write_bytes(data)
    return images, folder / "manifest.jsonl", folder / "out.jsonl", folder / "state.sqlite"


def benchmark_case(folder: Path, count: int, copies: int, versions: dict, repeats: int, scoped: bool = False) -> dict:
    images, manifest, output, state = prepare(folder, count, copies)
    initial = next(iter(versions.values()))
    if initial.scan(images, manifest) != (count, count * copies):
        raise ValueError("unexpected scan count")
    manifest_bytes = manifest.read_bytes()
    if initial.detect_dimensions(manifest, output, state=state) != (count, 0):
        raise ValueError("unexpected detection count")
    observation_bytes = output.read_bytes()
    expected_status = initial.batch_status(manifest, state)
    samples = defaultdict(lambda: defaultdict(list))
    phases = ("scan", "replay", "status", "scoped_replay") if scoped else ("scan", "replay", "status")
    for index in range(repeats + 1):
        shift = index % len(phases)
        for phase in phases[shift:] + phases[:shift]:
            order = tuple(versions)
            for label in order[::(-1 if index % 2 else 1)]:
                module = versions[label]
                start = time.perf_counter_ns()
                if phase == "scan":
                    result = module.scan(images, manifest)
                elif phase == "status":
                    result = module.batch_status(manifest, state)
                else:
                    options = {"source_root": images} if phase == "scoped_replay" else {}
                    result = module.detect_dimensions(manifest, output, state=state, **options)
                duration = time.perf_counter_ns() - start
                if phase == "scan" and (result != (count, count * copies) or manifest.read_bytes() != manifest_bytes):
                    raise ValueError(f"{label} manifest mismatch")
                if phase in ("replay", "scoped_replay") and (result != (count, 0) or output.read_bytes() != observation_bytes):
                    raise ValueError(f"{label} observations mismatch")
                if phase == "status" and result != expected_status:
                    raise ValueError(f"{label} status mismatch")
                if index:
                    samples[phase][label].append(duration)
    resolve_calls = {label: count_resolutions(module, manifest, output, state, images)
                     for label, module in versions.items()} if scoped else {}
    return {
        "assets": count, "sources": count * copies, "byte_equal": True,
        "scoped_replay_resolve_calls": resolve_calls,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "observations_sha256": hashlib.sha256(observation_bytes).hexdigest(),
        "phases": {phase: {label: {"ns": times, **summarize(times)} for label, times in labels.items()}
                   for phase, labels in samples.items()},
    }


def count_resolutions(module, manifest, output, state, source_root) -> int:
    resolve = Path.resolve
    calls = 0

    def count(path, *args, **kwargs):
        nonlocal calls
        calls += 1
        return resolve(path, *args, **kwargs)

    with patch.object(Path, "resolve", count):
        module.detect_dimensions(manifest, output, state=state, source_root=source_root)
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-package", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--assets", type=int, default=500)
    parser.add_argument("--scoped", action="store_true", help="also measure replay with a permitted source root")
    args = parser.parse_args()
    if not 1 <= args.assets <= 65536 or args.repeats < 1:
        parser.error("assets must be 1–65536 and repeats must be positive")
    with (engine_comparison(args.baseline_package) as (versions, hashes),
          tempfile.TemporaryDirectory(prefix="vqx-replay-bench-", dir=args.temp_dir) as temporary):
        workloads = {name: benchmark_case(Path(temporary) / name, count, copies, versions, args.repeats, scoped=args.scoped)
                     for name, count, copies in (("single_source", args.assets, 1),
                                                 ("duplicate_sources", max(args.assets // 4, 1), 4))}
    print(json.dumps({"python": sys.version.split()[0], "pillow": pillow_version, "repeats": args.repeats,
                      "source_sha256": hashes, "workloads": workloads}, indent=2))


if __name__ == "__main__":
    main()
