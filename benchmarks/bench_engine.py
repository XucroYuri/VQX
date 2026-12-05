"""Compare warm vqx.engine.scan and detect_dimensions wall time on generated images.

Each version uses one persistent process. Timers include the full engine call and
its file I/O. Generation, imports, warmup, IPC, comparisons, and profiling run
outside the measured intervals. Version order alternates on each measured pair.

small   Six 48x48 PNGs.
nested  16 distinct 128x128 BMPs copied to 128 paths in 32 leaf directories,
        alongside 1,024 ignored text files.
decode  Three 1280x960 PNGs and an eight-frame 512x384 APNG.

The baseline comes from git archive. The current version is a snapshot of the
working src/vqx package, including local edits. Inputs and outputs use the host
temporary directory (TMPDIR). A counts or byte-equality mismatch exits nonzero.
"""

import argparse
import hashlib
import json
import multiprocessing
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

from PIL import Image, __version__ as pillow_version


ROOT = Path(__file__).resolve().parents[1]
COUNT_KEYS = ("assets", "sources", "ok", "errors")
EXPECTED = {"small": (6, 6, 6, 0), "nested": (16, 128, 16, 0), "decode": (4, 4, 4, 0)}


def noise(size, seed):
    width, height = size
    pixels = random.Random(seed).randbytes(width * height * 3)
    return Image.frombytes("RGB", size, pixels)


def generate(case, root):
    root.mkdir(parents=True)
    if case == "small":
        for index in range(6):
            noise((48, 48), index).save(root / f"tile-{index}.png")
    elif case == "nested":
        originals = []
        for index in range(16):
            buffer = BytesIO()
            noise((128, 128), index).save(buffer, format="BMP")
            originals.append(buffer.getvalue())
        for leaf in range(32):
            folder = root / f"group-{leaf // 8}" / f"set-{leaf:02}"
            folder.mkdir(parents=True)
            for slot in range(4):
                (folder / f"copy-{slot}.bmp").write_bytes(originals[(leaf * 4 + slot) % 16])
            for index in range(32):
                (folder / f"note-{index:02}.txt").write_bytes(b"ignored\n")
    elif case == "decode":
        def texture(size, seed):
            width, height = size
            return noise((width // 16, height // 16), seed).resize(size, Image.Resampling.BICUBIC)

        for index in range(3):
            texture((1280, 960), index).save(root / f"still-{index}.png", compress_level=1)
        frames = [texture((512, 384), index + 3) for index in range(8)]
        frames[0].save(root / "motion.apng", format="PNG", save_all=True,
                       append_images=frames[1:], duration=80, loop=0, compress_level=1)


def profile_call(function, *args):
    import cProfile
    import pstats

    profiler = cProfile.Profile()
    profiler.runcall(function, *args)
    stats = pstats.Stats(profiler).strip_dirs()
    rows = []
    for key, (_, calls, own, _, _) in sorted(stats.stats.items(), key=lambda item: -item[1][2])[:5]:
        rows.append({"function": pstats.func_std_string(key), "calls": calls,
                     "self_ms": round(own * 1000, 3), "self_pct": round(100 * own / stats.total_tt, 1)})
    return rows


def load_version(source):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    from vqx import engine

    if not Path(engine.__file__).resolve().is_relative_to(source):
        raise RuntimeError(f"unexpected engine module {engine.__file__}")


def run_pair(images, manifest, observations, profile=None):
    from vqx.engine import detect_dimensions, scan

    if profile == "scan":
        return profile_call(scan, images, manifest)
    if profile == "detect":
        return profile_call(detect_dimensions, manifest, observations)
    start = time.perf_counter_ns()
    scan_counts = scan(images, manifest)
    split = time.perf_counter_ns()
    detect_counts = detect_dimensions(manifest, observations)
    end = time.perf_counter_ns()
    return split - start, end - split, (*scan_counts, *detect_counts)


def run_case(folder, workers, repeats, profile):
    images = folder / "images"
    generate(folder.name, images)
    files = [p for p in images.rglob("*") if p.is_file()]
    info = {"image_bytes": sum(p.stat().st_size for p in files if p.suffix != ".txt"),
            "ignored_files": sum(p.suffix == ".txt" for p in files)}
    paths = {}
    reference = {}
    for label in workers:
        info[label] = {"scan_ns": [], "detect_ns": []}
        paths[label] = (folder / f"{label}-manifest.jsonl", folder / f"{label}-observations.jsonl")
    for iteration in range(repeats + 1):
        # Sibling output paths encode the same manifest root. Alternate who goes first.
        for label in (reversed(workers) if iteration % 2 else workers):
            data = info[label]
            scan_ns, detect_ns, counts = workers[label].submit(run_pair, images, *paths[label]).result()
            pair = tuple(path.read_bytes() for path in paths[label])
            if iteration == 0:
                reference[label] = pair
                data["counts"] = dict(zip(COUNT_KEYS, counts))
                continue
            if counts != tuple(data["counts"].values()) or pair != reference[label]:
                raise ValueError(f"{label} {folder.name}: counts or outputs changed on repeat {iteration}")
            data["scan_ns"].append(scan_ns)
            data["detect_ns"].append(detect_ns)
    for label in workers:
        data = info[label]
        data["median_scan_ms"] = statistics.median(data["scan_ns"]) / 1e6
        data["median_detect_ms"] = statistics.median(data["detect_ns"]) / 1e6
        for name, content in zip(("manifest", "observations"), reference[label]):
            data[f"{name}_sha256"] = hashlib.sha256(content).hexdigest()
    if "current" in workers:
        info["byte_equal"] = {name: base == current for name, base, current in
                              zip(("manifest", "observations"), reference["baseline"], reference["current"])}
    phase = {"nested": "scan", "decode": "detect"}.get(folder.name)
    if profile and phase:
        info["baseline"][f"profile_{phase}"] = workers["baseline"].submit(
            run_pair, images, *paths["baseline"], phase).result()
    return info


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args])


def source_digest(source, *, paths=None):
    digest = hashlib.sha256()
    if paths is None:
        paths = (path for path in sorted(source.rglob("*")) if path.is_file())
    for path in paths:
        digest.update(path.relative_to(source).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def archive_package(revision: str, destination: Path) -> tuple[str, Path]:
    commit = git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    archive = git("archive", "--format=zip", commit, "src/vqx")
    with zipfile.ZipFile(BytesIO(archive)) as snapshot:
        snapshot.extractall(destination)
    return commit, destination / "src" / "vqx"


def benchmark(args):
    with tempfile.TemporaryDirectory(prefix="vqx-bench-") as temporary:
        scratch = Path(temporary)
        commit, package = archive_package(args.baseline, scratch / "baseline")
        report = {"baseline_commit": commit, "python": sys.version.split()[0], "pillow": pillow_version,
                  "repeats": args.repeats, "workloads": {}}
        versions = {"baseline": package.parent}
        if not args.baseline_only:
            versions["current"] = scratch / "current" / "src"
            shutil.copytree(ROOT / "src" / "vqx", versions["current"] / "vqx",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        report["source_tree_sha256"] = {label: source_digest(source) for label, source in versions.items()}
        with ExitStack() as processes:
            workers = {}
            for label, source in versions.items():
                pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=load_version, initargs=(source,))
                workers[label] = processes.enter_context(pool)
            for case in dict.fromkeys(args.case or EXPECTED):
                report["workloads"][case] = run_case(scratch / case, workers, args.repeats, args.profile)
    return report


def display(report):
    print(f"baseline {report['baseline_commit']} | Python {report['python']} | Pillow {report['pillow']}")
    if "current" in report.get("source_tree_sha256", {}):
        print(f"current source tree sha256 {report['source_tree_sha256']['current']}")
    print(f"Warm API wall time, one warmup and median of {report['repeats']} pairs per version and workload.")
    for case, info in report["workloads"].items():
        print(f"\n{case} | {info['image_bytes']:,} image bytes | {info['ignored_files']} ignored files")
        for label in ("baseline", "current"):
            if label not in info:
                continue
            data = info[label]
            scan, detect = data["median_scan_ms"], data["median_detect_ms"]
            counts = ", ".join(f"{key}={value}" for key, value in data["counts"].items())
            print(f"  {label:8} scan {scan:.3f} ms, detect {detect:.3f} ms "
                  f"({100 * detect / (scan + detect):.1f}% detect) | {counts}")
        if "current" in info:
            scan_ratio = info["current"]["median_scan_ms"] / info["baseline"]["median_scan_ms"]
            detect_ratio = info["current"]["median_detect_ms"] / info["baseline"]["median_detect_ms"]
            equality = ", ".join(f"{name}={equal}" for name, equal in info["byte_equal"].items())
            print(f"  current/baseline scan {scan_ratio:.3f}x, detect {detect_ratio:.3f}x | byte-equal {equality}")
        for phase in ("scan", "detect"):
            for row in info["baseline"].get(f"profile_{phase}", []):
                print(f"  {phase} profile: {row['self_pct']:5.1f}% self, {row['self_ms']:7.3f} ms, "
                      f"{row['calls']:5} calls  {row['function']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", default="0add811", help="Git commit or ref to freeze (default: 0add811)")
    parser.add_argument("--baseline-only", action="store_true", help="measure only the archived Git revision")
    parser.add_argument("--case", choices=EXPECTED, action="append", help="select a workload (repeatable)")
    parser.add_argument("--repeats", type=int, default=7, help="timed pairs per workload and version (default: 7)")
    parser.add_argument("--profile", action="store_true", help="profile baseline nested scan and decode detect separately")
    parser.add_argument("--json", action="store_true", help="emit JSON including every timing sample in nanoseconds")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    report = benchmark(args)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        display(report)
    for case, info in report["workloads"].items():
        for label in ("baseline", "current"):
            if label in info and tuple(info[label]["counts"].values()) != EXPECTED[case]:
                sys.exit(f"{case} {label} returned unexpected counts {info[label]['counts']}")
        if not all(info.get("byte_equal", {}).values()):
            sys.exit(f"{case} output differs between versions")


if __name__ == "__main__":
    main()
