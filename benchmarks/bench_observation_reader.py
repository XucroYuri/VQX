"""Compare original and current ComfyUI-VQX dimension report parsing."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns
from types import ModuleType

from bench_common import scheduled_samples, summarize


NODE_REPO = Path(__file__).resolve().parents[2] / "ComfyUI-VQX"


def load_sources(repo: Path, revision: str):
    git = ["git", "-C", str(repo)]
    commit = subprocess.check_output(
        [*git, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"], text=True,
    ).strip()
    before = subprocess.check_output([*git, "show", f"{commit}:observations.py"])
    path = repo / "observations.py"
    after = path.read_bytes()
    readers = {label: ModuleType(f"{label}_observations") for label in ("baseline", "current")}
    for label, source in (("baseline", before), ("current", after)):
        exec(compile(source, f"{label}/observations.py", "exec"), vars(readers[label]))
    return commit, hashlib.sha256(after).hexdigest(), readers


def measure(path: Path, contents: bytes, rows: int, readers: dict, repeats: int) -> dict:
    path.write_bytes(contents)
    expected, raw = readers["baseline"].read_observations(path)
    if raw.encode("utf-8") != contents:
        raise ValueError("baseline changed the input bytes")
    samples = {label: [] for label in readers}
    orders = (readers if index % 2 == 0 else reversed(readers) for index in range(repeats + 1))
    for label, durations in scheduled_samples(samples, orders):
        start = perf_counter_ns()
        actual = readers[label].read_observations(path)
        elapsed = perf_counter_ns() - start
        if actual != (expected, raw):
            raise ValueError(f"{label} changed the displayed report or original text")
        durations.append(elapsed)
    return {
        "rows": rows, "input_bytes": len(contents), "outputs_equal": True,
        "input_sha256": hashlib.sha256(contents).hexdigest(),
        "summary": {label: summarize(times) for label, times in samples.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-repo", type=Path, default=NODE_REPO)
    parser.add_argument("--baseline", default="a900a89")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % 2 or args.repeats < 1:
        parser.error("rows must be positive and even, repeats must be positive")
    repo = args.node_repo.resolve(strict=True)
    commit, digest, readers = load_sources(repo, args.baseline)
    fixture = (repo / "fixtures" / "vqx-observations.jsonl").read_bytes()
    if len(fixture.split(b"\n")) != 3 or not fixture.endswith(b"\n"):
        raise ValueError("expected the two-row dimensions fixture with trailing newline")
    with tempfile.TemporaryDirectory(prefix="vqx-comfy-reader-") as temporary:
        report_path = Path(temporary) / "dimensions.jsonl"
        measurements = measure(report_path, fixture * (args.rows // 2), args.rows, readers, args.repeats)
    print(json.dumps({"baseline_commit": commit, "reader_sha256": digest, "repeats": args.repeats,
                      "python": sys.version.split()[0],
                      "scope": "One process, paired reader calls after one warmup, including file reading, "
                               "JSON parsing and validation, text formatting and raw-text return. "
                               "ComfyUI process startup, graph execution and browser work excluded.",
                      **measurements}, indent=2))


if __name__ == "__main__":
    main()
