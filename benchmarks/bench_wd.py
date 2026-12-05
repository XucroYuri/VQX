"""Compare local WD SwinV2 v3 raw tag probabilities on two generated stills.

Run from the checkout with /mnt/AIGC/apps/image-triage/.venv/bin/python -B
benchmarks/bench_wd.py. --model-dir and --reference accept local paths.

Wall times cover the reference Tagger constructor, reference decode/prep/run
on each unique image, and the full VQX detect_wd call. Both create a fresh ONNX
session. The VQX call also includes manifest and source I/O, hashing and JSONL
publication. Fixtures, scan, pinned file verification and the checked repeat
are untimed. The OS file cache is uncontrolled. The fixtures exercise input
handling and carry no human quality labels.
"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
import statistics
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
from weakref import ref


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(
    "/mnt/AIGC/ai/comfyui/models/wd14_tagger/HF/models--SmilingWolf--wd-swinv2-tagger-v3"
    "/snapshots/627aef95638667ddcaa3ac8ae625e88ea5b02f51"
)
REFERENCE = Path("/mnt/AIGC/apps/image-triage/models.py")
MODEL_SHA256 = {
    "model.onnx": "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1",
    "selected_tags.csv": "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217",
}
TAGS = ("bad_hands", "bad_anatomy", "watermark")
ATOL = 1e-6
THREADS = 2


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_samples(root):
    from PIL import Image, ImageDraw

    original = root / "original"
    replica = root / "replica"
    original.mkdir(parents=True)
    replica.mkdir()

    # Odd padding width and height exercise the reference's floor offsets.
    wide = Image.new("RGB", (91, 38), (17, 48, 113))
    draw = ImageDraw.Draw(wide)
    draw.polygon([(0, 2), (88, 7), (19, 37)], fill=(238, 73, 25))
    draw.line([(2, 34), (46, 9), (86, 22)], fill=(51, 219, 130), width=3)
    opaque = original / "opaque-wide.png"
    wide.save(opaque)
    duplicate = replica / opaque.name
    duplicate.write_bytes(opaque.read_bytes())

    # convert('RGB') preserves the green behind alpha=0. Compositing changes it.
    tall = Image.new("RGBA", (39, 84), (32, 207, 69, 0))
    draw = ImageDraw.Draw(tall)
    draw.rectangle((3, 5, 13, 71), fill=(233, 34, 77, 97))
    draw.ellipse((8, 18, 36, 74), fill=(26, 57, 201, 255))
    rgba = original / "rgba-tall.png"
    tall.save(rgba)

    samples = {}
    for path in (opaque, rgba, duplicate):
        asset = "sha256:" + sha256(path)
        samples.setdefault(asset, []).append(path.relative_to(root).as_posix())
    return samples


def fingerprint(array):
    return str(array.dtype), array.shape, hashlib.sha256(array.tobytes(order="C")).hexdigest()


def cpu_environment() -> dict[str, str]:
    pools = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    return {**dict.fromkeys(pools, str(THREADS)), "CUDA_VISIBLE_DEVICES": ""}


def runtime_versions() -> dict[str, str]:
    import numpy as np
    import onnxruntime as ort
    import PIL

    return {"python": sys.version.split()[0], "onnxruntime": ort.__version__,
            "pillow": PIL.__version__, "numpy": np.__version__}


def check_cpu(session, intra_threads: int = THREADS):
    options = session.get_session_options()
    providers = session.get_providers()
    threads = options.intra_op_num_threads, options.inter_op_num_threads
    if providers != ["CPUExecutionProvider"] or threads != (intra_threads, THREADS):
        raise ValueError(f"expected CPUExecutionProvider with {intra_threads}/{THREADS} intra/inter-op threads, "
                         f"got {providers} with {threads}")
    if options.execution_mode.name != "ORT_SEQUENTIAL":
        raise ValueError(f"expected sequential ONNX execution, got {options.execution_mode}")


def time_inference(function, count: int, *, clock, threads: int = THREADS, explicit_cpu: bool = False,
                   time_session: bool = True) -> tuple[dict, list, object]:
    """Time one CPU session and retain its feeds and outputs for checks after timing."""
    import onnxruntime as ort

    session_type = ort.InferenceSession
    original_init, original_run = session_type.__init__, session_type.run
    attempts = setup_ns = 0
    active = None
    runs = []

    def initialize(session, *args, **kwargs):
        nonlocal attempts, setup_ns, active
        attempts += 1
        if explicit_cpu:
            providers = kwargs.get("providers", args[2] if len(args) > 2 else None)
            if providers != ["CPUExecutionProvider"]:
                raise ValueError(f"expected explicit CPU-only providers, got {providers}")
        start = clock() if time_session else None
        original_init(session, *args, **kwargs)
        if start is not None:
            setup_ns = clock() - start
        check_cpu(session, threads)
        active = ref(session)  # Do not delay the native session's teardown.

    def run(session, output_names, input_feed, *args, **kwargs):
        if active is None or active() is not session:
            raise ValueError("inference did not use the session validated by this measurement")
        start = clock()
        outputs = original_run(session, output_names, input_feed, *args, **kwargs)
        elapsed = clock() - start
        (tensor,), (prediction,) = input_feed.values(), outputs
        runs.append((elapsed, tensor, prediction))
        return outputs

    with patch.object(session_type, "__init__", initialize), patch.object(session_type, "run", run):
        start = clock()
        result = function()
        elapsed = clock() - start
    if attempts != 1 or active is None or len(runs) != count:
        raise ValueError("expected one CPU session and one inference per asset")
    return {"call_ns": elapsed, "session_init_ns": setup_ns, "run_ns": sum(ns for ns, _, _ in runs)}, runs, result


def reference_module(path: Path):
    spec = importlib.util.spec_from_file_location("image_triage_reference", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"expected a local Python reference module, got {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_full_call(reference, model_dir, images, samples):
    _, _, times = run_reference(reference, model_dir, images, samples)
    return times["reference_cold_setup"] + times["reference_evaluate"]


def run_reference(reference, model_dir, images, samples):
    from PIL import Image

    module = reference_module(reference)
    start = perf_counter()
    tagger = module.Tagger(str(model_dir / "model.onnx"), str(model_dir / "selected_tags.csv"),
                           threads=THREADS, use_cuda=False)
    setup_ms = (perf_counter() - start) * 1000
    check_cpu(tagger.sess)
    columns = [tagger.names.index(tag) for tag in TAGS]
    tensors, scores = {}, {}
    start = perf_counter()
    for asset, sources in sorted(samples.items()):
        with Image.open(images / sources[0]) as image:
            tensor = tagger.prep_array(image)
        output = tagger.run([tensor])[0]
        tensors[asset] = tensor
        scores[asset] = {tag: float(output[col]) for tag, col in zip(TAGS, columns)}
    eval_ms = (perf_counter() - start) * 1000
    feeds = {asset: fingerprint(tensor) for asset, tensor in tensors.items()}
    return scores, feeds, {"reference_cold_setup": setup_ms, "reference_evaluate": eval_ms}


def compare_rows(content, samples, expected):
    compared = {}
    for line in content.splitlines():
        row = json.loads(line)
        asset = row["asset"]
        if asset not in samples or asset in compared:
            raise ValueError(f"unexpected or repeated asset {asset}")
        fields = {"schema": "Observation/v1", "detector": "wd-tags", "dimension": "image.tag_signals",
                  "status": "ok", "source": samples[asset][0], "sources": samples[asset]}
        for key, value in fields.items():
            if row.get(key) != value:
                raise ValueError(f"{asset} expected {key}={value!r}, got {row}")
        values = row["value"]
        if not isinstance(values, dict) or values.keys() != set(TAGS):
            raise ValueError(f"{asset} unexpected tag keys in {values}")
        for tag, target in expected[asset].items():
            actual = values[tag]
            if (type(actual) is not float or not 0 <= actual <= 1
                    or not math.isclose(actual, target, rel_tol=0, abs_tol=ATOL)):
                raise ValueError(f"{asset} {tag} VQX={actual!r}, reference={target!r}, abs_tol={ATOL}")
        compared[asset] = {"sources": samples[asset], "reference": expected[asset], "vqx": values}
    if compared.keys() != samples.keys():
        raise ValueError(f"missing observations for {samples.keys() - compared.keys()}")
    return compared


def benchmark(folder, model_dir, reference, paired_pairs=0):
    versions = runtime_versions()
    import onnxruntime as ort
    from vqx.engine import detect_wd, scan

    for name, expected_digest in MODEL_SHA256.items():
        if sha256(model_dir / name) != expected_digest:
            raise ValueError(f"{name} does not match the pinned WD SwinV2 v3 snapshot")
    images, manifest = folder / "images", folder / "manifest.jsonl"
    samples = make_samples(images)
    assets, sources = scan(images, manifest)
    if (assets, sources) != (2, 3) or len(samples) != 2:
        raise ValueError(f"expected 2 unique assets across 3 paths, scan returned {(assets, sources)}")
    scores, feeds, times = run_reference(reference, model_dir, images, samples)

    output = folder / "observations.jsonl"
    start = perf_counter()
    counts = detect_wd(manifest, output, model_dir=model_dir)
    times["vqx_full_api"] = (perf_counter() - start) * 1000
    if counts != (assets, 0):
        raise ValueError(f"detect_wd returned {counts}, expected {(assets, 0)}")
    content = output.read_bytes()
    compared = compare_rows(content, samples, scores)

    # Inspect only the repeat. The timed API call uses the original ORT method.
    observed_feeds = Counter()
    real_run = ort.InferenceSession.run

    def check_run(session, output_names, input_feed, *args, **kwargs):
        check_cpu(session)
        batch = input_feed[session.get_inputs()[0].name]
        observed_feeds.update(fingerprint(tensor) for tensor in batch)
        return real_run(session, output_names, input_feed, *args, **kwargs)

    repeat = folder / "repeat.jsonl"
    with patch.object(ort.InferenceSession, "run", check_run):
        if detect_wd(manifest, repeat, model_dir=model_dir) != counts or repeat.read_bytes() != content:
            raise ValueError("the repeated detect_wd call produced different counts or JSONL bytes")
    if observed_feeds != Counter(feeds.values()):
        raise ValueError(f"repeat ONNX inputs differ from Tagger.prep_array: {observed_feeds} vs {feeds}")
    paired = None
    if paired_pairs:
        walls = {detect_wd: [], reference_full_call: []}
        for cycle in range(paired_pairs):
            order = (detect_wd, reference_full_call) if cycle % 2 == 0 else (reference_full_call, detect_wd)
            for function in order:
                start = perf_counter()
                if function is detect_wd:
                    if detect_wd(manifest, output, model_dir=model_dir) != counts:
                        raise ValueError("a paired detect_wd call returned different counts")
                else:
                    function(reference, model_dir, images, samples)
                walls[function].append((perf_counter() - start) * 1000)
        ratios = [vqx / reference for vqx, reference in zip(walls[detect_wd], walls[reference_full_call], strict=True)]
        paired = {"vqx_wall_ms": [round(ms, 3) for ms in walls[detect_wd]],
                  "reference_wall_ms": [round(ms, 3) for ms in walls[reference_full_call]],
                  "ratio": [round(ratio, 4) for ratio in ratios],
                  "ratio_median": round(statistics.median(ratios), 4)}
    return {
        "versions": versions,
        "provider": "CPUExecutionProvider", "execution_mode": "sequential",
        "intra_op_threads": THREADS, "inter_op_threads": THREADS,
        "model_dir": str(model_dir), "model_sha256": MODEL_SHA256, "reference_sha256": sha256(reference),
        "assets": assets, "sources": sources, "ok": counts[0], "errors": counts[1],
        "atol": ATOL, "rtol": 0,
        "max_abs_error": max(abs(row["vqx"][tag] - row["reference"][tag])
                             for row in compared.values() for tag in TAGS),
        "matching_input_tensors": sum(observed_feeds.values()), "repeat_byte_equal": True,
        "observations_sha256": hashlib.sha256(content).hexdigest(), "per_asset": compared,
        "wall_ms": {name: round(ms, 3) for name, ms in times.items()},
        **({"paired_full_calls": paired} if paired else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, default=SNAPSHOT, help="directory with the pinned ONNX and CSV")
    parser.add_argument("--reference", type=Path, default=REFERENCE, help="local image-triage models.py")
    parser.add_argument("--paired-full-calls", type=int, default=0,
                        help="extra alternating full-call pairs; reports the VQX/reference wall ratio per pair")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    # Limit new native pools before any numerical library is imported.
    os.environ.update(cpu_environment())
    cpus = None
    if hasattr(os, "sched_setaffinity"):
        cpus = sorted(os.sched_getaffinity(0))[:THREADS]
        if len(cpus) != THREADS:
            parser.error(f"the benchmark needs {THREADS} available logical CPUs")
        os.sched_setaffinity(0, cpus)
    with tempfile.TemporaryDirectory(prefix="vqx-wd-bench-") as scratch:
        report = benchmark(Path(scratch), args.model_dir.resolve(strict=True), args.reference.resolve(strict=True),
                           paired_pairs=args.paired_full_calls)
    print(json.dumps({"cpu_affinity": cpus, **report}, indent=2))


if __name__ == "__main__":
    main()
