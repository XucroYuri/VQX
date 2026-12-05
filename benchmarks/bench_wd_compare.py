"""Compare WD preprocessing and model timings with the local image-triage tagger."""

import argparse
import hashlib
import json
from importlib import import_module
from inspect import signature
import os
import sys
import tempfile
from functools import partial
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

from bench_common import scheduled_samples, summarize, time_call
from bench_engine import noise
from bench_replay import current, engine_comparison
from bench_wd import (
    MODEL_SHA256, REFERENCE, SNAPSHOT, TAGS, THREADS, cpu_environment, fingerprint, make_samples, reference_module,
    sha256, time_inference,
)


def clear_geometry_caches(*versions) -> None:
    for version in versions:
        cache = getattr(version, "_padded_box", None)
        if cache is not None:
            cache.cache_clear()


def time_prepare(before, after, reference, path: Path, repeats: int, *, cold_geometry: bool = False) -> dict:
    import numpy as np
    from PIL import Image

    image = Image.open(path)
    image.load()
    try:
        width, height = image.size
        def former_resize(rgb: Image.Image, size: int):
            side = max(rgb.size)
            if rgb.width != rgb.height:
                canvas = Image.new("RGB", (side, side), "white")
                canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
                rgb = canvas
            return rgb.resize((size, size), Image.Resampling.BICUBIC)

        def former_tensor(rgb, numpy):
            return numpy.ascontiguousarray(numpy.asarray(rgb, dtype=numpy.float32)[None, :, :, ::-1])

        def prepare(version):
            resize = getattr(version, "_resize_wd", former_resize)
            pack = getattr(version, "_bgr_tensor", former_tensor)
            if "owned" in signature(pack).parameters:
                return lambda: pack(resize(image.convert("RGB"), 448), np, owned=True)
            return lambda: pack(resize(image.convert("RGB"), 448), np)

        preparations = {
            "before": prepare(before),
            "current": prepare(after),
            "image_triage": lambda: np.stack([reference.Tagger.prep_array(image)]),
        }
        orders = tuple(permutations(preparations))
        expected = fingerprint(preparations["before"]())
        samples = {name: [] for name in preparations}
        rounds = (orders[index % len(orders)] for index in range(repeats + 1))
        for name, durations in scheduled_samples(samples, rounds):
            if cold_geometry:
                clear_geometry_caches(before, after)
            batch, elapsed = time_call(preparations[name])
            if batch.shape != (1, 448, 448, 3) or fingerprint(batch) != expected:
                raise ValueError(f"{name} preprocessing diverged for {path.name}")
            durations.append(elapsed)
        return {"source_size": [width, height], "tensor_sha256": expected[-1], "byte_equal": True,
                "samples": {name: summarize(times) for name, times in samples.items()}}
    finally:
        image.close()


def run_inference(function, count: int) -> tuple[dict, list, object]:
    return time_inference(function, count, clock=perf_counter_ns)


def compare(folder: Path, before, model_dir: Path, ref_path: Path, prep_repeats: int, repeats: int,
            panorama_width: int, portrait_height: int | None = None, *, cold_geometry: bool = False,
            short_side: int = 24) -> dict:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, __version__ as pillow_version
    from vqx import wd

    source = sha256(ref_path)
    reference = reference_module(ref_path)
    if {name: sha256(model_dir / name) for name in MODEL_SHA256} != MODEL_SHA256:
        raise ValueError("the comparison requires the pinned FP32 WD and vocabulary")
    images, manifest = folder / "images", folder / "manifest.jsonl"
    make_samples(images)
    if portrait_height is None:
        noise((panorama_width, short_side), 41).save(images / "panorama.png", compress_level=1)
    else:
        noise((short_side, portrait_height), 41).save(images / "portrait.png", compress_level=1)
    if current.scan(images, manifest) != (3, 4):
        raise ValueError("expected three unique stills and one duplicate")
    entries = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    input_paths = [images / row["sources"][0] for row in entries]
    before_wd = import_module(f"{before.__package__}.wd")
    prepared = {path.name: time_prepare(before_wd, wd, reference, path, prep_repeats, cold_geometry=cold_geometry)
                for path in input_paths}

    def run_reference():
        tagger = reference.Tagger(str(model_dir / "model.onnx"), str(model_dir / "selected_tags.csv"),
                                  threads=THREADS, use_cuda=False)
        indices = [tagger.names.index(tag) for tag in TAGS]
        outputs = []
        for path in input_paths:
            with Image.open(path) as image:
                output = tagger.run([tagger.prep_array(image)])[0]
            outputs.append({tag: float(output[index]) for tag, index in zip(TAGS, indices, strict=True)})
        return outputs

    def run_vqx(version, observations):
        if version.detect_wd(manifest, observations, model_dir=model_dir) != (3, 0):
            raise ValueError("VQX did not complete all three stills")
        content = observations.read_bytes()
        rows = [json.loads(line) for line in content.splitlines()]
        if [row["asset"] for row in rows] != [entry["asset"] for entry in entries]:
            raise ValueError("VQX changed asset order")
        return content, [row["value"] for row in rows]

    versions = {"before": before, "current": current}
    orders = tuple(permutations((*versions, "image_triage")))
    evidence, jsonl = None, None
    samples = {label: [] for label in orders[0]}
    for index in range(repeats):
        for name in orders[index % len(orders)]:
            if cold_geometry:
                clear_geometry_caches(before_wd, wd)
            call = run_reference
            if name in versions:
                observations = folder / f"report-{index}-{name}.jsonl"
                if os.path.lexists(observations):
                    raise ValueError(f"comparison output already exists: {observations}")
                call = partial(run_vqx, versions[name], observations)
            timing, runs, result = run_inference(call, len(entries))
            if name in versions:
                content, result = result
                if jsonl is not None and jsonl != content:
                    raise ValueError("VQX implementations emitted different JSONL bytes")
                jsonl = content
            vectors = []
            for path, (_, tensor, prediction) in zip(input_paths, runs, strict=True):
                if prediction.shape != (1, 10861) or not np.isfinite(prediction).all():
                    raise ValueError("unexpected WD score shape or nonfinite values")
                prepared_input = fingerprint(tensor)
                if prepared_input[-1] != prepared[path.name]["tensor_sha256"]:
                    raise ValueError(f"{name} ran on a different tensor for {path.name}")
                vectors.append((prepared_input, fingerprint(prediction)))
            candidate = (result, vectors)
            if evidence is not None and evidence != candidate:
                raise ValueError(f"{name} changed a prepared tensor, selected score or full ONNX output")
            evidence = candidate
            samples[name].append(timing)
        print(f"Verified inference order {index + 1}/{repeats}: {orders[index % len(orders)]}", file=sys.stderr, flush=True)
    if sha256(ref_path) != source:
        raise ValueError("reference source changed during benchmark")
    return {
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "onnxruntime": ort.__version__, "pillow": pillow_version},
        "reference_sha256": source, "model_sha256": MODEL_SHA256, "assets": len(entries), "sources": 4,
        "prepared_in_memory": prepared, "prep_repeats": prep_repeats, "inference_repeats": repeats,
        "cold_geometry": cold_geometry,
        "verified": {"vqx_jsonl_sha256": hashlib.sha256(jsonl).hexdigest(), "bitwise_equal_input_and_output": True,
                     "score_vectors": [score[-1] for _, score in evidence[1]], "selected_scores": evidence[0]},
        "inference": {name: {metric: summarize([sample[metric] for sample in runs]) for metric in runs[0]}
                      for name, runs in samples.items()},
        "scope": "CPUExecutionProvider, 2 intra-op and 2 inter-op threads, batch size one. Generated valid stills only. "
                 "Preparation timings start with a decoded PIL image and include RGB conversion and contiguous tensor "
                 "creation. Each inference call starts a fresh session. VQX also verifies model and source bytes, "
                 "validates decoding, and publishes JSONL. The image-triage path opens the model by filename and "
                 "returns probabilities. VQX writes each call to a fresh path and times JSONL readback and parsing. "
                 "Model files are hash-checked before timing. OS cache and system load are uncontrolled.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-package", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=SNAPSHOT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--temp-dir", type=Path)
    parser.add_argument("--prep-repeats", type=int, default=24)
    parser.add_argument("--cold-geometry", action="store_true", help="clear VQX's geometry cache before each timed call")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--panorama-width", type=int, default=12000)
    parser.add_argument("--portrait-height", type=int, help="use a narrow portrait instead of a wide panorama")
    parser.add_argument("--short-side", type=int, default=24, help="short side of the generated portrait or panorama")
    args = parser.parse_args()
    tall_side = args.panorama_width if args.portrait_height is None else args.portrait_height
    if min(args.prep_repeats, args.repeats) < 1 or tall_side < 24:
        parser.error("measurement counts must be positive and the long side at least 24")
    if not 1 <= args.short_side <= tall_side:
        parser.error("short side must be positive and at most the long side")
    with engine_comparison(args.baseline_package) as (versions, hashes):
        os.environ.update(cpu_environment())
        with tempfile.TemporaryDirectory(prefix="vqx-wd-compare-", dir=args.temp_dir) as temporary:
            result = compare(Path(temporary), versions["before"], args.model_dir.resolve(strict=True),
                             args.reference.resolve(strict=True), args.prep_repeats, args.repeats,
                             args.panorama_width, args.portrait_height, cold_geometry=args.cold_geometry,
                             short_side=args.short_side)
    print(json.dumps({"source_sha256": hashes, "cpu_affinity": sorted(os.sched_getaffinity(0)), **result}, indent=2))


if __name__ == "__main__":
    main()
