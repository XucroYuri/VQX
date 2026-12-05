"""Local CPU inference for WD image tags."""

import csv
import hashlib
import os
import re
import stat
import struct
from collections.abc import Iterator
from functools import lru_cache
from io import BufferedReader, BytesIO, FileIO, StringIO, TextIOWrapper
from math import ceil, gcd
from pathlib import Path
from sys import modules
from types import FunctionType, MethodType, ModuleType

from PIL import Image, ImageFile, __version__ as pillow_version

from .engine import IMAGE_FORMATS, _verified_image


SIGNALS = ("bad_hands", "bad_anatomy", "watermark")
_SIGNAL_NAMES = frozenset(SIGNALS)
_SCORE_TYPES = (int, float)
MODEL_FILES = ("model.onnx", "selected_tags.csv")
THREADS = 2
_PARALLEL_HASH_MIN_BYTES = 32 * 1024 * 1024
_WEIGHT_HASH_FUNCTIONS = hashlib.sha256, hashlib.new, getattr(hashlib, "file_digest", None)
_RGB_REUSE_MIN_PIXELS = 256 * 256
_NATIVE_PIXEL_DECODERS = {"jpeg", "zip", "raw"}
_PILLOW_PLUGINS = {stem.upper(): (f"PIL.{stem}ImagePlugin", f"{stem}ImageFile",
                                  "jpeg_factory" if stem == "Jpeg" else f"{stem}ImageFile")
                   for stem in ("Png", "Jpeg", "WebP", "Gif", "Bmp")}
# Capture the implementations that make same-mode conversion a detached copy.
_RGB_METHODS = {
    name: (method, method.__code__, method.__defaults__) for name, method in vars(Image.Image).items()
    if name in ("convert", "copy", "_new") and type(method) is FunctionType and method.__globals__ is vars(Image)
    and method.__code__.co_name == name and method.__code__.co_filename == Image.__file__
    and (name != "convert" or len(method.__defaults__ or ()) == 5 and method.__defaults__[1] is None)
}


def _parse_vocabulary(data: bytes, _field_limit: int) -> tuple[str, int, tuple[int, ...]]:
    try:
        # ASCII cannot hide a later UTF-8 decoding error behind an earlier CSV error.
        stream = (TextIOWrapper(BytesIO(data), encoding="ascii", newline="") if type(data) is bytes and data.isascii()
                  else StringIO(data.decode("utf-8-sig"), newline=""))
        rows = csv.reader(stream, dialect=csv.excel, strict=True)
        column = max((index for index, name in enumerate(next(rows, ())) if name == "name"), default=-1)
        indices, total, missing = {}, 0, False
        for row in filter(None, rows):
            value = row[column] if 0 <= column < len(row) else None
            if not value:
                missing = True
            elif value in _SIGNAL_NAMES:
                indices[value] = -1 if value in indices else total
            total += 1
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("WD vocabulary must be a UTF-8 CSV file") from exc
    if missing or any(indices.get(name, -1) < 0 for name in SIGNALS):
        raise ValueError("WD vocabulary must contain each quality tag exactly once")
    return hashlib.sha256(data).hexdigest(), total, tuple(indices[name] for name in SIGNALS)


# Include the CSV parser's current field-size limit in the cache key.
_cached_vocabulary = lru_cache(maxsize=4)(_parse_vocabulary)


def validate_saved(asset: str, sources: list[str], result: tuple, *, expected: dict) -> None:
    try:
        payload, index = result
        scores, provenance = payload["scores"], payload["provenance"]
        if (not isinstance(index, int) or not 0 <= index < len(sources) or not isinstance(scores, dict)
                or scores.keys() != _SIGNAL_NAMES or not isinstance(provenance, dict)
                or not all(0.0 <= score <= 1.0 if type(score) is float
                           else type(score) in _SCORE_TYPES and 0 <= score <= 1 for score in scores.values())):
            raise ValueError("bad fields")
        if "input_size" in expected:
            if type(size := provenance["input_size"]) is not int or size <= 0:
                raise ValueError("expected a positive integer input size")
            if expected["input_size"] is None:
                expected = dict(expected, input_size=size)
        # The two numeric provenance fields require exact JSON integer types.
        if provenance != expected or ("intra_op_threads" in expected and type(provenance["intra_op_threads"]) is not int):
            raise ValueError("provenance differs from the batch")
    except (TypeError, KeyError, ValueError) as exc:
        from sqlite3 import DatabaseError

        raise DatabaseError(f"invalid saved WD observation for asset {asset}") from exc


def _model_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"expected a regular WD model file: {path}")
    return path


def _native_pillow_openers(before: dict) -> bool:
    # An earlier format's factory can supply a decoder for a different format.
    for format_name in IMAGE_FORMATS:
        registered = Image.OPEN.get(format_name)
        if before.get(format_name, registered) is not registered:
            return False
        if registered is not None:
            module, _, factory = _PILLOW_PLUGINS.get(format_name, (None, None, None))
            plugin = modules.get(module) if module is not None else None
            if (plugin is None or type(registered) is not tuple or len(registered) != 2
                    or registered[0] is not getattr(plugin, factory, None)
                    or registered[1] is not getattr(plugin, "_accept", None)):
                return False
    return True


def _can_reuse_rgb(image: Image.Image, openers: dict) -> bool:
    format_name = getattr(type(image), "format", None)
    spec = _PILLOW_PLUGINS.get(format_name) if type(format_name) is str and format_name != "GIF" else None
    if spec is None:
        return False
    module, name, _ = spec
    plugin = modules.get(module)
    if (type(image) is not getattr(plugin, name, None) or type(image).__module__ != module or image.mode != "RGB"
            or image.width * image.height < _RGB_REUSE_MIN_PIXELS or not _native_pillow_openers(openers)
            or not _NATIVE_PIXEL_DECODERS.isdisjoint(Image.DECODERS)
            or any(tile[0] in Image.DECODERS for tile in image.tile)):
        return False
    for name in ("convert", "copy", "_new"):
        method = getattr(image, name)
        native, code, defaults = _RGB_METHODS.get(name, (None, None, None))
        if (type(method) is not MethodType or method.__self__ is not image or method.__func__ is not native
                or native.__code__ is not code or native.__defaults__ is not defaults):
            return False
    for method in (Image.Image.load, Image._getdecoder):
        if getattr(method, "__globals__", None) is not vars(Image):
            return False
    for method in (image.load, image.load_prepare, image.load_end,
                   getattr(image, "load_read", image.load), getattr(image, "load_seek", image.load)):
        namespace = getattr(method, "__globals__", None)
        if namespace is not vars(ImageFile) and namespace is not vars(plugin):
            return False
    return all(getattr(method, "__globals__", None) is vars(Image) or
               getattr(method, "__globals__", None) is vars(ImageFile)
               for method in (type(image).__enter__, type(image).__exit__))


def _still_image(data: bytes, *, reuse_rgb: bool = False) -> Image.Image:
    openers = (Image.OPEN.copy() if reuse_rgb and type(Image.OPEN) is dict
               and getattr(Image.open, "__globals__", None) is vars(Image)
               and _NATIVE_PIXEL_DECODERS.isdisjoint(Image.DECODERS) else None)
    with _verified_image(data, still_only=True) as (image, _):
        if openers is not None and _can_reuse_rgb(image, openers):
            image.load()
            if image.mode == "RGB" and not image.readonly:
                # Keep the pixels in a plain image and let the decoder release its stream.
                return image._new(image.im)
        return image.convert("RGB")


def _candidate_bounds(low: float, high: float, retry: bool) -> Iterator[tuple[float, float]]:
    yield low, high
    if retry:
        left, right = struct.unpack("!II", struct.pack("!ff", low, high))
        for left_step, right_step in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            if left + left_step >= 0:
                yield struct.unpack("!ff", struct.pack("!II", left + left_step, right + right_step))


def _matching_bicubic_box(
    side: int, size: int, first: int, last: int, start: int, stop: int, low: float, high: float,
    *, retry: bool = False,
) -> tuple[float, float] | None:
    """Return the first candidate box with identical native integer taps."""
    # Same-row impulses are farther apart than the union of the two tap ranges.
    width = stop - start
    rows = min(width, (4 * side + size - 1) // size + 8)
    alignment = size // gcd(side, size)
    alignment //= alignment & -alignment
    prefix = (last + alignment - 1) // alignment * alignment
    # Retain the original origin, exact box width and support at the right edge.
    end = prefix * side / size
    extent = max(stop, min(side, ceil(end + 2 * side / size)))
    if extent * rows > 8 * 1024 * 1024 or width * rows > 1024 * 1024:
        return None
    bicubic = Image.Resampling.BICUBIC
    with Image.new("I", (extent, rows)) as impulses:
        pixels = impulses.load()
        for index in range(width):
            pixels[start + index, index % rows] = 1 << 22
        reference = impulses.resize((prefix, rows), bicubic, box=(0, 0, end, rows))
        expected = reference.crop((first, 0, last, rows)).tobytes()
        strip = impulses.crop((start, 0, stop, rows))
        count = last - first
        for left, right in _candidate_bounds(low, high, retry and count == 2 and width <= 512):
            if 0 <= left < right <= width:
                with strip.resize((count, rows), bicubic, box=(left, 0, right, rows)) as local:
                    if local.tobytes() == expected:
                        return left, right
    return None


@lru_cache(maxsize=64)
def _padded_box(side: int, size: int, length: int, white: bool) -> tuple[int, int, int, int, float, float] | None:
    common = gcd(side, size)
    numerator, denominator = side // common, size // common
    if side * denominator > 2**24:
        return None
    offset = (side - length) // 2
    # Darkening only negative-weight taps cannot lower saturated white.
    saturated = numerator <= 64 * denominator and white
    pitch, margin = 2 * numerator, (3 if saturated else 5) * numerator
    first = max(0, ((2 * offset + 1) * denominator - margin + pitch - 1) // pitch)
    last = min(size, ((2 * (offset + length) - 1) * denominator + margin) // pitch)
    odd = denominator // (denominator & -denominator)
    while (size - (last - first)) * side >= 4096:
        # Retain the full two-step filter support around each sampled center.
        units = 2 * denominator
        start = max(0, (2 * first - 3) * numerator // units)
        stop = min(side, ((2 * last + 3) * numerator + units - 1) // units)
        low = (first * numerator - start * denominator) / denominator
        high = (last * numerator - start * denominator) / denominator
        bounds = (low, high) if odd == 1 else _matching_bicubic_box(
            side, size, first, last, start, stop, low, high, retry=True,
        )
        if bounds is not None:
            return first, last - first, start, stop, *bounds
        if not (first % odd or last % odd):
            break
        # Align to the odd factor before the one possible retry.
        first, last = first // odd * odd, (last + odd - 1) // odd * odd
    return None


def _resize_padded_axis(image: Image.Image, side: int, size: int, *, horizontal: bool) -> Image.Image | None:
    length = image.width if horizontal else image.height
    if horizontal and (side > 2**24 or size * side < 4096):
        return None
    bicubic = Image.Resampling.BICUBIC
    nearest = Image.Resampling.NEAREST
    row = Image.new("RGB", (side, 1), "white").resize((size, 1), bicubic)
    colors = row.getcolors(1)
    padding = colors[0][1] if colors else None
    white = padding == (255, 255, 255)
    box = _padded_box(side, size, length, white) if colors and side >= 2 * size and 4 * length <= 3 * side else None
    if box is None and horizontal:
        return None
    first, count, start, stop, low, high = box or (0, size, 0, side, 0, side)
    offset = (side - length) // 2 - start
    if horizontal:
        strip = Image.new("RGB", (stop - start, side), "white")
        strip.paste(image, (offset, 0))
        # Pillow can reorder a two-axis resize when the strip is tall.
        strip = strip.resize((count, side), bicubic, box=(low, 0, high, side))
        strip = strip.resize((count, size), bicubic)
    else:
        dimensions = (size, stop - start)
        strip = Image.new("RGB", dimensions, padding) if colors else row.resize(dimensions, nearest)
        strip.paste(image, (0, offset))
        del image
        if box is None:
            return strip.resize((size, size), bicubic)
        strip = strip.resize((size, count), bicubic, box=(0, low, size, high))
    if white:
        # The verified white row and the vertical reference use the same filter.
        result = Image.new("RGB", (size, size), padding)
    else:
        result = Image.new("RGB", (1, side), padding).resize((1, size), bicubic).resize((size, size), nearest)
    result.paste(strip, (first, 0) if horizontal else (0, first))
    return result


def _resize_wd(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    side = max(width, height)
    if width != height:
        limit = Image.MAX_IMAGE_PIXELS
        if limit is not None and side * side > 2 * limit:
            raise ValueError("image exceeds the WD square canvas limit")
        narrow = side >= 2 * max(min(width, height), size)
        landscape = (width > height and width >= 256 and width != size
                     and (width >= 2 * size or 4 * height <= 3 * width))
        portrait = height >= 2 * size and 4 * width <= 3 * height
        if (image.mode == "RGB" and (landscape or portrait)) or narrow:
            horizontal = height == side
            result = _resize_padded_axis(
                image if horizontal else image.resize((size, height), Image.Resampling.BICUBIC),
                side, size, horizontal=horizontal,
            )
            if result is not None:
                return result
        canvas = Image.new("RGB", (side, side), "white")
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        if side == size:
            return canvas
        image = canvas
    return image.resize((size, size), Image.Resampling.BICUBIC)


def _bgr_tensor(image: Image.Image, np, *, owned: bool = False):
    pixels = np.frombuffer(image.tobytes("raw", "BGR"), dtype=np.uint8)
    if owned and type(image) is Image.Image and type(np) is ModuleType and type(pixels) is vars(np).get("ndarray"):
        width, height = image.size
        del image
        return pixels.astype(np.float32).reshape(1, height, width, 3)
    return pixels.astype(np.float32).reshape(1, image.height, image.width, 3)


def _open_session(ort, weights: bytes, threads: int):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = THREADS
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    try:
        return ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError("could not load WD weights as a local ONNX model") from exc


def _can_overlap_weight_hash() -> bool:
    try:
        return len(os.sched_getaffinity(0)) > 1
    except (AttributeError, OSError):
        return False


def _overlap_sha256(data, operation, *args):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            pending = worker.submit(hashlib.sha256, data)
        except RuntimeError:
            return None
        try:
            result = operation(*args)
        finally:
            digest = pending.result().hexdigest()
    return result, digest


def _stream_weight_digest(path: Path):
    with path.open("rb") as stream:
        metadata = os.fstat(stream.fileno())
        midpoint = metadata.st_size // 2
        # Below the old cutoff, only extend the split to standard regular-file readers and hashes.
        can_split = not (midpoint < _PARALLEL_HASH_MIN_BYTES) or (
            type(metadata) is os.stat_result and midpoint >= _PARALLEL_HASH_MIN_BYTES // 2 and stat.S_ISREG(metadata.st_mode)
            and type(stream) is BufferedReader and not vars(stream) and type(stream.raw) is FileIO
            and vars(stream.raw).keys() <= {"name"} and hashlib.sha256 is _WEIGHT_HASH_FUNCTIONS[0]
            and hashlib.new is _WEIGHT_HASH_FUNCTIONS[1] and hashlib.file_digest is _WEIGHT_HASH_FUNCTIONS[2]
        )
        if not can_split or not _can_overlap_weight_hash():
            return hashlib.file_digest(stream, "sha256").hexdigest(), None

        digest = hashlib.sha256()
        block = memoryview(bytearray(256 * 1024))
        # Split on a read boundary to keep the suffix reads aligned.
        midpoint = midpoint - midpoint % len(block) or midpoint
        remaining = midpoint
        while remaining and (size := stream.readinto(block[:remaining])):
            digest.update(block[:size])
            remaining -= size
        if remaining:
            return digest.hexdigest(), None
        prefix = digest.copy()
        while size := stream.readinto(block):
            digest.update(block[:size])
    return digest.hexdigest(), (midpoint, prefix)


class WDModel:
    """Identify a local model and its runtime for detection and replay."""

    def __init__(
        self, model_dir: Path, *, read_weights: bool = False, weights_sha256: str | None = None, threads: int = THREADS,
        _stateless: bool = False,
    ):
        if type(threads) is not int or not 1 <= threads <= 2**31 - 1:
            raise ValueError("--threads must be a positive 32-bit integer")
        digest = None
        if weights_sha256 is not None:
            match = re.fullmatch(r"(?:sha256:)?([a-fA-F0-9]{64})", weights_sha256) if isinstance(weights_sha256, str) else None
            if match is None:
                raise ValueError("--weights-sha256 requires a 64-digit hexadecimal SHA-256 digest")
            digest = match[1].lower()
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as exc:
            raise ValueError("wd-tags needs NumPy and ONNX Runtime; install vqx[wd] or use a local model environment") from exc

        weights_path, tags_path = (model_dir / name for name in MODEL_FILES)
        vocabulary = _model_file(tags_path).read_bytes()
        parse = _cached_vocabulary if len(vocabulary) <= 1024 * 1024 else _parse_vocabulary
        vocabulary_digest, self.tag_count, self.signal_indices = parse(vocabulary, csv.field_size_limit())

        self.weights = self._session = self._weight_prefix = None
        if digest is None:
            path = _model_file(weights_path)
            if read_weights or _stateless:
                self.weights = path.read_bytes()
                # No supplied digest to check. Hash and load the same immutable bytes.
                startup = (_overlap_sha256(self.weights, _open_session, ort, self.weights, threads)
                           if _stateless and len(self.weights) >= _PARALLEL_HASH_MIN_BYTES and _can_overlap_weight_hash() else None)
                self._session, digest = startup or (None, hashlib.sha256(self.weights).hexdigest())
            else:
                digest, self._weight_prefix = _stream_weight_digest(path)
        self._weights_path = weights_path
        self._weights_digest = digest
        self.np, self.ort = np, ort
        self.provenance = {
            "model": f"sha256:{digest}", "vocabulary": f"sha256:{vocabulary_digest}",
            "preprocess": "wd-white-pad-bicubic-bgr/v1", "input_size": None,
            "runtime": f"onnxruntime/{ort.__version__}", "provider": "CPUExecutionProvider",
            "intra_op_threads": threads, "pillow": pillow_version, "numpy": np.__version__,
        }
        self.settings = ["wd-tags/v1", self.provenance, Image.MAX_IMAGE_PIXELS, ImageFile.LOAD_TRUNCATED_IMAGES]

    def load(self) -> "WDTagger":
        try:
            return WDTagger(self)
        finally:
            self.weights = self._session = None

    def verified_weights(self) -> bytes:
        if self.weights is not None:
            return self.weights
        data = _model_file(self._weights_path).read_bytes()
        matches = None
        if self._weight_prefix is not None:
            offset, prefix = self._weight_prefix
            if (offset <= len(data) and (offset >= _PARALLEL_HASH_MIN_BYTES
                    or type(data) is bytes and hashlib.sha256 is _WEIGHT_HASH_FUNCTIONS[0])
                    and _can_overlap_weight_hash()):
                view = memoryview(data)
                tail = prefix.copy()
                # Validate the reread prefix before trusting its saved SHA-256 state.
                checked = _overlap_sha256(view[:offset], tail.update, view[offset:])
                if checked is not None:
                    matches = checked[1] == prefix.hexdigest() and tail.hexdigest() == self._weights_digest
        if matches is None:
            matches = hashlib.sha256(data).hexdigest() == self._weights_digest
        if not matches:
            raise ValueError("WD weights changed since the batch was identified or do not match --weights-sha256")
        return data


class WDTagger:
    def __init__(self, model_dir: Path | WDModel):
        model = WDModel(model_dir, _stateless=True) if isinstance(model_dir, Path) else model_dir
        session = model._session
        if session is None:
            session = _open_session(model.ort, model.verified_weights(), model.provenance["intra_op_threads"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("expected one WD model input and one output")
        shape = inputs[0].shape
        if (inputs[0].type != "tensor(float)" or len(shape) != 4 or shape[1] != shape[2]
                or not isinstance(shape[1], int) or shape[1] <= 0 or shape[3] != 3):
            raise ValueError("expected a square float32 NHWC WD model input")
        if (outputs[0].type != "tensor(float)" or len(outputs[0].shape) != 2
                or outputs[0].shape[1] != model.tag_count):
            raise ValueError("WD output width must match selected_tags.csv")

        self._session, self._np = session, model.np
        self._input_name, self._size = inputs[0].name, shape[1]
        self._tag_count = model.tag_count
        self._signal_indices = dict(zip(SIGNALS, model.signal_indices, strict=True))
        self.provenance = {**model.provenance, "input_size": self._size}

    def observe(self, data: bytes) -> dict[str, float]:
        batch = _bgr_tensor(_resize_wd(_still_image(data, reuse_rgb=True), self._size), self._np, owned=True)
        try:
            prediction, = self._session.run(None, {self._input_name: batch})
        except Exception as exc:
            raise ValueError(f"WD inference failed: {exc}") from exc
        if prediction.shape != (1, self._tag_count):
            raise ValueError("WD returned an unexpected score shape")
        signals = {tag: float(prediction[0, index]) for tag, index in self._signal_indices.items()}
        if not all(0 <= value <= 1 for value in signals.values()):
            raise ValueError("WD returned a score outside [0, 1]")
        return signals
