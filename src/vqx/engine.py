"""Scan image bytes and produce one CPU dimensions observation per asset."""

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from io import BytesIO
from json.encoder import encode_basestring
from pathlib import Path

ManifestEntry = tuple[str, Path, list[str]]
Result = tuple[int, int, int] | tuple[dict, int]
ResultValidator = Callable[[str, list[str], "Result"], None]

IMAGE_SUFFIXES = (".png", ".apng", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
ASSET_ID = re.compile(r"sha256:[0-9a-f]{64}")
_JSON_WHITESPACE = re.compile(r"[ \t\r\n]*").match
_encode_record = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode


@contextmanager
def _jsonl_output(path: Path) -> Iterator[Callable[[str], int]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", errors="backslashreplace", newline="\n",
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream.file.write
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _image_paths(root: Path) -> Iterator[tuple[str, str]]:
    directories = [(str(root), "")]
    while directories:
        directory, prefix = directories.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if entry.is_dir(follow_symlinks=False):
                    directories.append((entry.path, prefix + name + "/"))
                elif name.lower().endswith(IMAGE_SUFFIXES):
                    # Path's suffix rules for leading dots differ across Python versions.
                    has_suffix = not name.startswith(".") or Path(name).suffix.lower() in IMAGE_SUFFIXES
                    if has_suffix and entry.is_file(follow_symlinks=False):
                        yield entry.path, prefix + name


def _relative_source(value: object) -> bool:
    if not isinstance(value, str) or not value or "\0" in value:
        return False
    if os.name == "posix":
        if "/" not in value:
            return value not in (".", "..")
        if not value.startswith((".", "/")) and "/.." not in value:
            return True
        parts = value.split("/")
        return bool(parts[0]) and ".." not in parts and len(parts) > parts.count("") + parts.count(".")
    path = Path(value)
    return bool(path.parts) and not path.anchor and ".." not in path.parts


def _posix_source_paths(base: str, name: str) -> tuple[str, str, str, str]:
    # The Path base can end in a slash only at a root. Normalize only the source.
    nested = "/" in name
    if not nested and type(name) is type(base) is str:
        return (f"{base}/{name}" if base and base[-1] != "/" else base + name, base, name, name)
    relative = os.path.normpath(name) if nested else name
    subdirectory, _, leaf = relative.rpartition("/")
    prefix = base + "/" if base and not base.endswith("/") else base
    return prefix + relative, prefix + subdirectory if subdirectory else base, leaf, relative


def _invalid_json_constant(token: str) -> None:
    raise ValueError(f"{token} is outside the JSON number syntax")


def _listed_paths(root: Path, source_list: Path, output: Path) -> Iterator[tuple[str | Path, str]]:
    try:
        source_list = source_list.resolve(strict=True)
        if source_list == output:
            raise ValueError("the manifest output would overwrite the source list")
        if not source_list.is_file():
            raise ValueError("expected a regular source list file")
        with source_list.open(encoding="utf-8") as stream:
            names = json.load(stream, parse_constant=_invalid_json_constant)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"{source_list}: {exc}") from exc
    if not isinstance(names, list):
        raise ValueError(f"{source_list}: expected a JSON array of relative source paths")

    posix = os.name == "posix"
    base, protected = (str(root), str(output)) if posix else (root, output)
    seen: set[str | Path] = set()
    checked_parents = {base}
    for index, name in enumerate(names, start=1):
        try:
            if not _relative_source(name):
                raise ValueError("expected a relative source path within root")
            if posix:
                path, parent, _, relative = _posix_source_paths(base, name)
            else:
                relative = Path(name)
                path = root / relative
                parent = path.parent
            if path in seen:
                continue
            if path == protected:
                raise ValueError("the manifest output would overwrite a listed source")
            if parent not in checked_parents:
                directory = Path(parent)
                if directory.resolve(strict=True) != directory:
                    raise ValueError(f"source parent passes through a symbolic link: {relative}")
                checked_parents.add(parent)
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise ValueError(f"expected a regular source file without a symbolic link: {relative}")
        except (OSError, ValueError, RuntimeError) as exc:
            raise ValueError(f"{source_list}: source {index}: {exc}") from exc
        seen.add(path)
        yield path, relative if posix else path.relative_to(root).as_posix()


def scan(directory: Path, output: Path, *, sources: Path | None = None) -> tuple[int, int]:
    _, _, assets, _ = _scan_manifest(directory, output, sources)
    return len(assets), sum(map(len, assets.values()))


def scan_batch(directory: Path, output: Path, *, sources: Path | None = None) -> str:
    """Publish a manifest and return its dimensions Job/v1 batch ID."""
    manifest, relative_root, assets, ordered = _scan_manifest(directory, output, sources)
    from .state import _batch_key

    manifest_root = manifest.resolve(strict=True).parent / relative_root
    key, _ = _batch_key(((f"sha256:{digest.hex()}", manifest_root, assets[digest]) for digest in ordered), None)
    return f"sha256:{key}"


def _scan_manifest(directory: Path, output: Path, sources: Path | None) -> tuple[Path, str, dict[bytes, list[str]], list[bytes]]:
    root = directory.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"expected an image directory, got {directory}")
    output = output.resolve()
    if output.is_relative_to(root) and output.suffix.lower() in IMAGE_SUFFIXES:
        raise ValueError("the manifest output would be an image input in this directory")

    paths = _image_paths(root) if sources is None else _listed_paths(root, sources, output)
    assets: dict[bytes, list[str]] = {}
    buffer = memoryview(bytearray(256 * 1024))
    for path, source in paths:
        digest = hashlib.sha256()
        with open(path, "rb", buffering=0) as stream:
            while length := stream.readinto(buffer):
                digest.update(buffer[:length])
        assets.setdefault(digest.digest(), []).append(source)
    del buffer

    relative_root = Path(os.path.relpath(root, output.parent)).as_posix()
    return output, relative_root, assets, _write_manifest(output, relative_root, assets)


def _write_manifest(output: Path, root: str, assets: dict[bytes, list[str]]) -> list[bytes]:
    fields = f',"root":{encode_basestring(root)},"sources":['
    ordered = sorted(assets)
    with _jsonl_output(output) as write:
        for digest in ordered:
            names = assets[digest]
            names.sort()
            names_json = encode_basestring(names[0]) if len(names) == 1 else ",".join(map(encode_basestring, names))
            write(f'{{"schema":"Manifest/v1","asset":"sha256:{digest.hex()}"{fields}{names_json}]}}\n')
    return ordered


def _decode_json(text: str, raw_decode: Callable[[str, int], tuple[object, int]]) -> object:
    # Keep the standard wrapper depth at the Python 3.11 recursion boundary.
    value, end = raw_decode(text, 0 if text.startswith("{") else _JSON_WHITESPACE(text).end())
    length = len(text)
    if end != length and (end + 1 != length or text[end] != "\n"):
        end = _JSON_WHITESPACE(text, end).end()
        if end != length:
            raise json.JSONDecodeError("Extra data", text, end)
    return value


def _manifest_entries(manifest: Path) -> Iterator[ManifestEntry]:
    seen: set[str] = set()
    join_root = lru_cache(maxsize=256)(manifest.parent.joinpath)
    raw_decode = json.JSONDecoder(parse_constant=_invalid_json_constant).raw_decode
    with manifest.open("rb") as stream:
        for line in stream:
            try:
                row = _decode_json(line.decode("utf-8"), raw_decode)
                if not isinstance(row, dict) or row.get("schema") != "Manifest/v1":
                    raise ValueError("expected schema Manifest/v1")
                asset = row.get("asset")
                if not isinstance(asset, str) or not ASSET_ID.fullmatch(asset):
                    raise ValueError("expected a sha256 asset ID with 64 lowercase hex digits")
                if asset in seen:
                    raise ValueError(f"duplicate asset {asset}")
                root = row.get("root")
                if not isinstance(root, str) or not root or "\0" in root:
                    raise ValueError("expected a nonempty root path")
                sources = row.get("sources")
                if not isinstance(sources, list) or not sources or not (
                    _relative_source(sources[0]) if len(sources) == 1 else all(map(_relative_source, sources))
                ):
                    raise ValueError("expected sources to list relative paths within root")
            except (ValueError, RecursionError) as exc:
                # Each earlier accepted line added exactly one distinct asset.
                raise ValueError(f"{manifest}:{len(seen) + 1}: {exc}") from exc
            del line, row
            seen.add(asset)
            yield asset, join_root(root), sources


def _detection_entries(
    manifest: Path, output: Path, state_paths: set[Path], *, source_root: Path | None = None,
) -> Iterator[ManifestEntry]:
    protected_names = {output.name} | {path.name for path in state_paths}

    @lru_cache(maxsize=256)
    def parent_in_scope(parent: str) -> bool:
        return Path(parent).resolve().is_relative_to(source_root)

    posix = os.name == "posix"
    for asset, root, sources in _manifest_entries(manifest):
        base = str(root) if posix and root.parts else ""
        for name in sources:
            if posix:
                path, parent, leaf, _ = _posix_source_paths(base, name)
                unprotected = leaf not in protected_names
                try:
                    plain_leaf = not stat.S_ISLNK(os.lstat(path).st_mode)
                except (OSError, UnicodeError) as exc:
                    if unprotected and source_root is None and isinstance(exc, UnicodeError):
                        raise
                else:
                    # Scoped checks touch the parent cache for every plain leaf.
                    if plain_leaf and (source_root is None or parent_in_scope(parent)) and unprotected:
                        continue
            destination = (Path(path) if posix else root / name).resolve()
            if destination == output:
                raise ValueError("the observation output would overwrite a source image")
            if destination in state_paths:
                raise ValueError("a SQLite state file would overwrite a source image")
            if source_root is not None and not destination.is_relative_to(source_root):
                raise ValueError(f"source is outside the allowed directory: {name}")
        yield asset, root, sources


@contextmanager
def _verified_image(data: bytes, *, still_only: bool = False):
    from PIL import Image

    try:
        with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as image:
            size = image.size
            animated = still_only and getattr(image, "is_animated", False)
            image.verify()
        if not animated:
            # verify() leaves the original decoder unusable for pixel reads.
            with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as image:
                yield image, size
            return
    except Image.DecompressionBombError as exc:
        raise ValueError("image exceeds the Pillow decoding limit") from exc
    except Exception as exc:
        raise ValueError("image data is invalid, incomplete or unsupported") from exc
    raise ValueError("wd-tags requires a still image")


def _pixel_size(data: bytes) -> tuple[int, int]:
    from PIL import ImageSequence

    with _verified_image(data) as (image, size):
        for frame in ImageSequence.Iterator(image):
            frame.load()
        return size


def _matching_bytes(asset: str, root: Path, sources: list[str]) -> tuple[bytes, int]:
    failures = []
    for name in sources:
        path = root / name
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                failures.append(f"{name} is no longer a regular file")
                continue
            data = path.read_bytes()
        except OSError as exc:
            failures.append(f"{name} could not be read ({type(exc).__name__})")
            continue
        if "sha256:" + hashlib.sha256(data).hexdigest() == asset:
            # Retried duplicates keep the first index of this source name.
            return data, sources.index(name)
        del data
        failures.append(f"{name} has changed since scan")
    raise ValueError(", ".join(failures))


def _dimensions(asset: str, root: Path, sources: list[str]) -> tuple[int, int, int]:
    data, index = _matching_bytes(asset, root, sources)
    width, height = _pixel_size(data)
    return width, height, index


def _dimension_result(asset: str, root: Path, sources: list[str]) -> tuple[int, int, int] | str:
    try:
        return _dimensions(asset, root, sources)
    except ValueError as exc:
        return str(exc)


def _validate_dimensions(asset: str, sources: list[str], result: tuple[int, int, int]) -> None:
    width, height, index = result
    if not isinstance(index, int) or not 0 <= index < len(sources):
        from sqlite3 import DatabaseError

        raise DatabaseError(f"invalid saved source index for asset {asset}")
    if type(width) is not int or type(height) is not int:
        from sqlite3 import DatabaseError

        raise DatabaseError(f"invalid saved dimensions for asset {asset}")


def _publish_observations(
    output: Path, entries: Iterable[ManifestEntry], results: Mapping[str, "Result | str"] | None = None,
    validate: ResultValidator | None = None, *, wd_provenance: dict | None = None,
) -> tuple[int, int]:
    detector, dimension = ("dimensions", "image.size") if wd_provenance is None else ("wd-tags", "image.tag_signals")
    prefix = '{"schema":"Observation/v1","asset":'
    fields = f',"detector":"{detector}","dimension":"{dimension}",'
    errors = total = 0
    with _jsonl_output(output) as write_record:
        for total, (asset, root, sources) in enumerate(entries, start=1):
            row = None if wd_provenance is None else {"sources": sources, "provenance": wd_provenance}
            result = _dimension_result(asset, root, sources) if results is None else results.get(asset)
            if result is None:
                from sqlite3 import DatabaseError

                raise DatabaseError(f"missing saved observation for asset {asset}")
            if isinstance(result, str):
                if row is None:
                    row = {"sources": sources}
                row["status"], row["value"], row["error"] = "error", None, result
                errors += 1
            else:
                if validate is not None:
                    validate(asset, sources, result)
                if wd_provenance is None:
                    width, height, index = result
                    source = sources[index]
                    if (type(width) is type(height) is int and type(sources) is list
                            and len(sources) == 1 and type(source) is str):
                        name, width_text, height_text = encode_basestring(source), str(width), str(height)
                        write_record(f'{prefix}{encode_basestring(asset)}{fields}"sources":[{name}],"status":"ok",'
                                     f'"value":{{"width":{width_text},"height":{height_text}}},"source":{name}}}\n')
                        continue
                    row, value = {"sources": sources}, {"width": width, "height": height}
                else:
                    saved, index = result
                    row["provenance"], value = saved["provenance"], saved["scores"]
                    source = sources[index]
                row["status"], row["value"], row["source"] = "ok", value, source
            write_record(f"{prefix}{encode_basestring(asset)}{fields}{_encode_record(row)[1:]}\n")
    return total - errors, errors


def _wd_model_options(weights_sha256: str | None, threads: int | None) -> dict[str, str | int]:
    return {name: value for name, value in (("weights_sha256", weights_sha256), ("threads", threads)) if value is not None}


def _resolved_model_files(model_dir: Path | None) -> set[Path]:
    if model_dir is None:
        return set()
    from .wd import MODEL_FILES

    return {(model_dir / name).resolve() for name in MODEL_FILES}


def _state_paths(state: Path, manifest: Path, output: Path | None = None) -> tuple[Path, set[Path]]:
    from .state import reserved_paths

    state = state.resolve()
    paths = reserved_paths(state)
    if manifest in paths or output in paths:
        suffix = " and observation output" if output is not None else ""
        raise ValueError(f"SQLite state files must be separate from the manifest{suffix}")
    return state, paths


def batch_status(
    manifest: Path, state: Path | None, *, model_dir: Path | None = None, weights_sha256: str | None = None,
    threads: int | None = None,
) -> dict[str, str | int]:
    """Report batch identity and committed progress, or identify it without a database."""
    from .state import read_progress

    manifest = manifest.resolve(strict=True)
    if not manifest.is_file():
        raise ValueError(f"{manifest}: expected a regular manifest file")
    state, state_paths = (None, set()) if state is None else _state_paths(state, manifest)
    settings = None
    if model_dir is not None:
        from .wd import WDModel

        if not state_paths.isdisjoint(_resolved_model_files(model_dir)):
            raise ValueError("SQLite state files must be separate from WD model files")
        settings = WDModel(model_dir, **_wd_model_options(weights_sha256, threads)).settings
    elif weights_sha256 is not None or threads is not None:
        flag = "--weights-sha256" if weights_sha256 is not None else "--threads"
        raise ValueError(f"{flag} requires a WD model directory")
    key, total, ok = read_progress(state, _manifest_entries(manifest), settings=settings)
    return {
        "schema": "Job/v1", "detector": "dimensions" if settings is None else "wd-tags", "batch": f"sha256:{key}",
        "total": total, "ok": ok, "pending": total - ok,
        "status": "complete" if ok == total else "pending",
    }


def _detection_inputs(
    manifest: Path, output: Path, state: Path | None, *, model_dir: Path | None = None,
    source_root: Path | None = None,
) -> tuple[Path, Path | None, Iterator[ManifestEntry]]:
    manifest, output = manifest.resolve(strict=True), output.resolve()
    if manifest == output:
        raise ValueError("the observation output would overwrite the manifest")
    model_files = _resolved_model_files(model_dir)
    if output in model_files:
        raise ValueError("the observation output would overwrite a WD model file")
    if source_root is not None and not (source_root := source_root.resolve(strict=True)).is_dir():
        raise ValueError("expected a directory for the allowed source root")
    state, state_paths = (None, set()) if state is None else _state_paths(state, manifest, output)
    if not state_paths.isdisjoint(model_files):
        raise ValueError("SQLite state files must be separate from WD model files")
    return output, state, _detection_entries(manifest, output, state_paths, source_root=source_root)


def detect_wd(
    manifest: Path, output: Path, *, model_dir: Path, state: Path | None = None,
    weights_sha256: str | None = None, threads: int | None = None,
) -> tuple[int, int]:
    from .wd import WDModel, WDTagger, validate_saved

    output, state, inputs = _detection_inputs(manifest, output, state, model_dir=model_dir)
    entries = list(inputs)
    options = _wd_model_options(weights_sha256, threads)
    if state is None:
        tagger = WDModel(model_dir, _stateless=True, **options).load() if options else WDTagger(model_dir)
        provenance = tagger.provenance
    else:
        model = WDModel(model_dir, read_weights=bool(entries) and not state.exists(), **options)
        tagger, provenance = None, model.provenance.copy()

    def evaluate(asset: str, root: Path, sources: list[str]) -> "Result | str":
        nonlocal tagger
        if tagger is None:
            tagger = model.load()
            size = tagger.provenance["input_size"]
            if provenance["input_size"] not in (None, size):
                from sqlite3 import DatabaseError

                # Before the first miss, the first manifest entry supplied the saved size.
                raise DatabaseError(f"invalid saved WD observation for asset {entries[0][0]}: input size differs from the model")
            provenance["input_size"] = size
        try:
            data, index = _matching_bytes(asset, root, sources)
            return {"scores": tagger.observe(data), "provenance": tagger.provenance}, index
        except ValueError as exc:
            return str(exc)

    def validate(asset: str, sources: list[str], result: "Result") -> None:
        validate_saved(asset, sources, result, expected=provenance)
        if tagger is None and provenance["input_size"] is None:
            provenance["input_size"] = result[0]["provenance"]["input_size"]

    settings = None if state is None else model.settings
    with _detection_results(entries, state, settings, evaluate, validate) as (results, check):
        return _publish_observations(output, entries, results, check, wd_provenance=provenance)


@contextmanager
def _detection_results(
    entries: list[ManifestEntry], state: Path | None, settings: list | None,
    evaluate: Callable[[str, Path, list[str]], "Result | str"], validate: ResultValidator,
    *, expected_batch: str | None = None,
) -> Iterator[tuple[Mapping[str, "Result | str"], ResultValidator | None]]:
    if state is None:
        yield {asset: evaluate(asset, root, sources) for asset, root, sources in entries}, validate
        return

    from .state import open_batch

    with open_batch(state, entries, settings=settings, expected_batch=expected_batch) as batch:
        committed = batch.successes()
        result = None
        errors = {}
        for asset, root, sources in entries:
            if (saved := committed.get(asset)) is not None:
                validate(asset, sources, saved)
            elif isinstance(result := evaluate(asset, root, sources), str):
                errors[asset] = result
            else:
                batch.checkpoint(asset, result)
        batch.ensure_schema()
        if result is None:
            yield committed, None
            return
        del committed, saved
        # Hold the writer lock from reconciliation through report replacement for local errors.
        with (batch.write_transaction() if errors else nullcontext()):
            winners = batch.successes()
            if (errors and type(winners) is dict and len(errors) <= len(winners) // 8
                    and all(type(asset) is type(error) is str for asset, error in errors.items())):
                while errors:
                    winners.setdefault(*errors.popitem())
            elif errors:
                errors.update(winners)
                winners = errors
            yield winners, validate


def detect_dimensions(
    manifest: Path, output: Path, *, state: Path | None = None, source_root: Path | None = None,
    expected_batch: str | None = None,
) -> tuple[int, int]:
    """Detect dimensions and optionally require the expected Job/v1 batch ID before opening state."""
    if state is None and expected_batch is not None:
        raise ValueError("expected_batch requires a SQLite state path")
    output, state, inputs = _detection_inputs(manifest, output, state, source_root=source_root)
    if state is None:
        return _publish_observations(output, inputs)

    entries = list(inputs)
    with _detection_results(entries, state, None, _dimension_result, _validate_dimensions,
                            expected_batch=expected_batch) as (results, check):
        return _publish_observations(output, entries, results, check)
