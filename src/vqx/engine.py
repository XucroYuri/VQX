"""Scan image bytes and produce one CPU dimensions observation per asset."""

import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import TextIO

from PIL import Image, ImageSequence

IMAGE_SUFFIXES = {".png", ".apng", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")
ASSET_ID = re.compile(r"sha256:[0-9a-f]{64}")


@contextmanager
def _jsonl_output(path: Path) -> Iterator[TextIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", errors="backslashreplace", newline="\n",
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_record(stream: TextIO, record: dict) -> None:
    print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=stream)


def _image_paths(root: Path) -> Iterator[Path]:
    directories = [root]
    while directories:
        for path in directories.pop().iterdir():
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                directories.append(path)
            elif stat.S_ISREG(mode) and path.suffix.lower() in IMAGE_SUFFIXES:
                yield path


def scan(directory: Path, output: Path) -> tuple[int, int]:
    root = directory.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"expected an image directory, got {directory}")
    output = output.resolve()
    if output.is_relative_to(root) and output.suffix.lower() in IMAGE_SUFFIXES:
        raise ValueError("the manifest output would be an image input in this directory")

    assets: dict[str, list[str]] = {}
    source_count = 0
    for path in _image_paths(root):
        with path.open("rb") as stream:
            asset = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        assets.setdefault(asset, []).append(path.relative_to(root).as_posix())
        source_count += 1

    relative_root = Path(os.path.relpath(root, output.parent)).as_posix()
    with _jsonl_output(output) as stream:
        for asset, sources in sorted(assets.items()):
            _write_record(stream, {
                "schema": "Manifest/v1", "asset": asset, "root": relative_root,
                "sources": sorted(sources),
            })
    return len(assets), source_count


def _source_name(value: object) -> bool:
    if not isinstance(value, str) or not value or "\0" in value:
        return False
    path = Path(value)
    return bool(path.parts) and not path.anchor and ".." not in path.parts


def _manifest_entries(manifest: Path) -> Iterator[tuple[str, Path, list[str]]]:
    seen: set[str] = set()
    with manifest.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line.decode("utf-8"))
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
                if not isinstance(sources, list) or not sources or not all(map(_source_name, sources)):
                    raise ValueError("expected sources to list relative paths within root")
            except ValueError as exc:
                raise ValueError(f"{manifest}:{number}: {exc}") from exc
            seen.add(asset)
            yield asset, manifest.parent / root, sources


def _pixel_size(data: bytes) -> dict[str, int]:
    with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as image:
        width, height = image.size
        image.verify()
    # Pillow requires a fresh decoder after verify(). Decode pixels to catch damaged payloads.
    with Image.open(BytesIO(data), formats=IMAGE_FORMATS) as image:
        for frame in ImageSequence.Iterator(image):
            frame.load()
    return {"width": width, "height": height}


def _dimensions(asset: str, root: Path, sources: list[str]) -> tuple[dict[str, int], str]:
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
        if "sha256:" + hashlib.sha256(data).hexdigest() != asset:
            failures.append(f"{name} has changed since scan")
            continue
        # The hash and the decoder use the same bytes, including when a source is replaced.
        try:
            return _pixel_size(data), name
        except Image.DecompressionBombError as exc:
            raise ValueError("image exceeds the Pillow decoding limit") from exc
        except Exception as exc:
            # Image plugins signal damage with different exceptions. Keep one stable wire error.
            raise ValueError("image data is invalid, incomplete or unsupported") from exc
    raise ValueError(", ".join(failures))


def detect_dimensions(manifest: Path, output: Path) -> tuple[int, int]:
    manifest = manifest.resolve(strict=True)
    output = output.resolve()
    if manifest == output:
        raise ValueError("the observation output would overwrite the manifest")

    successes = errors = 0
    with _jsonl_output(output) as stream:
        for asset, root, sources in _manifest_entries(manifest):
            if any((root / name).resolve() == output for name in sources):
                raise ValueError("the observation output would overwrite a source image")
            row = {
                "schema": "Observation/v1", "asset": asset, "detector": "dimensions",
                "dimension": "image.size", "sources": sources,
            }
            try:
                value, source = _dimensions(asset, root, sources)
            except ValueError as exc:
                row.update(status="error", value=None, error=str(exc))
                errors += 1
            else:
                row.update(status="ok", value=value, source=source)
                successes += 1
            _write_record(stream, row)
    return successes, errors
