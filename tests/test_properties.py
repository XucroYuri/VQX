import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from io import BytesIO
from itertools import product
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zlib import crc32

from PIL import Image, ImageFile, features

from vqx import engine
from vqx.engine import batch_status, detect_dimensions, scan


def asset_id(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def png(size: tuple[int, int]) -> bytes:
    stream = BytesIO()
    Image.new("RGB", size).save(stream, format="PNG")
    return stream.getvalue()


def manifest_row(asset: str, sources: list[str], **extra: object) -> bytes:
    row = {"schema": "Manifest/v1", "asset": asset, "root": "images", "sources": sources}
    row.update(extra)
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class EngineProperties(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.images.mkdir()
        self.manifest = self.root / "manifest.jsonl"
        self.observations = self.root / "observations.jsonl"

    def test_scan_partitions_sources_by_hash_in_canonical_order(self):
        names = ("z.PNG", "nested/画.ApNg", "nested/a.jPeG")
        payloads = (png((3, 5)), png((7, 2)), b"invalid image")

        for case, assignment in enumerate(product(payloads, repeat=len(names))):
            with self.subTest(case=case):
                inputs = dict(zip(names, assignment, strict=True))
                expected = {
                    asset_id(data): sorted(name for name in names if inputs[name] == data)
                    for data in set(assignment)
                }
                manifests = []
                for order, names_in_order in enumerate((names, names[::-1])):
                    sample = self.root / str(case) / str(order)
                    images = sample / "images"
                    manifest = sample / "manifest.jsonl"
                    for name in names_in_order:
                        path = images / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(inputs[name])
                    (images / "notes.txt").write_bytes(payloads[0])

                    self.assertEqual(scan(images, manifest), (len(expected), len(inputs)))
                    self.assertEqual(
                        [(row["asset"], row["sources"]) for row in rows(manifest)],
                        sorted(expected.items()),
                    )
                    manifests.append(manifest.read_bytes())
                self.assertEqual(manifests[0], manifests[1])

    def test_scan_releases_hash_scratch_before_publishing_the_manifest(self):
        from weakref import ref

        class Buffer(bytearray):
            pass

        real_write = engine._write_manifest
        for explicit, populated in product((False, True), repeat=2):
            with self.subTest(explicit=explicit, populated=populated):
                folder = self.root / f"scratch-{explicit}-{populated}"
                folder.mkdir()
                if populated:
                    (folder / "a.png").write_bytes(b"data")
                selection = self.root / "names.json"
                selection.write_text(json.dumps(["a.png"] if populated else []), encoding="utf-8")
                allocated = []

                def allocate(size):
                    scratch = Buffer(size)
                    allocated.append(ref(scratch))
                    return scratch

                def publish(path, root, groups):
                    self.assertEqual(len(allocated), 1)
                    self.assertIsNone(allocated[0]())
                    return real_write(path, root, groups)

                with (patch.object(engine, "bytearray", allocate, create=True),
                      patch.object(engine, "_write_manifest", publish)):
                    self.assertEqual(scan(folder, self.manifest, sources=selection if explicit else None),
                                     (int(populated), int(populated)))

    def test_scan_orders_hash_bytes_and_publishes_fixed_width_lowercase_ids(self):
        class EchoHash:
            def __init__(self):
                self.value = bytearray()

            def update(self, block):
                self.value.extend(block)

            def digest(self):
                return bytes(self.value)

            def hexdigest(self):
                return self.value.hex()

        samples = {bytes(32), bytes([255]) * 32}
        for offset in range(32):
            for octet in (1, 15, 16, 127, 128, 255):
                samples.add(bytes(offset) + bytes([octet]) + bytes(31 - offset))
        groups = {}
        for index, digest in enumerate(sorted(samples, reverse=True)):
            paths = [f"图-{index}.png"] if index % 2 else [f"alternate-{index}.png", f"图-{index}.png"]
            groups["sha256:" + digest.hex()] = sorted(paths)
            for name in paths:
                (self.images / name).write_bytes(digest)
        expected = b"".join(manifest_row(asset, paths) for asset, paths in sorted(groups.items()))
        selection = self.root / "names.json"
        names = [name for paths in groups.values() for name in paths]
        selection.write_text(json.dumps(names[::-1]), encoding="utf-8")
        with patch.object(engine, "hashlib", SimpleNamespace(sha256=EchoHash)):
            for sources in (None, selection):
                with self.subTest(explicit=sources is not None):
                    self.assertEqual(scan(self.images, self.manifest, sources=sources), (len(samples), len(names)))
                    self.assertEqual(self.manifest.read_bytes(), expected)
                    batch = engine.scan_batch(self.images, self.manifest, sources=sources)
                    self.assertEqual(batch, batch_status(self.manifest, None)["batch"])
                    self.assertEqual(self.manifest.read_bytes(), expected)

    def test_scan_hashes_chunk_boundaries_in_directory_and_source_list_modes(self):
        chunk_size = 256 * 1024
        blob = hashlib.shake_256(b"scan chunk boundaries").digest(2 * chunk_size + 17)
        nested = "album.v2/.原图"
        copy_name = r"back\slash.png" if os.name == "posix" else "copy.png"
        # The selection follows this order so each tiny file follows a long read.
        inputs = {
            "z.png": blob,
            f"{nested}/tiny.png": blob[-1:],
            "above.png": blob[:chunk_size + 1],
            f"{nested}/empty.png": b"",
            "exact.png": blob[:chunk_size],
            f"{nested}/small.png": blob[-19:],
            "below.png": blob[:chunk_size - 1],
            "other-exact.png": blob[1:chunk_size + 1],
            f"{nested}/{copy_name}": blob,
        }
        groups = {}
        for name, data in inputs.items():
            path = self.images / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            groups.setdefault(asset_id(data), []).append(name)
        expected = b"".join(manifest_row(asset, sorted(names)) for asset, names in sorted(groups.items()))

        selection = self.root / "selection.json"
        names = [f"./{name.replace('/', '//')}" for name in inputs]
        selection.write_text(json.dumps([*names, names[0], "z.png"], ensure_ascii=False), encoding="utf-8")
        for output, sources in ((self.manifest, None), (self.root / "listed.jsonl", selection)):
            with self.subTest(sources=sources):
                self.assertEqual(scan(self.images, output, sources=sources), (len(groups), len(inputs)))
                self.assertEqual(output.read_bytes(), expected)

    def test_detect_uses_first_matching_source_in_manifest_order(self):
        names = ("c.png", "b.png", "a.png")
        img = png((7, 3))
        asset = asset_id(img)
        self.manifest.write_bytes(manifest_row(asset, list(names)))
        choices = ("matching", "changed", "missing", "directory")

        for states in product(choices, repeat=len(names)):
            with self.subTest(states=states):
                for name, state in zip(names, states, strict=True):
                    path = self.images / name
                    if path.is_dir():
                        path.rmdir()
                    else:
                        path.unlink(missing_ok=True)
                    if state == "matching":
                        path.write_bytes(img)
                    elif state == "changed":
                        path.write_bytes(png((1, 1)))
                    elif state == "directory":
                        path.mkdir()

                counts = detect_dimensions(self.manifest, self.observations)
                [result] = rows(self.observations)
                self.assertEqual((result["asset"], result["sources"]), (asset, list(names)))
                if "matching" in states:
                    self.assertEqual(counts, (1, 0))
                    self.assertEqual(result["status"], "ok")
                    self.assertEqual(result["source"], names[states.index("matching")])
                    self.assertEqual(result["value"], {"width": 7, "height": 3})
                else:
                    self.assertEqual(counts, (0, 1))
                    self.assertEqual(result["status"], "error")
                    self.assertIsNone(result["value"])
                    for reason, name, state in zip(result["error"].split(", "), names, states, strict=True):
                        message = {
                            "changed": "has changed since scan",
                            "missing": "could not be read",
                            "directory": "is no longer a regular file",
                        }[state]
                        self.assertIn(f"{name} {message}", reason)

    def test_hash_mismatches_do_not_retain_a_previous_source_buffer(self):
        import tracemalloc

        if tracemalloc.is_tracing():
            self.skipTest("requires an isolated allocation trace")
        paths = [self.images / name for name in ("first.png", "middle.png", "good.png")]
        for size in (256 * 1024, 1024 * 1024):
            with self.subTest(size=size):
                expected = b"c" * size
                for path, payload in zip(paths, (b"a" * size, b"b" * size, expected), strict=True):
                    path.write_bytes(payload)
                asset = asset_id(expected)
                names = [path.name for path in paths]
                tracemalloc.start()
                try:
                    result = engine._matching_bytes(asset, self.images, names)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertEqual(result, (expected, 2))
                self.assertLess(peak, size + 128 * 1024)

    def test_observation_fragments_match_complete_json_records(self):
        class TaggedInt(int):
            def __format__(self, format_spec):
                raise AssertionError("JSON does not format an int subclass through its hook")

        asset = asset_id(b"asset")
        names = ("plain.png", "画\t\"\\.png", "raw-\udcfe.png")
        provenance = {"input_size": 32, "provider": "本地\n"}
        for name, size in product(names, ((17, -3), (True, 5), (TaggedInt(19), 0))):
            with self.subTest(source=name, size=size):
                base = {"schema": "Observation/v1", "asset": asset, "detector": "dimensions",
                        "dimension": "image.size", "sources": [name]}
                dimensions = {**base, "status": "ok", "value": dict(zip(("width", "height"), size)), "source": name}
                scores = {"watermark": -0.0, "bad_anatomy": 1, "bad_hands": 0.125}
                model = {**base, "detector": "wd-tags", "dimension": "image.tag_signals", "provenance": provenance}
                cases = ((None, (*size, -1), dimensions),
                         (None, name, {**base, "status": "error", "value": None, "error": name}),
                         (provenance, ({"provenance": provenance, "scores": scores}, 0),
                          {**model, "status": "ok", "value": scores, "source": name}),
                         (provenance, name, {**model, "status": "error", "value": None, "error": name}))
                for config, result, row in cases:
                    expected = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode(
                        "utf-8", "backslashreplace",
                    )
                    entries = [(asset, self.images, [name])]
                    counts = (0, 1) if isinstance(result, str) else (1, 0)
                    self.assertEqual(engine._publish_observations(self.observations, entries, {asset: result},
                                                                  wd_provenance=config), counts)
                    self.assertEqual(self.observations.read_bytes(), expected)
        previous = self.observations.read_bytes()
        with self.assertRaises(IndexError):
            engine._publish_observations(self.observations, [(asset, self.images, ["a.png"])], {asset: (1, 2, 1)})
        if hasattr(sys, "set_int_max_str_digits"):
            prior_limit = sys.get_int_max_str_digits()
            try:
                sys.set_int_max_str_digits(640)
                with self.assertRaisesRegex(ValueError, "integer string conversion"):
                    engine._publish_observations(self.observations, [(10, self.images, ["a.png"])], {10: (10**650, 2, 0)})
            finally:
                sys.set_int_max_str_digits(prior_limit)
        self.assertEqual(self.observations.read_bytes(), previous)

    def test_short_multisource_reports_preserve_encoding_and_legacy_values(self):
        class SourceName(str):
            def __str__(self):
                raise AssertionError("JSON string encoding must bypass __str__")

        class SourceList(list):
            def __iter__(self):
                yield from reversed(self[:])

        class TaggedInt(int):
            def __format__(self, format_spec):
                raise AssertionError("JSON does not invoke an integer subclass format hook")

        asset = asset_id(b"several sources")
        names = ["plain.png", "画\t\"\\.png", "raw-\udcfe.png", "quoted\nname.png"]
        for count in (2, 4, 8, 9):
            sources = (names * count)[:count]
            for listed in (sources, SourceList(sources), [SourceName(name) for name in sources]):
                for width, height, index in ((51, -9, -1), (True, 0, 0), (TaggedInt(7), 0, 0), (1, 2, count - 1)):
                    with self.subTest(count=count, listed=type(listed), dims=(width, height), index=index):
                        row = {"schema": "Observation/v1", "asset": asset, "detector": "dimensions",
                               "dimension": "image.size", "sources": listed, "status": "ok",
                               "value": {"width": width, "height": height}, "source": listed[index]}
                        expected = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode(
                            "utf-8", "backslashreplace",
                        )
                        self.assertEqual(engine._publish_observations(self.observations, [(asset, self.images, listed)],
                                                                      {asset: (width, height, index)}), (1, 0))
                        self.assertEqual(self.observations.read_bytes(), expected)

    def test_multisource_publication_reports_invalid_asset_before_large_dimensions(self):
        self.observations.write_bytes(b"previous complete report\n")
        prior_limit = sys.get_int_max_str_digits()
        entries = [(10, self.images, ["old.png", "current.png"])]
        try:
            sys.set_int_max_str_digits(640)
            with self.assertRaisesRegex(TypeError, "must be (?:a string|str), not int"):
                engine._publish_observations(self.observations, entries, {10: (10**650, 2, 0)})
            with self.assertRaises(IndexError):
                engine._publish_observations(self.observations, entries, {10: (10**650, 2, 2)})
        finally:
            sys.set_int_max_str_digits(prior_limit)
        self.assertEqual(self.observations.read_bytes(), b"previous complete report\n")

    def test_multisource_publication_preserves_replaced_json_encoder(self):
        asset = asset_id(b"custom encoder")
        names = ["first.png", "second.png"]
        calls = []

        def encode(row):
            calls.append(tuple(row))
            return json.dumps({**row, "extra": "encoder hook"}, ensure_ascii=False, separators=(",", ":"))

        with patch.object(engine, "_encode_record", encode):
            self.assertEqual(engine._publish_observations(self.observations, [(asset, self.images, names)],
                                                          {asset: (10, 20, 1)}), (1, 0))
        self.assertEqual(calls, [("sources", "status", "value", "source")])
        self.assertEqual(rows(self.observations)[0]["extra"], "encoder hook")

    @unittest.skipUnless(sys.version_info[:2] == (3, 11), "covers the Python 3.11 encoder recursion boundary")
    def test_multisource_publication_keeps_the_legacy_encoder_recursion_error(self):
        from contextlib import contextmanager

        asset = asset_id(b"shallow recursion")
        previous_limit = sys.getrecursionlimit()
        writes = []

        @contextmanager
        def writer(path):
            yield writes.append

        def restrict(asset, sources, value):
            sys.setrecursionlimit(limit)

        diagnostics = []
        try:
            with patch.object(engine, "_jsonl_output", writer):
                depth = 0
                frame = sys._getframe()
                while frame:
                    depth += 1
                    frame = frame.f_back
                for offset in range(3, 20):
                    limit = depth + offset
                    try:
                        engine._publish_observations(self.observations, [(asset, self.images, ["a", "b"])],
                                                     {asset: (10, 11, 1)}, restrict)
                    except RecursionError as error:
                        diagnostic = str(error)
                    else:
                        diagnostic = None
                    finally:
                        sys.setrecursionlimit(previous_limit)
                    diagnostics.append(diagnostic)
        finally:
            sys.setrecursionlimit(previous_limit)
        self.assertIn("maximum recursion depth exceeded while encoding a JSON object", diagnostics)
        self.assertGreater(len(writes), 0)

    def test_wd_publication_preserves_saved_lookup_and_validation_order(self):
        calls = []

        class Saved(dict):
            def __getitem__(self, key):
                calls.append(key)
                if key == failing:
                    raise LookupError(key)
                return super().__getitem__(key)

        class Sources(list):
            def __getitem__(self, index):
                calls.append("source")
                if failing == "source":
                    raise LookupError(failing)
                return super().__getitem__(index)

        def validate(asset, sources, result):
            calls.append("validate")
            if failing == "validate":
                raise LookupError(failing)

        asset = asset_id(b"tagged")
        provenance = {"input_size": 32, "provider": "CPU"}
        scores = {"watermark": -0.0, "bad_hands": 1, "bad_anatomy": 0.5}
        fields = ("validate", "provenance", "scores", "source")
        for limit, failing in enumerate(fields):
            with self.subTest(first_error=failing):
                calls.clear()
                self.observations.write_bytes(b"previous report\n")
                entries = [(asset, self.images, Sources(["图.png"]))]
                with self.assertRaisesRegex(LookupError, failing):
                    engine._publish_observations(self.observations, entries,
                                                 {asset: (Saved(provenance=provenance, scores=scores), -1)},
                                                 validate, wd_provenance={"provider": "current"})
                self.assertEqual(calls, list(fields[:limit + 1]))
                self.assertEqual(self.observations.read_bytes(), b"previous report\n")

    def test_wd_publisher_keeps_previous_ephemeral_scores_through_validation(self):
        from weakref import ref

        active = []

        class Scores(dict):
            pass

        class Saved(dict):
            def __getitem__(self, name):
                if name == "scores":
                    scores = Scores(watermark=-0.0, bad_hands=1, bad_anatomy=0.125)
                    active.append(ref(scores))
                    return scores
                return super().__getitem__(name)

        first, second = asset_id(b"first"), asset_id(b"second")
        provenance = {"input_size": 32, "provider": "CPU"}
        saved = Saved(provenance=provenance)
        entries = [(asset, self.images, ["input.png"]) for asset in (first, second)]

        def validate(asset, sources, result):
            if asset == second:
                self.assertEqual(len(active), 1)
                self.assertIsNotNone(active[0]())

        self.assertEqual(engine._publish_observations(self.observations, entries, {a: (saved, 0) for a, _, _ in entries},
                                                      validate, wd_provenance=provenance), (2, 0))
        self.assertEqual([row["asset"] for row in rows(self.observations)], [first, second])

    def test_manifest_releases_unused_row_metadata_before_yielding(self):
        from weakref import ref

        class Record(dict):
            pass

        path = self.manifest
        path.write_bytes(manifest_row(asset_id(b"first"), ["good.png"], unused="图" * 65536))
        decode = engine._decode_json
        previous = []

        def track_record(text, raw_decode):
            record = Record(decode(text, raw_decode))
            previous.append(ref(record))
            return record

        with patch.object(engine, "_decode_json", track_record):
            entries = engine._manifest_entries(path)
            try:
                self.assertEqual(next(entries), (asset_id(b"first"), self.images, ["good.png"]))
                self.assertIsNone(previous[0]())
            finally:
                entries.close()

    def test_manifest_diagnostics_count_each_distinct_accepted_line(self):
        good = [manifest_row(asset_id(bytes([i])), [f"{i}.png"]) for i in range(12)]
        for length in (0, 1, 7, 12):
            invalid = [(b"\n", "Expecting value"), (b"\xff\n", "utf-8"),
                       (b"null\n", "expected schema"), (manifest_row(asset_id(b"bad"), ["../x"]), "expected sources")]
            if length:
                invalid.append((good[length // 2], "duplicate asset"))
            for data, message in invalid:
                with self.subTest(length=length, message=message):
                    self.manifest.write_bytes(b"".join(good[:length]) + data + good[-1])
                    with self.assertRaises(ValueError) as error:
                        list(engine._manifest_entries(self.manifest))
                    self.assertTrue(str(error.exception).startswith(f"{self.manifest}:{length + 1}: "))
                    self.assertIn(message, str(error.exception))

    def test_manifest_ascii_whitespace_and_trailing_errors_match_json_decoder(self):
        content = manifest_row(asset_id(b"sample"), ["图.png"]).decode("utf-8").rstrip("\n")
        decoder = json.JSONDecoder(parse_constant=engine._invalid_json_constant)
        for leading, trailing in product(("", " \r\t", "\u00a0", "\ufeff", "\v"),
                                         ("", " \t\r", " \t[0]", "\r ", "\u00a0", "\f", "\u2028", "\0")):
            with self.subTest(leading=leading, trailing=trailing):
                text = leading + content + trailing + "\n"
                self.manifest.write_text(text, encoding="utf-8", newline="")
                try:
                    expected = decoder.decode(text)
                except json.JSONDecodeError as error:
                    with self.assertRaises(ValueError) as actual:
                        list(engine._manifest_entries(self.manifest))
                    self.assertEqual(str(actual.exception), f"{self.manifest}:1: {error}")
                    cause = actual.exception.__cause__
                    self.assertIsInstance(cause, json.JSONDecodeError)
                    self.assertEqual((cause.args, cause.pos, cause.doc), (error.args, error.pos, error.doc))
                else:
                    self.assertEqual(list(engine._manifest_entries(self.manifest)),
                                     [(expected["asset"], self.images, expected["sources"])])

    def test_manifest_matches_json_decoder_at_recursion_boundary(self):
        baseline = manifest_row(asset_id(b"sample"), ["a.png"]).decode("utf-8").rstrip("}\n")
        decoder = json.JSONDecoder(parse_constant=engine._invalid_json_constant)

        def legacy(text):
            yield decoder.decode(text)

        limit = sys.getrecursionlimit()
        for depth in range(max(0, limit - 64), limit + 4):
            with self.subTest(depth=depth):
                text = f'{baseline},"ignored":' + "[" * depth + "0" + "]" * depth + "}\n"
                self.manifest.write_text(text, encoding="utf-8", newline="")
                try:
                    [expected] = list(legacy(text))
                except RecursionError as error:
                    with self.assertRaises(ValueError) as actual:
                        list(engine._manifest_entries(self.manifest))
                    self.assertEqual(str(actual.exception), f"{self.manifest}:1: {error}")
                    self.assertIsInstance(actual.exception.__cause__, RecursionError)
                else:
                    self.assertEqual(list(engine._manifest_entries(self.manifest)),
                                     [(expected["asset"], self.images, expected["sources"])])

    def test_invalid_utf8_reports_exact_line_and_keeps_previous_output(self):
        valid = [
            manifest_row(asset_id(bytes([index])), ["missing.png"], ignored="x" * 9000)
            for index in range(4)
        ]
        previous = b"previous complete output\n"
        self.observations.write_bytes(previous)
        invalid_utf8 = (b"\xff", b"\x80", b"\xe2\x82", b"\xed\xa0\x80", b"\xf4\x90\x80\x80")
        for preceding, bad_bytes in product(range(len(valid)), invalid_utf8):
            with self.subTest(preceding=preceding, bad_bytes=bad_bytes):
                bad_row = b'{"ignored":"' + bad_bytes + b'"}\n'
                self.manifest.write_bytes(b"".join(valid[:preceding]) + bad_row + valid[preceding])
                with self.assertRaisesRegex(ValueError, rf"manifest\.jsonl:{preceding + 1}:.*utf-8"):
                    detect_dimensions(self.manifest, self.observations)
                self.assertEqual(self.observations.read_bytes(), previous)
                self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_manifest_unknown_fields_must_still_be_valid_json(self):
        first, second = png((3, 5)), png((5, 3))
        (self.images / "a.png").write_bytes(first)
        (self.images / "b.png").write_bytes(second)
        good = manifest_row(asset_id(first), ["a.png"], ignored="NaN")
        self.manifest.write_bytes(good)
        self.assertEqual(detect_dimensions(self.manifest, self.observations), (1, 0))
        previous = self.observations.read_bytes()
        for number in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(number=number):
                bad = manifest_row(asset_id(second), ["b.png"], ignored=number)
                self.manifest.write_bytes(good + bad)
                with self.assertRaisesRegex(ValueError, r"manifest\.jsonl:2:"):
                    detect_dimensions(self.manifest, self.observations)
                self.assertEqual(self.observations.read_bytes(), previous)
                self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_deep_manifest_rows_produce_line_diagnostics_for_both_commands(self):
        previous = b"previous complete output\n"
        self.observations.write_bytes(previous)
        state = self.root / "state.db"
        valid = [manifest_row(asset_id(bytes([index])), ["missing.png"]) for index in range(2)]
        depth = sys.getrecursionlimit() + 100
        nested = b'{"extra":' + b"[" * depth + b"x" + b"]" * depth + b"}\n"
        for preceding in range(len(valid) + 1):
            with self.subTest(preceding=preceding):
                self.manifest.write_bytes(b"".join(valid[:preceding]) + nested)
                line = rf"manifest\.jsonl:{preceding + 1}:"
                with self.assertRaisesRegex(ValueError, line):
                    detect_dimensions(self.manifest, self.observations, state=state)
                with self.assertRaisesRegex(ValueError, line):
                    batch_status(self.manifest, state)
                self.assertEqual(self.observations.read_bytes(), previous)
                self.assertFalse(state.exists())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_status_rejects_nonregular_manifest_without_waiting(self):
        os.mkfifo(self.manifest)
        state = self.root / "state.db"
        result = subprocess.run(
            [sys.executable, "-B", "-m", "vqx", "status", "--manifest", str(self.manifest), "--state", str(state)],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("expected a regular manifest file", result.stderr)
        self.assertFalse(state.exists())

    def test_dimensions_ignore_all_exif_orientations(self):
        expected = {}
        for (width, height), orientation in product(((5, 9), (19, 2)), range(1, 9)):
            path = self.images / f"{width}-{height}-{orientation}.JPG"
            exif = Image.Exif()
            exif[274] = orientation
            Image.new("RGB", (width, height)).save(path, exif=exif)
            expected[path.name] = {"width": width, "height": height}
        self.assertEqual(scan(self.images, self.manifest), (len(expected), len(expected)))
        self.assertEqual(detect_dimensions(self.manifest, self.observations), (len(expected), 0))
        self.assertEqual({row["source"]: row["value"] for row in rows(self.observations)}, expected)

    def test_plain_images_use_a_fresh_decoder_after_verification(self):
        from vqx.wd import _still_image

        formats = ("BMP", "GIF", "JPEG", "PNG") + (("WEBP",) if features.check("webp") else ())
        for format in formats:
            with self.subTest(format=format), BytesIO() as stream, Image.new("RGB", (11, 7), "red") as image:
                image.save(stream, format=format)
                data = stream.getvalue()
                with patch.object(Image, "open", wraps=Image.open) as open_image:
                    self.assertEqual(engine._pixel_size(data), image.size)
                    self.assertEqual(open_image.call_count, 2)
                with patch.object(Image, "open", wraps=Image.open) as open_image, _still_image(data) as decoded:
                    self.assertEqual(decoded.size, image.size)
                    self.assertEqual(open_image.call_count, 2)

    def test_jpeg_reopen_preserves_warnings_and_instance_verification(self):
        with BytesIO() as stream, Image.new("RGB", (11, 7)) as image:
            image.save(stream, "JPEG")
            data = stream.getvalue()
        broken_exif = b"Exif\0\0II*\0\x08\0\0\0\x01\0"
        broken_mpf = b"MPF\0BAD!"
        for marker, metadata, limit in ((b"", b"", 70), (b"\xff\xe1", broken_exif, None), (b"\xff\xe2", broken_mpf, None)):
            candidate = data if not marker else data[:2] + marker + (len(metadata) + 2).to_bytes(2, "big") + metadata + data[2:]
            with self.subTest(marker=marker), patch.object(Image, "MAX_IMAGE_PIXELS", limit):
                with warnings.catch_warnings(record=True) as reference:
                    warnings.simplefilter("always")
                    with Image.open(BytesIO(candidate), formats=engine.IMAGE_FORMATS) as first:
                        first.verify()
                    with Image.open(BytesIO(candidate), formats=engine.IMAGE_FORMATS) as second:
                        second.load()
                with warnings.catch_warnings(record=True) as actual:
                    warnings.simplefilter("always")
                    self.assertEqual(engine._pixel_size(candidate), (11, 7))
                if limit is not None:
                    self.assertEqual([item.category for item in reference], [Image.DecompressionBombWarning] * 2)
                self.assertEqual([(item.category, str(item.message)) for item in actual],
                                 [(item.category, str(item.message)) for item in reference])
        factory, accept = Image.OPEN["JPEG"]

        def custom_factory(*args):
            image = factory(*args)
            image.verify = MagicMock(side_effect=OSError("custom verification"))
            return image

        with patch.dict(Image.OPEN, JPEG=(custom_factory, accept)):
            with self.assertRaisesRegex(ValueError, "image data is invalid") as caught:
                engine._pixel_size(data)
        self.assertEqual(str(caught.exception.__cause__), "custom verification")

        calls = 0

        def stateful_factory(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("replacement factory failed on the next open")
            return factory(*args)

        with patch.dict(Image.OPEN, JPEG=(stateful_factory, accept)):
            with self.assertRaisesRegex(ValueError, "image data is invalid") as caught:
                engine._pixel_size(data)
        self.assertEqual(calls, 2)
        self.assertEqual(str(caught.exception.__cause__), "replacement factory failed on the next open")

    def test_wrapped_jpeg_factory_is_called_again_and_supplies_decoder_pixels(self):
        from vqx.wd import _still_image

        sizes = ((3, 2), (5, 4), (7, 3))
        inputs = []
        for size, color in zip(sizes, ("red", "green", "blue"), strict=True):
            with Image.new("RGB", size, color) as image, BytesIO() as stream:
                image.save(stream, "JPEG")
                inputs.append(stream.getvalue())
        Image.init()
        factory, accept = Image.OPEN["JPEG"]
        for first, second in product(range(len(inputs)), repeat=2):
            calls = []

            @wraps(factory)
            def next_decoder(*_):
                calls.append(len(calls))
                return factory(BytesIO(inputs[first if len(calls) == 1 else second]))

            with self.subTest(first=first, second=second), patch.dict(Image.OPEN, JPEG=(next_decoder, accept)):
                self.assertEqual(engine._pixel_size(inputs[first]), sizes[first])
                self.assertEqual(calls, [0, 1])
                calls.clear()
                with _still_image(inputs[first]) as actual, factory(BytesIO(inputs[second])) as reference:
                    self.assertEqual(actual.size, sizes[second])
                    self.assertEqual(actual.tobytes(), reference.convert("RGB").tobytes())
                self.assertEqual(calls, [0, 1])

    def test_wrapped_base_verifier_failure_does_not_open_a_second_decoder(self):
        from vqx.wd import _still_image

        @wraps(ImageFile.ImageFile.verify)
        def reject(image):
            raise OSError(f"wrapped {image.format} verification")

        formats = ("BMP", "GIF", "JPEG") + (("WEBP",) if features.check("webp") else ())
        for format, decode in product(formats, (engine._pixel_size, _still_image)):
            with self.subTest(format=format, decoder=decode.__name__), BytesIO() as stream:
                Image.new("RGB", (11, 7), "red").save(stream, format=format)
                with patch.object(ImageFile.ImageFile, "verify", reject), patch.object(Image, "open", wraps=Image.open) as opened:
                    with self.assertRaisesRegex(ValueError, "image data is invalid") as caught:
                        decode(stream.getvalue())
                    self.assertEqual(opened.call_count, 1)
                    self.assertEqual(str(caught.exception.__cause__), f"wrapped {format} verification")

    def test_earlier_format_probe_runs_on_both_opens(self):
        from vqx.wd import _still_image

        with Image.new("RGB", (7, 5), "red") as image, BytesIO() as stream:
            image.save(stream, "JPEG")
            data = stream.getvalue()
        Image.init()
        factory, accept = Image.OPEN["PNG"]

        @wraps(accept)
        def announce(prefix):
            warnings.warn("checked PNG prefix", UserWarning)
            return accept(prefix)

        for decode in (engine._pixel_size, _still_image):
            with self.subTest(decoder=decode.__name__), patch.dict(Image.OPEN, PNG=(factory, announce)):
                with warnings.catch_warnings(record=True) as emitted:
                    warnings.simplefilter("always")
                    decode(data)
                self.assertEqual([str(item.message) for item in emitted], ["checked PNG prefix"] * 2)

    def test_lossless_jpeg_acceptance_matches_full_decoder(self):
        for width, height in ((16, 8), (19, 17)):
            with self.subTest(size=(width, height)):
                # One zero-valued DC difference per pixel reconstructs a gray image.
                table = b"\xff\xc4\x00\x14\x00\x01" + bytes(16)
                header = b"\xff\xc3\x00\x0b\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big") + b"\x01\x01\x11\x00"
                entropy = bytes(width * height // 8)
                if width * height % 8:
                    entropy += bytes([(1 << (8 - width * height % 8)) - 1])
                data = b"\xff\xd8" + table + header + b"\xff\xda\x00\x08\x01\x01\x00\x01\x00\x00" + entropy + b"\xff\xd9"
                with Image.open(BytesIO(data), formats=("JPEG",)) as decoded:
                    try:
                        decoded.load()
                    except OSError:
                        with self.assertRaisesRegex(ValueError, "image data is invalid"):
                            engine._pixel_size(data)
                    else:
                        self.assertEqual(decoded.getextrema(), (128, 128))
                        self.assertEqual(engine._pixel_size(data), (width, height))

    def test_detection_rejects_damage_in_any_later_animation_frame(self):
        for size in ((7, 5), (3, 11)):
            frames = [Image.new("RGB", size, color) for color in ("red", "green", "blue")]
            stream = BytesIO()
            frames[0].save(stream, format="PNG", save_all=True, append_images=frames[1:])
            valid = stream.getvalue()
            (self.images / "intact.apng").write_bytes(valid)
            for marker in (valid.index(b"fdAT"), valid.rindex(b"fdAT")):
                with self.subTest(size=size, chunk=marker):
                    length = int.from_bytes(valid[marker - 4:marker], "big")
                    end = marker + 4 + length
                    # Keep the chunk sequence number and recompute its CRC for the bad pixels.
                    chunk = valid[marker:marker + 8] + bytes(length - 4)
                    damaged = valid[:marker] + chunk + crc32(chunk).to_bytes(4, "big") + valid[end + 4:]
                    (self.images / "damaged.apng").write_bytes(damaged)
                    with Image.open(BytesIO(damaged)) as image:
                        image.verify()
                    with Image.open(BytesIO(damaged)) as image:
                        image.load()
                    self.assertEqual(scan(self.images, self.manifest), (2, 2))
                    self.assertEqual(detect_dimensions(self.manifest, self.observations), (1, 1))
                    by_asset = {row["asset"]: row for row in rows(self.observations)}
                    self.assertEqual(by_asset[asset_id(valid)]["value"], dict(zip(("width", "height"), size)))
                    self.assertEqual(by_asset[asset_id(damaged)]["status"], "error")

    def test_gif_and_webp_later_entropy_damage_is_detected(self):
        formats = ("GIF", "WEBP") if features.check("webp") else ("GIF",)
        for format in formats:
            frames = [Image.new("RGB", (16, 16), color) for color in ("red", "green", "blue")]
            with BytesIO() as stream:
                frames[0].save(stream, format, save_all=True, append_images=frames[1:], lossless=True)
                valid = stream.getvalue()
            self.assertEqual(engine._pixel_size(valid), (16, 16))
            for index in (1, 2):
                with self.subTest(format=format, frame=index):
                    if format == "GIF":
                        with Image.open(BytesIO(valid)) as image:
                            image.seek(index)
                            block = image.tile[0][2]
                        start, stop = block + 1, block + 1 + valid[block]
                    else:
                        marker = 0
                        for _ in range(index + 1):
                            marker = valid.index(b"VP8L", marker + 1)
                        start = marker + 13
                        stop = marker + 8 + int.from_bytes(valid[marker + 4:marker + 8], "little")
                    self.assertLess(start, stop)
                    damaged = valid[:start] + b"\xff" * (stop - start) + valid[stop:]
                    with Image.open(BytesIO(damaged)) as image:
                        image.verify()
                    with Image.open(BytesIO(damaged)) as image:
                        image.load()
                    with patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", False):
                        with self.assertRaisesRegex(ValueError, "image data is invalid"):
                            engine._pixel_size(damaged)

    def test_mpo_last_frame_does_not_validate_the_middle_jpeg(self):
        from struct import pack
        from PIL.TiffImagePlugin import ImageFileDirectory_v2

        sizes = ((8, 8), (16, 8), (8, 12))
        jpegs = []
        for size, color in zip(sizes, ("red", "green", "blue"), strict=True):
            with Image.new("RGB", size, color) as image, BytesIO() as stream:
                image.save(stream, "JPEG")
                jpegs.append(stream.getvalue())
        mp_index = ImageFileDirectory_v2()
        mp_index[0xB000] = b"0100"
        mp_index[0xB001] = len(jpegs)
        mp_index[0xB002] = bytes(16 * len(jpegs))
        tiff_header = b"II\x2a\0\x08\0\0\0"
        # The outer APP2 marker includes its length, MPF prefix and TIFF index.
        first_length = len(jpegs[0]) + 8 + len(tiff_header) + len(mp_index.tobytes(8))
        mp_index[0xB002] = b"".join(pack("<IIIHH", kind, length, offset, 0, 0) for kind, length, offset in (
            (0x030000, first_length, 0),
            (0, len(jpegs[1]), first_length - 10),
            (0, len(jpegs[2]), first_length + len(jpegs[1]) - 10),
        ))
        index = b"MPF\0" + tiff_header + mp_index.tobytes(8)
        first = jpegs[0][:2] + b"\xff\xe2" + (len(index) + 2).to_bytes(2, "big") + index + jpegs[0][2:]
        self.assertEqual(len(first), first_length)
        valid = first + jpegs[1] + jpegs[2]
        self.assertEqual(engine._pixel_size(valid), sizes[0])
        scan = valid.index(b"\xff\xda", first_length)
        entropy = scan + 2 + int.from_bytes(valid[scan + 2:scan + 4], "big")
        damaged = valid[:entropy] + b"\xff\xd8" + valid[entropy + 2:]
        with Image.open(BytesIO(damaged), formats=engine.IMAGE_FORMATS) as image:
            self.assertEqual(image.format, "MPO")
            image.seek(2)
            image.load()
            self.assertEqual(image.size, sizes[2])
        with self.assertRaisesRegex(ValueError, "image data is invalid"):
            engine._pixel_size(damaged)

    def test_wd_still_decoder_rejects_damage_a_pixel_only_read_accepts(self):
        from vqx.wd import _still_image

        for size in ((5, 3), (7, 11)):
            with self.subTest(size=size):
                valid = png(size)
                marker = valid.index(b"IDAT")
                length = int.from_bytes(valid[marker - 4:marker], "big")
                checksum = marker + 4 + length
                damaged = valid[:checksum] + bytes([valid[checksum] ^ 16]) + valid[checksum + 1:]
                with Image.open(BytesIO(damaged)) as image:
                    self.assertEqual(image.convert("RGB").size, size)
                self.assertEqual(_still_image(valid).size, size)
                with self.assertRaisesRegex(ValueError, "image data is invalid"):
                    _still_image(damaged)

    def test_wd_vocabulary_cache_tracks_exact_bytes_and_parser_limits(self):
        from vqx.wd import WDModel

        model = self.root / "vocabulary"
        model.mkdir()
        path = model / "selected_tags.csv"
        alternatives = (
            b"name\nbad_hands\nbad_anatomy\nwatermark\nother_cache_fixture\n",
            b"name\nwatermark\nbad_anatomy\nbad_hands\nother_cache_fixture\n",
        )
        modules = {name: SimpleNamespace(__version__="test") for name in ("numpy", "onnxruntime")}
        with patch.dict(sys.modules, modules), patch.object(csv, "reader", wraps=csv.reader) as reader:
            previous = None
            for calls, content in enumerate(alternatives, start=1):
                path.write_bytes(content)
                first, second = (WDModel(model, weights_sha256="0" * 64) for _ in range(2))
                self.assertEqual(first.settings, second.settings)
                self.assertEqual(reader.call_count, calls)
                if previous is not None:
                    self.assertNotEqual(first.settings, previous.settings)
                    self.assertNotEqual(first.signal_indices, previous.signal_indices)
                previous = second
            old_limit = csv.field_size_limit(8)
            try:
                with self.assertRaisesRegex(ValueError, "WD vocabulary must be a UTF-8 CSV file"):
                    WDModel(model, weights_sha256="0" * 64)
            finally:
                csv.field_size_limit(old_limit)

    def test_vocabulary_projection_preserves_csv_errors_and_last_header(self):
        from vqx.wd import SIGNALS, _parse_vocabulary

        wrong_label = b"name,name\nbad_hands\n"
        data = (
            '\ufeffname,unused,name\r\n'
            'bad_hands,a,watermark\r\n\r\n'
            'wrong,"quoted\r\nline",bad_hands\r\n'
            'wrong,a,bad_anatomy,extra\r\n'
            'wrong,a,雪\u2028é\r\n'
        ).encode("utf-8")
        limit = csv.field_size_limit()
        self.assertEqual(_parse_vocabulary(data, limit), (hashlib.sha256(data).hexdigest(), 4, (1, 2, 0)))
        for invalid in (wrong_label, b"\nname\nbad_hands\n", b"name\nwatermark\nbad_hands\nbad_anatomy\n\"\"\n"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "each quality tag exactly once"):
                _parse_vocabulary(invalid, limit)
        for malformed in (wrong_label + b'ignored,"unterminated', b'other\n"unterminated', b"\xff"):
            with self.subTest(malformed=malformed), self.assertRaisesRegex(ValueError, "must be a UTF-8 CSV file") as error:
                _parse_vocabulary(malformed, limit)
            self.assertIsInstance(error.exception.__cause__, (csv.Error, UnicodeError))
        previous = csv.field_size_limit(12)
        try:
            duplicate = ("name,other\n" + "\n".join(f"{tag},a" for tag in SIGNALS) + "\nwatermark,abcdefghijklmnop").encode()
            with self.assertRaisesRegex(ValueError, "must be a UTF-8 CSV file") as error:
                _parse_vocabulary(duplicate, 12)
            self.assertIsInstance(error.exception.__cause__, csv.Error)
        finally:
            csv.field_size_limit(previous)

    def test_vocabulary_retains_only_requested_indices_on_large_ascii_inputs(self):
        import tracemalloc

        from vqx.wd import _parse_vocabulary

        if tracemalloc.is_tracing():
            self.skipTest("requires an isolated allocation trace")
        filler = b"unrelated_ordinary_label,irrelevant\r\n"
        peaks = []
        for count in (8192, 16384):
            with self.subTest(count=count):
                data = (b"name,other,name\r\nold,x,watermark\r\n" + filler.replace(b",irrelevant", b",ignored,extra") * count
                        + b'\r\nold,"two\r\nlines",bad_hands\r\nold,x,bad_anatomy\r\n')
                expected = (hashlib.sha256(data).hexdigest(), count + 3, (count + 1, count + 2, 0))
                tracemalloc.start()
                try:
                    self.assertEqual(_parse_vocabulary(data, csv.field_size_limit()), expected)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                peaks.append(peak)
        # The trace excludes the inputs. Doubling unrelated rows uses the same parser buffers.
        self.assertLess(peaks[1] - peaks[0], 64 * 1024)

    def test_vocabulary_keeps_eager_utf8_failure_ahead_of_ascii_csv_failures(self):
        from vqx.wd import _parse_vocabulary

        malformed = b'name,note\r\nwatermark,""oops\r\n'
        for tail in (b"x" * 16_384 + b"\xff", b"\xef\xbb\xbf\n" + b"\xf0\x9f"):
            with self.subTest(tail=tail[-4:]):
                data = malformed + tail
                with self.assertRaises(UnicodeDecodeError) as expected:
                    data.decode("utf-8-sig")
                with self.assertRaisesRegex(ValueError, "WD vocabulary must be a UTF-8 CSV file") as error:
                    _parse_vocabulary(data, csv.field_size_limit())
                self.assertIsInstance(error.exception.__cause__, UnicodeDecodeError)
                self.assertEqual(error.exception.__cause__.args, expected.exception.args)

    def test_wd_load_requires_weights_matching_the_batch_identity(self):
        from vqx.wd import WDModel

        model = self.root / "wd"
        model.mkdir()
        weights = model / "model.onnx"
        tags = model / "selected_tags.csv"
        original = b"weights1"
        tags.write_bytes(b"name\nbad_hands\nbad_anatomy\nwatermark\n")
        modules = {name: SimpleNamespace(__version__="test") for name in ("numpy", "onnxruntime")}
        for modified in (b"weights2", b"different length"):
            with self.subTest(modified=modified), patch.dict(sys.modules, modules):
                weights.write_bytes(original)
                snapshot = WDModel(model)
                self.assertEqual(snapshot.verified_weights(), original)
                weights.write_bytes(modified)
                self.assertNotEqual(WDModel(model).settings, snapshot.settings)
                with self.assertRaisesRegex(ValueError, "weights changed since the batch was identified"):
                    snapshot.verified_weights()

    def test_seeded_wd_session_advances_within_a_call_and_restarts_between_calls(self):
        from importlib.util import find_spec

        if any(find_spec(name) is None for name in ("onnxruntime", "numpy")):
            self.skipTest("requires the optional WD runtime")
        # ONNX RandomUniform uses a fixed seed and emits three float32 scores.
        weights = bytes.fromhex(
            "08083a8a010a45120673636f726573220d52616e646f6d556e69666f726d2a0c0a0564747970651801a001022a0e"
            "0a04736565641500002842a001012a0e0a05736861706540014003a00107120672616e646f6d5a1f0a05696d616765"
            "12160a14080112100a0208010a0208040a0208040a02080362180a0673636f726573120e0a0c080112080a020801"
            "0a02080342040a00100d"
        )
        model = self.root / "model"
        model.mkdir()
        (model / "model.onnx").write_bytes(weights)
        (model / "selected_tags.csv").write_bytes(b"name\nbad_hands\nbad_anatomy\nwatermark\n")
        for index, size in enumerate(((4, 4), (3, 2))):
            (self.images / f"{index}.png").write_bytes(png(size))
        self.assertEqual(scan(self.images, self.manifest), (2, 2))
        snapshots = []
        for pin in (None, hashlib.sha256(weights).hexdigest(), None):
            self.assertEqual(engine.detect_wd(self.manifest, self.observations, model_dir=model, weights_sha256=pin), (2, 0))
            first, second = rows(self.observations)
            self.assertNotEqual(first["value"], second["value"])
            snapshots.append(self.observations.read_bytes())
        self.assertEqual(snapshots, [snapshots[0]] * 3)

    def test_wd_bytes_loading_rejects_unhashed_external_initializers(self):
        from importlib.util import find_spec
        from struct import pack

        if any(find_spec(name) is None for name in ("onnxruntime", "numpy")):
            self.skipTest("requires the optional WD runtime")
        import numpy as np
        import onnxruntime as ort

        # ONNX Identity returns the float32 tensor held in sibling bias.bin.
        weights = bytes.fromhex(
            "08083aa0010a180a0462696173120673636f72657322084964656e74697479120865787465726e616c2a3f0801080310"
            "014204626961736a140a086c6f636174696f6e1208626961732e62696e6a0b0a066f66667365741201306a0c0a066c65"
            "6e6774681202313270015a1f0a05696d61676512160a14080112100a0208010a0208040a0208040a02080362180a06"
            "73636f726573120e0a0c080112080a0208010a02080342040a00100d"
        )
        model = self.root / "model"
        model.mkdir()
        path = model / "model.onnx"
        path.write_bytes(weights)
        (model / "selected_tags.csv").write_bytes(b"name\nbad_hands\nbad_anatomy\nwatermark\n")
        (self.images / "image.png").write_bytes(png((4, 4)))
        self.assertEqual(scan(self.images, self.manifest), (1, 1))
        self.observations.write_bytes(b"previous report\n")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        tensor = np.zeros((1, 4, 4, 3), dtype=np.float32)
        for score in (0.25, 0.75):
            with self.subTest(score=score):
                (model / "bias.bin").write_bytes(pack("<3f", score, score, score))
                standalone = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                self.assertEqual(standalone.run(None, {"image": tensor})[0].tolist(), [[score] * 3])
                self.assertEqual(path.read_bytes(), weights)
                with self.assertRaisesRegex(ValueError, "could not load WD weights as a local ONNX model"):
                    engine.detect_wd(self.manifest, self.observations, model_dir=model)
                self.assertEqual(self.observations.read_bytes(), b"previous report\n")

    def test_wd_bounds_every_published_score(self):
        from vqx.wd import SIGNALS, WDTagger

        data = png((5, 3))
        tagger = object.__new__(WDTagger)
        tagger._np, tagger._session = MagicMock(), MagicMock()
        tagger._size, tagger._input_name = 5, "input"
        tagger._tag_count = len(SIGNALS)
        tagger._signal_indices = {tag: index for index, tag in enumerate(SIGNALS)}
        prediction = MagicMock(shape=(1, len(SIGNALS)))
        tagger._session.run.return_value = [prediction]
        expected = dict(zip(SIGNALS, (0.0, 0.5, 1.0), strict=True))
        prediction.__getitem__.side_effect = lambda key: expected[SIGNALS[key[1]]]
        self.assertEqual(tagger.observe(data), expected)

        for invalid, index in product((float("nan"), float("inf"), -0.01, 1.01), range(len(SIGNALS))):
            with self.subTest(invalid=invalid, tag=SIGNALS[index]):
                scores = list(expected.values())
                scores[index] = invalid
                prediction.__getitem__.side_effect = lambda key: scores[key[1]]
                with self.assertRaisesRegex(ValueError, r"score outside \[0, 1\]"):
                    tagger.observe(data)

    def test_wd_checks_pixel_budget_before_allocating_square_padding(self):
        from vqx.wd import WDTagger

        detector = object.__new__(WDTagger)
        for source, target, budget in (((1, 17), 8, 20), ((17, 1), 8, 20),
                                       ((1, 96), 48, 4607), ((96, 1), 48, 4607)):
            with self.subTest(source=source):
                detector._size = target
                data = png(source)
                with patch.object(Image, "MAX_IMAGE_PIXELS", budget):
                    with self.assertRaisesRegex(ValueError, "exceeds the WD square canvas limit"):
                        detector.observe(data)

    def test_wd_fractional_crop_grid_changes_a_pixel(self):
        from vqx.wd import _resize_wd

        width, height, size = 181, 7, 36
        data = hashlib.shake_256(b"181:36").digest(height * 3)
        with Image.frombytes("RGB", (1, height), data) as stripe, Image.new("RGB", (1, width), "white") as column:
            column.paste(stripe, (0, (width - height) // 2))
            full = column.resize((1, size), Image.Resampling.BICUBIC)
            box = (0, 15 * width / size, 1, 21 * width / size)
            cropped = column.resize((1, 6), Image.Resampling.BICUBIC, box=box)
            self.assertNotEqual(cropped.getpixel((0, 2)), full.getpixel((0, 17)))
            wide = stripe.resize((width, height), Image.Resampling.NEAREST)
            expected = full.resize((size, size), Image.Resampling.NEAREST)
            self.assertEqual(_resize_wd(wide, size).tobytes(), expected.tobytes())

    def test_wd_still_decoder_requires_one_frame(self):
        from vqx.wd import _still_image

        for format in ("PNG", "GIF"):
            with self.subTest(format=format):
                frames = [Image.new("RGB", (7, 5), color) for color in ("red", "blue")]
                stream = BytesIO()
                frames[0].save(stream, format=format, save_all=True, append_images=frames[1:])
                with self.assertRaisesRegex(ValueError, "requires a still image"):
                    _still_image(stream.getvalue())

    @unittest.skipUnless(os.name == "posix", "requires POSIX undecodable filenames")
    def test_jsonl_scan_and_detect_preserve_undecodable_source_names(self):
        name = os.fsdecode(b"image-\xff.png")
        if "\udcff" not in name:
            self.skipTest("configured filesystem encoding can decode the test filename")
        image = png((3, 5))
        (self.images / name).write_bytes(image)
        self.assertEqual(scan(self.images, self.manifest), (1, 1))
        manifest = self.manifest.read_bytes()
        self.assertIn(b"image-\\udcff.png", manifest)
        self.assertEqual(json.loads(manifest)["sources"], [name])
        for state in (None, self.root / "batch.sqlite"):
            with self.subTest(state=state):
                self.assertEqual(detect_dimensions(self.manifest, self.observations, state=state), (1, 0))
                output = self.observations.read_bytes()
                self.assertIn(b"image-\\udcff.png", output)
                row = json.loads(output)
                self.assertEqual((row["source"], row["sources"], row["value"]),
                                 (name, [name], {"width": 3, "height": 5}))

    @unittest.skipUnless(os.name == "posix", "requires symbolic links")
    def test_scan_skips_file_and_directory_links(self):
        data = png((2, 3))
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "target.png").write_bytes(data)
        (self.images / "kept.PNG").write_bytes(data)
        (self.images / "linked.png").symlink_to(outside / "target.png")
        (self.images / "linked-directory").symlink_to(outside, target_is_directory=True)
        self.assertEqual(scan(self.images, self.manifest), (1, 1))
        [row] = rows(self.manifest)
        self.assertEqual(row["sources"], ["kept.PNG"])

    @unittest.skipUnless(os.name == "posix", "requires directory symlinks")
    def test_scoped_detection_rejects_relocated_sources_before_checkpointing(self):
        original = self.images / "nested"
        original.mkdir()
        (original / "tile.png").write_bytes(png((2, 3)))
        self.assertEqual(scan(self.images, self.manifest), (1, 1))
        self.assertEqual(detect_dimensions(self.manifest, self.observations, source_root=self.images), (1, 0))
        before = self.observations.read_bytes()

        for name in ("outside", "outside-with-hyphen"):
            with self.subTest(outside=name):
                outside = self.root / name
                original.rename(outside)
                original.symlink_to(outside, target_is_directory=True)
                state = self.root / "state.sqlite"
                try:
                    job = batch_status(self.manifest, None)
                    self.assertEqual(job, batch_status(self.manifest, state))
                    for database in (None, state):
                        with self.assertRaisesRegex(ValueError, "source is outside the allowed directory"):
                            detect_dimensions(self.manifest, self.observations, source_root=self.images, state=database)
                        self.assertEqual(self.observations.read_bytes(), before)
                        self.assertFalse(state.exists())
                finally:
                    original.unlink()
                    outside.rename(original)

    @unittest.skipUnless(os.name == "posix", "requires POSIX path resolution")
    def test_scoped_preflight_agrees_with_full_source_resolution(self):
        data = png((4, 3))
        inside, outside = self.images / "nested", self.root / "outside"
        inside.mkdir()
        outside.mkdir()
        for directory in (inside, outside):
            (directory / "tile.png").write_bytes(data)
        (self.images / "alias").symlink_to(inside, target_is_directory=True)
        (self.images / "escape").symlink_to(outside, target_is_directory=True)
        (self.images / "in.png").symlink_to(inside / "tile.png")
        (self.images / "out.png").symlink_to(outside / "tile.png")
        (self.images / "dangling.png").symlink_to(outside / "absent.png")
        fallback = "images/alias/tile.png"
        candidates = (
            "images", "images/nested/tile.png", "images/alias/first-missing.png", fallback,
            "images/in.png", "images/out.png", "images/dangling.png", "images/escape/tile.png",
            "images/escape/", "./images//escape/.", "./images//out.png/.",
        )
        for case, name in enumerate(candidates):
            with self.subTest(source=name):
                database = self.root / f"case-{case}.sqlite"
                self.manifest.write_bytes(manifest_row(asset_id(data), [name, fallback], root="."))
                self.assertEqual(detect_dimensions(self.manifest, self.observations), (1, 0))
                original = self.observations.read_bytes()
                if (self.root / name).resolve().is_relative_to(self.images.resolve()):
                    self.assertEqual(detect_dimensions(self.manifest, self.observations, state=database,
                                                       source_root=self.images), (1, 0))
                    self.assertEqual(batch_status(self.manifest, database)["ok"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "source is outside the allowed directory"):
                        detect_dimensions(self.manifest, self.observations, state=database, source_root=self.images)
                    self.assertFalse(database.exists())
                self.assertEqual(self.observations.read_bytes(), original)

    @unittest.skipUnless(os.name == "posix", "requires POSIX path resolution")
    def test_preflight_preserves_parent_components_in_manifest_root(self):
        data = png((4, 3))
        outside = self.root / "images-outside"
        nested = outside / "nested"
        nested.mkdir(parents=True)
        for directory in (self.images, outside):
            (directory / "tile.png").write_bytes(data)
        (self.images / "alias").symlink_to(nested, target_is_directory=True)
        state = self.root / "scoped.sqlite"
        for source in ("tile.png", "./tile.png", "./tile.png//."):
            with self.subTest(source=source):
                self.manifest.write_bytes(manifest_row(asset_id(data), [source]))
                self.assertEqual(detect_dimensions(self.manifest, self.observations, source_root=self.images), (1, 0))
                self.assertEqual(rows(self.observations)[0]["source"], source)
                previous = self.observations.read_bytes()
                self.manifest.write_bytes(manifest_row(asset_id(data), [source], root="images/alias/.."))
                with self.assertRaisesRegex(ValueError, "source is outside the allowed directory"):
                    detect_dimensions(self.manifest, self.observations, state=state, source_root=self.images)
                self.assertFalse(state.exists())
                self.assertEqual(self.observations.read_bytes(), previous)

    @unittest.skipUnless(os.name == "posix", "requires POSIX path resolution")
    def test_preflight_checks_scope_once_per_plain_parent(self):
        data = png((4, 3))
        directory = self.images / "nested"
        directory.mkdir()
        names = [f"nested/tile-{index}.png" for index in range(8)]
        for name in names:
            (self.images / name).write_bytes(data)
        self.manifest.write_bytes(manifest_row(asset_id(data), names))
        relative_to = Path.is_relative_to
        checked = []

        def count(path, other):
            checked.append(path)
            return relative_to(path, other)

        with patch.object(Path, "is_relative_to", count):
            entries = list(engine._detection_entries(self.manifest, self.observations, set(), source_root=self.images))
        self.assertEqual(entries, [(asset_id(data), self.images, names)])
        self.assertEqual(checked, [directory.resolve()])

    @unittest.skipUnless(os.name == "posix", "requires retargetable POSIX symbolic links")
    def test_preflight_rechecks_protected_leaf_after_parent_link_retargets(self):
        allowed = self.images / "allowed"
        outside = self.root / "outside"
        allowed.mkdir()
        outside.mkdir()
        (allowed / "ordinary.png").write_bytes(png((2, 3)))
        alias = self.images / "alias"
        for reserved in ("report.jsonl", "state.sqlite", "state.sqlite-wal"):
            with self.subTest(reserved=reserved):
                destination = outside / reserved
                destination.write_bytes(b"previous data")
                alias.symlink_to(allowed, target_is_directory=True)
                records = [
                    {"schema": "Manifest/v1", "asset": asset_id(bytes([index])), "root": "images",
                     "sources": ["alias/" + name]}
                    for index, name in enumerate(("ordinary.png", reserved))
                ]
                self.manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
                output = destination if reserved == "report.jsonl" else self.observations
                paths = {destination} if reserved != "report.jsonl" else set()
                pending = engine._detection_entries(self.manifest, output, paths, source_root=allowed)
                self.assertEqual(next(pending)[0], records[0]["asset"])
                alias.unlink()
                alias.symlink_to(outside, target_is_directory=True)
                try:
                    message = "observation output would overwrite" if not paths else "SQLite state file would overwrite"
                    with self.assertRaisesRegex(ValueError, message):
                        next(pending)
                    self.assertEqual(destination.read_bytes(), b"previous data")
                finally:
                    pending.close()
                    alias.unlink()

    @unittest.skipUnless(os.name == "posix", "requires POSIX directory retargeting")
    def test_scoped_protected_leaf_keeps_parent_cache_eviction(self):
        allowed = self.images / "allowed"
        outside = self.root / "outside"
        allowed.mkdir()
        outside.mkdir()
        alias = self.images / "alias"
        alias.symlink_to(allowed, target_is_directory=True)
        for path in (allowed, outside):
            (path / "tile.png").write_bytes(b"fixture")
        # These 255 parents place "alias" at the oldest position in the 256-entry cache.
        names = ["alias/tile.png"]
        for index in range(255):
            parent = self.images / f"warm-{index}"
            parent.mkdir()
            (parent / "tile.png").touch()
            names.append(f"{parent.name}/tile.png")
        protected = self.images / "protected"
        protected.mkdir()
        (protected / self.observations.name).touch()
        names.append(f"protected/{self.observations.name}")
        self.manifest.write_bytes(
            manifest_row(asset_id(b"first"), names) + manifest_row(asset_id(b"second"), ["alias/tile.png"])
        )
        pending = engine._detection_entries(self.manifest, self.observations, set(), source_root=self.images)
        try:
            self.assertEqual(next(pending)[0], asset_id(b"first"))
            alias.unlink()
            alias.symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "outside the allowed directory: alias/tile.png"):
                next(pending)
        finally:
            pending.close()

    @unittest.skipUnless(os.name == "posix", "requires POSIX file and symlink probes")
    def test_repeated_flat_source_gets_a_fresh_probe_before_protected_failure(self):
        source = self.images / "flat.png"
        state = self.root / "batch.sqlite-wal"
        lstat = os.lstat
        for scoped, protected in product((False, True), (self.observations, state)):
            with self.subTest(scoped=scoped, protected=protected):
                protected.write_bytes(b"previous output")
                source.write_bytes(b"ordinary file")
                first, second = asset_id(b"first"), asset_id(b"second")
                self.manifest.write_bytes(manifest_row(first, [source.name, source.name]) +
                                          manifest_row(second, [source.name]))
                queries = []

                def track(path, *args, **kwargs):
                    if os.fspath(path) == str(source):
                        queries.append(path)
                    return lstat(path, *args, **kwargs)

                with patch.object(os, "lstat", track):
                    pending = engine._detection_entries(self.manifest, self.observations, {state},
                                                        source_root=self.images if scoped else None)
                    try:
                        self.assertEqual(next(pending), (first, self.images, [source.name, source.name]))
                        self.assertEqual(queries, [str(source)] * 2)
                        source.unlink()
                        source.symlink_to(protected)
                        diagnostic = "observation output" if protected == self.observations else "SQLite state file"
                        with self.assertRaisesRegex(ValueError, diagnostic + " would overwrite"):
                            next(pending)
                        self.assertEqual(queries[2], str(source))
                    finally:
                        pending.close()
                        source.unlink(missing_ok=True)
                self.assertEqual(protected.read_bytes(), b"previous output")

    @unittest.skipUnless(os.name == "posix" and sys.version_info[:2] == (3, 12),
                         "requires Python 3.12's POSIX path anchor behavior")
    def test_preflight_revisits_a_reused_path_with_custom_anchor_callbacks(self):
        calls = []

        class Anchor(str):
            def __getitem__(self, index):
                value = super().__getitem__(index)
                return Anchor(value) if isinstance(index, slice) else value

            def __radd__(self, other):
                calls.append((other, str.__str__(self)))
                if len(calls) == 3:
                    raise LookupError("root anchor callback")
                return other + str.__str__(self)

        root = Path(Anchor("//images"))
        entries = [("first", root, ["flat.png"]), ("second", root, ["flat.png"])]
        metadata = self.images.lstat()
        with (patch.object(engine, "_manifest_entries", return_value=iter(entries)),
              patch.object(os, "lstat", return_value=metadata)):
            pending = engine._detection_entries(self.manifest, self.observations, set())
            try:
                self.assertEqual(next(pending)[0], "first")
                with self.assertRaisesRegex(LookupError, "root anchor callback"):
                    next(pending)
            finally:
                pending.close()
        self.assertEqual(calls, [("", "//")] * 3)

    @unittest.skipUnless(os.name == "posix", "requires POSIX filesystem encoding")
    def test_preflight_retains_lstat_or_resolve_unicode_diagnostic(self):
        for scope, leaf in ((None, "ordinary.png"), (self.images, "ordinary.png"), (None, self.observations.name)):
            with self.subTest(scope=scope, leaf=leaf):
                source = f"./bad\ud800//{leaf}/."
                manifest = {"schema": "Manifest/v1", "asset": asset_id(b"unused"), "root": "images", "sources": [source]}
                self.manifest.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
                path = self.images / source
                with self.assertRaises(UnicodeError) as expected:
                    if scope is None and leaf != self.observations.name:
                        path.lstat()
                    else:
                        path.resolve()
                with self.assertRaises(type(expected.exception)) as actual:
                    list(engine._detection_entries(self.manifest, self.observations, set(), source_root=scope))
                self.assertEqual(actual.exception.args, expected.exception.args)

    def test_late_publisher_cannot_replace_concurrent_success_with_stale_error(self):
        for restored in ((0,), (1,), (0, 1)):
            with self.subTest(restored=restored):
                data = [png((2, 3)), png((3, 2))]
                paths = [self.images / "a.png", self.images / "b.png"]
                state = self.root / f"state-{restored}.db"
                for path, image in zip(paths, data):
                    path.write_bytes(image)
                scan(self.images, self.manifest)
                for path in paths:
                    path.unlink()
                initial_error, published = Event(), Event()
                dimensions = engine._dimensions
                final_asset = rows(self.manifest)[-1]["asset"]

                def delay_second_asset(asset, root, sources):
                    # The first worker has already produced a missing-source error for the first asset.
                    if asset == final_asset and not initial_error.is_set():
                        initial_error.set()
                        if not published.wait(5):
                            raise TimeoutError("second worker did not publish")
                    return dimensions(asset, root, sources)

                with patch.object(engine, "_dimensions", delay_second_asset), ThreadPoolExecutor(1) as pool:
                    late = pool.submit(detect_dimensions, self.manifest, self.observations, state=state)
                    try:
                        self.assertTrue(initial_error.wait(5))
                        for index in restored:
                            paths[index].write_bytes(data[index])
                        counts = detect_dimensions(self.manifest, self.observations, state=state)
                        expected = self.observations.read_bytes()
                    finally:
                        published.set()
                    self.assertEqual(counts, (len(restored), 2 - len(restored)))
                    self.assertEqual(late.result(timeout=5), counts)
                    self.assertEqual(self.observations.read_bytes(), expected)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_source_list_rejects_nonregular_paths_before_reading(self):
        pipe = self.root / "selection.pipe"
        os.mkfifo(pipe)
        previous = b"previous manifest\n"
        self.manifest.write_bytes(previous)
        for source_list in (self.images, pipe):
            with self.subTest(source_list=source_list):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "vqx", "scan", str(self.images),
                     "--out", str(self.manifest), "--sources", str(source_list)],
                    capture_output=True, text=True, timeout=5,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("expected a regular source list file", result.stderr)
                self.assertEqual(self.manifest.read_bytes(), previous)

    def test_directory_prefilter_preserves_native_suffix_rules(self):
        names = (".png", "..png", "...PNG", ".hidden.png", "a.PNG", "a.png.bak", "b.pNg.name")
        data = png((2, 3))
        suffixes = {".png", ".apng", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
        for name in names:
            (self.images / name).write_bytes(data)
        expected = sorted(name for name in names if Path(name).suffix.lower() in suffixes)
        self.assertEqual(scan(self.images, self.manifest), (1, len(expected)))
        [row] = rows(self.manifest)
        self.assertEqual(row["sources"], expected)

    def test_new_state_preserves_existing_unowned_sidecars(self):
        (self.images / "a.png").write_bytes(png((3, 5)))
        scan(self.images, self.manifest)
        self.observations.write_bytes(b"previous output\n")
        for suffix in ("-journal", "-wal", "-shm"):
            with self.subTest(suffix=suffix):
                state = self.root / f"state{suffix[1:]}.db"
                sidecar = state.with_name(state.name + suffix)
                sidecar.write_bytes(b"unrelated data\n")
                with self.assertRaisesRegex(ValueError, "sidecar already exists"):
                    detect_dimensions(self.manifest, self.observations, state=state)
                self.assertEqual(sidecar.read_bytes(), b"unrelated data\n")
                self.assertEqual(self.observations.read_bytes(), b"previous output\n")
                self.assertFalse(state.exists())

    def test_benchmark_loads_each_frozen_package_with_its_own_relative_imports(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        packages = [self.root / name for name in ("first_baseline", "second_baseline")]
        for marker, directory in enumerate(packages):
            directory.mkdir()
            (directory / "__init__.py").write_text("", encoding="utf-8")
            (directory / "state.py").write_text(f"MARKER = {marker}\n", encoding="utf-8")
            (directory / "engine.py").write_text("from .state import MARKER\n", encoding="utf-8")
        with (patch.object(sys, "path", [str(benchmarks), *sys.path]),
              patch.object(sys, "dont_write_bytecode", True), patch.dict(sys.modules)):
            from bench_replay import load_reference

            loaded = [load_reference(packages[index]) for index in (0, 1, 0, 1)]
            self.assertEqual([module.MARKER for module in loaded], [0, 1, 0, 1])
            self.assertEqual(len({module.__package__ for module in loaded}), 4)

    def test_benchmark_clock_only_brackets_the_invoked_operation(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]):
            import bench_common

            for failing in (False, True):
                with self.subTest(failing=failing):
                    trace = []

                    def clock():
                        trace.append("clock")
                        return 11 if len(trace) == 1 else 17

                    def operation(positional, *, keyword):
                        trace.append((positional, keyword))
                        if failing:
                            raise ValueError("operation failed")
                        return 32

                    with patch.object(bench_common, "perf_counter_ns", clock):
                        if failing:
                            with self.assertRaisesRegex(ValueError, "operation failed"):
                                bench_common.time_call(operation, "one", keyword="two")
                        else:
                            self.assertEqual(bench_common.time_call(operation, "one", keyword="two"), (32, 6))
                    self.assertEqual(trace, ["clock", ("one", "two")] + ([] if failing else ["clock"]))

    def test_reader_benchmark_validates_each_call_and_excludes_warmup_times(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]):
            import bench_observation_reader as benchmark

        data, path = b"row\n", self.root / "report.jsonl"
        order = ["baseline", "baseline", "current", "current", "baseline", "baseline", "current"]
        for corrupt_at in (None, 2, 6):
            with self.subTest(corrupt_at=corrupt_at):
                trace = []

                def reader(label):
                    def read(source):
                        trace.append(label)
                        self.assertEqual(source.read_bytes(), data)
                        raw = "changed\n" if len(trace) - 1 == corrupt_at else data.decode()
                        return "report", raw
                    return SimpleNamespace(read_observations=read)

                readers = {label: reader(label) for label in ("baseline", "current")}
                clock = iter((10, 12, 20, 24, 30, 36, 40, 48, 50, 60, 70, 82))
                with patch.object(benchmark, "perf_counter_ns", side_effect=clock):
                    if corrupt_at is None:
                        summary = benchmark.measure(path, data, 1, readers, 2)["summary"]
                        self.assertEqual([row["ns"] for row in summary.values()], [[8, 10], [6, 12]])
                        self.assertEqual([row["p95_ms"] for row in summary.values()], [10 / 1e6, 12 / 1e6])
                    else:
                        with self.assertRaisesRegex(ValueError, "current changed the displayed report or original text"):
                            benchmark.measure(path, data, 1, readers, 2)
                self.assertEqual(trace, order if corrupt_at is None else order[:corrupt_at + 1])

    def test_benchmark_detects_changes_in_either_source_package(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]), patch.dict(sys.modules):
            from bench_replay import engine_comparison, source_digest

            baseline, live = (self.root / name for name in ("baseline", "current"))
            for folder in (baseline, live):
                folder.mkdir()
                (folder / "__init__.py").write_text("", encoding="utf-8")
                (folder / "engine.py").write_text("marker = 1\n", encoding="utf-8")
            with patch("bench_replay.current", SimpleNamespace(__file__=str(live / "engine.py"))):
                for changed in (baseline, live):
                    with self.subTest(changed=changed):
                        with self.assertRaisesRegex(ValueError, "engine sources changed during measurement"):
                            with engine_comparison(baseline) as (versions, hashes):
                                self.assertEqual(versions["before"].marker, 1)
                                self.assertEqual(hashes, {"before": source_digest(baseline), "current": source_digest(live)})
                                (changed / "engine.py").write_text("marker = 2\n", encoding="utf-8")
                        (changed / "engine.py").write_text("marker = 1\n", encoding="utf-8")

    def test_benchmark_fixture_encodes_each_asset_once_with_independent_copies(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]):
            from bench_replay import prepare

            save = Image.Image.save
            for copies in (1, 4, 8):
                with self.subTest(copies=copies):
                    encodes = []

                    def record(image, *args, **kwargs):
                        encodes.append(image.getpixel((0, 0)))
                        return save(image, *args, **kwargs)

                    with patch.object(Image.Image, "save", record):
                        images, _, _, _ = prepare(self.root / f"case-{copies}", 3, copies)
                    self.assertEqual(encodes, [(0, 0, index) for index in range(3)])
                    for index in range(3):
                        reference = self.root / "reference.png"
                        with Image.new("RGB", (12, 12), (0, 0, index)) as image:
                            image.save(reference, format="PNG")
                        paths = [images / f"{index:06d}-{number}.png" for number in range(copies)]
                        expected = reference.read_bytes()
                        self.assertTrue(all(path.read_bytes() == expected for path in paths))
                        paths[0].write_bytes(b"replaced source")
                        self.assertTrue(all(path.read_bytes() == expected for path in paths[1:]))

    def test_checkpoint_benchmark_rejects_a_session_opened_after_warmup(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        model = self.root / "model"
        model.mkdir()
        vocabulary = b"name\nbad_hands\nbad_anatomy\nwatermark\n"
        (model / "selected_tags.csv").write_bytes(vocabulary)
        digests = {"model.onnx": "a" * 64, "selected_tags.csv": hashlib.sha256(vocabulary).hexdigest()}
        ort = SimpleNamespace(__version__="test", InferenceSession=MagicMock())
        numpy = SimpleNamespace(__version__="test")
        with (patch.object(sys, "path", [str(benchmarks), *sys.path]),
              patch.dict(sys.modules, onnxruntime=ort, numpy=numpy)):
            import bench_checkpoint_validation as benchmark

            calls = 0
            detect = engine.detect_wd

            def open_after_warmup(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    ort.InferenceSession()
                return detect(*args, **kwargs)

            reference = SimpleNamespace(__package__="vqx", scan=engine.scan, detect_wd=detect,
                                        batch_status=engine.batch_status, _manifest_entries=engine._manifest_entries)
            with (patch.object(benchmark, "MODEL_SHA256", digests),
                  patch.object(benchmark, "current", SimpleNamespace(detect_wd=open_after_warmup, batch_status=engine.batch_status)),
                  self.assertRaisesRegex(AssertionError, "unexpected WD initialization")):
                benchmark.measure(self.root / "fixture", reference, model, 2, 2)
            self.assertEqual(calls, 2)

    def test_wd_timing_requires_a_validated_session_for_each_run(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        tensor, prediction = object(), object()

        class Session:
            def __init__(self, model, sess_options=None, providers=None):
                self.providers = providers
                self.threads = sess_options or 2

            def get_providers(self):
                return self.providers if self.providers is not None else ["CPUExecutionProvider"]

            def get_session_options(self):
                return SimpleNamespace(intra_op_num_threads=self.threads, inter_op_num_threads=2,
                                       execution_mode=SimpleNamespace(name="ORT_SEQUENTIAL"))

            def run(self, output_names, input_feed):
                return [prediction]

        original_init, original_run = Session.__init__, Session.run
        foreign = Session("foreign", providers=["CUDAExecutionProvider"])
        with (patch.object(sys, "path", [str(benchmarks), *sys.path]),
              patch.dict(sys.modules, onnxruntime=SimpleNamespace(InferenceSession=Session))):
            from bench_wd import time_inference

            for time_setup, threads in ((True, 2), (False, 4)):
                with self.subTest(setup_clock=time_setup, threads=threads):
                    ticks = iter((0, 2, 5, 7, 11, 15) if time_setup else (0, 7, 11, 15))

                    def operation():
                        session = Session("valid", threads, ["CPUExecutionProvider"])
                        return session.run(None, {"image": tensor})

                    timings, runs, result = time_inference(operation, 1, clock=lambda: next(ticks), threads=threads,
                                                           time_session=time_setup, explicit_cpu=not time_setup)
                    self.assertEqual(list(ticks), [])
                    self.assertEqual(timings, {"call_ns": 15, "session_init_ns": 3 if time_setup else 0, "run_ns": 4})
                    self.assertEqual(runs, [(4, tensor, prediction)])
                    self.assertIs(result[0], prediction)

            def catches_invalid_session():
                with self.assertRaisesRegex(ValueError, "CPUExecutionProvider"):
                    Session("invalid", providers=["CUDAExecutionProvider"])

            def runs_elsewhere(keep_alive):
                validated = Session("valid")
                if not keep_alive:
                    del validated
                foreign.run(None, {"image": tensor})

            with self.assertRaisesRegex(ValueError, "expected one CPU session"):
                time_inference(catches_invalid_session, 0, clock=lambda: 0)
            for keep_alive in (True, False):
                with self.subTest(keep_alive=keep_alive), self.assertRaisesRegex(ValueError, "did not use the session validated"):
                    time_inference(lambda: runs_elsewhere(keep_alive), 1, clock=lambda: 0)
        self.assertIs(Session.__init__, original_init)
        self.assertIs(Session.run, original_run)

    def test_wd_comparison_rejects_a_detector_that_does_not_publish(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]), patch.dict(sys.modules):
            import bench_wd_compare as benchmark

            def publish(manifest, output, **options):
                output.write_text("".join(json.dumps({"asset": row["asset"], "value": {}}) + "\n"
                                          for row in rows(manifest)), encoding="utf-8")
                return 3, 0

            def invoke(function, count):
                result = [{}, {}, {}] if getattr(function, "__name__", "") == "run_reference" else function()
                return {"call_ns": 0, "session_init_ns": 0, "run_ns": 0}, [(0, input_tensor, score_vector)] * count, result

            input_tensor = SimpleNamespace(dtype="float32", shape=(1, 448, 448, 3), tobytes=lambda **kw: b"input")
            score_vector = SimpleNamespace(dtype="float32", shape=(1, 10861), tobytes=lambda **kw: b"output")
            prepare = {"tensor_sha256": hashlib.sha256(b"input").hexdigest()}
            fake_numpy = SimpleNamespace(__version__="test", isfinite=lambda vector: SimpleNamespace(all=lambda: True))
            before = SimpleNamespace(__package__="vqx", detect_wd=publish)
            reference = self.root / "reference.py"
            reference.touch()
            folder = self.root / "fixture"
            with (patch.object(benchmark, "MODEL_SHA256", {}), patch.object(benchmark, "reference_module"),
                  patch.object(benchmark, "time_prepare", return_value=prepare),
                  patch.object(benchmark, "run_inference", invoke),
                  patch.object(benchmark.current, "detect_wd", return_value=(3, 0)),
                  patch.dict(sys.modules, numpy=fake_numpy, onnxruntime=SimpleNamespace(__version__="test"))):
                with self.assertRaises(FileNotFoundError):
                    benchmark.compare(folder, before, self.root, reference, 1, 1, 96)
                prepare["tensor_sha256"] = hashlib.sha256(b"different preparation").hexdigest()
                with self.assertRaisesRegex(ValueError, "ran on a different tensor"):
                    benchmark.compare(self.root / "wrong_tensor", before, self.root, reference, 1, 1, 96)

    def test_wd_thread_report_requires_integer_provenance(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("the WD evidence verifier needs NumPy")
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]), patch.dict(sys.modules):
            from bench_wd_threads import MODEL_SHA256, read_output

            # Numerically equal floats and booleans must fail before tensor interpretation.
            cases = ((2.0, 4, "unexpected WD provenance"), (True, 4, "unexpected WD provenance"),
                     (2, 4.0, "unexpected input"), (2, False, "unexpected input"))
            entry = {"asset": asset_id(b"test"), "sources": ["image.png"]}
            tensor, prediction = np.zeros((1, 4, 4, 3), np.float32), np.array([[0.25, 0.5, 0.75]], np.float32)
            for threads, size, message in cases:
                with self.subTest(threads=threads, size=size):
                    provenance = {"model": "sha256:" + MODEL_SHA256["model.onnx"],
                                  "vocabulary": "sha256:" + MODEL_SHA256["selected_tags.csv"],
                                  "provider": "CPUExecutionProvider", "intra_op_threads": threads, "input_size": size}
                    row = dict(entry, schema="Observation/v1", source="image.png", detector="wd-tags",
                               dimension="image.tag_signals", status="ok", provenance=provenance,
                               value={"bad_hands": 0.25, "bad_anatomy": 0.5, "watermark": 0.75})
                    self.observations.write_text(json.dumps(row) + "\n", encoding="utf-8")
                    wanted = 1 if type(threads) is bool else 2
                    with self.assertRaisesRegex(ValueError, message):
                        read_output(self.observations, [entry], [(0, tensor, prediction)], wanted, 3, [0, 1, 2])

    @unittest.skipUnless(os.name == "posix", "requires POSIX path resolution")
    def test_terminal_links_protect_destinations_with_different_basenames(self):
        previous = b"previous JSONL\n"
        self.observations.write_bytes(previous)
        state = self.root / "state.db"
        sidecars = [state.with_name(state.name + suffix) for suffix in ("-journal", "-wal", "-shm")]
        destinations = [self.observations, state, *sidecars]
        for index, destination in enumerate(destinations):
            source = self.images / f"source-{index}.png"
            source.symlink_to(destination)
            for root in ("images", "missing/../images"):
                with self.subTest(destination=destination.name, root=root):
                    self.assertEqual((self.root / root / source.name).resolve(), destination.resolve())
                    self.manifest.write_bytes(manifest_row(asset_id(b"input"), [source.name], root=root))
                    with self.assertRaisesRegex(ValueError, "would overwrite a source image"):
                        detect_dimensions(self.manifest, self.observations, state=state)
                    self.assertEqual(self.observations.read_bytes(), previous)
                    self.assertFalse(state.exists())
                    self.assertTrue(source.is_symlink())

    @unittest.skipUnless(os.name == "posix", "requires symbolic links")
    def test_output_aliases_cannot_replace_inputs(self):
        path = self.images / "image.png"
        path.write_bytes(png((2, 3)))
        scan(self.images, self.manifest)
        linked_directory = self.root / "alias"
        linked_directory.symlink_to(self.images, target_is_directory=True)
        for target, alias in ((self.manifest, self.root / "alias.jsonl"), (path, linked_directory / path.name)):
            with self.subTest(target=target):
                if target == self.manifest:
                    alias.symlink_to(target)
                original = target.read_bytes()
                with self.assertRaisesRegex(ValueError, "would overwrite"):
                    detect_dimensions(self.manifest, alias)
                self.assertEqual(target.read_bytes(), original)
