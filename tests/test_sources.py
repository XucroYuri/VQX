import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

from vqx import engine
from vqx.engine import detect_dimensions, scan


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dimensions"


def jsonl_row(record: dict) -> bytes:
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "vqx", *map(str, args)],
        capture_output=True, text=True, timeout=10,
    )


class SourceListTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.images.mkdir()
        self.sources = self.root / "selection.json"
        self.manifest = self.root / "manifest.jsonl"

    def select(self, entries: list):
        self.sources.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")

    def assert_rejected(self, output: Path):
        previous = output.read_bytes() if output.exists() else None
        with self.assertRaises((OSError, ValueError)):
            scan(self.images, output, sources=self.sources)
        if previous is None:
            self.assertFalse(output.exists())
        else:
            self.assertEqual(output.read_bytes(), previous)

    @unittest.skipUnless(os.name == "posix", "uses POSIX path spelling")
    def test_posix_path_components_match_native_join_and_split(self):
        bases = ("", "/", "//", "//server", "relative", "/images", "/images/link/..", "/images/\udcff", "relative/..")
        components = ("", ".", "..", "a", "...", "图", "\udcff", "\t", r"a\b", r"\root", "C:leaf", "x\0")
        spellings = {separator.join(parts) for n in (1, 2, 3) for parts in product(components, repeat=n)
                     for separator in ("/", "//")}
        for name in spellings:
            if not engine._relative_source(name):
                continue
            relative = os.path.normpath(name)
            for base in bases:
                path = os.path.join(base, relative)
                self.assertEqual(engine._posix_source_paths(base, name), (path, *os.path.split(path), relative))

    @unittest.skipUnless(os.name == "posix", "uses POSIX path spelling")
    def test_flat_posix_paths_preserve_custom_split_and_separator_callbacks(self):
        calls = []

        class Name(str):
            def __contains__(self, item):
                calls.append(("contains", item))
                return super().__contains__(item)

            def rpartition(self, separator):
                calls.append(("rpartition", separator))
                return "virtual-parent", separator, "different-leaf"

        class Base(str):
            def endswith(self, suffix):
                calls.append(("endswith", suffix))
                return True

            def __format__(self, spec):
                raise AssertionError("custom root used native string formatting")

        name = Name("flat.png")
        joined = engine._posix_source_paths("/images", name)
        self.assertEqual(joined, ("/images/flat.png", "/images/virtual-parent", "different-leaf", name))
        self.assertIs(joined[-1], name)
        self.assertEqual(calls, [("contains", "/"), ("rpartition", "/")])
        calls.clear()
        base = Base("/hooked")
        joined = engine._posix_source_paths(base, "flat.png")
        self.assertEqual(joined, ("/hookedflat.png", base, "flat.png", "flat.png"))
        self.assertIs(joined[1], base)
        self.assertEqual(calls, [("endswith", "/")])

    @unittest.skipUnless(os.name == "posix", "uses POSIX path spelling")
    def test_flat_posix_path_allocates_one_long_joined_string(self):
        import tracemalloc

        if tracemalloc.is_tracing():
            self.skipTest("requires an isolated allocation trace")
        base = "/" + "a" * (256 * 1024)
        name = "tile.png"
        tracemalloc.start()
        try:
            path, parent, leaf, relative = engine._posix_source_paths(base, name)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(path, base + "/" + name)
        self.assertIs(parent, base)
        self.assertEqual((leaf, relative), (name, name))
        self.assertLess(peak, len(base) * 3 // 2)

    def test_single_name_lists_serialize_identically_for_list_subclasses(self):
        from vqx.state import _batch_key

        class Names(list):
            pass

        published, keys = [], []
        for index, factory in enumerate((list, Names)):
            with self.subTest(factory=factory.__name__):
                output = self.root / f"manifest-{index}.jsonl"
                engine._write_manifest(output, "images", {b"\x00": factory(["singular.png"])})
                published.append(output.read_bytes())
                # A list subclass keeps the generic encoder, which must agree with
                # the manual single-element splice used by `_write_manifest`.
                keys.append(_batch_key([("sha256:" + "0" * 64, self.root, factory(["singular.png"]))], []))
                self.assertIn(b'"sources":["singular.png"]', published[-1])
        self.assertEqual(published[0], published[1])
        self.assertEqual(keys[0], keys[1])

    def test_relative_source_matches_host_path_parts(self):
        components = (
            "", ".", "..", "leaf", "...", "..leaf", "leaf..", r"dir\..\leaf", r"\root",
            "C:leaf", "原图", "\n", "..\n", "\0", "a\0b",
        )
        for length in (1, 2, 3):
            for parts in product(components, repeat=length):
                for separator in ("/", "//"):
                    value = separator.join(parts)
                    path = Path(value)
                    expected = bool(
                        value and "\0" not in value and path.parts and not path.anchor and ".." not in path.parts
                    )
                    self.assertIs(engine._relative_source(value), expected, repr(value))

        for value in (None, False, 3, b"leaf", Path("leaf"), ["leaf"], {"name": "leaf"}):
            self.assertIs(engine._relative_source(value), False, repr(value))

    def test_singleton_source_is_validated_before_any_path_checks(self):
        output = self.root / "observations.jsonl"
        for source in ("/absolute", "../escape", "folder/../safe", "", None, 3, "\u0000"):
            with self.subTest(source=source):
                self.manifest.write_bytes(jsonl_row({
                    "schema": "Manifest/v1", "asset": "sha256:" + "0" * 64,
                    "root": "images", "sources": [source],
                }))
                with (patch.object(Path, "resolve", side_effect=AssertionError("invalid source was resolved")),
                      patch.object(os, "lstat", side_effect=AssertionError("invalid source was inspected")),
                      self.assertRaisesRegex(ValueError, "expected sources to list relative paths within root")):
                    list(engine._detection_entries(self.manifest, output, set()))

    def test_detect_preserves_redundant_manifest_source_spelling(self):
        data = (EXAMPLE / "images" / "tile.png").read_bytes()
        (self.images / "tile.png").write_bytes(data)
        names = ["missing.png", ".//tile.png/.", "tile.png"]
        self.manifest.write_bytes(jsonl_row({
            "schema": "Manifest/v1", "asset": "sha256:" + hashlib.sha256(data).hexdigest(),
            "root": "images/../images", "sources": names,
        }))
        observations = self.root / "observations.jsonl"
        self.assertEqual(detect_dimensions(self.manifest, observations), (1, 0))
        result = json.loads(observations.read_bytes())
        self.assertEqual(result["sources"], names)
        self.assertEqual(result["source"], names[1])

    def test_cli_selects_and_decodes_extensionless_image(self):
        data = (EXAMPLE / "images" / "tile.png").read_bytes()
        (self.images / "nested").mkdir()
        names = ["nested/原图", "z.data"]
        for name in names:
            (self.images / name).write_bytes(data)
        (self.images / "unlisted.png").write_bytes(b"unselected image")
        self.select(["z.data", "./nested//原图", "z.data"])

        result = run_cli("scan", self.images, "--sources", self.sources, "--out", self.manifest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("assets=1 sources=2", result.stdout)
        asset = "sha256:" + hashlib.sha256(data).hexdigest()
        self.assertEqual(self.manifest.read_bytes(), jsonl_row({
            "schema": "Manifest/v1", "asset": asset, "root": "images", "sources": names,
        }))

        observations = self.root / "observations.jsonl"
        result = run_cli(
            "detect", "--manifest", self.manifest, "--detector", "dimensions", "--out", observations,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(observations.read_bytes(), jsonl_row({
            "schema": "Observation/v1", "asset": asset, "detector": "dimensions", "dimension": "image.size",
            "sources": names, "status": "ok", "value": {"width": 32, "height": 18}, "source": names[0],
        }))

    def test_permutations_match_directory_scan_bytes_and_cache(self):
        shutil.copytree(EXAMPLE / "images", self.images, dirs_exist_ok=True)
        discovered = self.root / "discovered.jsonl"
        self.assertEqual(scan(self.images, discovered), (2, 3))
        expected = discovered.read_bytes()
        self.assertEqual(expected, (EXAMPLE / "manifest.jsonl").read_bytes())

        for order in permutations(("./tile.png", "versions//./tile-copy.png", "truncated.png")):
            with self.subTest(order=order):
                self.select([*order, order[0], Path(order[-1]).as_posix()])
                self.assertEqual(scan(self.images, self.manifest, sources=self.sources), (2, 3))
                self.assertEqual(self.manifest.read_bytes(), expected)
                batch = engine.scan_batch(self.images, self.manifest, sources=self.sources)
                self.assertEqual(self.manifest.read_bytes(), expected)
                self.assertEqual(batch, engine.batch_status(discovered, None)["batch"])

        state = self.root / "state.sqlite"
        observations = self.root / "observations.jsonl"
        self.assertEqual(detect_dimensions(discovered, observations, state=state), (1, 1))
        snapshot = observations.read_bytes()
        self.assertEqual(snapshot, (EXAMPLE / "observations.jsonl").read_bytes())

        subset = self.root / "subset.jsonl"
        self.select(["tile.png", "truncated.png"])
        self.assertEqual(scan(self.images, subset, sources=self.sources), (2, 2))
        for source in ("tile.png", "versions/tile-copy.png"):
            (self.images / source).write_bytes(b"changed after scan")
        self.assertEqual(detect_dimensions(self.manifest, observations, state=state), (1, 1))
        self.assertEqual(observations.read_bytes(), snapshot)
        self.assertEqual(detect_dimensions(subset, observations, state=state), (0, 2))

    def test_equivalent_list_spellings_preserve_manifest_hashes_and_order(self):
        copy = r"take\..\.原图" if os.name == "posix" else "take-copy"
        files = {"album/.原图": b"b", "album/frame.v2..raw": b"a", f"album/{copy}": b"a"}
        (self.images / "album").mkdir()
        groups = {}
        for name, data in files.items():
            (self.images / name).write_bytes(data)
            asset = "sha256:" + hashlib.sha256(data).hexdigest()
            groups.setdefault(asset, []).append(name)
        expected = b"".join(
            jsonl_row({"schema": "Manifest/v1", "asset": asset, "root": "images", "sources": sorted(names)})
            for asset, names in sorted(groups.items())
        )

        for prefix, separator, suffix in product(("", "./"), ("/", "//./"), ("", "/.")):
            with self.subTest(prefix=prefix, separator=separator, suffix=suffix):
                aliases = [prefix + name.replace("/", separator) + suffix for name in reversed(files)]
                self.select([*aliases, "./" + aliases[0], aliases[-1]])
                self.assertEqual(scan(self.images, self.manifest, sources=self.sources), (2, 3))
                self.assertEqual(self.manifest.read_bytes(), expected)

    def test_empty_and_partial_selections_skip_unlisted_subtree(self):
        (self.images / "keep.txt").write_bytes(b"not an image")
        ignored = self.images / "unlisted"
        ignored.mkdir()
        (ignored / "other.png").write_bytes(b"other")
        scandir = os.scandir

        def guarded_scandir(path):
            if isinstance(path, (str, os.PathLike)) and Path(path) == ignored:
                self.fail("scan entered an unlisted directory")
            return scandir(path)

        with patch.object(os, "scandir", guarded_scandir):
            for entries, counts in ((["keep.txt"], (1, 1)), ([], (0, 0))):
                with self.subTest(entries=entries):
                    self.select(entries)
                    self.assertEqual(scan(self.images, self.manifest, sources=self.sources), counts)
        self.assertEqual(self.manifest.read_bytes(), b"")

    def test_manifest_serialization_matches_compact_json_for_native_source_names(self):
        names = ["plain.png", "子目录/图.png", "引号 ‘图’.png", "emoji-🖼.png", "unicode\u2028break.png"]
        roots = ["scanned", "图片 🖼"]
        if os.name == "posix":
            roots.append('root-"-\\-\n-' + os.fsdecode(b"\xff"))
            names.extend(['tab\tquote".png', "literal\\backslash.png", "newline\n.png", os.fsdecode(b"raw-\xff.png")])
        for directory in roots:
            with self.subTest(root=directory):
                root = self.root / directory
                groups = {}
                for index, name in enumerate(names):
                    data = b"one" if index == 0 else bytes([index % 2])
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    digest = "sha256:" + hashlib.sha256(data).hexdigest()
                    groups.setdefault(digest, []).append(name)
                expected = "".join(
                    json.dumps({"schema": "Manifest/v1", "asset": asset, "root": directory, "sources": sorted(paths)},
                               ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                    for asset, paths in sorted(groups.items())
                ).encode("utf-8", "backslashreplace")
                self.sources.write_text(json.dumps([f"./{name}" for name in reversed(names)]), encoding="utf-8")
                for sources in (None, self.sources):
                    self.assertEqual(scan(root, self.manifest, sources=sources), (len(groups), len(names)))
                    self.assertEqual(self.manifest.read_bytes(), expected)
                    self.assertEqual(engine.scan_batch(root, self.manifest, sources=sources),
                                     engine.batch_status(self.manifest, None)["batch"])
                    self.assertEqual(self.manifest.read_bytes(), expected)

    def test_checksum_reference_keeps_canonical_hex_and_exact_source_names(self):
        benchmarks = Path(__file__).resolve().parents[1] / "benchmarks"
        with patch.object(sys, "path", [str(benchmarks), *sys.path]):
            from bench_scan import scan_with_sha256sum

        name = "source.png"
        (self.images / name).write_bytes(b"content")
        self.select([name])
        digest = hashlib.sha256(b"content").hexdigest()
        self.assertEqual(scan(self.images, self.manifest), (1, 1))
        prior = self.manifest.read_bytes()
        for hex_text, returned_name in ((digest, name), (digest.upper(), name), (digest[:-2] + "  ", name),
                                        (digest[:-2] + "xx", name), (digest, "other.png")):
            with self.subTest(digest=hex_text, returned=returned_name):
                output = f"{hex_text}  {returned_name}\0".encode("ascii")
                with patch.object(subprocess, "check_output", return_value=output):
                    if (hex_text, returned_name) == (digest, name):
                        self.assertEqual(scan_with_sha256sum("sha256sum", self.images, self.manifest,
                                                             sources=self.sources), (1, 1))
                    else:
                        with self.assertRaisesRegex(ValueError, "unexpected sha256sum result"):
                            scan_with_sha256sum("sha256sum", self.images, self.manifest, sources=self.sources)
                self.assertEqual(self.manifest.read_bytes(), prior)

    def test_malformed_or_unavailable_list_preserves_manifest(self):
        self.manifest.write_bytes(b"previous manifest\n")
        self.assert_rejected(self.manifest)  # LIST does not exist yet.
        for name in ("a", "b\ufffdd", "bd"):
            (self.images / name).write_bytes(b"regular source")
        for document in (
            b"", b'"a"', b'{}', b'{"sources":["a"]}', b'["a",]', b'["a"]\n[]',
            b'["a", "b\xffd"]', '["a"]'.encode("utf-16"), '["a"]'.encode("utf-32-le"),
        ):
            with self.subTest(document=document):
                self.sources.write_bytes(document)
                self.assert_rejected(self.manifest)

    def test_invalid_entries_abort_the_whole_scan(self):
        good = self.images / "good.png"
        good.write_bytes(b"selected file")
        (self.images / "sub").mkdir()
        (self.root / "outside").write_bytes(b"outside")
        self.manifest.write_bytes(b"previous manifest\n")
        for invalid in (
            "", ".", "././", "bad\0name", str(good), "sub/../good.png", "../outside",
            None, False, 2, ["good.png"], {"name": "good.png"}, "missing", "sub", "good.png/child",
        ):
            with self.subTest(entry=invalid):
                self.select(["good.png", invalid])
                self.assert_rejected(self.manifest)

    @unittest.skipUnless(os.name == "posix", "requires symbolic links")
    def test_only_the_root_argument_may_be_a_symlink(self):
        real = self.images / "real"
        leaf = real / "nested" / "leaf"
        leaf.parent.mkdir(parents=True)
        leaf.write_bytes(b"inside")
        root_link = self.root / "root-link"
        root_link.symlink_to(self.images, target_is_directory=True)
        self.select(["real/nested/leaf"])
        self.assertEqual(scan(root_link, self.manifest, sources=self.sources), (1, 1))
        previous = self.manifest.read_bytes()
        self.assertEqual(json.loads(previous)["root"], "images")

        (self.root / "outside").write_bytes(b"outside")
        (self.images / "file-link").symlink_to(leaf)
        (leaf.parent / "sibling").symlink_to(leaf)
        (self.images / "directory-link").symlink_to(real, target_is_directory=True)
        (real / "outside-link").symlink_to(self.root, target_is_directory=True)
        file_error = "expected a regular source file without a symbolic link"
        parent_error = "source parent passes through a symbolic link"
        for name, reason in (
            ("file-link", file_error),
            ("real//nested/./sibling", file_error),
            ("directory-link/nested/leaf", parent_error),
            ("directory-link/nested/missing", parent_error),
            ("real/outside-link/outside", parent_error),
        ):
            with self.subTest(name=name):
                self.select(["real/nested/leaf", "real//nested/./leaf", name])
                with self.assertRaises(ValueError) as error:
                    scan(self.images, self.manifest, sources=self.sources)
                self.assertEqual(
                    str(error.exception), f"{self.sources.resolve()}: source 3: {reason}: {Path(name)}",
                )
                self.assertEqual(self.manifest.read_bytes(), previous)

    def test_list_selected_source_and_image_output_are_protected(self):
        source = self.images / "payload.data"
        source.write_bytes(b"selected non-image suffix")
        self.select([source.name])
        for output in (self.sources, source, self.images / "new.JpEg"):
            with self.subTest(output=output):
                self.assert_rejected(output)

    @unittest.skipUnless(os.name == "posix", "requires symbolic and hard links")
    def test_output_aliases_leave_original_inputs_intact(self):
        source = self.images / "payload.data"
        source.write_bytes(b"selected non-image suffix")
        copy = self.images / "copy"
        copy.hardlink_to(source)
        self.select([source.name, copy.name])
        for protected in (self.sources, source):
            with self.subTest(protected=protected):
                before = protected.read_bytes()
                original = protected.stat()
                symlink = self.root / (protected.name + ".symlink")
                symlink.symlink_to(protected)
                self.assert_rejected(symlink)
                self.assertTrue(symlink.samefile(protected))

                hardlink = self.root / (protected.name + ".hardlink")
                hardlink.hardlink_to(protected)
                self.assertTrue(hardlink.samefile(protected))
                self.assertEqual(scan(self.images, hardlink, sources=self.sources), (1, 2))
                self.assertEqual(protected.read_bytes(), before)
                self.assertTrue(os.path.samestat(original, protected.stat()))
                self.assertFalse(hardlink.samefile(protected))
                self.assertEqual(json.loads(hardlink.read_bytes())["sources"], [copy.name, source.name])

        self.assertEqual(scan(self.images, self.manifest, sources=self.sources), (1, 2))
        self.assertEqual(json.loads(self.manifest.read_bytes())["sources"], [copy.name, source.name])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires a named pipe")
    def test_cli_rejects_fifo_without_waiting_for_a_writer(self):
        (self.images / "good").write_bytes(b"valid source")
        os.mkfifo(self.images / "pipe")
        self.select(["good", "pipe"])
        previous = b"previous manifest\n"
        self.manifest.write_bytes(previous)
        result = run_cli("scan", self.images, "--sources", self.sources, "--out", self.manifest)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue(result.stderr)
        self.assertEqual(self.manifest.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
