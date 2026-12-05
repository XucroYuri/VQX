import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import PIL
from PIL import Image, ImageFile

from vqx import engine


# An isolated interpreter can observe file opens without installing a permanent
# audit hook in the test runner. Both sources are readable while status runs.
CHECK_ACCESS = """
import os
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from PIL import Image
from vqx import cli

images = Path(sys.argv.pop(1))
source_reads = []
modes = []
def observe(event, args):
    if event == 'sqlite3.connect':
        query = urlsplit(os.fsdecode(args[0])).query
        modes.append(parse_qs(query).get('mode'))
    elif event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0])).absolute()
        if path.is_relative_to(images):
            source_reads.append(str(path))

sys.addaudithook(observe)
with patch.object(Image, 'open', side_effect=AssertionError('decoded an image')) as decoder:
    code = cli.main(sys.argv[1:])
    decoder.assert_not_called()
assert not source_reads, source_reads
assert modes and all(mode == ['ro'] for mode in modes), modes
raise SystemExit(code)
"""


def snapshot(root: Path) -> dict:
    return {
        path: (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
        for path in (root, *root.rglob("*"))
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


class BatchStatusTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.images.mkdir()
        Image.new("RGB", (7, 4)).save(self.images / "a.png")
        Image.new("RGB", (7, 4), "blue").save(self.images / "b.png")
        shutil.copyfile(self.images / "a.png", self.images / "copy.png")
        self.manifest = self.root / "manifest.jsonl"
        self.output = self.root / "observations.jsonl"
        self.state = self.root / "state %2F#画.sqlite"
        engine.scan(self.images, self.manifest)
        self.rows = [json.loads(line) for line in self.manifest.read_bytes().splitlines()]

    def run_cli(self, *launcher: str, state: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", *(launcher or ("-m", "vqx")), "status",
             "--manifest", str(self.manifest), "--state", str(state or self.state)],
            capture_output=True, text=True, timeout=10,
        )

    def cli_job(self, *launcher: str, state: Path | None = None) -> dict:
        result = self.run_cli(*launcher, state=state)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def assert_job(self, job: dict, total: int, ok: int, batch: str | None = None):
        self.assertRegex(job["batch"], r"\Asha256:[0-9a-f]{64}\Z")
        self.assertEqual(job, {
            "schema": "Job/v1", "detector": "dimensions", "batch": batch or job["batch"],
            "total": total, "ok": ok, "pending": total - ok, "status": "complete" if ok == total else "pending",
        })
        for field in ("total", "ok", "pending"):
            self.assertIs(type(job[field]), int, field)

    def assert_cli_error(self, state: Path) -> str:
        result = self.run_cli(state=state)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout.strip(), "")
        return result.stderr

    def checkpoint_batch(self) -> str:
        with closing(sqlite3.connect(self.state.as_uri() + "?mode=ro", uri=True)) as db:
            key, = db.execute("SELECT DISTINCT batch FROM dimension_success").fetchone()
        return "sha256:" + key

    def test_absent_zero_length_and_unrelated_databases_are_untouched(self):
        absent = self.root / "missing parent" / self.state.name
        empty = self.root / "new.sqlite"
        sqlite3.connect(empty).close()
        self.assertEqual(empty.stat().st_size, 0)
        with closing(sqlite3.connect(self.state)) as db:
            db.execute("CREATE TABLE older_job (id INTEGER)")
            db.execute("INSERT INTO older_job VALUES (1)")
            db.commit()

        before = snapshot(self.root)
        expected = engine.batch_status(manifest=self.manifest, state=absent)
        self.assert_job(expected, 2, 0)
        for state in (absent, empty, self.state):
            with self.subTest(state=state):
                self.assertEqual(self.cli_job(state=state), expected)
                self.assertEqual(snapshot(self.root), before)

    def test_absent_checkpoint_table_retains_catalog_error_and_ignores_views(self):
        from vqx.state import read_progress

        self.state.touch()
        entries = list(engine._manifest_entries(self.manifest))
        with closing(sqlite3.connect(":memory:", isolation_level=None, cached_statements=0)) as db:
            queries = []

            def allow_first_catalog_read(action, table, column, *_):
                if action == sqlite3.SQLITE_READ and table in ("sqlite_master", "sqlite_schema") and column == "type":
                    queries.append(table)
                    if len(queries) > 1:
                        return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            db.set_authorizer(allow_first_catalog_read)
            with patch.object(sqlite3, "connect", return_value=db), self.assertRaises(ValueError) as error:
                read_progress(self.state, entries)
            self.assertTrue(str(error.exception).startswith(f"SQLite state {self.state}: "))
            self.assertEqual(error.exception.__cause__.sqlite_errorcode, sqlite3.SQLITE_AUTH)
            self.assertEqual(len(queries), 2)

        with closing(sqlite3.connect(self.state)) as db, db:
            key, _, _ = read_progress(None, entries)
            db.execute(f"CREATE VIEW dimension_success AS SELECT '{key}' AS batch")
        self.assert_job(engine.batch_status(self.manifest, self.state), len(entries), 0)

    def test_status_observes_peer_commit_between_missing_table_probes(self):
        from vqx.state import Batch, read_progress

        entries = list(engine._manifest_entries(self.manifest))
        key, total, _ = read_progress(None, entries)
        probes = []

        class Reader(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql.startswith("SELECT 1 FROM sqlite_master"):
                    probes.append(sql)
                    if len(probes) == 2:
                        peer.checkpoint(entries[0][0], (7, 4, 0))
                return super().execute(sql, parameters)

        with closing(sqlite3.connect(self.state, isolation_level=None, timeout=0)) as writer:
            peer = Batch(writer, key, model=False)
            reader = sqlite3.connect(self.state.as_uri() + "?mode=ro", uri=True, isolation_level=None,
                                     timeout=0, factory=Reader)
            with patch.object(sqlite3, "connect", return_value=reader):
                self.assertEqual(read_progress(self.state, entries), (key, total, 1))
        self.assertEqual(len(probes), 2)

    def test_empty_manifest_is_complete_with_or_without_prior_checkpoints(self):
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))
        old_batch = self.checkpoint_batch()
        self.manifest.write_bytes(b"")
        before = snapshot(self.root)
        empty = engine.batch_status(self.manifest, self.root / "absent.sqlite")
        self.assert_job(empty, 0, 0)
        self.assertNotEqual(empty["batch"], old_batch)
        self.assertEqual(self.cli_job(), empty)
        self.assertEqual(snapshot(self.root), before)

    def test_rebound_dimension_hook_reports_value_error_for_the_current_asset(self):
        dimensions = engine._dimensions
        message = "decode hook failed"

        def failed(asset, root, sources):
            raise ValueError(message)

        def first(asset, root, sources):
            engine._dimensions = failed
            return dimensions(asset, root, sources)

        for state in (None, self.state):
            with self.subTest(state=state), patch.object(engine, "_dimensions", first):
                self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=state), (1, 1))
                first_row, second_row = map(json.loads, self.output.read_bytes().splitlines())
                self.assertEqual(first_row["status"], "ok")
                self.assertEqual(second_row["asset"], self.rows[1]["asset"])
                self.assertEqual((second_row["status"], second_row["error"]), ("error", message))
                if state is not None:
                    self.assert_job(engine.batch_status(self.manifest, state), 2, 1)
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))

    def test_interrupted_detect_reports_its_checkpoint_without_reading_sources(self):
        self.output.write_bytes(b"previous output\n")
        dimensions = engine._dimensions

        def stop_on_second(asset, root, sources):
            if asset == self.rows[1]["asset"]:
                raise KeyboardInterrupt
            return dimensions(asset, root, sources)

        with patch.object(engine, "_dimensions", stop_on_second), self.assertRaises(KeyboardInterrupt):
            engine.detect_dimensions(self.manifest, self.output, state=self.state)
        self.assertEqual(self.output.read_bytes(), b"previous output\n")
        key = self.checkpoint_batch()
        before = snapshot(self.root)
        job = self.cli_job("-c", CHECK_ACCESS, str(self.images))
        self.assert_job(job, 2, 1, key)
        self.assertEqual(engine.batch_status(self.manifest, self.state), job)
        self.assertEqual(snapshot(self.root), before)

        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))
        self.images.rename(self.root / "offline")
        self.assert_job(self.cli_job(), 2, 2, key)

    def test_published_detection_errors_remain_pending_until_a_successful_retry(self):
        source = self.images / "b.png"
        original = source.read_bytes()
        source.write_bytes(b"image changed since scan")
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (1, 1))
        key = self.checkpoint_batch()
        source.write_bytes(original)
        before = snapshot(self.root)
        self.assert_job(self.cli_job(), 2, 1, key)
        self.assertEqual(snapshot(self.root), before)
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))
        self.assert_job(engine.batch_status(self.manifest, self.state), 2, 2, key)

    def test_legacy_checkpoint_table_shows_a_success_only_after_commit(self):
        key = engine.batch_status(self.manifest, self.state)["batch"]
        insert = "INSERT INTO dimension_success (batch, asset, width, height, source_index) VALUES (?, ?, 7, 4, 0)"
        with closing(sqlite3.connect(self.state)) as writer:
            writer.execute("""CREATE TABLE dimension_success (
                batch TEXT NOT NULL, asset TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
                source_index INTEGER NOT NULL CHECK (source_index >= 0), PRIMARY KEY (batch, asset)
            ) WITHOUT ROWID""")
            writer.execute(insert, (key.removeprefix("sha256:"), self.rows[0]["asset"]))
            writer.commit()
            writer.execute("BEGIN IMMEDIATE")
            writer.execute(insert, (key.removeprefix("sha256:"), self.rows[1]["asset"]))
            before = snapshot(self.root)
            self.assert_job(self.cli_job(), 2, 1, key)
            self.assertEqual(snapshot(self.root), before)
            writer.commit()
        self.assert_job(self.cli_job(), 2, 2, key)

    def test_existing_wal_database_supports_read_only_status(self):
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))
        expected = engine.batch_status(self.manifest, self.state)
        with closing(sqlite3.connect(self.state)) as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                self.skipTest("SQLite VFS does not support WAL")
        before = {path: path.read_bytes() for path in (self.state, self.manifest, self.output)}
        self.assertEqual(self.cli_job(), expected)
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_batch_identity_matches_detect_and_isolates_other_batches(self):
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))
        key = self.checkpoint_batch()
        relocated = self.root / "moved" / "formatted.jsonl"
        relocated.parent.mkdir()
        write_rows(relocated, [dict(row, root="../images", comment="same input") for row in self.rows])
        self.assert_job(engine.batch_status(relocated, self.state), 2, 2, key)
        if os.name == "posix":
            link = self.root / "image-link"
            link.symlink_to(self.images, target_is_directory=True)
            write_rows(relocated, [dict(row, root="../image-link") for row in self.rows])
            self.assert_job(engine.batch_status(relocated, self.state), 2, 2, key)
            new_images = self.root / "second-root"
            shutil.copytree(self.images, new_images)
            link.unlink()
            link.symlink_to(new_images, target_is_directory=True)
            new_job = engine.batch_status(relocated, self.state)
            self.assert_job(new_job, 2, 0)
            self.assertNotEqual(new_job["batch"], key)

        a, b = self.rows
        candidate = self.root / "other.jsonl"
        for field, rows in (
            ("source order", [dict(row, sources=row["sources"][::-1]) for row in self.rows]),
            ("root", [dict(a, root="another-root"), b]),
            ("asset", [dict(a, asset="sha256:" + "0" * 64), b]),
        ):
            with self.subTest(field=field):
                write_rows(candidate, rows)
                other = engine.batch_status(candidate, self.state)
                self.assert_job(other, 2, 0)
                self.assertNotEqual(other["batch"], key)

        write_rows(candidate, [b, a])
        reordered = engine.batch_status(candidate, self.state)
        self.assert_job(reordered, 2, 0)
        self.assertNotEqual(reordered["batch"], key)
        self.assertEqual(engine.detect_dimensions(candidate, self.output, state=self.state), (2, 0))
        self.assert_job(engine.batch_status(candidate, self.state), 2, 2, reordered["batch"])
        self.assert_job(engine.batch_status(self.manifest, self.state), 2, 2, key)

        for module, name, value in (
            (PIL, "__version__", PIL.__version__ + "+status-test"),
            (Image, "MAX_IMAGE_PIXELS", 1 if Image.MAX_IMAGE_PIXELS != 1 else None),
            (ImageFile, "LOAD_TRUNCATED_IMAGES", not ImageFile.LOAD_TRUNCATED_IMAGES),
        ):
            with self.subTest(setting=name), patch.object(module, name, value):
                other = engine.batch_status(self.manifest, self.state)
                self.assert_job(other, 2, 0)
                self.assertNotEqual(other["batch"], key)

    def test_scan_batch_identifies_the_manifest_at_its_published_location(self):
        settings = ((PIL, "__version__", PIL.__version__ + "+scan-test"),
                    (Image, "MAX_IMAGE_PIXELS", 10_000 if Image.MAX_IMAGE_PIXELS is None else None),
                    (ImageFile, "LOAD_TRUNCATED_IMAGES", not ImageFile.LOAD_TRUNCATED_IMAGES))
        inputs = [self.images, self.root / "empty"]
        inputs[1].mkdir()
        if os.name == "posix":
            (self.images / os.fsdecode(b"raw-\xff\n.png")).write_bytes((self.images / "a.png").read_bytes())
            alias = self.root / "source-link"
            alias.symlink_to(self.images, target_is_directory=True)
            inputs.append(alias)

        for directory in inputs:
            for folder in (self.root / "nested" / "snapshots", directory):
                with self.subTest(directory=directory, folder=folder):
                    target = folder / "scan.jsonl"
                    engine.scan(directory, target)
                    expected = target.read_bytes()
                    legacy = engine.batch_status(target, None)["batch"]
                    self.assertEqual(engine.scan_batch(directory, target), legacy)
                    for obj, attribute, value in settings:
                        with self.subTest(setting=attribute), patch.object(obj, attribute, value):
                            with patch.object(engine, "_manifest_entries", side_effect=AssertionError("reparsed the manifest")), \
                                    patch("vqx.state._open_database", side_effect=AssertionError("created state")):
                                batch = engine.scan_batch(directory, target)
                            self.assertEqual(engine.batch_status(target, None)["batch"], batch)
                            self.assertNotEqual(batch, legacy)
                        self.assertEqual(target.read_bytes(), expected)

    def test_scan_batch_samples_settings_after_publishing_the_manifest(self):
        before = engine.batch_status(self.manifest, None)["batch"]
        replace = Path.replace

        def change_settings_after_publication(path, target):
            published = replace(path, target)
            if target == self.manifest.resolve():
                ImageFile.LOAD_TRUNCATED_IMAGES = not ImageFile.LOAD_TRUNCATED_IMAGES
            return published

        with patch.object(Path, "replace", change_settings_after_publication), \
                patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", ImageFile.LOAD_TRUNCATED_IMAGES):
            batch = engine.scan_batch(self.images, self.manifest)
            self.assertEqual(batch, engine.batch_status(self.manifest, None)["batch"])
        self.assertNotEqual(batch, before)

    @unittest.skipUnless(os.name == "posix", "requires a directory symlink")
    def test_scan_batch_uses_the_manifest_parent_after_publication(self):
        staging = self.root / "staging"
        staging.mkdir()
        manifest = staging / "manifest.jsonl"
        moved = self.root / "nested" / "staging"
        shutil.copytree(self.images, moved.parent / self.images.name)
        original = engine.scan_batch(self.images, manifest)
        replace = Path.replace

        def relocate_after_publication(path, target):
            published = replace(path, target)
            if target == manifest:
                staging.rename(moved)
                staging.symlink_to(moved, target_is_directory=True)
            return published

        with patch.object(Path, "replace", relocate_after_publication):
            relocated = engine.scan_batch(self.images, manifest)
        self.assertEqual(manifest.resolve().parent, moved)
        self.assertEqual(relocated, engine.batch_status(manifest, None)["batch"])
        self.assertNotEqual(relocated, original)

    def test_scan_batch_leaves_a_complete_manifest_on_identity_failure(self):
        expected = self.manifest.read_bytes()
        self.manifest.write_bytes(b"previous manifest\n")
        with patch("vqx.state._batch_key", side_effect=ValueError("could not compute identity")):
            with self.assertRaisesRegex(ValueError, "could not compute identity"):
                engine.scan_batch(self.images, self.manifest)
        self.assertEqual(self.manifest.read_bytes(), expected)
        self.assertEqual(engine.scan_batch(self.images, self.manifest), engine.batch_status(self.manifest, None)["batch"])

    def test_scan_batch_does_not_hash_an_unpublished_manifest(self):
        before = snapshot(self.root)
        with patch.object(Path, "replace", side_effect=PermissionError("cannot publish")), \
                patch("vqx.state._batch_key", side_effect=AssertionError("hashed unpublished manifest")):
            with self.assertRaisesRegex(PermissionError, "cannot publish"):
                engine.scan_batch(self.images, self.manifest)
        self.assertEqual({path: value for path, value in snapshot(self.root).items() if path != self.root},
                         {path: value for path, value in before.items() if path != self.root})

    def test_expected_batch_mismatch_leaves_new_and_existing_state_untouched(self):
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state), (2, 0))
        expected_batch = self.checkpoint_batch()
        original_manifest, original_report = self.manifest.read_bytes(), self.output.read_bytes()
        changed = self.root / "reordered.jsonl"
        write_rows(changed, self.rows[::-1])
        self.assertEqual(engine.detect_dimensions(changed, self.root / "reordered-report.jsonl", state=self.state), (2, 0))
        absent = self.root / "new parent" / "state.sqlite"
        other_output = self.root / "new report parent" / "report.jsonl"
        variants = (
            ("row order", self.rows[::-1]),
            ("source order", [dict(row, sources=row["sources"][::-1]) for row in self.rows]),
            ("root", [dict(row, root="other images") for row in self.rows]),
            ("asset", [dict(self.rows[0], asset="sha256:" + "0" * 64), self.rows[1]]),
        )
        for name, rows in variants:
            write_rows(self.manifest, rows)
            with self.subTest(variant=name), patch("vqx.state._open_database", side_effect=AssertionError("opened SQLite")), \
                    patch.object(engine, "_dimensions", side_effect=AssertionError("decoded an asset")):
                before = snapshot(self.root)
                for database, report in ((self.state, self.output), (absent, other_output)):
                    with self.assertRaisesRegex(ValueError, "differ from this batch ID"):
                        engine.detect_dimensions(self.manifest, report, state=database, expected_batch=expected_batch)
                self.assertEqual(snapshot(self.root), before)

        self.manifest.write_bytes(original_manifest)
        with patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", not ImageFile.LOAD_TRUNCATED_IMAGES):
            with self.assertRaisesRegex(ValueError, "differ from this batch ID"):
                engine.detect_dimensions(self.manifest, self.output, state=self.state, expected_batch=expected_batch)
        with self.assertRaisesRegex(ValueError, "requires a SQLite state path"):
            engine.detect_dimensions(self.manifest, other_output, expected_batch=expected_batch)
        self.assertEqual(self.output.read_bytes(), original_report)
        self.assertFalse(other_output.parent.exists())
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state,
                                                 expected_batch=expected_batch), (2, 0))
        self.assertEqual(self.output.read_bytes(), original_report)

    def test_expected_batch_uses_the_same_entries_after_the_manifest_changes(self):
        from vqx import state as state_store

        expected_batch = engine.batch_status(self.manifest, None)["batch"]
        open_database = state_store._open_database
        replacement = self.root / "replacement.jsonl"
        write_rows(replacement, self.rows[::-1])

        def replace_after_key_agrees(*args, **kwargs):
            replacement.replace(self.manifest)
            return open_database(*args, **kwargs)

        with patch.object(state_store, "_open_database", replace_after_key_agrees):
            self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state,
                                                     expected_batch=expected_batch), (2, 0))
        self.assertEqual(self.checkpoint_batch(), expected_batch)
        self.assertEqual([json.loads(line)["asset"] for line in self.output.read_bytes().splitlines()],
                         [row["asset"] for row in self.rows])
        self.assertNotEqual(engine.batch_status(self.manifest, self.state)["batch"], expected_batch)

    def test_batch_record_encoding_matches_legacy_json_for_escaped_roots(self):
        from itertools import product
        from vqx.state import _batch_key

        settings = ["test/v1", "字\n\\\"", 0]
        roots = [self.root / "plain", self.root / "子目录"]
        if os.name == "posix":
            roots.extend((self.root / '子目录-"-\\', self.root / "tab\tline\n"))
        sources = [[], ["simple.png"], ["汉字/\\\n\udcff.png"], ['tab\t".png'],
                   ["汉字/\\.png", 'tab\t".png'], ["\udcff.png", "space .png"],
                   ["表\u2028.png", "🌄.png", "e\u0301.png", "\x00\x1f.png"] * 9]
        for root, selected in product(roots, sources):
            with self.subTest(root=root, sources=selected):
                assets = ["sha256:" + f"{index:064x}" for index in (1, 2)]
                entries = [(asset, root, selected) for asset in assets]
                for reverse in (False, True):
                    ordered = entries[::-1] if reverse else entries
                    digest = hashlib.sha256((json.dumps(settings) + "\n").encode("ascii"))
                    for asset, root_path, names in ordered:
                        row = [asset, str(root_path.resolve()), names]
                        digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode("ascii"))
                    self.assertEqual(_batch_key(ordered, settings), (digest.hexdigest(), 2))

    def test_batch_key_falls_back_for_subclasses_and_nonstrings(self):
        from vqx.state import _batch_key

        class Sources(list):
            def __iter__(self):
                return reversed(self)

        class Source(str):
            def __str__(self):
                raise AssertionError("JSON should encode the stored characters")

        root = self.root / "escaped 猫"
        asset = "sha256:" + "a" * 64
        values = ([42], [None], [True, "a.png"], ("x.png", "y.png"), [Source("a\t\udcff.png"), "b.png"],
                  Sources(["a.png", "b.png"]), Sources(["文件.png"]), [{"k": ["a.png", -0.0]}])
        for sources in values:
            with self.subTest(sources=sources):
                old = json.dumps([asset, str(root.resolve()), sources], separators=(",", ":"), allow_nan=False)
                expected = hashlib.sha256(("[]\n" + old + "\n").encode("ascii")).hexdigest()
                self.assertEqual(_batch_key([(asset, root, sources)], []), (expected, 1))
        for sources, error in (([float("nan")], ValueError), (["先", object()], TypeError)):
            with self.subTest(invalid=sources), self.assertRaises(error):
                _batch_key([(asset, root, sources)], [])

    def test_two_source_key_keeps_one_encoder_bound_and_observes_list_mutation(self):
        from vqx import state

        encode = state.encode_basestring_ascii
        asset = "sha256:" + "a" * 64
        root = self.root / "root"
        for replacement, expected_names in (([], ["first.png"]), (["second.png", "画.png"], ["first.png", "second.png", "画.png"])):
            with self.subTest(replacement=replacement):
                sources = ["first.png", "second.png"]
                calls = []

                def alternate(value):
                    calls.append(("alternate", value))
                    return encode(value)

                def mutate(value):
                    calls.append(("initial", value))
                    if value == "first.png":
                        sources[1:] = replacement
                        state.encode_basestring_ascii = alternate
                    return encode(value)

                expected = json.dumps([asset, str(root.resolve()), expected_names], separators=(",", ":"))
                with patch.object(state, "encode_basestring_ascii", mutate):
                    key, total = state._batch_key([(asset, root, sources)], [])
                self.assertEqual((key, total), (hashlib.sha256(("[]\n" + expected + "\n").encode("ascii")).hexdigest(), 1))
                self.assertEqual(calls, [("initial", str(root.resolve())),
                                         *(("initial", name) for name in expected_names), ("alternate", asset)])

    def test_batch_key_retains_first_resolution_per_spelling_and_respects_custom_paths(self):
        from vqx.state import _batch_key

        class ChangingPath(type(Path())):
            def __str__(self):
                return self.spelling

            def resolve(self):
                return self.target

        repeated = self.root / "alias"
        changing = ChangingPath(self.root)
        first = self.root / "first"
        second = self.root / "second"
        visits = []
        native_resolve = Path.resolve

        def resolve(path, *args, **kwargs):
            if path == repeated:
                visits.append(str(path))
                return first if len(visits) == 1 else second
            return native_resolve(path, *args, **kwargs)

        def entries():
            yield "first entry", repeated, ["a.png"]
            for index in range(260):
                yield f"other {index}", self.root / str(index), ["b.png"]
            yield "same object", repeated, ["c.png"]
            yield "same spelling", self.root / "alias", ["d.png"]
            for i, target in (("case", first), ("CASE", second), ("case", first)):
                changing.spelling, changing.target = i, target
                yield i, changing, ["e.png"]

        expected = hashlib.sha256(b"[]\n")
        with patch.object(Path, "resolve", resolve):
            result = _batch_key(entries(), [])
        for asset, root, sources in entries():
            canonical = first if root == repeated else root.resolve()
            expected.update((json.dumps([asset, str(canonical), sources], separators=(",", ":")) + "\n").encode("ascii"))
        self.assertEqual(result, (expected.hexdigest(), 266))
        self.assertEqual(visits, [str(repeated)])

    def test_batch_key_honors_dynamic_string_lookup_side_effects(self):
        from vqx.state import _batch_key

        count = 0

        class Spelling(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                nonlocal count
                count += 1
                return super().__eq__(other)

        class CustomPath(type(Path())):
            def __str__(self):
                return self.spelling

            def resolve(self):
                return self.destination()

        first, last = CustomPath("custom"), CustomPath("other")
        first.spelling, first.destination = Spelling("native"), lambda: Path("/fixed")
        last.spelling = "last"
        last.destination = lambda: Path(f"/root-{count}")
        plain = Path("native")
        entries = [(f"sha256:{index:064x}", path, ["a"]) for index, path in enumerate((first, plain, plain, last))]

        def baseline():
            digest = hashlib.sha256(b"[]\n")
            roots = {}
            for asset, root, sources in entries:
                original = str(root)
                if original not in roots:
                    roots[original] = json.dumps(str(root.resolve()), ensure_ascii=True, separators=(",", ":"))
                source_json = json.dumps(sources, ensure_ascii=True, separators=(",", ":"))
                asset_json = json.dumps(asset, ensure_ascii=True, separators=(",", ":"))
                digest.update(f"[{asset_json},{roots[original]},{source_json}]\n".encode("ascii"))
            return digest.hexdigest(), len(entries)

        expected, comparisons = baseline(), count
        count = 0
        self.assertEqual(_batch_key(entries, []), expected)
        self.assertEqual(count, comparisons)

    def test_batch_key_encodes_sources_before_the_final_root_lookup(self):
        from vqx.state import _batch_key

        root = self.root / "identity"
        asset = "sha256:" + "d" * 64
        for count in (1, 2, 4, 8, 9):
            with self.subTest(count=count):
                original = [f"原-{index}.png" for index in range(count)]
                sources = original.copy()
                lookups = 0

                class RootText(str):
                    def __hash__(self):
                        nonlocal lookups
                        lookups += 1
                        if lookups == 3:
                            sources[:] = ["changed.png"]
                        return super().__hash__()

                class Root(type(Path())):
                    def __str__(self):
                        return RootText("custom root")

                    def resolve(self):
                        return root

                expected = json.dumps([asset, str(root), original], separators=(",", ":"))
                digest = hashlib.sha256(("[]\n" + expected + "\n").encode("ascii")).hexdigest()
                self.assertEqual(_batch_key([(asset, Root("custom"), sources)], []), (digest, 1))
                self.assertEqual(lookups, 3)
                self.assertEqual(sources, ["changed.png"])

    def test_late_invalid_rows_are_rejected_with_present_and_missing_state(self):
        engine.detect_dimensions(self.manifest, self.output, state=self.state)
        first, second = self.rows
        prefix = json.dumps(first).encode("utf-8") + b"\n"
        rows = (
            [second], dict(second, schema="Manifest/v2"), dict(second, asset="sha256:bad"),
            dict(second, asset="sha256:" + "A" * 64), dict(second, root=""), dict(second, root="bad\0root"),
            dict(second, sources=[]), dict(second, sources="a.png"), dict(second, sources=[1]),
            dict(second, sources=["."]), dict(second, sources=["bad\0file"]),
            dict(second, sources=["ok.png", "../outside"]), dict(second, sources=[str(self.manifest)]),
            dict(second, metadata=[float("nan")]), dict(second, metadata=[float("inf")]),
            dict(second, metadata=[float("-inf")]), dict(second, asset=first["asset"]),
        )
        bad_lines = [json.dumps(row).encode("utf-8") for row in rows] + [b"\xff"]
        missing = self.root / "missing" / "batch.sqlite"
        for line in bad_lines:
            with self.subTest(line=line):
                self.manifest.write_bytes(prefix + line + b"\n")
                before = snapshot(self.root)
                for state in (self.state, missing):
                    with self.assertRaisesRegex(ValueError, r"manifest\.jsonl:2:"):
                        engine.batch_status(self.manifest, state)
                self.assertEqual(snapshot(self.root), before)
        self.manifest.write_bytes(prefix + b"{\n")
        before = snapshot(self.root)
        self.assertIn("manifest.jsonl:2:", self.assert_cli_error(self.state))
        self.assertEqual(snapshot(self.root), before)

    def test_cli_rejects_invalid_state_files_without_changing_them(self):
        self.state.write_bytes(b"not a SQLite database")
        paths = [self.state, self.images, self.state / "child.sqlite"]
        if hasattr(os, "mkfifo"):
            fifo = self.root / "state.pipe"
            os.mkfifo(fifo)
            paths.append(fifo)
        before = snapshot(self.root)
        for path in paths:
            with self.subTest(state=path):
                self.assert_cli_error(path)
                self.assertEqual(snapshot(self.root), before)


if __name__ == "__main__":
    unittest.main()
