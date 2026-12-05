import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

import PIL
from PIL import Image, ImageFile

from vqx import engine


def record(data: bytes, *sources: str, root: str = "images") -> dict:
    return {
        "schema": "Manifest/v1", "asset": "sha256:" + hashlib.sha256(data).hexdigest(),
        "root": root, "sources": list(sources),
    }


def write_manifest(path: Path, *records: dict) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def observations(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


# Exit inside the third decode, before it can enter the journal or the output.
CRASH_ON_THIRD = """
import os
import sys
from vqx import cli, engine

pixel_size = engine._pixel_size
calls = 0
def interrupt(data):
    global calls
    calls += 1
    if calls == 3:
        os._exit(87)
    return pixel_size(data)

engine._pixel_size = interrupt
raise SystemExit(cli.main(sys.argv[1:]))
"""


CRASH_IN_FIRST_CHECKPOINT = """
import os
import sqlite3
import sys
from vqx import cli

connect = sqlite3.connect

def interrupted_connection(*args, **kwargs):
    database = connect(*args, **kwargs)
    def before_statement(sql):
        if sql.lstrip().startswith('INSERT INTO dimension_success'):
            os._exit(88)
    database.set_trace_callback(before_statement)
    return database

sqlite3.connect = interrupted_connection
raise SystemExit(cli.main(sys.argv[1:]))
"""


# Spill uncommitted pages before exiting so SQLite needs its rollback journal.
LEAVE_HOT_JOURNAL = """
import os
import sqlite3
import sys
from pathlib import Path

path = Path(sys.argv[1])
database = sqlite3.connect(path, isolation_level=None)
database.execute('PRAGMA journal_mode=DELETE').fetchone()
database.execute('PRAGMA cache_size=1')
database.execute('BEGIN IMMEDIATE')
database.executemany('INSERT INTO dimension_success VALUES (?, ?, 2, 3, 0)',
                     (('uncommitted', str(n)) for n in range(3000)))
journal = path.with_name(path.name + '-journal')
assert journal.read_bytes()[:8] == bytes.fromhex('d9d505f920a163d7')
os._exit(89)
"""


# Both CLIs open the same initially absent DB and publish to the same path. The
# worker holding the original source waits for its rival to publish the fallback.
# A worker that holds a DB lock through decode can finish after the bounded wait.
RACING_WORKER = """
import sys
import time
from pathlib import Path
from vqx import cli, engine

role, shared_output = sys.argv[1], Path(sys.argv[2])
folder = shared_output.parent
def wait_for(path, timeout=3):
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return path.exists()

peer = 'fallback' if role == 'primary' else 'primary'
(folder / (role + '.ready')).touch()
if not wait_for(folder / (peer + '.ready'), timeout=8):
    raise TimeoutError('peer did not reach the CLI entry point')

resolve = engine._dimensions
def race(asset, root, sources):
    decoded = folder / 'decoded-primary'
    if role == 'primary':
        result = resolve(asset, root, sources)
        (root / sources[0]).unlink()
        decoded.touch()
        wait_for(folder / 'fallback.jsonl')
        return result
    wait_for(decoded)
    return resolve(asset, root, sources)

engine._dimensions = race
status = cli.main(sys.argv[3:])
if status == 0:
    (folder / (role + '.jsonl')).write_bytes(shared_output.read_bytes())
raise SystemExit(status)
"""


class DimensionsBatchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.images.mkdir()
        self.manifest = self.root / "manifest.jsonl"
        self.output = self.root / "observations.jsonl"
        self.state = self.root / "state.sqlite"

    def image(self, name: str, size: tuple[int, int]) -> bytes:
        path = self.images / name
        Image.new("RGB", size).save(path, format="PNG")
        return path.read_bytes()

    def run_batch(self, *, manifest: Path | None = None, output: Path | None = None) -> tuple[int, int]:
        return engine.detect_dimensions(manifest or self.manifest, output or self.output, state=self.state)

    def command(self, *launcher: str) -> list[str]:
        return [
            sys.executable, "-B", *(launcher or ("-m", "vqx")), "detect",
            "--manifest", str(self.manifest), "--detector", "dimensions",
            "--out", str(self.output), "--state", str(self.state),
        ]

    def successes(self) -> list[tuple]:
        with closing(sqlite3.connect(self.state.as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute(
                "SELECT asset, width, height, source_index FROM dimension_success ORDER BY asset"
            ).fetchall()

    def test_cached_fallback_republishes_exact_snapshot_to_new_output(self):
        row = record(self.image("copy.png", (11, 5)), "gone.png", "copy.png")
        write_manifest(self.manifest, row)
        reference = self.root / "reference.jsonl"
        self.assertEqual(engine.detect_dimensions(self.manifest, reference), (1, 0))
        expected = reference.read_bytes()
        self.assertEqual(json.loads(expected)["source"], "copy.png")
        self.assertEqual(self.run_batch(), (1, 0))
        self.assertEqual(self.output.read_bytes(), expected)
        self.assertEqual(self.successes(), [(row["asset"], 11, 5, 1)])

        (self.images / "copy.png").unlink()
        replay = self.root / "replay.jsonl"
        with patch.object(engine, "_dimensions", side_effect=AssertionError("resolved a cached asset")):
            self.assertEqual(self.run_batch(output=replay), (1, 0))
        self.assertEqual(replay.read_bytes(), expected)
        self.assertEqual(self.successes(), [(row["asset"], 11, 5, 1)])
        self.assertEqual(engine.detect_dimensions(self.manifest, replay), (0, 1))

    def test_losing_checkpoint_publishes_the_committed_source(self):
        data = self.image("first.png", (11, 5))
        (self.images / "second.png").write_bytes(data)
        row = record(data, "first.png", "second.png")
        write_manifest(self.manifest, row)
        competing_output = self.root / "competing.jsonl"
        dimensions = engine._dimensions

        def decode_and_pause(asset, root, sources):
            first = dimensions(asset, root, sources)
            (self.images / "first.png").unlink()
            with patch.object(engine, "_dimensions", dimensions):
                self.assertEqual(self.run_batch(output=competing_output), (1, 0))
            return first

        with patch.object(engine, "_dimensions", decode_and_pause):
            self.assertEqual(self.run_batch(), (1, 0))
        self.assertEqual(self.output.read_bytes(), competing_output.read_bytes())
        self.assertEqual(json.loads(self.output.read_bytes())["source"], "second.png")
        self.assertEqual(self.successes(), [(row["asset"], 11, 5, 1)])

    def test_duplicate_source_names_keep_the_first_checkpoint_index(self):
        data = self.image("same.png", (11, 5))
        row = record(data, "same.png", "same.png")
        write_manifest(self.manifest, row)
        with patch.object(Path, "read_bytes", side_effect=(b"changed", data)):
            self.assertEqual(self.run_batch(), (1, 0))
        self.assertEqual(json.loads(self.output.read_bytes())["source"], "same.png")
        self.assertEqual(self.successes(), [(row["asset"], 11, 5, 0)])

    def test_publication_locks_competing_writers_only_when_errors_need_reconciliation(self):
        data = self.image("first.png", (11, 5))
        write_manifest(self.manifest, record(data, "first.png"))
        replacement = Path.replace
        busy = []

        def check_lock(path, destination):
            if destination == self.output:
                with closing(sqlite3.connect(self.state, timeout=0, isolation_level=None)) as writer:
                    try:
                        writer.execute("BEGIN IMMEDIATE")
                    except sqlite3.OperationalError as exc:
                        self.assertEqual(exc.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                        busy.append(True)
                    else:
                        writer.execute("ROLLBACK")
                        busy.append(False)
            return replacement(path, destination)

        (self.images / "first.png").unlink()
        with patch.object(Path, "replace", check_lock):
            self.assertEqual(self.run_batch(), (0, 1))
            (self.images / "first.png").write_bytes(data)
            self.assertEqual(self.run_batch(), (1, 0))
            self.assertEqual(self.run_batch(), (1, 0))
        self.assertEqual(busy, [True, False, False])

    def test_invalid_saved_source_stops_before_later_misses(self):
        first = record(self.image("first.png", (11, 5)), "first.png")
        second = record(self.image("second.png", (5, 11)), "second.png")
        write_manifest(self.manifest, first, second)
        self.assertEqual(self.run_batch(), (2, 0))
        before = self.output.read_bytes()
        for invalid in (1, 0.5, "not an index"):
            with self.subTest(invalid=invalid):
                with closing(sqlite3.connect(self.state)) as db, db:
                    db.execute("DELETE FROM dimension_success WHERE asset=?", (second["asset"],))
                    db.execute("UPDATE dimension_success SET source_index=? WHERE asset=?", (invalid, first["asset"]))
                with self.assertRaisesRegex(ValueError, "invalid saved source index"):
                    self.run_batch()
                self.assertEqual(self.successes(), [(first["asset"], 11, 5, invalid)])
                self.assertEqual(self.output.read_bytes(), before)

    def test_saved_dimension_validation_keeps_source_index_precedence(self):
        class Number(int):
            pass

        for result, field in (((True, 1, True), "source index"), ((True, 1, False), "dimensions"),
                              ((Number(4), 1, 0), "dimensions"), ((2, 4, 1.0), "source index"),
                              ((0, -3, False), None), ((2, 4, Number(0)), None)):
            with self.subTest(result=result, field=field):
                if field is None:
                    self.assertIsNone(engine._validate_dimensions("asset", ["one.png"], result))
                else:
                    with self.assertRaises(sqlite3.DatabaseError) as caught:
                        engine._validate_dimensions("asset", ["one.png"], result)
                    self.assertEqual(str(caught.exception), f"invalid saved {field} for asset asset")

    def test_invalid_saved_dimensions_stop_full_and_partial_replay(self):
        kept, corrupt, last = [
            record(self.image(f"{width}.png", (width, 5)), f"{width}.png") for width in (3, 7, 11)
        ]
        write_manifest(self.manifest, kept, corrupt, last)
        self.assertEqual(self.run_batch(), (3, 0))
        previous = self.output.read_bytes()
        unopened = self.root / "new-report-directory" / "report.jsonl"
        asset = corrupt["asset"]
        with closing(sqlite3.connect(self.state, isolation_level=None)) as db:
            for partial in (False, True):
                if partial:
                    db.execute("DELETE FROM dimension_success WHERE asset=?", (last["asset"],))
                for invalid in (3.5, "unknown", b"unknown"):
                    for width, height in ((invalid, 5), (7, invalid)):
                        with self.subTest(partial=partial, width=width, height=height):
                            db.execute("UPDATE dimension_success SET width=?, height=? WHERE asset=?",
                                       (width, height, asset))
                            committed = self.successes()
                            with patch.object(engine, "_dimensions", side_effect=AssertionError("unexpected decode")):
                                for destination in (self.output, unopened):
                                    with self.assertRaisesRegex(ValueError, f"invalid saved dimensions.*{asset}"):
                                        self.run_batch(output=destination)
                            self.assertFalse(unopened.parent.exists())
                            self.assertEqual(self.output.read_bytes(), previous)
                            self.assertEqual(self.successes(), committed)

    def test_reconciliation_rejects_invalid_dimensions_from_a_competing_writer(self):
        kept = record(self.image("kept.png", (3, 5)), "kept.png")
        pending = record(self.image("pending.png", (7, 5)), "pending.png")
        write_manifest(self.manifest, kept, pending)
        self.assertEqual(self.run_batch(), (2, 0))
        previous = self.output.read_bytes()
        asset = pending["asset"]
        dimensions = engine._dimensions
        with closing(sqlite3.connect(self.state, isolation_level=None, timeout=0)) as writer:
            def competing_checkpoint(asset, root, sources):
                writer.execute(
                    "INSERT INTO dimension_success (batch, asset, width, height, source_index) "
                    "SELECT batch, ?, 7.5, 5, 0 FROM dimension_success WHERE asset=?", (asset, kept["asset"]),
                )
                return dimensions(asset, root, sources)

            for available in (True, False):
                with self.subTest(source_available=available):
                    writer.execute("DELETE FROM dimension_success WHERE asset=?", (asset,))
                    if not available:
                        (self.images / "pending.png").unlink()
                    with patch.object(engine, "_dimensions", side_effect=competing_checkpoint) as decode:
                        with self.assertRaisesRegex(ValueError, f"invalid saved dimensions.*{asset}"):
                            self.run_batch()
                    decode.assert_called_once()
                    self.assertEqual(self.output.read_bytes(), previous)
                    self.assertEqual(self.successes(), sorted([(kept["asset"], 3, 5, 0), (asset, 7.5, 5, 0)]))

    def test_error_reconciliation_keeps_committed_values_and_manifest_order(self):
        from vqx.state import open_batch

        records = [record(bytes([index]), f"original-{index}.png", f"backup-{index}.png") for index in range(24)]
        write_manifest(self.manifest, *records)
        key = engine.batch_status(self.manifest, None)["batch"].removeprefix("sha256:")
        entries = list(engine._manifest_entries(self.manifest))
        for missing, adopted in ((1, 0), (1, 1), (3, 2), (3, 3), (4, 2), (24, 0), (24, 1)):
            with self.subTest(missing=missing, adopted=adopted):
                self.state = self.root / f"reconcile-{missing}-{adopted}.sqlite"
                with open_batch(self.state, entries) as batch:
                    batch.ensure_schema()
                    for row in records[missing:]:
                        batch.checkpoint(row["asset"], (17, 19, 0))
                attempts, replacements = [], []
                replace = Path.replace
                with closing(sqlite3.connect(self.state, isolation_level=None, timeout=0)) as peer:
                    def evaluate(asset, root, sources):
                        attempts.append(asset)
                        if len(attempts) <= adopted:
                            peer.execute("INSERT INTO dimension_success VALUES (?, ?, ?, ?, ?)", (key, asset, 7, 5, 1))
                        raise ValueError(f"temporarily unavailable: {sources[0]}")

                    def check_lock(path, destination):
                        with self.assertRaises(sqlite3.OperationalError) as locked:
                            peer.execute("BEGIN IMMEDIATE")
                        self.assertEqual(locked.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                        replacements.append(destination)
                        return replace(path, destination)

                    with patch.object(engine, "_dimensions", evaluate), patch.object(Path, "replace", check_lock):
                        self.assertEqual(self.run_batch(), (len(records) - missing + adopted, missing - adopted))
                    peer.execute("BEGIN IMMEDIATE")
                    peer.execute("ROLLBACK")
                self.assertEqual(replacements, [self.output])
                self.assertEqual(attempts, [row["asset"] for row in records[:missing]])
                observed = observations(self.output)
                self.assertEqual([row["asset"] for row in observed], [row["asset"] for row in records])
                for index, row in enumerate(observed):
                    if index < adopted:
                        self.assertEqual((row["status"], row["value"], row["source"]), ("ok", {"width": 7, "height": 5}, f"backup-{index}.png"))
                    elif index < missing:
                        self.assertEqual((row["status"], row["error"]), ("error", f"temporarily unavailable: original-{index}.png"))
                    else:
                        self.assertEqual((row["status"], row["value"], row["source"]), ("ok", {"width": 17, "height": 19}, f"original-{index}.png"))
                self.assertEqual(len(self.successes()), len(records) - missing + adopted)

    def test_reconciliation_preserves_custom_error_key_hash_calls(self):
        from vqx.state import open_batch

        calls = 0

        class Asset(str):
            def __hash__(self):
                nonlocal calls
                calls += 1
                if calls > 3:
                    raise RuntimeError("unexpected hash of failed asset")
                return super().__hash__()

        failing = Asset("sha256:" + "f" * 64)
        hits = [("sha256:" + f"{index:064x}", self.images, [f"{index}.png"]) for index in range(9)]
        entries = [*hits, (failing, self.images, ["missing.png"])]
        with open_batch(self.state, entries) as batch:
            for asset, _, _ in hits:
                batch.checkpoint(asset, (7, 5, 0))
        with engine._detection_results(entries, self.state, None, lambda *_: "missing", engine._validate_dimensions) as (results, check):
            self.assertIs(check, engine._validate_dimensions)
            self.assertEqual(results.get(failing), "missing")
        self.assertEqual(calls, 3)

    def test_checkpoint_refresh_detects_trigger_changes_to_initial_hits(self):
        kept = record(self.image("kept.png", (3, 5)), "kept.png")
        pending = record(self.image("pending.png", (7, 5)), "pending.png")
        write_manifest(self.manifest, kept, pending)
        for changes, diagnostic, surviving in (
            ("UPDATE dimension_success SET width=3.5", "invalid saved dimensions", [(kept["asset"], 3.5, 5, 0)]),
            ("DELETE FROM dimension_success", "missing saved observation", []),
        ):
            with self.subTest(changes=changes):
                self.state = self.root / f"state-{changes.split()[0]}.sqlite"
                self.assertEqual(self.run_batch(), (2, 0))
                previous = self.output.read_bytes()
                with closing(sqlite3.connect(self.state)) as writer, writer:
                    writer.execute("DELETE FROM dimension_success WHERE asset=?", (pending["asset"],))
                    writer.execute(f"""CREATE TRIGGER change_initial_hit AFTER INSERT ON dimension_success
                        BEGIN
                            {changes} WHERE batch=NEW.batch AND asset<>NEW.asset;
                        END""")
                result = subprocess.run(self.command(), capture_output=True, text=True, timeout=15)
                self.assertEqual((result.returncode, result.stdout), (1, ""))
                self.assertIn(f"SQLite state {self.state}: {diagnostic} for asset {kept['asset']}", result.stderr)
                self.assertEqual(self.output.read_bytes(), previous)
                self.assertEqual(self.successes(), sorted(surviving + [(pending["asset"], 7, 5, 0)]))

    def test_missing_sources_retry_verification_and_only_success_is_stored(self):
        good = self.image("restore.png", (3, 8))
        bad = b"not an image"
        (self.images / "restore.png").unlink()
        valid = record(good, "restore.png")
        write_manifest(self.manifest, valid, record(bad, "broken.png"))
        self.assertEqual(self.run_batch(), (0, 2))
        missing = observations(self.output)
        self.assertEqual(self.successes(), [])

        (self.images / "restore.png").write_bytes(good)
        (self.images / "broken.png").write_bytes(bad)
        self.assertEqual(self.run_batch(), (1, 1))
        ok, error = observations(self.output)
        self.assertEqual((ok["status"], ok["value"]), ("ok", {"width": 3, "height": 8}))
        self.assertEqual((error["status"], error["value"]), ("error", None))
        self.assertNotEqual(error["error"], missing[1]["error"])
        self.assertEqual(self.successes(), [(valid["asset"], 3, 8, 0)])

        (self.images / "broken.png").unlink()
        self.assertEqual(self.run_batch(), (1, 1))
        self.assertEqual(observations(self.output), [ok, missing[1]])

    def test_batch_identity_uses_ordered_parsed_rows_and_pillow_configuration(self):
        original = self.image("a.png", (2, 5))
        a = record(original, "a.png", "copy.png")
        b = record(self.image("b.png", (7, 3)), "b.png")
        write_manifest(self.manifest, a, b)
        self.assertEqual(self.run_batch(), (2, 0))
        expected = self.output.read_bytes()
        for name in ("a.png", "b.png"):
            (self.images / name).unlink()

        other = self.root / "relocated" / "equivalent.jsonl"
        other.parent.mkdir()
        other.write_text("".join(
            json.dumps(dict(row, root="../images"), sort_keys=True, separators=(",", ":")) + "\n"
            for row in (a, b)
        ), encoding="utf-8")
        self.assertEqual(self.run_batch(manifest=other), (2, 0))
        self.assertEqual(self.output.read_bytes(), expected)

        for field, rows in (
            ("row order", (b, a)), ("root", (dict(a, root="elsewhere"), b)),
            ("source order", (dict(a, sources=a["sources"][::-1]), b)),
            ("asset", (record(b"different", *a["sources"]), b)),
        ):
            with self.subTest(field=field):
                write_manifest(self.manifest, *rows)
                self.assertEqual(self.run_batch(), (0, 2))

        write_manifest(self.manifest, a, b)
        for module, name, value in (
            (Image, "MAX_IMAGE_PIXELS", 1 if Image.MAX_IMAGE_PIXELS != 1 else None),
            (ImageFile, "LOAD_TRUNCATED_IMAGES", not ImageFile.LOAD_TRUNCATED_IMAGES),
        ):
            with self.subTest(setting=name), patch.object(module, name, value):
                self.assertEqual(self.run_batch(), (0, 2))

        # Both versions can retain a different verified source for the same asset.
        (self.images / "copy.png").write_bytes(original)
        with patch.object(PIL, "__version__", PIL.__version__ + "+batch-test"):
            self.assertEqual(self.run_batch(), (1, 1))
            later = self.output.read_bytes()
            self.assertEqual(observations(self.output)[0]["source"], "copy.png")
            (self.images / "copy.png").unlink()
            self.assertEqual(self.run_batch(), (1, 1))
            self.assertEqual(self.output.read_bytes(), later)
        self.assertEqual(self.run_batch(), (2, 0))
        self.assertEqual(self.output.read_bytes(), expected)

    def test_failed_initial_insert_can_retry_on_the_same_batch(self):
        from vqx.state import open_batch

        asset = record(self.image("retry.png", (3, 5)), "retry.png")["asset"]
        entries = [(asset, self.images, ["retry.png"])]
        for table, settings, result in (
            ("dimension_success", None, (3, 5, 0)),
            ("observation_success", ["wd-test"], ({"score": 0.25}, 0)),
        ):
            with self.subTest(table=table):
                state = self.root / f"{table}.sqlite"
                with open_batch(state, entries, settings=settings) as batch:
                    with self.assertRaises(sqlite3.IntegrityError):
                        batch.checkpoint(asset, (*result[:-1], -1))
                    self.assertEqual(batch.successes(), {})
                    self.assertIsNone(batch.database.execute(
                        "SELECT 1 FROM sqlite_master WHERE name = ?", (table,),
                    ).fetchone())
                    batch.checkpoint(asset, result)
                    self.assertEqual(batch.successes(), {asset: result})
                with open_batch(state, entries, settings=settings) as batch:
                    self.assertEqual(batch.successes(), {asset: result})

    def test_committed_schema_probe_precedes_subsequent_catalog_restriction(self):
        from vqx.state import Batch

        for model, result in ((False, (3, 5, 0)), (True, ({"score": 0.25}, 0))):
            with self.subTest(model=model), closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
                Batch(db, "batch", model=model).checkpoint("asset", result)
                cached = Batch(db, "batch", model=model)

                def deny_catalog(action, table, *_):
                    if action == sqlite3.SQLITE_READ and table in ("sqlite_master", "sqlite_schema"):
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK

                db.set_authorizer(deny_catalog)
                self.assertEqual(cached.success_count(), 1)
                self.assertEqual(cached.successes(), {"asset": result})
                with self.assertRaises(sqlite3.DatabaseError) as denied:
                    Batch(db, "batch", model=model)
                self.assertEqual(denied.exception.sqlite_errorcode, sqlite3.SQLITE_AUTH)

    def test_nested_begin_failure_preserves_outer_writes(self):
        from vqx.state import Batch

        for model, result in ((False, (3, 5, 0)), (True, ({"score": 0.25}, 0))):
            for begin in ("BEGIN IMMEDIATE", "SAVEPOINT caller"):
                with self.subTest(model=model, begin=begin), closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
                    db.execute("CREATE TABLE caller_work (value TEXT)")
                    batch = Batch(db, "batch", model=model)
                    db.execute(begin)
                    db.execute("INSERT INTO caller_work VALUES ('pending')")
                    with self.assertRaisesRegex(sqlite3.OperationalError, "cannot start a transaction"):
                        batch.checkpoint("first", result)
                    self.assertTrue(db.in_transaction)
                    self.assertEqual(db.execute("SELECT value FROM caller_work").fetchall(), [("pending",)])
                    with self.assertRaisesRegex(sqlite3.OperationalError, "cannot start a transaction"):
                        with batch.write_transaction():
                            self.fail("nested transaction unexpectedly acquired ownership")
                    self.assertTrue(db.in_transaction)
                    self.assertEqual(db.execute("SELECT value FROM caller_work").fetchall(), [("pending",)])
                    db.execute("ROLLBACK")
                    self.assertEqual(db.execute("SELECT value FROM caller_work").fetchall(), [])
                    batch.checkpoint("first", result)
                    self.assertEqual(batch.successes(), {"first": result})

    def test_schema_rolled_back_by_caller_is_not_cached(self):
        from vqx.state import Batch

        for model, result in ((False, (3, 5, 0)), (True, ({"score": 0.25}, 0))):
            for rollback in ("ROLLBACK", "ROLLBACK TO caller"):
                with self.subTest(model=model, rollback=rollback), closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
                    initial = Batch(db, "batch", model=model)
                    db.execute("SAVEPOINT caller")
                    initial.ensure_schema()
                    during = Batch(db, "batch", model=model)
                    during.checkpoint("uncommitted", result)
                    self.assertEqual(initial.successes(), {"uncommitted": result})
                    self.assertTrue(db.in_transaction)
                    db.execute(rollback)
                    for batch in (initial, during):
                        self.assertEqual(batch.success_count(), 0)
                        self.assertEqual(batch.successes(), {})
                    if db.in_transaction:
                        db.execute("RELEASE caller")
                    initial.checkpoint("retry", result)
                    self.assertEqual(during.successes(), {"retry": result})

    def test_open_batch_sees_first_schema_commit_from_a_peer(self):
        from vqx.state import Batch

        for model, result in ((False, (3, 5, 0)), (True, ({"score": 0.25}, 0))):
            with self.subTest(model=model):
                path = self.root / f"peer-{model}.sqlite"
                with (closing(sqlite3.connect(path, isolation_level=None)) as reader,
                      closing(sqlite3.connect(path, isolation_level=None)) as writer):
                    observed = Batch(reader, "batch", model=model)
                    peer = Batch(writer, "batch", model=model)
                    with peer.write_transaction():
                        peer.ensure_schema()
                        peer.checkpoint("first", result)
                        self.assertEqual(observed.success_count(), 0)
                        self.assertEqual(observed.successes(), {})
                    self.assertEqual(observed.success_count(), 1)
                    self.assertEqual(observed.successes(), {"first": result})
                    competing = (9, 11, 1) if not model else ({"score": 0.75}, 1)
                    observed.checkpoint("first", competing)
                    self.assertEqual(peer.successes(), {"first": result})

    def test_owned_first_commit_failure_rolls_back_and_can_retry(self):
        from vqx.state import Batch

        connection_modes = [{"isolation_level": None}]
        if hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL"):
            connection_modes.append({"autocommit": True})
        for options in connection_modes:
            for model, result in ((False, (3, 5, 0)), (True, ({"score": 0.25}, 0))):
                with self.subTest(options=options, model=model), closing(sqlite3.connect(":memory:", **options)) as db:
                    batch = Batch(db, "batch", model=model)

                    def deny_commit(action, first, *_):
                        if action == sqlite3.SQLITE_TRANSACTION and first == "COMMIT":
                            return sqlite3.SQLITE_DENY
                        return sqlite3.SQLITE_OK

                    db.set_authorizer(deny_commit)
                    with self.assertRaisesRegex(sqlite3.DatabaseError, "not authorized"):
                        batch.checkpoint("first", result)
                    db.set_authorizer(None)
                    self.assertFalse(db.in_transaction)
                    self.assertIsNone(db.execute(
                        "SELECT name FROM sqlite_master WHERE name = ?", (batch.table,),
                    ).fetchone())
                    batch.checkpoint("first", result)
                    self.assertFalse(db.in_transaction)
                    self.assertEqual(batch.successes(), {"first": result})

    def test_interrupted_first_checkpoint_rolls_back_schema_and_success(self):
        original = record(self.image("first.png", (7, 5)), "first.png")
        unavailable = record(b"unavailable image bytes", "not-there.png")
        for prefix in ((), (unavailable,)):
            with self.subTest(preceding_errors=len(prefix)):
                self.state = self.root / f"state-{len(prefix)}.sqlite"
                write_manifest(self.manifest, *prefix, original)
                previous = b"previous output\n"
                self.output.write_bytes(previous)
                crash = subprocess.run(
                    self.command("-c", CRASH_IN_FIRST_CHECKPOINT), capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(crash.returncode, 88, crash.stderr)
                self.assertEqual(self.output.read_bytes(), previous)
                with closing(sqlite3.connect(self.state)) as db:
                    schema = db.execute("SELECT name FROM sqlite_master WHERE name = 'dimension_success'").fetchone()
                self.assertIsNone(schema)
                self.assertEqual(self.run_batch(), (1, len(prefix)))
                self.assertEqual(self.successes(), [(original["asset"], 7, 5, 0)])

    def test_complete_checkpoints_do_not_imply_report_was_published(self):
        row = record(self.image("first.png", (7, 5)), "first.png")
        write_manifest(self.manifest, row)
        previous = b"previous output\n"
        self.output.write_bytes(previous)
        with patch.object(engine, "_publish_observations", side_effect=OSError("publication failed")):
            with self.assertRaisesRegex(OSError, "publication failed"):
                self.run_batch()
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertEqual(engine.batch_status(self.manifest, self.state)["status"], "complete")
        self.assertEqual(self.run_batch(), (1, 0))
        self.assertEqual(json.loads(self.output.read_bytes())["value"], {"width": 7, "height": 5})

    def test_status_waits_for_writable_recovery_of_a_hot_journal(self):
        row = record(self.image("kept.png", (7, 5)), "kept.png")
        write_manifest(self.manifest, row)
        self.assertEqual(self.run_batch(), (1, 0))
        expected_status = engine.batch_status(self.manifest, self.state)
        prior_output = self.output.read_bytes()
        crashed = subprocess.run(
            [sys.executable, "-B", "-c", LEAVE_HOT_JOURNAL, str(self.state)],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(crashed.returncode, 89, crashed.stderr)
        journal = self.state.with_name(self.state.name + "-journal")
        before = self.state.read_bytes(), journal.read_bytes()
        query = subprocess.run(
            [sys.executable, "-B", "-m", "vqx", "status", "--manifest", str(self.manifest),
             "--state", str(self.state)], capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(query.returncode, 1, query.stderr)
        self.assertEqual(query.stdout, "")
        self.assertIn("requires recovery", query.stderr)
        self.assertEqual((self.state.read_bytes(), journal.read_bytes()), before)
        with self.assertRaisesRegex(ValueError, "differ from this batch ID"):
            engine.detect_dimensions(self.manifest, self.output, state=self.state, expected_batch="sha256:" + "0" * 64)
        self.assertEqual((self.state.read_bytes(), journal.read_bytes()), before)
        self.assertEqual(self.output.read_bytes(), prior_output)
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=self.state,
                                                 expected_batch=expected_status["batch"]), (1, 0))
        self.assertEqual(engine.batch_status(self.manifest, self.state), expected_status)
        self.assertEqual(self.output.read_bytes(), prior_output)
        self.assertEqual(self.successes(), [(row["asset"], 7, 5, 0)])

    def test_abrupt_exit_keeps_committed_prefix_and_previous_jsonl(self):
        rows = [record(self.image(f"{width}.png", (width, 4)), f"{width}.png") for width in (5, 9, 2)]
        write_manifest(self.manifest, *rows)
        reference = self.root / "uninterrupted.jsonl"
        self.assertEqual(engine.detect_dimensions(self.manifest, reference), (3, 0))
        previous = b'{"previous":true}\n'
        self.output.write_bytes(previous)

        crash = subprocess.run(self.command("-c", CRASH_ON_THIRD), capture_output=True, text=True, timeout=15)
        self.assertEqual(crash.returncode, 87, crash.stderr)
        self.assertEqual(self.output.read_bytes(), previous)
        prefix = [(rows[0]["asset"], 5, 4, 0), (rows[1]["asset"], 9, 4, 0)]
        self.assertEqual(self.successes(), sorted(prefix))

        for row in rows[:2]:
            (self.images / row["sources"][0]).unlink()
        resumed = subprocess.run(self.command(), capture_output=True, text=True, timeout=15)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn("ok=3 error=0", resumed.stdout)
        self.assertEqual(self.output.read_bytes(), reference.read_bytes())
        self.assertEqual(self.successes(), sorted(prefix + [(rows[2]["asset"], 2, 4, 0)]))

    def test_concurrent_workers_publish_the_same_committed_source(self):
        data = self.image("primary.png", (4, 7))
        (self.images / "copy.png").write_bytes(data)
        row = record(data, "primary.png", "copy.png")
        write_manifest(self.manifest, row)
        with ExitStack() as stack:
            workers = []
            for role in ("primary", "fallback"):
                args = self.command("-c", RACING_WORKER, role, str(self.output))
                proc = stack.enter_context(subprocess.Popen(
                    args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ))
                stack.callback(proc.kill)
                workers.append(proc)
            for proc in workers:
                _, stderr = proc.communicate(timeout=15)
                self.assertEqual(proc.returncode, 0, stderr)

        published = self.output.read_bytes()
        for role in ("primary", "fallback"):
            self.assertEqual((self.root / f"{role}.jsonl").read_bytes(), published)
        result = json.loads(published)
        self.assertEqual((result["status"], result["value"]), ("ok", {"width": 4, "height": 7}))
        source_index = row["sources"].index(result["source"])
        self.assertEqual(self.successes(), [(row["asset"], 4, 7, source_index)])
        with closing(sqlite3.connect(self.state)) as db:
            columns = db.execute("PRAGMA table_info(dimension_success)").fetchall()
        primary_key = sorted((pk, name) for _, name, _, _, _, pk in columns if pk)
        self.assertEqual(primary_key, [(1, "batch"), (2, "asset")])

    def test_manifest_and_destination_collisions_precede_sqlite_open(self):
        first = record(self.image("ok.png", (5, 6)), "ok.png", root="../images")
        data = self.image("other.png", (6, 5))
        for target in ("manifest", "output", "source"):
            for suffix in ("", "-journal", "-wal", "-shm"):
                with self.subTest(target=target, suffix=suffix):
                    folder = self.root / (target + suffix)
                    folder.mkdir()
                    state = folder / "batch.db"
                    reserved = folder / (state.name + suffix)
                    manifest = reserved if target == "manifest" else folder / "manifest.jsonl"
                    output = reserved if target == "output" else folder / "observations.jsonl"
                    if target != "source" and suffix:
                        state.touch()  # Exercise collisions beside an existing DB.
                    # The source collision is a missing fallback after a valid image.
                    (folder / "present.png").write_bytes(data)
                    fallback = reserved.name if target == "source" else "copy.png"
                    write_manifest(manifest, first, record(data, "present.png", fallback, root="."))
                    output.write_bytes(b"previous\n")
                    before = {path: path.read_bytes() for path in folder.iterdir()}
                    opened = AssertionError("SQLite opened before collision checks")
                    with patch("sqlite3.connect", side_effect=opened), self.assertRaises(ValueError):
                        engine.detect_dimensions(manifest, output, state=state)
                    self.assertEqual({path: path.read_bytes() for path in folder.iterdir()}, before)

        # The observation destination must also be checked against each input.
        second = record(data, "images/other.png", self.output.name, root=".")
        write_manifest(self.manifest, dict(first, root="images"), second)
        self.output.write_bytes(b"previous\n")
        for output in (self.output, self.manifest):
            with self.subTest(output=output):
                before = output.read_bytes()
                with self.assertRaises(ValueError):
                    engine.detect_dimensions(self.manifest, output, state=self.state)
                self.assertFalse(self.state.exists())
                self.assertEqual(output.read_bytes(), before)

    @unittest.skipUnless(os.name == "posix", "requires filesystem links")
    def test_state_alias_protects_canonical_sidecars_and_hard_linked_input(self):
        write_manifest(self.manifest, record(self.image("ok.png", (3, 5)), "ok.png"))
        alias = self.root / "alias.sqlite"
        alias.symlink_to(self.state)
        self.assertEqual(engine.detect_dimensions(self.manifest, self.output, state=alias), (1, 0))
        previous_db = self.state.read_bytes()
        wal = self.state.with_name(self.state.name + "-wal")
        wal.write_bytes(b"previous\n")
        with self.assertRaises(ValueError):
            engine.detect_dimensions(self.manifest, wal, state=alias)
        self.assertEqual(self.state.read_bytes(), previous_db)
        self.assertEqual(wal.read_bytes(), b"previous\n")

        wal.unlink()
        source = self.images / "hardlink.png"
        source.hardlink_to(self.state)
        write_manifest(self.manifest, record(previous_db, source.name))
        with patch("sqlite3.connect", side_effect=AssertionError("SQLite opened the source inode")):
            with self.assertRaises(ValueError):
                self.run_batch()
        self.assertEqual(source.read_bytes(), previous_db)

    def test_cli_reports_late_invalid_manifest_and_invalid_database(self):
        row = record(self.image("ok.png", (2, 5)), "ok.png")
        write_manifest(self.manifest, row)
        valid = self.manifest.read_bytes()
        self.output.write_bytes(b"previous\n")
        for problem in ("malformed", "duplicate", "invalid database"):
            with self.subTest(problem=problem):
                if problem == "invalid database":
                    self.manifest.write_bytes(valid)
                    self.state.write_bytes(b"not a SQLite database")
                else:
                    self.manifest.write_bytes(valid + (valid if problem == "duplicate" else b"{\n"))
                result = subprocess.run(self.command(), capture_output=True, text=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
                if problem != "invalid database":
                    self.assertIn("manifest.jsonl:2:", result.stderr)
                    self.assertFalse(self.state.exists())
                self.assertEqual(self.output.read_bytes(), b"previous\n")


if __name__ == "__main__":
    unittest.main()
