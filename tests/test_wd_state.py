import hashlib
import gc
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from weakref import ref

from PIL import Image, ImageFile, __version__ as pillow_version

from vqx import cli, engine, wd


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def observations(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def saved_observations(db: sqlite3.Connection) -> dict[str, tuple[dict, int]]:
    rows = db.execute("SELECT asset, payload, source_index FROM observation_success")
    return {asset: (json.loads(payload), index) for asset, payload, index in rows}


def set_saved_size(db: sqlite3.Connection, asset: str, size: int) -> None:
    payload, _ = saved_observations(db)[asset]
    payload["provenance"]["input_size"] = size
    db.execute("UPDATE observation_success SET payload=? WHERE asset=?", (json.dumps(payload), asset))


class StubWDModel:
    def __init__(self, model_dir: Path, *, read_weights: bool = False):
        self.provenance = {
            "model": digest((model_dir / "model.onnx").read_bytes()),
            "vocabulary": digest((model_dir / "selected_tags.csv").read_bytes()),
            "provider": "CPUExecutionProvider", "runtime": "test-runtime", "input_size": None, "intra_op_threads": 1,
        }
        self.settings = ["wd-tags/test-v1", self.provenance]

    def load(self):
        raise AssertionError("a full cache hit initialized a WD session")


# Keep the non-removable audit hook in a child interpreter. All sources remain
# readable, so even an eager read that discards its result is observable.
CHECK_FULL_HIT = """
import os
import sys
from pathlib import Path

sys.modules.update(numpy=None, onnxruntime=None)
sys.path.insert(0, sys.argv.pop(1))
images = Path(sys.argv.pop(1)).resolve()
from test_wd_state import StubWDModel
from vqx import cli, wd

wd.WDModel = StubWDModel
opened = []
def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0])).resolve()
        if path.is_relative_to(images):
            opened.append(str(path))
sys.addaudithook(audit)
code = cli.main(sys.argv[1:])
assert not opened, opened
raise SystemExit(code)
"""


class WDStateTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.images.mkdir()
        copy = self.images / "copy.png"
        self.second = self.images / "second.png"
        Image.new("RGB", (3, 5), "red").save(copy)
        Image.new("RGB", (6, 2), "blue").save(self.second)
        self.first_data, self.second_data = copy.read_bytes(), self.second.read_bytes()
        self.rows = [
            {"schema": "Manifest/v1", "asset": digest(data), "root": "images", "sources": sources}
            for data, sources in ((self.first_data, ["first.png", copy.name]), (self.second_data, [self.second.name]))
        ]
        self.manifest = self.root / "manifest.jsonl"
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")
        self.output = self.root / "observations.jsonl"
        self.state = self.root / "state.sqlite"
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.weights = self.model_dir / "model.onnx"
        self.vocabulary = self.model_dir / "selected_tags.csv"
        self.weights.write_bytes(b"test model A")
        self.vocabulary.write_bytes(b"name\nbad_hands\nbad_anatomy\nwatermark\n")

        self.scores = {
            self.first_data: {"bad_hands": 0.125, "bad_anatomy": 0.75, "watermark": 0.0},
            self.second_data: {"bad_hands": 0.25, "bad_anatomy": 0.5, "watermark": 1.0},
        }
        self.observe = Mock(side_effect=self.scores.__getitem__)

        def load(model):
            return SimpleNamespace(provenance={**model.provenance, "input_size": 32}, observe=self.observe)

        self.enterContext(patch.object(wd, "WDModel", StubWDModel))
        self.load_model = self.enterContext(patch.object(StubWDModel, "load", autospec=True, side_effect=load))

    def detect(self) -> tuple[int, int]:
        return engine.detect_wd(self.manifest, self.output, model_dir=self.model_dir, state=self.state)

    def status(self) -> dict:
        return engine.batch_status(self.manifest, self.state, model_dir=self.model_dir)

    def assert_job(self, job: dict, ok: int, detector: str = "wd-tags"):
        self.assertRegex(job["batch"], r"\Asha256:[0-9a-f]{64}\Z")
        expected = {"schema": "Job/v1", "detector": detector, "total": 2, "ok": ok,
                    "pending": 2 - ok, "status": "complete" if ok == 2 else "pending"}
        self.assertEqual({key: job[key] for key in expected}, expected)

    def arguments(self, command: str, output: Path | None = None) -> list[str]:
        args = [command, "--manifest", str(self.manifest), "--state", str(self.state),
                "--detector", "wd-tags", "--model-dir", str(self.model_dir)]
        if command == "detect":
            args.extend(["--out", str(output or self.output)])
        return args

    def run_cli(self, command: str) -> tuple[int, str, str]:
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            code = cli.main(self.arguments(command))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_partial_retry_and_full_cli_replay_preserve_scores_provenance_and_source(self):
        pending = self.status()
        self.assert_job(pending, 0)
        self.assertFalse(self.state.exists())
        self.load_model.assert_not_called()

        self.second.write_bytes(b"changed since scan")
        self.assertEqual(self.detect(), (1, 1))
        saved, error = observations(self.output)
        provenance = {**StubWDModel(self.model_dir).provenance, "input_size": 32}
        self.assertEqual(saved, {
            "schema": "Observation/v1", "asset": self.rows[0]["asset"], "sources": self.rows[0]["sources"],
            "detector": "wd-tags", "dimension": "image.tag_signals", "provenance": provenance,
            "status": "ok", "value": self.scores[self.first_data], "source": "copy.png",
        })
        self.assertEqual((error["asset"], error["status"], error["value"]), (self.rows[1]["asset"], "error", None))
        partial = self.status()
        self.assert_job(partial, 1)
        self.assertEqual(partial["batch"], pending["batch"])
        self.observe.assert_called_once_with(self.first_data)
        self.load_model.assert_called_once()

        # A newer preferred copy must not change the verified source in the checkpoint.
        (self.images / "first.png").write_bytes(self.first_data)
        self.second.write_bytes(self.second_data)
        self.assertEqual(self.detect(), (2, 0))
        first, second = observations(self.output)
        self.assertEqual(first, saved)
        self.assertEqual((second["asset"], second["source"], second["value"], second["provenance"]),
                         (self.rows[1]["asset"], self.second.name, self.scores[self.second_data], provenance))
        self.assertEqual(self.observe.call_args_list, [call(self.first_data), call(self.second_data)])
        self.assertEqual(self.load_model.call_count, 2)
        complete = self.status()
        self.assert_job(complete, 2)
        self.assertEqual(complete["batch"], partial["batch"])
        expected = self.output.read_bytes()
        replay = self.root / "republished.jsonl"
        for command in ("status", "detect"):
            with self.subTest(command=command):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", CHECK_FULL_HIT, str(Path(__file__).resolve().parent),
                     str(self.images), *self.arguments(command, replay)], capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                if command == "status":
                    self.assertEqual(json.loads(result.stdout), complete)
                else:
                    self.assertIn("ok=2 error=0", result.stdout)
                    self.assertEqual(replay.read_bytes(), expected)

    def test_interrupted_inference_commits_the_prefix_before_publication(self):
        previous = b'{"previous":true}\n'
        self.output.write_bytes(previous)
        self.observe.side_effect = [self.scores[self.first_data], KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            self.detect()
        self.assertEqual(self.output.read_bytes(), previous)
        self.assert_job(self.status(), 1)
        self.observe.reset_mock()
        self.observe.side_effect = self.scores.__getitem__
        self.assertEqual(self.detect(), (2, 0))
        self.observe.assert_called_once_with(self.second_data)
        self.assert_job(self.status(), 2)

    def test_replacing_either_artifact_in_place_creates_a_distinct_job(self):
        self.assertEqual(self.detect(), (2, 0))
        baseline_job = self.status()
        baseline_output = self.output.read_bytes()
        batches = {baseline_job["batch"]}
        for artifact, replacement in ((self.weights, b"test model B"),
                                      (self.vocabulary, b"name\nwatermark\nbad_anatomy\nbad_hands\n")):
            with self.subTest(artifact=artifact.name):
                original = artifact.read_bytes()
                metadata = artifact.stat()
                self.assertEqual(len(original), len(replacement))
                artifact.write_bytes(replacement)
                os.utime(artifact, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
                code, stdout, stderr = self.run_cli("status")
                self.assertEqual(code, 0, stderr)
                job = json.loads(stdout)
                self.assert_job(job, 0)
                self.assertNotIn(job["batch"], batches)
                batches.add(job["batch"])
                self.observe.reset_mock()
                self.assertEqual(self.detect(), (2, 0))
                self.assertEqual(self.observe.call_args_list, [call(self.first_data), call(self.second_data)])
                for row in observations(self.output):
                    self.assertEqual(row["provenance"]["model"], digest(self.weights.read_bytes()))
                    self.assertEqual(row["provenance"]["vocabulary"], digest(self.vocabulary.read_bytes()))
                complete = self.status()
                self.assert_job(complete, 2)
                self.assertEqual(complete["batch"], job["batch"])
                artifact.write_bytes(original)
                self.assertEqual(self.status(), baseline_job)
        self.load_model.reset_mock()
        self.assertEqual(self.detect(), (2, 0))
        self.load_model.assert_not_called()
        self.assertEqual(self.output.read_bytes(), baseline_output)

    def test_wd_and_dimensions_keep_independent_progress_and_the_legacy_dimensions_key(self):
        dimensions = self.root / "dimensions.jsonl"
        settings = ["dimensions/v1", pillow_version, Image.MAX_IMAGE_PIXELS, ImageFile.LOAD_TRUNCATED_IMAGES]
        legacy = hashlib.sha256((json.dumps(settings) + "\n").encode("ascii"))
        for row in self.rows:
            item = [row["asset"], str(self.images.resolve()), row["sources"]]
            legacy.update((json.dumps(item, separators=(",", ":")) + "\n").encode("ascii"))
        self.second.write_bytes(b"temporarily unavailable")
        self.assertEqual(engine.detect_dimensions(self.manifest, dimensions, state=self.state), (1, 1))
        partial = engine.batch_status(self.manifest, self.state)
        self.assert_job(partial, 1, "dimensions")
        self.assertEqual(partial["batch"], "sha256:" + legacy.hexdigest())
        pending = self.status()
        self.assert_job(pending, 0)
        self.assertNotEqual(pending["batch"], partial["batch"])
        self.second.write_bytes(self.second_data)
        self.assertEqual(self.detect(), (2, 0))
        full = self.status()
        self.assert_job(full, 2)
        self.assertEqual(full["batch"], pending["batch"])
        self.assertEqual(engine.batch_status(self.manifest, self.state), partial)
        self.assertEqual(engine.detect_dimensions(self.manifest, dimensions, state=self.state), (2, 0))
        self.assertEqual(self.status(), full)
        self.assert_job(engine.batch_status(self.manifest, self.state), 2, "dimensions")

    def test_cli_counts_and_output_use_the_winning_checkpoints_after_a_transient_error(self):
        competing_reports = []

        def observe(data):
            if data == self.first_data:
                raise ValueError("transient inference failure")
            # Finish another invocation after the first asset failed in this one.
            self.observe.side_effect = self.scores.__getitem__
            self.assertEqual(self.detect(), (2, 0))
            competing_reports.append(self.output.read_bytes())
            return {**self.scores[data], "watermark": 0.25}

        self.observe.side_effect = observe
        code, stdout, stderr = self.run_cli("detect")
        self.assertEqual(code, 0, stderr)
        self.assertIn("ok=2 error=0", stdout)
        self.assertEqual(competing_reports, [self.output.read_bytes()])
        self.assertEqual([row["value"] for row in observations(self.output)],
                         [self.scores[self.first_data], self.scores[self.second_data]])

    def seed_checkpoints(self, total: int = 2) -> sqlite3.Connection:
        self.assertEqual(self.detect(), (total, 0))
        self.load_model.reset_mock()
        self.observe.reset_mock()
        return self.enterContext(closing(sqlite3.connect(self.state, isolation_level=None)))

    def assert_size_conflict(self, *assets: str):
        with self.assertRaisesRegex(ValueError, "invalid saved WD observation for asset") as caught:
            self.detect()
        message = str(caught.exception)
        self.assertIn(str(self.state), message)
        self.assertTrue(any(asset in message for asset in assets), message)

    def test_full_replay_requires_one_saved_input_size_per_invocation(self):
        db = self.seed_checkpoints()
        second = self.rows[1]["asset"]
        expected = observations(self.output)
        (self.images / "copy.png").unlink()
        self.second.unlink()
        for shared, different in ((32, 47), (47, 32)):
            with self.subTest(shared=shared, different=different):
                for row in expected:
                    set_saved_size(db, row["asset"], shared)
                    row["provenance"]["input_size"] = shared
                self.assertEqual(self.detect(), (2, 0))
                self.assertEqual(observations(self.output), expected)
                previous = self.output.read_bytes()
                set_saved_size(db, second, different)
                committed = saved_observations(db)
                self.assert_size_conflict(second)
                self.assertEqual(saved_observations(db), committed)
                self.assertEqual(self.output.read_bytes(), previous)
        self.load_model.assert_not_called()
        self.observe.assert_not_called()

    def test_saved_input_size_must_match_loaded_session_before_observe(self):
        db = self.seed_checkpoints()
        first, second = (row["asset"] for row in self.rows)
        previous = self.output.read_bytes()
        set_saved_size(db, first, 47)
        db.execute("DELETE FROM observation_success WHERE asset=?", (second,))
        committed = saved_observations(db)
        self.assert_size_conflict(first)
        self.load_model.assert_called_once()
        self.observe.assert_not_called()
        self.assertEqual(saved_observations(db), committed)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_miss_before_invalid_saved_input_size_commits_only_the_valid_prefix(self):
        db = self.seed_checkpoints()
        first, second = (row["asset"] for row in self.rows)
        previous = self.output.read_bytes()
        first_payload, old_index = saved_observations(db)[first]
        self.assertEqual(old_index, 1)
        (self.images / "first.png").write_bytes(self.first_data)
        (self.images / "copy.png").unlink()
        for invalid in (0, 47):
            with self.subTest(input_size=invalid):
                db.execute("DELETE FROM observation_success WHERE asset=?", (first,))
                set_saved_size(db, second, invalid)
                committed = saved_observations(db)
                self.load_model.reset_mock()
                self.observe.reset_mock()
                self.assert_size_conflict(second)
                self.load_model.assert_called_once()
                self.observe.assert_called_once_with(self.first_data)
                self.assertEqual(saved_observations(db), {**committed, first: (first_payload, 0)})
                self.assertEqual(self.output.read_bytes(), previous)

    def test_reconciliation_checks_winning_input_size_against_the_loaded_session(self):
        self.manifest.write_text(json.dumps(self.rows[0]) + "\n", encoding="utf-8")
        db = self.seed_checkpoints(total=1)
        previous = self.output.read_bytes()
        asset = self.rows[0]["asset"]
        batch, = db.execute("SELECT batch FROM observation_success").fetchone()
        winner, index = saved_observations(db)[asset]
        winner["provenance"]["input_size"] = 47
        (self.images / "first.png").write_bytes(self.first_data)

        def competing_writer(data):
            db.execute("INSERT INTO observation_success (batch, asset, payload, source_index) VALUES (?, ?, ?, ?)",
                       (batch, asset, json.dumps(winner), index))
            if transient_error:
                raise ValueError("transient inference failure")
            return self.scores[data]

        self.observe.side_effect = competing_writer
        for transient_error in (False, True):
            with self.subTest(transient_error=transient_error):
                db.execute("DELETE FROM observation_success WHERE asset=?", (asset,))
                self.load_model.reset_mock()
                self.observe.reset_mock()
                self.assert_size_conflict(asset)
                self.load_model.assert_called_once()
                self.observe.assert_called_once_with(self.first_data)
                self.assertEqual(saved_observations(db), {asset: (winner, index)})
                self.assertEqual(self.output.read_bytes(), previous)

    def test_replay_size_binding_leaves_the_model_identity_unchanged(self):
        model = StubWDModel(self.model_dir)
        setup = json.dumps(model.settings)
        with patch.object(wd, "WDModel", return_value=model):
            db = self.seed_checkpoints()
            original = self.output.read_bytes()
            status = self.status()
            self.assertEqual(self.detect(), (2, 0))
            self.load_model.assert_not_called()
            self.assertEqual(self.output.read_bytes(), original)
            db.execute("DELETE FROM observation_success WHERE asset=?", (self.rows[1]["asset"],))
            self.assertEqual(self.detect(), (2, 0))
            self.load_model.assert_called_once()
            self.assertEqual(self.output.read_bytes(), original)
            self.assertEqual(self.status(), status)
            self.assertIsNone(model.provenance["input_size"])
            self.assertEqual(json.dumps(model.settings), setup)

    def test_partial_error_uses_session_provenance_order_and_hit_keeps_saved_order(self):
        db = self.seed_checkpoints()
        first, second = (row["asset"] for row in self.rows)
        saved, _ = saved_observations(db)[first]
        current_order = list(saved["provenance"])
        saved["provenance"] = dict(reversed(tuple(saved["provenance"].items())))
        db.execute("UPDATE observation_success SET payload=? WHERE asset=?", (json.dumps(saved), first))
        db.execute("DELETE FROM observation_success WHERE asset=?", (second,))
        self.observe.side_effect = ValueError("inference failed")
        self.assertEqual(self.detect(), (1, 1))
        hit, error = observations(self.output)
        self.assertEqual((hit["asset"], error["asset"]), (first, second))
        self.assertEqual(list(hit["provenance"]), current_order[::-1])
        self.assertEqual(list(error["provenance"]), current_order)
        self.assertEqual(error["provenance"], saved["provenance"])
        self.load_model.assert_called_once()
        self.observe.assert_called_once_with(self.second_data)

    def test_full_replay_validates_each_committed_observation_once(self):
        self.assertEqual(self.detect(), (2, 0))
        previous = self.output.read_bytes()
        with patch.object(wd, "validate_saved", wraps=wd.validate_saved) as validate:
            self.assertEqual(self.detect(), (2, 0))
            self.assertEqual([call.args[0] for call in validate.call_args_list], [row["asset"] for row in self.rows])
        self.assertEqual(self.output.read_bytes(), previous)
        self.load_model.assert_called_once()

    def test_late_malformed_manifest_cannot_emit_stale_cli_results_or_replace_the_report(self):
        self.assertEqual(self.detect(), (2, 0))
        report, state = self.output.read_bytes(), self.state.read_bytes()
        with self.manifest.open("ab") as stream:
            stream.write(b"{\n")
        for command in ("status", "detect"):
            with self.subTest(command=command):
                code, stdout, stderr = self.run_cli(command)
                self.assertNotEqual(code, 0)
                self.assertEqual(stdout, "")
                self.assertIn("manifest.jsonl:3:", stderr)
                self.assertEqual(self.output.read_bytes(), report)
                self.assertEqual(self.state.read_bytes(), state)

    def test_replay_preserves_legacy_checkpoint_payload_encodings(self):
        db = self.seed_checkpoints()
        previous = self.output.read_bytes()
        asset = self.rows[0]["asset"]
        payload, = db.execute("SELECT payload FROM observation_success WHERE asset=?", (asset,)).fetchone()
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-be", "utf-32", "utf-32-le"):
            with self.subTest(encoding=encoding):
                db.execute("UPDATE observation_success SET payload=? WHERE asset=?", (payload.encode(encoding), asset))
                self.assertEqual(self.detect(), (2, 0))
                self.assertEqual(self.output.read_bytes(), previous)
        self.load_model.assert_not_called()

    def test_identical_text_checkpoints_decode_provenance_independently(self):
        from vqx.state import Batch

        db = self.seed_checkpoints()
        key, = db.execute("SELECT batch FROM observation_success LIMIT 1").fetchone()
        store = Batch(db, key, model=True)
        (first, _), (second, _) = store.successes().values()
        first_model = first["provenance"]["model"]
        second_model = second["provenance"]["model"]
        self.assertEqual(first_model, second_model)
        self.assertIsNot(first_model, second_model)
        self.assertIsNot(first["provenance"], second["provenance"])
        first["provenance"]["model"] = "changed"
        self.assertEqual(second["provenance"]["model"], second_model)

    def test_text_checkpoint_preserves_json_whitespace_constants_and_error_offsets(self):
        from math import isnan
        from vqx.state import Batch

        db = self.seed_checkpoints()
        key, asset, payload = db.execute("SELECT batch, asset, payload FROM observation_success LIMIT 1").fetchone()
        store = Batch(db, key, model=True)
        text = payload[:-1] + ',"unused":NaN}'
        for leading, trailing in product(("", " \t\r\n", "\ufeff", "\u00a0"), ("", "\n", "\r\t", " \t[]", "\u00a0")):
            with self.subTest(leading=leading, trailing=trailing):
                candidate = leading + text + trailing
                db.execute("UPDATE observation_success SET payload=? WHERE asset=?", (candidate, asset))
                try:
                    expected = json.loads(candidate)
                except json.JSONDecodeError as error:
                    with self.assertRaisesRegex(sqlite3.DatabaseError, asset) as actual:
                        store.successes()
                    cause = actual.exception.__cause__
                    self.assertIsInstance(cause, json.JSONDecodeError)
                    self.assertEqual((cause.args, cause.pos, cause.doc), (error.args, error.pos, error.doc))
                else:
                    saved, _ = store.successes()[asset]
                    self.assertTrue(isnan(saved.pop("unused")))
                    expected.pop("unused")
                    self.assertEqual(saved, expected)
        db.execute("UPDATE observation_success SET payload=? WHERE asset=?", (text, asset))
        self.assertEqual(self.detect(), (2, 0))
        self.load_model.assert_not_called()

    def test_text_checkpoint_fetch_does_not_overlap_large_raw_payloads(self):
        import tracemalloc

        from vqx.state import Batch

        if tracemalloc.is_tracing():
            self.skipTest("requires an isolated allocation trace")
        db = self.seed_checkpoints()
        key, = db.execute("SELECT batch FROM observation_success LIMIT 1").fetchone()
        store = Batch(db, key, model=True)
        expected = store.successes()
        padding = 256 * 1024
        db.execute("UPDATE observation_success SET payload=payload || ?", (" " * padding,))
        tracemalloc.start()
        try:
            observed = store.successes()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(observed, expected)
        self.assertLess(peak, padding + padding // 2)
        self.assertEqual(self.detect(), (2, 0))
        self.load_model.assert_not_called()

    def test_custom_checkpoint_payload_keeps_its_row_factory_lifetime(self):
        from vqx.state import Batch

        class Payload(str):
            pass

        db = self.seed_checkpoints()
        key, = db.execute("SELECT batch FROM observation_success LIMIT 1").fetchone()
        store = Batch(db, key, model=True)
        expected = store.successes()
        observed = []

        def row_factory(cursor, row):
            if len(row) != 3:
                return row
            for reference in observed:
                self.assertIsNotNone(reference())
            asset, payload, index = row
            custom = Payload(payload)
            observed.append(ref(custom))
            return asset, custom, index

        db.row_factory = row_factory
        try:
            self.assertEqual(store.successes(), expected)
        finally:
            db.row_factory = None
        self.assertEqual(len(observed), 2)

    def test_partial_refresh_releases_superseded_snapshot_before_query(self):
        from vqx.state import Batch

        class Snapshot(dict):
            pass

        successes = Batch.successes
        missing, last_hit = (row["asset"] for row in self.rows)
        for failure in (False, True):
            with self.subTest(failure=failure):
                self.state = self.root / f"refresh-{failure}.sqlite"
                self.observe.side_effect = self.scores.__getitem__
                db = self.seed_checkpoints()
                db.execute("DELETE FROM observation_success WHERE asset=?", (missing,))
                original, = db.execute("SELECT payload FROM observation_success WHERE asset=?", (last_hit,)).fetchone()
                legacy = dict(json.loads(original), unused="检" * 4096)
                db.execute("UPDATE observation_success SET payload=? WHERE asset=?",
                           (json.dumps(legacy, ensure_ascii=False).encode("utf-16"), last_hit))
                if failure:
                    self.observe.side_effect = ValueError("missing asset failed")
                previous = ()
                transactions = []

                def observe_read(batch):
                    nonlocal previous
                    transactions.append(batch.database.in_transaction)
                    if previous:
                        gc.collect()
                        for reference in previous:
                            self.assertIsNone(reference())
                        return successes(batch)
                    snapshot = Snapshot(successes(batch))
                    payload, index = snapshot[last_hit]
                    tagged = Snapshot(payload)
                    snapshot[last_hit] = tagged, index
                    previous = ref(snapshot), ref(tagged)
                    return snapshot

                with patch.object(Batch, "successes", observe_read):
                    self.assertEqual(self.detect(), (1, 1) if failure else (2, 0))
                self.assertEqual(transactions, [False, failure])

    def test_error_reconciliation_rereads_virtual_rows_at_the_same_data_version(self):
        batch = self.status()["batch"].removeprefix("sha256:")
        previous = b"previous report\n"
        self.output.write_bytes(previous)
        self.observe.side_effect = ValueError("inference failed")
        for index, malformed in enumerate(("{", b"\xff{")):
            with self.subTest(payload=malformed):
                self.state = self.root / f"virtual-{index}.sqlite"
                with closing(sqlite3.connect(self.state, isolation_level=None)) as db:
                    try:
                        db.execute("""CREATE VIRTUAL TABLE observation_success USING fts5(
                            batch, asset, payload, source_index, content='records', content_rowid='id'
                        )""")
                    except sqlite3.OperationalError as exc:
                        if str(exc) == "no such module: fts5":
                            self.skipTest("SQLite was built without FTS5")
                        raise
                    reads = []

                    def payload():
                        version, = db.execute("PRAGMA data_version").fetchone()
                        reads.append((version, db.total_changes, db.in_transaction))
                        return malformed if db.in_transaction else "{}"

                    db.create_function("changing_payload", 0, payload)
                    db.execute(f"""CREATE VIEW records AS SELECT 1 AS id, '{batch}' AS batch,
                        'orphan' AS asset, changing_payload() AS payload, 0 AS source_index""")
                    with patch.object(sqlite3, "connect", return_value=db):
                        code, stdout, stderr = self.run_cli("detect")
                self.assertEqual((code, stdout), (1, ""))
                self.assertIn(f"SQLite state {self.state}: invalid saved observation for asset orphan", stderr)
                self.assertEqual(self.output.read_bytes(), previous)
                before, after = reads
                self.assertEqual(before[:2], after[:2])
                self.assertEqual((before[-1], after[-1]), (False, True))

    def test_score_type_comparison_preserves_short_circuit_and_generator_error(self):
        from itertools import permutations

        class FailingType(type):
            def __eq__(cls, other):
                raise StopIteration("score type callback")

        class Score(metaclass=FailingType):
            pass

        for names in permutations(wd.SIGNALS):
            with self.subTest(order=names):
                early_callback = dict(zip(names, (Score(), None, -0.0), strict=True))
                with self.assertRaisesRegex(RuntimeError, "generator raised StopIteration") as failure:
                    wd.validate_saved("asset", ["source"], ({"scores": early_callback, "provenance": {}}, 0), expected={})
                self.assertIsInstance(failure.exception.__cause__, StopIteration)
                self.assertEqual(str(failure.exception.__cause__), "score type callback")
                early_bad_score = dict(zip(names, (None, Score(), -0.0), strict=True))
                with self.assertRaisesRegex(sqlite3.DatabaseError, "invalid saved WD observation for asset") as rejected:
                    wd.validate_saved("asset", ["source"], ({"scores": early_bad_score, "provenance": {}}, 0), expected={})
                self.assertEqual(rejected.exception.__cause__.args, ("bad fields",))

    def test_malformed_checkpoint_cannot_publish_over_a_complete_report(self):
        self.assertEqual(self.detect(), (2, 0))
        previous = self.output.read_bytes()
        asset = self.rows[1]["asset"]
        with closing(sqlite3.connect(self.state)) as db:
            payload, index = db.execute(
                "SELECT payload, source_index FROM observation_success WHERE asset=?", (asset,),
            ).fetchone()
            oversized = json.loads(payload)
            oversized["scores"]["watermark"] = 10**400
            wrong_model = json.loads(payload)
            wrong_model["provenance"]["model"] = "sha256:" + "f" * 64
            invalid_provenance = []
            for field, values in (
                ("input_size", (None, 0, -32, "32", 32.0, True, float("nan"))),
                ("intra_op_threads", (True, 1.0)),
                ("unexpected", (float("nan"), "invalid field")),
            ):
                for value in values:
                    invalid = json.loads(payload)
                    invalid["provenance"][field] = value
                    invalid_provenance.append((f"{field} {value!r}", json.dumps(invalid), index))
            missing_size = json.loads(payload)
            del missing_size["provenance"]["input_size"]
            cases = (
                ("invalid JSON", "{", index),
                ("BOM in text", "\ufeff" + payload, index),
                ("invalid bytes", b"\xff{", index),
                ("missing fields", "{}", index),
                ("integer score outside the float range", json.dumps(oversized), index),
                ("provenance for a different model", json.dumps(wrong_model), index),
                ("source out of range", payload, 1),
                ("missing input size", json.dumps(missing_size), index),
                *invalid_provenance,
            )
            for name, value, source_index in cases:
                with self.subTest(name=name):
                    with db:
                        db.execute("UPDATE observation_success SET payload=?, source_index=? WHERE asset=?",
                                   (value, source_index, asset))
                    code, stdout, stderr = self.run_cli("detect")
                    self.assertNotEqual(code, 0)
                    self.assertEqual(stdout, "")
                    self.assertIn("SQLite state", stderr)
                    self.assertIn(asset, stderr)
                    self.assertEqual(self.output.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
