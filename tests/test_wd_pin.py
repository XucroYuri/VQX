import hashlib
import io
import json
import os
import random
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageFile

from vqx import cli, engine, wd


WEIGHTS = bytes(range(32))
REPLACEMENT = WEIGHTS[::-1]
HEX = hashlib.sha256(WEIGHTS).hexdigest()
VOCABULARY = b"name,category\nbad_hands,0\nbad_anatomy,0\nwatermark,0\n"

# A child interpreter can audit all opens without leaving a hook in the test runner.
AUDIT_REPLAY = """
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from vqx import cli

sys.modules.update(numpy=SimpleNamespace(__version__='test-numpy'),
                   onnxruntime=SimpleNamespace(__version__='test-ort'))
model_dir, images = map(Path, sys.argv[1:3])
opened = []
def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        opened.append(Path(os.fsdecode(args[0])).absolute())
sys.addaudithook(audit)
code = cli.main(sys.argv[3:])
assert model_dir / 'model.onnx' not in opened, 'opened the pinned weights'
assert model_dir / 'selected_tags.csv' in opened, 'did not open the current vocabulary'
assert not any(path.is_relative_to(images) for path in opened), 'opened an image source'
raise SystemExit(code)
"""


class WDWeightsPinTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        self.weights = self.model_dir / "model.onnx"
        self.vocabulary = self.model_dir / "selected_tags.csv"
        self.weights.write_bytes(WEIGHTS)
        self.vocabulary.write_bytes(VOCABULARY)
        self.images = self.root / "images"
        self.images.mkdir()
        self.first, self.second = self.images / "a.png", self.images / "b.png"
        for path, color in ((self.first, "red"), (self.second, "blue")):
            Image.new("RGB", (3, 2), color).save(path)
        self.manifest = self.root / "manifest.jsonl"
        self.report = self.root / "report.jsonl"
        self.state = self.root / "state.sqlite"
        engine.scan(self.images, self.manifest)

        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(type="tensor(float)", shape=[None, 4, 4, 3], name="image")]
        session.get_outputs.return_value = [SimpleNamespace(type="tensor(float)", shape=[None, 3])]
        self.numpy = SimpleNamespace(__version__="test-numpy")
        self.session_factory = Mock(return_value=session)
        self.ort = SimpleNamespace(__version__="test-ort", InferenceSession=self.session_factory,
                                   SessionOptions=SimpleNamespace, GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1))
        self.enterContext(patch.dict(sys.modules, numpy=self.numpy, onnxruntime=self.ort))
        # The real WDTagger constructor still selects and verifies the exact bytes sent to ORT.
        self.observe = self.enterContext(patch.object(wd.WDTagger, "observe", return_value={
            "bad_hands": 0.125, "bad_anatomy": 0.5, "watermark": 0.75,
        }))
        self.wd_options = ["--detector", "wd-tags", "--model-dir", str(self.model_dir)]

    def detect(self, **options):
        return engine.detect_wd(self.manifest, self.report, model_dir=self.model_dir, state=self.state, **options)

    def status(self, **options):
        return engine.batch_status(self.manifest, self.state, model_dir=self.model_dir, **options)

    def arguments(self, command, *, with_state=True):
        args = [command, "--manifest", str(self.manifest)]
        if with_state:
            args.extend(["--state", str(self.state)])
        if command == "detect":
            args.extend(["--out", str(self.report)])
        return args

    def run_cli(self, args):
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            try:
                code = cli.main(args)
            except SystemExit as exc:  # argparse reports invalid options this way.
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def rows(self):
        return [json.loads(line) for line in self.report.read_bytes().splitlines()]

    def test_digest_spellings_match_the_pre_pin_batch_key(self):
        # Captured with the unpinned loader before the pin option existed. An empty
        # manifest makes this golden key independent of the temporary directory path.
        old_key = "sha256:9a0fef2640795f2755c74bddebfad64f53b794bef6781ada07c7852d8141e82d"
        self.manifest.write_bytes(b"")
        with (patch.object(wd, "pillow_version", "test-pillow"), patch.object(Image, "MAX_IMAGE_PIXELS", 1000000),
              patch.object(ImageFile, "LOAD_TRUNCATED_IMAGES", False)):
            original = self.status()
            self.assertEqual(original["batch"], old_key)
            settings = wd.WDModel(self.model_dir).settings
            self.weights.unlink()
            mixed = "".join(char.upper() if index % 2 else char for index, char in enumerate(HEX))
            for prefix in ("", "sha256:"):
                for digits in (HEX, HEX.upper(), mixed):
                    with self.subTest(pin=prefix + digits):
                        snapshot = wd.WDModel(self.model_dir, weights_sha256=prefix + digits)
                        self.assertEqual(snapshot.provenance["model"], "sha256:" + HEX)
                        self.assertEqual(snapshot.settings, settings)
                        self.assertEqual(self.status(weights_sha256=prefix + digits), original)
        self.assertFalse(self.state.exists())
        self.session_factory.assert_not_called()

    def test_eager_and_deferred_load_verify_the_bytes_given_to_ort(self):
        verified_weights = wd.WDModel.verified_weights

        def replace_after_verification(model):
            data = verified_weights(model)
            self.weights.write_bytes(REPLACEMENT)
            return data

        for eager in (False, True):
            with self.subTest(read_weights=eager):
                self.weights.write_bytes(WEIGHTS)
                snapshot = wd.WDModel(self.model_dir, read_weights=eager, weights_sha256=HEX)
                with patch.object(wd.WDModel, "verified_weights", replace_after_verification):
                    snapshot.load()
                self.session_factory.assert_called_once()
                self.assertEqual(self.session_factory.call_args.args[0], WEIGHTS)
                self.session_factory.reset_mock()
                with self.assertRaises(ValueError):
                    wd.WDModel(self.model_dir, read_weights=eager, weights_sha256=HEX).load()
                self.session_factory.assert_not_called()

    def test_stateless_hash_and_constructor_share_the_captured_weights(self):
        sha256 = hashlib.sha256
        for threads, failure in ((None, None), (4, None), (None, RuntimeError()), (None, KeyboardInterrupt())):
            with self.subTest(threads=threads, failure=type(failure).__name__):
                self.weights.write_bytes(WEIGHTS)
                self.report.write_bytes(b"previous report\n")
                self.session_factory.reset_mock()
                self.observe.reset_mock()
                captured, release_hash, hash_finished = Event(), Event(), Event()
                hashed = []

                def hash_snapshot(data):
                    if data != WEIGHTS:
                        return sha256(data)
                    hashed.append(data)
                    captured.set()
                    self.assertTrue(release_hash.wait(5), "digest waited for session initialization")
                    result = sha256(data)
                    hash_finished.set()
                    return result

                def initialize(data, options, providers):
                    try:
                        self.assertTrue(captured.wait(5), "model digest was not started")
                        self.assertIs(hashed[0], data)
                        self.assertEqual(options.intra_op_num_threads, threads or 2)
                        self.assertEqual(providers, ["CPUExecutionProvider"])
                        self.assertFalse(hash_finished.is_set())
                        self.weights.write_bytes(REPLACEMENT)
                        if failure is not None:
                            raise failure
                        return self.session_factory.return_value
                    finally:
                        release_hash.set()

                def observe(data):
                    self.assertTrue(hash_finished.is_set())
                    return self.observe.return_value

                self.session_factory.side_effect = initialize
                self.observe.side_effect = observe
                with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0),
                      patch.object(wd, "_can_overlap_weight_hash", return_value=True),
                      patch.object(hashlib, "sha256", hash_snapshot)):
                    if failure is None:
                        result = engine.detect_wd(self.manifest, self.report, model_dir=self.model_dir, threads=threads)
                        self.assertEqual(result, (2, 0))
                        self.assertEqual([row["provenance"]["model"] for row in self.rows()], ["sha256:" + HEX] * 2)
                    else:
                        interrupted = isinstance(failure, KeyboardInterrupt)
                        with self.assertRaises(KeyboardInterrupt if interrupted else ValueError) as raised:
                            engine.detect_wd(self.manifest, self.report, model_dir=self.model_dir)
                        self.assertIs(raised.exception if interrupted else raised.exception.__cause__, failure)
                        self.assertEqual(self.report.read_bytes(), b"previous report\n")
                        self.observe.assert_not_called()
                self.assertTrue(hash_finished.is_set())
                self.session_factory.assert_called_once()

    def test_stateless_hash_failures_keep_worker_and_constructor_precedence(self):
        for finalize in (False, True):
            with self.subTest(finalize=finalize):
                worker, release = Event(), Event()
                hash_failure = RuntimeError("hash failed")
                operation_failure = KeyboardInterrupt("constructor interrupted")
                events = []

                def hexdigest():
                    events.append("digest")
                    raise hash_failure

                def calculate(data):
                    self.assertIs(data, WEIGHTS)
                    events.append("hash")
                    worker.set()
                    self.assertTrue(release.wait(5), "constructor did not release hash")
                    if not finalize:
                        raise hash_failure
                    return SimpleNamespace(hexdigest=hexdigest)

                def construct(data):
                    try:
                        self.assertIs(data, WEIGHTS)
                        self.assertTrue(worker.wait(5), "hash did not start")
                        events.append("constructor")
                        raise operation_failure
                    finally:
                        release.set()

                with patch.object(hashlib, "sha256", calculate), self.assertRaises(RuntimeError) as caught:
                    wd._overlap_sha256(WEIGHTS, construct, WEIGHTS)
                self.assertIs(caught.exception, hash_failure)
                self.assertIs(caught.exception.__context__, operation_failure)
                self.assertEqual(events, ["hash", "constructor"] + (["digest"] if finalize else []))

    def test_weight_hash_overlap_skips_pin_and_state_and_recovers_without_worker(self):
        with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0),
              patch.object(wd, "_can_overlap_weight_hash", return_value=True),
              patch.object(ThreadPoolExecutor, "submit", side_effect=RuntimeError("no worker available")) as submit):
            args = self.manifest, self.report
            self.assertEqual(engine.detect_wd(*args, model_dir=self.model_dir), (2, 0))
            original = self.report.read_bytes()
            submit.assert_called_once()
            submit.reset_mock()
            for options in ({"weights_sha256": HEX}, {"state": self.state}, {"state": self.state}):
                self.assertEqual(engine.detect_wd(*args, model_dir=self.model_dir, **options), (2, 0))
                self.assertEqual(self.report.read_bytes(), original)
            self.assertEqual(self.session_factory.call_count, 3)
            self.weights.write_bytes(REPLACEMENT)
            self.session_factory.reset_mock()
            with self.assertRaisesRegex(ValueError, "do not match --weights-sha256"):
                engine.detect_wd(*args, model_dir=self.model_dir, weights_sha256=HEX)
            self.assertEqual(self.report.read_bytes(), original)
            self.session_factory.assert_not_called()
            submit.assert_not_called()

    def test_partial_unpinned_resume_revalidates_each_part_of_reopened_weights(self):
        state = import_module("vqx.state")
        original = bytes(range(131))  # The midpoint is not a SHA-256 block boundary.
        self.weights.write_bytes(original)
        self.assertEqual(self.detect(), (2, 0))
        complete_report = self.report.read_bytes()
        with closing(sqlite3.connect(self.state)) as database, database:
            database.execute("DELETE FROM observation_success WHERE asset = (SELECT max(asset) FROM observation_success)")
        previous_db = self.state.read_bytes()
        open_batch = state.open_batch

        @contextmanager
        def replace_after_identity(*args, **kwargs):
            if replacement is None:
                self.weights.unlink()
            elif replacement in (original, changed_tail):
                atomic = self.model_dir / "atomic.onnx"
                atomic.write_bytes(replacement)
                atomic.replace(self.weights)
            else:
                metadata = self.weights.stat()
                self.weights.write_bytes(replacement)
                os.utime(self.weights, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
            with open_batch(*args, **kwargs) as batch:
                yield batch

        with (patch.object(wd, "_can_overlap_weight_hash", return_value=True),
              patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0),
              patch.object(state, "open_batch", replace_after_identity),
              patch.object(wd, "_overlap_sha256", wraps=wd._overlap_sha256) as overlap):
            changed_prefix, changed_tail = b"\xff" + original[1:], original[:-1] + b"\xff"
            variants = (changed_prefix, changed_tail, original[:64], original + b"\x00", None, original)
            for replacement in variants:
                with self.subTest(length=None if replacement is None else len(replacement)):
                    self.weights.write_bytes(original)
                    self.session_factory.reset_mock()
                    self.observe.reset_mock()
                    overlap.reset_mock()
                    if replacement == original:
                        self.assertEqual(self.detect(), (2, 0))
                        self.assertEqual(self.report.read_bytes(), complete_report)
                        self.session_factory.assert_called_once()
                        self.assertEqual(self.session_factory.call_args.args[0], original)
                        self.observe.assert_called_once()
                    else:
                        with self.assertRaisesRegex(ValueError, "WD weights changed|expected a regular WD model file"):
                            self.detect()
                        self.assertEqual(self.state.read_bytes(), previous_db)
                        self.assertEqual(self.report.read_bytes(), complete_report)
                        self.session_factory.assert_not_called()
                        self.observe.assert_not_called()
                    self.assertEqual(overlap.call_count, int(replacement is not None and len(replacement) >= 65))

    def test_deferred_hash_handles_block_boundaries_and_short_streams(self):
        random_bytes = random.Random(38)
        sha256 = hashlib.sha256
        with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0),
              patch.object(wd, "_can_overlap_weight_hash", return_value=True)):
            for length in (0, 1, 2, 9, 63, 64, 65, 127, 128, 129, 131, 2047, 2048, 2049, 524287, 524288, 524301):
                with self.subTest(length=length):
                    original = random_bytes.randbytes(length)
                    self.weights.write_bytes(original)
                    model = wd.WDModel(self.model_dir)
                    self.assertIsNone(model.weights)
                    self.assertEqual(model.provenance["model"], "sha256:" + sha256(original).hexdigest())
                    self.assertEqual(model.verified_weights(), original)
                    if length >= 2:
                        offset, prefix = model._weight_prefix
                        self.assertEqual(prefix.hexdigest(), sha256(original[:offset]).hexdigest())
                    for changed in (original + b"\xff", original[:-1], bytes([original[0] ^ 1]) + original[1:] if original else b"\t"):
                        if changed != original:
                            self.weights.write_bytes(changed)
                            with self.assertRaisesRegex(ValueError, "weights changed since"):
                                model.verified_weights()
                    self.weights.write_bytes(original)
                    reported_size = 2 * (length + 256 * 1024)
                    with patch.object(wd.os, "fstat", return_value=SimpleNamespace(st_size=reported_size)):
                        self.assertEqual(wd._stream_weight_digest(self.weights), (sha256(original).hexdigest(), None))

    def test_medium_regular_weight_files_keep_a_prefix_with_two_cpus(self):
        threshold = 128
        for length in (threshold - 1, threshold, threshold + 1, 2 * threshold - 1, 2 * threshold):
            for parallel in (False, True):
                with self.subTest(length=length, parallel=parallel):
                    data = bytes(range(length))
                    self.weights.write_bytes(data)
                    with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", threshold),
                          patch.object(wd, "_can_overlap_weight_hash", return_value=parallel),
                          patch.object(ThreadPoolExecutor, "submit", side_effect=AssertionError("identity started a worker"))):
                        digest, prefix = wd._stream_weight_digest(self.weights)
                    self.assertEqual(digest, hashlib.sha256(data).hexdigest())
                    if parallel and length >= threshold:
                        self.assertIsNotNone(prefix)
                        split, state = prefix
                        self.assertEqual(split, length // 2)
                        self.assertEqual(state.hexdigest(), hashlib.sha256(data[:split]).hexdigest())
                    else:
                        self.assertIsNone(prefix)

    def test_medium_custom_weight_streams_and_hashes_keep_file_digest_dispatch(self):
        data = bytes(range(192))

        class Buffer(io.BytesIO):
            def fileno(self):
                return 51

            def readinto(self, view):
                raise AssertionError("file_digest should hash the buffer directly")

        stream = SimpleNamespace(open=Mock(return_value=Buffer(data)))
        self.weights.write_bytes(data)
        metadata = self.weights.stat()
        real_file_digest = hashlib.file_digest
        with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 128),
              patch.object(wd, "_can_overlap_weight_hash", return_value=True) as affinity):
            with patch.object(wd.os, "fstat", return_value=metadata):
                self.assertEqual(wd._stream_weight_digest(stream), (hashlib.sha256(data).hexdigest(), None))
            with patch.object(hashlib, "file_digest", wraps=real_file_digest) as file_digest:
                self.assertEqual(wd._stream_weight_digest(self.weights), (hashlib.sha256(data).hexdigest(), None))
                file_digest.assert_called_once()
            affinity.assert_not_called()

    def test_extended_split_retains_full_digest_if_the_file_shrinks(self):
        metadata = tuple(self.weights.stat())
        enlarged = os.stat_result((*metadata[:6], 192, *metadata[7:]))
        with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 128),
              patch.object(wd, "_can_overlap_weight_hash", return_value=True),
              patch.object(wd.os, "fstat", return_value=enlarged)):
            for length in (80, 95, 96, 97, 100):
                with self.subTest(length=length):
                    contents = bytes(range(length))
                    self.weights.write_bytes(contents)
                    digest, split = wd._stream_weight_digest(self.weights)
                    self.assertEqual(digest, hashlib.sha256(contents).hexdigest())
                    if length < 96:
                        self.assertIsNone(split)
                    else:
                        offset, prefix = split
                        self.assertEqual(offset, 96)
                        self.assertEqual(prefix.hexdigest(), hashlib.sha256(contents[:offset]).hexdigest())

    def test_medium_weight_revalidation_detects_all_changed_regions_and_uses_the_loaded_bytes(self):
        threshold = 128
        original = bytes(range(192))
        digest = hashlib.sha256(original).hexdigest()
        with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", threshold),
              patch.object(wd, "_can_overlap_weight_hash", return_value=True)):
            self.weights.write_bytes(original)
            model = wd.WDModel(self.model_dir)
            self.assertIsNone(model.weights)
            self.assertEqual(model._weight_prefix[0], 96)
            for index in (0, 95, 96, 191):
                with self.subTest(changed=index):
                    altered = bytearray(original)
                    altered[index] ^= 255
                    self.weights.write_bytes(altered)
                    with self.assertRaisesRegex(ValueError, "WD weights changed"):
                        model.verified_weights()
            for changed in (original[:95], original[:96], original + b"x"):
                self.weights.write_bytes(changed)
                with self.subTest(length=len(changed)), self.assertRaisesRegex(ValueError, "WD weights changed"):
                    model.verified_weights()
            self.weights.write_bytes(original)
            loaded = model.verified_weights()
            self.assertEqual(hashlib.sha256(loaded).hexdigest(), digest)
            with patch.object(Path, "read_bytes", return_value=loaded) as read:
                observed = model.verified_weights()
            self.assertIs(observed, loaded)
            read.assert_called_once()
            with patch.object(ThreadPoolExecutor, "submit", side_effect=RuntimeError("no worker")):
                self.assertEqual(model.verified_weights(), original)

    def test_medium_revalidation_preserves_custom_buffer_and_hash_hooks(self):
        threshold = 128
        data = bytes(range(192))
        self.weights.write_bytes(data)
        with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", threshold),
              patch.object(wd, "_can_overlap_weight_hash", return_value=True)):
            model = wd.WDModel(self.model_dir)
            self.assertEqual(model._weight_prefix[0], 96)
            expected = hashlib.sha256(data).hexdigest()
            seen = []
            native_sha = hashlib.sha256

            def digest(obj):
                seen.append(obj)
                return native_sha(obj)

            with (patch.object(Path, "read_bytes", return_value=data), patch.object(hashlib, "sha256", digest),
                  patch.object(wd, "_overlap_sha256", side_effect=AssertionError("unexpected worker"))):
                self.assertIs(model.verified_weights(), data)
            self.assertEqual(len(seen), 1)
            self.assertIs(seen[0], data)

            class Snapshot(bytes):
                pass

            custom = Snapshot(data)
            with (patch.object(Path, "read_bytes", return_value=custom),
                  patch.object(wd, "_overlap_sha256", side_effect=AssertionError("unexpected worker"))):
                self.assertIs(model.verified_weights(), custom)
            self.assertEqual(hashlib.sha256(custom).hexdigest(), expected)

    def test_streamed_weight_digest_keeps_split_and_bytes_during_short_reads(self):
        class Stream(io.BytesIO):
            def fileno(self):
                return 42

            def readinto(self, view):
                reads.append(view.obj)
                return super().readinto(view[:maximum])

        for length in (0, 1, 2, 65535, 65536, 131071, 131072, 131073, 262143, 262144,
                       262145, 524287, 524288, 524289, 786433, 1048576, 1048593):
            data = hashlib.shake_256(str(length).encode()).digest(length)
            for maximum in (8191, 65535, 131072, 262144):
                with self.subTest(length=length, read_limit=maximum):
                    reads = []
                    source = SimpleNamespace(open=Mock(return_value=Stream(data)))
                    with (patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0),
                          patch.object(wd, "_can_overlap_weight_hash", return_value=True),
                          patch.object(wd.os, "fstat", return_value=SimpleNamespace(st_size=length))):
                        digest, (offset, prefix) = wd._stream_weight_digest(source)
                    source.open.assert_called_once_with("rb")
                    self.assertEqual(digest, hashlib.sha256(data).hexdigest())
                    midpoint = length // 2
                    split = midpoint - midpoint % (256 * 1024) or midpoint
                    self.assertEqual(offset, split)
                    self.assertEqual(prefix.hexdigest(), hashlib.sha256(data[:split]).hexdigest())
                    self.assertTrue(all(buffer is reads[0] for buffer in reads))

    def test_full_replay_keeps_only_hash_state_and_single_cpu_falls_back(self):
        original = bytes(range(131))
        self.weights.write_bytes(original)
        self.assertEqual(self.detect(), (2, 0))
        expected, state_bytes = self.report.read_bytes(), self.state.read_bytes()
        self.session_factory.reset_mock()
        read_bytes = Path.read_bytes

        def read(path):
            self.assertNotEqual(path, self.weights, "full hits must not allocate model-sized bytes")
            return read_bytes(path)

        with (patch.object(wd, "_can_overlap_weight_hash", return_value=True),
              patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0), patch.object(Path, "read_bytes", read),
              patch.object(ThreadPoolExecutor, "submit", side_effect=AssertionError("full hit started a worker"))):
            self.assertEqual(self.detect(), (2, 0))
        self.assertEqual(self.report.read_bytes(), expected)
        self.assertEqual(self.state.read_bytes(), state_bytes)
        self.session_factory.assert_not_called()

        with (patch.object(wd, "_can_overlap_weight_hash", return_value=True),
              patch.object(wd, "_PARALLEL_HASH_MIN_BYTES", 0)):
            model = wd.WDModel(self.model_dir)
            self.assertIsNone(model.weights)
            self.assertEqual(model._weight_prefix[0], len(original) // 2)
            with patch.object(wd, "_can_overlap_weight_hash", return_value=False):
                self.assertEqual(model.verified_weights(), original)
            with patch.object(ThreadPoolExecutor, "submit", side_effect=RuntimeError("no worker")):
                self.assertEqual(model.verified_weights(), original)

    def test_empty_unpinned_state_streams_weights_without_loading_a_model(self):
        self.manifest.write_bytes(b"")
        read_bytes = Path.read_bytes

        def read(path):
            self.assertNotEqual(path, self.weights, "empty state should stream the model digest")
            return read_bytes(path)

        with patch.object(Path, "read_bytes", read):
            self.assertEqual(self.detect(), (0, 0))
            self.assertEqual(self.status()["total"], 0)
            self.weights.unlink()
            with self.assertRaisesRegex(ValueError, "expected a regular WD model file"):
                self.detect()
        self.assertEqual(self.report.read_bytes(), b"")
        self.session_factory.assert_not_called()
        with closing(sqlite3.connect(self.state)) as database:
            self.assertEqual(database.execute("SELECT count(*) FROM observation_success").fetchone(), (0,))

    def test_cli_full_replay_and_status_open_only_the_vocabulary_among_inputs(self):
        self.assertEqual(self.detect(), (2, 0))
        expected, job = self.report.read_bytes(), self.status()
        self.assertEqual(job["ok"], 2)
        saved_state = self.state.read_bytes()
        self.weights.write_bytes(REPLACEMENT)
        self.report.write_bytes(b"republish the saved observations\n")
        for command in ("status", "detect"):
            with self.subTest(command=command):
                args = [*self.arguments(command), *self.wd_options, "--weights-sha256", "sha256:" + HEX.upper()]
                result = subprocess.run([sys.executable, "-B", "-c", AUDIT_REPLAY, str(self.model_dir), str(self.images),
                                         *args], capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                if command == "status":
                    self.assertEqual(json.loads(result.stdout), job)
                else:
                    self.assertIn("ok=2 error=0", result.stdout)
        self.assertEqual(self.report.read_bytes(), expected)
        self.assertEqual(self.state.read_bytes(), saved_state)

        self.weights.unlink()
        self.first.unlink()
        self.second.unlink()
        self.report.unlink()
        self.session_factory.reset_mock()
        self.assertEqual(self.status(weights_sha256=HEX), job)
        self.assertEqual(self.detect(weights_sha256=HEX), (2, 0))
        self.assertEqual(self.report.read_bytes(), expected)
        self.session_factory.assert_not_called()

    def test_unpinned_detection_still_follows_current_file_contents(self):
        self.assertEqual(self.detect(), (2, 0))
        original = self.status()
        metadata = self.weights.stat()
        self.weights.write_bytes(REPLACEMENT)
        os.utime(self.weights, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
        changed = self.status()
        self.assertNotEqual(changed["batch"], original["batch"])
        self.assertEqual(changed["pending"], 2)
        self.assertEqual(self.status(weights_sha256=HEX), original)
        self.assertEqual(self.detect(), (2, 0))
        expected_hash = "sha256:" + hashlib.sha256(REPLACEMENT).hexdigest()
        self.assertEqual([row["provenance"]["model"] for row in self.rows()], [expected_hash] * 2)
        self.assertEqual(self.session_factory.call_args.args[0], REPLACEMENT)
        self.weights.unlink()
        with self.assertRaises((OSError, ValueError)):
            self.status()
        with self.assertRaises((OSError, ValueError)):
            self.detect()

    def test_current_runtime_and_vocabulary_still_select_the_batch(self):
        self.assertEqual(self.detect(), (2, 0))
        original = self.status()
        changes = [(self.numpy, "__version__", "different-numpy"), (self.ort, "__version__", "different-ort"),
                   (ImageFile, "LOAD_TRUNCATED_IMAGES", not ImageFile.LOAD_TRUNCATED_IMAGES)]
        for module, attr, value in changes:
            with self.subTest(setting=value), patch.object(module, attr, value):
                changed = self.status(weights_sha256=HEX)
                self.assertEqual(changed, self.status())
                self.assertNotEqual(changed["batch"], original["batch"])
                self.assertEqual(changed["ok"], 0)

        # Identical tag names, order, file length and mtime still leave distinct CSV bytes.
        metadata = self.vocabulary.stat()
        changed_csv = VOCABULARY.replace(b",0", b",1")
        self.vocabulary.write_bytes(changed_csv)
        os.utime(self.vocabulary, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
        changed = self.status(weights_sha256=HEX)
        self.assertEqual(changed, self.status())
        self.assertNotEqual(changed["batch"], original["batch"])
        self.assertEqual(changed["ok"], 0)
        self.assertEqual(self.detect(weights_sha256=HEX), (2, 0))
        expected_hash = "sha256:" + hashlib.sha256(changed_csv).hexdigest()
        self.assertEqual([row["provenance"]["vocabulary"] for row in self.rows()], [expected_hash] * 2)

        previous = self.report.read_bytes()
        self.weights.unlink()
        self.session_factory.reset_mock()
        for invalid in (VOCABULARY + b"watermark,1\n", b"\xff", None):
            with self.subTest(vocabulary=invalid):
                if invalid is None:
                    self.vocabulary.unlink()
                else:
                    self.vocabulary.write_bytes(invalid)
                for action in (self.status, self.detect):
                    with self.assertRaises((OSError, ValueError)):
                        action(weights_sha256=HEX)
                self.assertEqual(self.report.read_bytes(), previous)
        self.session_factory.assert_not_called()

    def test_pinned_empty_batches_resolve_weights_only_when_initializing_a_session(self):
        self.manifest.write_bytes(b"")
        previous = b"previous report\n"
        self.report.write_bytes(previous)
        self.weights.unlink()
        options = {"model_dir": self.model_dir, "weights_sha256": HEX}
        with self.assertRaisesRegex(ValueError, "expected a regular WD model file"):
            engine.detect_wd(self.manifest, self.report, **options)
        self.assertEqual(self.report.read_bytes(), previous)
        self.assertFalse(self.state.exists())
        self.assertEqual(engine.detect_wd(self.manifest, self.report, state=self.state, **options), (0, 0))
        self.assertEqual(self.report.read_bytes(), b"")
        with closing(sqlite3.connect(self.state)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM observation_success").fetchone(), (0,))
        self.session_factory.assert_not_called()
        self.observe.assert_not_called()

    def test_cold_and_stateless_detection_require_matching_weights(self):
        previous = b"previous report\n"
        self.report.write_bytes(previous)
        for name, contents in (("changed", REPLACEMENT), ("missing", None)):
            self.state = self.root / f"{name}.sqlite"
            if contents is None:
                self.weights.unlink()
            else:
                self.weights.write_bytes(contents)
            for with_state in (False, True):
                with self.subTest(weights=contents, state=with_state):
                    args = [*self.arguments("detect", with_state=with_state), *self.wd_options, "--weights-sha256", HEX]
                    code, stdout, stderr = self.run_cli(args)
                    self.assertNotEqual(code, 0)
                    self.assertTrue(stderr.strip())
                    self.assertEqual(stdout, "")
                    self.assertEqual(self.report.read_bytes(), previous)
                    self.session_factory.assert_not_called()
                    self.observe.assert_not_called()
                    self.assertEqual(self.status(weights_sha256=HEX)["ok"], 0)

        self.weights.write_bytes(WEIGHTS)
        for with_state in (False, True):
            with self.subTest(retry_with_state=with_state):
                args = [*self.arguments("detect", with_state=with_state), *self.wd_options, "--weights-sha256", HEX.upper()]
                code, stdout, stderr = self.run_cli(args)
                self.assertEqual(code, 0, stderr)
                self.assertIn("ok=2 error=0", stdout)
                self.assertEqual(self.session_factory.call_args.args[0], WEIGHTS)
        self.assertEqual(self.status()["ok"], 2)

    def test_partial_miss_fails_before_publication_and_keeps_the_saved_success(self):
        second_data = self.second.read_bytes()
        self.second.unlink()
        self.assertEqual(self.detect(), (1, 1))
        partial = self.status()
        self.assertEqual(partial["ok"], 1)
        previous = self.report.read_bytes()
        saved, = [row for row in self.rows() if row["status"] == "ok"]
        self.second.write_bytes(second_data)
        self.first.unlink()
        self.session_factory.reset_mock()
        self.observe.reset_mock()
        args = [*self.arguments("detect"), *self.wd_options, "--weights-sha256", HEX]
        for contents in (REPLACEMENT, None):
            with self.subTest(weights=contents):
                if contents is None:
                    self.weights.unlink()
                else:
                    self.weights.write_bytes(contents)
                with self.assertRaises((OSError, ValueError)):
                    self.detect(weights_sha256=HEX)
                code, stdout, stderr = self.run_cli(args)
                self.assertNotEqual(code, 0)
                self.assertEqual(stdout, "")
                self.assertTrue(stderr.strip())
                self.assertEqual(self.report.read_bytes(), previous)
                self.assertEqual(self.status(weights_sha256=HEX), partial)
                self.session_factory.assert_not_called()
                self.observe.assert_not_called()
        self.weights.write_bytes(WEIGHTS)
        self.assertEqual(self.detect(weights_sha256=HEX), (2, 0))
        self.observe.assert_called_once_with(second_data)
        self.assertIn(saved, self.rows())
        self.assertEqual(self.status()["ok"], 2)

    def test_malformed_digests_cannot_select_a_completed_job(self):
        self.assertEqual(self.detect(), (2, 0))
        previous = self.report.read_bytes()
        invalid_digits = ("", HEX[:-1], HEX + "0", "g" + HEX[1:], "０" + HEX[1:], HEX + "\n", " " + HEX)
        invalid = [prefix + digits for prefix in ("", "sha256:") for digits in invalid_digits]
        invalid += ["sha1:" + HEX, "sha256:sha256:" + HEX]
        self.session_factory.reset_mock()
        for pin in invalid:
            with self.subTest(pin=pin):
                with self.assertRaises(ValueError):
                    wd.WDModel(self.model_dir, weights_sha256=pin)
                for action in (self.status, self.detect):
                    with self.assertRaises(ValueError):
                        action(weights_sha256=pin)
                self.assertEqual(self.report.read_bytes(), previous)
        self.session_factory.assert_not_called()

    def test_cli_pin_is_specific_to_wd_and_requires_a_model_directory(self):
        self.report.write_bytes(b"previous report\n")
        cases = [(["--detector", "dimensions"], HEX), (["--detector", "wd-tags"], HEX),
                 (self.wd_options, "not-a-sha256"), (self.wd_options, "")]
        for command in ("detect", "status"):
            command_cases = [*cases, ([], HEX)] if command == "status" else cases
            for options, pin in command_cases:
                with self.subTest(command=command, options=options, pin=pin):
                    code, stdout, stderr = self.run_cli([*self.arguments(command), *options, "--weights-sha256", pin])
                    self.assertNotEqual(code, 0)
                    self.assertEqual(stdout, "")
                    self.assertTrue(stderr.strip())
                    self.assertEqual(self.report.read_bytes(), b"previous report\n")
        with self.assertRaises(ValueError):
            engine.batch_status(self.manifest, self.state, weights_sha256=HEX)
        self.session_factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
