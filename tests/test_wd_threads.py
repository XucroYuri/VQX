import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from PIL import Image

from vqx import cli, engine, wd


class WDThreadsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        images = root / "images"
        images.mkdir()
        Image.new("RGB", (3, 2), "red").save(images / "a.png")
        Image.new("RGB", (2, 3), "blue").save(images / "b.png")
        self.manifest = root / "manifest.jsonl"
        self.report = root / "report.jsonl"
        self.state = root / "state.sqlite"
        engine.scan(images, self.manifest)

        self.model_dir = root / "model"
        self.model_dir.mkdir()
        self.weights = self.model_dir / "model.onnx"
        weights = b"offline WD thread test"
        self.weights.write_bytes(weights)
        self.pin = hashlib.sha256(weights).hexdigest()
        (self.model_dir / "selected_tags.csv").write_bytes(b"name\nbad_hands\nbad_anatomy\nwatermark\n")
        self.wd_flags = ["--detector", "wd-tags", "--model-dir", str(self.model_dir)]

        prediction = MagicMock(shape=(1, 3))
        prediction.__getitem__.side_effect = {(0, 0): 0.25, (0, 1): 0.5, (0, 2): 0.75}.__getitem__
        session = Mock()
        session.get_inputs.return_value = [SimpleNamespace(name="image", type="tensor(float)", shape=[1, 4, 4, 3])]
        session.get_outputs.return_value = [SimpleNamespace(type="tensor(float)", shape=[1, 3])]
        session.run.return_value = [prediction]
        self.session_threads = []

        def open_session(path_or_bytes, sess_options, providers):
            self.assertEqual(tuple(providers), ("CPUExecutionProvider",))
            self.session_threads.append((sess_options.intra_op_num_threads, sess_options.inter_op_num_threads))
            return session

        ort = SimpleNamespace(__version__="test-ort", SessionOptions=SimpleNamespace, InferenceSession=open_session,
                              GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=1))
        self.enterContext(patch.dict(sys.modules, onnxruntime=ort, numpy=MagicMock(__version__="test-numpy")))

    def detect(self, **options):
        return engine.detect_wd(self.manifest, self.report, model_dir=self.model_dir, **options)

    def status(self, **options):
        return engine.batch_status(self.manifest, self.state, model_dir=self.model_dir, **options)

    def run_cli(self, command, *options):
        args = [command, "--manifest", str(self.manifest), "--state", str(self.state), *options]
        if command == "detect":
            args.extend(["--out", str(self.report)])
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            try:
                code = cli.main(args)
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def wd_cli(self, command, *options):
        code, stdout, stderr = self.run_cli(command, *self.wd_flags, *options)
        self.assertEqual(code, 0, stderr)
        return stdout

    def assert_cli_rejects(self, command, *options):
        code, stdout, stderr = self.run_cli(command, *options)
        self.assertNotEqual(code, 0)
        self.assertEqual(stdout, "")
        self.assertTrue(stderr.strip())

    def test_model_captures_thread_count_for_each_session_including_bounds(self):
        snapshots = [(wd.WDModel(self.model_dir), 2)]
        for count in (1, 2, 2**31 - 1):
            snapshots.append((wd.WDModel(self.model_dir, threads=count), count))
        for model, count in snapshots:
            with self.subTest(count=count):
                self.assertEqual(model.provenance["intra_op_threads"], count)
                self.assertEqual(model.load().provenance["intra_op_threads"], count)
                self.assertEqual(self.session_threads[-1], (count, 2))

    def test_stateless_detection_uses_the_same_default_and_applies_overrides_with_or_without_a_pin(self):
        self.assertEqual(self.detect(), (2, 0))
        default = self.report.read_bytes()
        rows = [json.loads(line) for line in default.splitlines()]
        self.assertEqual([row["provenance"]["intra_op_threads"] for row in rows], [2, 2])
        for threads in (None, 2):
            with self.subTest(threads=threads):
                self.assertEqual(self.detect(threads=threads), (2, 0))
                self.assertEqual(self.report.read_bytes(), default)

        for row in rows:
            row["provenance"]["intra_op_threads"] = 5
        for pin in (None, self.pin):
            with self.subTest(pin=pin):
                self.assertEqual(self.detect(threads=5, weights_sha256=pin), (2, 0))
                self.assertEqual([json.loads(line) for line in self.report.read_bytes().splitlines()], rows)
        self.assertEqual(self.session_threads, [(2, 2)] * 3 + [(5, 2)] * 2)

    def test_detect_and_status_share_thread_specific_checkpoints_with_or_without_a_pin(self):
        self.assertIn("ok=2 error=0", self.wd_cli("detect"))
        default_report = self.report.read_bytes()
        default_job = self.status()
        self.assertEqual((default_job["ok"], default_job["pending"]), (2, 0))
        self.assertEqual(self.status(threads=None), default_job)
        self.assertEqual(json.loads(self.wd_cli("status")), default_job)
        self.assertEqual(json.loads(self.wd_cli("status", "--threads", "2")), default_job)
        self.assertIn("ok=2 error=0", self.wd_cli("detect", "--threads", "2"))
        self.assertEqual(self.report.read_bytes(), default_report)
        self.assertEqual(self.session_threads, [(2, 2)])

        flags = ["--weights-sha256", self.pin, "--threads", "7"]
        pending = json.loads(self.wd_cli("status", *flags))
        self.assertEqual(pending, self.status(threads=7))
        self.assertNotEqual(pending["batch"], default_job["batch"])
        self.assertEqual((pending["ok"], pending["pending"]), (0, 2))
        self.assertIn("ok=2 error=0", self.wd_cli("detect", *flags))
        custom_report = self.report.read_bytes()
        custom_rows = [json.loads(line) for line in custom_report.splitlines()]
        self.assertEqual([row["provenance"]["intra_op_threads"] for row in custom_rows], [7, 7])
        custom_job = self.status(threads=7)
        self.assertEqual(custom_job["batch"], pending["batch"])
        self.assertEqual((custom_job["ok"], custom_job["pending"]), (2, 0))

        self.weights.write_bytes(b"replacement after both checkpoints")
        for threads, job, report in ((2, default_job, default_report), (7, custom_job, custom_report)):
            with self.subTest(threads=threads):
                self.assertEqual(self.status(threads=threads, weights_sha256=self.pin), job)
                self.assertEqual(self.detect(threads=threads, weights_sha256=self.pin, state=self.state), (2, 0))
                self.assertEqual(self.report.read_bytes(), report)
        other = self.status(threads=3, weights_sha256=self.pin)
        self.assertNotIn(other["batch"], (default_job["batch"], custom_job["batch"]))
        self.assertEqual((other["ok"], other["pending"]), (0, 2))
        self.assertEqual(self.session_threads, [(2, 2), (7, 2)])

    def test_python_rejects_invalid_counts_before_loading_or_publishing(self):
        self.report.write_bytes(b"previous report\n")
        actions = {
            "WDModel": lambda count: wd.WDModel(self.model_dir, threads=count),
            "stateless detect": lambda count: self.detect(threads=count),
            "stateful detect": lambda count: self.detect(threads=count, state=self.state),
            "status": lambda count: self.status(threads=count),
        }
        for name, action in actions.items():
            for count in (0, -1, 1.5, 2.0, True, False, "2", 2**31):
                with self.subTest(api=name, count=count), self.assertRaises((ValueError, TypeError)):
                    action(count)
        self.assertEqual(self.session_threads, [])
        self.assertEqual(self.report.read_bytes(), b"previous report\n")
        self.assertFalse(self.state.exists())

    def test_cli_rejects_invalid_wd_counts_and_dimensions_rejects_explicit_two(self):
        self.report.write_bytes(b"previous report\n")
        for command in ("detect", "status"):
            for value in ("0", "-1", "1.5", str(2**31)):
                with self.subTest(command=command, value=value):
                    self.assert_cli_rejects(command, *self.wd_flags, "--threads", value)
            with self.subTest(command=command, detector="dimensions"):
                self.assert_cli_rejects(command, "--detector", "dimensions", "--threads", "2")
        self.assert_cli_rejects("status", "--threads", "2")
        with self.assertRaises((ValueError, TypeError)):
            engine.batch_status(self.manifest, self.state, threads=2)
        self.assertEqual(self.session_threads, [])
        self.assertEqual(self.report.read_bytes(), b"previous report\n")
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
