import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from vqx import cli, engine, wd


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dimensions"
SCORES = {"bad_hands": 0.000276497, "bad_anatomy": 0.83203125, "watermark": 0.499987}
PROVENANCE = {"model": "sha256:" + "a" * 64, "vocabulary": "sha256:" + "b" * 64, "provider": "stub"}


def write_model_files(directory: Path):
    directory.mkdir()
    (directory / "model.onnx").write_bytes(b"stub model")
    (directory / "selected_tags.csv").write_bytes(
        b"tag_id,name,category\n1,watermark,0\n2,bad_hands,0\n3,bad_anatomy,0\n"
    )


def manifest_row(data: bytes, *sources: str) -> dict:
    return {
        "schema": "Manifest/v1", "asset": "sha256:" + hashlib.sha256(data).hexdigest(),
        "root": "images", "sources": list(sources),
    }


class WDDetectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        images = self.root / "images"
        images.mkdir()
        self.primary = images / "first.png"
        self.copy = images / "copy.png"
        self.tile = (EXAMPLE / "images" / "tile.png").read_bytes()
        self.primary.write_bytes(self.tile)
        self.copy.write_bytes(self.tile)
        self.good = manifest_row(self.tile, self.primary.name, self.copy.name)
        self.manifest = self.root / "manifest.jsonl"
        self.write_manifest(self.good)
        self.output = self.root / "observations.jsonl"
        self.output.write_bytes(b"previous complete report\n")
        self.model_dir = self.root / "model"
        write_model_files(self.model_dir)
        self.factory = self.enterContext(patch("vqx.wd.WDTagger", autospec=True))
        self.tagger = self.factory.return_value
        self.tagger.provenance = PROVENANCE.copy()
        self.tagger.observe.return_value = SCORES.copy()

    def write_manifest(self, *records: dict):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")

    def detect(self, output: Path | None = None):
        return engine.detect_wd(self.manifest, output or self.output, model_dir=self.model_dir)

    def test_stateless_observer_iteration_failure_preserves_the_previous_report(self):
        failure = StopIteration("observer ended")
        self.tagger.observe.side_effect = failure
        with self.assertRaisesRegex(RuntimeError, "generator raised StopIteration") as caught:
            self.detect()
        self.assertIs(caught.exception.__cause__, failure)
        self.assertEqual(self.output.read_bytes(), b"previous complete report\n")

    def test_stateless_observations_encode_shared_scores_after_all_inference(self):
        second = self.tile + b"extra source bytes"
        (self.primary.parent / "second.png").write_bytes(second)
        self.write_manifest(self.good, manifest_row(second, "second.png"))
        shared = SCORES.copy()

        def observe(data):
            if data == second:
                shared.pop("bad_hands")
                shared["bad_hands"] = -0.0
            return shared

        self.tagger.observe.side_effect = observe
        self.assertEqual(self.detect(), (2, 0))
        encoded = json.dumps(shared, separators=(",", ":"), allow_nan=False).encode("ascii")
        records = self.output.read_bytes().splitlines()
        self.assertEqual(len(records), 2)
        self.assertTrue(all(b'"value":' + encoded in record for record in records))

    def test_manifest_order_checked_source_bytes_and_per_asset_errors(self):
        invalid = (EXAMPLE / "images" / "truncated.png").read_bytes()
        images = self.primary.parent
        (images / "invalid.png").write_bytes(invalid)
        (images / "changed.png").write_bytes(b"replaced after scan")
        self.primary.write_bytes(b"also replaced after scan")
        records = [
            manifest_row(invalid, "invalid.png"),
            manifest_row(b"", "missing.png", "changed.png"),
            self.good,
        ]
        self.write_manifest(*records)
        seen = []
        previous = self.output.read_bytes()

        def observe(data: bytes):
            seen.append(data)
            self.assertEqual(self.output.read_bytes(), previous)
            # Retain the adapter's Pillow validation for the truncated PNG.
            with wd._still_image(data):
                return SCORES.copy()

        self.tagger.observe.side_effect = observe
        prior_report = self.root / "prior-report.jsonl"
        prior_report.hardlink_to(self.output)
        self.assertEqual(self.detect(), (1, 2))
        self.assertEqual(prior_report.read_bytes(), previous)
        self.assertFalse(prior_report.samefile(self.output))
        self.factory.assert_called_once_with(self.model_dir)
        self.assertTrue(all(isinstance(data, bytes) for data in seen))
        self.assertEqual([data for data in seen if data != invalid], [self.tile])
        snapshot = self.output.read_bytes()
        rows = [json.loads(line) for line in snapshot.splitlines()]
        fields = ("schema", "asset", "detector", "dimension", "sources", "provenance", "status", "value")
        self.assertEqual([tuple(row) for row in rows], [fields + ("error",)] * 2 + [fields + ("source",)])
        for row, record in zip(rows, records, strict=True):
            self.assertEqual(row["schema"], "Observation/v1")
            self.assertEqual(row["detector"], "wd-tags")
            self.assertEqual(row["dimension"], "image.tag_signals")
            self.assertEqual(row["asset"], record["asset"])
            self.assertEqual(row["sources"], record["sources"])
            self.assertEqual(row["provenance"], PROVENANCE)
        bad_image, unavailable, good = rows
        for failed in (bad_image, unavailable):
            self.assertEqual(failed["status"], "error")
            self.assertIsNone(failed["value"])
            self.assertIsInstance(failed["error"], str)
            self.assertTrue(failed["error"].strip())
        self.assertIn("missing.png", unavailable["error"])
        self.assertIn("changed.png", unavailable["error"])
        self.assertEqual(good["status"], "ok")
        self.assertEqual(good["source"], self.copy.name)
        self.assertEqual(good["value"], SCORES)

        previous = snapshot
        self.assertEqual(self.detect(), (1, 2))
        self.assertEqual(self.output.read_bytes(), snapshot)

    def test_stateless_report_is_encoded_after_source_evaluation(self):
        self.write_manifest(manifest_row(self.tile, "report-folder"))
        destination = self.primary.parent / "report-folder" / "report.jsonl"
        self.assertEqual(self.detect(destination), (0, 1))
        [row] = [json.loads(line) for line in destination.read_bytes().splitlines()]
        self.assertEqual(row["error"], "report-folder could not be read (FileNotFoundError)")
        self.tagger.observe.assert_not_called()

    def test_inference_uses_original_bytes_if_source_changes_at_hash_check(self):
        replacement = b"different contents after verification"
        self.write_manifest(manifest_row(self.tile, self.primary.name))
        sha256 = hashlib.sha256

        def change_after_hash(data=b"", **kwargs):
            digest = sha256(data, **kwargs)
            if data == self.tile:
                self.primary.write_bytes(replacement)
            return digest

        with patch.object(hashlib, "sha256", change_after_hash):
            self.assertEqual(self.detect(), (1, 0))
        self.assertEqual(self.primary.read_bytes(), replacement)
        self.tagger.observe.assert_called_once_with(self.tile)
        self.assertEqual(json.loads(self.output.read_bytes())["asset"], self.good["asset"])

    def test_late_malformed_manifest_aborts_and_preserves_output(self):
        valid = self.manifest.read_bytes()
        previous = self.output.read_bytes()
        entries = set(self.root.iterdir())
        for invalid in (b"{bad json\n", b"\xff\n", valid):
            with self.subTest(invalid=invalid):
                self.manifest.write_bytes(valid + invalid)
                with self.assertRaisesRegex(ValueError, r"manifest\.jsonl:2:"):
                    self.detect()
                self.assertEqual(self.output.read_bytes(), previous)
                self.assertEqual(set(self.root.iterdir()), entries)

    def test_failed_replace_keeps_previous_report_and_cleans_up(self):
        previous = self.output.read_bytes()
        entries = set(self.root.iterdir())
        for failure in (PermissionError("cannot publish"), KeyboardInterrupt()):
            with self.subTest(failure=type(failure).__name__):
                with patch.object(os, "replace", side_effect=failure):
                    with self.assertRaises(type(failure)):
                        self.detect()
                self.assertEqual(self.output.read_bytes(), previous)
                self.assertEqual(set(self.root.iterdir()), entries)
        self.assertEqual(self.detect(), (1, 0))
        self.assertEqual(json.loads(self.output.read_bytes())["value"], SCORES)

    def test_output_protects_manifest_all_sources_and_selected_model_files(self):
        for protected in (self.manifest, self.primary, self.copy,
                          self.model_dir / "model.onnx", self.model_dir / "selected_tags.csv"):
            targets = [protected]
            if os.name == "posix":
                alias = self.root / (protected.name + ".link")
                alias.symlink_to(protected)
                targets.append(alias)
            before = protected.read_bytes()
            for target in targets:
                with self.subTest(output=target):
                    with self.assertRaises(ValueError):
                        self.detect(target)
                    self.assertEqual(protected.read_bytes(), before)
                    self.assertTrue(target.samefile(protected))

        for unrelated in (self.model_dir / "report.jsonl", self.root / "selected_tags.csv"):
            with self.subTest(output=unrelated):
                self.assertEqual(self.detect(unrelated), (1, 0))
                self.assertEqual(json.loads(unrelated.read_bytes())["value"], SCORES)

    def test_detect_and_status_protect_model_files_from_checkpoint_aliases(self):
        previous = self.output.read_bytes()
        for name in ("model.onnx", "selected_tags.csv"):
            model_path = self.model_dir / name
            content = model_path.read_bytes()
            targets = [model_path]
            if os.name == "posix":
                alias = self.root / f"{name}.sqlite"
                alias.symlink_to(model_path)
                targets.append(alias)
            for target in targets:
                with self.subTest(state=target):
                    with self.assertRaisesRegex(ValueError, "state files must be separate from WD model files"):
                        engine.detect_wd(self.manifest, self.output, model_dir=self.model_dir, state=target)
                    with self.assertRaisesRegex(ValueError, "state files must be separate from WD model files"):
                        engine.batch_status(self.manifest, target, model_dir=self.model_dir)
                    self.assertEqual(model_path.read_bytes(), content)
                    self.assertEqual(self.output.read_bytes(), previous)
        self.factory.assert_not_called()

    def test_cli_dispatches_to_wd_and_reports_counts(self):
        with redirect_stdout(io.StringIO()) as stdout:
            result = cli.main(["detect", "--manifest", str(self.manifest), "--detector", "wd-tags",
                               "--model-dir", str(self.model_dir), "--out", str(self.output)])
        self.assertEqual(result, 0)
        self.assertIn("ok=1 error=0", stdout.getvalue())
        self.factory.assert_called_once_with(self.model_dir)
        self.tagger.observe.assert_called_once_with(self.tile)
        row = json.loads(self.output.read_bytes())
        self.assertEqual((row["detector"], row["value"]), ("wd-tags", SCORES))


class BaseInstallCLITest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "observations.jsonl"
        # Exercise the real -m entry point with both optional imports unavailable.
        (self.root / "sitecustomize.py").write_text(
            "import sys\nsys.modules.update(numpy=None, onnxruntime=None)\n", encoding="utf-8"
        )
        self.env = os.environ.copy()
        self.env["PYTHONPATH"] = os.pathsep.join([str(self.root), self.env.get("PYTHONPATH", "")])

    def cli(self, detector: str, *options: str | Path):
        return subprocess.run(
            [sys.executable, "-B", "-m", "vqx", "detect", "--manifest", str(EXAMPLE / "manifest.jsonl"),
             "--detector", detector, "--out", str(self.output), *map(str, options)],
            env=self.env, capture_output=True, text=True, timeout=15,
        )

    def test_dimensions_fixture_without_optional_runtime(self):
        result = self.cli("dimensions")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok=1 error=1", result.stdout)
        self.assertEqual(self.output.read_bytes(), (EXAMPLE / "observations.jsonl").read_bytes())

    def test_missing_wd_runtime_reports_dependency_and_preserves_output(self):
        model_dir = self.root / "model"
        write_model_files(model_dir)
        previous = b"previous complete report\n"
        self.output.write_bytes(previous)
        result = self.cli("wd-tags", "--model-dir", model_dir)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr.lower(), r"numpy|onnx ?runtime")
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_wd_requires_model_dir_with_or_without_state(self):
        previous = b"previous complete report\n"
        self.output.write_bytes(previous)
        state = self.root / "state.sqlite"
        for options in ((), ("--state", state)):
            with self.subTest(options=options):
                result = self.cli("wd-tags", *options)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--model-dir", result.stderr)
                self.assertEqual(self.output.read_bytes(), previous)
                self.assertFalse(state.exists())


if __name__ == "__main__":
    unittest.main()
