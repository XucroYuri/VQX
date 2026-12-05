import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from vqx import cli

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "dimensions"


def run_cli(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vqx", *map(str, args)],
        capture_output=True,
        text=True,
        timeout=15,
    )


class DimensionsCLITest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.images = self.root / "images"
        self.manifest = self.root / "manifest.jsonl"
        self.observations = self.root / "observations.jsonl"

    def scan(self):
        return run_cli("scan", self.images, "--out", self.manifest)

    def detect(self, output: Path | None = None):
        return run_cli(
            "detect", "--manifest", self.manifest, "--detector", "dimensions",
            "--out", output if output is not None else self.observations,
        )

    def assert_success(self, result: subprocess.CompletedProcess[str]):
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_dimension_model_flags_fail_in_option_priority_not_argv_order(self):
        flags = (("--threads", "2"), ("--weights-sha256", "a" * 64), ("--model-dir", "models"))
        for command in ("detect", "status"):
            required = ["--out", str(self.observations)] if command == "detect" else ["--state", str(self.root / "batch.sqlite")]
            args = [command, "--detector", "dimensions", "--manifest", str(self.manifest), *required]
            for count in (2, 3):
                for supplied in permutations(flags, count):
                    first = next(flag for flag, value in reversed(flags) if (flag, value) in supplied)
                    with (self.subTest(command=command, supplied=supplied),
                          patch.object(cli, "detect_dimensions", side_effect=AssertionError("started detection")),
                          patch.object(cli, "batch_status", side_effect=AssertionError("queried state")),
                          redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as failure):
                        cli.main([*args, *(item for pair in supplied for item in pair)])
                    self.assertEqual(failure.exception.code, 2)
                    self.assertTrue(stderr.getvalue().endswith(f"vqx {command}: error: {first} is only supported for wd-tags\n"))

    def test_example_matches_shared_fixtures_on_repeat(self):
        shutil.copytree(EXAMPLE / "images", self.images)
        for _ in range(2):
            scan = self.scan()
            self.assert_success(scan)
            self.assertIn("assets=2 sources=3", scan.stdout)
            self.assertEqual(self.manifest.read_bytes(), (EXAMPLE / self.manifest.name).read_bytes())

            detect = self.detect()
            self.assert_success(detect)
            self.assertIn("ok=1 error=1", detect.stdout)
            self.assertEqual(
                self.observations.read_bytes(), (EXAMPLE / self.observations.name).read_bytes(),
            )

    def test_raw_size_ignores_exif_orientation(self):
        self.images.mkdir()
        image = Image.new("RGB", (37, 11))
        exif = Image.Exif()
        exif[274] = 6  # EXIF orientation 6 rotates a landscape image at display time.
        image.save(self.images / "竖图.JPG", exif=exif)
        (self.images / "notes.txt").write_text("ignore me", encoding="utf-8")
        self.assert_success(self.scan())
        self.assert_success(self.detect())
        observation = json.loads(self.observations.read_text(encoding="utf-8"))
        self.assertEqual(observation["value"], {"width": 37, "height": 11})
        self.assertEqual(observation["sources"], ["竖图.JPG"])

    def test_changed_source_uses_matching_copy_or_reports_error(self):
        self.images.mkdir()
        original = self.images / "a.png"
        copy = self.images / "b.png"
        shutil.copyfile(EXAMPLE / "images" / "tile.png", original)
        shutil.copyfile(original, copy)
        self.assert_success(self.scan())

        Image.new("RGB", (10, 10)).save(original)
        self.assert_success(self.detect())
        observation = json.loads(self.observations.read_text(encoding="utf-8"))
        self.assertEqual(observation["status"], "ok")
        self.assertEqual(observation["value"], {"width": 32, "height": 18})
        self.assertEqual(observation["source"], "b.png")
        self.assertEqual(observation["sources"], ["a.png", "b.png"])

        copy.unlink()
        self.assert_success(self.detect())
        observation = json.loads(self.observations.read_text(encoding="utf-8"))
        self.assertEqual(observation["status"], "error")
        self.assertIsNone(observation["value"])
        self.assertIn("a.png has changed since scan", observation["error"])
        self.assertIn("b.png could not be read", observation["error"])

    def test_invalid_manifest_preserves_previous_output(self):
        shutil.copytree(EXAMPLE / "images", self.images)
        self.assert_success(self.scan())
        self.assert_success(self.detect())
        rows = self.manifest.read_bytes().splitlines(keepends=True)
        valid_output = self.observations.read_bytes()
        for invalid in (b"not json\n", b"\xff\n", b'{"schema":"Manifest/v2"}\n', rows[0]):
            with self.subTest(invalid=invalid):
                self.manifest.write_bytes(rows[0] + invalid)
                detect = self.detect()
                self.assertEqual(detect.returncode, 1, detect.stderr)
                self.assertIn("manifest.jsonl:2:", detect.stderr)
                self.assertEqual(self.observations.read_bytes(), valid_output)
                self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_empty_directory_yields_empty_jsonl(self):
        self.images.mkdir()
        self.assert_success(self.scan())
        self.assert_success(self.detect())
        self.assertEqual(self.manifest.read_bytes(), b"")
        self.assertEqual(self.observations.read_bytes(), b"")

    def test_observations_cannot_replace_an_input(self):
        shutil.copytree(EXAMPLE / "images", self.images)
        self.assert_success(self.scan())
        for path in (self.manifest, self.images / "tile.png"):
            with self.subTest(path=path):
                before = path.read_bytes()
                detect = self.detect(path)
                self.assertEqual(detect.returncode, 1, detect.stderr)
                self.assertIn("would overwrite", detect.stderr)
                self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
