from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from repair_cain_dense import isolated_frames


class CainRepairTests(unittest.TestCase):
    def inputs(self, root):
        inputs = root / "inputs"
        inputs.mkdir()
        for i in range(17):
            Image.new("RGB", (640, 360), (20 + 2 * i,) * 3).save(inputs / f"{i + 1:08d}.png")
        return inputs

    def fake_process(self, command, **kwargs):
        first = Image.open(command[command.index("-0") + 1]).convert("RGB")
        second = Image.open(command[command.index("-1") + 1]).convert("RGB")
        Image.blend(first, second, .5).save(command[command.index("-o") + 1])
        return subprocess.CompletedProcess(command, 0, "fixture only", "fixture only")

    def test_new_process_for_each_midpoint_preserves_all_anchors_and_time_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = self.inputs(root)
            spec = {"executable": "fixture.exe", "model": "fixture"}
            with patch("repair_cain_dense.subprocess.run", side_effect=self.fake_process) as process:
                records = isolated_frames(root, spec, inputs, root / "frames", root / "logs")
                self.assertEqual(process.call_count, 16)
                for call in process.call_args_list:
                    self.assertNotIn("-i", call.args[0])
                again = isolated_frames(root, spec, inputs, root / "frames", root / "logs")
                self.assertEqual(process.call_count, 16)
            self.assertEqual(records, again)
            paths = sorted((root / "frames").glob("*.png"))
            self.assertEqual(len(paths), 33)
            for i, path in enumerate(paths):
                with Image.open(path) as image:
                    self.assertEqual(image.getpixel((0, 0)), (20 + i,) * 3)

    def test_black_midpoint_is_not_replaced_by_a_reference_or_baseline(self):
        def black(command, **kwargs):
            Image.new("RGB", (640, 360)).save(command[command.index("-o") + 1])
            return subprocess.CompletedProcess(command, 0, "", "")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = self.inputs(root)
            with patch("repair_cain_dense.subprocess.run", side_effect=black):
                with self.assertRaisesRegex(ValueError, "invalid midpoint"):
                    isolated_frames(root, {"executable": "fixture", "model": "fixture"}, inputs, root / "frames", root / "logs")
            self.assertFalse((root / "logs/pair_00.json").exists())
            self.assertFalse(np.any(np.array(Image.open(root / "frames/00000002.png"))))

    def test_changed_completed_output_is_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = self.inputs(root)
            spec = {"executable": "fixture", "model": "fixture"}
            with patch("repair_cain_dense.subprocess.run", side_effect=self.fake_process):
                isolated_frames(root, spec, inputs, root / "frames", root / "logs")
            Image.new("RGB", (640, 360)).save(root / "frames/00000002.png")
            with self.assertRaisesRegex(ValueError, "completed midpoint changed"):
                isolated_frames(root, spec, inputs, root / "frames", root / "logs")


if __name__ == "__main__":
    unittest.main()
