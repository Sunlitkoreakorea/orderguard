from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from generate_benchmark import build_scenes, render
from run_density_followup import baseline_frames, input_order, native_frames


class DensityTests(unittest.TestCase):
    def test_anchor_certification_does_not_invent_sparse_input_truth(self):
        scenes = [s for s in build_scenes(variants=8) if s.ambiguity_pair.startswith("v7_")
            and s.gap_ms == 80 and s.direction == 1 and not s.textured_background
            and s.motion_profile == "asymmetric"]
        self.assertEqual(len(scenes), 2)
        for scene in scenes:
            frames = np.array([np.array(render(scene, i)) for i in range(33)])
            self.assertEqual(input_order(frames, [0, 32], asdict(scene)), "unresolved_from_input")
            for stride in (8, 2):
                self.assertEqual(input_order(frames, list(range(0, 33, stride)), asdict(scene)), scene.first + "_first")

    def test_all_direct_grids_retain_real_endpoint_not_padding(self):
        def fake(command, cwd):
            n = int(command[command.index("-n") + 1])
            inputs = Path(command[command.index("-i") + 1])
            destination = Path(command[command.index("-o") + 1])
            count = len(list(inputs.glob("*.png")))
            for i in range(n):
                value = round(min(i * count / n, count - 1) / (count - 1) * 128)
                Image.new("RGB", (2, 2), (value,) * 3).save(destination / f"{i + 1:08d}.png")
            return 0
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for stride in (32, 8, 2):
                inputs = root / str(stride) / "input"
                inputs.mkdir(parents=True)
                for i in range(32 // stride + 1):
                    Image.new("RGB", (2, 2)).save(inputs / f"{i + 1:08d}.png")
                with patch("run_density_followup.run_process", side_effect=fake):
                    frames, _ = native_frames(root, {"strategy": "direct_test", "executable": "test", "model": "test"}, inputs, stride, inputs.parent / "work")
                values = [Image.open(p).getpixel((0, 0))[0] for p in sorted(frames.glob("*.png"))]
                self.assertEqual(values, [i * 4 for i in range(33)])

    def test_recursive_midpoints_have_no_terminal_padding(self):
        def fake(command, cwd):
            inputs = Path(command[command.index("-i") + 1])
            output = Path(command[command.index("-o") + 1])
            images = [Image.open(p).convert("RGB") for p in sorted(inputs.glob("*.png"))]
            for i, image in enumerate(images):
                image.save(output / f"{2 * i + 1:08d}.png")
                Image.blend(image, images[min(i + 1, len(images) - 1)], .5).save(output / f"{2 * i + 2:08d}.png")
            return 0
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "inputs"
            inputs.mkdir()
            for i in range(5):
                Image.new("RGB", (2, 2), (i * 32,) * 3).save(inputs / f"{i + 1:08d}.png")
            with patch("run_density_followup.run_process", side_effect=fake):
                frames, _ = native_frames(root, {"strategy": "recursive_test", "executable": "test", "model": "test"}, inputs, 8, root / "work")
            values = [Image.open(p).getpixel((0, 0))[0] for p in sorted(frames.glob("*.png"))]
            self.assertEqual(values, [i * 4 for i in range(33)])

    def test_baselines_preserve_all_anchors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "inputs"
            inputs.mkdir()
            for i in range(5):
                Image.new("RGB", (2, 2), (i * 32,) * 3).save(inputs / f"{i + 1:08d}.png")
            for mode in ("baseline_nearest", "baseline_blend"):
                frames = baseline_frames(inputs, 8, mode, root / mode)
                for i in range(5):
                    with Image.open(frames / f"{i * 8 + 1:08d}.png") as image:
                        self.assertEqual(image.getpixel((0, 0))[0], i * 32)


if __name__ == "__main__":
    unittest.main()
