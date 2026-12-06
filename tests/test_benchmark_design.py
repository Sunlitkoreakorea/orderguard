from __future__ import annotations

import sys
import unittest
import tempfile
from unittest.mock import patch
from PIL import Image
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_benchmark import build_scenes, render, FRAME_COUNT
from build_imlo_report import summarize
from run_neural_benchmark import direct_frames


class BenchmarkDesignTests(unittest.TestCase):
    def test_directory_time_grid_spans_both_endpoints_without_padding(self):
        # Emulate the external implementation's documented t=i*count/numframe.
        def fake_ncnn(command, cwd):
            n = int(command[command.index("-n") + 1])
            destination = Path(command[command.index("-o") + 1])
            for index in range(n):
                intensity = round(min(index * 2 / n, 1) * 128)
                Image.new("RGB", (2, 2), (intensity,) * 3).save(destination / f"{index + 1:08d}.png")
            return 0.0
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("run_neural_benchmark.run_process", side_effect=fake_ncnn):
                direct_frames(root, "fake.exe", "fake-model", root, root / "frames")
            frames = sorted((root / "frames").glob("*.png"))
            self.assertEqual(len(frames), 33)
            values = [Image.open(p).getpixel((0, 0))[0] for p in frames]
            self.assertEqual(values[0], 0)
            self.assertEqual(values[16], 64)
            self.assertEqual(values[-1], 128)
            self.assertEqual(len(set(values)), 33)

    def test_opposite_truths_have_identical_endpoints(self):
        groups = defaultdict(list)
        for scene in build_scenes(variants=3, include_controls=True):
            if not scene.input_identifiable:
                groups[scene.ambiguity_pair].append(scene)
        self.assertEqual(len(groups), 48)
        for members in groups.values():
            self.assertEqual(len(members), 2)
            self.assertNotEqual(members[0].first, members[1].first)
            for index in (0, FRAME_COUNT - 1):
                self.assertEqual(render(members[0], index).tobytes(), render(members[1], index).tobytes())

    def test_controls_do_not_hide_the_manipulated_order(self):
        grouped = defaultdict(list)
        for scene in build_scenes(variants=2, include_controls=True):
            if scene.input_identifiable:
                grouped[scene.ambiguity_pair].append(scene)
        for a, b in grouped.values():
            self.assertNotEqual(render(a, 0).tobytes(), render(b, 0).tobytes())

    def test_geometry_variants_increase_distinct_inputs(self):
        scenes = build_scenes(variants=3)
        inputs = {(render(s, 0).tobytes(), render(s, FRAME_COUNT - 1).tobytes()) for s in scenes}
        self.assertEqual(len(inputs), 12)

    def test_summary_weights_inputs_not_alternative_truth_count(self):
        def row(group, gap):
            return {"algorithm": "model", "input_group": group, "estimated_gap_ms": str(gap),
                    "signed_order_evidence_ms": str(gap), "input_identifiable": "False"}
        # Duplicating possible truths for input A must not increase its weight.
        summary = summarize([row("A", 20)] * 8 + [row("B", 0)], 12.5)[0]
        self.assertEqual(summary["unique_inputs"], 2)
        self.assertEqual(summary["mean_abs_output_gap_ms_by_input"], 10)
        self.assertEqual(summary["commitment_fraction_by_input"], 0.5)

    def test_missing_detection_is_not_scored_as_correct(self):
        row = {"algorithm": "model", "input_group": "A", "estimated_gap_ms": "",
               "signed_order_evidence_ms": "", "input_identifiable": "False",
               "ssim_full_frame": "0.90"}
        summary = summarize([row], 12.5)[0]
        self.assertEqual(summary["detection_coverage"], 0)
        self.assertIsNone(summary["commitment_fraction_by_input"])
        self.assertEqual(summary["mean_ssim_descriptive"], 0.90)


if __name__ == "__main__":
    unittest.main()
