from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
from generate_benchmark import build_scenes, render
from audit_output_support import candidates, support_interval
from validate_detector_accuracy import perturb
from evaluate_benchmark_outputs import evaluate_output
from unittest.mock import patch


class ValidationTests(unittest.TestCase):
    def test_cached_measurements_recompute_opposite_truth_scores(self):
        scene = {"scene_id": "test", "finish_x": 420, "object_radius": 18, "direction": 1,
                 "start_time": .30, "red_crossing_time": .46, "blue_crossing_time": .54,
                 "input_frame_0_sha256": "0" * 64, "input_frame_1_sha256": "1" * 64,
                 "ambiguity_pair": "pair", "gap_ms": 80, "first": "red",
                 "motion_profile": "balanced", "textured_background": False}
        cached = {"red_crossing_seconds": .16, "blue_crossing_seconds": .24,
                  "detected_red_frames": 33, "detected_blue_frames": 33}
        with patch("evaluate_benchmark_outputs.probe_video", return_value="same geometry"):
            first = evaluate_output(scene, Path("test.mp4"), Path("reference.mp4"), False, cached)
            flipped = dict(scene, red_crossing_time=.54, blue_crossing_time=.46)
            second = evaluate_output(flipped, Path("test.mp4"), Path("reference.mp4"), False, cached)
        self.assertAlmostEqual(first["signed_order_evidence_ms"], -80)
        self.assertAlmostEqual(second["signed_order_evidence_ms"], 80)

    def test_full_strength_ghost_has_two_visible_candidates(self):
        scene = build_scenes()[0]
        a = perturb(scene, 0, "double_image", np.random.default_rng(0))
        self.assertEqual(len(candidates(a, "red", scene.object_radius)), 2)
        self.assertEqual(len(candidates(a, "blue", scene.object_radius)), 2)

    def test_point_interval_widens_with_missing_frames(self):
        scene = {"direction": 1, "finish_x": 100, "object_radius": 10, "target_fps": 80}
        self.assertEqual(support_interval([[80], [85], [95]], scene), (1 / 80, 2 / 80))
        self.assertEqual(support_interval([[80], [], [], [95]], scene), (0, 3 / 80))

    def test_disappeared_track_has_no_fabricated_crossing(self):
        scene = {"direction": 1, "finish_x": 100, "object_radius": 10, "target_fps": 80}
        self.assertEqual(support_interval([[80], [], []], scene), (None, None))

    def test_control_trajectories_remain_monotonic_in_both_directions(self):
        for scene in build_scenes(variants=3, include_controls=True):
            if scene.input_identifiable:
                positions = [candidates(np.asarray(render(scene, i)), "red", scene.object_radius)[0]
                             for i in (0, 8, 16, 24, 32)]
                self.assertTrue(all(scene.direction * (b - a) > 0 for a, b in zip(positions, positions[1:])))


if __name__ == "__main__":
    unittest.main()
