from __future__ import annotations
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from guarded_detector import Observation, observe, crossing_from_observations, evaluate_frames
from generate_benchmark import build_scenes, render
from validate_detector_accuracy import perturb


class GuardedDetectorTests(unittest.TestCase):
    def test_equal_brightness_double_image_is_rejected(self):
        scene = build_scenes()[0]
        frame = perturb(scene, 0, "double_image", np.random.default_rng(0))
        self.assertTrue(observe(frame, "red", scene.object_radius).ambiguous)
        self.assertTrue(observe(frame, "blue", scene.object_radius).ambiguous)

    def test_dim_single_objects_are_detected(self):
        scene = build_scenes()[0]
        frame = perturb(scene, 0, "brightness_055", np.random.default_rng(0))
        self.assertIsNotNone(observe(frame, "red", scene.object_radius).center_x)
        self.assertIsNotNone(observe(frame, "blue", scene.object_radius).center_x)

    def test_long_gap_cannot_create_precise_point(self):
        values = [Observation(80, False, "single")] + [Observation(None, False, "missing")] * 3 + [Observation(100, False, "single")]
        result = crossing_from_observations(values, fps=80, finish_x=100, radius=10, direction=1)
        self.assertFalse(result.accepted)
        self.assertIsNone(result.estimate_seconds)
        self.assertEqual(result.reason, "crossing_interval_too_wide")

    def test_pixel_margin_encloses_uncertain_near_line_frames(self):
        values = [Observation(x, False, "single") for x in (85, 89, 94)]
        result = crossing_from_observations(values, fps=80, finish_x=100, radius=10, direction=1)
        self.assertTrue(result.accepted)
        self.assertEqual(result.lower_seconds, 0)
        self.assertEqual(result.upper_seconds, 2 / 80)

    def test_overlapping_crossing_bounds_do_not_force_an_order(self):
        scene = build_scenes()[0]
        # Same source image in both lanes gives equal crossing times.
        frames = []
        for index in range(33):
            a = np.asarray(render(scene, index)).copy()
            # Make blue's position follow red while retaining a blue hue.
            red = a[90:171].copy()
            r, g, b = [red[:, :, i].astype(np.int16) for i in range(3)]
            mask = (r > 130) & (r - g > 60) & (r - b > 45)
            lane = np.asarray(render(scene, 0))[190:271].copy()
            lane[:] = (11, 18, 31)
            lane[mask] = (59, 133, 230)
            a[190:271] = lane
            frames.append(a)
        result = evaluate_frames(np.stack(frames), fps=80, finish_x=scene.finish_x,
            radius=scene.object_radius, direction=scene.direction)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["order"], "undetermined")


if __name__ == "__main__":
    unittest.main()
