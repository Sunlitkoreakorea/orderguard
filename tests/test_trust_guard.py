import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from trust_guard import (Center, certify_order, linear_crossing, measure_center,  # noqa: E402
                         point_crossing, smooth_motion_order)
import run_trust_study as study  # noqa: E402


class CertifyOrderTest(unittest.TestCase):
    def test_separating_frame_certifies_order(self):
        red = [-10.0, -2.0, 5.0, 12.0]
        blue = [-20.0, -9.0, -2.0, 6.0]
        self.assertEqual(certify_order(red, blue).order, "red_first")
        self.assertEqual(certify_order(blue, red).order, "blue_first")

    def test_same_interval_is_not_certified(self):
        red = [-10.0, -4.0, 3.0, 9.0]
        blue = [-12.0, -5.0, 2.0, 8.0]
        self.assertEqual(certify_order(red, blue).order, "not_certified")

    def test_margin_blocks_near_line_positions(self):
        red = [-10.0, 1.0, 9.0]
        blue = [-10.0, -1.0, 9.0]
        self.assertEqual(certify_order(red, blue, margin=1.5).order, "not_certified")
        self.assertEqual(certify_order(red, blue, margin=0.5).order, "red_first")

    def test_missing_or_backward_input_is_unmeasurable(self):
        self.assertEqual(certify_order([-5.0, None, 5.0], [-5.0, 0.0, 5.0]).order, "unmeasurable")
        self.assertEqual(certify_order([-5.0, 5.0, -5.0], [-6.0, -3.0, 6.0]).order, "unmeasurable")


class SmoothMotionTest(unittest.TestCase):
    def test_constant_velocity_has_margin_only_bound(self):
        times = [0.0, 0.1, 0.2, 0.3, 0.4]
        progress = [-25.0, -15.0, -5.0, 5.0, 15.0]  # 100 px/s, crossing at 0.25 s
        estimate, bound = linear_crossing(times, progress, margin=1.0)
        self.assertAlmostEqual(estimate, 0.25)
        self.assertAlmostEqual(bound, 0.01)

    def test_velocity_change_widens_bound(self):
        times = [0.0, 0.1, 0.2, 0.3, 0.4]
        steady = linear_crossing(times, [-25.0, -15.0, -5.0, 5.0, 15.0])[1]
        jerky = linear_crossing(times, [-35.0, -15.0, -5.0, 5.0, 35.0])[1]
        self.assertGreater(jerky, steady)

    def test_edge_interval_is_not_certified(self):
        times = [0.0, 0.1, 0.2]
        check = smooth_motion_order(times, [-5.0, 5.0, 15.0], [-15.0, -5.0, 5.0])
        self.assertEqual(check.order, "not_certified")


class OutputReadingTest(unittest.TestCase):
    def test_point_crossing_interpolates_between_frames(self):
        centers = [Center(x, "ok") for x in (90.0, 95.0, 101.0, 107.0)]
        t, reason = point_crossing(10.0, centers, finish_x=110, radius=10, direction=1)
        self.assertEqual(reason, "accepted")
        self.assertAlmostEqual(t, (1 + 5 / 6) / 10)

    def test_double_image_near_crossing_is_rejected(self):
        centers = [Center(90.0, "ok"), Center(None, "multiple_objects"), Center(101.0, "ok"), Center(107.0, "ok")]
        self.assertEqual(point_crossing(10.0, centers, 110, 10, 1)[1], "multiple_objects_near_crossing")


class RenderingTest(unittest.TestCase):
    def test_reference_crossings_are_read_within_half_millisecond(self):
        for i, family in enumerate(study.FAMILIES):
            scene = study.sample_scene(4242 + i, family)
            frames = np.stack([study.render(scene, k / study.FPS) for k in range(study.FRAMES)])
            read = study.read_order(scene, frames)
            for color in ("red", "blue"):
                error = abs(read[color]["crossing_s"] - scene["motions"][color]["crossing"]) * 1000
                self.assertLess(error, 0.5)

    def test_centroid_uses_pixel_centres(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[120:140, 100:120, 0] = 220
        self.assertAlmostEqual(measure_center(frame, "red", 10).x, 110.0)

    def test_scene_sampling_is_deterministic(self):
        self.assertEqual(study.sample_scene(77, "abrupt_velocity_change"),
                         study.sample_scene(77, "abrupt_velocity_change"))


if __name__ == "__main__":
    unittest.main()
