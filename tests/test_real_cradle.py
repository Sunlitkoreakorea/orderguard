import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_real_cradle as rc  # noqa: E402

WIDTH = 896


def score_with(runs):
    """Column score that is high on the given [a, b) runs and low elsewhere."""
    score = np.full(WIDTH, 5.0)
    for a, b in runs:
        score[a:b] = 100.0
    return score


class CrossingTests(unittest.TestCase):
    def test_linear_crossing(self):
        t = np.arange(5, dtype=float)
        t_cross, reason = rc.crossing(t, np.array([-4, -2, 0.5, 3, 5.0]), 0)
        self.assertEqual(reason, "accepted")
        self.assertAlmostEqual(t_cross, 1 + 2 / 2.5)

    def test_short_missing_run_is_bridged(self):
        t = np.arange(5, dtype=float)
        t_cross, reason = rc.crossing(t, np.array([-3, np.nan, np.nan, 3, 5]), 0)
        self.assertEqual(reason, "accepted")
        self.assertAlmostEqual(t_cross, 1.5)

    def test_long_missing_run_is_unmeasurable(self):
        t = np.arange(6, dtype=float)
        _, reason = rc.crossing(t, np.array([-3, np.nan, np.nan, np.nan, 3, 5]), 0)
        self.assertEqual(reason, "crossing_inside_missing_frames")

    def test_falling_back_is_rejected(self):
        t = np.arange(5, dtype=float)
        _, reason = rc.crossing(t, np.array([-3, 1, -5, 2, 4.0]), 0)
        self.assertEqual(reason, "non_monotone")


class SanitizeTests(unittest.TestCase):
    def test_missed_detections_become_nan(self):
        incoming = np.array([50, 0, 40, 20, 0.0])      # the early 0 is a missed far ball
        outgoing = np.array([0, 10, 30, 0, 50.0])       # the late 0 is a missed far ball
        inc, out = rc.sanitize(incoming, outgoing)
        self.assertTrue(np.isnan(inc[1]) and np.isnan(out[3]))
        self.assertEqual(list(inc[[0, 2, 3, 4]]), [50, 40, 20, 0])
        self.assertEqual(list(out[[0, 1, 2, 4]]), [0, 10, 30, 50])

    def test_small_jitter_is_kept(self):
        inc, out = rc.sanitize(np.array([20, 12, 14, 0.0]), np.array([0, 9, 7, 20.0]))
        self.assertFalse(np.isnan(inc).any() or np.isnan(out).any())


class GapTests(unittest.TestCase):
    def setUp(self):
        self.static = rc.static_columns(WIDTH)

    def test_separated_left_ball(self):
        left, right, runs = rc.outer_gaps(score_with([(280, 330), (345, 560)]), self.static)
        self.assertEqual(runs, 2)
        self.assertAlmostEqual(left, 15, delta=1)
        self.assertEqual(right, 0.0)                    # the wide right run holds touching balls

    def test_touching_row(self):
        self.assertEqual(rc.outer_gaps(score_with([(268, 560)]), self.static)[:2], (0.0, 0.0))

    def test_far_gap_is_clipped(self):
        left, _, _ = rc.outer_gaps(score_with([(60, 110), (320, 560)]), self.static)
        self.assertEqual(left, rc.GAP_CLIP)

    def test_ball_split_by_leg_is_one_ball(self):
        # ball spans 225..280 across the leg at 236..260; its inner edge (280) is visible
        left, _, runs = rc.outer_gaps(score_with([(225, 236), (260, 280), (300, 560)]), self.static)
        self.assertEqual(runs, 2)
        self.assertAlmostEqual(left, 20, delta=1)

    def test_inner_edge_behind_leg_is_unknown(self):
        # ball 215..250: its inner edge is hidden by the leg at 236..260, neighbour 290 is close
        left, _, _ = rc.outer_gaps(score_with([(215, 236), (290, 560)]), self.static)
        self.assertIsNone(left)


if __name__ == "__main__":
    unittest.main()
