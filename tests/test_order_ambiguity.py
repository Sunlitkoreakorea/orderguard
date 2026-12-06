"""Checks of the twin-world construction in tools/describe_order_ambiguity.py (no rendering, no network)."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import describe_order_ambiguity as d  # noqa: E402
import run_trust_study as rts  # noqa: E402

SCENE = {"seed": 1, "family": "stress_strong_change", "direction": 1, "radius": 15, "finish_x": 300, "true_gap_ms": 4.0,
         "motions": {"red": {"crossing": 0.210, "v1": 200.0, "v2": 800.0, "change_time": 0.205, "acceleration": 0.0},
                     "blue": {"crossing": 0.214, "v1": 600.0, "v2": 150.0, "change_time": 0.220, "acceleration": 0.0}}}
STRIDE = 8                      # 30 fps: kept frames every 1/30 s; both crossings lie between 0.2000 and 0.2333
LO, HI = 6 * STRIDE / rts.FPS, 7 * STRIDE / rts.FPS


def original(color: str, t: float) -> float:
    return rts.progress_at(t, SCENE["family"], rts.Motion(**SCENE["motions"][color]))


class TwinWorld(unittest.TestCase):
    def setUp(self):
        self.times, self.cost, self.speeds = d.twin_crossings(SCENE, LO, HI)

    def twin(self, color: str, t: float) -> float:
        return d.twin_progress(SCENE, color, t, LO, HI, self.times[color])

    def test_both_crossings_lie_in_one_kept_interval(self):
        step = STRIDE / rts.FPS
        self.assertEqual(d.interval_of(0.210, step), d.interval_of(0.214, step))
        self.assertNotEqual(d.interval_of(0.210, step), d.interval_of(0.240, step))

    def test_twin_has_the_same_position_at_every_kept_frame(self):
        for i in range(0, rts.FRAMES, STRIDE):
            for color in ("red", "blue"):
                self.assertEqual(self.twin(color, i / rts.FPS), original(color, i / rts.FPS))

    def test_twin_crosses_in_the_opposite_order_with_the_same_gap(self):
        self.assertLess(self.times["blue"], self.times["red"])            # recorded world: red first
        self.assertAlmostEqual(self.times["red"] - self.times["blue"], 0.004, places=9)
        for color in ("red", "blue"):
            self.assertAlmostEqual(self.twin(color, self.times[color]), 0.0, places=9)
            self.assertTrue(LO < self.times[color] < HI)

    def test_twin_moves_forward_only_and_crosses_once(self):
        for color in ("red", "blue"):
            values = [self.twin(color, t / 4800) for t in range(0, int(0.4 * 4800) + 1)]
            self.assertTrue(all(b > a for a, b in zip(values, values[1:])))
            self.assertEqual(sum(a < 0 <= b for a, b in zip(values, values[1:])), 1)

    def test_reported_speeds_are_the_four_straight_pieces(self):
        want = []
        for color in ("red", "blue"):
            want += [-original(color, LO) / (self.times[color] - LO), original(color, HI) / (HI - self.times[color])]
        self.assertEqual(sorted(round(v, 6) for v in want), sorted(round(v, 6) for v in self.speeds))
        inside = d.GENERATOR_SPEED[0] <= min(self.speeds) and max(self.speeds) <= d.GENERATOR_SPEED[1]
        self.assertEqual(inside, self.cost <= 1.0)
        self.assertFalse(math.isnan(self.cost))


if __name__ == "__main__":
    unittest.main()
