import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_fps_rule as fr  # noqa: E402


class RuleTests(unittest.TestCase):
    def test_crossing_speed_uses_the_bracketing_frames(self):
        t = np.arange(6, dtype=float)
        self.assertAlmostEqual(fr.crossing_speed(t, np.array([-9.0, -5, -1, 3, 7, 11])), 4.0)
        self.assertAlmostEqual(fr.crossing_speed(t, np.array([-9.0, -5, np.nan, np.nan, 7, 11])), 4.0)   # bridged gap
        self.assertIsNone(fr.crossing_speed(t, np.array([1.0, 2, 3, 4, 5, 6])))

    def test_rule_length_and_class(self):
        # gap 5 frames, both balls 4 px per frame, margin 2 px: L = 5 - 0.5 - 0.5 = 4
        length = fr.rule_length(5.0, 4.0, 4.0, 2.0)
        self.assertAlmostEqual(length, 4.0)
        self.assertEqual(fr.rule_class(length, 2), "always")
        self.assertEqual(fr.rule_class(length, 4), "sometimes")        # L must be strictly larger than T
        self.assertEqual(fr.rule_class(length, 6), "sometimes")
        self.assertEqual(fr.rule_class(fr.rule_length(0.8, 4.0, 4.0, 2.0), 2), "never")
        self.assertEqual(fr.rule_class(fr.rule_length(5.0, None, 4.0, 2.0), 2), "no_speed")

    def test_exact_length_matches_the_formula_at_constant_speed(self):
        t = np.arange(21, dtype=float)
        p1 = 4.0 * (t - 6.0)                 # first event at t = 6
        p2 = 4.0 * (t - 11.0)                # second event at t = 11
        self.assertAlmostEqual(fr.exact_length(t, p1, p2, 2.0), fr.rule_length(5.0, 4.0, 4.0, 2.0))

    def test_tally_counts_phases(self):
        groups = [{"class": "always", "stride": 2, "length": 3.0, "tier1": ["cause_first", "not_certified"], "complete": [True, False]},
                  {"class": "sometimes", "stride": 4, "length": 2.0, "tier1": ["cause_first", "not_certified", "unmeasurable", "cause_first"],
                   "complete": [True, True, True, True]}]
        t = fr.tally(groups)
        self.assertEqual((t["always"]["certified"], t["always"]["not_certified"], t["always"]["not_certified_all_kept_frames_measured"]), (1, 1, 0))
        cal = next(c for c in t["calibration"] if c["bin"] == [0.25, 0.5])
        self.assertEqual(cal["judged_cases"], 3)
        self.assertAlmostEqual(cal["observed_share"], 2 / 3)
        self.assertAlmostEqual(cal["predicted_share"], 0.5)


if __name__ == "__main__":
    unittest.main()
