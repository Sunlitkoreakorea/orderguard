from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orderguard import first_crossing_time, score_order  # noqa: E402


class FirstCrossingTimeTests(unittest.TestCase):
    def test_interpolates_between_frames(self) -> None:
        crossing = first_crossing_time([-2.0, -1.0, 1.0, 2.0], fps=10)
        self.assertAlmostEqual(crossing, 0.15)

    def test_short_missing_detection_is_bridged(self) -> None:
        crossing = first_crossing_time([-1.0, None, 1.0], fps=10)
        self.assertAlmostEqual(crossing, 0.10)

    def test_long_missing_detection_does_not_create_crossing(self) -> None:
        crossing = first_crossing_time(
            [-1.0, None, None, None, None, None, None, None, 1.0], fps=10
        )
        self.assertIsNone(crossing)


class ScoreOrderTests(unittest.TestCase):
    def test_correct_order_has_zero_opposite_strength(self) -> None:
        metrics = score_order(0.80, 0.95, 0.82, 0.94)
        self.assertFalse(metrics.order_reversal)
        self.assertAlmostEqual(metrics.signed_order_evidence_ms, -150.0)
        self.assertEqual(metrics.opposite_order_strength_ms, 0.0)
        self.assertAlmostEqual(metrics.estimated_gap_ms, 150.0)

    def test_reversed_order_strength_is_wrong_gap_magnitude(self) -> None:
        metrics = score_order(0.96, 0.86, 0.82, 0.94)
        self.assertTrue(metrics.order_reversal)
        self.assertAlmostEqual(metrics.signed_order_evidence_ms, 100.0)
        self.assertAlmostEqual(metrics.opposite_order_strength_ms, 100.0)
        self.assertAlmostEqual(metrics.temporal_gap_error_ms, 220.0)

    def test_missing_crossing_is_reported_as_unscorable(self) -> None:
        metrics = score_order(None, 0.90, 0.82, 0.94)
        self.assertIsNone(metrics.order_reversal)
        self.assertIsNone(metrics.signed_order_evidence_ms)
        self.assertIsNone(metrics.opposite_order_strength_ms)

    def test_zero_true_gap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_order(0.80, 0.90, 0.85, 0.85)


if __name__ == "__main__":
    unittest.main()

