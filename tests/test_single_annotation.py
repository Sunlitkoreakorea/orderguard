from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_single_annotation import compare_single, make_status


class SingleReviewTests(unittest.TestCase):
    def fixture(self):
        manifest = {"bundle_id": "fixture", "clips": [{"clip_id": "clip", "fps": 80, "frame_count": 33}]}
        mark = {"status": "measurable", "before_frame": 10, "after_frame": 18}
        review = {"reviewer_id": "fixture_A", "bundle_id": "fixture", "complete": True,
            "unassisted_human": True, "is_test": False,
            "labels": {"clip": {"red": dict(mark), "blue": dict(mark)}}}
        pred = {"accepted": True, "reason": "accepted", "estimate_seconds": .15}
        predictions = {"bundle_id": "fixture", "predictions": [{"clip_id": "clip",
            "result": {"red": dict(pred), "blue": dict(pred), "order": "red_first"}}]}
        return review, manifest, predictions

    def test_wide_interval_does_not_become_exact_truth_or_resolved_order(self):
        review, manifest, predictions = self.fixture()
        rows, orders, summary = compare_single(review, manifest, predictions)
        self.assertEqual(rows[0]["error_lower_bound_ms"], 0)
        self.assertAlmostEqual(rows[0]["error_upper_bound_ms"], 75)
        self.assertTrue(rows[0]["point_inside_human_interval"])
        self.assertEqual(orders[0]["reviewer_order"], "undetermined")
        self.assertIsNone(orders[0]["order_match_when_human_resolved"])
        self.assertEqual(summary["completed_human_reviews"], 1)
        self.assertFalse(summary["human_validation_completed"])
        self.assertNotIn("cohen_kappa", summary)

    def test_conflicts_are_separate_from_unavailable_timing(self):
        review, manifest, predictions = self.fixture()
        review["labels"]["clip"]["red"] = {"status": "multiple_images", "before_frame": None, "after_frame": None}
        predictions["predictions"][0]["result"]["blue"].update(accepted=False, estimate_seconds=None)
        rows, _, summary = compare_single(review, manifest, predictions)
        self.assertEqual(summary["accepted_despite_reviewer_unmeasurable"], 1)
        self.assertEqual(summary["reviewer_measurable_machine_rejected"], 1)
        self.assertEqual(summary["accepted_with_human_interval"], 0)
        self.assertIsNone(rows[0]["error_lower_bound_ms"])

    def test_disjoint_time_has_positive_minimum_error_and_order_can_resolve(self):
        review, manifest, predictions = self.fixture()
        review["labels"]["clip"]["blue"].update(before_frame=20, after_frame=21)
        rows, orders, _ = compare_single(review, manifest, predictions)
        self.assertAlmostEqual(rows[1]["error_lower_bound_ms"], 100)
        self.assertEqual(orders[0]["reviewer_order"], "red_first")
        self.assertTrue(orders[0]["order_match_when_human_resolved"])

    def test_duplicates_and_fake_reviews_are_rejected(self):
        review, manifest, predictions = self.fixture()
        duplicate = copy.deepcopy(predictions)
        duplicate["predictions"].append(copy.deepcopy(duplicate["predictions"][0]))
        with self.assertRaises(ValueError):
            compare_single(review, manifest, duplicate)
        review["is_test"] = True
        with self.assertRaises(ValueError):
            compare_single(review, manifest, predictions)

    def test_one_review_completes_only_the_single_reviewer_stage(self):
        review, manifest, predictions = self.fixture()
        status = make_status(review, manifest, "fixture_sha", Path("fixture-output"))
        self.assertEqual(status["planned_human_reviews_for_current_stage"], 1)
        self.assertEqual(status["completed_human_reviews"], 1)
        self.assertTrue(status["human_review_stage_completed"])
        self.assertFalse(status["human_validation_completed"])
        self.assertNotIn("awaiting", status["status"])


if __name__ == "__main__":
    unittest.main()
