from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_human_annotations import compare


class AnnotationTests(unittest.TestCase):
    def fixtures(self):
        manifest = {"bundle_id": "fixture", "clips": [{"clip_id": "clip", "fps": 80, "frame_count": 33}]}
        mark = {"status": "measurable", "before_frame": 10, "after_frame": 11}
        a = {"reviewer_id": "fixture_A", "bundle_id": "fixture", "complete": True, "unassisted_human": True,
             "is_test": False, "labels": {"clip": {"red": dict(mark), "blue": dict(mark)}}}
        b = copy.deepcopy(a)
        b["reviewer_id"] = "fixture_B"
        prediction = {"accepted": True, "reason": "accepted", "estimate_seconds": .13125}
        predictions = {"bundle_id": "fixture", "predictions": [{"clip_id": "clip", "result": {"red": prediction, "blue": prediction}}]}
        return a, b, manifest, predictions

    def test_same_reviewer_cannot_count_as_two(self):
        a, b, m, p = self.fixtures()
        b["reviewer_id"] = a["reviewer_id"].lower()
        with self.assertRaises(ValueError): compare(a, b, m, p)

    def test_automated_test_export_is_not_a_human_review(self):
        a, b, m, p = self.fixtures()
        a["is_test"] = True
        with self.assertRaises(ValueError): compare(a, b, m, p)

    def test_draft_is_rejected(self):
        a, b, m, p = self.fixtures()
        a["complete"] = False
        with self.assertRaises(ValueError): compare(a, b, m, p)

    def test_error_is_bounded_by_human_interval_not_midpoint_truth(self):
        a, b, m, p = self.fixtures()
        b["labels"]["clip"]["red"]["after_frame"] = 12
        rows, summary = compare(a, b, m, p)
        self.assertAlmostEqual(rows[0]["human_lower_ms"], 125)
        self.assertAlmostEqual(rows[0]["human_upper_ms"], 150)
        self.assertEqual(rows[0]["error_lower_bound_ms"], 0)
        self.assertAlmostEqual(rows[0]["error_upper_bound_ms"], 18.75)

    def test_disjoint_human_brackets_require_adjudication(self):
        a, b, m, p = self.fixtures()
        b["labels"]["clip"]["red"].update(before_frame=20, after_frame=21)
        rows, summary = compare(a, b, m, p)
        self.assertEqual(rows[0]["consensus"], "needs_adjudication")
        self.assertEqual(summary["needs_adjudication"], 1)

    def test_accepting_a_consensus_double_image_is_false_accept(self):
        a, b, m, p = self.fixtures()
        for review in (a, b):
            review["labels"]["clip"]["red"] = {"status": "multiple_images", "before_frame": None, "after_frame": None}
        rows, summary = compare(a, b, m, p)
        self.assertTrue(rows[0]["false_accept"])
        self.assertEqual(summary["false_accept_rate_against_consensus"], 1)


if __name__ == "__main__": unittest.main()
