import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import score_evidence_review as se  # noqa: E402


def key_item(kind, cond="720p crf28 short"):
    return {"kind": kind, "condition": cond, "label": "white x=1 vs yellow x=2", "errors_px": [1.0, 2.0]}


KEY = {"AAAA": key_item("wrong"), "BBBB": key_item("wrong", "360p crf38 long"), "CCCC": key_item("right"),
       "DDDD": key_item("right", "360p crf38 long")}


class ScoreTests(unittest.TestCase):
    def test_counts_follow_the_keep_only_correct_rule(self):
        results = {"answers": [
            {"id": "AAAA", "answer": "wrong", "ms": 4000, "order": 1},     # caught
            {"id": "BBBB", "answer": "unsure", "ms": 9000, "order": 2},    # not kept (unsure)
            {"id": "CCCC", "answer": "correct", "ms": 3000, "order": 3},   # kept
            {"id": "DDDD", "answer": "unsure", "ms": 6000, "order": 4},    # lost
        ]}
        s = se.score(results, KEY)
        a = s["all"]
        self.assertEqual((a["wrong_caught"], a["wrong_unsure"], a["wrong_kept"]), (1, 1, 0))
        self.assertEqual((a["right_kept"], a["right_unsure"], a["right_rejected"]), (1, 1, 0))
        self.assertEqual(s["long_exposure"]["wrong_items"], 1)
        self.assertEqual(len(s["rejected_right_items"]), 1)
        self.assertAlmostEqual(a["time_all"]["median_s"], 5.0)

    def test_missed_wrong_item_is_listed(self):
        results = {"answers": [{"id": "AAAA", "answer": "correct", "ms": 2000, "order": 1}]}
        s = se.score(results, KEY)
        self.assertEqual(s["all"]["wrong_kept"], 1)
        self.assertEqual([m["id"] for m in s["missed_items"]], ["AAAA"])
        self.assertEqual(sorted(s["missing"]), ["BBBB", "CCCC", "DDDD"])

    def test_double_answer_is_rejected(self):
        results = {"answers": [{"id": "AAAA", "answer": "wrong", "ms": 1, "order": 1},
                               {"id": "AAAA", "answer": "wrong", "ms": 1, "order": 2}]}
        with self.assertRaises(ValueError):
            se.score(results, KEY)

    def test_key_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "key.txt"
            p.write_text("# comment\n" + base64.b64encode(json.dumps(KEY).encode()).decode() + "\n", encoding="utf-8")
            self.assertEqual(se.read_key(p), KEY)


if __name__ == "__main__":
    unittest.main()
