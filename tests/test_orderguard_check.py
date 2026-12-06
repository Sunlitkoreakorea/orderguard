import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import orderguard_check as og  # noqa: E402
import run_tool_end_to_end as e2e  # noqa: E402

CLOTH = (33, 115, 208)
COLOURS = {"white": (193, 187, 97), "yellow": (219, 154, 20), "red": (201, 65, 83)}
STEP = 4.0


class EveryBlobIsABall:
    """Stands in for the trained verifier."""
    def predict_proba(self, features):
        return np.column_stack([np.zeros(len(features)), np.ones(len(features))])


def table_image(balls, w=400, h=300, radius=15):
    img = Image.new("RGB", (w, h), CLOTH)
    draw = ImageDraw.Draw(img)
    for name, (x, y) in balls.items():
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLOURS[name])
    return np.array(img)


def recording(n=10, hide=None):
    """White and red roll to the right at 24 px per recorded frame; yellow rests.
    white x = 50 + 24 i (y = 100), red x = 20 + 24 i (y = 200)."""
    frames = []
    for i in range(n):
        balls = {"white": (50.0 + 24 * i, 100.0), "red": (20.0 + 24 * i, 200.0), "yellow": (300.0, 260.0)}
        if hide == i:
            del balls["red"]
        frames.append(table_image(balls))
    return np.stack(frames)


def decision_for(report, tracker, a, b):
    for d in report["trackers"][tracker]["decisions"]:
        if {(d["a"]["ball"], d["a"]["line"]), (d["b"]["ball"], d["b"]["line"])} == {a, b}:
            return d
    raise AssertionError(f"pair {a} / {b} not found")


class CheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kept = recording()
        cls.report = og.check(cls.kept, STEP, EveryBlobIsABall())

    def test_crossings_are_bracketed_by_recorded_frames(self):
        pos = np.full((6, 3, 2), np.nan)
        pos[:, 0] = [(50 + 24 * i, 100) for i in range(6)]                 # white: 50, 74, 98, 122, 146, 170
        found = {(e["line"], e["i"], e["k"], e["direction"]) for e in og.crossings(pos, STEP, (400, 300)) if e["axis"] == "x"}
        self.assertEqual(found, {(80, 1, 2, 1), (120, 2, 4, 1), (160, 4, 5, 1)})     # at 122 the ball is inside the 2 px margin of x = 120
        slow = np.full((6, 3, 2), np.nan)
        slow[:, 0] = [(76 + 2 * i, 100) for i in range(6)]                 # 0.5 px per 1/30 s: a drift, not a crossing
        self.assertEqual(og.crossings(slow, STEP, (400, 300)), [])

    def test_order_is_stated_where_a_recorded_frame_separates_the_crossings(self):
        d = decision_for(self.report, "verified", ("white", 80), ("red", 80))
        first = d[d["first"]]
        self.assertEqual((d["decision"], first["ball"], d["evidence_frame"]), ("order_established", "white", 2))
        d = decision_for(self.report, "verified", ("white", 120), ("red", 120))
        self.assertEqual((d["decision"], d[d["first"]]["ball"], d["evidence_frame"]), ("order_established", "white", 4))

    def test_no_order_when_both_crossings_fall_between_the_same_recorded_frames(self):
        d = decision_for(self.report, "verified", ("white", 160), ("red", 120))      # both between frames 4 and 5
        self.assertEqual((d["decision"], d["first"], d["evidence_frame"]), ("no_separating_frame", None, None))

    def test_no_gap_rule_withholds_the_order_when_a_ball_is_missing(self):
        report = og.check(recording(hide=3), STEP, EveryBlobIsABall())
        d = decision_for(report, "verified", ("white", 120), ("red", 120))
        self.assertEqual(d["decision"], "ball_not_found")
        self.assertEqual(decision_for(report, "colour", ("white", 120), ("red", 120))["decision"], "order_established")

    def test_report_page_shows_the_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.html"
            og.html_report(self.kept, self.report, path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("Orders established by the recording", text)
        self.assertIn("data:image/jpeg;base64,", text)
        self.assertIn("white ball crosses x = 80", text)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.idx = np.arange(100, 140, 4)                                   # recorded frames 100, 104, ...
        self.truth = np.full((200, 3, 2), np.nan)
        t = np.arange(200)
        self.truth[:, 0] = np.column_stack([50 + 6 * (t - 100), np.full(200, 100.0)])      # white: x = 80 at t = 105
        self.truth[:, 2] = np.column_stack([20 + 6 * (t - 100), np.full(200, 200.0)])      # red:   x = 80 at t = 110
        self.a = {"ball": "white", "axis": "x", "line": 80, "direction": 1, "i": 1, "k": 2}
        self.b = {"ball": "red", "axis": "x", "line": 80, "direction": 1, "i": 2, "k": 3}

    def test_true_crossing_time(self):
        t, status = e2e.true_crossing(self.truth, self.a, 104, 108)
        self.assertEqual(status, "ok")
        self.assertAlmostEqual(t, 105.0)

    def test_verdicts(self):
        self.assertEqual(e2e.judge({"a": self.a, "b": self.b, "first": "a"}, self.idx, self.truth)["verdict"], "correct")
        self.assertEqual(e2e.judge({"a": self.a, "b": self.b, "first": "b"}, self.idx, self.truth)["verdict"], "reversed")
        ghost = {**self.b, "line": 240}                                     # red never reaches x = 240 in that bracket
        self.assertEqual(e2e.judge({"a": self.a, "b": ghost, "first": "a"}, self.idx, self.truth)["verdict"], "false_event")
        self.truth[109, 2] = np.nan
        self.assertEqual(e2e.judge({"a": self.a, "b": self.b, "first": "a"}, self.idx, self.truth)["verdict"], "unclear")

    def test_twice_crossed_line_is_unclear(self):
        self.truth[104:109, 0, 0] = [74, 82, 78, 84, 98]                    # over the line, back, over again
        self.assertEqual(e2e.true_crossing(self.truth, self.a, 104, 108)[1], "unclear")

    def test_coverage_against_frozen_pairs(self):
        spec = lambda ball, line: {"ball": ball, "origin": [0.0, 0.0], "u": [1.0, 0.0], "offset": float(line)}  # noqa: E731
        frozen = [{"family": "crossing", "window": [100, 124], "first": spec("white", 80), "second": spec("red", 80)},
                  {"family": "crossing", "window": [100, 124], "first": spec("white", 160), "second": spec("red", 120)},
                  {"family": "crossing", "window": [60, 84], "first": spec("white", 80), "second": spec("red", 80)},     # outside this recording
                  {"family": "collision", "window": [100, 124], "first": spec("white", 80), "second": spec("red", 80)}]
        decisions = [{"a": self.a, "b": self.b, "decision": "order_established"}]
        self.assertEqual(e2e.coverage(decisions, frozen, self.idx), {"frozen_pairs": 2, "found_as_pair": 1, "order_stated": 1})
        self.assertEqual(e2e.frozen_identity({"ball": "red", "u": [0.0, -1.0], "offset": -240.0}), ("red", "y", 240, -1))


if __name__ == "__main__":
    unittest.main()
