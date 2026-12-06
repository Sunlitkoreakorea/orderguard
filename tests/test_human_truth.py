import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_human_truth as mk  # noqa: E402
import score_human_truth as sc  # noqa: E402


def answer(first, second):
    """('frame', 7) / ('none',) / ('unsure',) for each of the two events."""
    return [{"answer": a[0], "frame": a[1] if a[0] == "frame" else None} for a in (first, second)]


def item(i, group, found=True, decision="order_established", first=1, times=(100.4, 104.6), window=(95, 110)):
    return {"id": i, "dataset": "carom", "shot": 251, "set": group, "window": list(window),
            "tool": {"found": found, "decision": decision if found else None, "first": first if decision == "order_established" and found else None},
            "tracker_times": list(times)}


class ReaderTests(unittest.TestCase):
    def test_human_status(self):
        self.assertEqual(sc.human_status(answer(("frame", 6), ("frame", 10))), ("decided", 1))
        self.assertEqual(sc.human_status(answer(("frame", 10), ("frame", 8))), ("decided", 2))
        self.assertEqual(sc.human_status(answer(("frame", 6), ("frame", 7))), ("adjacent", 1))
        self.assertEqual(sc.human_status(answer(("frame", 6), ("frame", 6))), ("same_frame", None))
        self.assertEqual(sc.human_status(answer(("none",), ("frame", 6))), ("no_event", None))
        self.assertEqual(sc.human_status(answer(("frame", 6), ("unsure",))), ("unsure", None))

    def test_score(self):
        items = [item(1, "P"),                                         # tool: 1 first; reader: 1 first -> correct
                 item(2, "P", first=2),                                # tool: 2 first; reader: 1 first -> reversed
                 item(3, "P"),                                         # reader: the first ball never crosses -> the event does not exist
                 item(4, "R", decision="no_separating_frame"),         # withheld
                 item(5, "R", found=False),                            # pair not found
                 item(6, "R", times=(104.6, 100.4))]                   # tracker says 2 first, reader says 1 first
        answers = [{"id": i, "events": answer(("frame", 6), ("frame", 10)), "seconds": 12.0} for i in (1, 2, 4, 5, 6)]
        answers.append({"id": 3, "events": answer(("none",), ("frame", 10)), "seconds": 20.0})
        s = sc.score(items, answers)
        t = s["all"]["tool_stated"]
        self.assertEqual((t["items"], t["correct"], t["reversed"], t["event_does_not_exist"]), (4, 2, 1, 1))
        self.assertEqual(s["verdict"], {"H1_wrong_among_stated": 2, "H1_stated_and_decided": 3, "H1_pass": False})
        self.assertEqual(s["set_R"]["of_human_decided"], {"items": 3, "stated_correct": 1, "stated_reversed": 0, "withheld": 1, "pair_not_found": 1})
        self.assertEqual(s["all"]["tracker_reference_vs_human"], {"items": 5, "agree": 4, "disagree": 1})
        self.assertEqual([r["id"] for r in s["problems"]], [2, 3])
        self.assertEqual(s["seconds_per_item_median"], 12.0)

    def test_frame_offset_against_the_tracker(self):
        # the tracker's track is past the line from frame 101 on (crossing at 100.4); the reader marked frame 95 + 6 = 101
        s = sc.score([item(1, "P")], [{"id": 1, "events": answer(("frame", 6), ("frame", 10)), "seconds": 5}])
        self.assertEqual(s["frame_offset_reader_minus_tracker"], {"n": 2, "median": 0.0, "within_1_frame": 2, "largest": 0})
        self.assertTrue(s["verdict"]["H1_pass"])

    def test_unanswered_items_block_the_verdict(self):
        s = sc.score([item(1, "P"), item(2, "P")], [{"id": 1, "events": answer(("frame", 6), ("frame", 10)), "seconds": 5}])
        self.assertFalse(s["verdict"]["H1_pass"])

    def test_two_readers(self):
        items = [item(1, "P"), item(2, "P")]
        a = sc.rows_for(items, [{"id": 1, "events": answer(("frame", 6), ("frame", 10))}, {"id": 2, "events": answer(("frame", 6), ("frame", 6))}])
        b = sc.rows_for(items, [{"id": 1, "events": answer(("frame", 5), ("frame", 10))}, {"id": 2, "events": answer(("frame", 6), ("frame", 9))}])
        self.assertEqual(sc.agreement(a, b), {"items": 2, "same_status": 1, "both_decided": 1, "same_order": 1})


class PageTests(unittest.TestCase):
    def test_lines_are_drawn_and_nothing_marks_the_balls(self):
        frame = np.full((300, 400, 3), 60, np.uint8)
        events = [{"ball": "white", "axis": "x", "line": 120, "direction": 1}, {"ball": "red", "axis": "y", "line": 200, "direction": -1}]
        img = np.array(mk.draw(frame, events))
        self.assertEqual(tuple(img[150, 120]), mk.COLOURS[0])            # vertical line of event 1
        self.assertEqual(tuple(img[200, 300]), mk.COLOURS[1])            # horizontal line of event 2
        changed = (img != 60).any(axis=2)
        self.assertLess(changed.mean(), 0.03)                            # only two thin lines and two small arrows

    def test_wide_frames_are_scaled_with_their_lines(self):
        frame = np.full((956, 1530, 3), 60, np.uint8)
        img = np.array(mk.draw(frame, [{"ball": "white", "axis": "x", "line": 765, "direction": 1}, {"ball": "red", "axis": "y", "line": 478, "direction": 1}]))
        self.assertEqual(img.shape[1], mk.WIDTH)
        self.assertEqual(tuple(img[100, 490]), mk.COLOURS[0])            # 765 x 980 / 1530 = 490

    def test_descriptions(self):
        self.assertEqual(mk.describe({"ball": "yellow", "axis": "x", "line": 160, "direction": -1}, 0), "노란 공이 주황 세로선을 오른쪽에서 왼쪽으로 넘음")
        self.assertEqual(mk.describe({"ball": "red", "axis": "y", "line": 160, "direction": 1}, 1), "빨간 공이 보라 가로선을 위에서 아래로 넘음")


if __name__ == "__main__":
    unittest.main()
