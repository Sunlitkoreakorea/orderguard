import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_order_aware as oa  # noqa: E402
import run_real_carom as rc  # noqa: E402

CLOTH = (33, 115, 208)
COLOURS = {"white": (193, 187, 97), "yellow": (219, 154, 20), "red": (201, 65, 83)}
P = lambda *v: np.array(v, float)  # noqa: E731


def table_image(balls, w=400, h=300, radius=15):
    img = Image.new("RGB", (w, h), CLOTH)
    draw = ImageDraw.Draw(img)
    for name, (x, y) in balls.items():
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLOURS[name])
    return np.array(img)


def scene(kept: dict[str, list[tuple[float, float]]], stride: int):
    """Kept frames with the balls at the given positions, and a 'two-frame interpolator' output that
    draws every ball on the straight line between consecutive kept positions."""
    n = len(next(iter(kept.values())))
    inputs = np.stack([table_image({b: kept[b][i] for b in kept}) for i in range(n)])
    base = []
    for i in range(n - 1):
        for m in range(stride):
            u = m / stride
            base.append(table_image({b: tuple(np.array(kept[b][i]) * (1 - u) + np.array(kept[b][i + 1]) * u) for b in kept}))
    base.append(inputs[-1])
    return inputs, np.stack(base)


AREA = np.ones((300, 400), bool)
START = {"white": [(100.0, 60.0)] * 7, "yellow": [(300.0, 250.0)] * 7,           # red rests, then leaves at 40 px per kept
         "red": [(100.0, 150.0)] * 3 + [(120.0, 150.0), (160.0, 150.0), (200.0, 150.0), (240.0, 150.0)]}  # interval, from the middle of interval 2
HIT = {"yellow": [(300.0, 250.0)] * 7,                                           # white arrives at 40 px per kept interval, stops
       "white": [(40.0, 150.0), (80.0, 150.0), (120.0, 150.0)] + [(140.0, 150.0)] * 4,   # on contact in the middle of interval 2
       "red": [(170.0, 150.0)] * 3 + [(190.0, 150.0), (230.0, 150.0), (270.0, 150.0), (310.0, 150.0)]}


class PathTests(unittest.TestCase):
    def test_rest_then_moving(self):
        path = oa.one_switch_path(P(0, 0), P(0, 0), P(4, 0), P(14, 0))
        self.assertAlmostEqual(path["s"], 0.6)
        np.testing.assert_allclose(oa.path_position(path, P(0, 0), 0.5), (0, 0), atol=1e-9)
        np.testing.assert_allclose(oa.path_position(path, P(0, 0), 0.8), (2, 0), atol=1e-9)
        np.testing.assert_allclose(oa.path_position(path, P(0, 0), 1.0), (4, 0), atol=1e-9)

    def test_moving_then_rest(self):
        self.assertAlmostEqual(oa.one_switch_path(P(-10, 0), P(0, 0), P(3, 0), P(3, 0))["s"], 0.3)

    def test_bounce(self):
        path = oa.one_switch_path(P(-10, 0), P(0, 0), P(2, 0), P(-8, 0))        # reaches x = 6, comes back
        self.assertAlmostEqual(path["s"], 0.6)
        np.testing.assert_allclose(oa.path_position(path, P(0, 0), 0.6), (6, 0), atol=1e-9)
        self.assertAlmostEqual(oa.max_shift(path, P(0, 0), P(2, 0), 5), 4.8)    # at u = 0.6: 6 against 1.2 on the straight line

    def test_constant_velocity_is_left_alone(self):
        self.assertIsNone(oa.one_switch_path(P(0, 0), P(10, 1), P(20, 2), P(30, 3)))
        self.assertIsNone(oa.one_switch_path(P(0, 0), P(10, 0), P(20.5, 0), P(31, 0)))   # change below the threshold

    def test_change_outside_the_interval_is_left_alone(self):
        self.assertIsNone(oa.one_switch_path(P(-10, 0), P(0, 0), P(12, 0), P(14, 0)))    # would need s = 1.25

    def test_path_that_misses_the_next_position_is_left_alone(self):
        self.assertIsNone(oa.one_switch_path(P(-10, 0), P(0, 0), P(11, 11), P(11, 21)))  # off by 8 px


class DrawingTests(unittest.TestCase):
    def test_ball_is_moved_onto_the_two_segment_path(self):
        inputs, base = scene(START, 4)
        out, log = oa.order_aware(inputs, base, 4, AREA)
        self.assertEqual([(a["interval"], a["ball"]) for a in log["actions"]], [(2, "red")])
        self.assertAlmostEqual(log["actions"][0]["s"], 0.5, places=2)
        self.assertEqual((log["active_intervals"], log["retimed_ball_frames"]), (1, 3))
        np.testing.assert_array_equal(out[::4], inputs)                          # kept frames untouched
        for f in range(len(base)):
            if not 8 < f < 12:
                np.testing.assert_array_equal(out[f], base[f])                   # other intervals untouched
        red = rc.track(out[8:13], AREA)[:, 2]
        np.testing.assert_allclose(red[:, 0], [100, 100, 100, 110, 120], atol=1.0)   # the straight line gave 105, 110, 115
        np.testing.assert_allclose(red[:, 1], 150, atol=1.0)
        others = rc.track(out[8:13], AREA)[:, :2]
        np.testing.assert_allclose(others[:, 0], [(100, 60)] * 5, atol=0.6)
        np.testing.assert_allclose(others[:, 1], [(300, 250)] * 5, atol=0.6)

    def test_collision_keeps_both_balls_and_removes_effect_before_cause(self):
        inputs, base = scene(HIT, 4)
        before = rc.track(base[8:13], AREA)
        self.assertGreater(before[1, 2, 0], 174)                                 # straight line: red already moving ...
        self.assertLess(before[1, 0, 0], 126)                                    # ... while white is still 15 px short of contact
        out, log = oa.order_aware(inputs, base, 4, AREA)
        self.assertEqual(sorted((a["interval"], a["ball"]) for a in log["actions"]), [(2, "red"), (2, "white")])
        pos = rc.track(out[8:13], AREA)
        np.testing.assert_allclose(pos[:, 0, 0], [120, 130, 140, 140, 140], atol=1.5)   # white runs on, then stops
        np.testing.assert_allclose(pos[:, 2, 0], [170, 170, 170, 180, 190], atol=1.5)   # red waits for the contact
        np.testing.assert_allclose(pos[:, [0, 2], 1], 150, atol=1.5)
        np.testing.assert_array_equal(out[::4], inputs)

    def test_paste_respects_a_neighbouring_ball_at_the_destination(self):
        frame = table_image({"red": (170.0, 150.0)})
        src = table_image({"white": (60.0, 150.0)})
        oa.paste_ball(frame, src, P(60, 150), P(140, 150), 28.0, [], [P(170, 150)])
        self.assertEqual(tuple(frame[150, 140]), COLOURS["white"])
        self.assertEqual(tuple(frame[150, 160]), COLOURS["red"])                 # 20 px right of the new centre: red's side
        self.assertEqual(tuple(frame[150, 183]), COLOURS["red"])


class MeasureTests(unittest.TestCase):
    def test_position_errors_and_summary(self):
        rec = {"stride": 4, "kept_first": 10, "actions": [{"interval": 1, "ball": "red"}]}
        truth = np.zeros((40, 3, 2))
        truth[12, 0] = np.nan                                                    # no true position: not counted
        base, out = np.zeros((9, 3, 2)), np.zeros((9, 3, 2))
        base[5:8, 2, 0] = 6.0
        out[5:8, 2, 0] = (1.0, 2.0, np.nan)
        acted, valid, eb, eo = oa.position_errors(rec, base, out, truth)
        self.assertEqual(int(acted.sum()), 3)
        self.assertEqual(int(valid.sum()), 6 * 3 - 1)                            # 6 new frames x 3 balls, one without truth
        s = oa.error_summary(eb[acted & valid], eo[acted & valid])
        self.assertEqual((s["ball_frames"], s["both_tracked"], s["lost_order_aware"]), (3, 2, 1))
        self.assertEqual((s["median_px_plain"], s["median_px_order_aware"], s["share_order_aware_closer"]), (6.0, 1.5, 1.0))

    def test_acted_on(self):
        rec = {"stride": 4, "kept_first": 100, "actions": [{"interval": 3, "ball": "red"}]}      # frames 112..116
        pair = {"window": [114, 130], "first": {"ball": "red"}, "second": {"ball": "white"}}
        self.assertTrue(oa.acted_on(rec, pair))
        self.assertFalse(oa.acted_on(rec, {**pair, "window": [116, 130]}))
        self.assertFalse(oa.acted_on(rec, {**pair, "first": {"ball": "yellow"}}))

    def test_block_counts_pairs(self):
        case = lambda t1, plain, mine, pair=0: {  # noqa: E731
            "tier1": t1, "plain": plain, "order_aware": mine, "plain_raw": plain, "order_aware_raw": mine, "acted": True, "pair_id": pair,
            "plain_times": [1.0, 2.0], "order_aware_times": [1.0, 2.5], "true_times": [1.0, 2.5]}
        b = oa.block([case("not_certified", False, True), case("not_certified", False, True), case("not_certified", False, True, pair=7),
                      case("unmeasurable", True, False), case("not_certified", False, False),
                      case("not_certified", True, None), case("cause_first", True, True), case("cause_first", True, False)])
        self.assertEqual((b["uncertified"], b["paired_both_measured"], b["fixed"], b["broken"], b["both_wrong"]), (6, 5, 3, 1, 1))
        self.assertEqual((b["fixed_distinct_pairs"], b["broken_distinct_pairs"]), (2, 1))
        self.assertEqual((b["readable_only_plain"], b["certified"], b["certified_wrong_order_aware"]), (1, 2, 1))
        self.assertEqual((b["timing"]["cases"], b["timing"]["gap_error_mean_plain"], b["timing"]["gap_error_mean_order_aware"]), (7, 0.5, 0.0))


class RecorderTests(unittest.TestCase):
    def test_positions_of_both_outputs_are_saved_when_the_frozen_code_reads_the_frames(self):
        inputs, base = scene(START, 4)
        real = oa.cradle.neural_dense
        oa.cradle.neural_dense = lambda method, frames, stride, work, vendor: (base, 1.0)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "positions").mkdir()
                key = oa.fingerprint(inputs, 4)
                self.assertNotEqual(key, oa.fingerprint(inputs[1:], 4))
                oa.RECORDER = {"folder": folder, "pending": None,
                               "keys": {key: {"segment_start": 251, "phase": 3, "idx": np.arange(255, 280, 4), "area": AREA}}}
                frames, seconds = oa.dense(oa.METHOD, inputs, 4, folder, folder)
                self.assertFalse((folder / "recordings.jsonl").exists())
                oa.recording_track(inputs, AREA, step=4)                          # reading kept frames saves nothing
                self.assertFalse((folder / "recordings.jsonl").exists())
                pos = oa.recording_track(frames, AREA)
                np.testing.assert_array_equal(pos, rc.track(frames, AREA))
                line = json.loads((folder / "recordings.jsonl").read_text(encoding="utf-8"))
                self.assertEqual((line["segment_start"], line["stride"], line["phase"], line["kept_first"]), (251, 4, 3, 255))
                with np.load(folder / "positions" / "251_s4_p3.npz") as z:
                    self.assertEqual((z["input"].shape, z["base"].shape, z["output"].shape), ((7, 3, 2), (25, 3, 2), (25, 3, 2)))
                    self.assertAlmostEqual(float(z["base"][9, 2, 0]), 105.0, delta=0.6)
                    self.assertAlmostEqual(float(z["output"][9, 2, 0]), 100.0, delta=1.0)
                self.assertIsNone(oa.RECORDER["pending"])
        finally:
            oa.cradle.neural_dense, oa.RECORDER = real, None


if __name__ == "__main__":
    unittest.main()
