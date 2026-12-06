"""Checks of the outline tracker and of the second scoring (drawn frames only; no video, no network)."""
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_second_tracker as rs  # noqa: E402
import shape_tracker as st  # noqa: E402

CLOTH = (33, 118, 212)
COLOUR = {"white": (180, 175, 95), "yellow": (200, 150, 30), "red": (140, 10, 18)}
SIZE = (420, 300)
AREA = np.ones((SIZE[1], SIZE[0]), bool)
R = 16


def frame(centres: dict, shadow: bool = True, smear: dict | None = None, extra=None) -> np.ndarray:
    """Three balls on a cloth, each with a darker patch of cloth under it; `smear` draws one ball stretched along x."""
    s = 4
    img = Image.new("RGB", (SIZE[0] * s, SIZE[1] * s), CLOTH)
    d = ImageDraw.Draw(img)
    for ball, (x, y) in centres.items():
        if shadow:
            d.ellipse(((x - R) * s, (y + R - 6) * s, (x + R) * s, (y + R + 8) * s), fill=tuple(int(v * 0.45) for v in CLOTH))
        half = R + (smear or {}).get(ball, 0)
        d.ellipse(((x - half) * s, (y - R) * s, (x + half) * s, (y + R) * s), fill=COLOUR[ball])
    if extra:
        extra(d, s)
    return np.array(img.resize(SIZE, Image.BOX))


def shot(n: int = 12, **kw) -> tuple[list, list]:
    truth = [{"white": (90.0 + 2.5 * i, 80.0), "yellow": (300.0 - 3.0 * i, 150.0 + 1.5 * i), "red": (200.0, 230.0)} for i in range(n)]
    return [frame(c, **kw) for c in truth], truth


class OutlineTracker(unittest.TestCase):
    def test_finds_and_names_the_three_balls(self):
        frames, truth = shot()
        pos, info = st.track_shot(frames, AREA)
        self.assertEqual(info["found"], {"white": 12, "yellow": 12, "red": 12})
        for i, c in enumerate(truth):
            for j, ball in enumerate(st.BALLS):
                self.assertLess(np.hypot(*(pos[i, j] - np.array(c[ball]))), 1.5, (i, ball))
        self.assertAlmostEqual(info["usual_radius"], R, delta=2.5)

    def test_the_shadow_under_a_ball_does_not_move_its_centre(self):
        with_shadow, _ = shot(shadow=True)
        without, _ = shot(shadow=False)
        a, b = st.track_shot(with_shadow, AREA)[0], st.track_shot(without, AREA)[0]
        self.assertLess(np.nanmax(np.abs(a - b)), 0.8)

    def test_shadow_pixels_are_not_object_pixels(self):
        dark = np.full((10, 10, 3), tuple(int(v * 0.45) for v in CLOTH), np.uint8)
        img = np.full((40, 40, 3), CLOTH, np.uint8)
        img[10:20, 10:20] = dark
        img[25:35, 25:35] = COLOUR["red"]
        obj = st.object_image(img, np.ones((40, 40), bool))
        self.assertEqual(float(obj[10:20, 10:20].max()), 0.0)
        self.assertGreater(float(obj[25:35, 25:35].min()), st.OBJECT)

    def test_a_blurred_ball_is_still_found(self):
        frames, truth = shot()
        for i in (5, 6, 7):                                   # the yellow ball smeared to twice its width in three frames
            frames[i] = frame(truth[i], smear={"yellow": 14})
        pos, info = st.track_shot(frames, AREA)
        self.assertGreaterEqual(info["blurred_taken"], 1)
        for i in (5, 6, 7):
            self.assertFalse(np.isnan(pos[i, 1, 0]), i)
            self.assertLess(np.hypot(*(pos[i, 1] - np.array(truth[i]["yellow"]))), 2.5)

    def test_a_hand_is_not_a_ball(self):
        def hand(d, s):                                       # a skin-coloured arm reaching in from the edge
            d.rectangle((300 * s, 20 * s, 420 * s, 70 * s), fill=(205, 170, 140))
            d.ellipse((280 * s, 25 * s, 320 * s, 65 * s), fill=(205, 170, 140))
        frames, truth = shot()
        frames = [frame(c, extra=hand) for c in truth]
        pos, _ = st.track_shot(frames, AREA)
        for i, c in enumerate(truth):
            for j, ball in enumerate(st.BALLS):
                self.assertLess(np.hypot(*(pos[i, j] - np.array(c[ball]))), 1.5, (i, ball))

    def test_a_ball_cannot_jump_across_the_table(self):
        frames, truth = shot()
        far = dict(truth[6], red=(60.0, 250.0))               # the red ball drawn 140 px away in one frame
        frames[6] = frame(far)
        pos, _ = st.track_shot(frames, AREA)
        self.assertTrue(np.isnan(pos[6, 2, 0]))
        self.assertLess(np.hypot(*(pos[7, 2] - np.array(truth[7]["red"]))), 1.5)

    def test_cloth_mix(self):
        groups = {"yellow": np.array([150 / 200, 30 / 200])}
        self.assertEqual(st.cloth_mix(COLOUR["yellow"], np.array(CLOTH, float), groups["yellow"]), 0.0)
        mixed = tuple(0.8 * b + 0.2 * c for b, c in zip(COLOUR["yellow"], CLOTH))
        self.assertAlmostEqual(st.cloth_mix(mixed, np.array(CLOTH, float), groups["yellow"]), 0.2, delta=0.1)
        self.assertIsNone(st.cloth_mix((205, 170, 140), np.array(CLOTH, float), groups["yellow"]))


class SecondScoring(unittest.TestCase):
    def setUp(self):
        self.pos = np.full((10, 3, 2), np.nan)
        self.pos[5] = [[110.0, 50.0], [80.0, 95.0], [10.0, 10.0]]
        a = {"ball": "white", "axis": "x", "line": 100, "direction": 1}       # white moves right across x = 100
        b = {"ball": "yellow", "axis": "y", "line": 100, "direction": 1}      # yellow moves down across y = 100
        self.decision = {"a": a, "b": b, "first": "a"}

    def test_confirmed_when_the_outline_tracker_sees_the_same_separating_frame(self):
        r = rs.evidence_status(self.decision, 5, self.pos, 3.0)
        self.assertEqual(r["evidence"], "confirmed")
        self.assertAlmostEqual(r["first_past_px"], 10.0)
        self.assertAlmostEqual(r["second_past_px"], -5.0)

    def test_within_tolerance_and_contradicted(self):
        self.pos[5, 1] = [80.0, 102.0]                        # the second ball already 2 px past its line
        self.assertEqual(rs.evidence_status(self.decision, 5, self.pos, 3.0)["evidence"], "within_tolerance")
        self.pos[5, 1] = [80.0, 104.0]
        self.assertEqual(rs.evidence_status(self.decision, 5, self.pos, 3.0)["evidence"], "contradicted")
        self.pos[5, 1] = [80.0, 95.0]
        self.pos[5, 0] = [96.0, 50.0]                         # the first ball 4 px short of its line
        self.assertEqual(rs.evidence_status(self.decision, 5, self.pos, 3.0)["evidence"], "contradicted")

    def test_ball_not_found_and_direction(self):
        self.pos[5, 0] = np.nan
        self.assertEqual(rs.evidence_status(self.decision, 5, self.pos, 3.0)["evidence"], "ball_not_found")
        back = {"a": {"ball": "white", "axis": "x", "line": 100, "direction": -1}, "b": self.decision["b"], "first": "b"}
        self.pos[5] = [[110.0, 50.0], [80.0, 105.0], [0.0, 0.0]]              # yellow past its line, white (moving left) not yet at x = 100
        self.assertEqual(rs.evidence_status(back, 5, self.pos, 3.0)["evidence"], "confirmed")

    def test_distinct_pairs_take_the_worst_statement(self):
        base = {"shot": 0, "outline_verdict": "correct", "colour_verdict": "correct"}
        rows = [{**base, "pair": [["w"], ["y"]], "evidence": "confirmed"}, {**base, "pair": [["w"], ["y"]], "evidence": "contradicted"},
                {**base, "pair": [["w"], ["r"]], "evidence": "confirmed"}, {**base, "pair": [["w"], ["r"]], "evidence": "ball_not_found"},
                {**base, "pair": [["y"], ["r"]], "evidence": "within_tolerance"}]
        t = rs.tally(rows)
        self.assertEqual(t["distinct_pairs"], {"all": 3, "confirmed": 1, "undecided": 1, "contradicted": 1})
        self.assertEqual(t["evidence"]["confirmed"], 2)
        self.assertEqual(t["stated"], 5)


if __name__ == "__main__":
    unittest.main()
