import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_real_carom as rc  # noqa: E402
import run_verifier_study as vs  # noqa: E402

CLOTH = (33, 115, 208)
COLOURS = {"white": (193, 187, 97), "yellow": (219, 154, 20), "red": (201, 65, 83)}
COND = {"resolution": "1080p", "scale": 1.0, "crf": 18, "exposure": "short"}


def scene():
    img = Image.new("RGB", (400, 300), CLOTH)
    d = ImageDraw.Draw(img)
    for name, (x, y) in {"white": (100, 80), "yellow": (250, 150), "red": (180, 240)}.items():
        d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=COLOURS[name])
    d.rectangle((300, 20, 390, 110), fill=(60, 40, 30))           # sleeve with a cream patch
    d.ellipse((330, 50, 360, 80), fill=COLOURS["white"])
    d.ellipse((40, 200, 70, 230), fill=COLOURS["white"])          # a second white blob on the cloth
    return np.array(img)


class CandidateTests(unittest.TestCase):
    def test_same_blobs_as_the_frozen_tracker(self):
        frame = scene()
        area = np.ones(frame.shape[:2], bool)
        masks = rc.ball_masks(frame, area)
        edge = vs.polygon_inside_distance([[0, 0], [399, 0], [399, 299], [0, 299]], 400, 300)
        for b in rc.BALLS:
            others = np.logical_or.reduce([masks[o] for o in rc.BALLS if o != b])
            frozen = sorted((round(c[0], 3), round(c[1], 3)) for c in rc.candidates(masks[b], frame, others))
            mine = sorted((round(c[0], 3), round(c[1], 3)) for c in vs.candidates_with_features(frame, masks, b, edge, COND, 1.0))
            self.assertEqual(frozen, mine, b)

    def test_feature_vector_matches_names(self):
        frame = scene()
        masks = rc.ball_masks(frame, np.ones(frame.shape[:2], bool))
        edge = vs.polygon_inside_distance([[0, 0], [399, 0], [399, 299], [0, 299]], 400, 300)
        cands = vs.candidates_with_features(frame, masks, "white", edge, COND, 1.0)
        self.assertEqual(len(cands), 2)                              # the sleeve patch is gated out
        for _, _, f in cands:
            self.assertEqual(len(f), len(vs.FEATURES))
            self.assertEqual(f[vs.FEATURES.index("n_same_colour")], 2.0)
            self.assertEqual(f[vs.FEATURES.index("is_white")], 1.0)

    def test_inside_distance(self):
        edge = vs.polygon_inside_distance([[10, 10], [90, 10], [90, 60], [10, 60]], 100, 80)
        self.assertEqual(edge[5, 50], 0)
        self.assertGreater(edge[35, 50], 20)


class TrackTests(unittest.TestCase):
    @staticmethod
    def frames(*per_frame):
        """per_frame: list of {colour: [(x, y, p), ...]} -> candidate lists and probabilities."""
        cands, probs = [], []
        for fr in per_frame:
            cands.append({b: [(x, y, []) for x, y, _ in fr.get(b, [])] for b in rc.BALLS})
            probs.append({b: [p for _, _, p in fr.get(b, [])] for b in rc.BALLS})
        return cands, probs

    def test_low_probability_blob_is_not_used(self):
        c, p = self.frames({"white": [(10, 10, 0.4)]})
        self.assertTrue(np.isnan(vs.track_with_probs(c, p, 0.9, 1.0)[0, 0]).all())
        self.assertEqual(tuple(vs.track_with_probs(c, p, 0.3, 1.0)[0, 0]), (10, 10))

    def test_most_probable_blob_wins(self):
        c, p = self.frames({"red": [(10, 10, 0.95), (50, 50, 0.99)]})
        self.assertEqual(tuple(vs.track_with_probs(c, p, 0.9, 1.0)[0, 2]), (50, 50))

    def test_reach_still_applies(self):
        c, p = self.frames({"red": [(10, 10, 0.99)]}, {"red": [(300, 10, 0.99)]})
        pos = vs.track_with_probs(c, p, 0.9, 1.0)
        self.assertTrue(np.isnan(pos[1, 2]).all())


if __name__ == "__main__":
    unittest.main()
