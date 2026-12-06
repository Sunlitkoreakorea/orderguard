import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_carom_quality as cq  # noqa: E402
import run_real_carom as rc  # noqa: E402

CLOTH = (33, 115, 208)
COLOURS = {"white": (193, 187, 97), "yellow": (219, 154, 20), "red": (201, 65, 83)}


class ScaleTests(unittest.TestCase):
    def test_tracker_sizes_scale_and_restore(self):
        frozen = {k: getattr(rc, k) for k in cq.TRACKER_SIZES}
        with cq.tracker_scale(0.5, 0.5):
            self.assertEqual(rc.MIN_AREA, 30)
            self.assertAlmostEqual(rc.TYPICAL_AREA, frozen["TYPICAL_AREA"] / 4)
            self.assertAlmostEqual(rc.MAX_JUMP, frozen["MAX_JUMP"] / 2)
            self.assertEqual(rc.RING, (3, 6))
            self.assertAlmostEqual(rc.MARGIN, 4.0)        # 2 px of the half-size video
        for k, v in frozen.items():
            self.assertEqual(getattr(rc, k), v)

    def test_restore_after_error(self):
        frozen = rc.MAX_JUMP
        with self.assertRaises(ValueError):
            with cq.tracker_scale(0.25, 0.25):
                raise ValueError
        self.assertEqual(rc.MAX_JUMP, frozen)

    def test_coordinate_round_trip(self):
        pts = np.array([[0.0, 0.0], [489.5, 309.5], [979.0, 619.0]])
        back = cq.to_original(cq.to_working(pts, 1 / 3, 1 / 3), 1 / 3, 1 / 3)
        np.testing.assert_allclose(back, pts, atol=1e-9)

    def test_even_sizes(self):
        for s in cq.SCALES.values():
            w, h = cq.scaled_size(s)
            self.assertEqual((w % 2, h % 2), (0, 0))
        self.assertEqual(cq.scaled_size(1.0), (980, 620))


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.stack([np.full((2, 2, 3), 10 * i, np.uint8) for i in range(20)])   # frame i has value 10*i

    def test_short_exposure_is_the_frame(self):
        kept, times = cq.exposed(self.frames, 5, np.array([6, 10]), 4, "short", 100)
        self.assertEqual(kept[0, 0, 0, 0], 10)        # dense frame 6 = frames[1]
        np.testing.assert_allclose(times, [6, 10])

    def test_long_exposure_averages_the_interval(self):
        kept, times = cq.exposed(self.frames, 5, np.array([10]), 4, "long", 100)
        # stride 4 around frame 10: frames 9..12 -> frames[4..7] -> values 40, 50, 60, 70
        self.assertEqual(kept[0, 0, 0, 0], 55)
        self.assertAlmostEqual(times[0], 10.5)

    def test_long_exposure_stops_at_the_cut(self):
        kept, times = cq.exposed(self.frames, 5, np.array([10]), 4, "long", 11)
        self.assertEqual(kept[0, 0, 0, 0], 45)          # frames 9 and 10 only
        self.assertAlmostEqual(times[0], 9.5)


class ScaledTrackingTests(unittest.TestCase):
    def test_balls_found_in_a_third_size_frame(self):
        centres = {"white": (100.0, 80.0), "yellow": (250.0, 150.0), "red": (180.0, 240.0)}
        img = Image.new("RGB", (402, 300), CLOTH)
        d = ImageDraw.Draw(img)
        for name, (x, y) in centres.items():
            d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=COLOURS[name])
        small = np.array(img.resize((134, 100), Image.BICUBIC))
        sx, sy = 134 / 402, 100 / 300
        with cq.tracker_scale(sx, sy):
            pos = cq.to_original(rc.track([small], np.ones((100, 134), bool)), sx, sy)
        for j, name in enumerate(rc.BALLS):
            self.assertLess(np.hypot(*(pos[0, j] - centres[name])), 1.5, name)


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed")
class DegradeTests(unittest.TestCase):
    def test_round_trip_keeps_frame_count_and_size(self):
        frames = np.stack([np.full((62, 98, 3), (30, 110, 200), np.uint8)] * 5)
        with tempfile.TemporaryDirectory() as tmp:
            out = cq.degrade(frames, (34, 20), 28, 7.5, Path(tmp))
        self.assertEqual(out.shape, (5, 20, 34, 3))
        self.assertLess(np.abs(out.astype(int) - (30, 110, 200)).max(), 12)


if __name__ == "__main__":
    unittest.main()
