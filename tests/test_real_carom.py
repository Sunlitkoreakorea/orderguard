import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_real_carom as rc  # noqa: E402

CLOTH = (33, 115, 208)
COLOURS = {"white": (193, 187, 97), "yellow": (219, 154, 20), "red": (201, 65, 83)}


def table_image(balls, w=400, h=300, radius=15):
    """Blue cloth with solid balls at the given centres {name: (x, y)}."""
    img = Image.new("RGB", (w, h), CLOTH)
    draw = ImageDraw.Draw(img)
    for name, (x, y) in balls.items():
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=COLOURS[name])
    return np.array(img)


class TrackerTests(unittest.TestCase):
    def test_three_balls_found_at_their_centres(self):
        centres = {"white": (100.0, 80.0), "yellow": (250.0, 150.0), "red": (180.0, 240.0)}
        frame = table_image(centres)
        pos = rc.track([frame], np.ones(frame.shape[:2], bool))
        for j, name in enumerate(rc.BALLS):
            self.assertLess(np.hypot(*(pos[0, j] - centres[name])), 0.6, name)

    def test_touching_balls_keep_separate_centres(self):
        centres = {"white": (150.0, 150.0), "yellow": (181.0, 150.0), "red": (300.0, 60.0)}
        pos = rc.track([table_image(centres)], np.ones((300, 400), bool))
        self.assertLess(abs(pos[0, 0, 0] - 150.0), 0.6)
        self.assertLess(abs(pos[0, 1, 0] - 181.0), 0.6)

    def test_ball_outside_table_area_is_ignored(self):
        frame = table_image({"red": (50.0, 50.0)})
        area = np.zeros(frame.shape[:2], bool)
        area[:, 200:] = True
        pos = rc.track([frame], area)
        self.assertTrue(np.isnan(pos[0, 2]).all())

    def test_ball_coloured_blob_off_the_cloth_is_ignored(self):
        img = Image.new("RGB", (400, 300), CLOTH)
        draw = ImageDraw.Draw(img)
        draw.rectangle((230, 90, 370, 210), fill=(60, 40, 30))          # dark sleeve reaching over the table ...
        draw.ellipse((285, 135, 315, 165), fill=COLOURS["white"])      # ... with a ball-sized cream patch on it
        frame = np.array(img)
        pos = rc.track([frame], np.ones(frame.shape[:2], bool))
        self.assertTrue(np.isnan(pos[0, 0]).all())
        on_cloth = table_image({"white": (300.0, 150.0)})
        self.assertLess(abs(rc.track([on_cloth], np.ones((300, 400), bool))[0, 0, 0] - 300.0), 0.6)

    def test_far_jump_is_rejected(self):
        frames = [table_image({"red": (50.0, 150.0)}), table_image({"red": (350.0, 150.0)})]
        pos = rc.track(frames, np.ones((300, 400), bool))
        self.assertTrue(np.isnan(pos[1, 2]).all())

    def test_sparse_step_widens_reach(self):
        frames = [table_image({"red": (50.0, 150.0)}), table_image({"red": (350.0, 150.0)})]
        pos = rc.track(frames, np.ones((300, 400), bool), step=4)
        self.assertLess(abs(pos[1, 2, 0] - 350.0), 0.6)


def straight_hit(n=40, k=20, speed=10.0, out_speed=8.0, contact_gap=30.0):
    """White rolls along +x into a resting red ball; red starts moving at frame k, white stops."""
    pos = np.full((n, 3, 2), np.nan)
    rest = np.array([300.0, 100.0])
    t_contact = k - 0.5
    for i in range(n):
        x_white = rest[0] - contact_gap + speed * (min(i, t_contact) - t_contact)
        pos[i, 0] = (x_white, rest[1])
        pos[i, 2] = rest + (out_speed * (i - t_contact) if i >= k else 0.0, 0.0)
        pos[i, 1] = (50.0, 250.0)
    return pos, rest


class CollisionTests(unittest.TestCase):
    def test_straight_hit_is_found(self):
        pos, rest = straight_hit()
        found = rc.find_collisions(pos, [0, 40])
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual((c["striker"], c["struck"], c["onset_frame"]), ("white", "red", 20))
        np.testing.assert_allclose(c["rest"], rest)
        np.testing.assert_allclose(c["u_in"], [1, 0], atol=1e-9)
        np.testing.assert_allclose(c["u_out"], [1, 0], atol=1e-9)
        self.assertAlmostEqual(c["contact_time"], 19.5)
        self.assertAlmostEqual(c["s_contact"], -30.0)

    def test_event_times_put_cause_first(self):
        pos, _ = straight_hit()
        pairs = rc.collision_pairs(pos, rc.find_collisions(pos, [0, 40]))
        p = rc.pair_truth(pos, next(p for p in pairs if p["d"] == 10))
        self.assertAlmostEqual(p["first_time"], 18.5)            # white is 10 px short of contact one frame earlier
        self.assertAlmostEqual(p["second_time"], 19.5 + 10 / 8)  # red has moved 10 px
        self.assertAlmostEqual(p["true_gap_frames"], 2.25)

    def test_draw_back_makes_the_cause_unusable(self):
        pos, _ = straight_hit()
        pos[20:, 0, 0] = pos[19, 0, 0] - 8.0 * np.arange(1, 21)   # white rolls back after the hit
        pairs = rc.collision_pairs(pos, rc.find_collisions(pos, [0, 40]))
        p = rc.pair_truth(pos, next(p for p in pairs if p["d"] == 10))
        self.assertEqual(p["first_reason"], "non_monotone")

    def test_moving_target_is_not_a_clean_collision(self):
        pos, _ = straight_hit()
        pos[:20, 2, 0] += np.arange(20) * 0.5      # red was creeping, not at rest
        self.assertEqual(rc.find_collisions(pos, [0, 40]), [])

    def test_collision_too_close_to_a_cut_is_skipped(self):
        pos, _ = straight_hit()
        self.assertEqual(rc.find_collisions(pos, [0, 25, 40]), [])


def two_rollers(n=60):
    """White rolls right at 7 px/frame from x=13, red rolls down at 5 px/frame from y=22; yellow rests."""
    pos = np.full((n, 3, 2), np.nan)
    t = np.arange(n, dtype=float)
    pos[:, 0] = np.column_stack([13 + 7 * t, np.full(n, 300.0)])
    pos[:, 2] = np.column_stack([np.full(n, 500.0), 22 + 5 * t])
    pos[:, 1] = (700.0, 500.0)
    return pos


class CrossingTests(unittest.TestCase):
    def test_grid_crossings_are_found_with_times(self):
        found = rc.find_crossings(two_rollers(), [0, 60])
        white_x = [e for e in found if e["label"].startswith("white x=")]
        e = next(e for e in white_x if e["label"] == "white x=120")
        self.assertAlmostEqual(e["time"], (120 - 13) / 7)
        self.assertFalse(any(e["label"].startswith("yellow") for e in found))   # a resting ball crosses nothing
        self.assertFalse(any(e["label"].startswith("white y=") for e in found))

    def test_recrossing_line_is_not_clean(self):
        pos = two_rollers()
        pos[20:, 0, 0] = pos[19, 0, 0] - 7 * np.arange(1, 41)       # white bounces back at frame 20 (x=146)
        found = rc.find_crossings(pos, [0, 60])
        self.assertFalse(any(e["label"] == "white x=120" for e in found))

    def test_pairs_have_two_balls_and_bounded_gaps(self):
        pos = two_rollers()
        pairs = [rc.pair_truth(pos, p) for p in rc.crossing_pairs(pos, rc.find_crossings(pos, [0, 60]))]
        self.assertTrue(pairs)
        for p in pairs:
            self.assertNotEqual(p["first"]["ball"], p["second"]["ball"])
            self.assertGreaterEqual(p["true_gap_frames"], rc.MIN_TRUE_GAP - 1e-9)
            self.assertLessEqual(p["true_gap_frames"], rc.MAX_TRUE_GAP + 1e-9)

    def test_progress_sign_follows_direction(self):
        spec = rc.line_spec("red", 1, 200.0, -1)        # red moving up across y=200
        pos = np.full((2, 3, 2), np.nan)
        pos[:, 2] = [(0, 210.0), (0, 195.0)]
        np.testing.assert_allclose(rc.progress(pos, spec), [-10.0, 5.0])


class PolygonTests(unittest.TestCase):
    def test_polygon_mask_covers_inside_and_grows(self):
        m = rc.polygon_mask([[10, 10], [90, 10], [90, 60], [10, 60]], 100, 80, grow=3)
        self.assertTrue(m[35, 50])
        self.assertTrue(m[8, 50])        # within the grown border
        self.assertFalse(m[2, 50])


if __name__ == "__main__":
    unittest.main()
