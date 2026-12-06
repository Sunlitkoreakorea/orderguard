from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frame_quality import full_black_indices


class FrameQualityTests(unittest.TestCase):
    def test_rejects_black_generated_frames_without_rejecting_dark_background(self):
        dark = np.full((4, 5, 3), (7, 11, 20), dtype=np.uint8)
        black = np.zeros_like(dark)
        self.assertEqual(full_black_indices([dark, black, dark, black]), [1, 3])

    def test_dark_visible_pixel_is_not_full_black(self):
        frame = np.zeros((4, 5, 3), dtype=np.uint8)
        frame[0, 0, 0] = 1
        self.assertEqual(full_black_indices([frame]), [])


if __name__ == "__main__":
    unittest.main()
