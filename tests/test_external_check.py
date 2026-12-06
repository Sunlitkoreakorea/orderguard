import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_external_check as ex  # noqa: E402


class ExternalTests(unittest.TestCase):
    def test_scaled_sizes_are_even(self):
        for s in (1.0, 2 / 3, 4 / 9, 1 / 3):
            w, h = ex.scaled_size(s)
            self.assertEqual((w % 2, h % 2), (0, 0))
        self.assertEqual(ex.scaled_size(1.0), (ex.CROP[2], ex.CROP[3]))

    def test_recordings_bracket_some_window(self):
        frames = np.zeros((40, 2, 2, 3), np.uint8)
        pairs = [{"window": [10, 30]}]
        recs = list(ex.recordings(frames, pairs))
        self.assertTrue(recs)
        for stride, phase, idx in recs:
            self.assertTrue(idx[0] <= 10 and idx[-1] >= 30)
            self.assertTrue(np.all(np.diff(idx) == stride))
            self.assertEqual(idx[0], phase)

    def test_window_outside_every_recording_gives_none(self):
        frames = np.zeros((20, 2, 2, 3), np.uint8)
        self.assertEqual(list(ex.recordings(frames, [{"window": [0, 25]}])), [])


if __name__ == "__main__":
    unittest.main()
