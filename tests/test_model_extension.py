import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_model_extension as me  # noqa: E402


def fake_doubler(command, cwd):
    """Stands in for cain-ncnn-vulkan directory mode: 2N frames = each input, the average of it and
    the next input, and a copy of the last input as padding."""
    src, dst = Path(command[command.index("-i") + 1]), Path(command[command.index("-o") + 1])
    frames = [np.array(Image.open(p)).astype(np.float32) for p in sorted(src.glob("*.png"))]
    out = []
    for a, b in zip(frames, frames[1:] + [frames[-1]]):
        out += [a, (a + b) / 2]
    for i, f in enumerate(out, 1):
        Image.fromarray(np.round(f).astype(np.uint8)).save(dst / f"{i:08d}.png")
    return 0.5


class CainTests(unittest.TestCase):
    def setUp(self):
        self.real = me.run_process
        me.run_process = fake_doubler

    def tearDown(self):
        me.run_process = self.real

    def test_three_passes_give_stride_eight_and_keep_inputs(self):
        inputs = np.stack([np.full((4, 6, 3), 40 * i, np.uint8) for i in range(4)])     # values 0, 40, 80, 120
        with tempfile.TemporaryDirectory() as tmp:
            dense, seconds = me.cain_dense(inputs, 8, Path(tmp), Path(tmp))
        self.assertEqual(len(dense), 3 * 8 + 1)
        np.testing.assert_array_equal(dense[::8], inputs)
        self.assertEqual(dense[4, 0, 0, 0], 20)        # the middle of the first interval
        self.assertEqual(dense[1, 0, 0, 0], 5)         # an eighth of the way
        self.assertAlmostEqual(seconds, 1.5)

    def test_frames_are_padded_for_the_executable_and_cropped_back(self):
        seen = []

        def spy(command, cwd):
            src = Path(command[command.index("-i") + 1])
            seen.append(Image.open(sorted(src.glob("*.png"))[0]).size)
            return fake_doubler(command, cwd)
        me.run_process = spy
        inputs = np.stack([np.full((10, 70, 3), 100 + 20 * i, np.uint8) for i in range(3)])
        with tempfile.TemporaryDirectory() as tmp:
            dense, _ = me.cain_dense(inputs, 2, Path(tmp), Path(tmp))
        self.assertEqual(seen, [(128, 64)])                      # width 70 -> 128, height 10 -> 64
        self.assertEqual(dense.shape, (5, 10, 70, 3))
        np.testing.assert_array_equal(dense[::2], inputs)

    def test_black_output_frame_stops_the_run(self):
        def black_doubler(command, cwd):
            fake_doubler(command, cwd)
            dst = Path(command[command.index("-o") + 1])
            second = sorted(dst.glob("*.png"))[1]                # the first new frame
            Image.fromarray(np.zeros_like(np.array(Image.open(second)))).save(second)
            return 0.1
        me.run_process = black_doubler
        inputs = np.stack([np.full((8, 8, 3), 100 + 20 * i, np.uint8) for i in range(3)])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            me.cain_dense(inputs, 2, Path(tmp), Path(tmp))

    def test_non_power_of_two_is_refused(self):
        inputs = np.zeros((3, 2, 2, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            me.cain_dense(inputs, 6, Path(tmp), Path(tmp))


class SmallTests(unittest.TestCase):
    def test_pad_frames(self):
        frames = np.arange(2 * 620 * 980 * 3, dtype=np.uint8).reshape(2, 620, 980, 3)
        padded = me.pad_frames(frames)
        self.assertEqual(padded.shape, (2, 640, 1024, 3))
        np.testing.assert_array_equal(padded[:, :620, :980], frames)
        np.testing.assert_array_equal(padded[:, 639, 1023], frames[:, 619, 979])     # edge pixels repeated
        same = np.zeros((1, 128, 896, 3), np.uint8)
        self.assertEqual(me.pad_frames(same).shape, same.shape)

    def test_strides_for(self):
        self.assertEqual(me.strides_for("neural_cain", (2, 4, 6)), (2, 4))
        self.assertEqual(me.strides_for("neural_cain", (2, 4, 8)), (2, 4, 8))
        self.assertEqual(me.strides_for("neural_dain", (2, 4, 6)), (2, 4, 6))

    def test_kept_frame_agreement(self):
        pair = {"window": [10, 20], "first": {"ball": "white"}, "second": {"ball": "red"}}
        idx = np.arange(8, 25, 4)                                   # kept frames 8, 12, 16, 20, 24
        truth = np.zeros((30, 3, 2))
        out = np.zeros((17, 3, 2))                                  # dense output frames 8..24
        self.assertEqual(me.kept_frame_agreement(out, truth, idx, pair)["reading"], "consistent")
        out[4, 0] = (10.0, 0.0)                                     # white is 10 px off at kept frame 12
        r = me.kept_frame_agreement(out, truth, idx, pair)
        self.assertEqual((r["reading"], r["kept_frame_max_disagreement_px"]), ("tracker_lost_ball", 10.0))
        out[4, 0] = 0
        out[0, 2] = (50.0, 0.0)                                     # kept frame 8 is outside the window: ignored
        self.assertEqual(me.kept_frame_agreement(out, truth, idx, pair)["reading"], "consistent")
        out[8, 2] = np.nan                                          # red not found at kept frame 16
        self.assertEqual(me.kept_frame_agreement(out, truth, idx, pair)["kept_frames_ball_lost"], 1)

    def test_verdict_counts_only_genuine_certified_errors(self):
        stat = lambda cert, wrong: {"certified": cert, "certified_wrong": wrong, "anchor": 0}  # noqa: E731
        stats = {"cradle": {"neural_cain": {"2": stat(10, 0)}}, "carom": {"neural_cain": {"2": stat(20, 2)}}, "external": {}}
        lost = {"method": "neural_cain", "tier1": "cause_first", "reading": "tracker_lost_ball"}
        v = me.verdict(stats, [lost, lost])["neural_cain"]
        self.assertEqual((v["certified"], v["certified_wrong_raw"], v["certified_wrong_genuine"], v["M1_pass"]), (30, 2, 0, True))
        v = me.verdict(stats, [lost, {**lost, "reading": "consistent"}])["neural_cain"]
        self.assertEqual((v["certified_wrong_genuine"], v["M1_pass"]), (1, False))
        v = me.verdict(stats, [lost])["neural_cain"]                # one wrong case never checked
        self.assertEqual((v["certified_wrong_not_checked"], v["M1_pass"]), (1, False))

    def test_external_stats(self):
        row = lambda t1, ok, lin, out: {"tier1": {"order": t1}, "output_correct": ok, "linear": {"order": lin},  # noqa: E731
                                        "output": {"order": out}, "anchor_max_pixel_difference": 0}
        s = me.external_stats([row("cause_first", True, "cause_first", "cause_first"),
                               row("not_certified", False, "effect_first", "effect_first"),
                               row("unmeasurable", True, "unmeasurable", "cause_first"),
                               row("not_certified", None, "cause_first", "unmeasurable")])
        self.assertEqual((s["cases"], s["measured"], s["certified"], s["certified_wrong"]), (4, 3, 1, 0))
        self.assertEqual((s["uncertified"], s["uncertified_wrong"], s["linear_cases"], s["output_equals_linear"]), (2, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
