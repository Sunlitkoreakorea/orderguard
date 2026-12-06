import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_holdout_cain as hc  # noqa: E402


def fake_doubler(command, cwd):
    """Stands in for cain-ncnn-vulkan directory mode: each input, the average of it and the next
    input, and a copy of the last input as padding."""
    src, dst = Path(command[command.index("-i") + 1]), Path(command[command.index("-o") + 1])
    frames = [np.array(Image.open(p)).astype(np.float32) for p in sorted(src.glob("*.png"))]
    out = []
    for a, b in zip(frames, frames[1:] + [frames[-1]]):
        out += [a, (a + b) / 2]
    for i, f in enumerate(out, 1):
        Image.fromarray(np.round(f).astype(np.uint8)).save(dst / f"{i:08d}.png")
    return 0.5


class HoldoutCainTests(unittest.TestCase):
    def setUp(self):
        self.real = hc.me.run_process
        hc.me.run_process = fake_doubler

    def tearDown(self):
        hc.me.run_process = self.real

    def test_every_holdout_spacing_gives_a_full_clip_with_the_kept_frames_in_place(self):
        for stride in hc.ts.STRIDES:
            kept = list(range(0, hc.ts.FRAMES, stride))
            inputs = [np.full((8, 8, 3), 100 + i, np.uint8) for i in range(len(kept))]
            with tempfile.TemporaryDirectory() as tmp:
                frames, seconds = hc.cain_frames(hc.METHOD, inputs, stride, Path(tmp), Path(tmp))
            self.assertEqual(len(frames), hc.ts.FRAMES)
            np.testing.assert_array_equal(frames[::stride], np.stack(inputs))
            self.assertGreater(seconds, 0)

    def test_scene_records_use_the_frozen_kept_frames_and_only_cain(self):
        scene = hc.ts.scenes_for("holdout")[0]
        expected = hc.frozen_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            records = hc.scene_records(scene, expected, Path(tmp), Path(tmp))
            self.assertEqual([(r["method"], r["stride"]) for r in records], [(hc.METHOD, s) for s in hc.ts.STRIDES])
            self.assertTrue(all(r["anchor_max_pixel_difference"] == 0 for r in records))
            self.assertEqual(hc.ts.NEURAL, ("neural_rife_v46", "neural_ifrnet_gopro"))      # the frozen module is put back
            wrong = {key: (hashes, {**tier1, "order": "changed"}) for key, (hashes, tier1) in expected.items()}
            with self.assertRaises(RuntimeError):
                hc.scene_records(scene, wrong, Path(tmp), Path(tmp))

    def test_tables_reproduce_the_frozen_holdout_numbers(self):
        scenes = {s["seed"]: s for s in hc.ts.scenes_for("holdout")}
        rows = hc.prepared(hc.at.load(hc.HOLDOUT), scenes)
        rules, _ = hc.tables(rows, hc.EARLIER)
        got = {(t["method"], t["rule"]): (t["trusted_clips"], t["wrong_trusted"]) for t in rules}
        self.assertEqual(got[("neural_rife_v46", "input_tier1")], (156, 0))
        self.assertEqual(got[("neural_ifrnet_gopro", "input_tier1")], (155, 0))
        self.assertEqual(got[("neural_rife_v46", "always_trust")], (360, 4))
        rate = hc.by_rate([r for r in rows if r["method"] == "neural_rife_v46"])
        self.assertEqual(rate["30 fps"]["no_separating_frame_reversed"], 4)
        self.assertEqual(sum(v["separating_frame"] for v in rate.values()), 156)
        self.assertEqual(hc.at.METHODS[0], "neural_rife_v46")                                # put back after the tables


if __name__ == "__main__":
    unittest.main()
