"""Two-frame baselines on precisely the same closed [0,1] time grid."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from run_neural_benchmark import encode_video, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    cache = {}
    for scene in manifest["scenes"]:
        directory = args.benchmark / scene["scene_id"]
        outputs = directory / "outputs"
        outputs.mkdir(exist_ok=True)
        first = Image.open(directory / "input" / "frame_0.png").convert("RGB")
        last = Image.open(directory / "input" / "frame_1.png").convert("RGB")
        for mode in ("baseline_nearest", "baseline_blend"):
            key = (mode, scene["input_frame_0_sha256"], scene["input_frame_1_sha256"])
            video = outputs / f"{mode}.mp4"
            if key in cache:
                shutil.copy2(cache[key], video)
                continue
            with tempfile.TemporaryDirectory(prefix="orderguard-baseline-") as tmp:
                frames = Path(tmp)
                for i in range(scene["frame_count"]):
                    t = i / (scene["frame_count"] - 1)
                    frame = (first if t < .5 else last) if mode == "baseline_nearest" else Image.blend(first, last, t)
                    frame.save(frames / f"{i + 1:08d}.png")
                encode_video(frames, video, int(scene["target_fps"]))
            cache[key] = video
        print(f"baselines={scene['scene_id']}", flush=True)
    records = [{"scene_id": s["scene_id"], "algorithm": mode,
                "sha256": sha256(args.benchmark / s["scene_id"] / "outputs" / f"{mode}.mp4")}
               for s in manifest["scenes"] for mode in ("baseline_nearest", "baseline_blend")]
    (args.benchmark / "baseline_run_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
