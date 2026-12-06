from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path


MODES = {
    "ffmpeg_dup": "minterpolate=fps=80:mi_mode=dup",
    "ffmpeg_blend": "minterpolate=fps=80:mi_mode=blend",
    "ffmpeg_mci_bilat": "minterpolate=fps=80:mi_mode=mci:mc_mode=obmc:me_mode=bilat",
    "ffmpeg_mci_bidir": "minterpolate=fps=80:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
}


def run_mode(scene_dir: Path, algorithm: str, filter_expression: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")
    output_dir = scene_dir / "outputs"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / f"{algorithm}.mp4"
    with tempfile.TemporaryDirectory(prefix="vista02-ffmpeg-") as temp_name:
        temp = Path(temp_name)
        first = scene_dir / "input" / "frame_0.png"
        second = scene_dir / "input" / "frame_1.png"
        shutil.copy2(first, temp / "frame_0.png")
        shutil.copy2(first, temp / "frame_1.png")
        shutil.copy2(second, temp / "frame_2.png")
        shutil.copy2(second, temp / "frame_3.png")
        command = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "2.5",
            "-i",
            str(temp / "frame_%d.png"),
            "-vf",
            f"{filter_expression},trim=start=0.4:end=0.8125,setpts=PTS-STARTPTS",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ]
        subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    manifest = json.loads(
        (args.benchmark / "manifest.json").read_text(encoding="utf-8")
    )
    scenes = manifest["scenes"]
    if args.limit is not None:
        scenes = scenes[: args.limit]
    completed = 0
    for scene in scenes:
        scene_dir = args.benchmark / scene["scene_id"]
        for algorithm, expression in MODES.items():
            run_mode(scene_dir, algorithm, expression)
            completed += 1
        print(f"completed_scene={scene['scene_id']} outputs={completed}", flush=True)
    print(f"completed_outputs={completed}")


if __name__ == "__main__":
    main()

