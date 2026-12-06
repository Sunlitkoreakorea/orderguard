"""Post hoc timing of the user-facing check as a whole (no verdict depends on it).

The end-to-end test reports tracking time per recorded frame. This measures what a user waits for:
from starting the command on a video file to the finished report page with its evidence images
(Python start-up, decoding, tracking, verifier, decisions, writing the page).

Each clip is one camera shot cut from a study video (the clips are made outside this tool with
ffmpeg and passed in). Every clip is checked at every 2nd, 4th and 6th frame, REPEATS times each.

Usage: python tools/time_orderguard_check.py --carom <shot clip> --overhead <shot clip> --work <temp folder>
Writes trust-study/tool-end-to-end/timing_post_hoc.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "trust-study" / "tool-end-to-end" / "timing_post_hoc.json"
REPEATS = 3
SOURCE_FPS = 30000 / 1001
CLIPS = {"carom": ("470,330,980,620", "trust-study/verifier/model_heldout_251.pkl"),
         "overhead": ("230,60,1530,956", "trust-study/external/verifier_first_video.pkl")}


def frames_of(video: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    return int(out.strip().strip(","))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carom", type=Path, required=True)
    ap.add_argument("--overhead", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for name, video in (("carom", args.carom), ("overhead", args.overhead)):
        crop, verifier = CLIPS[name]
        n = frames_of(video)
        for every in (2, 4, 6):
            seconds = []
            for r in range(REPEATS):
                out = args.work / f"{name}_{every}_{r}"
                started = time.perf_counter()
                subprocess.run([sys.executable, str(ROOT / "tools" / "orderguard_check.py"), "--video", str(video), "--fps", f"{SOURCE_FPS / every:.4f}",
                                "--every", str(every), "--crop", crop, "--verifier", str(ROOT / verifier), "--out", str(out)],
                               check=True, capture_output=True)
                seconds.append(time.perf_counter() - started)
            report = json.loads((out / "check.json").read_text(encoding="utf-8"))
            t = report["trackers"]["verified"]
            rows.append({"clip": name, "clip_frames": n, "clip_seconds": round(n / SOURCE_FPS, 2), "crop": crop, "every": every,
                         "recorded_fps": round(SOURCE_FPS / every, 2), "recorded_frames": report["recorded_frames"],
                         "wall_seconds": [round(s, 2) for s in seconds], "wall_seconds_median": round(sorted(seconds)[REPEATS // 2], 2),
                         "seconds_per_second_of_video": round(sorted(seconds)[REPEATS // 2] / (n / SOURCE_FPS), 3),
                         "inside_check_seconds": round(report["seconds"]["total"], 2),
                         "pairs": t["pairs"], "orders_established": t["counts"]["order_established"],
                         "report_bytes": (out / "report.html").stat().st_size})
            print(rows[-1], flush=True)
    OUT.write_text(json.dumps({"hardware": "Snapdragon X laptop (Adreno X1-85), CPU only for this tool", "repeats": REPEATS, "rows": rows}, indent=1),
                   encoding="utf-8")


if __name__ == "__main__":
    main()
