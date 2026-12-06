"""Check an ORIGINAL (not interpolated) clip before trusting interpolated event order.

Prints whether the recorded frames alone fix which object crossed the line first.
Works on the controlled red / blue two-lane scenes; real footage would need an
object tracker in place of the colour detector.

Example:
  python tools/check_order_trust.py original_30fps.mp4 --finish-x 320 --radius 18 --direction 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orderguard import decode_rgb, probe_video  # noqa: E402
from trust_guard import (certify_order, measure_center, progress_from_center,  # noqa: E402
                         smooth_motion_order)

VERDICTS = {
    "tier1": "TRUST: a recorded frame shows one object past the line and the other before it.",
    "tier2": "TRUST ONLY IF MOTION IS SMOOTH: recorded positions bound the order under a smooth-motion assumption.",
    "none": "DO NOT TRUST: the recorded frames allow either order; any order in an interpolated clip is generated.",
    "unmeasurable": "UNMEASURABLE: an object was not tracked in every recorded frame.",
}


def check(path: Path, finish_x: float, radius: float, direction: int) -> dict:
    started = time.perf_counter()
    info = probe_video(path)
    frames = decode_rgb(path, info)
    times = [i / info.fps for i in range(len(frames))]
    tracks = {}
    for color in ("red", "blue"):
        tracks[color] = [progress_from_center(measure_center(f, color, radius).x, finish_x, radius, direction)
                         for f in frames]
    tier1 = certify_order(tracks["red"], tracks["blue"])
    tier2 = smooth_motion_order(times, tracks["red"], tracks["blue"])
    if tier1.order == "unmeasurable":
        verdict = "unmeasurable"
    elif tier1.order != "not_certified":
        verdict = "tier1"
    elif tier2.order not in ("not_certified", "unmeasurable"):
        verdict = "tier2"
    else:
        verdict = "none"
    return {"video": str(path), "fps": info.fps, "frames": len(frames), "verdict": verdict,
            "message": VERDICTS[verdict], "tier1": tier1.to_dict(), "tier2": tier2.to_dict(),
            "seconds": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--finish-x", type=float, required=True)
    parser.add_argument("--radius", type=float, required=True)
    parser.add_argument("--direction", type=int, choices=(-1, 1), required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.video, args.finish_x, args.radius, args.direction), indent=2))


if __name__ == "__main__":
    main()
