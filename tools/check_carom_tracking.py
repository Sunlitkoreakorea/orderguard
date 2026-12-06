"""Post hoc (not pre-registered): was each wrong-order carom case read correctly?

For every case whose output order was wrong (neural methods) or that broke a tier-1
certification (any method), the interpolated stretch is rebuilt exactly as in the run
stage and the balls are tracked again. The kept frames of an output are pixel-identical
to the real frames, so there the output tracker must agree with the truth tracker. If it
does not (the tracker lost the ball and followed something else), the wrong order is a
measurement failure, not something the viewer would see. Writes post_hoc_tracking.json.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from project_files import read_jsonl, require  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_real_carom as rc  # noqa: E402
from run_real_cradle import baseline_dense, neural_dense  # noqa: E402

AGREE_PX = 3.0      # kept-frame disagreement above this = the output tracker lost the ball


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--input", type=Path, default=ROOT / "trust-study" / "carom")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    args = ap.parse_args()
    require(args.video, "The carom video")
    require(args.vendor, "The folder with the model binaries")
    truth = json.loads((args.input / "truth.json").read_text(encoding="utf-8"))
    pos_truth = np.load(args.input / "truth_positions.npy")
    pairs = {p["pair_id"]: p for p in truth["pairs"]}
    rows = read_jsonl(args.input / "records.jsonl")
    wanted = [r for r in rows if r["output_correct"] is False and
              (r["method"].startswith("neural") or r["tier1"]["order"] == "cause_first")]
    runs = defaultdict(list)
    for r in wanted:
        runs[(r["method"], r["stride"], r["phase"], r["segment_start"])].append(r)
    stretch = {s0: (lo, hi) for s0, lo, hi in rc.stretches([p for p in truth["pairs"] if p["usable"]])}
    _, _, w, h = rc.CROP
    out = []
    for (method, stride, phase, s0), cases in sorted(runs.items()):
        lo, hi = stretch[s0]
        area = rc.polygon_mask(truth["table_polygons"][truth["cuts"].index(s0)], w, h)
        idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
        frames = rc.read_frames(args.video, idx[0], idx[-1])
        inputs = frames[idx - idx[0]]
        if method.startswith("neural"):
            dense, _ = neural_dense(method, inputs, stride, args.work, args.vendor.resolve())
        else:
            dense = baseline_dense(method, inputs, stride)
        out_pos = rc.track(dense, area)
        for r in cases:
            p = pairs[r["pair_id"]]
            w0, w1 = p["window"]
            kept = [int(t) for t in idx if w0 <= t <= w1]
            worst = 0.0
            missing = 0
            for ball in {p["first"]["ball"], p["second"]["ball"]}:
                j = rc.BALLS.index(ball)
                for t in kept:
                    a, b = out_pos[t - idx[0], j], pos_truth[t, j]
                    if np.isnan(a).any() or np.isnan(b).any():
                        missing += int(np.isnan(a).any() and not np.isnan(b).any())
                        continue
                    worst = max(worst, float(np.hypot(*(a - b))))
            out.append({"method": method, "stride": stride, "phase": phase, "pair_id": r["pair_id"],
                        "label": r["label"], "family": r["family"], "tier1": r["tier1"]["order"],
                        "true_gap_frames": r["true_gap_frames"], "output_gap_frames": r["output"]["gap_frames"],
                        "kept_frames_in_window": len(kept), "kept_frame_max_disagreement_px": worst,
                        "kept_frames_ball_lost": missing,
                        "reading": "consistent" if worst <= AGREE_PX and missing == 0 else "tracker_lost_ball"})
        print(method, stride, phase, s0, len(cases), flush=True)
    (args.input / "post_hoc_tracking.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    summary = defaultdict(lambda: defaultdict(int))
    for o in out:
        summary[(o["method"], o["tier1"] == "cause_first")][o["reading"]] += 1
    for k, v in sorted(summary.items()):
        print(k, dict(v))


if __name__ == "__main__":
    main()
