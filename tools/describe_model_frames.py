"""Post hoc (not pre-registered): what do the models' in-between frames actually show?

The output order is read with a rule that bridges up to two frames in which a ball was not
found (straight line between the frames where it was found). If a model does not draw the
moving ball in its new frames at all, the order "shown" comes from that bridging and equals
the straight-line estimate by construction. This script rebuilds a sample of carom
recordings for RIFE, IFRNet and CAIN and reports, for the new (not kept) frames:

  - how often a ball that is really moving (more than 2 px per frame in the truth) is found
  - how far the found ball is from the true position
  - for the cases whose order could be read: whether both event times were read between two
    neighbouring output frames (the model drew the ball there) or across a bridged gap

Sample: camera shot 1485, kept-frame intervals 2 and 4, phase 0.
Writes trust-study/models/frames_post_hoc.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from project_files import require  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_model_extension as me  # noqa: E402
import run_real_carom as rc  # noqa: E402

METHODS = ("neural_rife_v46", "neural_ifrnet_gopro", "neural_cain")
SHOT, PHASE, STRIDES = 1485, 0, (2, 4)
MOVING = 2.0          # px per frame in the truth


def read_kind(times: np.ndarray, prog: np.ndarray, start: float) -> str | None:
    """'direct' if the accepted crossing lies between two neighbouring frames, 'bridged' if frames
    without the ball lie inside it, None if there is no accepted crossing."""
    t, reason = rc.clean_crossing(times, prog, start)
    if reason != "accepted":
        return None
    ok = np.flatnonzero(~np.isnan(prog) & (times >= start))
    for i, j in zip(ok, ok[1:]):
        if prog[i] < 0 <= prog[j]:
            return "direct" if j - i == 1 else "bridged"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    args = ap.parse_args()
    video = require(ROOT / "trust-study/carom/source/carom_billiards.webm", "The carom video")
    require(args.vendor, "The folder with the model binaries")
    truth = json.loads((ROOT / "trust-study/carom/truth.json").read_text(encoding="utf-8"))
    pos_truth = np.load(ROOT / "trust-study/carom/truth_positions.npy")
    pairs = [p for p in truth["pairs"] if p["usable"] and p["segment"][0] == SHOT]
    lo, hi = next((a, b) for s0, a, b in rc.stretches([p for p in truth["pairs"] if p["usable"]]) if s0 == SHOT)
    _, _, w, h = rc.CROP
    area = rc.polygon_mask(truth["table_polygons"][truth["cuts"].index(SHOT)], w, h)
    speed = np.full(pos_truth.shape[:2], np.nan)
    speed[1:] = np.hypot(*np.moveaxis(np.diff(pos_truth, axis=0), 2, 0))
    out = []
    for stride in STRIDES:
        idx = np.arange(lo + (PHASE - lo) % stride, hi + 1, stride)
        frames = rc.read_frames(video, idx[0], idx[-1])
        inputs = frames[idx - idx[0]]
        times = idx[0] + np.arange((len(idx) - 1) * stride + 1, dtype=float)
        new = (np.arange(len(times)) % stride) != 0
        for method in METHODS:
            dense, _ = me.dense(method, inputs, stride, args.work, args.vendor.resolve())
            pos = rc.track(dense, area)
            t_idx = times.astype(int)
            moving = np.nan_to_num(speed[t_idx]) > MOVING            # (frames, balls)
            sel = new[:, None] & moving & ~np.isnan(pos_truth[t_idx, :, 0])
            found = ~np.isnan(pos[..., 0])
            err = np.hypot(*np.moveaxis(pos - pos_truth[t_idx], 2, 0))
            kinds = {"direct": 0, "bridged": 0, "unreadable": 0}
            for p in pairs:
                w0, w1 = p["window"]
                if not (times[0] <= w0 and times[-1] >= w1):
                    continue
                s = (times >= w0) & (times <= w1)
                a = read_kind(times[s], rc.progress(pos[s], p["first"]), float(w0))
                b = read_kind(times[s], rc.progress(pos[s], p["second"]), float(w0))
                kinds["unreadable" if a is None or b is None else "direct" if a == b == "direct" else "bridged"] += 1
            row = {"method": method, "stride": stride, "new_frames_with_moving_ball": int(sel.sum()),
                   "moving_ball_found_share": float(found[sel].mean()) if sel.any() else None,
                   "found_ball_median_error_px": float(np.nanmedian(err[sel & found])) if (sel & found).any() else None,
                   "found_ball_p90_error_px": float(np.nanquantile(err[sel & found], 0.9)) if (sel & found).any() else None,
                   "cases": kinds}
            out.append(row)
            print(row, flush=True)
    (ROOT / "trust-study/models/frames_post_hoc.json").write_text(json.dumps(
        {"sample": {"shot": SHOT, "phase": PHASE, "strides": STRIDES, "moving_px_per_frame": MOVING}, "rows": out}, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
