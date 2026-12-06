"""Real-footage check: slow-motion Newton's cradle (Wikimedia Commons, CC BY-SA 3.0).

The slow-motion clip is used as the dense truth. Sparse "recordings" are made by
keeping every 2nd / 4th / 8th frame, and RIFE / IFRNet (plus two simple
baselines) rebuild the dense frames. For each collision:

  cause  = the incoming outer ball's gap to its neighbour closes below d px
  effect = the outgoing outer ball's gap to its neighbour opens beyond d px

The true order is cause first (read from the dense truth). The same input-only
checks as the synthetic study (src/trust_guard.py) decide whether the sparse
recording alone fixes that order, and each rebuilt clip is read the same way.

Stages: fetch -> truth -> run -> (analysis in analyze_real_cradle.py).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

import numpy as np
from PIL import Image
from scipy.ndimage import sobel, uniform_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from run_neural_benchmark import MODELS, run_process  # noqa: E402
from trust_guard import certify_order, smooth_motion_order  # noqa: E402

SOURCE = {
    "title": "File:Newton’s cradle slo mo.webm",
    "page": "https://commons.wikimedia.org/wiki/File:Newton%E2%80%99s_cradle_slo_mo.webm",
    "url": "https://upload.wikimedia.org/wikipedia/commons/b/b6/Newton%E2%80%99s_cradle_slo_mo.webm",
    "author": "Nigos", "license": "CC BY-SA 3.0",
}
CROP = (192, 442, 896, 128)          # x, y, w, h in the 1280x720 source
ROWS = slice(53, 89)                 # rows of the crop that cross the balls, below the rail
SCORE_THRESHOLD = 25.0               # column contrast that counts as "ball / metal"
LEG_RANGES = ((160, 215), (236, 260), (570, 606), (650, 712))  # crop columns of the frame legs (read from frame 321)
MIN_RUN = 10                         # px; narrower runs are noise
GAP_CLIP = 60.0                      # px; larger gaps only mean 'far' (events use d <= 40)
SINGLE_BALL_MAX = 85                 # px; a run at most this wide (legs excluded) holds one ball
FIRST_SLOW_FRAME = 120               # before this the clip plays at normal speed (slow-motion ramp)
THRESHOLDS = (15, 25, 40)            # gap thresholds d in px
STRIDES = (2, 4, 8)
NEURAL = ("neural_rife_v46", "neural_ifrnet_gopro")
BASELINES = ("baseline_nearest", "baseline_blend")
MARGIN = 2.0                         # px; certification margin on the gap signal
WINDOW = 10                          # dense frames either side of a collision
USER_AGENT = {"User-Agent": "OrderGuardStudentResearch/1.0 (school research project)"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(SOURCE["url"], headers=USER_AGENT), timeout=300) as r:
            path.write_bytes(r.read())
    print(path, sha256_file(path))


def decode(video: Path) -> np.ndarray:
    x, y, w, h = CROP
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"crop={w}:{h}:{x}:{y}",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def column_score(frame: np.ndarray) -> np.ndarray:
    gray = frame[ROWS].astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    edges = np.abs(sobel(gray, axis=1)) + np.abs(sobel(gray, axis=0))
    return uniform_filter1d(edges.mean(axis=0), 5)


def static_columns(width: int) -> np.ndarray:
    on = np.zeros(width, bool)
    for a, b in LEG_RANGES:
        on[a:b] = True
    return on


def intervals(score: np.ndarray, static: np.ndarray) -> list[dict]:
    """Runs of 'on' columns. Frame-leg columns are switched off; a ball split by a leg
    is joined back into one run, and an edge that ends on a leg is marked hidden."""
    on = (score > SCORE_THRESHOLD) & ~static
    padded = np.concatenate(([False], on, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])          # exclusive

    def cross(i0, i1):  # sub-pixel threshold crossing between columns i0 and i1
        a, b = score[i0], score[i1]
        return i0 + (SCORE_THRESHOLD - a) / (b - a) * (i1 - i0) if b != a else (i0 + i1) / 2

    runs = []
    for s_, e in zip(starts, ends):
        left_hidden = s_ > 0 and static[s_ - 1]
        right_hidden = e < len(score) and static[e]
        left = float(s_) if left_hidden or s_ == 0 else cross(s_ - 1, s_)
        right = float(e) if right_hidden or e == len(score) else cross(e - 1, e)
        run = {"left": left, "right": right, "left_hidden": bool(left_hidden), "right_hidden": bool(right_hidden)}
        prev = runs[-1] if runs else None
        if prev and prev["right_hidden"] and left_hidden and static[int(prev["right"]):s_].all():
            prev.update(right=right, right_hidden=bool(right_hidden))   # same ball on both sides of a leg
        else:
            runs.append(run)
    for r in runs:
        a, b = int(np.floor(r["left"])), int(np.ceil(r["right"]))
        r["width"] = float((b - a) - static[a:b].sum())
    return [r for r in runs if r["width"] >= MIN_RUN]


def outer_gaps(score: np.ndarray, static: np.ndarray) -> tuple[float | None, float | None, int]:
    """(left gap, right gap, number of runs), each gap clipped at GAP_CLIP.

    A run no wider than one ball at either end is a separated outer ball; its gap is
    the free space to the next run inward. A wider end run means the outer ball
    touches its neighbour (gap 0). An inner edge hidden by a frame leg gives None.
    """
    runs = intervals(score, static)
    if not runs:
        return None, None, 0
    if len(runs) == 1:
        return 0.0, 0.0, 1
    def leg_at(column: int) -> tuple[int, int]:
        return next((a, b) for a, b in LEG_RANGES if a <= column < b)

    left = right = 0.0
    first, second = runs[0], runs[1]
    if first["width"] <= SINGLE_BALL_MAX:
        if second["left_hidden"]:
            left = None
        elif first["right_hidden"]:                 # inner edge behind a leg: only a lower bound is known
            _, b = leg_at(int(round(first["right"])))
            left = GAP_CLIP if second["left"] - b >= GAP_CLIP else None
        else:
            left = min(GAP_CLIP, second["left"] - first["right"])
    last, before = runs[-1], runs[-2]
    if last["width"] <= SINGLE_BALL_MAX:
        if before["right_hidden"]:
            right = None
        elif last["left_hidden"]:
            a, _ = leg_at(int(round(last["left"])) - 1)
            right = GAP_CLIP if a - before["right"] >= GAP_CLIP else None
        else:
            right = min(GAP_CLIP, last["left"] - before["right"])
    return left, right, len(runs)


def gap_series(frames: np.ndarray, static: np.ndarray) -> np.ndarray:
    out = np.full((len(frames), 2), np.nan)
    for i, f in enumerate(frames):
        left, right, _ = outer_gaps(column_score(f), static)
        out[i] = (np.nan if left is None else left, np.nan if right is None else right)
    return out


def find_collisions(gaps: np.ndarray) -> list[dict]:
    """Clean collisions in the dense truth: the incoming outer ball closes its gap from close
    range, the opposite outer ball was at rest and opens its gap within 3 frames."""
    found = []
    n = len(gaps)
    for k in range(FIRST_SLOW_FRAME + WINDOW, n - WINDOW):
        for incoming, outgoing, side in ((1, 0, "right_hits"), (0, 1, "left_hits")):
            gi, go = gaps[:, incoming], gaps[:, outgoing]
            if not (3 < gi[k - 1] <= 40 and gi[k] <= 1 and go[k] <= 1):
                continue
            if not (go[k + 3] > 10 and np.nanmax(go[k + 1:k + WINDOW]) > max(THRESHOLDS) + 5):
                continue
            before = go[k - WINDOW:k]
            if np.isnan(before).any() or before.max() > 3:      # outgoing ball must have been at rest
                continue
            found.append({"contact_frame": k, "side": side, "incoming": incoming, "outgoing": outgoing})
    return found


def crossing(times: np.ndarray, progress: np.ndarray, rising_from: float, max_missing: int = 2) -> tuple[float | None, str]:
    """First time progress goes from < 0 to >= 0 after `rising_from`, linear between measured
    frames; at most `max_missing` unmeasured frames may lie inside the crossing interval."""
    ok = np.flatnonzero(~np.isnan(progress) & (times >= rising_from))
    for i, j in zip(ok, ok[1:]):
        a, b = progress[i], progress[j]
        if a < 0 <= b:
            if j - i - 1 > max_missing:
                return None, "crossing_inside_missing_frames"
            later = progress[j:][~np.isnan(progress[j:])]
            if len(later) and later.min() < -3:   # falls back well behind the line: not a clean crossing
                return None, "non_monotone"
            return float(times[i] + (0 - a) / (b - a) * (times[j] - times[i])), "accepted"
    return None, "no_crossing"


def sanitize(incoming: np.ndarray, outgoing: np.ndarray, jump: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Near a collision the incoming gap can only shrink and the outgoing gap can only grow.
    A reading that breaks this by more than `jump` px is a missed detection (e.g. a fast,
    blurred ball behind a frame leg), so it becomes NaN instead of a false 'touching'."""
    inc, out = incoming.astype(float).copy(), outgoing.astype(float).copy()
    for i in range(len(inc)):
        later = inc[i + 1:]
        if not np.isnan(inc[i]) and later.size and np.any(~np.isnan(later)) and inc[i] < np.nanmax(later) - jump:
            inc[i] = np.nan
    for i in range(len(out)):
        earlier = out[:i]
        if not np.isnan(out[i]) and earlier.size and np.any(~np.isnan(earlier)) and out[i] < np.nanmax(earlier) - jump:
            out[i] = np.nan
    return inc, out


def event_progress(gaps: np.ndarray, collision: dict, d: float) -> tuple[np.ndarray, np.ndarray]:
    """cause progress = d - incoming gap (rises through 0 when the gap closes below d);
    effect progress = outgoing gap - d (rises through 0 when the gap opens beyond d)."""
    inc, out = sanitize(gaps[:, collision["incoming"]], gaps[:, collision["outgoing"]])
    return d - inc, out - d


def window_indices(contact: int) -> np.ndarray:
    return np.arange(contact - WINDOW, contact + WINDOW + 1)


def truth(args) -> None:
    frames = decode(args.video)
    static = static_columns(frames.shape[2])
    gaps = gap_series(frames, static)
    collisions = find_collisions(gaps)
    events = []
    for c in collisions:
        idx = window_indices(c["contact_frame"])
        for d in THRESHOLDS:
            cause, effect = event_progress(gaps[idx], c, d)
            t0 = float(idx[0])
            tc, rc = crossing(idx.astype(float), cause, t0)
            te, re_ = crossing(idx.astype(float), effect, t0)
            events.append({**c, "d": d, "cause_frame": tc, "effect_frame": te, "cause_reason": rc, "effect_reason": re_,
                           "true_gap_frames": None if tc is None or te is None else te - tc})
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "truth_gaps.npy", gaps)
    np.save(args.output / "static_columns.npy", static)
    (args.output / "truth.json").write_text(json.dumps({"source": SOURCE, "video_sha256": sha256_file(args.video),
                                                         "frames": len(frames), "crop": CROP, "collisions": collisions,
                                                         "events": events}, indent=1), encoding="utf-8")
    valid = [e for e in events if e["true_gap_frames"] is not None]
    print(f"frames {len(frames)}, collisions {len(collisions)}, events {len(events)}, timed {len(valid)}")
    if valid:
        g = np.array([e["true_gap_frames"] for e in valid])
        print("true gap (dense frames) quantiles", np.round(np.quantile(g, [0, .1, .5, .9, 1]), 2))


def neural_dense(model: str, inputs: np.ndarray, stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    spec = MODELS[model]
    package = vendor / spec["package"]
    source, raw = work / "in", work / "out"
    for d in (source, raw):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i, frame in enumerate(inputs, 1):
        Image.fromarray(frame).save(source / f"{i:08d}.png")
    count = len(inputs)
    # ncnn directory mode: t = i * count / requested; count*stride outputs give t = i / stride.
    seconds = run_process([str(package / spec["executable"]), "-i", str(source), "-o", str(raw),
                           "-n", str(count * stride), "-m", str(package / spec["model"]), "-j", "1:2:2"], package)
    paths = sorted(raw.glob("*.png"))
    if len(paths) != count * stride:
        raise RuntimeError(f"{model}: {len(paths)} frames, expected {count * stride}")
    keep = (count - 1) * stride + 1
    out = np.stack([np.array(Image.open(p).convert("RGB")) for p in paths[:keep]])
    shutil.rmtree(source), shutil.rmtree(raw)
    return out, seconds


def baseline_dense(mode: str, inputs: np.ndarray, stride: int) -> np.ndarray:
    out = []
    for i in range((len(inputs) - 1) * stride + 1):
        left, offset = divmod(i, stride)
        right = min(left + 1, len(inputs) - 1)
        if mode == "baseline_nearest":
            out.append(inputs[right if offset * 2 >= stride else left])
        else:
            w = offset / stride
            out.append(np.round(inputs[left] * (1 - w) + inputs[right] * w).astype(np.uint8))
    return np.stack(out)


def order_of(t_cause, t_effect) -> str:
    if t_cause is None or t_effect is None:
        return "unmeasurable"
    return "cause_first" if t_cause < t_effect else "effect_first" if t_effect < t_cause else "simultaneous"


def tier_order(check) -> str:
    # trust_guard calls the first sequence "red": here red = cause, blue = effect.
    return {"red_first": "cause_first", "blue_first": "effect_first"}.get(check.order, check.order)


def run(args) -> None:
    truth_data = json.loads((args.output / "truth.json").read_text(encoding="utf-8"))
    static = np.load(args.output / "static_columns.npy")
    frames = decode(args.video)
    events = [e for e in truth_data["events"] if e["true_gap_frames"] is not None]
    contacts = [e["contact_frame"] for e in events]
    pad = WINDOW + 2 * max(STRIDES)
    lo, hi = min(contacts) - pad, max(contacts) + pad      # only the stretch that holds clean collisions
    records_path = args.output / "records.jsonl"
    done = set()
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["method"], r["stride"], r["phase"]))
    methods = [m for m in (*NEURAL, *BASELINES) if m in args.methods]
    for stride in STRIDES:
        phases = range(stride) if args.all_phases else sorted({0, stride // 2})
        for phase in phases:
            start = lo + (phase - lo) % stride
            idx = np.arange(start, hi + 1, stride)
            inputs = frames[idx]
            input_gaps = gap_series(inputs, static)
            for method in methods:
                if (method, stride, phase) in done:
                    continue
                started = time.perf_counter()
                if method in NEURAL:
                    dense, infer = neural_dense(method, inputs, stride, args.work, args.vendor)
                else:
                    dense, infer = baseline_dense(method, inputs, stride), 0.0
                anchor_diff = int(np.abs(dense[::stride].astype(int) - inputs[:len(dense[::stride])].astype(int)).max())
                out_gaps = gap_series(dense, static)
                out_times = idx[0] + np.arange(len(dense), dtype=float)        # dense-frame clock
                in_times = idx.astype(float)
                rows = []
                for e in events:
                    w = window_indices(e["contact_frame"])
                    sel_in = (in_times >= w[0]) & (in_times <= w[-1])
                    cause_in, effect_in = event_progress(input_gaps[sel_in], e, e["d"])
                    t_in = in_times[sel_in]
                    keep = ~(np.isnan(cause_in) | np.isnan(effect_in))     # use only frames where both are measured
                    c_in, e_in, t_in = [float(v) for v in cause_in[keep]], [float(v) for v in effect_in[keep]], t_in[keep]
                    tier1 = certify_order(c_in, e_in, margin=MARGIN) if c_in else certify_order([None], [None])
                    tier2 = smooth_motion_order(list(t_in), c_in, e_in, MARGIN) if c_in else tier1
                    # straight line through the measured sparse frames (no bound): what a linear guess would show
                    lc, _ = crossing(np.asarray(t_in, float), np.asarray(c_in, float), w[0], max_missing=0)
                    le, _ = crossing(np.asarray(t_in, float), np.asarray(e_in, float), w[0], max_missing=0)
                    sel_out = (out_times >= w[0]) & (out_times <= w[-1])
                    cause_out, effect_out = event_progress(out_gaps[sel_out], e, e["d"])
                    t_out = out_times[sel_out]
                    tc, rc = crossing(t_out, cause_out, w[0])
                    te, re_ = crossing(t_out, effect_out, w[0])
                    shown = order_of(tc, te)
                    rows.append({
                        "method": method, "stride": stride, "phase": phase, "contact_frame": e["contact_frame"],
                        "side": e["side"], "d": e["d"], "true_gap_frames": e["true_gap_frames"],
                        "true_order": order_of(e["cause_frame"], e["effect_frame"]),
                        "gap_over_interval": e["true_gap_frames"] / stride,
                        "input_frames_in_window": int(sel_in.sum()), "input_frames_measured": int(keep.sum()),
                        "tier1": {"order": tier_order(tier1), "reason": tier1.reason},
                        "tier2": {"order": tier_order(tier2), "reason": tier2.reason,
                                  "gap_frames": None if tier2.gap_ms is None else tier2.gap_ms / 1000,
                                  "bound_frames": None if tier2.bound_ms is None else tier2.bound_ms / 1000},
                        "linear": {"order": order_of(lc, le), "gap_frames": None if lc is None or le is None else le - lc},
                        "output": {"order": shown, "cause_frame": tc, "effect_frame": te,
                                   "gap_frames": None if shown == "unmeasurable" else te - tc,
                                   "cause_reason": rc, "effect_reason": re_},
                        "output_correct": None if shown == "unmeasurable" else shown == "cause_first",
                        "anchor_max_pixel_difference": anchor_diff, "inference_seconds": infer,
                    })
                with records_path.open("a", encoding="utf-8") as handle:
                    for r in rows:
                        handle.write(json.dumps(r) + "\n")
                print(f"{method} stride={stride} phase={phase} events={len(rows)} "
                      f"seconds={time.perf_counter() - started:.0f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "truth", "run"))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "trust-study" / "real")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    parser.add_argument("--methods", nargs="+", default=[*NEURAL, *BASELINES])
    parser.add_argument("--all-phases", action="store_true")
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch(args.video)
    elif args.stage == "truth":
        truth(args)
    else:
        if args.work is None:
            parser.error("--work is required for run (keep it outside OneDrive)")
        freeze = args.output / "run_freeze.json"
        if not freeze.exists():
            freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                          "video_sha256": sha256_file(args.video),
                                          "source_hashes": {p: sha256_file(ROOT / p) for p in (
                                              "tools/run_real_cradle.py", "src/trust_guard.py")}}, indent=1),
                              encoding="utf-8")
        run(args)


if __name__ == "__main__":
    main()
