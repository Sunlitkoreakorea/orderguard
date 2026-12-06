"""Order-aware re-timing: a wrapper that makes a two-frame interpolator respect a speed change
that four recorded frames reveal.

RIFE draws a ball on the straight line between the two kept frames around it. This wrapper
looks at four kept frames (two before the interval, two after). If a ball's motion is explained
by constant velocity with ONE change inside the interval, the change time and place follow from
continuity, and the ball is redrawn on that two-segment path: RIFE's rendering of the ball is
removed from the straight line and the ball, cut from the nearer kept frame, is placed at the
position the path gives for that moment. Kept frames are never touched. Intervals whose four
frames do not fit the one-change picture are left exactly as RIFE drew them.

Evaluation uses the frozen run code of the carom and external studies with this method plugged
in (as run_model_extension.py does), so events, certification and the reading of the output are
unchanged, and every case can be paired with plain RIFE on the same kept frames. While the frozen
code runs, the ball positions it reads (in RIFE's frames and in the re-timed frames) are saved, so
the report needs no second run.

Stages: dev (pipeline check on the unused camera shot) -> carom | external -> report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_external_check as external  # noqa: E402
import run_model_extension as me  # noqa: E402
import run_real_carom as carom  # noqa: E402
import run_real_cradle as cradle  # noqa: E402

METHOD, BASE = "neural_rife_orderaware", "neural_rife_v46"
OUT = ROOT / "trust-study" / "order-aware"
TRACK = carom.track          # the frozen tracker under its own name (the stages wrap carom.track to save what it returns)
MIN_CHANGE_PX = 3.0          # velocity change (px per kept interval) below which no change is assumed
MIN_CHANGE_REL = 0.15        # ... and relative to the larger of the two speeds
SWITCH_TOLERANCE = 0.02      # the change may fall this fraction of an interval outside it
MAX_RESIDUAL_PX = 3.0        # the two-segment path may miss the next kept position by at most this
MAX_RESIDUAL_REL = 0.10      # ... or this fraction of the larger displacement
MIN_SHIFT_PX = 2.0           # act only if some new frame moves the ball at least this far off the straight line
BALL_SCALE = 1.3             # a ball's radius = this x the radius of its colour blob (the rim is not in the blob) ...
PASTE_MARGIN, ERASE_MARGIN = 3.0, 8.0    # ... + this many px when it is pasted / when its straight-line drawing is erased
BLUR_PER_SPEED, MAX_BLUR = 0.4, 16.0     # extra radius for motion blur, px per (px per frame)
FEATHER = 3.0                # soft edge of a pasted patch, px
DEFAULT_BLOB_RADIUS = 12.0
RECORDER: dict | None = None  # set by a stage: where to save positions, and which recording a set of kept frames is


# ---------------------------------------------------------------- the one-change path

def one_switch_path(pm: np.ndarray, p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict | None:
    """Two-segment path from p0 to p1: velocity a (from pm -> p0) until fraction s of the interval,
    then velocity b (from p1 -> p2). None if the four positions do not fit that picture."""
    a, b = p0 - pm, p2 - p1
    diff = a - b
    larger = max(float(np.hypot(*a)), float(np.hypot(*b)))
    if float(np.hypot(*diff)) < max(MIN_CHANGE_PX, MIN_CHANGE_REL * larger):
        return None
    s = float(((p1 - p0 - b) @ diff) / (diff @ diff))
    if not -SWITCH_TOLERANCE <= s <= 1 + SWITCH_TOLERANCE:
        return None
    s = min(max(s, 0.0), 1.0)
    residual = p0 + a * s + b * (1 - s) - p1
    if float(np.hypot(*residual)) > max(MAX_RESIDUAL_PX, MAX_RESIDUAL_REL * larger):
        return None
    return {"s": s, "a": a, "b": b, "residual": residual}


def path_position(path: dict, p0: np.ndarray, u: float) -> np.ndarray:
    """Position at fraction u of the interval; the small misfit is spread so the path ends on p1."""
    s = path["s"]
    return p0 + path["a"] * min(u, s) + path["b"] * max(u - s, 0.0) - path["residual"] * u


def max_shift(path: dict, p0: np.ndarray, p1: np.ndarray, stride: int) -> float:
    return max(float(np.hypot(*(path_position(path, p0, m / stride) - (p0 + (p1 - p0) * m / stride))))
               for m in range(1, stride))


# ---------------------------------------------------------------- drawing

def blob_radii(inputs: np.ndarray, pos: np.ndarray, area: np.ndarray) -> list[float]:
    """Radius of each ball's colour blob (median over a few kept frames)."""
    h, w = inputs.shape[1:3]
    out = []
    for j, name in enumerate(carom.BALLS):
        sizes = []
        for i in range(0, len(inputs), max(1, len(inputs) // 8)):
            if np.isnan(pos[i, j]).any():
                continue
            lab, _ = ndimage.label(carom.ball_masks(inputs[i], area)[name])
            x, y = int(round(pos[i, j, 0])), int(round(pos[i, j, 1]))
            k = lab[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]
            if k:
                sizes.append(int((lab == k).sum()))
        out.append(math.sqrt(float(np.median(sizes)) / math.pi) if sizes else DEFAULT_BLOB_RADIUS)
    return out


def _window(shape: tuple, lo: np.ndarray, hi: np.ndarray, pad: float) -> tuple[slice, slice]:
    h, w = shape[:2]
    x0, y0 = int(math.floor(lo[0] - pad)), int(math.floor(lo[1] - pad))
    x1, y1 = int(math.ceil(hi[0] + pad)) + 1, int(math.ceil(hi[1] + pad)) + 1
    return slice(max(y0, 0), min(y1, h)), slice(max(x0, 0), min(x1, w))


def _segment_distance(X, Y, a: np.ndarray, b: np.ndarray):
    d = b - a
    t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0, 1)
    return np.hypot(X - (a[0] + t * d[0]), Y - (a[1] + t * d[1]))


def _diffuse(patch: np.ndarray, hole: np.ndarray, iterations: int = 80) -> None:
    """Fill `hole` from its surroundings by repeated local averaging (plain cloth has no detail to keep)."""
    if not hole.any():
        return
    img = patch.astype(np.float32)
    img[hole] = img[~hole].mean(axis=0) if (~hole).any() else img.reshape(-1, 3).mean(axis=0)
    for _ in range(iterations):
        img[hole] = ndimage.uniform_filter(img, size=(5, 5, 1))[hole]
    patch[...] = np.round(img).astype(np.uint8)


def clean_capsule(frame: np.ndarray, k0: np.ndarray, k1: np.ndarray, a: np.ndarray, b: np.ndarray, rho: float, u: float,
                  balls0: list[tuple[np.ndarray, float]], balls1: list[tuple[np.ndarray, float]]) -> None:
    """Remove whatever was drawn along the straight line a -> b (radius rho): every pixel there is
    taken from a kept frame in which no ball covers it; pixels covered in both are filled from around."""
    ys, xs = _window(frame.shape, np.minimum(a, b), np.maximum(a, b), rho + 6)
    Y, X = np.mgrid[ys, xs].astype(np.float32)
    inside = _segment_distance(X, Y, a, b) <= rho

    def covered(balls):
        c = np.zeros(inside.shape, bool)
        for centre, r in balls:
            c |= np.hypot(X - centre[0], Y - centre[1]) <= r
        return c
    c0, c1 = covered(balls0), covered(balls1)
    r0, r1 = k0[ys, xs].astype(np.float32), k1[ys, xs].astype(np.float32)
    fill = np.where((~c0 & ~c1)[..., None], (1 - u) * r0 + u * r1, np.where((~c0)[..., None], r0, r1))
    patch = frame[ys, xs]
    use = inside & ~(c0 & c1)
    patch[use] = np.round(fill[use]).astype(np.uint8)
    _diffuse(patch, inside & c0 & c1)


def paste_ball(frame: np.ndarray, src: np.ndarray, src_centre: np.ndarray, dst_centre: np.ndarray, rho: float,
               other_src: list[np.ndarray], other_dst: list[np.ndarray]) -> None:
    """Copy the disc of radius rho around src_centre in `src` to dst_centre in `frame` with a soft edge.
    Pixels that are nearer to another ball, in the source or at the destination, are left alone."""
    h, w = frame.shape[:2]
    r = int(math.ceil(rho))
    sx, sy = int(round(src_centre[0])), int(round(src_centre[1]))
    dx, dy = sx + int(round(dst_centre[0] - src_centre[0])), sy + int(round(dst_centre[1] - src_centre[1]))
    gy, gx = np.mgrid[-r:r + 1, -r:r + 1]
    ok = (sy + gy >= 0) & (sy + gy < h) & (sx + gx >= 0) & (sx + gx < w) & (dy + gy >= 0) & (dy + gy < h) & (dx + gx >= 0) & (dx + gx < w)
    dist = np.hypot(gx, gy)
    alpha = np.clip((rho - dist) / FEATHER, 0, 1) * ok
    for c in other_src:
        alpha[np.hypot(sx + gx - c[0], sy + gy - c[1]) < dist] = 0
    for c in other_dst:
        alpha[np.hypot(dx + gx - c[0], dy + gy - c[1]) < dist] = 0
    yy, xx = np.nonzero(alpha > 0)
    a = alpha[yy, xx][:, None]
    s = src[sy + gy[yy, xx], sx + gx[yy, xx]].astype(np.float32)
    d = frame[dy + gy[yy, xx], dx + gx[yy, xx]].astype(np.float32)
    frame[dy + gy[yy, xx], dx + gx[yy, xx]] = np.round(a * s + (1 - a) * d).astype(np.uint8)


def order_aware(inputs: np.ndarray, base: np.ndarray, stride: int, area: np.ndarray) -> tuple[np.ndarray, dict]:
    """`base` = the two-frame interpolator's frames for the kept frames `inputs`. Returns the re-timed
    frames and a log of what was changed."""
    n = len(inputs)
    pos = TRACK(inputs, area, step=stride)
    blob = blob_radii(inputs, pos, area)
    out = base.copy()
    log = {"stride": stride, "kept_frames": n, "intervals": n - 1, "active_intervals": 0, "retimed_ball_frames": 0,
           "blob_radius_px": [round(r, 1) for r in blob], "actions": []}
    balls = range(len(carom.BALLS))
    for k in range(1, n - 2):
        paths = {}
        for j in balls:
            pts = pos[k - 1:k + 3, j]
            if np.isnan(pts).any():
                continue
            path = one_switch_path(*pts)
            if path is not None:
                shift = max_shift(path, pts[1], pts[2], stride)
                if shift >= MIN_SHIFT_PX:
                    paths[j] = path
                    log["actions"].append({"interval": k, "ball": carom.BALLS[j], "s": round(path["s"], 3), "shift_px": round(shift, 2)})
        if not paths:
            continue
        log["active_intervals"] += 1
        k0, k1 = inputs[k], inputs[k + 1]
        seen = [j for j in balls if not np.isnan(pos[k:k + 2, j]).any()]
        size = {j: BALL_SCALE * blob[j] + min(MAX_BLUR, BLUR_PER_SPEED * float(np.hypot(*(pos[k + 1, j] - pos[k, j]))) / stride)
                for j in seen}
        rho = {j: size[j] + PASTE_MARGIN for j in seen}                # pasted disc: the ball itself, so its surroundings stay
        wide = {j: size[j] + ERASE_MARGIN for j in seen}               # erased band: also the blur the interpolator added
        balls0 = [(pos[k, j], wide[j]) for j in seen]
        balls1 = [(pos[k + 1, j], wide[j]) for j in seen]
        for m in range(1, stride):
            u = m / stride
            f = k * stride + m
            original, frame = base[f], out[f]
            straight = {j: pos[k, j] + (pos[k + 1, j] - pos[k, j]) * u for j in seen}
            place = {j: path_position(paths[j], pos[k, j], u) if j in paths else straight[j] for j in seen}
            for j in paths:
                clean_capsule(frame, k0, k1, pos[k, j], pos[k + 1, j], wide[j], u, balls0, balls1)
            for j in seen:
                elsewhere = [place[i] for i in seen if i != j]
                if j in paths:
                    kept = k if u <= paths[j]["s"] else k + 1          # the kept frame on the same side of the change
                    paste_ball(frame, inputs[kept], pos[kept, j], place[j], rho[j],
                               [pos[kept, i] for i in seen if i != j], elsewhere)
                    log["retimed_ball_frames"] += 1
                elif any(float(_segment_distance(straight[j][0], straight[j][1], pos[k, i], pos[k + 1, i])) < wide[i] + rho[j]
                         for i in paths):                              # its drawing was touched: put the interpolator's own back
                    paste_ball(frame, original, straight[j], straight[j], rho[j], [straight[i] for i in paths], elsewhere)
    return out, log


def own_area(inputs: np.ndarray) -> np.ndarray:
    """The table area as the wrapper itself finds it, from the kept frames alone."""
    h, w = inputs.shape[1:3]
    return carom.polygon_mask(carom.table_polygon(list(inputs[::max(1, len(inputs) // 25)])), w, h)


def fingerprint(inputs: np.ndarray, stride: int) -> str:
    digest = hashlib.sha1(f"{stride}:{len(inputs)}".encode())
    digest.update(inputs[0].tobytes())
    digest.update(inputs[-1].tobytes())
    return digest.hexdigest()


def order_aware_dense(inputs: np.ndarray, stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    base, seconds = cradle.neural_dense(BASE, inputs, stride, work, vendor)
    frames, log = order_aware(inputs, base, stride, own_area(inputs))
    if RECORDER is not None:
        rec = RECORDER["keys"][fingerprint(inputs, stride)]
        RECORDER["pending"] = {**log, "segment_start": rec["segment_start"], "phase": rec["phase"], "kept_first": int(rec["idx"][0]),
                               "input": TRACK(inputs, rec["area"], step=stride), "base": TRACK(base, rec["area"])}
    return frames, seconds


def recording_track(frames, area: np.ndarray, step: float = 1.0) -> np.ndarray:
    """The frozen tracker, unchanged. When it reads the re-timed frames of a recording, what it
    returns is also saved, next to its readings of the kept frames and of plain RIFE's frames."""
    pos = TRACK(frames, area, step)
    p = RECORDER["pending"] if RECORDER else None
    if p is not None and step == 1.0 and len(pos) == (p["kept_frames"] - 1) * p["stride"] + 1:
        folder = RECORDER["folder"]
        np.savez_compressed(folder / "positions" / f"{p['segment_start']}_s{p['stride']}_p{p['phase']}.npz",
                            input=p.pop("input"), base=p.pop("base"), output=pos)
        with (folder / "recordings.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(p) + "\n")
        RECORDER["pending"] = None
    return pos


def dense(method: str, inputs: np.ndarray, stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    if method == METHOD:
        return order_aware_dense(inputs, stride, work, vendor)
    return cradle.neural_dense(method, inputs, stride, work, vendor)


# ---------------------------------------------------------------- stages (frozen run code, this method plugged in)

SOURCES = {"carom": (ROOT / "trust-study/carom", "records.jsonl", ROOT / "trust-study/carom/source/carom_billiards.webm"),
           "external": (ROOT / "trust-study/external", "records_interp.jsonl", ROOT / "trust-study/external/source/replay_video.webm")}


def recordings_of(name: str):
    """Every recording of a dataset, built as the frozen run code builds it."""
    source, _, video = SOURCES[name]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    pairs = [p for p in truth["pairs"] if p["usable"]]
    if name == "carom":
        _, _, w, h = carom.CROP
        for s0, lo, hi in carom.stretches(pairs):
            area = carom.polygon_mask(truth["table_polygons"][truth["cuts"].index(s0)], w, h)
            frames = carom.read_frames(video, lo, hi)
            for stride in carom.STRIDES:
                for phase in range(stride):
                    idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
                    yield {"segment_start": s0, "stride": stride, "phase": phase, "idx": idx, "inputs": frames[idx - lo], "area": area}
    else:
        _, _, w, h = external.CROP
        area = carom.polygon_mask(truth["table_polygon"], w, h)
        frames = external.read_segment(video)
        for stride, phase, idx in external.recordings(frames, pairs):
            yield {"segment_start": 0, "stride": stride, "phase": phase, "idx": idx, "inputs": frames[idx], "area": area}


def stage(name: str, args) -> None:
    global RECORDER
    source, _, video = SOURCES[name]
    folder = OUT / name
    (folder / "positions").mkdir(parents=True, exist_ok=True)
    if not (folder / "truth.json").exists():
        shutil.copy2(source / "truth.json", folder / "truth.json")
    keys = {fingerprint(r["inputs"], r["stride"]): {k: r[k] for k in ("segment_start", "phase", "idx", "area")}
            for r in recordings_of(name)}
    RECORDER = {"folder": folder, "keys": keys, "pending": None}
    ns = argparse.Namespace(video=video, output=folder, work=args.work, vendor=args.vendor.resolve(), methods=[METHOD])
    frozen = carom.NEURAL, carom.neural_dense, external.METHODS, external.neural_dense
    carom.track = recording_track
    try:
        if name == "carom":
            carom.NEURAL, carom.neural_dense = (*frozen[0], METHOD), dense
            carom.run(ns)
        else:
            external.METHODS, external.neural_dense = (METHOD,), dense
            external.interp_stage(ns)
    finally:
        carom.track = TRACK
        carom.NEURAL, carom.neural_dense, external.METHODS, external.neural_dense = frozen
        RECORDER = None


# ---------------------------------------------------------------- measures

def position_errors(rec: dict, base: np.ndarray, out: np.ndarray, truth_pos: np.ndarray):
    """For every ball in every frame of a recording: was it re-timed, is it a new frame with a known
    true position, and how far from the truth the tracker finds it in RIFE's and in the re-timed frames."""
    n = len(base)
    acted = np.zeros((n, len(carom.BALLS)), bool)
    for a in rec["actions"]:
        lo = a["interval"] * rec["stride"]
        acted[lo + 1:lo + rec["stride"], carom.BALLS.index(a["ball"])] = True
    true = truth_pos[rec["kept_first"] + np.arange(n)]
    valid = (np.arange(n) % rec["stride"] != 0)[:, None] & ~np.isnan(true[..., 0])
    return acted, valid, np.hypot(*np.moveaxis(base - true, -1, 0)), np.hypot(*np.moveaxis(out - true, -1, 0))


def error_summary(plain: np.ndarray, mine: np.ndarray) -> dict:
    both = ~np.isnan(plain) & ~np.isnan(mine)
    out = {"ball_frames": int(len(plain)), "lost_plain": int(np.isnan(plain).sum()), "lost_order_aware": int(np.isnan(mine).sum()),
           "both_tracked": int(both.sum())}
    if both.any():
        for label, e in (("plain", plain[both]), ("order_aware", mine[both])):
            out[f"median_px_{label}"] = round(float(np.median(e)), 3)
            out[f"mean_px_{label}"] = round(float(e.mean()), 3)
            out[f"p90_px_{label}"] = round(float(np.quantile(e, 0.9)), 3)
        out["share_order_aware_closer"] = round(float(np.mean(mine[both] < plain[both])), 4)
        out["share_plain_closer"] = round(float(np.mean(mine[both] > plain[both])), 4)
    return out


def acted_on(rec: dict, pair: dict) -> bool:
    """Was one of the pair's balls re-timed in an interval that overlaps the pair's window?"""
    w0, w1 = pair["window"]
    names = {pair["first"]["ball"], pair["second"]["ball"]}
    for a in rec["actions"]:
        t0 = rec["kept_first"] + a["interval"] * rec["stride"]
        if a["ball"] in names and t0 < w1 and t0 + rec["stride"] > w0:
            return True
    return False


# ---------------------------------------------------------------- dev: pipeline check on the unused camera shot

def _crop(frame: np.ndarray, centre: np.ndarray, half: int) -> np.ndarray:
    h, w = frame.shape[:2]
    x = int(min(max(centre[0] - half, 0), w - 2 * half))
    y = int(min(max(centre[1] - half, 0), h - 2 * half))
    return frame[y:y + 2 * half, x:x + 2 * half]


def triptych(truth_frames, base_frames, out_frames, centres, half: int = 100) -> Image.Image:
    """Rows = frames; columns = the real frame, RIFE's frame, the re-timed frame."""
    gap = np.full((2 * half, 6, 3), 255, np.uint8)
    rows = [np.hstack([_crop(t, c, half), gap, _crop(b, c, half), gap, _crop(o, c, half)])
            for t, b, o, c in zip(truth_frames, base_frames, out_frames, centres)]
    line = np.full((6, rows[0].shape[1], 3), 255, np.uint8)
    return Image.fromarray(np.vstack([x for r in rows for x in (r, line)][:-1]))


def dev(args) -> None:
    """Runs on the first camera shot of the carom video only (frames 0-250), which no study uses for its results."""
    source, _, video = SOURCES["carom"]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    lo, hi = truth["cuts"][0], truth["cuts"][1] - 1
    _, _, w, h = carom.CROP
    area = carom.polygon_mask(truth["table_polygons"][0], w, h)
    frames = carom.read_frames(video, lo, hi)
    pos_truth = np.load(source / "truth_positions.npy")
    shots = args.work / "dev_frames"
    shots.mkdir(parents=True, exist_ok=True)
    summary = {"frames": [lo, hi], "strides": {}}
    for stride in carom.STRIDES:
        idx = np.arange(lo, hi + 1, stride)
        inputs = frames[idx - lo]
        cache = args.work / f"dev_base_s{stride}.npy"                  # RIFE's frames, kept so a drawing change needs no new run
        if cache.exists():
            base = np.load(cache)
        else:
            base, _ = cradle.neural_dense(BASE, inputs, stride, args.work, args.vendor.resolve())
            np.save(cache, base)
            if stride == max(carom.STRIDES):
                again, _ = cradle.neural_dense(BASE, inputs, stride, args.work, args.vendor.resolve())
                repeat = int(np.abs(base.astype(int) - again.astype(int)).max())
                (args.work / "dev_rife_repeat.json").write_text(json.dumps(repeat), encoding="utf-8")
        out, log = order_aware(inputs, base, stride, own_area(inputs))
        rec = {**log, "kept_first": int(idx[0])}
        acted, valid, eb, eo = position_errors(rec, TRACK(base, area), TRACK(out, area), pos_truth)
        touched = {a["interval"] for a in log["actions"]}
        same = all(np.array_equal(out[f], base[f]) for f in range(len(base)) if f // stride not in touched or f % stride == 0)
        summary["strides"][stride] = {
            "kept_frames": log["kept_frames"], "blob_radius_px": log["blob_radius_px"], "active_intervals": log["active_intervals"],
            "retimed_ball_frames": log["retimed_ball_frames"], "actions": log["actions"],
            "anchor_max_pixel_difference": int(np.abs(out[::stride].astype(int) - inputs.astype(int)).max()),
            "frames_outside_active_intervals_identical": bool(same),
            "retimed_ball_frames_error": error_summary(eb[acted & valid], eo[acted & valid]),
            "other_ball_frames_error": error_summary(eb[~acted & valid], eo[~acted & valid])}
        for a in sorted(log["actions"], key=lambda a: -a["shift_px"])[:4]:
            k, j = a["interval"], carom.BALLS.index(a["ball"])
            fs = [k * stride + m for m in range(0, stride + 1)]
            centre = np.nanmean(pos_truth[idx[k]:idx[k + 1] + 1, j], axis=0)
            triptych([frames[idx[0] - lo + f] for f in fs], [base[f] for f in fs], [out[f] for f in fs],
                     [centre] * len(fs)).save(shots / f"dev_s{stride}_k{k}_{a['ball']}.png")
        print(stride, json.dumps({k: v for k, v in summary["strides"][stride].items() if k != "actions"}), flush=True)
    summary["rife_repeat_max_pixel_difference"] = json.loads((args.work / "dev_rife_repeat.json").read_text(encoding="utf-8"))
    (OUT / "dev_check.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- report

def rows_of(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def same_time(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-6)


def analyse(name: str) -> tuple[list[dict], dict, dict]:
    """One row per case with both methods' readings, the kept-frame tracking check for both, and
    whether the wrapper acted; plus the position errors and the recording totals."""
    source, records, _ = SOURCES[name]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    pairs = {p["pair_id"]: p for p in truth["pairs"]}
    pos_truth = np.load(source / "truth_positions.npy")
    plain = {(r["pair_id"], r["stride"], r["phase"]): r for r in rows_of(source / records) if r["method"] == BASE}
    mine = {(r["pair_id"], r["stride"], r["phase"]): r for r in rows_of(OUT / name / records) if r["method"] == METHOD}
    recs = {(r["segment_start"], r["stride"], r["phase"]): r for r in rows_of(OUT / name / "recordings.jsonl")}  # a rerun group keeps its last line
    positions, errors = {}, {"acted": ([], []), "other": ([], [])}
    for key, rec in sorted(recs.items()):
        with np.load(OUT / name / "positions" / f"{key[0]}_s{key[1]}_p{key[2]}.npz") as z:
            positions[key] = z["input"], z["base"], z["output"]
        acted, valid, eb, eo = position_errors(rec, positions[key][1], positions[key][2], pos_truth)
        for label, sel in (("acted", acted & valid), ("other", ~acted & valid)):
            errors[label][0].append(eb[sel])
            errors[label][1].append(eo[sel])
    cases = []
    for key, r in sorted(mine.items()):
        if key not in plain:
            continue
        q, pair = plain[key], pairs[r["pair_id"]]
        rk = (r.get("segment_start", 0), r["stride"], r["phase"])
        rec, (p_in, p_base, p_out) = recs[rk], positions[rk]
        idx = rec["kept_first"] + rec["stride"] * np.arange(rec["kept_frames"])
        again = carom.evaluate(pair, idx.astype(float), p_in, idx[0] + np.arange(len(p_base), dtype=float), p_base)
        checks = {"plain": me.kept_frame_agreement(p_base, pos_truth, idx, pair),
                  "order_aware": me.kept_frame_agreement(p_out, pos_truth, idx, pair)}
        case = {"pair_id": r["pair_id"], "stride": r["stride"], "phase": r["phase"], "segment_start": rk[0], "family": r["family"],
                "d": r["d"], "label": r["label"], "true_gap_frames": r["true_gap_frames"], "tier1": r["tier1"]["order"],
                "acted": acted_on(rec, pair), "true_times": [pair["first_time"], pair["second_time"]],
                "plain_reproduced": again["tier1"]["order"] == q["tier1"]["order"]
                and same_time(again["output"]["first_frame"], q["output"]["first_frame"])
                and same_time(again["output"]["second_frame"], q["output"]["second_frame"])}
        for label, row in (("plain", q), ("order_aware", r)):
            case[f"{label}_raw"] = row["output_correct"]
            case[f"{label}_check"] = checks[label]["reading"]
            case[label] = row["output_correct"] if checks[label]["reading"] == "consistent" else None
            case[f"{label}_times"] = [row["output"]["first_frame"], row["output"]["second_frame"]]
        cases.append(case)
    err = {label: error_summary(np.concatenate(e[0]) if e[0] else np.zeros(0), np.concatenate(e[1]) if e[1] else np.zeros(0))
           for label, e in errors.items()}
    rows = rows_of(OUT / name / records)
    totals = {"recordings": len(recs), "intervals": sum(r["intervals"] for r in recs.values()),
              "active_intervals": sum(r["active_intervals"] for r in recs.values()),
              "retimed_ball_frames": sum(r["retimed_ball_frames"] for r in recs.values()),
              "anchor_max_pixel_difference": max((r["anchor_max_pixel_difference"] for r in rows), default=None),
              "plain_rife_cases_reproduced": sum(c["plain_reproduced"] for c in cases), "cases": len(cases)}
    return cases, err, totals


def timing(cases: list[dict]) -> dict | None:
    """Event-time and gap errors (frames) where both methods' readings are usable."""
    rows = [c for c in cases if c["plain"] is not None and c["order_aware"] is not None]
    if not rows:
        return None
    out = {"cases": len(rows)}
    gaps = {}
    for label in ("plain", "order_aware"):
        t = np.array([c[f"{label}_times"] for c in rows], float)
        true = np.array([c["true_times"] for c in rows], float)
        gaps[label] = np.abs((t[:, 1] - t[:, 0]) - (true[:, 1] - true[:, 0]))
        out[f"event_time_error_mean_{label}"] = round(float(np.abs(t - true).mean()), 4)
        out[f"gap_error_mean_{label}"] = round(float(gaps[label].mean()), 4)
        out[f"gap_error_median_{label}"] = round(float(np.median(gaps[label])), 4)
    out["gap_error_smaller_with_order_aware"] = int((gaps["order_aware"] < gaps["plain"] - 1e-9).sum())
    out["gap_error_larger_with_order_aware"] = int((gaps["order_aware"] > gaps["plain"] + 1e-9).sum())
    return out


def block(cases: list[dict]) -> dict:
    cert = [c for c in cases if c["tier1"] == "cause_first"]
    unc = [c for c in cases if c["tier1"] in ("not_certified", "unmeasurable")]
    both = [c for c in unc if c["plain"] is not None and c["order_aware"] is not None]
    count = lambda rows, key, value: sum(c[key] is value for c in rows)  # noqa: E731
    fixed = [c for c in both if c["plain"] is False and c["order_aware"] is True]
    broken = [c for c in both if c["plain"] is True and c["order_aware"] is False]
    return {
        "cases": len(cases), "acted": sum(c["acted"] for c in cases),
        "reverse_certified": sum(c["tier1"] == "effect_first" for c in cases),
        "certified": len(cert),
        "certified_wrong_plain": count(cert, "plain", False),
        "certified_wrong_order_aware": count(cert, "order_aware", False),
        "certified_wrong_order_aware_before_tracking_check": count(cert, "order_aware_raw", False),
        "uncertified": len(unc),
        "plain": {"measured": len(unc) - count(unc, "plain", None), "wrong": count(unc, "plain", False),
                  "wrong_before_tracking_check": count(unc, "plain_raw", False)},
        "order_aware": {"measured": len(unc) - count(unc, "order_aware", None), "wrong": count(unc, "order_aware", False),
                        "wrong_before_tracking_check": count(unc, "order_aware_raw", False)},
        "paired_both_measured": len(both),
        "fixed": len(fixed), "broken": len(broken),
        "fixed_distinct_pairs": len({c["pair_id"] for c in fixed}), "broken_distinct_pairs": len({c["pair_id"] for c in broken}),
        "both_wrong": sum(c["plain"] is False and c["order_aware"] is False for c in both),
        "readable_only_plain": sum(c["plain"] is not None and c["order_aware"] is None for c in unc),
        "readable_only_order_aware": sum(c["plain"] is None and c["order_aware"] is not None for c in unc),
        "timing": timing(cases),
    }


def groups(cases: list[dict]) -> dict:
    out = {"all": block(cases), "acted": block([c for c in cases if c["acted"]]),
           "not acted": block([c for c in cases if not c["acted"]]),
           "collision": block([c for c in cases if c["family"] == "collision"]),
           "crossing": block([c for c in cases if c["family"] == "crossing"])}
    for s in carom.STRIDES:
        out[f"stride {s}"] = block([c for c in cases if c["stride"] == s])
    return out


def report(args) -> None:
    summary = {}
    for name in SOURCES:
        if not (OUT / name / "recordings.jsonl").exists():
            continue
        cases, err, totals = analyse(name)
        changed = [c for c in cases if c["tier1"] != "cause_first" and c["plain"] is not None and c["order_aware"] is not None
                   and c["plain"] != c["order_aware"]]
        summary[name] = {"totals": totals, "groups": groups(cases), "position_error_new_frames": err,
                         "changed_cases": [{k: c[k] for k in ("pair_id", "label", "family", "d", "stride", "phase", "segment_start",
                                                               "true_gap_frames", "acted", "plain", "order_aware")} for c in changed]}
        (OUT / name / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    c = summary.get("carom")
    if c:
        wrong = sum(summary[n]["groups"]["all"]["certified_wrong_order_aware"] for n in summary)
        acted = c["position_error_new_frames"]["acted"]
        summary["verdict"] = {
            "O1_fixed": c["groups"]["all"]["fixed"], "O1_broken": c["groups"]["all"]["broken"],
            "O1_pass": c["groups"]["all"]["fixed"] > c["groups"]["all"]["broken"],
            "O2_certified_wrong_order_aware": wrong, "O2_pass": wrong == 0,
            "O3_median_px_plain": acted.get("median_px_plain"), "O3_median_px_order_aware": acted.get("median_px_order_aware"),
            "O3_pass": "median_px_plain" in acted and acted["median_px_order_aware"] < acted["median_px_plain"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    titles = {"carom": "3쿠션 당구", "external": "외부 영상"}
    yes = lambda ok: "통과" if ok else "실패"  # noqa: E731
    md = ["# 순서 인식 재시간 보간 시제품: 일반 RIFE와 같은 사례에서 비교", "",
          "앞뒤 네 장의 남긴 프레임에서 공의 속도가 한 번 바뀐 시점을 추정하고, RIFE가 직선 위에 그린 공을 그 경로 위로 다시 그립니다. "
          "남긴 프레임, 사건, 인증, 출력 읽는 방법은 앞 실험과 같습니다. 두 방법 모두 남긴 프레임 추적 점검을 통과한 판독만 '측정됨'으로 셉니다.", ""]
    if "verdict" in summary:
        v = summary["verdict"]
        md += ["## 사전 판정", "",
               f"- O1 (당구, 미인증 사례의 짝 비교): 고친 사례 {v['O1_fixed']}개, 새로 틀린 사례 {v['O1_broken']}개 → {yes(v['O1_pass'])}",
               f"- O2 (인증 사례에서 순서 인식 출력의 오답 0, 당구와 외부 영상): {v['O2_certified_wrong_order_aware']}개 → {yes(v['O2_pass'])}",
               f"- O3 (당구, 다시 그린 공의 위치 오차 중앙값): RIFE {v['O3_median_px_plain']} px, 순서 인식 {v['O3_median_px_order_aware']} px → {yes(v['O3_pass'])}", ""]
    for name, title in titles.items():
        if name not in summary:
            continue
        t, e = summary[name]["totals"], summary[name]["position_error_new_frames"]
        md += [f"## {title}", "",
               f"녹화본 {t['recordings']}개, 구간 {t['intervals']}개 중 손댄 구간 {t['active_intervals']}개, 다시 그린 공 {t['retimed_ball_frames']}개(프레임 단위). "
               f"남긴 프레임 최대 픽셀 차 {t['anchor_max_pixel_difference']}. 다시 돌린 RIFE가 고정 기록과 같은 판독을 낸 사례 {t['plain_rife_cases_reproduced']} / {t['cases']}.", "",
               "| 묶음 | 사례 | 손댄 사례 | 미인증 | RIFE 오답 / 측정 | 순서 인식 오답 / 측정 | 둘 다 측정 | 고침 (사건 쌍) | 새로 틀림 (사건 쌍) | 둘 다 틀림 | 인증 사례 오답 (RIFE / 순서 인식) |",
               "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|"]
        for label, s in summary[name]["groups"].items():
            if s["cases"]:
                md.append(f"| {label} | {s['cases']} | {s['acted']} | {s['uncertified']} | {s['plain']['wrong']} / {s['plain']['measured']} | "
                          f"{s['order_aware']['wrong']} / {s['order_aware']['measured']} | {s['paired_both_measured']} | "
                          f"**{s['fixed']}** ({s['fixed_distinct_pairs']}) | **{s['broken']}** ({s['broken_distinct_pairs']}) | {s['both_wrong']} | "
                          f"{s['certified_wrong_plain']} / {s['certified_wrong_order_aware']} |")
        md += ["", "새 프레임에서 공 위치 오차 (추적한 위치와 실제 위치의 거리, px)", "",
               "| 묶음 | 공 프레임 | 둘 다 추적 | RIFE 중앙값 | 순서 인식 중앙값 | RIFE 평균 | 순서 인식 평균 | 순서 인식이 더 가까운 비율 | 놓침 (RIFE / 순서 인식) |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for label, word in (("acted", "다시 그린 공"), ("other", "그 밖의 공")):
            s = e[label]
            if s["both_tracked"]:
                md.append(f"| {word} | {s['ball_frames']} | {s['both_tracked']} | {s['median_px_plain']} | {s['median_px_order_aware']} | "
                          f"{s['mean_px_plain']} | {s['mean_px_order_aware']} | {s['share_order_aware_closer']:.1%} | {s['lost_plain']} / {s['lost_order_aware']} |")
        md += ["", "사건 시각과 간격의 오차 (프레임, 두 방법 모두 측정된 사례)", "",
               "| 묶음 | 사례 | 사건 시각 오차 평균 (RIFE / 순서 인식) | 간격 오차 평균 (RIFE / 순서 인식) | 간격 오차가 줄어든 사례 | 늘어난 사례 |", "|---|---:|---|---|---:|---:|"]
        for label, s in summary[name]["groups"].items():
            g = s["timing"]
            if g:
                md.append(f"| {label} | {g['cases']} | {g['event_time_error_mean_plain']} / {g['event_time_error_mean_order_aware']} | "
                          f"{g['gap_error_mean_plain']} / {g['gap_error_mean_order_aware']} | {g['gap_error_smaller_with_order_aware']} | "
                          f"{g['gap_error_larger_with_order_aware']} |")
        md.append("")
    md += ["## 해석 범위", "",
           "방법은 이 자료에서 한 궤적 수준 탐색(`trust-study/order-aware-probe`)을 본 뒤에 만들었습니다. 그림 그리는 부분의 설정은 시험에 쓰지 않는 첫 촬영 구간에서만 "
           "정했지만, 처음 보는 자료에서의 시험은 아닙니다. 공을 추적할 수 있는 장면에서만 동작하고, 공을 직선 경로에서 지우고 다시 붙이는 방식이라 그림자나 반사는 정확하지 않습니다. "
           "같은 녹화 장면이 간격과 시작 프레임만 바꿔 여러 번 들어가므로 사례 수는 독립 표본 수가 아닙니다."]
    (OUT / "결과.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary.get("verdict"), indent=1))
    for name in SOURCES:
        if name in summary:
            s = summary[name]["groups"]["all"]
            print(name, summary[name]["totals"], "| uncertified", s["uncertified"], "plain", s["plain"], "order-aware", s["order_aware"],
                  "fixed", s["fixed"], "broken", s["broken"], "certified wrong", s["certified_wrong_order_aware"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("dev", "carom", "external", "report"))
    ap.add_argument("--work", type=Path)
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report(args)
        return
    if args.work is None:
        ap.error("--work is required (keep it outside OneDrive)")
    if args.stage == "dev":
        dev(args)
        return
    freeze = OUT / f"run_freeze_{args.stage}.json"
    if not freeze.exists():
        freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": {
            p: cradle.sha256_file(ROOT / p) for p in ("tools/run_order_aware.py", "tools/run_real_carom.py",
                                                       "tools/run_external_check.py", "tools/run_real_cradle.py",
                                                       "tools/run_model_extension.py", "src/trust_guard.py")}}, indent=1), encoding="utf-8")
    stage(args.stage, args)


if __name__ == "__main__":
    main()
