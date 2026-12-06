"""Real-footage check 2: ordinary-speed carom billiards (Wikimedia Commons, CC BY 3.0).

The 29.97 fps clip is the dense truth. Lower frame-rate "recordings" keep every
2nd / 4th / 6th frame (about 15 / 7.5 / 5 fps), and RIFE / IFRNet (plus two simple
baselines) rebuild the 30 fps frames. Every event is a ball centre crossing a line
that is fixed in the image, so the input-only checks of the synthetic study apply:

  collision pairs  cause  = the striking ball crosses a line d px before the place where it touched
                   effect = the struck ball (at rest before) has moved d px; truly always cause first
  crossing pairs   two different moving balls each cross a fixed grid line (every 40 px);
                   the true order is read from the 30 fps truth

Stages: truth -> run -> (analysis in analyze_real_carom.py).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from run_real_cradle import baseline_dense, crossing, neural_dense, order_of, sha256_file, tier_order  # noqa: E402
from trust_guard import certify_order, smooth_motion_order  # noqa: E402

SOURCE = {
    "title": "File:Carom billiards.webm",
    "page": "https://commons.wikimedia.org/wiki/File:Carom_billiards.webm",
    "url": "https://upload.wikimedia.org/wikipedia/commons/6/62/Carom_billiards.webm",
    "author": "billclub", "license": "CC BY 3.0",
}
FPS = 30000 / 1001
CROP = (470, 330, 980, 620)          # x, y, w, h in the 1920x1080 source: the table in every camera shot
BALLS = ("white", "yellow", "red")
CUT_DIFF = 25.0                      # mean grey-level change (0-255) between frames that marks a camera cut
MIN_AREA, MAX_AREA, TYPICAL_AREA = 120, 2500, 500   # px of one ball's colour blob
MAX_ASPECT, MIN_FILL = 3.0, 0.4      # blob shape limits (a motion-blurred ball is at most ~3x longer than wide)
MAX_JUMP = 90.0                      # px a ball may move per dense frame
RING = (6, 12)                       # px; band around a blob, outside the unmasked rim and shadow of the ball
MIN_CLOTH_SHARE = 0.5                # a ball blob must have blue cloth on at least half of that band ...
ROUND_CLOTH_SHARE = 0.2              # ... or, if clearly round (fill / aspect / area below), on a fifth of it
ROUND_FILL, ROUND_ASPECT, ROUND_AREA = 0.6, 2.0, 200   # (a ball just hit next to the cue tip and hand)
REST_FRAMES = 6                      # the struck ball must sit still this many frames before it moves
REST_SPREAD = 1.0                    # px; 'still' = every rest frame within this distance of the median
ONSET = 1.5                          # px from rest that counts as 'started to move'
THRESHOLDS = (10, 20, 40)            # collision event distances d in px
GRID = 40                            # px between the fixed crossing lines (crop coordinates)
MIN_CROSS_STEP = 2.0                 # px per frame across a line; slower drifts are not clean crossings
MIN_TRUE_GAP, MAX_TRUE_GAP = 0.5, 8.0  # dense frames between the two crossings of a crossing pair
STRIDES = (2, 4, 6)
NEURAL = ("neural_rife_v46", "neural_ifrnet_gopro")
BASELINES = ("baseline_nearest", "baseline_blend")
MARGIN = 2.0                         # px; certification margin (truth jitter: rolling 99% < 1 px, see PROTOCOL.md)
WINDOW = 12                          # dense frames either side of a pair's centre


# ---------------------------------------------------------------- decoding

def stream(video: Path, vf: str, w: int, h: int):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf, "-fps_mode", "passthrough",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def stream_crop(video: Path):
    x, y, w, h = CROP
    return stream(video, f"crop={w}:{h}:{x}:{y}", w, h)


def stream_range(video: Path, lo: int, hi: int):
    """Dense frames lo..hi (inclusive) of the table crop."""
    x, y, w, h = CROP
    return stream(video, f"trim=start_frame={lo}:end_frame={hi + 1},crop={w}:{h}:{x}:{y}", w, h)


def read_frames(video: Path, lo: int, hi: int) -> np.ndarray:
    frames = np.stack([f.copy() for f in stream_range(video, lo, hi)])
    if len(frames) != hi - lo + 1:
        raise RuntimeError(f"decoded {len(frames)} frames for {lo}..{hi}")
    return frames


def find_cuts(video: Path) -> list[int]:
    """First frame of every camera shot (frame 0 included) and the total frame count at the end."""
    prev, cuts, n = None, [0], 0
    for i, f in enumerate(stream(video, "scale=192:108", 192, 108)):
        g = f.astype(np.float32).mean(axis=2)
        if prev is not None and np.abs(g - prev).mean() > CUT_DIFF:
            cuts.append(i)
        prev, n = g, i + 1
    return cuts + [n]


# ---------------------------------------------------------------- ball tracking

def hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = img.astype(np.float32) / 255
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    s = np.where(mx > 0, d / (mx + 1e-9), 0)
    return h, s, mx


def ball_masks(frame: np.ndarray, area: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Pixel classes on the blue cloth: cream-white cue ball, orange-yellow cue ball, red object ball.
    Only pixels redder than blue (all three balls, never the cloth) inside `area` are classified."""
    r, b = frame[..., 0].astype(np.int16), frame[..., 2].astype(np.int16)
    cand = r > b + 20
    if area is not None:
        cand &= area
    ys, xs = np.nonzero(cand)
    h, s, v = hsv(frame[ys, xs])
    yellow = (h >= 15) & (h < 50) & (s > 0.55) & (v > 0.3)
    white = (h >= 45) & (h < 90) & (s > 0.12) & (s <= 0.62) & (v > 0.5) & ~yellow
    red = ((h >= 330) | (h < 12)) & (s > 0.45) & (v > 0.15)
    out = {}
    for name, sel in (("white", white), ("yellow", yellow), ("red", red)):
        m = np.zeros(frame.shape[:2], bool)
        m[ys[sel], xs[sel]] = True
        out[name] = m
    return out


def table_polygon(samples: list[np.ndarray]) -> list[list[float]]:
    """Convex hull of the largest blue (cloth) region in the median of sample frames."""
    med = np.median(np.stack(samples), axis=0).astype(np.uint8)
    h, s, v = hsv(med)
    blue = (h > 195) & (h < 235) & (s > 0.5) & (v > 0.3)
    lab, n = ndimage.label(blue)
    k = int(np.argmax(ndimage.sum(blue, lab, range(1, n + 1)))) + 1
    ys, xs = np.nonzero(lab == k)
    pts = np.column_stack([xs, ys]).astype(float)
    hull = ConvexHull(pts)
    return pts[hull.vertices].tolist()


def polygon_mask(polygon: list[list[float]], w: int, h: int, grow: int = 6) -> np.ndarray:
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in polygon], fill=1)
    return ndimage.binary_dilation(np.array(img, bool), iterations=grow)


def cloth_share(frame: np.ndarray, lab: np.ndarray, k: int, sl, other_balls: np.ndarray | None = None) -> float:
    """Share of blue-cloth pixels (or pixels of another ball it touches) in the RING band around
    blob k: a ball lies on the cloth, a player's sleeve or hand reaching over the table does not."""
    inner, outer = RING
    y0, y1 = max(0, sl[0].start - outer), min(lab.shape[0], sl[0].stop + outer)
    x0, x1 = max(0, sl[1].start - outer), min(lab.shape[1], sl[1].stop + outer)
    comp = lab[y0:y1, x0:x1] == k
    ring = ndimage.binary_dilation(comp, iterations=outer) & ~ndimage.binary_dilation(comp, iterations=inner)
    if not ring.any():
        return 0.0
    h, s, v = hsv(frame[y0:y1, x0:x1][ring])
    ok = (h > 195) & (h < 235) & (s > 0.4) & (v > 0.25)
    if other_balls is not None:
        ok |= other_balls[y0:y1, x0:x1][ring]
    return float(np.mean(ok))


def candidates(mask: np.ndarray, frame: np.ndarray | None = None,
               other_balls: np.ndarray | None = None) -> list[tuple[float, float, int, float, float]]:
    """(x, y, area, fill, aspect) of every ball-shaped blob (lying on the cloth when `frame` is given;
    `other_balls` = pixels of the other two ball colours, which may border a ball it touches)."""
    lab, _ = ndimage.label(mask)
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        comp = lab[sl] == k
        a = int(comp.sum())
        if not MIN_AREA <= a <= MAX_AREA:
            continue
        hh, ww = comp.shape
        aspect = max(hh, ww) / max(1, min(hh, ww))
        fill = a / (hh * ww)
        if aspect > MAX_ASPECT or fill < MIN_FILL:
            continue
        if frame is not None:
            share = cloth_share(frame, lab, k, sl, other_balls)
            round_ = fill >= ROUND_FILL and aspect <= ROUND_ASPECT and a >= ROUND_AREA
            if share < (ROUND_CLOTH_SHARE if round_ else MIN_CLOTH_SHARE):
                continue
        ys, xs = np.nonzero(comp)
        out.append((float(xs.mean() + sl[1].start), float(ys.mean() + sl[0].start), a, fill, aspect))
    return out


def pick(cands, prev, reach: float):
    """Most ball-like blob; with a previous position only blobs within `reach` count, nearer is better."""
    best = None
    for c in cands:
        score = -abs(math.log(c[2] / TYPICAL_AREA)) - 2 * abs(c[3] - 0.7) - 0.3 * (c[4] - 1)
        if prev is not None:
            dist = math.hypot(c[0] - prev[0], c[1] - prev[1])
            if dist > reach:
                continue
            score -= dist / 50
        if best is None or score > best[0]:
            best = (score, c)
    return None if best is None else best[1]


def track(frames, area: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Centres (n, 3, 2) of the white, yellow and red balls in crop coordinates (NaN = not found).
    `step` is the number of dense frames between consecutive frames (for sparse recordings)."""
    frames = list(frames)
    pos = np.full((len(frames), len(BALLS), 2), np.nan)
    prev, age = [None] * len(BALLS), [0] * len(BALLS)
    for i, f in enumerate(frames):
        m = ball_masks(f, area)
        for j, b in enumerate(BALLS):
            others = np.logical_or.reduce([m[o] for o in BALLS if o != b])
            c = pick(candidates(m[b], f, others), prev[j], MAX_JUMP * step * (age[j] + 1))
            if c is None:
                age[j] += 1
                continue
            pos[i, j], prev[j], age[j] = c[:2], c[:2], 0
    return pos


# ---------------------------------------------------------------- events

def progress(positions: np.ndarray, spec: dict) -> np.ndarray:
    """Signed distance (px) of a ball centre past a fixed line: (p - origin) . u - offset.
    Rises through 0 when the event happens; NaN where the ball was not found."""
    p = positions[:, BALLS.index(spec["ball"])]
    return (p - np.asarray(spec["origin"], float)) @ np.asarray(spec["u"], float) - spec["offset"]


def clean_crossing(times: np.ndarray, prog: np.ndarray, start: float, max_missing: int = 2) -> tuple[float | None, str]:
    """crossing() from run_real_cradle, plus: the first measured frame of the window must still be
    short of the line, so a ball that was already past it (and came back) is not a clean crossing."""
    times, prog = np.asarray(times, float), np.asarray(prog, float)
    ok = np.flatnonzero(~np.isnan(prog) & (times >= start))
    if len(ok) and prog[ok[0]] >= 0:
        return None, "starts_past_line"
    return crossing(times, prog, start, max_missing)


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.hypot(*v))
    return None if not np.isfinite(n) or n < 1e-6 else v / n


def find_collisions(pos: np.ndarray, cuts: list[int]) -> list[dict]:
    """Clean collisions in the dense truth: the struck ball sat still for REST_FRAMES frames,
    then started to move while the striking ball was the nearest ball and moving towards it."""
    found = []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        for b in range(len(BALLS)):
            k = s0 + REST_FRAMES + WINDOW
            while k < s1 - WINDOW - 3:
                rest_track = pos[k - REST_FRAMES:k, b]
                if np.isnan(rest_track).any():
                    k += 1
                    continue
                rest = np.median(rest_track, axis=0)
                if np.hypot(*(rest_track - rest).T).max() > REST_SPREAD:
                    k += 1
                    continue
                disp = np.hypot(*(pos[k:k + 4, b] - rest).T)
                if np.isnan(disp).any() or not (disp[0] > ONSET and np.all(np.diff(disp) > 2)):
                    k += 1
                    continue
                best = None
                for a in range(len(BALLS)):
                    if a == b or np.isnan(pos[k - 3:k, a]).any():
                        continue
                    dist = np.hypot(*(pos[k - 3:k, a] - rest).T)
                    speed = float(np.hypot(*(pos[k - 1, a] - pos[k - 2, a])))
                    if dist[-1] < 120 and np.all(np.diff(dist) < 0) and speed > 3:
                        if best is None or dist[-1] < best[1]:
                            best = (a, float(dist[-1]))
                if best is not None:
                    c = _describe(pos, best[0], b, k, rest, (s0, s1))
                    if c is not None:
                        found.append(c)
                    k += WINDOW            # one collision per onset of motion
                else:
                    k += 1
    return found


def _describe(pos, a, b, k, rest, segment) -> dict | None:
    u_in = _unit(pos[k - 1, a] - pos[k - 3, a])
    u_out = _unit(pos[k + 3, b] - rest)
    if u_in is None or u_out is None:
        return None
    s_b = (pos[k:k + 2, b] - rest) @ u_out
    t_contact = float(np.clip(k - s_b[0] / max(s_b[1] - s_b[0], 1e-6), k - 1, k))
    s_a1, s_a2 = (pos[k - 1, a] - rest) @ u_in, (pos[k - 2, a] - rest) @ u_in
    s_contact = float(s_a1 + (s_a1 - s_a2) * (t_contact - (k - 1)))
    return {"segment": [int(segment[0]), int(segment[1])], "striker": BALLS[a], "struck": BALLS[b],
            "onset_frame": int(k), "contact_time": t_contact, "rest": rest.tolist(),
            "u_in": u_in.tolist(), "u_out": u_out.tolist(), "s_contact": s_contact}


def collision_pairs(pos: np.ndarray, collisions: list[dict]) -> list[dict]:
    pairs = []
    for c in collisions:
        w0, w1 = c["onset_frame"] - WINDOW, c["onset_frame"] + WINDOW
        for d in THRESHOLDS:
            first = {"ball": c["striker"], "origin": c["rest"], "u": c["u_in"], "offset": c["s_contact"] - d}
            second = {"ball": c["struck"], "origin": c["rest"], "u": c["u_out"], "offset": float(d)}
            pairs.append({"family": "collision", "segment": c["segment"], "window": [w0, w1], "d": d,
                          "label": f"{c['striker']} hits {c['struck']} @{c['onset_frame']}",
                          "first": first, "second": second})
    return pairs


def line_spec(ball: str, axis: int, line: float, direction: int) -> dict:
    u = [0.0, 0.0]
    u[axis] = float(direction)
    return {"ball": ball, "origin": [0.0, 0.0], "u": u, "offset": float(direction * line)}


def find_crossings(pos: np.ndarray, cuts: list[int]) -> list[dict]:
    """Clean crossings of the fixed grid lines in the dense truth: the first crossing of that line
    inside a +-WINDOW frame window, with no fall-back behind it and no long gap in the track."""
    out = []
    for s0, s1 in zip(cuts[:-1], cuts[1:]):
        for j, ball in enumerate(BALLS):
            for axis in (0, 1):
                c = pos[s0:s1, j, axis]
                for k in range(len(c) - 1):
                    a, b = c[k], c[k + 1]
                    if np.isnan(a) or np.isnan(b) or abs(b - a) < MIN_CROSS_STEP:
                        continue
                    direction = 1 if b > a else -1
                    lo, hi = sorted((a, b))
                    for line in range(int(math.floor(lo / GRID)) * GRID, int(math.ceil(hi / GRID)) * GRID + 1, GRID):
                        if not (direction * (a - line) < 0 <= direction * (b - line)):
                            continue
                        t = s0 + k + (line - a) / (b - a)
                        w0, w1 = int(round(t)) - WINDOW, int(round(t)) + WINDOW
                        if w0 < s0 or w1 > s1 - 1:
                            continue
                        spec = line_spec(ball, axis, line, direction)
                        times = np.arange(w0, w1 + 1, dtype=float)
                        tc, reason = clean_crossing(times, progress(pos[w0:w1 + 1], spec), float(w0))
                        if reason == "accepted" and abs(tc - t) < 1e-6:
                            out.append({"segment": [int(s0), int(s1)], "spec": spec, "time": float(t),
                                        "label": f"{ball} {'xy'[axis]}={line}"})
    return out


def crossing_pairs(pos: np.ndarray, crossings: list[dict]) -> list[dict]:
    """Pairs of clean crossings by two different balls, 0.5-8 dense frames apart, both still the
    first clean crossing inside the pair's own window."""
    pairs = []
    ordered = sorted(crossings, key=lambda e: e["time"])
    for i, e1 in enumerate(ordered):
        for e2 in ordered[i + 1:]:
            gap = e2["time"] - e1["time"]
            if gap > MAX_TRUE_GAP:
                break
            if gap < MIN_TRUE_GAP or e1["spec"]["ball"] == e2["spec"]["ball"] or e1["segment"] != e2["segment"]:
                continue
            centre = int(round((e1["time"] + e2["time"]) / 2))
            w0, w1 = centre - WINDOW, centre + WINDOW
            s0, s1 = e1["segment"]
            if w0 < s0 or w1 > s1 - 1:
                continue
            times = np.arange(w0, w1 + 1, dtype=float)
            ok = True
            for e in (e1, e2):
                tc, reason = clean_crossing(times, progress(pos[w0:w1 + 1], e["spec"]), float(w0))
                ok &= reason == "accepted" and abs(tc - e["time"]) < 1e-6
            if ok:
                pairs.append({"family": "crossing", "segment": e1["segment"], "window": [w0, w1], "d": None,
                              "label": f"{e1['label']} vs {e2['label']}", "first": e1["spec"], "second": e2["spec"]})
    return pairs


def pair_truth(pos: np.ndarray, pair: dict) -> dict:
    w0, w1 = pair["window"]
    times = np.arange(w0, w1 + 1, dtype=float)
    t1, r1 = clean_crossing(times, progress(pos[w0:w1 + 1], pair["first"]), float(w0))
    t2, r2 = clean_crossing(times, progress(pos[w0:w1 + 1], pair["second"]), float(w0))
    gap = None if t1 is None or t2 is None else t2 - t1
    return {**pair, "first_time": t1, "second_time": t2, "first_reason": r1, "second_reason": r2,
            "true_gap_frames": gap}


# ---------------------------------------------------------------- stages

def truth(args) -> None:
    cuts = find_cuts(args.video)
    x, y, w, h = CROP
    seg_of = lambda i: next(s for s in range(len(cuts) - 1) if cuts[s] <= i < cuts[s + 1])  # noqa: E731
    samples: dict[int, list[np.ndarray]] = {}
    pos = np.full((cuts[-1], len(BALLS), 2), np.nan)
    for i, f in enumerate(stream_crop(args.video)):
        if i % 20 == 0:
            samples.setdefault(seg_of(i), []).append(f.copy())
    polygons = [table_polygon(samples[s]) for s in range(len(cuts) - 1)]
    for s, (s0, s1) in enumerate(zip(cuts[:-1], cuts[1:])):
        area = polygon_mask(polygons[s], w, h)
        seg_pos = track(stream_range(args.video, s0, s1 - 1), area)
        if len(seg_pos) != s1 - s0:
            raise RuntimeError(f"shot {s0}: tracked {len(seg_pos)} frames, expected {s1 - s0}")
        pos[s0:s1] = seg_pos
    collisions = find_collisions(pos, cuts)
    pairs = [pair_truth(pos, p) for p in collision_pairs(pos, collisions)]
    crossings = find_crossings(pos, cuts)
    pairs += [pair_truth(pos, p) for p in crossing_pairs(pos, crossings)]
    for i, p in enumerate(pairs):
        p["pair_id"] = i
        gap = p["true_gap_frames"]
        p["usable"] = gap is not None and gap > 0 and (p["family"] == "collision" or gap >= MIN_TRUE_GAP)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "truth_positions.npy", pos)
    (args.output / "truth.json").write_text(json.dumps({
        "source": SOURCE, "video_sha256": sha256_file(args.video), "fps": FPS, "crop": CROP, "cuts": cuts,
        "table_polygons": polygons, "collisions": collisions, "crossings": len(crossings), "pairs": pairs},
        indent=1), encoding="utf-8")
    print(f"frames {cuts[-1]}, shots {len(cuts) - 1}, collisions {len(collisions)}, clean crossings {len(crossings)}")
    for j, b in enumerate(BALLS):
        print(f"  {b}: found in {np.mean(~np.isnan(pos[:, j, 0])):.1%} of frames")
    for fam in ("collision", "crossing"):
        use = [p for p in pairs if p["family"] == fam and p["usable"]]
        g = np.array([p["true_gap_frames"] for p in use])
        print(f"  {fam} pairs: {sum(p['family'] == fam for p in pairs)}, usable {len(use)}",
              "true gap quantiles", np.round(np.quantile(g, [0, .1, .5, .9, 1]), 2) if len(g) else "-")


def stretches(pairs: list[dict]) -> list[tuple[int, int, int]]:
    """(segment index start, lo, hi): dense frames each camera shot needs (its pair windows +
    one input interval either side, inside the shot)."""
    out = {}
    pad = max(STRIDES)
    for p in pairs:
        s0, s1 = p["segment"]
        lo, hi = out.get(s0, (10 ** 9, -1))
        out[s0] = (min(lo, max(s0, p["window"][0] - pad)), max(hi, min(s1 - 1, p["window"][1] + pad)))
    return [(s0, lo, hi) for s0, (lo, hi) in sorted(out.items())]


def evaluate(pair: dict, in_times, input_pos, out_times, out_pos) -> dict:
    w0, w1 = pair["window"]
    sel_in = (in_times >= w0) & (in_times <= w1)
    first_in, second_in = progress(input_pos[sel_in], pair["first"]), progress(input_pos[sel_in], pair["second"])
    keep = ~(np.isnan(first_in) | np.isnan(second_in))
    f_in, s_in, t_in = [float(v) for v in first_in[keep]], [float(v) for v in second_in[keep]], in_times[sel_in][keep]
    tier1 = certify_order(f_in, s_in, margin=MARGIN) if f_in else certify_order([None], [None])
    tier2 = smooth_motion_order(list(t_in), f_in, s_in, MARGIN) if f_in else tier1
    lf, _ = clean_crossing(np.asarray(t_in, float), np.asarray(f_in, float), float(w0), max_missing=0)
    ls, _ = clean_crossing(np.asarray(t_in, float), np.asarray(s_in, float), float(w0), max_missing=0)
    sel_out = (out_times >= w0) & (out_times <= w1)
    t_out = out_times[sel_out]
    tf, rf = clean_crossing(t_out, progress(out_pos[sel_out], pair["first"]), float(w0))
    ts, rs = clean_crossing(t_out, progress(out_pos[sel_out], pair["second"]), float(w0))
    shown = order_of(tf, ts)            # 'cause_first' = the truly earlier event shown first
    return {
        "pair_id": pair["pair_id"], "family": pair["family"], "d": pair["d"], "label": pair["label"],
        "true_gap_frames": pair["true_gap_frames"],
        "input_frames_in_window": int(sel_in.sum()), "input_frames_measured": int(keep.sum()),
        "tier1": {"order": tier_order(tier1), "reason": tier1.reason},
        "tier2": {"order": tier_order(tier2), "reason": tier2.reason,
                  "gap_frames": None if tier2.gap_ms is None else tier2.gap_ms / 1000,
                  "bound_frames": None if tier2.bound_ms is None else tier2.bound_ms / 1000},
        "linear": {"order": order_of(lf, ls), "gap_frames": None if lf is None or ls is None else ls - lf},
        "output": {"order": shown, "first_frame": tf, "second_frame": ts,
                   "gap_frames": None if shown == "unmeasurable" else ts - tf, "first_reason": rf, "second_reason": rs},
        "output_correct": None if shown == "unmeasurable" else shown == "cause_first",
    }


def input_check(args) -> None:
    """Instrument check without any interpolation: certify every usable pair from the sparse input
    frames alone (as the run stage does) and compare with the truth. A certification of the wrong
    order here would be a measurement failure of the tracker, not of an interpolator."""
    truth_data = json.loads((args.output / "truth.json").read_text(encoding="utf-8"))
    pairs = [p for p in truth_data["pairs"] if p["usable"]]
    cuts = truth_data["cuts"]
    _, _, w, h = CROP
    counts = {}
    reverse = []
    for s0, lo, hi in stretches(pairs):
        area = polygon_mask(truth_data["table_polygons"][cuts.index(s0)], w, h)
        frames = read_frames(args.video, lo, hi)
        seg_pairs = [p for p in pairs if p["segment"][0] == s0]
        for stride in STRIDES:
            for phase in range(stride):
                idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
                input_pos = track(frames[idx - lo], area, step=stride)
                in_times = idx.astype(float)
                for p in seg_pairs:
                    if not (idx[0] <= p["window"][0] and idx[-1] >= p["window"][1]):
                        continue
                    r = evaluate(p, in_times, input_pos, in_times, input_pos)
                    key = f"{p['family']} stride {stride}"
                    c = counts.setdefault(key, {"cases": 0, "certified": 0, "reverse": 0, "not_certified": 0, "unmeasurable": 0,
                                                "tier2_only": 0, "tier2_reverse": 0})
                    c["cases"] += 1
                    o1, o2 = r["tier1"]["order"], r["tier2"]["order"]
                    c["certified"] += o1 == "cause_first"
                    c["reverse"] += o1 == "effect_first"
                    c["not_certified"] += o1 == "not_certified"
                    c["unmeasurable"] += o1 == "unmeasurable"
                    c["tier2_only"] += o1 != "cause_first" and o2 == "cause_first"
                    c["tier2_reverse"] += o2 == "effect_first"
                    if o1 == "effect_first" or o2 == "effect_first":
                        reverse.append({"pair_id": p["pair_id"], "label": p["label"], "stride": stride, "phase": phase,
                                        "tier1": r["tier1"], "tier2": r["tier2"]})
    (args.output / "input_check.json").write_text(json.dumps({"counts": counts, "reverse": reverse}, indent=1),
                                                  encoding="utf-8")
    for key, c in counts.items():
        print(key, c)
    print("reverse certifications:", len(reverse))


def run(args) -> None:
    truth_data = json.loads((args.output / "truth.json").read_text(encoding="utf-8"))
    pairs = [p for p in truth_data["pairs"] if p["usable"]]
    cuts = truth_data["cuts"]
    x, y, w, h = CROP
    records_path = args.output / "records.jsonl"
    done = set()
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["method"], r["stride"], r["phase"], r["segment_start"]))
    methods = [m for m in (*NEURAL, *BASELINES) if m in args.methods]
    for s0, lo, hi in stretches(pairs):
        seg = cuts.index(s0)
        area = polygon_mask(truth_data["table_polygons"][seg], w, h)
        seg_pairs = [p for p in pairs if p["segment"][0] == s0]
        frames = read_frames(args.video, lo, hi)
        for stride in STRIDES:
            for phase in range(stride):
                first = lo + (phase - lo) % stride
                idx = np.arange(first, hi + 1, stride)
                inputs = frames[idx - lo]
                input_pos = track(inputs, area, step=stride)
                in_times = idx.astype(float)
                todo = [p for p in seg_pairs if idx[0] <= p["window"][0] and idx[-1] >= p["window"][1]]
                for method in methods:
                    if (method, stride, phase, s0) in done:
                        continue
                    started = time.perf_counter()
                    if method in NEURAL:
                        dense, infer = neural_dense(method, inputs, stride, args.work, args.vendor)
                    else:
                        dense, infer = baseline_dense(method, inputs, stride), 0.0
                    anchor_diff = int(np.abs(dense[::stride].astype(int) - inputs.astype(int)).max())
                    out_pos = track(dense, area)
                    out_times = idx[0] + np.arange(len(dense), dtype=float)
                    with records_path.open("a", encoding="utf-8") as handle:
                        for p in todo:
                            r = evaluate(p, in_times, input_pos, out_times, out_pos)
                            r.update(method=method, stride=stride, phase=phase, segment_start=s0,
                                     gap_over_interval=p["true_gap_frames"] / stride,
                                     anchor_max_pixel_difference=anchor_diff, inference_seconds=infer)
                            handle.write(json.dumps(r) + "\n")
                    print(f"shot {s0} {method} stride={stride} phase={phase} pairs={len(todo)} "
                          f"skipped={len(seg_pairs) - len(todo)} seconds={time.perf_counter() - started:.0f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("truth", "inputs", "run"))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "trust-study" / "carom")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    parser.add_argument("--methods", nargs="+", default=[*NEURAL, *BASELINES])
    args = parser.parse_args()
    args.vendor = args.vendor.resolve()
    if args.stage == "truth":
        truth(args)
    elif args.stage == "inputs":
        input_check(args)
    else:
        if args.work is None:
            parser.error("--work is required for run (keep it outside OneDrive)")
        freeze = args.output / "run_freeze.json"
        if not freeze.exists():
            freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                          "video_sha256": sha256_file(args.video),
                                          "source_hashes": {p: sha256_file(ROOT / p) for p in (
                                              "tools/run_real_carom.py", "tools/run_real_cradle.py",
                                              "src/trust_guard.py")}}, indent=1), encoding="utf-8")
        run(args)


if __name__ == "__main__":
    main()
