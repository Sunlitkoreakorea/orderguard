"""OrderGuard check: which event orders does a recording itself establish?

The command a user would run. Input: the frames a camera recorded of a carom table (for example
a 7.5 fps clip). No denser video, no interpolation, no ground truth. Output: for every pair of
grid-line crossings by two different balls that happen close together, either

  order established   with the recorded frame that shows it: one ball is past its line there and
                      the other is not yet at its own, or
  not established     with the reason: a ball was not found in a recorded frame of the window,
                      no recorded frame separates the two crossings, or a track turned back.

The steps are the ones the studies tested separately: colour tracker, learned ball verifier
(threshold 0.9), no-gap rule (both balls found in every recorded frame of the window), and the
input-only check of src/trust_guard.py (margin 2 px). New here: the events are found from the
recorded frames alone, and everything runs as one command.

Usage: python tools/orderguard_check.py --video clip.webm --fps 7.5 --verifier model.pkl --out report_folder
         [--crop x,y,w,h] [--every k]   (--every keeps every k-th frame of the file, to try a lower rate)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_real_carom as rc  # noqa: E402
import run_verifier_study as vs  # noqa: E402
from trust_guard import certify_order  # noqa: E402

TAU = 0.9                    # verifier threshold, as in the verifier study
MAX_BRACKET = 2              # kept frames on either side of a crossing may be at most this many intervals apart
TRACKERS = ("colour", "verified")
REASONS = ("order_established", "ball_not_found", "no_separating_frame", "track_turned_back", "contradictory_frames")


# ---------------------------------------------------------------- tracking (recorded frames only)

def track(kept: np.ndarray, step: float, model) -> dict:
    """Ball positions in the recorded frames, by the colour tracker and by the verifier-backed tracker.
    `step` = recorded-frame interval in units of 1/30 s (it only scales how far a ball may travel)."""
    h, w = kept.shape[1:3]
    polygon = rc.table_polygon(list(kept[::max(1, len(kept) // 25)]))
    area = rc.polygon_mask(polygon, w, h)
    edge = vs.polygon_inside_distance(polygon, w, h)
    t0 = time.perf_counter()
    colour = rc.track(kept, area, step=step)
    t1 = time.perf_counter()
    per_frame = [vs.frame_candidates(f, area, edge, vs.ORIGINAL, 1.0) for f in kept]
    verified = vs.track_with_probs(per_frame, vs.predict(model, per_frame), TAU, step)
    t2 = time.perf_counter()
    return {"polygon": polygon, "colour": colour, "verified": verified,
            "seconds": {"colour": t1 - t0, "verified": t2 - t1}}


# ---------------------------------------------------------------- events from the recorded frames

def crossings(pos: np.ndarray, step: float, size: tuple[int, int]) -> list[dict]:
    """Every grid-line crossing that the recorded frames bracket: the ball is clear of the line
    (more than the margin) on one side in recorded frame i and on the other side in recorded frame k,
    with only in-margin frames between them. `size` = (width, height) of the picture."""
    out = []
    n = len(pos)
    for j, ball in enumerate(rc.BALLS):
        for axis, limit in enumerate(size):
            for line in range(rc.GRID, int(limit), rc.GRID):
                s = pos[:, j, axis] - line
                for i in range(n - 1):
                    if np.isnan(s[i]) or abs(s[i]) <= rc.MARGIN:
                        continue
                    k = i + 1
                    while k < n and k - i < MAX_BRACKET and not np.isnan(s[k]) and abs(s[k]) <= rc.MARGIN:
                        k += 1
                    if k >= n or np.isnan(s[k]) or abs(s[k]) <= rc.MARGIN or (s[k] > 0) == (s[i] > 0):
                        continue
                    if abs(s[k] - s[i]) / ((k - i) * step) < rc.MIN_CROSS_STEP:      # a slow drift is not a clean crossing
                        continue
                    out.append({"ball": ball, "axis": "xy"[axis], "line": line, "direction": 1 if s[k] > 0 else -1, "i": i, "k": k})
    return out


def progress(pos: np.ndarray, event: dict) -> np.ndarray:
    """Signed distance past the event's line (rises through 0 at the crossing), per recorded frame."""
    return event["direction"] * (pos[:, rc.BALLS.index(event["ball"]), "xy".index(event["axis"])] - event["line"])


def pairs(events: list[dict], step: float) -> list[tuple[dict, dict]]:
    """Crossings by two different balls whose brackets could lie within MAX_TRUE_GAP of each other."""
    out = []
    for a_index, a in enumerate(events):
        for b in events[a_index + 1:]:
            if a["ball"] == b["ball"]:
                continue
            apart = max(0, b["i"] - a["k"], a["i"] - b["k"]) * step     # the smallest gap the brackets allow, in 1/30 s
            if apart <= rc.MAX_TRUE_GAP:
                out.append((a, b))
    return out


def decide(a: dict, b: dict, pos: np.ndarray, step: float, no_gap: bool) -> dict:
    """The input-only check on the recorded frames around one pair of crossings."""
    centre = ((a["i"] + a["k"]) / 2 + (b["i"] + b["k"]) / 2) / 2
    half = rc.WINDOW / step
    idx = [i for i in range(len(pos)) if abs(i - centre) <= half]
    pa, pb = progress(pos[idx], a), progress(pos[idx], b)
    found = ~(np.isnan(pa) | np.isnan(pb))
    result = {"first": None, "evidence_frame": None, "window": [idx[0], idx[-1]]}
    if not found.all() and no_gap:
        return {**result, "decision": "ball_not_found"}
    if not found.any():
        return {**result, "decision": "ball_not_found"}
    fa, fb = [float(v) for v in pa[found]], [float(v) for v in pb[found]]
    check = certify_order(fa, fb, margin=rc.MARGIN)
    if check.order in ("red_first", "blue_first"):
        a_first = check.order == "red_first"
        kept_index = [i for i, ok in zip(idx, found) if ok]
        ahead, behind = (fa, fb) if a_first else (fb, fa)
        hit = next(i for i, x, y in zip(kept_index, ahead, behind) if x > rc.MARGIN and y < -rc.MARGIN)
        return {**result, "decision": "order_established", "first": "a" if a_first else "b", "evidence_frame": int(hit)}
    reason = {"nonmonotonic_input_track": "track_turned_back", "contradictory_frames": "contradictory_frames",
              "input_object_not_measured": "ball_not_found"}.get(check.reason, "no_separating_frame")
    return {**result, "decision": reason}


def check(kept: np.ndarray, step: float, model) -> dict:
    """The whole check on one recording. Returns positions, events and one decision per pair and tracker."""
    started = time.perf_counter()
    tracks = track(kept, step, model)
    size = (kept.shape[2], kept.shape[1])
    report = {"recorded_frames": int(len(kept)), "step": step, "polygon": tracks["polygon"], "seconds": dict(tracks["seconds"]), "trackers": {}}
    for name in TRACKERS:
        pos = tracks[name]
        events = crossings(pos, step, size)
        decisions = []
        for a, b in pairs(events, step):
            decisions.append({"a": a, "b": b, **decide(a, b, pos, step, no_gap=name == "verified")})
        report["trackers"][name] = {
            "balls_found_share": [round(float(np.mean(~np.isnan(pos[:, j, 0]))), 4) for j in range(len(rc.BALLS))],
            "crossings": len(events), "pairs": len(decisions),
            "counts": {r: sum(d["decision"] == r for d in decisions) for r in REASONS},
            "decisions": decisions, "positions": [[None if np.isnan(p).any() else [round(float(p[0]), 2), round(float(p[1]), 2)] for p in f] for f in pos]}
    report["seconds"]["total"] = time.perf_counter() - started
    return report


# ---------------------------------------------------------------- what the user gets

def label(event: dict) -> str:
    return f"{event['ball']} ball crosses {event['axis']} = {event['line']} ({'+' if event['direction'] > 0 else '-'})"


def evidence_image(frame: np.ndarray, decision: dict, positions: list, half: int = 150) -> Image.Image:
    """The recorded frame that separates the two crossings, with both lines and both balls marked."""
    img = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(img)
    centres = []
    for event, colour in ((decision["a"], (255, 140, 0)), (decision["b"], (190, 110, 255))):
        if event["axis"] == "x":
            d.line([(event["line"], 0), (event["line"], img.height)], fill=colour, width=2)
        else:
            d.line([(0, event["line"]), (img.width, event["line"])], fill=colour, width=2)
        x, y = positions[decision["evidence_frame"]][rc.BALLS.index(event["ball"])]
        d.ellipse((x - 20, y - 20, x + 20, y + 20), outline=colour, width=3)
        centres.append((x, y))
    cx, cy = np.mean(centres, axis=0)
    span = max(half, int(max(abs(centres[0][0] - centres[1][0]), abs(centres[0][1] - centres[1][1])) / 2) + 60)
    box = (int(max(0, cx - span)), int(max(0, cy - span * 0.6)), int(min(img.width, cx + span)), int(min(img.height, cy + span * 0.6)))
    return img.crop(box)


def data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def html_report(kept: np.ndarray, report: dict, path: Path, tracker: str = "verified", limit: int = 40) -> None:
    """One page: the established orders with their evidence frames, then the pairs left open and why."""
    t = report["trackers"][tracker]
    done = [d for d in t["decisions"] if d["decision"] == "order_established"]
    rows = []
    for d in done[:limit]:
        first, second = (d["a"], d["b"]) if d["first"] == "a" else (d["b"], d["a"])
        img = data_uri(evidence_image(kept[d["evidence_frame"]], d, t["positions"]))
        rows.append(f"<div class='card'><img src='{img}'><p><b>{label(first)}</b> before <b>{label(second)}</b><br>"
                    f"evidence: recorded frame {d['evidence_frame']} (the first ball is past its line, the second is not yet at its own)</p></div>")
    counts = "".join(f"<li>{k.replace('_', ' ')}: {v}</li>" for k, v in t["counts"].items())
    path.write_text(f"""<!doctype html><meta charset='utf-8'><title>OrderGuard check</title>
<style>body{{font-family:sans-serif;max-width:900px;margin:24px auto;padding:0 12px}}.card{{margin:14px 0;padding:10px;border:1px solid #ccc}}
img{{max-width:100%}}</style>
<h1>OrderGuard check</h1>
<p>{report['recorded_frames']} recorded frames, {t['crossings']} line crossings found, {t['pairs']} pairs of crossings by two balls.
Checked in {report['seconds']['total']:.1f} s. Orders are stated only where a recorded frame separates the two crossings
and both balls were found in every recorded frame around them.</p>
<ul>{counts}</ul>
<h2>Orders established by the recording ({len(done)}{', first ' + str(limit) + ' shown' if len(done) > limit else ''})</h2>
{''.join(rows) or '<p>None.</p>'}
<p>For every other pair the recording does not establish the order. An interpolated replay of those moments shows an estimate.</p>
""", encoding="utf-8")


def read_video(video: Path, crop: tuple[int, int, int, int] | None, every: int) -> np.ndarray:
    import subprocess
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            str(video)], capture_output=True, text=True, check=True).stdout.strip().split(",")
    x, y, w, h = crop or (0, 0, int(probe[0]), int(probe[1]))
    vf = f"select='not(mod(n\\,{every}))',crop={w}:{h}:{x}:{y}"
    return np.stack([f.copy() for f in rc.stream(video, vf, w, h)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--fps", type=float, required=True, help="frame rate of the frames that are checked (after --every)")
    ap.add_argument("--verifier", type=Path, required=True, help="trained ball verifier (.pkl from run_verifier_study.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crop", type=lambda s: tuple(int(v) for v in s.split(",")), help="x,y,w,h of the table in the picture")
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args()
    with args.verifier.open("rb") as f:
        model = pickle.load(f)
    kept = read_video(args.video, args.crop, args.every)
    report = check(kept, rc.FPS / args.fps, model)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    html_report(kept, report, args.out / "report.html")
    t = report["trackers"]["verified"]
    print(f"{report['recorded_frames']} frames, {t['pairs']} pairs, {t['counts']['order_established']} orders established, "
          f"{report['seconds']['total']:.1f} s -> {args.out / 'report.html'}")


if __name__ == "__main__":
    main()
