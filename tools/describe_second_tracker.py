"""Post hoc look at the second scoring (written after its result was seen; changes no verdict).

The frozen run (tools/run_second_tracker.py) passed on the overhead replay and gave no verdict on the
carom video, because the outline tracker named no balls in two of its four shots and named them wrongly
in a third. This tool

  1. shows why: the frozen rule forms the three colour groups only from circles that stand free on the
     cloth, and in those shots the red ball lies against the cushion for the whole shot;
  2. reruns the outline tracker with that one rule relaxed (all accepted circles form the groups; this
     is the rule the tracker had on the development shot before the last change) and recomputes the
     evidence check for every stated order from the frozen records, without rerunning the tool;
  3. saves close-ups of what the two trackers see where they disagree most.

Nothing here replaces the frozen result. Writes trust-study/second-tracker/post_hoc.json and
post_hoc/*.png (the notes in 사후확인.md are written from that file).  Usage: python tools/describe_second_tracker.py
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_order_aware as oa  # noqa: E402
import run_real_carom as rc  # noqa: E402
import run_second_tracker as rs  # noqa: E402
import shape_tracker as st  # noqa: E402
from project_files import read_jsonl, require  # noqa: E402

OUT = rs.OUT
MARK = {"colour": (0, 255, 0), "outline": (255, 0, 255)}


def status(row: dict, outline: np.ndarray, tolerance: float) -> str:
    """The frozen evidence check, recomputed from a stored record (pair, first event, evidence frame)."""
    first = row["first"]
    second = next(e for e in row["pair"] if e != first)
    decision = {"first": "a", "a": dict(zip(("ball", "axis", "line", "direction"), first)), "b": dict(zip(("ball", "axis", "line", "direction"), second))}
    return rs.evidence_status(decision, row["evidence_dense_frame"], outline, tolerance)["evidence"]


def closeup(frame: np.ndarray, centre, positions: dict, half: int = 60, zoom: int = 5) -> Image.Image:
    """A magnified crop around `centre` with every tracker's ball positions marked and named."""
    x0, y0 = max(int(centre[0]) - half, 0), max(int(centre[1]) - half, 0)
    crop = frame[y0:y0 + 2 * half, x0:x0 + 2 * half]
    img = Image.fromarray(crop).resize((crop.shape[1] * zoom, crop.shape[0] * zoom), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for tracker, pos in positions.items():
        for ball, (x, y) in zip(rc.BALLS, pos):
            if np.isnan(x):
                continue
            X, Y = (x - x0 + 0.5) * zoom, (y - y0 + 0.5) * zoom
            d.line([(X - 12, Y), (X + 12, Y)], fill=MARK[tracker], width=2)
            d.line([(X, Y - 12), (X, Y + 12)], fill=MARK[tracker], width=2)
            d.text((X + 6, Y + (6 if tracker == "colour" else -18)), f"{tracker}: {ball}", fill=MARK[tracker])
    return img


def main() -> None:
    for dataset in rs.DATASETS:
        require(oa.SOURCES[dataset][2], f"The {dataset} video")
    (OUT / "post_hoc").mkdir(exist_ok=True)
    rows = read_jsonl(OUT / "records.jsonl")
    truth = {dataset: np.load(oa.SOURCES[dataset][0] / "truth_positions.npy") for dataset in rs.DATASETS}     # the colour tracker's dense track
    frozen_tracking = json.loads((OUT / "tracking.json").read_text(encoding="utf-8"))
    out = {"frozen_tracker": {d: {s0: {"colour_groups": s["colour_groups"], "found": s["found"], "frames": s["frames"]} for s0, s in v.items()}
                              for d, v in frozen_tracking.items()}}

    # 1. why the frozen tracker named no balls: how often each ball's circle stands free on the cloth
    free = {}
    for s0, lo, frames, area in rs.shots("carom"):
        colour = truth["carom"][lo:lo + len(frames)]
        n = Counter()
        for i in range(0, len(frames), 3):
            for c in st.circles(frames[i], area):
                near = [b for j, b in enumerate(rc.BALLS) if not np.isnan(colour[i, j, 0]) and np.hypot(c["x"] - colour[i, j, 0], c["y"] - colour[i, j, 1]) < 8]
                if near:
                    n[(near[0], c["ring"] >= st.FREE_RING)] += 1
        free[str(s0)] = {b: {"circles": n[(b, True)] + n[(b, False)], "standing_free": n[(b, True)]} for b in rc.BALLS}
    out["circles_standing_free_every_third_frame"] = free

    # 2. the same tracker with one rule relaxed: all accepted circles form the colour groups
    frozen_ring = st.FREE_RING
    st.FREE_RING = st.MIN_RING_CLOTH
    relaxed = {}
    try:
        for dataset in rs.DATASETS:
            colour = truth[dataset]
            pos = np.full(colour.shape, np.nan)
            info = {}
            for s0, lo, frames, area in rs.shots(dataset):
                p, shot = st.track_shot(frames, area)
                pos[lo:lo + len(frames)] = p
                shot["agreement"] = rs.compare(colour[lo:lo + len(frames)], p, shot["usual_radius"])
                info[str(s0)] = shot
                print(dataset, s0, shot["colour_groups"], shot["found"], "of", shot["frames"], flush=True)
            np.save(OUT / "post_hoc" / f"positions_{dataset}_relaxed.npy", pos)
            mine = [r for r in rows if r["dataset"] == dataset and r["tracker"] == "verified"]
            for r in mine:
                r["relaxed"] = status(r, pos, rs.TOLERANCE_RADII * (info[str(r["shot"])]["usual_radius"] or 0.0))
            pairs: dict[tuple, set] = {}
            for r in mine:
                pairs.setdefault((r["shot"], json.dumps(r["pair"])), set()).add(r["relaxed"])
            by_pair = Counter("contradicted" if "contradicted" in s else "confirmed" if "confirmed" in s else "undecided" for s in pairs.values())
            found = {b: sum(s["found"][b] for s in info.values()) / sum(s["frames"] for s in info.values()) for b in rc.BALLS}
            relaxed[dataset] = {
                "tracker": {s0: {k: s[k] for k in ("colour_groups", "usual_radius", "found", "frames", "blurred_taken")} for s0, s in info.items()},
                "found_share": found,
                "agreement": {s0: {b: {k: a[k] for k in ("both_found", "median_distance_px", "p95_distance_px", "mean_offset_px", "farther_than_one_radius", "on_another_ball")}
                                   for b, a in s["agreement"].items()} for s0, s in info.items()},
                "stated": len(mine), "evidence": {k: sum(r["relaxed"] == k for r in mine) for k in rs.EVIDENCE},
                "evidence_by_shot": {str(s): {k: sum(r["relaxed"] == k and r["shot"] == s for r in mine) for k in rs.EVIDENCE} for s in sorted({r["shot"] for r in mine})},
                "distinct_pairs": {"all": len(pairs), **{k: by_pair[k] for k in ("confirmed", "undecided", "contradicted")}},
                "decided_share": sum(r["relaxed"] in ("confirmed", "contradicted") for r in mine) / max(len(mine), 1),
                "changed_from_frozen": dict(Counter(f"{r['evidence']} -> {r['relaxed']}" for r in mine if r["evidence"] != r["relaxed"])),
                "contradicted": [{k: r[k] for k in ("shot", "stride", "phase", "pair", "first", "evidence_dense_frame")} for r in mine if r["relaxed"] == "contradicted"],
                "within_tolerance_pairs": dict(Counter(f"{r['shot']}: {r['pair']}" for r in mine if r["relaxed"] == "within_tolerance"))}
    finally:
        st.FREE_RING = frozen_ring
    out["relaxed_rule"] = relaxed

    # 3. close-ups: the frame of the frozen run's contradicted statements, and the white ball of the overhead replay
    bad = [r for r in rows if r["tracker"] == "verified" and r["evidence"] == "contradicted"]
    if bad:
        r = bad[0]
        frame_no = r["evidence_dense_frame"]
        s0, lo, frames, _ = next(s for s in rs.shots("carom") if s[0] == r["shot"])
        colour = truth["carom"][frame_no]
        frozen_pos = np.load(OUT / "positions_carom.npy")[frame_no]
        centre = np.nanmean(colour, axis=0)
        closeup(frames[frame_no - lo], centre, {"colour": colour, "outline": frozen_pos}, half=150, zoom=3).save(OUT / "post_hoc" / f"carom_{frame_no}_frozen_naming.png")
        out["frozen_contradicted"] = {"statements": len(bad), "distinct_pairs": len({(r["shot"], json.dumps(r["pair"])) for r in bad}), "example_frame": frame_no,
                                      "relaxed_status_of_those": dict(Counter(r["relaxed"] for r in bad))}
    _, _, frames, _ = next(rs.shots("external"))
    colour = truth["external"]
    outline = np.load(OUT / "positions_external.npy")
    i = int(np.flatnonzero(~np.isnan(colour[:, 0, 0]) & ~np.isnan(outline[:, 0, 0]))[len(frames) // 3])
    closeup(frames[i], colour[i, 0], {"colour": colour[i], "outline": outline[i]}, half=40, zoom=8).save(OUT / "post_hoc" / f"external_{i}_white_ball.png")
    out["external_white_ball_example_frame"] = i

    (OUT / "post_hoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({d: {k: v[k] for k in ("found_share", "stated", "evidence", "evidence_by_shot", "distinct_pairs", "decided_share", "changed_from_frozen")}
                      for d, v in relaxed.items()}, indent=1))
    print(json.dumps(out["circles_standing_free_every_third_frame"], indent=1))


if __name__ == "__main__":
    main()
