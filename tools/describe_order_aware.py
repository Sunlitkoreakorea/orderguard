"""Post hoc description of the order-aware re-timing results (written after the results were seen;
not part of the protocol, changes no verdict).

The frozen report counts cases = (event pair, spacing, start frame). Many cases show the same
physical moment, so this tool groups the changed cases by moment: event pairs of one camera shot
whose true event times lie within MOMENT_FRAMES of each other. It also counts the certified cases
that could be read, and lists what happened in the cases that got worse or stayed wrong.

Reads trust-study/order-aware/<dataset>/cases.json; writes trust-study/order-aware/post_hoc.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "trust-study" / "order-aware"
MOMENT_FRAMES = 12          # the half-width of an event pair's window in the frozen studies


def moments(cases: list[dict]) -> list[dict]:
    """Cluster cases into physical moments: same camera shot, true times chained within MOMENT_FRAMES."""
    out = []
    for c in sorted(cases, key=lambda c: (c["segment_start"], min(c["true_times"]))):
        t = min(c["true_times"])
        if out and out[-1]["segment_start"] == c["segment_start"] and t - out[-1]["last"] <= MOMENT_FRAMES:
            out[-1]["last"] = max(out[-1]["last"], t)
        else:
            out.append({"segment_start": c["segment_start"], "first": t, "last": t, "cases": 0, "pairs": set(), "labels": set()})
        out[-1]["cases"] += 1
        out[-1]["pairs"].add(c["pair_id"])
        out[-1]["labels"].add(c["label"])
    return [{"segment_start": m["segment_start"], "frames": [round(m["first"], 1), round(m["last"], 1)], "cases": m["cases"],
             "pairs": sorted(m["pairs"]), "labels": sorted(m["labels"])} for m in out]


def brief(c: dict) -> dict:
    r = lambda v: None if v is None else round(v, 2)  # noqa: E731
    return {"pair_id": c["pair_id"], "label": c["label"], "stride": c["stride"], "phase": c["phase"], "acted": c["acted"],
            "true_times": [r(v) for v in c["true_times"]], "rife_times": [r(v) for v in c["plain_times"]],
            "order_aware_times": [r(v) for v in c["order_aware_times"]],
            "reading_unchanged": c["plain_times"] == c["order_aware_times"]}


def describe(name: str) -> dict:
    cases = json.loads((OUT / name / "cases.json").read_text(encoding="utf-8"))
    cert = [c for c in cases if c["tier1"] == "cause_first"]
    unc = [c for c in cases if c["tier1"] in ("not_certified", "unmeasurable")]
    both = [c for c in unc if c["plain"] is not None and c["order_aware"] is not None]
    fixed = [c for c in both if c["plain"] is False and c["order_aware"] is True]
    broken = [c for c in both if c["plain"] is True and c["order_aware"] is False]
    still = [c for c in both if c["plain"] is False and c["order_aware"] is False]
    new_wrong = [c for c in unc if c["plain"] is None and c["order_aware"] is False]
    return {
        "certified": {"cases": len(cert), "measured_rife": sum(c["plain"] is not None for c in cert),
                      "measured_order_aware": sum(c["order_aware"] is not None for c in cert),
                      "wrong_rife": sum(c["plain"] is False for c in cert), "wrong_order_aware": sum(c["order_aware"] is False for c in cert),
                      "wrong_order_aware_before_tracking_check": sum(c["order_aware_raw"] is False for c in cert)},
        "uncertified": {"cases": len(unc), "measured_rife": sum(c["plain"] is not None for c in unc),
                        "measured_order_aware": sum(c["order_aware"] is not None for c in unc),
                        "measured_only_order_aware": sum(c["plain"] is None and c["order_aware"] is not None for c in unc),
                        "measured_only_rife": sum(c["plain"] is not None and c["order_aware"] is None for c in unc),
                        "wrong_only_order_aware_measured": len(new_wrong)},
        "fixed": {"cases": len(fixed), "moments": moments(fixed)},
        "broken": {"cases": len(broken), "moments": moments(broken), "detail": [brief(c) for c in broken]},
        "both_wrong": {"cases": len(still), "moments": moments(still), "reading_unchanged": sum(c["plain_times"] == c["order_aware_times"] for c in still),
                       "detail": [brief(c) for c in still]},
        "wrong_where_rife_was_unreadable": [brief(c) for c in new_wrong],
    }


def speed_changes(name: str) -> dict:
    """The re-timed ball frames grouped by physical speed change: same camera shot and ball, estimated
    change times chained within CHANGE_FRAMES. For each, the median distance to the true position in
    RIFE's frames and in the re-timed frames (new frames where both were tracked)."""
    import numpy as np
    from scipy.stats import binomtest
    sys.path.insert(0, str(ROOT / "tools"))
    import run_order_aware as oa
    truth_pos = np.load(oa.SOURCES[name][0] / "truth_positions.npy")
    recs = {(r["segment_start"], r["stride"], r["phase"]): r for r in oa.rows_of(OUT / name / "recordings.jsonl")}
    rows = []
    for key, rec in recs.items():
        with np.load(OUT / name / "positions" / f"{key[0]}_s{key[1]}_p{key[2]}.npz") as z:
            base, out = z["base"], z["output"]
        for a in rec["actions"]:
            j = oa.carom.BALLS.index(a["ball"])
            f = a["interval"] * rec["stride"] + np.arange(1, rec["stride"])
            true = truth_pos[rec["kept_first"] + f, j]
            rows.append({"shot": rec["segment_start"], "ball": a["ball"], "t": rec["kept_first"] + (a["interval"] + a["s"]) * rec["stride"],
                         "rife": np.hypot(*(base[f, j] - true).T), "mine": np.hypot(*(out[f, j] - true).T)})
    groups = []
    for r in sorted(rows, key=lambda r: (r["shot"], r["ball"], r["t"])):
        if groups and (groups[-1]["shot"], groups[-1]["ball"]) == (r["shot"], r["ball"]) and r["t"] - groups[-1]["last"] <= CHANGE_FRAMES:
            groups[-1]["last"] = r["t"]
            groups[-1]["rows"].append(r)
        else:
            groups.append({"shot": r["shot"], "ball": r["ball"], "first": r["t"], "last": r["t"], "rows": [r]})
    out = []
    for g in groups:
        rife, mine = np.concatenate([r["rife"] for r in g["rows"]]), np.concatenate([r["mine"] for r in g["rows"]])
        both = ~np.isnan(rife) & ~np.isnan(mine)
        out.append({"shot": g["shot"], "ball": g["ball"], "frames": [round(g["first"], 1), round(g["last"], 1)], "intervals": len(g["rows"]),
                    "ball_frames": int(len(rife)), "lost_rife": int(np.isnan(rife).sum()), "lost_order_aware": int(np.isnan(mine).sum()),
                    "median_px_rife": round(float(np.median(rife[both])), 2) if both.any() else None,
                    "median_px_order_aware": round(float(np.median(mine[both])), 2) if both.any() else None})
    # the external video is a fixed ceiling camera (captions drawn over its cloth fool the measure); the split needs the carom video file
    camera = name == "carom" and oa.SOURCES[name][2].exists()
    if name == "carom" and not camera:
        print(f"note: {oa.SOURCES[name][2]} is not here, so the camera-shift fields are left out of this result", file=sys.stderr)
    if camera:
        camera_shifts(name, out)

    def tally(rows):
        scored = [g for g in rows if g["median_px_rife"] is not None]
        closer = sum(g["median_px_order_aware"] < g["median_px_rife"] for g in scored)
        farther = sum(g["median_px_order_aware"] > g["median_px_rife"] for g in scored)
        return {"speed_changes": len(rows), "with_both_tracked_frames": len(scored), "order_aware_closer": closer, "rife_closer": farther,
                "sign_test_p_two_sided": float(binomtest(closer, closer + farther, 0.5).pvalue) if closer + farther else None,
                "fewer_lost_frames_with_order_aware": sum(g["lost_order_aware"] < g["lost_rife"] for g in rows),
                "more_lost_frames_with_order_aware": sum(g["lost_order_aware"] > g["lost_rife"] for g in rows)}
    split = {"camera_still": tally([g for g in out if g["camera_shift_px"] < CAMERA_PX]),
             "camera_moving": tally([g for g in out if g["camera_shift_px"] >= CAMERA_PX])} if camera else {}
    return {**tally(out), **split, "list": out}


def global_shift(a, b) -> float:
    """Size (px) of the translation of the table between two frames: the shift that best overlays the
    blue-cloth areas (cross-correlation of the two cloth masks). The cloth is used, not the whole picture,
    because a first version on grey images took a changing on-screen caption for camera motion."""
    import numpy as np
    import run_order_aware as oa

    def cloth(frame):
        h, s, v = oa.carom.hsv(frame)
        m = ((h > 195) & (h < 235) & (s > 0.5) & (v > 0.3)).astype(np.float32)
        return m - m.mean()
    c = np.fft.ifft2(np.fft.fft2(cloth(a)) * np.conj(np.fft.fft2(cloth(b)))).real
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    h, w = c.shape
    return float(np.hypot(x if x < w / 2 else x - w, y if y < h / 2 else y - h))


def camera_shifts(name: str, groups: list[dict]) -> None:
    """Adds to every speed change how far the table moved in the picture from CAMERA_PAD frames before it
    to CAMERA_PAD frames after it (carom video). A camera that starts or stops panning changes every
    ball's image speed. Checked by eye on two stretches: a pan at frames 1291-1308, none at 544-560."""
    import numpy as np
    import run_order_aware as oa
    source, _, video = oa.SOURCES[name]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    for s0, lo, hi in oa.carom.stretches([p for p in truth["pairs"] if p["usable"]]):
        frames = oa.carom.read_frames(video, lo, hi)
        for g in groups:
            if g["shot"] == s0:
                a = int(np.clip(np.floor(g["frames"][0]) - CAMERA_PAD, lo, hi))
                b = int(np.clip(np.ceil(g["frames"][1]) + CAMERA_PAD, lo, hi))
                g["camera_shift_px"] = round(global_shift(frames[a - lo], frames[b - lo]), 1)


CHANGE_FRAMES = 4.0         # estimated change times of one physical speed change differ by less than this between recordings
CAMERA_PAD, CAMERA_PX = 6, 3.0   # the picture moving this many px over the frames around a speed change = the camera was moving


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    out = {name: describe(name) for name in ("carom", "external") if (OUT / name / "cases.json").exists()}
    for name in out:
        out[name]["position_error_by_speed_change"] = speed_changes(name)
    (OUT / "post_hoc.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, d in out.items():
        print(name, "certified", d["certified"], "| uncertified", d["uncertified"])
        print("  speed changes:", {k: v for k, v in d["position_error_by_speed_change"].items() if k != "list"})
        for key in ("fixed", "broken", "both_wrong"):
            print(f"  {key}: {d[key]['cases']} cases in {len(d[key]['moments'])} moments",
                  [(m["segment_start"], m["frames"], m["cases"], m["pairs"]) for m in d[key]["moments"]])
        for c in d["broken"]["detail"] + d["wrong_where_rife_was_unreadable"]:
            print("   ", c)


if __name__ == "__main__":
    main()
