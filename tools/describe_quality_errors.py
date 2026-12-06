"""Post hoc (not pre-registered): why did the input-only check certify the wrong order on
poorer video? Each wrong tier-1 certification in trust-study/quality/records.jsonl is sorted
into one cause by looking at the kept frame(s) that made the wrong certification:

  tracking error   the measured progress of an event is more than 10 px away from what the
                   true positions give for that frame: the tracker read the wrong object
  exposure         the measurement agrees with the true positions (within 10 px), and the
                   true positions averaged over the long exposure themselves put the later
                   event past its line and the earlier one before it: the frame itself shows
                   the wrong order
  near the margin  the measurement agrees within 10 px, but the true values do not separate
                   the events by the margin: small errors at the edge of the margin

"Expected" progress of a kept frame = progress of the true positions at that frame (short
exposure) or the mean of the true progress over the averaged frames (long exposure).
Writes post_hoc.json next to the records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_carom_quality as cq  # noqa: E402
import run_real_carom as rc  # noqa: E402

TRACK_ERROR_PX = 10.0


def expected_progress(pos_truth: np.ndarray, spec: dict, t: float, stride: int, exposure: str, seg_end: int) -> float:
    if exposure == "short":
        return float(rc.progress(pos_truth[[int(round(t))]], spec)[0])
    before = (stride - 1) // 2
    # the averaged span of kept frame k is k-before .. k-before+stride-1, cut at the shot end
    # (run_carom_quality.exposed); find the k whose span has mean index t
    for k in range(int(np.floor(t)) - stride, int(np.ceil(t)) + stride + 1):
        span = np.arange(k - before, min(k - before + stride, seg_end))
        if len(span) and abs(span.mean() - t) < 1e-6:
            return float(np.nanmean(rc.progress(pos_truth[span], spec)))
    raise ValueError(f"no averaged span with mean frame {t}")


def kept_times(lo: int, hi: int, stride: int, phase: int, exposure: str, seg_end: int) -> np.ndarray:
    """Times of the kept frames of one recording, as run_carom_quality.exposed computes them."""
    idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
    if exposure == "short":
        return idx.astype(float)
    before = (stride - 1) // 2
    out = []
    for t in idx:
        span = np.arange(t - before, min(t - before + stride, seg_end))
        out.append(float(span[span >= lo].mean()))
    return np.array(out)


def no_gap_rule(rows: list[dict], truth: dict, pairs: dict) -> dict:
    """Exploratory safeguard: keep a tier-1 certification only when both balls were found in every
    kept frame inside the pair's window (a lost-and-found ball is where tracking errors start)."""
    cuts = truth["cuts"]
    stretch = {s0: (lo, hi) for s0, lo, hi in rc.stretches([p for p in truth["pairs"] if p["usable"]])}
    out = {}
    for r in rows:
        lo, hi = stretch[r["segment_start"]]
        seg_end = cuts[cuts.index(r["segment_start"]) + 1]
        times = kept_times(lo, hi, r["stride"], r["phase"], r["exposure"], seg_end)
        s = out.setdefault(r["condition"], {"cases": 0, "certified": 0, "reverse": 0, "certified_no_gap": 0, "reverse_no_gap": 0})
        for c in r["cases"]:
            w0, w1 = pairs[c["pair_id"]]["window"]
            in_window = int(((times >= w0) & (times <= w1)).sum())
            complete = c["input_frames_measured"] == in_window
            s["cases"] += 1
            s["certified"] += c["tier1"] == "cause_first"
            s["reverse"] += c["tier1"] == "effect_first"
            s["certified_no_gap"] += c["tier1"] == "cause_first" and complete
            s["reverse_no_gap"] += c["tier1"] == "effect_first" and complete
    return {cq.condition_key(c): out[cq.condition_key(c)] for c in cq.conditions() if cq.condition_key(c) in out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=ROOT / "trust-study" / "quality")
    ap.add_argument("--carom", type=Path, default=ROOT / "trust-study" / "carom")
    args = ap.parse_args()
    truth = json.loads((args.carom / "truth.json").read_text(encoding="utf-8"))
    pos_truth = np.load(args.carom / "truth_positions.npy")
    pairs = {p["pair_id"]: p for p in truth["pairs"]}
    cuts = truth["cuts"]
    rows = [json.loads(l) for l in (args.input / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    out = []
    for r in rows:
        scale = (cq.scaled_size(r["scale"])[0] / cq.CROP_W + cq.scaled_size(r["scale"])[1] / cq.CROP_H) / 2
        margin = cq.MARGIN_WORKING_PX / scale
        seg_end = cuts[cuts.index(r["segment_start"]) + 1]
        for c in r["cases"]:
            if c["tier1"] != "effect_first":
                continue
            p, d = pairs[c["pair_id"]], c["detail"]
            first, second = d["first_progress"], d["second_progress"]
            evidence = [i for i, (a, b) in enumerate(zip(first, second))
                        if a is not None and b is not None and b > margin and a < -margin]
            causes = []
            for i in evidence:
                t = d["times"][i]
                ea = expected_progress(pos_truth, p["first"], t, r["stride"], r["exposure"], seg_end)
                eb = expected_progress(pos_truth, p["second"], t, r["stride"], r["exposure"], seg_end)
                err = max(abs(first[i] - ea), abs(second[i] - eb))
                if np.isnan(ea) or np.isnan(eb):
                    causes.append(("truth position missing", float("nan"), ea, eb))
                elif err > TRACK_ERROR_PX:
                    causes.append(("tracking error", err, ea, eb))
                elif eb > margin and ea < -margin:
                    causes.append(("exposure", err, ea, eb))
                else:
                    causes.append(("near the margin", err, ea, eb))
            # one cause per case: tracking error wins, then exposure
            kinds = [k for k, *_ in causes]
            cause = next(k for k in ("tracking error", "exposure", "near the margin", "truth position missing") if k in kinds)
            worst = max(causes, key=lambda x: -1 if np.isnan(x[1]) else x[1])
            out.append({"condition": r["condition"], "resolution": r["resolution"], "crf": r["crf"],
                        "exposure": r["exposure"], "segment_start": r["segment_start"], "stride": r["stride"],
                        "phase": r["phase"], "pair_id": c["pair_id"], "family": p["family"], "label": p["label"],
                        "true_gap_frames": p["true_gap_frames"], "cause": cause,
                        "worst_progress_error_px": None if np.isnan(worst[1]) else round(worst[1], 2),
                        "expected_first": None if np.isnan(worst[2]) else round(worst[2], 2),
                        "expected_second": None if np.isnan(worst[3]) else round(worst[3], 2)})
    by_cond = defaultdict(Counter)
    episodes = defaultdict(set)
    for o in out:
        by_cond[o["condition"]][o["cause"]] += 1
        episodes[(o["condition"], o["cause"])].add((o["segment_start"], o["stride"], o["phase"]))
    summary = {}
    for cond in [cq.condition_key(c) for c in cq.conditions()]:
        cnt = by_cond.get(cond, Counter())
        summary[cond] = {k: {"cases": cnt.get(k, 0), "recordings": len(episodes.get((cond, k), ()))}
                         for k in ("tracking error", "exposure", "near the margin", "truth position missing")}
    safeguard = no_gap_rule(rows, truth, pairs)
    (args.input / "post_hoc.json").write_text(json.dumps({"summary": summary, "no_gap_rule": safeguard, "cases": out},
                                                         indent=1, ensure_ascii=False), encoding="utf-8")
    print("no-gap rule (certify only if both balls are found in every kept frame of the window):")
    for cond, s in safeguard.items():
        print(f"  {cond:22s} certified {s['certified']:5d} -> {s['certified_no_gap']:5d}   wrong {s['reverse']:4d} -> {s['reverse_no_gap']:4d}")
    for cond, s in summary.items():
        print(f"{cond:22s} " + "  ".join(f"{k}: {v['cases']} ({v['recordings']} rec)" for k, v in s.items()))
    total = Counter(o["cause"] for o in out)
    print("total", dict(total), "short:", dict(Counter(o["cause"] for o in out if o["exposure"] == "short")),
          "long:", dict(Counter(o["cause"] for o in out if o["exposure"] == "long")))
    print("families", Counter((o["exposure"], o["family"]) for o in out))


if __name__ == "__main__":
    main()
