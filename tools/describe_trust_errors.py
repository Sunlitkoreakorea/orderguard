"""Post-hoc description of the wrong-order clips in one trust-study split.

Written after the holdout results were seen, so nothing here is a pre-registered
test. It only re-reads the records and answers descriptive questions:
which clips were wrong, under what motion, and whether a straight line through
the recorded input frames already pointed to the same wrong order.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_trust_study import NEURAL, load  # noqa: E402

FRAME_MS = 1000 / 240


def sign(x: float | None) -> int | None:
    return None if x is None else (1 if x > 0 else -1 if x < 0 else 0)


def certified(tier: dict) -> bool:
    return tier["order"] in ("red_first", "blue_first")


def speed_ratio(motion: dict) -> float:
    lo, hi = sorted((abs(motion["v1"]), abs(motion["v2"])))
    return hi / lo if lo else float("inf")


def change_offset_ms(motion: dict) -> float:
    return 1000 * (motion["change_time"] - motion["crossing"])


def error_rows(rows: list[dict], scenes: dict) -> list[dict]:
    out = []
    for r in rows:
        if not r["output"]["measured"] or r["output_correct"]:
            continue
        s = scenes[r["seed"]]
        lin = r["tier2"]["gap_ms"]
        out.append({
            "method": r["method"], "seed": r["seed"], "family": r["family"], "input_fps": r["input_fps"],
            "true_gap_ms": round(r["true_gap_ms"], 2), "gap_over_interval": round(abs(r["gap_over_interval"]), 3),
            "shown_gap_ms": round(r["output"]["gap_ms"], 2),
            "linear_estimate_gap_ms": None if lin is None else round(lin, 2),
            "linear_estimate_also_wrong": None if lin is None else sign(lin) != sign(r["true_gap_ms"]),
            "tier1": r["tier1"]["order"], "tier2": r["tier2"]["order"], "tier2_reason": r["tier2"]["reason"],
            "shown_gap_at_least_one_frame": abs(r["output"]["gap_ms"]) >= FRAME_MS,
            "red_speed_ratio": round(speed_ratio(s["motions"]["red"]), 2),
            "blue_speed_ratio": round(speed_ratio(s["motions"]["blue"]), 2),
            "red_change_minus_crossing_ms": round(change_offset_ms(s["motions"]["red"]), 1),
            "blue_change_minus_crossing_ms": round(change_offset_ms(s["motions"]["blue"]), 1),
        })
    return sorted(out, key=lambda e: (e["method"], e["seed"], e["input_fps"]))


def linear_agreement(rows: list[dict]) -> dict:
    """Among neural clips not certified by tier 1: is the output right exactly when the linear guess is right?"""
    table = defaultdict(Counter)
    for r in rows:
        if r["method"] not in NEURAL or not r["output"]["measured"] or certified(r["tier1"]):
            continue
        lin = r["tier2"]["gap_ms"]
        if lin is None:
            key = "no_linear_estimate"
        else:
            key = "linear_right" if sign(lin) == sign(r["true_gap_ms"]) else "linear_wrong"
        table[r["method"]][(key, "output_right" if r["output_correct"] else "output_wrong")] += 1
    return {m: {f"{a}/{b}": n for (a, b), n in sorted(c.items())} for m, c in table.items()}


def residual_risk(rows: list[dict]) -> list[dict]:
    """Error rate among neural clips that neither tier certifies, by family."""
    out = []
    groups = defaultdict(list)
    for r in rows:
        if r["method"] in NEURAL and r["output"]["measured"] and not certified(r["tier1"]) and not certified(r["tier2"]):
            groups[(r["method"], r["family"])].append(r)
    for (method, family), members in sorted(groups.items()):
        wrong = sum(not r["output_correct"] for r in members)
        out.append({"method": method, "family": family, "clips": len(members), "wrong": wrong,
                    "error_rate": round(wrong / len(members), 3)})
    return out


def full_certification_threshold(rows: list[dict]) -> dict:
    """Smallest |gap| / input interval above which every input sequence was tier-1 certified."""
    inputs = {(r["seed"], r["stride"]): r for r in rows}.values()
    ratios = sorted((abs(r["gap_over_interval"]), certified(r["tier1"])) for r in inputs)
    last_fail = max((x for x, ok in ratios if not ok), default=0.0)
    first_pass = min((x for x, ok in ratios if ok), default=None)
    return {"largest_uncertified_ratio": round(last_fail, 3), "smallest_certified_ratio": first_pass and round(first_pass, 3),
            "inputs": len(ratios)}


def unmeasured(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["output"]["measured"]:
            continue
        out.append({"method": r["method"], "seed": r["seed"], "family": r["family"], "input_fps": r["input_fps"],
                    "true_gap_ms": round(r["true_gap_ms"], 2),
                    "red": r["output"].get("red", {}).get("reason"), "blue": r["output"].get("blue", {}).get("reason")})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    rows = load(args.input)
    scenes = {s["seed"]: s for s in json.loads((args.input / "scenes.json").read_text(encoding="utf-8"))}
    errors = error_rows(rows, scenes)
    worst_ref = max(rows, key=lambda r: max(r["reference_error_ms"].values()))
    shared = Counter((e["seed"], e["input_fps"]) for e in errors if e["method"] in NEURAL)
    summary = {
        "note": "post-hoc description, not a pre-registered test",
        "wrong_clips_by_method": dict(Counter(e["method"] for e in errors)),
        "neural_wrong_cases_shared_by_both_models": sum(n == 2 for n in shared.values()),
        "neural_wrong_case_count": len(shared),
        "linear_vs_output_among_tier1_uncertified": linear_agreement(rows),
        "residual_risk_neither_tier": residual_risk(rows),
        "tier1_threshold": full_certification_threshold(rows),
        "unmeasured_outputs": unmeasured(rows),
        "worst_reference_error": {"seed": worst_ref["seed"], "family": worst_ref["family"],
                                  "ms": round(max(worst_ref["reference_error_ms"].values()), 3)},
    }
    with (args.input / "post_hoc_errors.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(errors[0]) if errors else ["method"])
        writer.writeheader()
        writer.writerows(errors)
    (args.input / "post_hoc.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for e in errors:
        print(e)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
