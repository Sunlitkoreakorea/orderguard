"""Summarize one trust-study split: which trust rules let wrong orders through?

Unit of analysis is one output clip (scene x input rate x method). Clips of the
same scene share motion, so confidence intervals resample whole scenes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("neural_rife_v46", "neural_ifrnet_gopro", "baseline_nearest", "baseline_blend")
NEURAL = METHODS[:2]
FAMILIES = ("constant_velocity", "smooth_acceleration", "abrupt_velocity_change", "stress_strong_change")
VISIBLE_GAP_MS = 1000 / 240  # one output frame


def load(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("records_shard*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows


def trust_rules(row: dict) -> dict[str, bool]:
    """Each rule answers: would a user be told to trust the order shown?"""
    out = row["output"]
    return {
        "always_trust": True,
        "input_tier1": row["tier1"]["order"] in ("red_first", "blue_first"),
        "input_tier2": row["tier2"]["order"] in ("red_first", "blue_first"),
        "input_tier1_or_tier2": row["tier1"]["order"] in ("red_first", "blue_first")
                                or row["tier2"]["order"] in ("red_first", "blue_first"),
        "output_gap_visible": out["measured"] and abs(out["gap_ms"]) >= VISIBLE_GAP_MS,
        "output_guarded_resolved": row["guarded_output_order"] in ("red_first", "blue_first"),
    }


def wilson_upper(errors: int, n: int, z: float = 1.96) -> float | None:
    if n == 0:
        return None
    p = errors / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + spread) / (1 + z * z / n)


def scene_bootstrap(rows: list[dict], stat, reps: int = 2000, seed: int = 7) -> tuple[float, float] | None:
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["seed"]].append(r)
    keys = list(by_scene)
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        sample = [r for k in rng.choice(keys, len(keys)) for r in by_scene[k]]
        value = stat(sample)
        if value is not None:
            values.append(value)
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if values else None


def rule_table(rows: list[dict]) -> list[dict]:
    measured = [r for r in rows if r["output"]["measured"] and r["valid_reference"]]
    table = []
    for method in METHODS:
        members = [r for r in measured if r["method"] == method]
        wrong_total = sum(not r["output_correct"] for r in members)
        for rule in trust_rules(members[0]) if members else []:
            trusted = [r for r in members if trust_rules(r)[rule]]
            wrong_trusted = sum(not r["output_correct"] for r in trusted)

            def trusted_error(sample, rule=rule):
                t = [r for r in sample if trust_rules(r)[rule]]
                return sum(not r["output_correct"] for r in t) / len(t) if t else None

            ci = scene_bootstrap(members, trusted_error)
            table.append({
                "method": method, "rule": rule, "measured_clips": len(members),
                "trusted_clips": len(trusted), "coverage": len(trusted) / len(members) if members else None,
                "wrong_trusted": wrong_trusted,
                "trusted_error_rate": wrong_trusted / len(trusted) if trusted else None,
                "trusted_error_wilson_upper95": wilson_upper(wrong_trusted, len(trusted)),
                "trusted_error_scene_bootstrap95": ci,
                "wrong_total": wrong_total,
                "wrong_caught": wrong_total - wrong_trusted,
            })
    return table


def family_table(rows: list[dict]) -> list[dict]:
    measured = [r for r in rows if r["output"]["measured"] and r["valid_reference"]]
    out = []
    for method in METHODS:
        for family in FAMILIES:
            for tier1 in (True, False):
                members = [r for r in measured if r["method"] == method and r["family"] == family
                           and trust_rules(r)["input_tier1"] == tier1]
                if not members and family not in {r["family"] for r in rows}:
                    continue
                wrong = sum(not r["output_correct"] for r in members)
                out.append({"method": method, "family": family,
                            "tier1": "certified" if tier1 else "not_certified",
                            "clips": len(members), "wrong": wrong,
                            "error_rate": wrong / len(members) if members else None,
                            "wilson_upper95": wilson_upper(wrong, len(members))})
    return out


def timing_table(rows: list[dict]) -> list[dict]:
    """How far the shown gap is from the truth, and from plain linear interpolation of the inputs."""
    measured = [r for r in rows if r["output"]["measured"] and r["valid_reference"]]
    out = []
    for method in METHODS:
        for family in FAMILIES:
            for tier1 in (True, False):
                members = [r for r in measured if r["method"] == method and r["family"] == family
                           and trust_rules(r)["input_tier1"] == tier1]
                if not members:
                    continue
                err = [abs(r["output"]["gap_ms"] - r["true_gap_ms"]) for r in members]
                linear = [r for r in members if r["tier2"]["gap_ms"] is not None]
                lin = [abs(r["output"]["gap_ms"] - r["tier2"]["gap_ms"]) for r in linear]
                same = sum((r["output"]["gap_ms"] > 0) == (r["tier2"]["gap_ms"] > 0) for r in linear)
                out.append({"method": method, "family": family,
                            "tier1": "certified" if tier1 else "not_certified", "clips": len(members),
                            "gap_error_median_ms": float(np.median(err)),
                            "gap_error_p95_ms": float(np.percentile(err, 95)),
                            "gap_error_max_ms": float(max(err)),
                            "clips_with_linear_estimate": len(linear),
                            "shown_minus_linear_median_ms": float(np.median(lin)) if lin else None,
                            "shown_order_equals_linear_order": same / len(linear) if linear else None})
    return out


def crossing_speed(motion: dict, family: str) -> float:
    if family not in ("abrupt_velocity_change", "stress_strong_change"):
        return motion["v1"]
    return motion["v1"] if motion["change_time"] >= motion["crossing"] else motion["v2"]


def predicted_certification(row: dict, scene: dict, margin: float = 1.5) -> float:
    """Chance that a random sampling phase puts one input frame inside the separating window.

    The window is the true gap minus the time each object needs to clear the
    pixel margin on its side of the line (speeds at the crossing).
    """
    speeds = [crossing_speed(scene["motions"][c], scene["family"]) for c in ("red", "blue")]
    window = abs(row["true_gap_ms"]) / 1000 - sum(margin / v for v in speeds)
    return float(min(1.0, max(0.0, window / (row["input_interval_ms"] / 1000))))


def coverage_curve(rows: list[dict]) -> list[dict]:
    """Tier-1 certification rate against |gap| / input interval (one row per scene x rate)."""
    seen, points = set(), []
    for r in rows:
        key = (r["seed"], r["stride"])
        if key in seen:
            continue
        seen.add(key)
        points.append(r)
    edges = [0, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 5, 20]
    out = []
    for lo, hi in zip(edges, edges[1:]):
        members = [r for r in points if lo <= r["gap_over_interval"] < hi]
        if not members:
            continue
        t1 = sum(r["tier1"]["order"] in ("red_first", "blue_first") for r in members)
        t2 = sum(r["tier1"]["order"] in ("red_first", "blue_first")
                 or r["tier2"]["order"] in ("red_first", "blue_first") for r in members)
        out.append({"ratio_low": lo, "ratio_high": hi, "inputs": len(members),
                    "tier1_certified": t1 / len(members), "tier1_or_tier2_certified": t2 / len(members),
                    "predicted_tier1": float(np.mean([r["predicted_tier1"] for r in members]))})
    return out


def tier_agreement(rows: list[dict]) -> dict:
    seen, inputs = set(), []
    for r in rows:
        if (r["seed"], r["stride"]) not in seen:
            seen.add((r["seed"], r["stride"]))
            inputs.append(r)
    def wrong(check):
        return sum(r[check]["order"] in ("red_first", "blue_first") and r[check]["order"] != r["true_order"] for r in inputs)
    return {"input_sequences": len(inputs),
            "tier1_certified": sum(r["tier1"]["order"] in ("red_first", "blue_first") for r in inputs),
            "tier1_wrong_certificates": wrong("tier1"),
            "tier2_certified": sum(r["tier2"]["order"] in ("red_first", "blue_first") for r in inputs),
            "tier2_wrong_certificates": wrong("tier2"),
            "tier1_unmeasurable": sum(r["tier1"]["order"] == "unmeasurable" for r in inputs)}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(rows: list[dict], curve: list[dict], directory: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    x = [(c["ratio_low"] + c["ratio_high"]) / 2 for c in curve]
    ax.plot(x, [c["tier1_certified"] for c in curve], "o-", label="Tier 1 (monotone motion only)")
    ax.plot(x, [c["tier1_or_tier2_certified"] for c in curve], "s--", label="Tier 1 or Tier 2 (smooth motion)")
    ax.plot(x, [c["predicted_tier1"] for c in curve], ":", color="gray", label="predicted Tier 1 (sampling-phase model)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("|event gap| / input frame interval")
    ax.set_ylabel("share of inputs with certified order")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory / "coverage_curve.png", dpi=160)
    plt.close(fig)

    measured = [r for r in rows if r["output"]["measured"] and r["valid_reference"] and r["method"] in NEURAL]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for certified, marker, label in ((True, "o", "Tier 1 certified"), (False, "x", "not certified")):
        for correct, color in ((True, "tab:blue"), (False, "tab:red")):
            pts = [r for r in measured if trust_rules(r)["input_tier1"] == certified and r["output_correct"] == correct]
            ax.scatter([abs(r["true_gap_ms"]) for r in pts], [abs(r["output"]["gap_ms"]) for r in pts],
                       marker=marker, s=14, color=color, alpha=.6,
                       label=f"{label}, {'correct' if correct else 'wrong'} order")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("|true gap| (ms)")
    ax.set_ylabel("|gap shown in output| (ms)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / "shown_vs_true_gap.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    directory = args.input.resolve()
    rows = load(directory)
    scenes = {s["seed"]: s for s in json.loads((directory / "scenes.json").read_text(encoding="utf-8"))}
    for r in rows:
        # A clip is scored only if the clean 240 fps reference reads the true order.
        r["valid_reference"] = r["reference_order"] == r["true_order"]
        r["predicted_tier1"] = predicted_certification(r, scenes[r["seed"]])
    unmeasured = defaultdict(int)
    for r in rows:
        if not r["output"]["measured"]:
            unmeasured[r["method"]] += 1
    summary = {
        "scenes": len({r["seed"] for r in rows}), "clips": len(rows),
        "invalid_reference_scenes": sorted({r["seed"] for r in rows if not r["valid_reference"]}),
        "max_reference_error_ms": max(e for r in rows for e in r["reference_error_ms"].values() if e is not None),
        "anchor_mismatch_clips": sum(r["anchor_max_pixel_difference"] > 0 for r in rows),
        "unmeasured_outputs_by_method": dict(unmeasured),
        "tier_agreement": tier_agreement(rows),
        "mean_inference_seconds": {m: float(np.mean([r["inference_seconds"] for r in rows if r["method"] == m]))
                                   for m in NEURAL},
    }
    rules, families, curve = rule_table(rows), family_table(rows), coverage_curve(rows)
    timing = timing_table(rows)
    write_csv(directory / "rules.csv", rules)
    write_csv(directory / "families.csv", families)
    write_csv(directory / "coverage.csv", curve)
    write_csv(directory / "timing.csv", timing)
    (directory / "summary.json").write_text(json.dumps(
        {**summary, "rules": rules, "families": families, "coverage": curve, "timing": timing},
        indent=2), encoding="utf-8")
    figures(rows, curve, directory)
    print(json.dumps(summary, indent=2))
    for t in rules:
        if t["method"] in NEURAL:
            print(f"{t['method']:<20} {t['rule']:<24} trusted {t['trusted_clips']:>4}/{t['measured_clips']:<4} "
                  f"wrong {t['wrong_trusted']:>3}  caught {t['wrong_caught']}/{t['wrong_total']}")


if __name__ == "__main__":
    main()
