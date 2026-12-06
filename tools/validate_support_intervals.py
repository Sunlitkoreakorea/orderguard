"""Check whether the frozen diagnostic's conditional bounds contain known synthetic times."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import audit_output_support
from audit_output_support import audit
from build_imlo_report import write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads((args.results / "output_support.plan.json").read_text(encoding="utf-8"))
    if hashlib.sha256(Path(audit_output_support.__file__).read_bytes()).hexdigest() != frozen["code_sha256"]:
        raise RuntimeError("component diagnostic changed")
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    with (args.results / "detector_accuracy.csv").open(encoding="utf-8-sig", newline="") as handle:
        cases = list(csv.DictReader(handle))
    rows = []
    for case in cases:
        scene = scenes[case["scene_id"]]
        video = args.results / "stress_clips" / f"{case['scene_id']}_{case['condition']}.mp4"
        result = audit(scene, video)
        both_available = all(result[f"{color}_support_low_ms"] is not None for color in ("red", "blue"))
        expected_unique = case["expected_abstention"] == "False"
        contains = []
        widths = []
        if both_available:
            for color in ("red", "blue"):
                true = (scene[f"{color}_crossing_time"] - scene["start_time"]) * 1000
                contains.append(result[f"{color}_support_low_ms"] - 1e-8 <= true <= result[f"{color}_support_high_ms"] + 1e-8)
                widths.append(result[f"{color}_support_width_ms"])
        rows.append({"scene_id": case["scene_id"], "split": case["split"], "condition": case["condition"],
            "expected_unique": expected_unique, "both_intervals_available": both_available,
            "both_true_times_contained": all(contains) if both_available and expected_unique else None,
            "max_width_ms": max(widths) if widths else None,
            "multiple_components": result["red_multiple_frames"] > 0 or result["blue_multiple_frames"] > 0})
        if len(rows) % 16 == 0:
            print(f"interval_calibration={len(rows)}/{len(cases)}", flush=True)
    write_csv(args.results / "interval_accuracy.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["condition"])].append(row)
    summaries = []
    for (split, condition), members in sorted(groups.items()):
        unique = members[0]["expected_unique"]
        available = [r for r in members if r["both_intervals_available"]]
        summaries.append({"split": split, "condition": condition, "cases": len(members),
            "intervals_available": len(available),
            "both_true_times_contained_of_all": sum(r["both_true_times_contained"] is True for r in members) if unique else None,
            "conditional_containment_fraction": mean(r["both_true_times_contained"] for r in available) if unique and available else None,
            "mean_max_width_ms": mean(r["max_width_ms"] for r in available) if available else None,
            "multiple_components_cases": sum(r["multiple_components"] for r in members)})
    write_csv(args.results / "interval_accuracy_summary.csv", summaries)
    print(f"interval_calibration_completed={len(rows)}")


if __name__ == "__main__":
    main()
