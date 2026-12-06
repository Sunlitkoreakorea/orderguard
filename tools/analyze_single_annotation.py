"""Provisional comparison to ONE reviewer, without claiming consensus or accuracy."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from analyze_human_annotations import validate_review
from build_imlo_report import write_csv


def compare_single(review: dict, manifest: dict, predictions: dict):
    validate_review(review, manifest)
    clips = {c["clip_id"]: c for c in manifest["clips"]}
    if predictions["bundle_id"] != manifest["bundle_id"]:
        raise ValueError("wrong prediction bundle")
    records = predictions["predictions"]
    indexed = {r["clip_id"]: r["result"] for r in records}
    if len(indexed) != len(records) or set(indexed) != set(clips):
        raise ValueError("duplicate/missing/extra predictions")
    rows, orders = [], []
    for clip_id, clip in clips.items():
        fps = clip["fps"]
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("invalid frame rate")
        labels = review["labels"][clip_id]
        for color in ("red", "blue"):
            mark, pred = labels[color], indexed[clip_id][color]
            measurable = mark["status"] == "measurable"
            accepted = pred["accepted"]
            if type(accepted) is not bool:
                raise ValueError("invalid acceptance flag")
            point = pred["estimate_seconds"]
            if accepted and (not isinstance(point, (int, float)) or not math.isfinite(point)):
                raise ValueError("accepted prediction needs finite estimate")
            low = mark["before_frame"] * 1000 / fps if measurable else None
            high = mark["after_frame"] * 1000 / fps if measurable else None
            estimate = point * 1000 if accepted else None
            timed = measurable and accepted
            rows.append({"clip_id": clip_id, "color": color,
                "reviewer_status": mark["status"], "machine_accepted": accepted,
                "machine_reason": pred["reason"],
                "accepted_despite_reviewer_unmeasurable": accepted if not measurable else None,
                "human_lower_ms": low, "human_upper_ms": high,
                "human_interval_width_ms": high - low if measurable else None,
                "machine_estimate_ms": estimate,
                "point_inside_human_interval": low - 1e-9 <= estimate <= high + 1e-9 if timed else None,
                "error_lower_bound_ms": max(low - estimate, estimate - high, 0) if timed else None,
                "error_upper_bound_ms": max(abs(estimate - low), abs(estimate - high)) if timed else None})
        red, blue = labels["red"], labels["blue"]
        lower = upper = None
        human_order = "unmeasurable"
        if all(m["status"] == "measurable" for m in (red, blue)):
            lower = (blue["before_frame"] - red["after_frame"]) * 1000 / fps
            upper = (blue["after_frame"] - red["before_frame"]) * 1000 / fps
            human_order = "red_first" if lower > 0 else "blue_first" if upper < 0 else "undetermined"
        machine_order = indexed[clip_id]["order"]
        resolved = human_order in ("red_first", "blue_first")
        orders.append({"clip_id": clip_id, "reviewer_order": human_order,
            "human_gap_lower_ms": lower, "human_gap_upper_ms": upper,
            "machine_order": machine_order,
            "order_match_when_human_resolved": machine_order == human_order if resolved else None})
    negatives = [r for r in rows if r["reviewer_status"] != "measurable"]
    positives = [r for r in rows if r["reviewer_status"] == "measurable"]
    timed = [r for r in positives if r["machine_accepted"]]
    widths = [r["human_interval_width_ms"] for r in positives]
    summary = {"analysis_status": "provisional_single_reviewer", "completed_human_reviews": 1,
        "planned_human_reviews_for_current_stage": 1, "human_review_stage_completed": True,
        "human_validation_completed": False, "reviewer_id": review["reviewer_id"],
        "bundle_id": manifest["bundle_id"], "clips": len(clips), "objects": len(rows),
        "reviewer_status_counts": dict(Counter(r["reviewer_status"] for r in rows)),
        "machine_accepted_objects": sum(r["machine_accepted"] for r in rows),
        "reviewer_unmeasurable_objects": len(negatives),
        "accepted_despite_reviewer_unmeasurable": sum(r["machine_accepted"] for r in negatives),
        "acceptance_rate_on_reviewer_unmeasurable": sum(r["machine_accepted"] for r in negatives) / len(negatives) if negatives else None,
        "reviewer_measurable_machine_rejected": sum(not r["machine_accepted"] for r in positives),
        "accepted_with_human_interval": len(timed),
        "accepted_points_inside_human_interval": sum(r["point_inside_human_interval"] for r in timed),
        "human_interval_width_min_ms": min(widths) if widths else None,
        "human_interval_width_median_ms": median(widths) if widths else None,
        "human_interval_width_max_ms": max(widths) if widths else None,
        "max_error_upper_bound_ms": max(r["error_upper_bound_ms"] for r in timed) if timed else None,
        "reviewer_order_counts": dict(Counter(r["reviewer_order"] for r in orders)),
        "limitations": ["One self-declared human review, not consensus or independently authenticated ground truth.",
            "Inside a broad interval means compatible, not millisecond accuracy or correct event order.",
            "Repeated colors and clips are not independent samples; no significance or population accuracy claim.",
            "Frozen detector was not tuned on these labels. Any future reviewer must remain blinded to individual predictions."]}
    return rows, orders, summary


def make_status(review, manifest, digest, output):
    return {"status": "single_reviewer_technical_analysis_completed", "completed_human_reviews": 1,
        "planned_human_reviews_for_current_stage": 1, "human_review_stage_completed": True,
        "human_validation_completed": False, "bundle_id": manifest["bundle_id"],
        "reviewer_id": review["reviewer_id"], "review_sha256": digest,
        "provisional_output": str(output.resolve()), "clips_per_reviewer": len(manifest["clips"]),
        "objects_per_reviewer": 2 * len(manifest["clips"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    locked = json.loads((args.annotation / "predictions_lock.json").read_text(encoding="utf-8"))
    for name, key in (("public_manifest.json", "public_manifest_sha256"), ("machine_predictions.json", "machine_predictions_sha256")):
        if hashlib.sha256((args.annotation / name).read_bytes()).hexdigest() != locked[key]:
            raise ValueError("frozen annotation artifacts changed: " + name)
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    manifest = read(args.annotation / "public_manifest.json")
    predictions = read(args.annotation / "machine_predictions.json")
    raw = args.review.read_bytes()
    review = json.loads(raw.decode("utf-8"))
    rows, orders, summary = compare_single(review, manifest, predictions)
    status_path = args.annotation / "human_validation_status.json"
    previous = read(status_path) if status_path.exists() else {}
    digest = hashlib.sha256(raw).hexdigest()
    if previous.get("completed_human_reviews", 0) >= 2:
        raise ValueError("single review must not downgrade two-review status")
    if previous.get("review_sha256") not in (None, digest):
        raise ValueError("another first review already recorded; use two-review analyzer")
    args.output.mkdir(parents=True, exist_ok=False)
    archive = args.output.parent / "human_inputs" / f"reviewer_{review['reviewer_id']}_{digest[:12]}.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists() and archive.read_bytes() != raw:
        raise ValueError("archive collision")
    archive.write_bytes(raw)
    summary.update(review_sha256=digest, machine_detector_sha256=predictions["detector_sha256"],
        machine_predictions_sha256=locked["machine_predictions_sha256"], archived_review=str(archive.resolve()))
    mapping = {r["clip_id"]: r for r in read(args.annotation / "private_mapping.json")}
    for row in rows:
        row["model"] = mapping[row["clip_id"]]["model"]
    model_rows = []
    for model in sorted({r["model"] for r in rows}):
        selected = [r for r in rows if r["model"] == model]
        model_rows.append({"model": model, "objects": len(selected),
            "reviewer_measurable": sum(r["reviewer_status"] == "measurable" for r in selected),
            "machine_accepted": sum(r["machine_accepted"] for r in selected),
            "accepted_despite_reviewer_unmeasurable": sum(r["accepted_despite_reviewer_unmeasurable"] is True for r in selected)})
    write_csv(args.output / "object_comparison.csv", rows)
    write_csv(args.output / "order_comparison.csv", orders)
    write_csv(args.output / "model_summary.csv", model_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    status = make_status(review, manifest, digest, args.output)
    for path in (status_path, args.output / "human_validation_status.json"):
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
