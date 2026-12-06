"""Analyze two real blinded annotation files without replacing missing reviews by AI labels."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
import json
import re
from pathlib import Path
from statistics import mean

from build_imlo_report import write_csv

STATUSES = {"measurable", "multiple_images", "disappeared", "unclear"}


def validate_review(review: dict, manifest: dict) -> None:
    if review.get("is_test") is not False or review.get("complete") is not True or review.get("unassisted_human") is not True:
        raise ValueError("real, complete, directly human-reviewed annotations required; test/draft/AI records rejected")
    if review.get("bundle_id") != manifest["bundle_id"]:
        raise ValueError("wrong annotation bundle")
    if not re.fullmatch(r"[A-Za-z0-9_-]{2,40}", review.get("reviewer_id", "")):
        raise ValueError("invalid reviewer ID")
    if set(review.get("labels", {})) != {c["clip_id"] for c in manifest["clips"]}:
        raise ValueError("missing/extra clip annotations")
    for clip in manifest["clips"]:
        labels = review["labels"][clip["clip_id"]]
        if set(labels) != {"red", "blue"}:
            raise ValueError("both colors must be annotated")
        for mark in labels.values():
            if mark.get("status") not in STATUSES:
                raise ValueError("invalid annotation status")
            before, after = mark.get("before_frame"), mark.get("after_frame")
            if mark["status"] == "measurable":
                if type(before) is not int or type(after) is not int or not 0 <= before < after < clip["frame_count"]:
                    raise ValueError("invalid crossing frame bracket")
            elif before is not None or after is not None:
                raise ValueError("unclear cases must not contain guessed point brackets")


def compare(first: dict, second: dict, manifest: dict, predictions: dict) -> tuple[list[dict], dict]:
    validate_review(first, manifest)
    validate_review(second, manifest)
    if first["reviewer_id"].casefold() == second["reviewer_id"].casefold():
        raise ValueError("two distinct reviewers required")
    if predictions["bundle_id"] != manifest["bundle_id"]:
        raise ValueError("wrong prediction bundle")
    indexed = {r["clip_id"]: r["result"] for r in predictions["predictions"]}
    if set(indexed) != {c["clip_id"] for c in manifest["clips"]}:
        raise ValueError("predictions incomplete")
    rows = []
    for clip in manifest["clips"]:
        for color in ("red", "blue"):
            a = first["labels"][clip["clip_id"]][color]
            b = second["labels"][clip["clip_id"]][color]
            prediction = indexed[clip["clip_id"]][color]
            measured_a, measured_b = a["status"] == "measurable", b["status"] == "measurable"
            low = high = lower_error = upper_error = None
            if not measured_a and not measured_b:
                consensus = "unmeasurable"
            elif measured_a and measured_b:
                overlap = max(a["before_frame"], b["before_frame"]) <= min(a["after_frame"], b["after_frame"])
                consensus = "measurable" if overlap else "needs_adjudication"
                if overlap:
                    # Use the union to retain both reviewers' temporal uncertainty.
                    low = min(a["before_frame"], b["before_frame"]) / clip["fps"]
                    high = max(a["after_frame"], b["after_frame"]) / clip["fps"]
                    if prediction["accepted"]:
                        point = prediction["estimate_seconds"]
                        lower_error = max(low - point, point - high, 0) * 1000
                        upper_error = max(abs(point - low), abs(point - high)) * 1000
            else:
                consensus = "needs_adjudication"
            rows.append({"clip_id": clip["clip_id"], "color": color,
                "rater_a_status": a["status"], "rater_b_status": b["status"],
                "status_agreement": a["status"] == b["status"], "consensus": consensus,
                "human_lower_ms": low * 1000 if low is not None else None,
                "human_upper_ms": high * 1000 if high is not None else None,
                "machine_accepted": prediction["accepted"], "machine_reason": prediction["reason"],
                "false_accept": prediction["accepted"] if consensus == "unmeasurable" else None,
                "error_lower_bound_ms": lower_error, "error_upper_bound_ms": upper_error})
    n = len(rows)
    observed = mean(r["status_agreement"] for r in rows)
    ac = Counter(r["rater_a_status"] for r in rows)
    bc = Counter(r["rater_b_status"] for r in rows)
    expected = sum(ac[s] * bc[s] for s in STATUSES) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    rejected = [r for r in rows if r["consensus"] == "unmeasurable"]
    timed = [r for r in rows if r["error_upper_bound_ms"] is not None]
    summary = {"reviewers": [first["reviewer_id"], second["reviewer_id"]], "object_annotations": n,
        "categorical_agreement": observed, "cohen_kappa": kappa,
        "needs_adjudication": sum(r["consensus"] == "needs_adjudication" for r in rows),
        "consensus_unmeasurable": len(rejected),
        "false_accept_rate_against_consensus": mean(r["false_accept"] for r in rejected) if rejected else None,
        "accepted_with_timing_consensus": len(timed),
        "max_error_upper_bound_ms": max(r["error_upper_bound_ms"] for r in timed) if timed else None,
        "interpretation": "frame brackets are interval references, not exact sub-frame time labels; no midpoint truth substitution",
        "independence_basis": "reviewer declarations and distinct IDs in a blinded packet; reviewer identities not externally authenticated"}
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--rater-a", type=Path, required=True)
    parser.add_argument("--rater-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.annotation / "public_manifest.json").read_text(encoding="utf-8"))
    predictions = json.loads((args.annotation / "machine_predictions.json").read_text(encoding="utf-8"))
    locked = json.loads((args.annotation / "predictions_lock.json").read_text(encoding="utf-8"))
    if hashlib.sha256((args.annotation / "machine_predictions.json").read_bytes()).hexdigest() != locked["machine_predictions_sha256"]:
        raise ValueError("machine predictions changed after pre-review lock")
    if hashlib.sha256((args.annotation / "public_manifest.json").read_bytes()).hexdigest() != locked["public_manifest_sha256"]:
        raise ValueError("annotation manifest changed after lock")
    first = json.loads(args.rater_a.read_text(encoding="utf-8"))
    second = json.loads(args.rater_b.read_text(encoding="utf-8"))
    rows, summary = compare(first, second, manifest, predictions)
    summary["machine_detector_sha256"] = predictions["detector_sha256"]
    mapping = {r["clip_id"]: r for r in json.loads((args.annotation / "private_mapping.json").read_text(encoding="utf-8"))}
    for row in rows:
        row["model"] = mapping[row["clip_id"]]["model"]
    by_model = []
    for model in sorted({r["model"] for r in rows}):
        selected = [r for r in rows if r["model"] == model]
        negatives = [r for r in selected if r["consensus"] == "unmeasurable"]
        by_model.append({"model": model, "objects": len(selected),
            "needs_adjudication": sum(r["consensus"] == "needs_adjudication" for r in selected),
            "consensus_unmeasurable": len(negatives),
            "false_accept_rate": mean(r["false_accept"] for r in negatives) if negatives else None})
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "human_comparison.csv", rows)
    write_csv(args.output / "human_model_summary.csv", by_model)
    (args.output / "human_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    status = {
        "completed_human_reviews": 2,
        "status": "needs_adjudication" if summary["needs_adjudication"] else "two_review_consensus_audit_completed",
        "all_cases_resolved": summary["needs_adjudication"] == 0,
        "bundle_id": manifest["bundle_id"],
        "rater_a_sha256": hashlib.sha256(args.rater_a.read_bytes()).hexdigest(),
        "rater_b_sha256": hashlib.sha256(args.rater_b.read_bytes()).hexdigest(),
    }
    for path in (args.output / "human_validation_status.json", args.annotation / "human_validation_status.json"):
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
