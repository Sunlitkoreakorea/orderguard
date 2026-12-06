from __future__ import annotations

import argparse
import csv
import json
import hashlib
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guarded_detector import evaluate_frames
from orderguard import probe_video, decode_rgb, _centroid_x, _progress_from_center, first_crossing_time
from build_imlo_report import write_csv


def evaluate(case: dict) -> tuple[list[dict], dict]:
    path = ROOT / case["video"]
    if case.get("video_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != case["video_sha256"]:
        raise RuntimeError(f"case video hash mismatch: {case['case_id']}")
    info = probe_video(path)
    frames = decode_rgb(path, info)
    kwargs = {"fps": info.fps, "finish_x": case["finish_x"], "radius": case["object_radius"], "direction": case["direction"]}
    result = evaluate_frames(frames, **kwargs)
    points = []
    for color in ("red", "blue"):
        progress = [_progress_from_center(_centroid_x(f, color), case["finish_x"], case["object_radius"], case["direction"]) for f in frames]
        points.append(first_crossing_time(progress, info.fps))
    legacy_accepted = all(p is not None for p in points)
    true_times = [case["true_red_seconds"], case["true_blue_seconds"]]
    rows = []
    for method in ("legacy", "guarded_v2"):
        accepted = legacy_accepted if method == "legacy" else result["accepted"]
        estimates = points if method == "legacy" else [result[c]["estimate_seconds"] for c in ("red", "blue")]
        errors = [abs(a - b) * 1000 for a, b in zip(estimates, true_times)] if accepted and not case["expected_abstention"] else []
        containment = []
        for color, true in zip(("red", "blue"), true_times):
            crossing = result[color]
            containment.append(crossing["lower_seconds"] is not None and crossing["lower_seconds"] - 1e-8 <= true <= crossing["upper_seconds"] + 1e-8)
        rows.append({"case_id": case["case_id"], "condition": case["condition"], "method": method,
            "expected_abstention": case["expected_abstention"], "accepted": accepted,
            "max_error_ms": max(errors) if errors else None, "mean_error_ms": mean(errors) if errors else None,
            "false_accept": accepted if case["expected_abstention"] else None,
            "accepted_intervals_contain_both": all(containment) if method == "guarded_v2" and accepted and not case["expected_abstention"] else None,
            "order": result["order"] if method == "guarded_v2" else "not_interval_guarded"})
    return rows, {"case": case, "prediction": result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.development:
        manifest = json.loads((ROOT / "benchmark-validation-20261102" / "manifest.json").read_text(encoding="utf-8"))
        scenes = {s["scene_id"]: s for s in manifest["scenes"]}
        with (ROOT / "results/validation-20261102/detector_accuracy.csv").open(encoding="utf-8-sig", newline="") as handle:
            original = list(csv.DictReader(handle))
        cases = []
        for row in original:
            scene = scenes[row["scene_id"]]
            cases.append({"case_id": row["scene_id"] + "_" + row["condition"],
                "condition": row["condition"], "video": f"results/validation-20261102/stress_clips/{row['scene_id']}_{row['condition']}.mp4",
                "finish_x": scene["finish_x"], "object_radius": scene["object_radius"], "direction": scene["direction"],
                "true_red_seconds": scene["red_crossing_time"] - scene["start_time"],
                "true_blue_seconds": scene["blue_crossing_time"] - scene["start_time"],
                "expected_abstention": row["expected_abstention"] == "True"})
    elif args.cases:
        manifest = json.loads(args.cases.read_text(encoding="utf-8"))
        if manifest["detector_sha256"] != hashlib.sha256((ROOT / "src/guarded_detector.py").read_bytes()).hexdigest():
            raise RuntimeError("new detector changed after holdout freeze")
        cases = manifest["cases"]
    else:
        parser.error("provide --cases or --development")
    rows, details = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for index, (case_rows, detail) in enumerate(pool.map(evaluate, cases), 1):
            rows.extend(case_rows)
            details.append(detail)
            if index % 16 == 0:
                print(f"guarded_evaluated={index}/{len(cases)}", flush=True)
    write_csv(args.output / "comparison.csv", rows)
    (args.output / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["condition"])].append(row)
    summary = []
    for (method, condition), members in sorted(grouped.items()):
        accepted = [r for r in members if r["accepted"]]
        errors = [r["max_error_ms"] for r in accepted if r["max_error_ms"] is not None]
        unique = not members[0]["expected_abstention"]
        summary.append({"method": method, "condition": condition, "cases": len(members),
            "accepted": len(accepted), "coverage": len(accepted) / len(members),
            "max_point_error_ms": max(errors) if errors else None,
            "false_accept_rate": len(accepted) / len(members) if not unique else None,
            "accepted_interval_containment": mean(r["accepted_intervals_contain_both"] for r in accepted) if unique and accepted and method == "guarded_v2" else None})
    write_csv(args.output / "summary.csv", summary)
    print(f"completed_cases={len(cases)} role={'development (all previously seen data)' if args.development else 'new geometry holdout'}")


if __name__ == "__main__":
    main()
