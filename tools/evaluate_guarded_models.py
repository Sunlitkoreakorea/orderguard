from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_imlo_report import write_csv
from evaluate_benchmark_outputs import input_group

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guarded_detector import evaluate_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    selected = {}
    records = []
    for scene in manifest["scenes"]:
        for model in ("neural_rife_v46", "neural_ifrnet_gopro", "neural_cain"):
            key = (input_group(scene), model)
            selected.setdefault(key, (scene, args.benchmark / scene["scene_id"] / "outputs" / f"{model}.mp4"))
            records.append((key, scene))
    def run(pair):
        scene, video = pair
        return evaluate_video(video, finish_x=scene["finish_x"], radius=scene["object_radius"], direction=scene["direction"])
    indexed = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for count, (key, result) in enumerate(zip(selected, pool.map(run, selected.values())), 1):
            indexed[key] = result
            if count % 12 == 0:
                print(f"guarded_model_outputs={count}/{len(selected)}", flush=True)
    rows = []
    for key, scene in records:
        result = indexed[key]
        rows.append({"scene_id": scene["scene_id"], "input_group": key[0], "model": key[1],
            "geometry_variant": scene["geometry_variant"], "control": scene["input_identifiable"],
            "accepted": result["accepted"], "order": result["order"],
            "gap_estimate_ms": result["gap_estimate_ms"], "gap_lower_ms": result["gap_lower_ms"],
            "gap_upper_ms": result["gap_upper_ms"], "red_reason": result["red"]["reason"], "blue_reason": result["blue"]["reason"]})
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "guarded_model_results.csv", rows)
    summaries = []
    for model in ("neural_rife_v46", "neural_ifrnet_gopro", "neural_cain"):
        results = [r for (group, name), r in indexed.items() if name == model]
        summaries.append({"model": model, "distinct_outputs": len(results),
            "accepted": sum(r["accepted"] for r in results),
            "resolved_order": sum(r["order"] in ("red_first", "blue_first") for r in results),
            "unmeasurable": sum(not r["accepted"] for r in results)})
    write_csv(args.output / "guarded_model_summary.csv", summaries)
    print(f"model_truth_rows={len(rows)} distinct_model_inputs={len(indexed)}")


if __name__ == "__main__":
    main()
