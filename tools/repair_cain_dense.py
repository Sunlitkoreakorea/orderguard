"""Regenerate dense CAIN with one fresh process per midpoint. Preserve all v1 data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

from build_imlo_report import write_csv
from frame_quality import full_black_indices
from run_density_followup import ROOT, MODELS, BASELINES
from run_neural_benchmark import sha256, encode_video
from guarded_detector import evaluate_video
from orderguard import probe_video, decode_rgb


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame_array(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def isolated_frames(package, spec, inputs, frames, logs, progress=None):
    """Only model-generated midpoints, no black-frame replacement or baseline fallback."""
    paths = sorted(inputs.glob("*.png"))
    if len(paths) != 17:
        raise ValueError("17 dense anchors required")
    frames.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (first, second) in enumerate(zip(paths, paths[1:])):
        shutil.copy2(first, frames / f"{2 * i + 1:08d}.png")
        output = frames / f"{2 * i + 2:08d}.png"
        record_path = logs / f"pair_{i:02d}.json"
        input_hashes = [sha256(first), sha256(second)]
        if record_path.exists():
            record = read(record_path)
            if record["input_sha256"] != input_hashes or record["output_sha256"] != sha256(output):
                raise ValueError("completed midpoint changed")
        else:
            command = [str(package / spec["executable"]), "-0", str(first), "-1", str(second),
                "-o", str(output), "-m", str(package / spec["model"]), "-g", "0", "-j", "1:1:1"]
            started = time.perf_counter()
            result = subprocess.run(command, cwd=package, capture_output=True, text=True, errors="replace", timeout=120)
            (logs / f"pair_{i:02d}.stdout.txt").write_text(result.stdout, encoding="utf-8")
            (logs / f"pair_{i:02d}.stderr.txt").write_text(result.stderr, encoding="utf-8")
            if result.returncode or not output.exists():
                raise RuntimeError(f"midpoint {i} failed, return code {result.returncode}")
            array = frame_array(output)
            if array.shape != (360, 640, 3) or full_black_indices([array]):
                raise ValueError(f"invalid midpoint {i}; no replacement/fallback permitted")
            record = {"pair_index": i, "input_sha256": input_hashes, "command": command,
                "seconds": time.perf_counter() - started, "returncode": result.returncode,
                "output_sha256": sha256(output), "full_black": False,
                "strategy": "fresh_process_per_midpoint_gpu0_threads111"}
            record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        if progress:
            progress(i + 1)
    shutil.copy2(paths[-1], frames / "00000033.png")
    return records


def prepare(parent, root):
    source_files = ["tools/repair_cain_dense.py", "tools/frame_quality.py", "src/guarded_detector.py"]
    if root.exists():
        plan = read(root / "freeze.json")
        for relative, digest in plan["source_hashes"].items():
            if sha256(ROOT / relative) != digest:
                raise ValueError("repair source changed after freeze")
        for name, digest in plan["parent_hashes"].items():
            if sha256(parent / name) != digest:
                raise ValueError("original experiment changed")
        return read(root / "manifest.json")
    original = read(parent / "manifest.json")
    old_plan = read(parent / "freeze.json")
    for relative, digest in old_plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError("parent frozen source changed")
    root.mkdir(parents=True)
    plan = {"version": "dense-repair-v2", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "role": "execution repair on already observed scenes, not a new independent holdout",
        "scope": "all eight scenes at 17 input frames / 2x only; sparse CAIN results remain suspended",
        "strategy": "one fresh CAIN GPU0 process per input pair; unchanged weights and detector",
        "model_hashes": old_plan["model_hashes"], "source_hashes": {p: sha256(ROOT / p) for p in source_files},
        "parent_hashes": {p: sha256(parent / p) for p in ("freeze.json", "manifest.json", "run_manifest.json")},
        "checks": ["no full-black raw or decoded frames", "exact raw anchors", "640x360 / 33 frames / 80fps",
            "model and detector hashes unchanged", "repeatability on two fresh-process pair rechecks"],
        "human_validation": "do not transfer old CAIN labels to changed videos"}
    (root / "freeze.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    scenes = []
    for item in original["scenes"]:
        scene = dict(item)
        scene["density_inputs"] = {"2": item["density_inputs"]["2"]}
        directory = root / scene["scene_id"]
        directory.mkdir()
        shutil.copytree(parent / scene["scene_id"] / "ground_truth", directory / "ground_truth")
        shutil.copy2(parent / scene["scene_id"] / "ground_truth.mp4", directory / "ground_truth.mp4")
        shutil.copytree(parent / scene["scene_id"] / "stride_2/input", directory / "stride_2/input")
        scenes.append(scene)
    manifest = {"scenes": scenes, "target_fps": 80, "frame_count": 33,
        "scope": "dense_only_repaired_execution", "parent": str(parent), "new_human_reviews": 0}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def quality(video, inputs, native=None):
    info = probe_video(video)
    if (info.width, info.height, info.frame_count, info.fps) != (640, 360, 33, 80):
        raise ValueError("incorrect dimensions or time grid")
    decoded = decode_rgb(video, info)
    black = full_black_indices(decoded)
    if black:
        raise ValueError(f"encoded video contains black frames: {black}")
    result = {"decoded_black_frames": 0, "frame_count": info.frame_count, "fps": info.fps,
        "decoded_min_frame_mean": min(float(f.mean()) for f in decoded)}
    if native is not None:
        paths = sorted(native.glob("*.png"))
        if len(paths) != 33:
            raise ValueError("wrong native frame count")
        arrays = [frame_array(p) for p in paths]
        if full_black_indices(arrays):
            raise ValueError("native black frame")
        delta = max(int(np.abs(arrays[2 * i].astype(np.int16) - frame_array(p).astype(np.int16)).max())
            for i, p in enumerate(sorted(inputs.glob("*.png"))))
        if delta:
            raise ValueError("native anchor changed")
        result.update(native_black_frames=0, native_max_anchor_difference=delta)
    return result


def report(root, manifest, runs):
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    rows = []
    for run in runs:
        scene, result = scenes[run["scene_id"]], run["detection"]
        anchor = scene["density_inputs"]["2"]["anchor_order"]
        row = {"scene_id": run["scene_id"], "model": run["model"], "accepted": result["accepted"],
            "output_order": result["order"], "input_order": anchor,
            "order_match": result["order"] == anchor,
            "opposite_order": result["order"] in ("red_first", "blue_first") and result["order"] != anchor,
            "gap_estimate_ms": result["gap_estimate_ms"], "red_reason": result["red"]["reason"],
            "blue_reason": result["blue"]["reason"], "quality_gate_passed": True,
            "video_sha256": run["video_sha256"], "human_labels_transferred": False if run["model"] == "neural_cain" else None}
        for color in ("red", "blue"):
            true = scene[color + "_crossing_time"] - scene["start_time"]
            pred = result[color]
            row[color + "_reference_time_difference_ms"] = abs(pred["estimate_seconds"] - true) * 1000 if pred["accepted"] else None
        rows.append(row)
    write_csv(root / "comparison.csv", rows)
    summaries = []
    for model in (*MODELS, *BASELINES):
        members = [r for r in rows if r["model"] == model]
        differences = [r[c + "_reference_time_difference_ms"] for r in members for c in ("red", "blue") if r[c + "_reference_time_difference_ms"] is not None]
        summaries.append({"model": model, "clips": len(members), "accepted": sum(r["accepted"] for r in members),
            "input_order_matches": sum(r["order_match"] for r in members),
            "opposite_orders": sum(r["opposite_order"] for r in members), "invalid_black_frame_clips": 0,
            "max_reference_time_difference_ms": max(differences) if differences else None})
    write_csv(root / "summary.csv", summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "benchmark-density-20261102")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent, root = args.parent.resolve(), args.output.resolve()
    if root == parent:
        raise ValueError("new output directory required")
    manifest = prepare(parent, root)
    frozen = read(root / "freeze.json")
    for paths in frozen["model_hashes"].values():
        for relative, digest in paths.items():
            if sha256(ROOT / "vendor" / relative) != digest:
                raise ValueError("model package changed")
    originals = {(r["scene_id"], r["model"]): r for r in read(parent / "run_manifest.json")["runs"] if r["stride"] == 2}
    log = root / "run_manifest.json"
    records = read(log)["runs"] if log.exists() else []
    existing = {(r["scene_id"], r["model"]): r for r in records}
    for scene in manifest["scenes"]:
        inputs = root / scene["scene_id"] / "stride_2/input"
        if [sha256(p) for p in sorted(inputs.glob("*.png"))] != scene["density_inputs"]["2"]["sha256"]:
            raise ValueError("input anchors changed")
        for model in (*MODELS, *BASELINES):
            directory = inputs.parent / model
            directory.mkdir(exist_ok=True)
            video = directory / "output.mp4"
            if (scene["scene_id"], model) in existing:
                if sha256(video) != existing[(scene["scene_id"], model)]["video_sha256"]:
                    raise ValueError("completed repaired output changed")
                continue
            old = originals[(scene["scene_id"], model)]
            record = {"scene_id": scene["scene_id"], "stride": 2, "model": model,
                "input_key": old["input_key"], "superseded_video_sha256": old["video_sha256"]}
            if model == "neural_cain":
                spec = MODELS[model]
                pairs = isolated_frames(ROOT / "vendor" / spec["package"], spec, inputs, directory / "frames", directory / "pair_logs",
                    lambda i: print(f"CAIN scene={scene['scene_id']} pair={i}/16", flush=True))
                encode_video(directory / "frames", video, 80)
                checks = quality(video, inputs, directory / "frames")
                record.update(strategy="fresh_process_per_midpoint_gpu0_threads111",
                    inference_seconds=sum(p["seconds"] for p in pairs), pair_count=len(pairs),
                    max_anchor_pixel_difference=checks["native_max_anchor_difference"])
            else:
                source = parent / old["video"]
                if sha256(source) != old["video_sha256"]:
                    raise ValueError("reused source changed")
                shutil.copy2(source, video)
                checks = quality(video, inputs)
                record.update(strategy="byte_exact_reuse_of_unchanged_dense_output", inference_seconds=None,
                    max_anchor_pixel_difference=old["max_anchor_pixel_difference"])
            detection = evaluate_video(video, finish_x=scene["finish_x"], radius=scene["object_radius"], direction=scene["direction"])
            record.update(video=video.relative_to(root).as_posix(), video_sha256=sha256(video), quality=checks, detection=detection)
            records.append(record)
            log.write_text(json.dumps({"version": "dense-repair-v2", "runs": records}, indent=2), encoding="utf-8")
            print(f"completed={len(records)}/40 {scene['scene_id']} {model} order={detection['order']}", flush=True)
    if len(records) != 40:
        raise ValueError("incomplete repaired comparison")
    summaries = report(root, manifest, records)
    quality_path = root / "quality_status.json"
    status = read(quality_path) if quality_path.exists() else {"status": "dense_outputs_passed_basic_frame_checks",
        "outputs_checked": len(records), "new_cain_clips": 8, "new_midpoints": 128,
        "old_outputs_and_annotations_modified": False, "new_cain_human_reviews": 0,
        "repeatability_rechecks_completed": False, "human_validation_completed": False}
    quality_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
