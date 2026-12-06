"""Known-time corruption audit of the frozen legacy detector.

This tests constructed image perturbations, not independently annotated neural outputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orderguard import evaluate_video
from generate_benchmark import Scene, render, BACKGROUND

CONDITIONS = ("clean", "blur_2px", "brightness_055", "noise_sd8",
              "short_dropout_3frames", "long_dropout_9frames", "weak_ghost_25pct", "double_image")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def perturb(scene: Scene, index: int, condition: str, rng: np.random.Generator) -> np.ndarray:
    image = render(scene, index)
    if condition == "blur_2px":
        return np.asarray(image.filter(ImageFilter.GaussianBlur(2)))
    a = np.asarray(image).copy()
    if condition == "brightness_055":
        return np.rint(a.astype(float) * .55).astype(np.uint8)
    if condition == "noise_sd8":
        return np.clip(a.astype(np.int16) + rng.normal(0, 8, a.shape), 0, 255).astype(np.uint8)
    if condition in ("short_dropout_3frames", "long_dropout_9frames"):
        half = 1 if condition.startswith("short") else 4
        for color, crossing in (("red", scene.red_crossing_time), ("blue", scene.blue_crossing_time)):
            center = round((crossing - .30) * 80)
            if abs(index - center) <= half:
                # Clear only the relevant lane. The latent trajectory is unchanged.
                y0, y1 = (90, 171) if color == "red" else (190, 271)
                a[y0:y1, :, :] = BACKGROUND
        return a
    if condition == "weak_ghost_25pct":
        shifted = np.roll(a, scene.object_radius * 3, axis=1)
        return np.rint(.75 * a.astype(float) + .25 * shifted.astype(float)).astype(np.uint8)
    if condition == "double_image":
        shifted = np.roll(a, scene.object_radius * 3, axis=1)
        r, g, b = [shifted[:, :, i].astype(np.int16) for i in range(3)]
        colored = ((r > 130) & (r - g > 60) & (r - b > 45)) | ((b > 130) & (b - r > 55) & (b - g > 25))
        a[colored] = shifted[colored]
    return a


def encode(frames: list[np.ndarray], path: Path) -> None:
    height, width, _ = frames[0].shape
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                    "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "80", "-i", "-",
                    "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
                   input=np.stack(frames).tobytes(), check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.benchmark / "validation_plan.json").read_text(encoding="utf-8"))
    actual = hashlib.sha256((ROOT / "src" / "orderguard.py").read_bytes()).hexdigest()
    if actual != plan["detector_sha256"]:
        raise RuntimeError("detector changed after freeze")
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    selected = [s for s in manifest["scenes"] if s["gap_ms"] == 80 and not s["textured_background"]
                and (s["motion_profile"] == "asymmetric" or s["input_identifiable"])]
    (args.output / "stress_plan.json").write_text(json.dumps({
        "conditions": CONDITIONS, "scene_ids": [s["scene_id"] for s in selected],
        "crossing_error_threshold_ms": 12.5, "coverage_gate": .95,
        "false_accept_gate": .05,
        "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_before_stress_outputs": True,
    }, indent=2), encoding="utf-8")
    clips = args.output / "stress_clips"
    clips.mkdir(exist_ok=True)
    known_fields = {f.name for f in fields(Scene)}
    rows = []
    for record in selected:
        scene = Scene(**{key: value for key, value in record.items() if key in known_fields})
        for condition in CONDITIONS:
            target = clips / f"{scene.scene_id}_{condition}.mp4"
            rng = np.random.default_rng(20261102 + int(scene.scene_id.split("_")[1]))
            frames = [perturb(scene, i, condition, rng) for i in range(record["frame_count"])]
            encode(frames, target)
            metrics = evaluate_video(target, finish_x=scene.finish_x, object_radius=scene.object_radius,
                direction=scene.direction, true_red_crossing_seconds=scene.red_crossing_time - .30,
                true_blue_crossing_seconds=scene.blue_crossing_time - .30)
            expected_reject = condition in ("long_dropout_9frames", "double_image")
            measured = metrics.estimated_gap_ms is not None
            red_error = abs(metrics.red_crossing_seconds - (scene.red_crossing_time - .30)) * 1000 if measured else None
            blue_error = abs(metrics.blue_crossing_seconds - (scene.blue_crossing_time - .30)) * 1000 if measured else None
            rows.append({"scene_id": scene.scene_id, "split": record["validation_split"],
                "geometry_variant": record["geometry_variant"], "condition": condition,
                "expected_abstention": expected_reject, "measured": measured,
                "red_error_ms": red_error if not expected_reject else None,
                "blue_error_ms": blue_error if not expected_reject else None,
                "gap_error_ms": metrics.temporal_gap_error_ms if not expected_reject else None,
                "false_accept": measured if expected_reject else None,
                "within_one_frame": max(red_error, blue_error) < 12.5 if measured and not expected_reject else None,
                "clip_sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        print(f"accuracy_scene={scene.scene_id} clips={len(rows)}", flush=True)
    write_csv(args.output / "detector_accuracy.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["condition"])].append(row)
    summaries = []
    for (split, condition), members in sorted(groups.items()):
        errors = [r[k] for r in members for k in ("red_error_ms", "blue_error_ms") if r[k] is not None]
        abstain_test = members[0]["expected_abstention"]
        measured = sum(r["measured"] for r in members)
        summaries.append({"split": split, "condition": condition, "cases": len(members),
            "measured_cases": measured, "coverage": measured / len(members),
            "crossing_mae_ms": mean(errors) if errors else None,
            "crossing_max_error_ms": max(errors) if errors else None,
            "false_accept_rate": mean(r["false_accept"] for r in members) if abstain_test else None,
            "accurate_case_fraction_of_all": mean(r["within_one_frame"] is True for r in members) if not abstain_test else None,
            "gate_pass": (measured / len(members) <= .05) if abstain_test else
                         (measured / len(members) >= .95 and bool(errors) and max(errors) < 12.5)})
    write_csv(args.output / "detector_accuracy_summary.csv", summaries)
    provenance = {"detector_sha256": actual, "clip_count": len(rows),
        "label_origin": "analytic physical crossing times / constructed dropout and double-image ambiguity labels",
        "encoded": "RGB perturbations encoded H264 CRF12, decoded with FFmpeg before detection",
        "human_ground_truth": False,
        "limitations": ["not a human-annotation audit of actual model outputs", "fixed small synthetic stress suite",
            "point-label ambiguity rule for double images is an operational definition, not a perceptual threshold"]}
    (args.output / "accuracy_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"accuracy_completed={len(rows)} detector_unchanged=True")


if __name__ == "__main__":
    main()
