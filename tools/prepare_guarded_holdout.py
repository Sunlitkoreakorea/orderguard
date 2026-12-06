from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guarded_detector import Policy
from generate_benchmark import build_scenes
from validate_detector_accuracy import CONDITIONS, perturb, encode


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("new directory required for untouched holdout")
    args.output.mkdir(parents=True)
    relative = args.output.resolve().relative_to(ROOT)
    selected = [s for s in build_scenes(variants=7, include_controls=True)
        if int(s.ambiguity_pair.split("_", 1)[0][1:]) in (3, 4, 5, 6)
        and s.gap_ms == 80 and not s.textured_background
        and s.motion_profile in ("asymmetric", "linear_control")]
    plan = {"detector_sha256": digest(ROOT / "src/guarded_detector.py"),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "policy": asdict(Policy()),
        "role": "new synthetic geometry holdout, never used in policy development",
        "previous_data_role": "all 192 previously evaluated stress clips are development data",
        "conditions": CONDITIONS, "geometries": [3, 4, 5, 6], "scenes": [asdict(s) for s in selected],
        "point_error_gate_ms": 12.5, "basic_unique_coverage_gate": .95, "false_accept_gate": .05,
        "generator_sha256": digest(ROOT / "tools/generate_benchmark.py"),
        "corruption_code_sha256": digest(ROOT / "tools/validate_detector_accuracy.py")}
    (args.output / "freeze.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    clips = args.output / "clips"
    clips.mkdir()
    cases = []
    for scene in selected:
        for condition in CONDITIONS:
            name = f"{scene.scene_id}_{condition}.mp4"
            rng = np.random.default_rng(20261103 + int(scene.scene_id.split("_")[1]))
            frames = [perturb(scene, i, condition, rng) for i in range(33)]
            target = clips / name
            encode(frames, target)
            cases.append({"case_id": name[:-4], "condition": condition,
                "video": (relative / "clips" / name).as_posix(), "video_sha256": digest(target),
                "finish_x": scene.finish_x, "object_radius": scene.object_radius, "direction": scene.direction,
                "true_red_seconds": scene.red_crossing_time - .30, "true_blue_seconds": scene.blue_crossing_time - .30,
                "expected_abstention": condition in ("double_image", "long_dropout_9frames")})
        print(f"new_holdout_scene={scene.scene_id} clips={len(cases)}", flush=True)
    (args.output / "cases.json").write_text(json.dumps({"detector_sha256": plan["detector_sha256"], "cases": cases}, indent=2), encoding="utf-8")
    print(f"frozen_holdout_completed={len(cases)}")


if __name__ == "__main__":
    main()
