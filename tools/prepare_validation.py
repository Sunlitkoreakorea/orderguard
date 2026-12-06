"""Freeze a modest expanded test design before running any model outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from generate_benchmark import build_scenes, generate_scene, verify_ambiguity_pairs
from evaluate_benchmark_outputs import input_group

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output directory; frozen validation data must not be overwritten")
    args.output.mkdir(parents=True)
    scenes = [s for s in build_scenes(variants=3, include_controls=True)
              if not s.input_identifiable or (s.gap_ms == 80 and not s.textured_background)]
    plan = {
        "version": "orderguard-validation-20261102-v1",
        "purpose": "accuracy audit of the unchanged detector and synthetic geometry expansion",
        "selection": "3 geometry variants; all ambiguous cases; constant-speed controls at 80ms without texture",
        "scene_count": len(scenes), "expected_unique_input_groups": 24,
        "development_geometry_variants": [0], "heldout_geometry_variants": [1, 2],
        "crossing_error_threshold_ms": 12.5, "coverage_gate": 0.95,
        "ambiguity_false_accept_gate": 0.05,
        "threshold_sensitivity_ms": [0, 6.25, 12.5, 25],
        "models": ["neural_rife_v46", "neural_ifrnet_gopro", "neural_cain"],
        "baselines": ["baseline_nearest", "baseline_blend"],
        "detector_sha256": digest(ROOT / "src" / "orderguard.py"),
        "generator_sha256": digest(ROOT / "tools" / "generate_benchmark.py"),
        "runner_sha256": digest(ROOT / "tools" / "run_neural_benchmark.py"),
        "limitations": ["synthetic data only", "no independent human annotations of generated outputs",
                        "controls informative only under a constant-velocity assumption",
                        "all heldout outcomes must be reported without selecting favorable clips"],
    }
    (args.output / "validation_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    records = []
    for scene in scenes:
        record = generate_scene(scene, args.output)
        variant = int(scene.ambiguity_pair.split("_", 1)[0][1:])
        record["geometry_variant"] = variant
        record["validation_split"] = "development" if variant == 0 else "heldout"
        record["input_group"] = input_group(record)
        records.append(record)
        if len(records) % 12 == 0:
            print(f"generated={len(records)}/{len(scenes)}", flush=True)
    verify_ambiguity_pairs(records)
    groups = {}
    for record in records:
        group = record["input_group"]
        split = record["validation_split"]
        if group in groups and groups[group] != split:
            raise RuntimeError("input group leaked across development/heldout split")
        groups[group] = split
    if len(groups) != plan["expected_unique_input_groups"]:
        raise RuntimeError(f"unexpected input count: {len(groups)}")
    manifest = {"benchmark_version": plan["version"], "scene_count": len(records),
                "paired_endpoints_identical": True, "scenes": records}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"frozen scenes={len(records)} unique_inputs={len(groups)} benchmark={args.output}")


if __name__ == "__main__":
    main()
