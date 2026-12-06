"""Frozen input-density diagnostic, separate from the first human annotation set."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

from generate_benchmark import build_scenes, generate_scene
from run_neural_benchmark import MODELS, encode_video, run_process, sha256
from build_imlo_report import write_csv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from guarded_detector import Policy, evaluate_frames, evaluate_video, observe

STRIDES = (32, 8, 2)
BASELINES = ("baseline_nearest", "baseline_blend")


def input_order(frames, indices, scene):
    """Certify order from strict anchor signs, assuming continuous monotone motion.

    A shared anchor can strictly separate crossings if red is already across
    and blue is still before the line, including the pixel-margin allowance.
    No analytic latent crossing times are used here.
    """
    brackets = {}
    target = scene["finish_x"] - scene["direction"] * scene["object_radius"]
    margin = Policy().pixel_margin
    for color in ("red", "blue"):
        before = None
        for index in indices:
            observation = observe(frames[index], color, scene["object_radius"])
            if observation.center_x is None:
                return "unresolved_from_input"
            progress = scene["direction"] * (observation.center_x - target)
            if progress < -margin:
                before = index
            elif progress > margin and before is not None:
                brackets[color] = (before, index)
                break
        if color not in brackets:
            return "unresolved_from_input"
    red, blue = brackets["red"], brackets["blue"]
    if red[1] <= blue[0]:
        return "red_first"
    if blue[1] <= red[0]:
        return "blue_first"
    return "unresolved_from_input"


def native_frames(package, spec, inputs, stride, work):
    count = len(list(inputs.glob("*.png")))
    expected = (count - 1) * stride + 1
    if stride not in STRIDES or expected != 33:
        raise ValueError("unexpected input timing grid")
    if spec["strategy"].startswith("direct_"):
        raw = work / "raw"
        raw.mkdir(parents=True)
        seconds = run_process([str(package / spec["executable"]), "-i", str(inputs),
            "-o", str(raw), "-n", str(count * stride), "-m", str(package / spec["model"]),
            "-j", "1:2:2"], package)
        paths = sorted(raw.glob("*.png"))
        if len(paths) != count * stride:
            raise RuntimeError("directory-mode output count mismatch")
        # Directory mode pads the final input interval. Retain closed [0, .4] only.
        frames = work / "frames"
        frames.mkdir()
        for i, path in enumerate(paths[:expected], 1):
            shutil.copy2(path, frames / f"{i:08d}.png")
        return frames, seconds
    current, seconds = inputs, 0.0
    for level in range(stride.bit_length() - 1):
        output = work / f"level_{level + 1}"
        output.mkdir(parents=True)
        seconds += run_process([str(package / spec["executable"]), "-i", str(current),
            "-o", str(output), "-m", str(package / spec["model"]), "-j", "1:2:2"], package)
        paths = sorted(output.glob("*.png"))
        if len(paths) != 2 * len(list(current.glob("*.png"))):
            raise RuntimeError("midpoint output count mismatch")
        if sha256(paths[-1]) != sha256(paths[-2]):
            raise RuntimeError("unexpected nonduplicated midpoint padding")
        paths[-1].unlink()
        current = output
    if len(list(current.glob("*.png"))) != expected:
        raise RuntimeError("midpoint time grid mismatch")
    return current, seconds


def baseline_frames(inputs, stride, mode, output):
    images = [Image.open(p).convert("RGB") for p in sorted(inputs.glob("*.png"))]
    output.mkdir(parents=True)
    for i in range(33):
        left, offset = divmod(i, stride)
        right = min(left + 1, len(images) - 1)
        if mode == "baseline_nearest":
            image = images[right if offset * 2 >= stride else left]
        else:
            image = Image.blend(images[left], images[right], offset / stride)
        image.save(output / f"{i + 1:08d}.png")
    return output


def prepare(root, vendor):
    if root.exists():
        plan = json.loads((root / "freeze.json").read_text(encoding="utf-8"))
        for relative, digest in plan["source_hashes"].items():
            if sha256(ROOT / relative) != digest:
                raise ValueError("frozen source changed: " + relative)
        return json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    selected = [s for s in build_scenes(variants=9) if
        int(s.ambiguity_pair.split("_", 1)[0][1:]) in (7, 8)
        and s.gap_ms == 80 and not s.textured_background and s.motion_profile == "asymmetric"]
    assert len(selected) == 8
    sources = ["src/guarded_detector.py", "tools/generate_benchmark.py", "tools/run_density_followup.py"]
    model_hashes = {}
    for name, spec in MODELS.items():
        package = vendor / spec["package"]
        model_hashes[name] = {str(p.relative_to(vendor)): sha256(p) for p in
            [package / spec["executable"], *sorted((package / spec["model"]).glob("*"))] if p.is_file()}
    root.mkdir(parents=True)
    plan = {"version": "density-followup-v1", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "role": "technical feasibility diagnostic, not a confirmatory human-effect study",
        "geometries": [7, 8], "strides_at_80fps": STRIDES, "scene_count": 8,
        "models": list(MODELS), "baselines": BASELINES, "policy": asdict(Policy()),
        "source_hashes": {p: sha256(ROOT / p) for p in sources}, "model_hashes": model_hashes,
        "scenes": [asdict(s) for s in selected],
        "candidate_gate": {"neural_joint_acceptance": .95, "input_supported_order_agreement_over_all_scenes": .95},
        "gate_purpose": "assess readiness of a whole density condition, never pick favorable clips",
        "constraints": ["same analytic scene across densities; full 33-frame / 80fps output",
            "stratify order evaluation by anchor-supported order under continuous monotone motion",
            "report all failures; no policy tuning on this followup", "no new human responses generated"]}
    (root / "freeze.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    scenes = []
    for scene in selected:
        record = generate_scene(scene, root)
        record["geometry_variant"] = int(scene.ambiguity_pair.split("_", 1)[0][1:])
        frames = np.array([np.array(Image.open(root / scene.scene_id / "ground_truth" / f"frame_{i:03d}.png")) for i in range(33)])
        record["reference_detection"] = evaluate_frames(frames, fps=80, finish_x=scene.finish_x,
            radius=scene.object_radius, direction=scene.direction)
        record["density_inputs"] = {}
        for stride in STRIDES:
            directory = root / scene.scene_id / f"stride_{stride}" / "input"
            directory.mkdir(parents=True)
            indices = list(range(0, 33, stride))
            for i, frame_index in enumerate(indices, 1):
                shutil.copy2(root / scene.scene_id / "ground_truth" / f"frame_{frame_index:03d}.png", directory / f"{i:08d}.png")
            record["density_inputs"][str(stride)] = {"indices": indices,
                "sha256": [sha256(p) for p in sorted(directory.glob("*.png"))],
                "anchor_order": input_order(frames, indices, record)}
        scenes.append(record)
    manifest = {"scenes": scenes, "target_fps": 80, "frame_count": 33}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def summarize(root, manifest, records):
    lookup = {s["scene_id"]: s for s in manifest["scenes"]}
    rows = []
    for record in records:
        scene, result = lookup[record["scene_id"]], record["detection"]
        anchor_order = scene["density_inputs"][str(record["stride"])]["anchor_order"]
        supported = anchor_order in ("red_first", "blue_first")
        resolved = result["order"] in ("red_first", "blue_first")
        row = {"scene_id": scene["scene_id"], "model": record["model"], "stride": record["stride"],
            "input_fps": 80 / record["stride"], "input_frames": 32 // record["stride"] + 1,
            "anchor_order": anchor_order, "accepted": result["accepted"], "output_order": result["order"],
            "input_supported_order_match": result["order"] == anchor_order if supported else None,
            "resolved_order_reversal": result["order"] != anchor_order if supported and resolved else None,
            "gap_estimate_ms": result["gap_estimate_ms"], "red_reason": result["red"]["reason"],
            "blue_reason": result["blue"]["reason"], "max_anchor_pixel_difference": record["max_anchor_pixel_difference"],
            "input_key": record["input_key"], "video_sha256": record["video_sha256"]}
        for color in ("red", "blue"):
            pred = result[color]
            truth = scene[f"{color}_crossing_time"] - scene["start_time"]
            row[f"{color}_reference_time_error_ms"] = abs(pred["estimate_seconds"] - truth) * 1000 if pred["accepted"] else None
            row[f"{color}_reference_in_bounds"] = pred["lower_seconds"] - 1e-9 <= truth <= pred["upper_seconds"] + 1e-9 if pred["accepted"] else None
        rows.append(row)
    write_csv(root / "comparison.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["stride"], row["model"])].append(row)
    summaries = []
    for (stride, model), members in sorted(groups.items()):
        supported = [r for r in members if r["anchor_order"] != "unresolved_from_input"]
        agreement = sum(r["input_supported_order_match"] is True for r in supported)
        accepted = sum(r["accepted"] for r in members)
        errors = [r[f"{c}_reference_time_error_ms"] for r in members for c in ("red", "blue") if r[f"{c}_reference_time_error_ms"] is not None]
        summaries.append({"stride": stride, "input_fps": 80 / stride, "model": model, "scenes": len(members),
            "distinct_input_sequences": len({r["input_key"] for r in members}), "accepted_clips": accepted,
            "input_supported_clips": len(supported), "input_supported_order_matches": agreement,
            "resolved_reversals_on_supported_inputs": sum(r["resolved_order_reversal"] is True for r in members),
            "candidate_gate_passed": len(members) == 8 and accepted / 8 >= .95 and agreement / 8 >= .95,
            "max_reference_time_error_ms": max(errors) if errors else None,
            "all_accepted_reference_times_in_bounds": all(r[f"{c}_reference_in_bounds"] for r in members for c in ("red", "blue") if r[f"{c}_reference_in_bounds"] is not None) if errors else None})
    write_csv(root / "summary.csv", summaries)
    report = ["# 입력 프레임 밀도 후속 진단", "", "기존 첫 사람 판독과 별개인 새 기술 진단입니다. 사람의 새 응답은 수집하지 않았습니다.", "",
        "새 기하 조건 7/8에서 8개 장면을 고정하고 2장 / 5장 / 17장 입력을 비교했습니다. 출력은 모두 33장 / 80 fps입니다. 검출기 설정은 수정하지 않았습니다.", "",
        "| 입력 fps | 모델 | 완료 장면 | 수용 | 입력에서 순서 확인 가능 | 입력 순서와 일치 | 반대 순서 확정 | 기술 관문 |",
        "|---|---|---:|---:|---:|---:|---:|---|"]
    for s in summaries:
        report.append(f"| {s['input_fps']:g} | {s['model']} | {s['scenes']} | {s['accepted_clips']} | {s['input_supported_clips']} | {s['input_supported_order_matches']} | {s['resolved_reversals_on_supported_inputs']} | {'통과' if s['candidate_gate_passed'] else '미통과'} |")
    report += ["", "## 해석의 범위", "",
        "입력 순서 확인 가능은 연속적이고 단조로운 운동 및 고정된 색/반지름 가정에서, 실제 입력 프레임의 두 물체 위치가 사건 순서를 구분한다는 뜻입니다. 희소한 입력에서 이 조건이 충족되지 않으면 생성 원본과의 차이를 복원 실패율로 해석하지 않습니다.", "",
        "반대 순서 확정은 고정된 자동 검출기 기준이며 독립적인 사람 판독으로 확인된 오류가 아닙니다. 원본 통과 시각과의 차이도 합성 생성 원본에 대한 기술 진단이지, 출력의 실제 물체 위치에 관한 독립 정답 검증을 대신하지 않습니다.", "",
        "같은 장면을 입력 밀도와 모델별로 반복했습니다. 원본 장면 8개와 영상 수를 구분하고, 희소 입력이 동일한 반대 정답 장면은 독립 입력으로 중복 집계하지 않습니다. distinct_input_sequences를 summary.csv에 함께 기록했습니다.", "",
        "기술 관문은 각 모델/밀도 조건 전체에서 95% 이상 수용 및 입력 순서와 일치하는 것입니다. 8개 장면에서는 사실상 8/8이 필요하며 일반 성능의 통계적 보장이 아닙니다. 통과한 장면만 골라 전체 성능을 주장하지 않습니다.", "",
        "입력 밀도를 높여 문제가 줄어드는 것은 자극 제작의 실행 가능성 점검입니다. 그 자체를 새로운 심리 현상이나 신규 보간 알고리즘의 발견으로 주장하지 않습니다. 사람의 오판 예측 연구는 아직 별도 단계입니다.", "",
        "freeze.json은 출력 생성 전 설정/소스/모델 해시, manifest.json은 입력/원본, run_manifest.json은 실행 시간/출력 해시/수용 및 거절 이유를 보존합니다. native anchor 픽셀 차이도 기록하며 원본 영상에 이중상이나 소실을 사후 추가하지 않았습니다."]
    (root / "결과보고.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root, vendor = args.output.resolve(), args.vendor.resolve()
    manifest = prepare(root, vendor)
    if args.prepare_only:
        print(f"prepared={len(manifest['scenes'])} scenes")
        return
    plan = json.loads((root / "freeze.json").read_text(encoding="utf-8"))
    for paths in plan["model_hashes"].values():
        for relative, digest in paths.items():
            if sha256(vendor / relative) != digest:
                raise ValueError("model package changed")
    log = root / "run_manifest.json"
    records = json.loads(log.read_text(encoding="utf-8"))["runs"] if log.exists() else []
    existing = {(r["scene_id"], r["stride"], r["model"]): r for r in records}
    cache = {}
    for record in records:
        path = root / record["video"]
        if sha256(path) != record["video_sha256"]:
            raise ValueError("completed video changed")
        cache[(record["model"], record["stride"], record["input_key"])] = record
    for scene in manifest["scenes"]:
        for stride in STRIDES:
            inputs = root / scene["scene_id"] / f"stride_{stride}" / "input"
            info = scene["density_inputs"][str(stride)]
            if [sha256(p) for p in sorted(inputs.glob("*.png"))] != info["sha256"]:
                raise ValueError("input sequence changed")
            input_key = ":".join(info["sha256"])
            for model in (*MODELS, *BASELINES):
                if (scene["scene_id"], stride, model) in existing:
                    continue
                directory = inputs.parent / model
                directory.mkdir(exist_ok=True)
                video = directory / "output.mp4"
                cached = cache.get((model, stride, input_key))
                record = {"scene_id": scene["scene_id"], "stride": stride, "model": model, "input_key": input_key}
                if cached:
                    shutil.copy2(root / cached["video"], video)
                    record.update(inference_seconds=None, reused_from_scene=cached["scene_id"],
                        max_anchor_pixel_difference=cached["max_anchor_pixel_difference"])
                else:
                    work = directory / f"attempt_{time.time_ns()}"
                    work.mkdir()
                    if model in MODELS:
                        spec = MODELS[model]
                        frames, seconds = native_frames(vendor / spec["package"], spec, inputs, stride, work)
                    else:
                        frames, seconds = baseline_frames(inputs, stride, model, work / "frames"), 0.0
                    paths = sorted(frames.glob("*.png"))
                    if len(paths) != 33:
                        raise RuntimeError("unexpected output frame count")
                    differences = [int(np.abs(np.array(Image.open(paths[i]), dtype=np.int16) -
                        np.array(Image.open(p), dtype=np.int16)).max()) for i, p in zip(info["indices"], sorted(inputs.glob("*.png")))]
                    record.update(inference_seconds=seconds, max_anchor_pixel_difference=max(differences))
                    encode_video(frames, video, 80)
                result = evaluate_video(video, finish_x=scene["finish_x"], radius=scene["object_radius"], direction=scene["direction"])
                record.update(video=video.relative_to(root).as_posix(), video_sha256=sha256(video), detection=result)
                records.append(record)
                cache[(model, stride, input_key)] = record
                log.write_text(json.dumps({"runs": records}, indent=2), encoding="utf-8")
                print(f"completed={len(records)}/120 scene={scene['scene_id']} stride={stride} model={model} order={result['order']}", flush=True)
    summarize(root, manifest, records)
    print(f"DONE scenes=8 neural_outputs=72 baseline_outputs=48 total={len(records)}")


if __name__ == "__main__":
    main()
