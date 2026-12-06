"""Audit the completed density experiment and distinguish source detector limits."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from build_imlo_report import write_csv
from run_density_followup import BASELINES, MODELS, ROOT, STRIDES
from run_neural_benchmark import sha256
from orderguard import probe_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    root = args.benchmark.resolve()
    read = lambda name: json.loads((root / name).read_text(encoding="utf-8"))
    plan, manifest, runs = read("freeze.json"), read("manifest.json"), read("run_manifest.json")["runs"]
    for relative, digest in plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError("frozen source changed")
    expected = {(s["scene_id"], stride, model) for s in manifest["scenes"] for stride in STRIDES for model in (*MODELS, *BASELINES)}
    keys = [(r["scene_id"], r["stride"], r["model"]) for r in runs]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError("incomplete/duplicate experiment records")
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    reference = []
    for scene in scenes.values():
        result = scene["reference_detection"]
        reference.append({"scene_id": scene["scene_id"], "accepted": result["accepted"],
            "order": result["order"], "generating_order": scene["first"] + "_first",
            "red_reason": result["red"]["reason"], "blue_reason": result["blue"]["reason"],
            "red_width_ms": (result["red"]["upper_seconds"] - result["red"]["lower_seconds"]) * 1000 if result["red"]["lower_seconds"] is not None else None,
            "blue_width_ms": (result["blue"]["upper_seconds"] - result["blue"]["lower_seconds"]) * 1000 if result["blue"]["lower_seconds"] is not None else None})
    rows, groups = [], defaultdict(list)
    for run in runs:
        if sha256(root / run["video"]) != run["video_sha256"]:
            raise ValueError("output hash mismatch")
        info = probe_video(root / run["video"])
        if (info.width, info.height, info.frame_count, info.fps) != (640, 360, 33, 80):
            raise ValueError("unexpected output dimensions/time grid")
        scene, result = scenes[run["scene_id"]], run["detection"]
        reference_ok = scene["reference_detection"]["accepted"]
        anchor = scene["density_inputs"][str(run["stride"])]["anchor_order"]
        if anchor != "unresolved_from_input" and anchor != scene["first"] + "_first":
            raise ValueError("anchor certification conflicts with generating scene")
        row = {"scene_id": scene["scene_id"], "stride": run["stride"], "model": run["model"],
            "reference_accepted": reference_ok, "output_accepted": result["accepted"],
            "anchor_order": anchor, "output_order": result["order"],
            "reference_supported_order_success": result["order"] == anchor if reference_ok and anchor != "unresolved_from_input" else None,
            "additional_rejection_after_interpolation": reference_ok and not result["accepted"],
            "reference_and_output_both_rejected": not reference_ok and not result["accepted"],
            "red_reason": result["red"]["reason"], "blue_reason": result["blue"]["reason"]}
        rows.append(row)
        groups[(run["stride"], run["model"])].append(row)
    summary = []
    for (stride, model), members in sorted(groups.items()):
        eligible = [r for r in members if r["reference_supported_order_success"] is not None]
        reasons = Counter(r[color + "_reason"] for r in members for color in ("red", "blue") if r[color + "_reason"] != "accepted")
        summary.append({"input_frames": 32 // stride + 1, "input_fps": 80 / stride, "model": model,
            "all_scenes": len(members), "accepted": sum(r["output_accepted"] for r in members),
            "reference_and_anchor_eligible": len(eligible),
            "order_success_on_eligible": sum(r["reference_supported_order_success"] is True for r in eligible),
            "additional_rejection_after_interpolation": sum(r["additional_rejection_after_interpolation"] for r in members),
            "reference_and_output_both_rejected": sum(r["reference_and_output_both_rejected"] for r in members),
            "rejected_object_reasons": json.dumps(dict(reasons), sort_keys=True)})
    write_csv(root / "reference_audit.csv", reference)
    write_csv(root / "failure_attribution.csv", rows)
    write_csv(root / "source_adjusted_summary.csv", summary)
    nref = sum(r["accepted"] for r in reference)
    lines = ["# 입력 밀도 후속 실험 / 원본 대비 해석", "", "분석일: 2026-11-02. 실제 사람의 새 응답은 추가하지 않았습니다.", "",
        f"계획한 {len(runs)}개 출력의 생성 기록과 파일 해시를 대조했습니다. 세 신경망 72개 / 단순 기준선 48개이며, 원본 장면은 8개입니다. 같은 장면을 반복한 영상들을 독립 표본으로 취급하지 않습니다.", "",
        f"보간하지 않은 원본에서도 고정 검출기가 두 색을 모두 수용한 것은 {nref}/8입니다. 나머지는 검출기 자체의 범위 폭 제한이므로 보간 모델의 오류로 돌릴 수 없습니다. 아래 조건부 결과와 8개 전체의 결과를 함께 제공합니다.", "",
        "| 입력 장수 | 모델 | 전체 수용 / 8 | 원본 측정 및 입력 순서 확인 가능 | 해당 조건에서 순서 일치 | 보간 후 추가 거절 |",
        "|---|---|---:|---:|---:|---:|"]
    for s in summary:
        lines.append(f"| {s['input_frames']} | {s['model']} | {s['accepted']} | {s['reference_and_anchor_eligible']} | {s['order_success_on_eligible']} | {s['additional_rejection_after_interpolation']} |")
    lines += ["", "입력 2장 조건에서 확인 가능한 순서의 분모가 0이면 순서 정확도는 계산하지 않습니다. 입력 5장/17장 조건의 순서 확인도 연속적이고 단조로운 운동 및 위치 여유라는 가정에 따른 것입니다.", "",
        "원본 측정 가능 조건은 실제 사람 주석이나 모델 출력으로 고른 조건이 아닙니다. 동일한 고정 검출기가 보간하지 않은 생성 원본에서 동작하는지 확인한 보조 분석입니다. 원본에서 측정 가능한 6개만 제시하고 전체 8개의 실패를 숨기지 않았습니다.", "",
        "순서 일치는 자동 검출값 기준입니다. 실제 신경망 출력에서의 물체 위치가 독립적인 사람 정답으로 검증되었다는 의미가 아닙니다. 반대로 추가 거절도 자동 검출기의 반응이며 인간이 반드시 판별하지 못한다는 뜻이 아닙니다.", "",
        "## 다음 연구 단계의 기준", "",
        "전체 조건의 사전 고정한 95% 기술 관문을 통과했는지는 summary.csv에서 확인합니다. 통과하지 않으면 본실험 준비가 끝났다고 표시하지 않습니다. 원본 자체의 거절과 보간 이후 추가 거절을 나눠 다음 개발의 대상을 정합니다.", "",
        "입력 밀도를 높인 효과만으로 학술적 신규성을 주장하지 않습니다. 현재 실험은 본래 질문인 보간 출력의 사건 순서 및 사람 오판 연구에 사용할 자극을 만들 수 있는지 확인하는 기술 단계입니다. 단일 판독자의 기존 결과는 이전 자료에 그대로 남아 있으며 이번 자동 결과로 대체하지 않습니다.", "",
        "재현: `python tools/run_density_followup.py --output benchmark-density-20261102`로 해시가 일치하는 완료 실행을 재사용합니다. `python tools/audit_density_followup.py --benchmark benchmark-density-20261102`로 본 검토와 CSV를 다시 생성합니다."]
    (root / "원본대비_해석.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"verified_output_files": len(runs), "reference_accepted": nref,
        "reference_total": len(reference), "max_anchor_pixel_difference": max(r["max_anchor_pixel_difference"] for r in runs)}, indent=2))


if __name__ == "__main__":
    main()
