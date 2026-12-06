"""Verify repaired dense outputs and two fresh-process repeatability checks."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from repair_cain_dense import ROOT, read, frame_array, quality
from run_neural_benchmark import sha256
from run_density_followup import MODELS, BASELINES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    root = args.benchmark.resolve()
    manifest, plan = read(root / "manifest.json"), read(root / "freeze.json")
    parent = Path(manifest["parent"])
    for relative, digest in plan["source_hashes"].items():
        if sha256(ROOT / relative) != digest:
            raise ValueError("frozen repair source changed")
    for relative, digest in plan["parent_hashes"].items():
        if sha256(parent / relative) != digest:
            raise ValueError("old experiment changed")
    for files in plan["model_hashes"].values():
        for relative, digest in files.items():
            if sha256(ROOT / "vendor" / relative) != digest:
                raise ValueError("model package changed")
    runs = read(root / "run_manifest.json")["runs"]
    old = {(r["scene_id"], r["model"]): r for r in read(parent / "run_manifest.json")["runs"] if r["stride"] == 2}
    expected = {(s["scene_id"], model) for s in manifest["scenes"] for model in (*MODELS, *BASELINES)}
    if len(runs) != 40 or {(r["scene_id"], r["model"]) for r in runs} != expected:
        raise ValueError("incomplete or duplicate repaired dataset")
    verified, midpoint_count = [], 0
    for run in runs:
        video = root / run["video"]
        if sha256(video) != run["video_sha256"]:
            raise ValueError("repaired video changed")
        directory = video.parent
        inputs = directory.parent / "input"
        if run["model"] == "neural_cain":
            checks = quality(video, inputs, directory / "frames")
            anchors = sorted(inputs.glob("*.png"))
            for i in range(16):
                pair = read(directory / "pair_logs" / f"pair_{i:02d}.json")
                if pair["input_sha256"] != [sha256(p) for p in anchors[i:i + 2]]:
                    raise ValueError("pair input mismatch")
                if pair["output_sha256"] != sha256(directory / "frames" / f"{2 * i + 2:08d}.png") or pair["returncode"] != 0:
                    raise ValueError("pair output mismatch")
                midpoint_count += 1
        else:
            if run["video_sha256"] != old[(run["scene_id"], run["model"])]["video_sha256"]:
                raise ValueError("unchanged model/baseline is no longer byte-identical")
            checks = quality(video, inputs)
        verified.append({"scene_id": run["scene_id"], "model": run["model"], "checks": checks})
    if midpoint_count != 128:
        raise ValueError("midpoint count mismatch")
    repeats = root / "repeatability"
    repeats.mkdir(exist_ok=True)
    rechecks = []
    # First chosen pair was black in v1; second tests a late pair in another scene.
    for scene_id, pair_index in ((manifest["scenes"][0]["scene_id"], 2), (manifest["scenes"][-1]["scene_id"], 15)):
        directory = root / scene_id / "stride_2/neural_cain"
        pair = read(directory / "pair_logs" / f"pair_{pair_index:02d}.json")
        output = repeats / f"{scene_id}_pair_{pair_index:02d}.png"
        command = list(pair["command"])
        command[command.index("-o") + 1] = str(output)
        result = subprocess.run(command, cwd=Path(command[0]).parent, capture_output=True, text=True, errors="replace", timeout=120)
        (repeats / f"{scene_id}.stdout.txt").write_text(result.stdout, encoding="utf-8")
        (repeats / f"{scene_id}.stderr.txt").write_text(result.stderr, encoding="utf-8")
        if result.returncode or not output.exists():
            raise ValueError("repeat inference failed")
        original = directory / "frames" / f"{2 * pair_index + 2:08d}.png"
        delta = np.abs(frame_array(output).astype(np.int16) - frame_array(original).astype(np.int16))
        rechecks.append({"scene_id": scene_id, "pair_index": pair_index, "max_pixel_difference": int(delta.max()),
            "mean_pixel_difference": float(delta.mean()), "returncode": result.returncode,
            "output_sha256": sha256(output), "command": command})
    repeatable = all(r["max_pixel_difference"] == 0 for r in rechecks)
    audit = {"verified_outputs": len(verified), "verified_new_midpoints": midpoint_count,
        "unchanged_outputs_reused_byte_exactly": 32, "native_and_decoded_cain_black_frames": 0,
        "all_cain_anchor_pixel_differences": 0, "repeatability_checks": rechecks,
        "repeatability_exact": repeatable, "checks": verified, "old_data_modified": False,
        "new_cain_human_annotations": 0, "human_validation_completed": False,
        "remaining_limit": "execution-path workaround; exact C++/driver defect not identified; sparse CAIN outputs not repaired"}
    (root / "repair_validation.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not repeatable:
        raise ValueError("fresh-process repeated outputs differ; inspect repeatability before claiming repair verified")
    status = read(root / "quality_status.json")
    status.update(status="dense_execution_repair_verified", repeatability_rechecks_completed=True,
        repeatability_exact=True, verification_file="repair_validation.json")
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        summaries = list(csv.DictReader(handle))
    neural = [r for r in summaries if r["model"] in MODELS]
    opposite = sum(int(r["opposite_orders"]) for r in neural)
    resolved = sum(int(r["input_order_matches"]) + int(r["opposite_orders"]) for r in neural)
    status.update(observed_neural_opposite_orders=opposite, resolved_neural_clips=resolved,
        psychological_main_experiment_ready=False)
    (root / "quality_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    lines = ["# CAIN 실행 정상화 / 검증 결과", "", "2026-11-02. 사람 판독 영상과 구분한 실행 수정판의 기술 기록입니다.", "",
        "## 수정 내용", "",
        "기존 CAIN 디렉터리 실행은 GPU0에서 처리 스레드를 줄여도 검은 프레임을 만들었습니다. GPU1 디렉터리 실행도 비정상 종료했습니다. 동일한 두 입력을 GPU0의 새 프로세스에서 개별 처리하면 검지 않은 출력이 나왔습니다. 이에 입력 쌍마다 별도 프로세스에서 CAIN 중간 프레임을 생성하도록 실행 방식을 바꿨습니다.", "",
        "연속 처리 경로와 개별 쌍 실행 경로 사이의 차이는 재현했지만, 정확한 C++ / 드라이버 결함은 규명하지 않았습니다. 해당 배포판과 장치 환경의 실행 문제를 우회한 것이며 CAIN 신경망의 구조나 가중치를 개선한 것이 아닙니다.", "",
        "사용한 단일 쌍 입력 방식은 [공식 구현의 실행 옵션](https://github.com/nihui/cain-ncnn-vulkan#usages)을 따릅니다. 실행파일 / 가중치 / 입력 / 검출기 해시는 기존과 같습니다. 문제 프레임을 원본이나 선형 혼합으로 채우지 않았습니다.", "",
        "## 완료한 검증", "",
        "- 입력 17장 / 2배 보간의 원본 장면 8개에서 CAIN 출력 8개를 새로 만들었습니다. 새 중간 프레임은 총 128개입니다.",
        "- CAIN의 원시 PNG 264개와 세 모델 / 두 기준선의 디코딩 프레임 1,320개에서 완전히 검은 프레임은 0개입니다.",
        "- 원시 CAIN 출력의 17개 입력 시점마다 원본 입력을 정확히 보존했습니다. 최대 픽셀 차이는 0입니다.",
        "- 40개 출력 모두 640x360 / 33프레임 / 80 fps이며, 파일 해시와 입력 쌍별 실행 기록을 확인했습니다.",
        "- RIFE / IFRNet / 두 기준선의 총 32개 출력은 기존 파일과 바이트가 같습니다. 비교 조건은 CAIN 실행 경로만 달라졌습니다.",
        "- 서로 다른 장면의 중간 프레임 두 개를 새 프로세스로 다시 계산했습니다. 두 경우 모두 원래 수정판과 최대 픽셀 차이 0으로 일치했습니다.", "",
        "이 검사는 완전한 영상 품질 보증이나 사람에 대한 지각적 무깜빡임 검증이 아닙니다. 이번에 관찰한 검은 생성 프레임 문제와 시간축 / 입력 보존 / 반복 실행을 확인한 것입니다.", "",
        "## 정상화 후 자동 비교", "",
        "모든 행은 동일한 8개 장면입니다. 세 신경망의 영상 24개가 서로 독립적인 장면 24개라는 뜻은 아닙니다.", "",
        "| 모델 | 두 물체 측정 수용 | 입력 순서와 일치 | 반대 순서 확정 | 생성 원본 시각과 자동 시간값의 최대 차이 (ms) |",
        "|---|---:|---:|---:|---:|"]
    for row in summaries:
        difference = row["max_reference_time_difference_ms"]
        rendered = f"{float(difference):.2f}" if difference else "측정 없음"
        lines.append(f"| {row['model']} | {row['accepted']}/8 | {row['input_order_matches']}/8 | {row['opposite_orders']} | {rendered} |")
    lines += ["", "생성 원본 시각과의 차이는 자동 검출값의 기술 비교입니다. 출력 자체의 사건 시각에 대한 독립적인 사람 정답 검증이나 검출기의 정확도와 같지 않습니다. 거절한 영상을 순서 정답으로 세지 않았습니다. 입력 순서는 연속적이고 단조로운 운동 가정하에서 실제 입력 위치로 구분한 것입니다.", "",
        "이전 CAIN 4/8은 검은 프레임이 포함된 무효 실행의 수치입니다. 이번 값과 대비해 모델 성능이 향상됐다고 주장하지 않습니다.", "", "## 연구 진행 판단", ""]
    if opposite == 0:
        lines += [f"수정판의 세 신경망에서 순서를 확정한 {resolved}개 영상 중 입력과 반대인 순서는 0건입니다. 현재의 단순 배경 / 두 도형 / 80 ms 사건 간격 / 2배 보간 조건에서는 원래 목표로 한 사건 순서 반전 현상을 확보하지 못했습니다.", "",
            "따라서 현 상태로 보간이 만든 반전이 사람의 고신뢰 오판을 예측한다는 본실험으로 바로 넘어가지 않습니다. 오류가 있다고 전제한 실험이나 사람 응답을 보고 유리한 자극만 고르는 방식으로 진행하지 않습니다. 더 어려운 장면을 조사한다면 출력 생성 전에 전체 조건과 분석 방법을 고정한 별도 탐색 단계가 필요합니다."]
    else:
        lines += [f"입력과 반대인 자동 순서는 {opposite}건입니다. 자동 판정만으로 실제 반전으로 확정하지 않고 해당 출력의 독립적인 시간 주석을 우선 확인해야 합니다."]
    lines += ["", "## 보존과 미완료 사항", "",
        "기존 영상 / 예측값 / 두 묶음의 실제 사람 완료 파일은 그대로 보존했습니다. RIFE / IFRNet 출력은 이전과 바이트가 같지만, 새 CAIN 출력은 영상 내용이 달라 기존 CAIN 판독을 정답으로 이전하지 않았습니다. 새 CAIN 출력에 대한 사람 판독은 0건입니다.", "",
        "이번 수정 범위는 입력 17장의 2배 보간 조건입니다. 기존 입력 2장 / 5장의 CAIN 결과는 정상화하지 않았으므로 성능 해석 보류 상태를 유지합니다. 이 8개 장면은 이미 관찰한 자료의 실행 수정판으로 새 독립 홀드아웃이 아닙니다.", "",
        "`freeze.json` / `run_manifest.json` / `repair_validation.json` / 입력 쌍별 `pair_logs`에 입력과 모델 해시, 명령, 실행 시간, 원시 출력, 반복 검증을 남겼습니다. 재현은 `python tools/repair_cain_dense.py --output benchmark-density-repaired-20261102` 및 `python tools/audit_cain_repair.py --benchmark benchmark-density-repaired-20261102`로 수행합니다. 완료 출력은 해시 확인 뒤 재사용합니다."]
    (root / "CAIN_정상화_검증결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k not in ("checks", "repeatability_checks")}, indent=2))


if __name__ == "__main__":
    main()
