"""Report all fixed accuracy and expansion outcomes, including failed measurement gates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

from build_imlo_report import summarize, write_csv

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    directory = args.results.resolve()
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((args.benchmark / "validation_plan.json").read_text(encoding="utf-8"))
    if file_hash(ROOT / "src" / "orderguard.py") != plan["detector_sha256"]:
        raise RuntimeError("frozen detector was changed")
    metrics = read_csv(directory / "expanded_metrics.csv")
    support = read_csv(directory / "output_support.csv")
    accuracy = read_csv(directory / "detector_accuracy_summary.csv")
    references = read_csv(directory / "reference_accuracy.csv")
    interval_accuracy = read_csv(directory / "interval_accuracy_summary.csv")
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    algorithms = set(plan["models"] + plan["baselines"])
    expected = {(s, a) for s in scenes for a in algorithms}
    if len(metrics) != len(expected) or {(r["scene_id"], r["algorithm"]) for r in metrics} != expected:
        raise RuntimeError("incomplete or duplicate expanded metrics")
    if len(support) != len(expected) or {(r["scene_id"], r["algorithm"]) for r in support} != expected:
        raise RuntimeError("incomplete or duplicate support diagnostics")
    if len(references) != len(scenes):
        raise RuntimeError("reference audit incomplete")
    summaries = []
    sensitivity = []
    for split in ("development", "heldout"):
        selected = [r for r in metrics if r["validation_split"] == split]
        summaries.extend({"split": split, **s} for s in summarize(selected, 12.5))
        for threshold in plan["threshold_sensitivity_ms"]:
            sensitivity.extend({"split": split, **s} for s in summarize(selected, threshold))
    write_csv(directory / "expanded_summary.csv", summaries)
    write_csv(directory / "expanded_threshold_sensitivity.csv", sensitivity)
    geometry_summary = []
    for variant in (0, 1, 2):
        selected = [r for r in metrics if int(r["geometry_variant"]) == variant]
        geometry_summary.extend({"geometry_variant": variant, **s} for s in summarize(selected, 12.5))
    write_csv(directory / "geometry_summary.csv", geometry_summary)
    by_support = defaultdict(list)
    seen = set()
    for row in support:
        key = (row["algorithm"], row["input_group"])
        if key in seen:
            continue
        seen.add(key)
        kind = "control" if scenes[row["scene_id"]]["input_identifiable"] else "ambiguous"
        by_support[(row["split"], row["algorithm"], kind)].append(row)
    support_summary = []
    for (split, algorithm, kind), rows in sorted(by_support.items()):
        support_summary.append({"split": split, "algorithm": algorithm, "kind": kind,
            "unique_inputs": len(rows),
            "both_intervals_available": sum(r["gap_support_low_ms"] != "" for r in rows),
            "order_sign_supported": sum(r["order_sign_supported"] == "True" for r in rows),
            "multiple_components_any_frame": sum(int(r["red_multiple_frames"]) > 0 or int(r["blue_multiple_frames"]) > 0 for r in rows),
            "missing_color_any_frame": sum(int(r["red_missing_frames"]) > 0 or int(r["blue_missing_frames"]) > 0 for r in rows)})
    write_csv(directory / "output_support_summary.csv", support_summary)
    # Verify execution provenance, not just existence of video filenames.
    neural = json.loads((args.benchmark / "neural_run_manifest.json").read_text(encoding="utf-8"))["runs"]
    if {(r["scene_id"], r["model"]) for r in neural} != {(s, a) for s in scenes for a in plan["models"]}:
        raise RuntimeError("neural run manifest incomplete")
    for run in neural:
        path = args.benchmark / run["scene_id"] / "outputs" / f"{run['model']}.mp4"
        if file_hash(path) != run["video_sha256"]:
            raise RuntimeError(f"neural output hash mismatch: {path}")
    for name in ("manifest.json", "validation_plan.json", "neural_run_manifest.json", "baseline_run_manifest.json"):
        shutil.copy2(args.benchmark / name, directory / name)
    def fmt(value, digits=2):
        return "산출 불가" if value in (None, "") else f"{float(value):.{digits}f}"
    lines = ["# 검출 정확도 / 확대 자극 검증 결과", "",
        "현재 검출기는 이번 강건성 검증을 통과하지 못했습니다. 깨끗한 참조 영상에서는 정확하지만 "
        "밝기 저하 / 짧은 소실 / 동일 밝기 이중상 조건에서 기준에 미달했습니다. "
        "본실험의 단독 측정 도구로 바로 사용하기 어렵다는 결과입니다.", "",
        "현재 검출기의 한계를 확인하는 검증입니다. 검출기 소스는 시험 전후 동일한 SHA256을 유지했습니다. "
        "새 기하 조건의 결과를 보고 검출기나 기준값을 조정하지 않았습니다.", "",
        f"정답 영상 {len(scenes)}개 / 서로 다른 입력 쌍 {len({s['input_group'] for s in scenes.values()})}개 / "
        f"5개 방식의 출력-정답 조합 {len(metrics)}개를 분석했습니다. 입력이 같은 정답 대안들은 독립 표본으로 세지 않았습니다.", "",
        "개발용은 기존 기하 조건, 검증용은 새 기하 조건 두 개입니다. 검증용 72개 정답 영상은 "
        "서로 다른 입력 쌍 16개에 해당합니다. 동작 / 배경 / 색 전체에 대한 일반화를 입증하는 대규모 검증은 아닙니다.", "",
        "## 1. 깨끗한 참조 영상", "",
    ]
    errors = [float(r[k]) for r in references for k in ("red_error_ms", "blue_error_ms") if r[k]]
    lines.append(f"{sum(r['within_one_frame'] == 'True' for r in references)}/{len(references)}개가 1프레임 미만 기준을 통과했습니다. "
                 f"평균 물체별 통과시간 오차는 {mean(errors):.3f} ms, 최대 {max(errors):.3f} ms였습니다.")
    lines += ["", "## 2. 정답 시간이 알려진 스트레스 시험", "",
        "각 새 기하 조건에 대해 정답이 알려진 궤적에 영상 변형을 가한 뒤 H264로 저장하고 다시 디코딩했습니다. "
        "스트레스 영상은 총 192개이며 그중 검증용은 128개입니다. 두 겹 영상은 단일 물체의 위치가 유일하지 않은 것으로, "
        "9프레임 소실은 통과 순간을 안정적으로 좁힐 수 없는 것으로 사전에 정의했습니다.", "",
        "| 검증 조건 | 측정 성공 | 평균 통과시간 오차 ms | 최대 오차 ms | 모호한 영상에서 시간값을 낸 비율 | 기준 통과 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in accuracy:
        if row["split"] == "heldout":
            false_rate = "해당 없음" if not row["false_accept_rate"] else f"{float(row['false_accept_rate']) * 100:.0f}%"
            lines.append(f"| {row['condition']} | {row['measured_cases']}/{row['cases']} | "
                         f"{fmt(row['crossing_mae_ms'])} | {fmt(row['crossing_max_error_ms'])} | {false_rate} | "
                         f"{'통과' if row['gate_pass'] == 'True' else '실패'} |")
    lines += ["", "검출 성공과 검출 정확도는 다릅니다. 짧은 소실 구간을 연결할 때의 오차와 두 겹 잔상을 "
        "하나의 중심으로 취급하는 실패를 별도로 보고합니다. 실패 사례를 제외해 정확도를 높여 제시하지 않았습니다.", "",
        "## 3. 확대 자극의 실제 알고리즘 비교", "",
        "| 방식 | 자극 유형 | 통과시간 산출 | 서로 다른 입력 수 | 평균 절대 출력 간격 ms | SSIM |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in summaries:
        if s["split"] == "heldout":
            lines.append(f"| {s['algorithm']} | {'등속 대조' if s['input_identifiable'] == 'True' else '입력 모호'} | "
                f"{s['valid_scenes']}/{s['truth_scenes']} | {s['unique_inputs']} | "
                f"{fmt(s['mean_abs_output_gap_ms_by_input'])} | {fmt(s['mean_ssim_descriptive'], 4)} |")
    lines += ["", "입력이 모호한 영상에는 정답 순서가 반대인 대안들이 같은 입력을 공유합니다. 한 출력이 쌍의 절반에 대해 "
        "틀리는 것은 구성상 필연일 수 있으므로 이를 새로운 알고리즘 오류의 발견으로 주장하지 않습니다. "
        "등속 대조군에서는 등속이라는 가정하에 정답 순서에 관한 입력 정보가 존재합니다.", "",
        "평균 출력 간격은 측정할 수 있었던 입력에 한정됩니다. 검출 실패 비율이 다른 모델들을 이 평균만으로 "
        "순위 매겨서는 안 됩니다. SSIM은 움직이지 않는 배경도 포함하므로 높은 값만으로 사건 순서의 보존을 입증하지 못합니다. "
        "기하 조건별 측정 성공과 간격은 geometry_summary.csv에 별도로 제공합니다.", "",
        "## 4. 실제 출력의 측정 가능성 교차 점검", "",
        "별도 연결요소 진단은 더 낮은 색 문턱과 물체 조각 분리를 사용합니다. 여러 물체 후보 / 색 소실 / "
        "모든 후보가 기준선을 지나기 전후의 시간 범위를 기록합니다. 이는 독립적인 정답 주석이 아닙니다. "
        "고정 반지름 / 단조 운동 / 후보 검출의 완전성을 가정한 진단이며, 확률적으로 보장된 신뢰구간도 아닙니다.", "",
        "| 방식 | 유형 | 입력 수 | 다중 후보가 있는 입력 | 색 소실이 있는 입력 | 진단상 순서 부호가 나온 입력 (미검증) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in support_summary:
        if s["split"] == "heldout":
            lines.append(f"| {s['algorithm']} | {s['kind']} | {s['unique_inputs']} | "
                         f"{s['multiple_components_any_frame']} | {s['missing_color_any_frame']} | {s['order_sign_supported']} |")
    lines += ["", "### 시간 범위 진단 자체의 추가 점검", "",
        "새 진단의 시간 범위도 정답이 알려진 스트레스 영상으로 교차 점검했습니다. "
        "범위가 산출됐다는 이유만으로 실제 시간을 포함한다고 가정하지 않았습니다. 이 추가 집계는 탐색적 교차 점검입니다.", "",
        "| 조건 | 두 실제 시간을 포함한 사례 / 전체 | 두 시간 범위 산출 | 평균 최대 범위 폭 ms |",
        "|---|---:|---:|---:|",
    ]
    for row in interval_accuracy:
        if row["split"] == "heldout" and row["both_true_times_contained_of_all"] != "":
            lines.append(f"| {row['condition']} | {row['both_true_times_contained_of_all']}/{row['cases']} | "
                         f"{row['intervals_available']}/{row['cases']} | {fmt(row['mean_max_width_ms'])} |")
    clean_intervals = next(r for r in interval_accuracy if r["split"] == "heldout" and r["condition"] == "clean")
    lines += ["", f"깨끗한 검증 영상에서도 두 실제 통과시간이 모두 범위 안에 든 것은 "
        f"{clean_intervals['both_true_times_contained_of_all']}/{clean_intervals['cases']}개뿐이었습니다. "
        "따라서 이 시간 범위 진단도 검증된 대체 검출기나 신뢰구간으로 사용할 수 없습니다. "
        "위의 진단상 순서 부호 통계는 탐색적 출력 특성 기록이며, 정확도 검증 결과로 해석하면 안 됩니다."]
    lines += ["", "## 해석과 남은 경계", "",
        "깨끗한 합성 참조 영상에서의 시간 검출 정확도와 스트레스 조건별 한계를 검증했습니다. "
        "이 결과만으로 변형된 신경망 출력에서 단일 통과시간이 정확하다거나, "
        "사람의 순서 오판을 예측한다고 결론낼 수 없습니다. 실제 출력의 전문가 독립 주석 / 사람 대상 검증은 수행하지 않았습니다.", "",
        "생성된 출력에서 물체가 소실되거나 둘로 나뉘면 단일 통과시간 자체가 정의되기 어려울 수 있습니다. "
        "이 경우 검출 문턱이나 소실 연결 길이를 유리하게 조정해 수치를 강제로 만드는 것은 적절하지 않습니다. "
        "다음 개발에서는 모호한 출력을 거절하는 규칙과 시간 범위를 먼저 개발용 자료에서 확정하고 새 검증 자료로 재검사해야 합니다.", "",
        "## 재현성", "",
        f"고정 검출기 SHA256: `{plan['detector_sha256']}`", "",
        "검증 계획 / 장면 명세 / 모델 실행 기록 / 원시 CSV / 스트레스 계획과 코드 해시는 함께 보관합니다. "
        "사용한 신경망은 구버전 ncnn-Vulkan 배포판이며 CAIN은 재귀 추론, 나머지는 직접 시간 질의입니다. "
        "알고리즘 구조만의 효과로 해석할 수 없습니다. AI가 코드 / 실행 / 집계 / 개발 기록을 지원했습니다. "
        "이 문서는 최종 제출 논문이 아닙니다.",
    ]
    (directory / "검증결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    held = [r for r in accuracy if r["split"] == "heldout" and r["false_accept_rate"] == ""]
    fig, (ax, cov) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2, 1]})
    labels = [r["condition"] for r in held]
    heights = [float(r["crossing_max_error_ms"]) if r["crossing_max_error_ms"] else 0 for r in held]
    ax.barh(labels, heights)
    for index, row in enumerate(held):
        if not row["crossing_max_error_ms"]:
            ax.text(.3, index, "No measurement", va="center")
    ax.axvline(12.5, linestyle="--", color="black", label="One frame (12.5 ms)")
    ax.set_xlabel("Maximum crossing-time error (ms), measured clips")
    ax.set_title("Fixed detector: held-out synthetic stress conditions")
    ax.legend(fontsize=8)
    cov.barh(labels, [float(r["coverage"]) * 100 for r in held], color="gray")
    cov.set_xlim(0, 105)
    cov.set_xlabel("Coverage (%)")
    cov.set_yticks([])
    fig.tight_layout()
    fig.savefig(directory / "detector_accuracy.png", dpi=180)
    plt.close(fig)
    files = []
    for folder in ("src", "tools", "tests"):
        files.extend((ROOT / folder).glob("*.py"))
    files.extend(directory.glob("*"))
    files.extend(ROOT / name for name in ("requirements.txt", "README.md", "VALIDATION_README.md",
                 "IMLO_development.md", "literature_scope.md", "research_protocol.md"))
    files = [p for p in files if p.is_file()]
    args.package.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.package, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("validation_package_manifest.json", json.dumps([
            {"file": p.relative_to(ROOT).as_posix(), "sha256": file_hash(p)} for p in files], indent=2))
    with ZipFile(args.package) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity failure")
    if args.package.stat().st_size > 150_000_000:
        raise RuntimeError("package exceeds 150MB")
    print(f"validated_combinations={len(metrics)} report={directory / '검증결과.md'} package_bytes={args.package.stat().st_size}")


if __name__ == "__main__":
    main()
