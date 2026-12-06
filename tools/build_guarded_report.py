from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    directory = ROOT / "results/guarded-v2"
    frozen = json.loads((ROOT / "benchmark-guarded-v2-holdout/freeze.json").read_text(encoding="utf-8"))
    if frozen["detector_sha256"] != sha(ROOT / "src/guarded_detector.py"):
        raise RuntimeError("guarded detector changed after holdout freeze")
    previous = json.loads((ROOT / "benchmark-validation-20261102/validation_plan.json").read_text(encoding="utf-8"))
    if previous["detector_sha256"] != sha(ROOT / "src/orderguard.py"):
        raise RuntimeError("legacy detector was altered")
    rows = read(directory / "holdout/summary.csv")
    models = read(directory / "models/guarded_model_summary.csv")
    status = json.loads((directory / "annotation/human_validation_status.json").read_text(encoding="utf-8"))
    if status["completed_human_reviews"] != 0:
        raise RuntimeError("use completed human analysis results instead of the pending-review report")
    def fmt(value): return "산출 불가" if value == "" else f"{float(value):.2f}"
    guarded = {r["condition"]: r for r in rows if r["method"] == "guarded_v2"}
    legacy = {r["condition"]: r for r in rows if r["method"] == "legacy"}
    lines = ["# 검출기 개선과 독립 주석 준비 결과", "",
        "이중상 거절 / 소실 구간의 넓은 시간 범위에 대한 점 추정 보류를 구현했습니다. "
        "새 합성 영상에서 검증을 마쳤고, 실제 신경망 출력의 독립 사람 주석은 검토자 두 분의 완료 파일을 기다리고 있습니다. "
        "독립 주석 검증을 완료한 상태는 아닙니다.", "",
        "## 개선 내용", "",
        "1. 색 후보들을 연결요소로 분리하고 두 후보의 대비 질량이 비슷하면 이중상으로 거절합니다.",
        "2. 위치 여유 1.5 px를 적용해 확실히 통과 전/후인 시간 범위를 구합니다. 폭이 25 ms를 넘으면 시간값을 내지 않습니다.",
        "3. 두 물체의 시간 범위가 겹치면 순서를 불확정으로 보고합니다.",
        "4. 기존 검출기 소스와 지난 검증 결과는 재현할 수 있도록 보존했습니다.", "",
        "범위는 고정 반지름 / 단조 운동 / 후보 검출의 완전성 / 위치 여유가 충분하다는 가정을 갖습니다. "
        "확률적으로 보장된 신뢰구간은 아닙니다. 모호한 영상의 내용을 복원했다고 주장하지 않습니다.", "",
        "## 새 합성 검증", "",
        "이전에 본 192개 스트레스 영상은 전부 개발 자료로 취급했습니다. 개선판의 설정과 소스를 고정한 뒤 "
        "새 기하 조건 4종류 / 32개 궤적에 8가지 변형을 적용한 256개 영상을 만들었습니다. "
        "이 결과를 보고 설정을 수정하지 않았습니다. 같은 궤적의 변형들을 독립 현장 표본으로 취급하면 안 됩니다.", "",
        "| 조건 | 기존 시간값 산출 | 개선판 시간값 산출 | 개선판 산출 사례의 최대 시간 오차 ms |",
        "|---|---:|---:|---:|",
    ]
    for condition in guarded:
        old, new = legacy[condition], guarded[condition]
        lines.append(f"| {condition} | {old['accepted']}/{old['cases']} | {new['accepted']}/{new['cases']} | {fmt(new['max_point_error_ms'])} |")
    lines += ["", "이중상 32개에서 기존 검출기는 모두 시간값을 냈고, 개선판은 모두 거절했습니다. "
        "3프레임 / 9프레임 소실도 개선판은 전부 측정을 보류했습니다. 이는 소실 내용을 정확히 복원한 성과가 아니라 "
        "근거가 부족한 시간값을 내지 않도록 한 결과입니다.", "",
        "개선판이 산출한 사례에서는 최대 물체별 시간 오차가 10 ms였고, 두 실제 통과시간이 모두 출력 범위 안에 들었습니다. "
        "산출하지 못한 사례를 0오차로 계산하지 않았습니다. 깨끗한 영상의 산출 비율은 28/32 = 87.5%로, "
        "기존의 95% 산출 기준에는 미달합니다. 약한 잔상에서는 20/32 = 62.5%만 산출했습니다. "
        "따라서 정확도와 측정 가능 범위가 모두 해결된 완성 검출기로 소개할 수 없습니다.", "",
        "## 실제 신경망 출력에 적용", "",
        "서로 다른 모델-입력 조합 72개에 개선판을 적용했습니다. 정답 대안을 포함한 기록은 324행입니다. "
        "아래 표는 산출 여부이며, 독립 주석에 대한 정확도나 오수용률이 아닙니다.", "",
        "| 모델 | 서로 다른 출력 | 두 시간값 산출 | 범위로 순서가 구분됨 | 측정 보류 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in models:
        lines.append(f"| {row['model']} | {row['distinct_outputs']} | {row['accepted']} | {row['resolved_order']} | {row['unmeasurable']} |")
    lines += ["", "## 두 사람의 독립 주석", "",
        "세 모델 / 기하 조건 3종류 / 모호 입력과 등속 대조군의 각 층에서 2개씩 고정 난수로 뽑아 "
        "실제 출력 36개를 마련했습니다. 각 검토자는 빨강과 파랑 72개 물체를 판독합니다. "
        "선정은 개선판 결과가 좋은 영상을 고르는 방식이 아니며, 모델 이름 / 자동 예측 / 실제 정답 대안은 판독 화면에 제공하지 않습니다.", "",
        "검토자에게는 annotation/reviewer_packet.zip만 전달합니다. 압축을 풀어 index.html을 열고 "
        "서로 다른 ID로 각자 판독합니다. 완료 JSON 파일 두 개를 받으면 analyze_human_annotations.py로 "
        "범주 일치도 / Cohen kappa / 합의상 측정 불가인 경우의 오수용률 / 시간 범위에 대한 오차 상하한을 계산합니다. "
        "사람의 프레임 범위를 정확한 소수점 정답으로 치환하지 않습니다. 불일치는 추가 판정 대상으로 남깁니다.", "",
        "현재 완료된 사람 주석: 0개. 실제 판독자 간 일치도와 실제 출력에 대한 독립 정확도는 아직 계산하지 않았습니다. "
        "자동화 브라우저 시험에서 만든 가상 파일은 is_test=true이며 분석기가 거절하는 것을 확인했습니다.", "",
        "## 재현과 검증", "",
        "Python 자동 테스트 29개가 통과했습니다. 별도 Edge 자동화 세션에서 프레임 이미지 표시 / 색별 기록 / "
        "미완료 내보내기 차단 / 중간 저장 / 이어하기 / 완료 내보내기를 확인했습니다. "
        "자동화 시험 답안은 실제 사람 데이터가 아닙니다.", "",
        f"개선판 고정 SHA256: `{frozen['detector_sha256']}`", "",
        "GUARDED_REVIEW_README.md에 실행 명령과 검토자 안내가 있습니다. 원시 합성 동영상과 외부 모델 가중치는 "
        "연구자용 소스 ZIP에서 제외했으며, 재생성 코드 / 고정 계획 / 결과 CSV / 검토자용 원본 디코딩 프레임은 포함합니다. "
        "이 자료는 개발 기록이며 최종 제출 논문이 아닙니다.",
    ]
    (directory / "개선_검증결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "benchmark-guarded-v2-holdout/freeze.json", directory / "holdout_freeze.json")
    shutil.copy2(ROOT / "benchmark-guarded-v2-holdout/cases.json", directory / "holdout_cases.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conditions = list(guarded)
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, mapping, label in ((-.18, legacy, "Legacy"), (.18, guarded, "Guarded v2")):
        ax.barh([i + offset for i in range(len(conditions))], [float(mapping[c]["coverage"]) * 100 for c in conditions], height=.34, label=label)
    ax.set_yticks(range(len(conditions)), conditions)
    ax.set_xlabel("Point estimates produced (%)")
    ax.set_title("New synthetic geometries: lower production is intended for ambiguous / missing events")
    ax.set_xlim(0, 105)
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "guarded_coverage.png", dpi=180)
    plt.close(fig)
    files = []
    for folder in ("src", "tools", "tests", "annotation-template"):
        files.extend(p for p in (ROOT / folder).glob("*") if p.is_file() and p.suffix in (".py", ".js", ".html", ".css"))
    for folder in ("development", "holdout", "models"):
        files.extend(p for p in (directory / folder).glob("*") if p.is_file())
    files.extend(directory / name for name in ("개선_검증결과.md", "guarded_coverage.png", "holdout_freeze.json", "holdout_cases.json"))
    files.extend(directory / "annotation" / name for name in ("reviewer_packet.zip", "public_manifest.json", "private_mapping.json", "machine_predictions.json", "predictions_lock.json", "human_validation_status.json"))
    files.extend(ROOT / name for name in ("GUARDED_REVIEW_README.md", "README.md", "requirements.txt", "IMLO_development.md", "VALIDATION_README.md"))
    files = [p for p in files if p.is_file()]
    destination = ROOT / "deliverables/OrderGuard_guarded_v2_researcher.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("package_manifest.json", json.dumps([{ "file": p.relative_to(ROOT).as_posix(), "sha256": sha(p)} for p in files], indent=2))
    with ZipFile(destination) as archive:
        if archive.testzip() is not None: raise RuntimeError("research package integrity error")
    if destination.stat().st_size >= 150_000_000: raise RuntimeError("research package too large")
    print(f"research_package={destination} bytes={destination.stat().st_size} human_reviews=0 awaiting_two_files")


if __name__ == "__main__":
    main()
