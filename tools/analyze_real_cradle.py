"""Summarise the real-footage (Newton's cradle) check and write a Korean results record.

Numbers come only from trust-study/real/records.jsonl. The verdict sentences for
R1-R4 are fixed here before the model runs (see trust-study/real/PROTOCOL.md).
A "case" is one collision x one gap threshold d x one stride x one sampling phase;
cases from the same collision are not independent, so the number of distinct
collisions behind each count is reported as well.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

NEURAL = ("neural_rife_v46", "neural_ifrnet_gopro")
METHODS = (*NEURAL, "baseline_nearest", "baseline_blend")
NAMES = {"neural_rife_v46": "RIFE v4.6", "neural_ifrnet_gopro": "IFRNet GoPro",
         "baseline_nearest": "최근접 복제", "baseline_blend": "선형 혼합"}
ONE_OUTPUT_FRAME = 1.0      # dense frames


def wilson_upper(k: int, n: int, z: float = 1.959964) -> float | None:
    if n == 0:
        return None
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z * z / n))


def pct(x) -> str:
    return "NA" if x is None else f"{100 * x:.1f}%"


def summarise(rows: list[dict]) -> dict:
    out = {}
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        if not mine:
            continue
        per = {}
        for stride in (None, 2, 4, 8):
            sel = [r for r in mine if stride is None or r["stride"] == stride]
            measured = [r for r in sel if r["output_correct"] is not None]
            cert = [r for r in measured if r["tier1"]["order"] == "cause_first"]
            uncert = [r for r in measured if r["tier1"]["order"] == "not_certified"]
            visible = [r for r in measured if abs(r["output"]["gap_frames"]) >= ONE_OUTPUT_FRAME]
            wrong = [r for r in measured if not r["output_correct"]]
            lin = [r for r in uncert if r["linear"]["order"] in ("cause_first", "effect_first")]
            per["all" if stride is None else str(stride)] = {
                "cases": len(sel), "measured": len(measured),
                "tier1_unmeasurable": sum(r["tier1"]["order"] == "unmeasurable" for r in sel),
                "wrong": len(wrong), "wrong_collisions": len({r["contact_frame"] for r in wrong}),
                "certified": len(cert), "certified_wrong": sum(not r["output_correct"] for r in cert),
                "certified_wrong_wilson_upper95": wilson_upper(sum(not r["output_correct"] for r in cert), len(cert)),
                "certified_wrong_tier1_wrong": sum(r["tier1"]["order"] == "effect_first" for r in sel),
                "uncertified": len(uncert), "uncertified_wrong": sum(not r["output_correct"] for r in uncert),
                "uncertified_wrong_collisions": len({r["contact_frame"] for r in uncert if not r["output_correct"]}),
                "visible_trusted": len(visible), "visible_wrong": sum(not r["output_correct"] for r in visible),
                "linear_cases": len(lin),
                "output_equals_linear": sum(r["output"]["order"] == r["linear"]["order"] for r in lin),
                "linear_wrong": sum(r["linear"]["order"] == "effect_first" for r in lin),
                "linear_wrong_output_wrong": sum(r["linear"]["order"] == "effect_first" and not r["output_correct"] for r in lin),
                "linear_right_output_wrong": sum(r["linear"]["order"] == "cause_first" and not r["output_correct"] for r in lin),
                "ratio_range": [min((r["gap_over_interval"] for r in sel), default=None),
                                max((r["gap_over_interval"] for r in sel), default=None)],
            }
        out[method] = per
    return out


def verdicts(summary: dict) -> list[str]:
    lines = []
    for method in NEURAL:
        if method not in summary:
            continue
        s, name = summary[method]["all"], NAMES[method]
        if s["certified_wrong"] == 0:
            lines.append(f"- R1 {name}: 1단계 인증 사례 {s['certified']}개에서 결과가 원인보다 먼저 보인 출력 0개"
                         f"(95% 상한 {pct(s['certified_wrong_wilson_upper95'])}). 실제 영상에서도 보증이 깨지지 않았습니다.")
        else:
            lines.append(f"- R1 {name}: 1단계 인증 사례에서 순서 오답 {s['certified_wrong']}개. 실제 영상에서는 보증 주장을 기각하고 원인을 보고합니다.")
        if s["uncertified_wrong"] > 0:
            lines.append(f"- R2 {name}: 1단계 미인증 사례 {s['uncertified']}개 중 {s['uncertified_wrong']}개"
                         f"(충돌 {s['uncertified_wrong_collisions']}개)에서 결과가 원인보다 먼저 보였습니다.")
        else:
            lines.append(f"- R2 {name}: 1단계 미인증 사례 {s['uncertified']}개에서 순서 오답이 없었습니다. 실제 영상에서 실패 사례를 확인하지 못했습니다.")
        if s["linear_cases"]:
            lines.append(f"- R3 {name}: 미인증 사례 중 직선 추정이 있는 {s['linear_cases']}개에서 출력 순서 = 직선 추정 순서 "
                         f"{s['output_equals_linear']}개({pct(s['output_equals_linear'] / s['linear_cases'])}). 직선 추정이 틀린 {s['linear_wrong']}개 중 "
                         f"출력도 틀린 것 {s['linear_wrong_output_wrong']}개, 직선 추정이 맞았는데 출력이 틀린 것 {s['linear_right_output_wrong']}개.")
        if s["visible_wrong"] > 0:
            lines.append(f"- R4 {name}: 출력에서 1프레임 이상 벌어져 보이는 사례 {s['visible_trusted']}개 중 {s['visible_wrong']}개가 결과-원인 역순이었습니다.")
        else:
            lines.append(f"- R4 {name}: 출력에서 1프레임 이상 벌어져 보이는 사례 중 역순은 0개였습니다.")
    return lines


def report(summary: dict, truth: dict, rows: list[dict]) -> str:
    events = [e for e in truth["events"] if e["true_gap_frames"] is not None]
    gaps = sorted(e["true_gap_frames"] for e in events)
    anchors = {m: max((r["anchor_max_pixel_difference"] for r in rows if r["method"] == m), default=None) for m in METHODS}
    lines = ["# 실제 영상 확인: 뉴턴의 요람 슬로모션", "",
             f"원본: Wikimedia Commons \"Newton’s cradle slo mo\" (작성자 {truth['source']['author']}, {truth['source']['license']}). "
             f"슬로모션 원본을 촘촘한 정답으로 쓰고 2 / 4 / 8프레임마다 하나씩 남긴 영상을 보간했습니다. "
             f"깨끗한 충돌 {len(truth['collisions'])}개, 시각을 잰 사건 쌍 {len(events)}개, 실제 원인-결과 간격은 원본 프레임 "
             f"{gaps[0]:.1f}~{gaps[-1]:.1f}개입니다(240 fps 촬영이면 약 {1000 * gaps[0] / 240:.0f}~{1000 * gaps[-1] / 240:.0f} ms).", "",
             f"원본 입력 프레임을 바꾼 출력의 최대 픽셀 차이: " + ", ".join(f"{NAMES[m]} {v}" for m, v in anchors.items() if v is not None) + ".", "",
             "## 방법별 결과(모든 간격 합계)", "",
             "| 방법 | 사례 / 측정 | 1단계 인증 | 인증 중 역순 | 미인증 | 미인증 중 역순 | 1프레임 이상 벌어져 보임 | 그중 역순 | 출력 = 직선 추정 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, per in summary.items():
        s = per["all"]
        lin = "NA" if not s["linear_cases"] else f"{s['output_equals_linear']} / {s['linear_cases']}"
        lines.append(f"| {NAMES[method]} | {s['cases']} / {s['measured']} | {s['certified']} | {s['certified_wrong']} | {s['uncertified']} | "
                     f"{s['uncertified_wrong']} | {s['visible_trusted']} | {s['visible_wrong']} | {lin} |")
    lines += ["", "## 남긴 프레임 간격별(신경망)", "",
              "| 방법 | 간격 | 사건 간격 / 남긴 간격 | 측정 | 1단계 인증 | 인증 중 역순 | 미인증 | 미인증 중 역순 |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for method in NEURAL:
        for stride in ("2", "4", "8"):
            if method not in summary:
                continue
            s = summary[method][stride]
            lo, hi = s["ratio_range"]
            lines.append(f"| {NAMES[method]} | {stride} | {lo:.2f}~{hi:.2f} | {s['measured']} | {s['certified']} | {s['certified_wrong']} | "
                         f"{s['uncertified']} | {s['uncertified_wrong']} |")
    lines += ["", "## 사전 판정 기준(R1~R4)", ""] + verdicts(summary)
    lines += ["", "## 해석 범위", "",
              "충돌 수가 적고(같은 충돌의 사례끼리 독립이 아님) 영상 한 편뿐입니다. 공 위치는 금속 공과 바닥의 대비로 읽었고, "
              "프레임 다리에 가려진 순간은 측정 불가로 남겼습니다. 원본의 실제 촬영 프레임률은 파일에 적혀 있지 않아 시간은 원본 프레임 단위로 썼습니다. "
              "사람의 판단은 측정하지 않았습니다."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.input / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    truth = json.loads((args.input / "truth.json").read_text(encoding="utf-8"))
    summary = summarise(rows)
    (args.input / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.input / "결과.md").write_text(report(summary, truth, rows), encoding="utf-8")
    for method, per in summary.items():
        s = per["all"]
        print(f"{method:22s} measured {s['measured']:4d} certified {s['certified']:4d} cert_wrong {s['certified_wrong']} "
              f"uncert {s['uncertified']:4d} uncert_wrong {s['uncertified_wrong']:3d} visible_wrong {s['visible_wrong']} "
              f"out=lin {s['output_equals_linear']}/{s['linear_cases']}")


if __name__ == "__main__":
    main()
