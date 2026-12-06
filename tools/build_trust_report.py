"""Write the Korean results record for one analysed trust-study split.

Numbers come only from summary.json written by analyze_trust_study.py. The
interpretation sentences are fixed in advance and chosen by the outcome of each
pre-registered check, so a result cannot be described more strongly than it is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {"neural_rife_v46": "RIFE v4.6", "neural_ifrnet_gopro": "IFRNet GoPro",
         "baseline_nearest": "최근접 복제", "baseline_blend": "선형 혼합"}
RULES = {"always_trust": "항상 믿음", "input_tier1": "입력 1단계 인증", "input_tier2": "입력 2단계 인증",
         "input_tier1_or_tier2": "입력 1 또는 2단계", "output_gap_visible": "출력에서 1프레임 이상 벌어져 보임",
         "output_guarded_resolved": "출력 보수 검출기 확정"}
FAMILIES = {"constant_velocity": "등속", "smooth_acceleration": "등가속", "abrupt_velocity_change": "급격한 속도 변화",
            "stress_strong_change": "스트레스: 선 근처 3~6배 속도 변화"}


def pct(x):
    return "NA" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    s = json.loads((args.input / "summary.json").read_text(encoding="utf-8"))
    rules = {(r["method"], r["rule"]): r for r in s["rules"]}
    lines = [f"# {args.title}", "",
             f"장면 {s['scenes']}개 / 출력 클립 {s['clips']}개(장면 x 입력 3종 x 방법 4종). "
             f"기준 영상 판독 최대 오차 {s['max_reference_error_ms']:.2f} ms, 기준 영상에서 정답 순서를 읽지 못한 장면 "
             f"{len(s['invalid_reference_scenes'])}개, 원본 입력 프레임을 바꾼 출력 {s['anchor_mismatch_clips']}개.", "",
             "## 입력 인증 자체의 정확도", ""]
    t = s["tier_agreement"]
    lines += [f"입력 시퀀스 {t['input_sequences']}개 중 1단계 인증 {t['tier1_certified']}개(틀린 인증 {t['tier1_wrong_certificates']}개), "
              f"2단계 인증 {t['tier2_certified']}개(틀린 인증 {t['tier2_wrong_certificates']}개), 입력 측정 불가 {t['tier1_unmeasurable']}개.", "",
              "## 신뢰 규칙별 결과", "",
              "| 방법 | 규칙 | 믿은 클립 / 측정 클립 | 믿은 클립 중 오답 | 오답 비율 95% 상한(Wilson) | 장면 부트스트랩 95% | 전체 오답 중 걸러낸 수 |",
              "|---|---|---:|---:|---:|---|---:|"]
    for r in s["rules"]:
        ci = r["trusted_error_scene_bootstrap95"]
        ci_text = "NA" if ci is None else f"{pct(ci[0])} ~ {pct(ci[1])}"
        lines.append(f"| {NAMES[r['method']]} | {RULES[r['rule']]} | {r['trusted_clips']} / {r['measured_clips']} | "
                     f"{r['wrong_trusted']} | {pct(r['trusted_error_wilson_upper95'])} | {ci_text} | "
                     f"{r['wrong_caught']} / {r['wrong_total']} |")
    lines += ["", "## 1단계 미인증 클립의 운동 계열별 오류", "",
              "| 방법 | 운동 | 1단계 | 클립 | 오답 | 오답 비율 | 95% 상한 |", "|---|---|---|---:|---:|---:|---:|"]
    for f in s["families"]:
        lines.append(f"| {NAMES[f['method']]} | {FAMILIES[f['family']]} | {'인증' if f['tier1'] == 'certified' else '미인증'} | "
                     f"{f['clips']} | {f['wrong']} | {pct(f['error_rate'])} | {pct(f['wilson_upper95'])} |")
    lines += ["", "## 출력이 보여 준 사건 간격의 오차", "",
              "선형 추정은 보간 출력을 보지 않고 원본 입력 프레임의 위치를 직선으로 이어 얻은 간격입니다.", "",
              "| 방법 | 운동 | 1단계 | 클립 | 간격 오차 중앙값 ms | 95백분위 ms | 최대 ms | 출력 - 선형 추정 중앙값 ms | 출력 순서 = 선형 추정 순서 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in s["timing"]:
        lin = "NA" if t["shown_minus_linear_median_ms"] is None else f"{t['shown_minus_linear_median_ms']:.2f}"
        lines.append(f"| {NAMES[t['method']]} | {FAMILIES[t['family']]} | {'인증' if t['tier1'] == 'certified' else '미인증'} | "
                     f"{t['clips']} | {t['gap_error_median_ms']:.2f} | {t['gap_error_p95_ms']:.2f} | {t['gap_error_max_ms']:.2f} | "
                     f"{lin} | {pct(t['shown_order_equals_linear_order'])} |")
    lines += ["", "## 인증 비율과 사건 간격 / 입력 간격", "",
              "| 사건 간격 절댓값 / 입력 간격 | 입력 수 | 1단계 인증 | 1 또는 2단계 인증 | 표본 위상 모형 예측 |", "|---|---:|---:|---:|---:|"]
    for c in s["coverage"]:
        lines.append(f"| {c['ratio_low']}~{c['ratio_high']} | {c['inputs']} | {pct(c['tier1_certified'])} | "
                     f"{pct(c['tier1_or_tier2_certified'])} | {pct(c['predicted_tier1'])} |")

    lines += ["", "## 사전 판정 기준에 따른 판정", ""]
    for method in ("neural_rife_v46", "neural_ifrnet_gopro"):
        name = NAMES[method]
        p1 = rules[(method, "input_tier1")]
        if p1["wrong_trusted"] == 0:
            lines.append(f"- P1 {name}: 1단계 인증 클립 {p1['trusted_clips']}개에서 순서 오답 0개. 보증이 실제 출력에서 깨지지 않았습니다(오답 비율 95% 상한 {pct(p1['trusted_error_wilson_upper95'])}).")
        else:
            lines.append(f"- P1 {name}: 1단계 인증 클립에서 오답 {p1['wrong_trusted']}개. 원본 프레임 인증이면 믿어도 된다는 주장은 기각합니다. 원인 분석이 필요합니다.")
        fam = {f["family"]: f for f in s["families"] if f["method"] == method and f["tier1"] == "not_certified"}
        constant = fam.get("constant_velocity")
        for key in ("stress_strong_change", "abrupt_velocity_change"):
            if key not in fam or constant is None:
                continue
            other = fam[key]
            label = FAMILIES[key]
            if other["wrong"] > 0 and (other["error_rate"] or 0) > (constant["error_rate"] or 0):
                lines.append(f"- P2 {name}: 미인증 클립 오답 비율 {label} {pct(other['error_rate'])} > 등속 {pct(constant['error_rate'])}. 가설과 같은 방향입니다(유의성 검정이 아닌 서술 비교).")
            else:
                lines.append(f"- P2 {name}: {label} {pct(other['error_rate'])}, 등속 {pct(constant['error_rate'])}. 가설과 같은 방향의 차이를 확인하지 못했습니다.")
        p3 = rules[(method, "output_gap_visible")]
        if p3["wrong_trusted"] > 0:
            lines.append(f"- P3 {name}: 출력에서 1프레임 이상 벌어져 보이는 클립 중 {p3['wrong_trusted']}개가 틀린 순서였습니다. 출력만 보고는 이 클립들을 걸러낼 수 없습니다.")
        else:
            lines.append(f"- P3 {name}: 출력에서 벌어져 보이는 클립 중 틀린 순서는 0개였습니다. 출력만 보는 판단이 위험하다는 주장은 이 자료로 하지 않습니다.")
    lines += ["", "## 해석 범위", "",
              "통제된 두 색 원형 물체의 합성 자극입니다. 실제 영상에서는 물체 추적 오차가 인증에 들어가며 이번 연구에서 측정하지 않았습니다. "
              "1단계 보증은 원본 프레임을 바꾸지 않는 보간기에서 수학적으로 성립하는 성질이므로 P1은 발견이 아니라 측정과 보증의 확인입니다. "
              "사람의 지각과 판단은 측정하지 않았습니다. 같은 장면의 클립은 독립 표본이 아니므로 장면 단위 부트스트랩 구간을 함께 적었습니다."]
    (args.input / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.input / "결과.md")


if __name__ == "__main__":
    main()
