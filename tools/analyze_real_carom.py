"""Summarise the ordinary-speed carom check and write a Korean results record.

Numbers come only from trust-study/carom/records.jsonl. The verdict sentences for
C1-C5 are fixed here before the model runs (see trust-study/carom/PROTOCOL.md).
A "case" is one event pair x one stride x one sampling phase. Cases from the same
pair, and pairs from the same camera shot, are not independent, so the number of
distinct pairs and shots behind each count is reported as well.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

NEURAL = ("neural_rife_v46", "neural_ifrnet_gopro")
METHODS = (*NEURAL, "baseline_nearest", "baseline_blend")
NAMES = {"neural_rife_v46": "RIFE v4.6", "neural_ifrnet_gopro": "IFRNet GoPro",
         "baseline_nearest": "최근접 복제", "baseline_blend": "선형 혼합"}
FAMILIES = {"collision": "충돌(원인→결과)", "crossing": "선 통과(두 공)", "all": "전체"}
STRIDES = ("2", "4", "6")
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


def stats(sel: list[dict]) -> dict:
    measured = [r for r in sel if r["output_correct"] is not None]
    wrong = [r for r in measured if not r["output_correct"]]
    cert = [r for r in measured if r["tier1"]["order"] == "cause_first"]
    # not trusted = the input frames did not certify the order (no separating frame, or the input
    # track could not be judged); both mean "do not trust the interpolated order"
    uncert = [r for r in measured if r["tier1"]["order"] in ("not_certified", "unmeasurable")]
    cert2 = [r for r in measured if r["tier1"]["order"] != "cause_first" and r["tier2"]["order"] == "cause_first"]
    visible = [r for r in measured if abs(r["output"]["gap_frames"]) >= ONE_OUTPUT_FRAME]
    lin = [r for r in uncert if r["linear"]["order"] in ("cause_first", "effect_first")]
    distinct = lambda rows: len({r["pair_id"] for r in rows})            # noqa: E731
    shots = lambda rows: len({r["segment_start"] for r in rows})         # noqa: E731
    return {
        "cases": len(sel), "measured": len(measured), "pairs": distinct(sel),
        "tier1_unmeasurable": sum(r["tier1"]["order"] == "unmeasurable" for r in sel),
        "tier1_certified_reverse": sum(r["tier1"]["order"] == "effect_first" for r in sel),
        "wrong": len(wrong), "wrong_pairs": distinct(wrong), "wrong_shots": shots(wrong),
        "certified": len(cert), "certified_pairs": distinct(cert),
        "certified_wrong": sum(not r["output_correct"] for r in cert),
        "certified_wrong_wilson_upper95": wilson_upper(sum(not r["output_correct"] for r in cert), len(cert)),
        "tier2_only_certified": len(cert2), "tier2_only_wrong": sum(not r["output_correct"] for r in cert2),
        "uncertified": len(uncert), "uncertified_wrong": sum(not r["output_correct"] for r in uncert),
        "uncertified_wrong_pairs": distinct([r for r in uncert if not r["output_correct"]]),
        "uncertified_wrong_shots": shots([r for r in uncert if not r["output_correct"]]),
        "visible_trusted": len(visible), "visible_wrong": sum(not r["output_correct"] for r in visible),
        "linear_cases": len(lin),
        "output_equals_linear": sum(r["output"]["order"] == r["linear"]["order"] for r in lin),
        "linear_wrong": sum(r["linear"]["order"] == "effect_first" for r in lin),
        "linear_wrong_output_wrong": sum(r["linear"]["order"] == "effect_first" and not r["output_correct"] for r in lin),
        "linear_right_output_wrong": sum(r["linear"]["order"] == "cause_first" and not r["output_correct"] for r in lin),
        "ratio_range": [min((r["gap_over_interval"] for r in sel), default=None),
                        max((r["gap_over_interval"] for r in sel), default=None)],
    }


def summarise(rows: list[dict]) -> dict:
    out = {}
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        if not mine:
            continue
        out[method] = {}
        for fam in FAMILIES:
            fam_rows = [r for r in mine if fam == "all" or r["family"] == fam]
            out[method][fam] = {"all": stats(fam_rows)}
            for stride in STRIDES:
                out[method][fam][stride] = stats([r for r in fam_rows if str(r["stride"]) == stride])
    return out


def verdicts(summary: dict) -> list[str]:
    lines = []
    for method in NEURAL:
        if method not in summary:
            continue
        name = NAMES[method]
        s = summary[method]["all"]["all"]
        if s["certified_wrong"] == 0 and s["tier1_certified_reverse"] == 0:
            lines.append(f"- C1 {name}: 1단계 인증 사례 {s['certified']}개(사건 쌍 {s['certified_pairs']}개)에서 순서가 틀린 출력 0개"
                         f"(95% 상한 {pct(s['certified_wrong_wilson_upper95'])}). 일반 속도 실제 영상에서도 보증이 깨지지 않았습니다.")
        else:
            lines.append(f"- C1 {name}: 1단계 인증 사례에서 순서 오답 {s['certified_wrong']}개, 원본 판정 자체가 반대 순서를 인증한 사례 "
                         f"{s['tier1_certified_reverse']}개. 이 영상에서는 보증 주장을 기각하고 원인을 보고합니다.")
        c = summary[method]["collision"]["all"]
        lines.append(f"- C2 {name}: 1단계 미인증 사례 {s['uncertified']}개 중 {s['uncertified_wrong']}개"
                     f"(사건 쌍 {s['uncertified_wrong_pairs']}개, 촬영 구간 {s['uncertified_wrong_shots']}개)에서 순서가 뒤집혀 보였습니다. "
                     f"그중 충돌 쌍(결과가 원인보다 먼저 보임)은 미인증 {c['uncertified']}개 중 {c['uncertified_wrong']}개입니다.")
        if s["linear_cases"]:
            lines.append(f"- C3 {name}: 미인증 사례 중 직선 추정이 있는 {s['linear_cases']}개에서 출력 순서 = 직선 추정 순서 "
                         f"{s['output_equals_linear']}개({pct(s['output_equals_linear'] / s['linear_cases'])}). 직선 추정이 틀린 {s['linear_wrong']}개 중 "
                         f"출력도 틀린 것 {s['linear_wrong_output_wrong']}개, 직선 추정이 맞았는데 출력이 틀린 것 {s['linear_right_output_wrong']}개.")
        lines.append(f"- C4 {name}: 출력에서 1프레임 이상 벌어져 보이는 사례 {s['visible_trusted']}개 중 {s['visible_wrong']}개가 실제와 반대 순서였습니다.")
        lines.append(f"- C5 {name}: 1단계 없이 2단계(매끄러운 운동 가정)로만 인증된 사례 {s['tier2_only_certified']}개 중 순서 오답 {s['tier2_only_wrong']}개.")
    return lines


def report(summary: dict, truth: dict, rows: list[dict]) -> str:
    pairs = [p for p in truth["pairs"] if p["usable"]]
    coll = [p for p in pairs if p["family"] == "collision"]
    cross = [p for p in pairs if p["family"] == "crossing"]
    gaps_c = sorted(p["true_gap_frames"] for p in coll)
    gaps_x = sorted(p["true_gap_frames"] for p in cross)
    ms = 1000 / truth["fps"]
    anchors = {m: max((r["anchor_max_pixel_difference"] for r in rows if r["method"] == m), default=None) for m in METHODS}
    lines = ["# 일반 속도 실제 영상 확인: 3쿠션 당구", "",
             f"원본: Wikimedia Commons \"Carom billiards\" (작성자 {truth['source']['author']}, {truth['source']['license']}), "
             f"{truth['fps']:.2f} fps 일반 영상. 원본을 정답으로 쓰고 2 / 4 / 6프레임마다 하나씩 남긴 영상(약 15 / 7.5 / 5 fps)을 보간했습니다.", "",
             f"- 충돌 쌍 {len(coll)}개(충돌 {len({p['label'] for p in coll})}개, 실제 원인-결과 간격 {gaps_c[0]:.2f}~{gaps_c[-1]:.2f}프레임 = "
             f"{gaps_c[0] * ms:.0f}~{gaps_c[-1] * ms:.0f} ms)" if coll else "- 충돌 쌍 0개",
             f"- 선 통과 쌍 {len(cross)}개(촬영 구간 {len({p['segment'][0] for p in cross})}개, 실제 간격 {gaps_x[0]:.2f}~{gaps_x[-1]:.2f}프레임 = "
             f"{gaps_x[0] * ms:.0f}~{gaps_x[-1] * ms:.0f} ms)" if cross else "- 선 통과 쌍 0개", "",
             "원본 입력 프레임을 바꾼 출력의 최대 픽셀 차이: " + ", ".join(f"{NAMES[m]} {v}" for m, v in anchors.items() if v is not None) + ".", ""]
    for fam in ("all", "collision", "crossing"):
        lines += [f"## 방법별 결과: {FAMILIES[fam]}", "",
                  "| 방법 | 사례 / 측정 | 1단계 인증 | 인증 중 오답 | 2단계로만 인증 | 그중 오답 | 미인증(판정 불가 포함) | 미인증 중 오답 | 1프레임 이상 벌어져 보임 | 그중 오답 | 출력 = 직선 추정 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method in summary:
            s = summary[method][fam]["all"]
            lin = "NA" if not s["linear_cases"] else f"{s['output_equals_linear']} / {s['linear_cases']}"
            lines.append(f"| {NAMES[method]} | {s['cases']} / {s['measured']} | {s['certified']} | {s['certified_wrong']} | "
                         f"{s['tier2_only_certified']} | {s['tier2_only_wrong']} | {s['uncertified']} | {s['uncertified_wrong']} | "
                         f"{s['visible_trusted']} | {s['visible_wrong']} | {lin} |")
        lines.append("")
    lines += ["## 남긴 프레임 간격별(신경망, 전체)", "",
              "| 방법 | 간격 | 사건 간격 / 남긴 간격 | 측정 | 1단계 인증 | 인증 중 오답 | 미인증 | 미인증 중 오답 |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for method in NEURAL:
        if method not in summary:
            continue
        for stride in STRIDES:
            s = summary[method]["all"][stride]
            lo, hi = s["ratio_range"]
            rng = "NA" if lo is None else f"{lo:.2f}~{hi:.2f}"
            lines.append(f"| {NAMES[method]} | {stride} | {rng} | {s['measured']} | {s['certified']} | {s['certified_wrong']} | "
                         f"{s['uncertified']} | {s['uncertified_wrong']} |")
    lines += ["", "## 사전 판정 기준(C1~C5)", ""] + verdicts(summary)
    lines += ["", "## 해석 범위", "",
              "영상 한 편, 촬영 구간 4개입니다. 같은 사건 쌍의 사례끼리, 같은 촬영 구간의 사건 쌍끼리 독립이 아니므로 오류율 추정이 아니라 사례 확인입니다. "
              "선 통과 쌍은 거의 모두 흰 공과 노란 공의 쌍입니다. 공 위치는 파란 천 위의 공 색으로 읽었고, 찾지 못한 프레임은 측정 불가로 남겼습니다. "
              "일반 영상을 정답으로 쓰므로 원본 한 프레임(약 33 ms)보다 가까운 사건 쌍은 선 통과 쌍에서 제외했습니다. 사람의 판단은 측정하지 않았습니다."]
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
    for method in summary:
        for fam in ("collision", "crossing"):
            s = summary[method][fam]["all"]
            print(f"{method:22s} {fam:9s} measured {s['measured']:5d} certified {s['certified']:5d} cert_wrong {s['certified_wrong']} "
                  f"reverse_cert {s['tier1_certified_reverse']} uncert {s['uncertified']:4d} uncert_wrong {s['uncertified_wrong']:3d} "
                  f"visible_wrong {s['visible_wrong']} out=lin {s['output_equals_linear']}/{s['linear_cases']}")


if __name__ == "__main__":
    main()
