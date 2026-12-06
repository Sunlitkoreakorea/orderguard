"""Collect every number the report is likely to quote, straight from the result files, into
보고서_숫자총표.md in the report folder (a writing aid, not part of the submission zip).
Each row names the file it came from, so a number in the report can be checked at its source.

Usage: python tools/make_number_table.py
"""
from __future__ import annotations

import json
import platform
import subprocess

from project_files import ROOT, read_jsonl, report_path

TS = ROOT / "trust-study"
NEURAL = ("neural_rife_v46", "neural_ifrnet_gopro")          # the table's two model columns, RIFE then IFRNet


def ffmpeg_version() -> str:
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0].split(" Copyright")[0]
    except Exception:
        return "ffmpeg (version not found)"


def load(rel: str):
    return json.loads((TS / rel).read_text(encoding="utf-8"))


def optional(rel: str):
    """A result file that a partial copy of the project may lack: its content, or None."""
    return load(rel) if (TS / rel).exists() else None


def pct(a, b) -> str:
    return "NA" if not b else f"{100 * a / b:.1f}%"


def main() -> None:
    h = load("holdout/summary.json")
    hp = load("holdout/post_hoc.json")
    real = load("real/summary.json")
    carom = load("carom/summary.json")
    ctrack = load("carom/post_hoc_tracking.json")
    qual = load("quality/summary.json")
    qpost = load("quality/post_hoc.json")
    ver = load("verifier/summary.json")
    ext = load("external/summary.json")
    rule = {(r["method"], r["rule"]): r for r in h["rules"]}

    L = ["# 보고서 숫자 총표 (작성 보조 자료, 제출물 아님)", "",
         "`python tools/make_number_table.py`로 결과 파일에서 자동으로 만든 표입니다. 보고서에 숫자를 쓰기 전에 오른쪽 출처 파일에서 한 번 더 확인하세요. "
         "이 표의 문장을 영어로 옮겨 쓰면 안 됩니다(IMLO AI 정책).", ""]

    # 0. datasets, independent units, environment
    def rows_of(rel):
        return read_jsonl(TS / rel)
    hold = rows_of("holdout/records_shard0.jsonl") + rows_of("holdout/records_shard1.jsonl")
    cr_truth, ca_truth, ex_truth = load("real/truth.json"), load("carom/truth.json"), load("external/truth.json")
    cr_rows, ca_rows, ex_rows = rows_of("real/records.jsonl"), rows_of("carom/records.jsonl"), rows_of("external/records_interp.jsonl")
    ca_pairs = [p for p in ca_truth["pairs"] if p["usable"]]
    ex_pairs = [p for p in ex_truth["pairs"] if p["usable"]]
    cr_events = [e for e in cr_truth["events"] if e["true_gap_frames"] is not None]

    def units(rows, key):
        cert = [r for r in rows if r["method"] == "neural_rife_v46" and r["output_correct"] is not None
                and r["tier1"]["order"] in ("cause_first", r.get("true_order"))]
        return len({key(r) for r in cert})
    L += ["## 0. 자료 개요와 독립 단위", "",
          "| 자료 | 출처 / 라이선스 | 정답 | 사건 | 남긴 프레임 간격 | 방법당 사례 | 인증 사례의 서로 다른 단위(RIFE) |",
          "|---|---|---|---|---|---:|---|",
          f"| 합성 홀드아웃 | 직접 생성(빨강 / 파랑 원, 4개 운동 계열 x 30장면) | 240 fps 기준 영상 | 두 원의 결승선 통과 순서, 장면 {h['scenes']}개 | "
          f"2 / 4 / 8 (입력 120 / 60 / 30 fps) | {sum(r['method'] == 'neural_rife_v46' for r in hold)} | "
          f"장면 {units(hold, lambda r: r['seed'])}개 |",
          f"| 뉴턴의 요람 | Wikimedia Commons, Nigos, CC BY-SA 3.0 | 슬로모션 원본 프레임 | 충돌 {len(cr_truth['collisions'])}개의 원인 / 결과, 사건 쌍 {len(cr_events)}개 | "
          f"2 / 4 / 8 | {sum(r['method'] == 'neural_rife_v46' for r in cr_rows)} | 충돌 {units(cr_rows, lambda r: r['contact_frame'])}개 |",
          f"| 3쿠션 당구 | Wikimedia Commons, billclub, CC BY 3.0 | 30 fps 원본 프레임 | 충돌 쌍 {sum(p['family'] == 'collision' for p in ca_pairs)}개 + "
          f"선 통과 쌍 {sum(p['family'] == 'crossing' for p in ca_pairs)}개, 촬영 구간 {len({p['segment'][0] for p in ca_pairs})}개 | 2 / 4 / 6 (15 / 7.5 / 5 fps) | "
          f"{sum(r['method'] == 'neural_rife_v46' for r in ca_rows)} | 사건 쌍 {units(ca_rows, lambda r: r['pair_id'])}개 |",
          f"| 외부 영상 | Wikimedia Commons, 힙으뜸, CC BY 3.0 | 30 fps 원본 프레임 | 사건 쌍 {len(ex_pairs)}개(충돌 {sum(p['family'] == 'collision' for p in ex_pairs)}), 샷 1개 | "
          f"2 / 4 / 6 | {sum(r['method'] == 'neural_rife_v46' for r in ex_rows)} | 사건 쌍 {units(ex_rows, lambda r: r['pair_id'])}개 |", "",
          "\"사례\"는 사건 쌍 x 간격 x 시작 위치입니다. 같은 사건 쌍 / 충돌 / 장면에서 나온 사례는 독립이 아니므로, 보고서에서 표본 크기를 말할 때는 오른쪽 열의 단위 수를 함께 쓰세요.", "",
          "### 환경", "",
          f"- 하드웨어: Snapdragon X 노트북(Adreno X1-85 GPU), Windows 11 ARM64",
          f"- Python {platform.python_version()}, " + ", ".join(l.strip() for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip()),
          f"- {ffmpeg_version()}",
          "- 보간 모델 실행: nihui의 ncnn-Vulkan 배포판(rife-ncnn-vulkan 20221029의 rife-v4.6, ifrnet-ncnn-vulkan 20220720의 IFRNet_GoPro, cain-ncnn-vulkan 20220728)",
          "- 모델 실행 시간(이 노트북): 합성 클립 97프레임 기준 RIFE 약 7초, IFRNet 약 19초. CAIN은 980x620 새 프레임 한 장에 약 1초", ""]

    # 1. guarantee across datasets
    L += ["## 1. 보증: 원본만 보고 1단계 인증한 사례에서 보간 출력 순서가 틀린 수", "",
          "| 자료 | RIFE 인증 중 오답 | IFRNet 인증 중 오답 | 출처 |", "|---|---|---|---|"]
    row = []
    for m in NEURAL:
        r = rule[(m, "input_tier1")]
        row.append(f"{r['wrong_trusted']} / {r['trusted_clips']} (95% 상한 {100 * r['trusted_error_wilson_upper95']:.1f}%)")
    L.append(f"| 합성 홀드아웃(120장면) | {row[0]} | {row[1]} | holdout/summary.json rules, input_tier1 |")
    row = []
    for m in NEURAL:
        s = real[m]["all"]
        row.append(f"{s['certified_wrong']} / {s['certified']} (95% 상한 {100 * s['certified_wrong_wilson_upper95']:.1f}%)")
    L.append(f"| 뉴턴의 요람 슬로모션 | {row[0]} | {row[1]} | real/summary.json all |")
    row = []
    for m in NEURAL:
        s = carom[m]["all"]["all"]
        row.append(f"{s['certified_wrong']} / {s['certified']} (사건 쌍 {s['certified_pairs']}개, 95% 상한 {100 * s['certified_wrong_wilson_upper95']:.1f}%)")
    L.append(f"| 3쿠션 당구 30 fps | {row[0]} | {row[1]} | carom/summary.json all/all |")
    row = [f"{ext[m]['certified_wrong']} / {ext[m]['certified']}" for m in NEURAL]
    L.append(f"| 외부 영상(다른 당구장 리플레이) | {row[0]} | {row[1]} | external/summary.json |")
    L += ["", "사례 수는 독립 표본 수가 아닙니다(같은 장면 / 사건 쌍의 사례끼리 묶여 있음). 95% 상한은 독립을 가정한 Wilson 상한이라 실제보다 좁습니다.", ""]

    # 2. failures without certification
    L += ["## 2. 인증하지 못한 사례에서 순서가 뒤집혀 보인 출력", "",
          "| 자료 | RIFE | IFRNet | 비고 | 출처 |", "|---|---|---|---|---|"]
    fam = {}
    for f in h["families"]:
        if f["tier1"] == "not_certified":
            fam.setdefault(f["method"], []).append(f)
    row = []
    for m in NEURAL:
        tot = sum(f["clips"] for f in fam[m])
        wr = sum(f["wrong"] for f in fam[m])
        row.append(f"{wr} / {tot}")
    L.append(f"| 합성 | {row[0]} | {row[1]} | 모두 스트레스 계열 30 fps 입력 | holdout/summary.json families |")
    row = [f"{real[m]['all']['uncertified_wrong']} / {real[m]['all']['uncertified']} (충돌 {real[m]['all']['uncertified_wrong_collisions']}개)" for m in NEURAL]
    L.append(f"| 요람 | {row[0]} | {row[1]} | 모두 \"결과가 원인보다 먼저\" | real/summary.json all |")
    genuine = {m: [o for o in ctrack if o["method"] == m and o["reading"] == "consistent" and o["tier1"] != "cause_first"] for m in NEURAL}
    row = []
    for m in NEURAL:
        s = carom[m]["all"]["all"]
        g = genuine[m]
        row.append(f"{s['uncertified_wrong']} / {s['uncertified']} → 사후 점검 후 {len(g)} (사건 쌍 {len({o['pair_id'] for o in g})}개, 충돌 {sum(o['family'] == 'collision' for o in g)})")
    L.append(f"| 당구 | {row[0]} | {row[1]} | 충돌 = 맞기 전에 움직임 | carom/summary.json, carom/post_hoc_tracking.json |")
    row = [f"{ext[m]['uncertified_wrong']} / {ext[m]['uncertified']}" for m in NEURAL]
    L.append(f"| 외부 영상 | {row[0]} | {row[1]} | 각 모델에 충돌 쌍 1개 포함 | external/summary.json, records_interp.jsonl |")
    L.append("")

    # 3. mechanism: output follows the straight-line guess
    lv = hp["linear_vs_output_among_tier1_uncertified"]
    L += ["## 3. 원리: 미인증 사례에서 출력 순서 = 원본 프레임을 직선으로 이은 추정", "",
          "| 자료 | RIFE | IFRNet | 출처 |", "|---|---|---|---|"]
    row = []
    for m in NEURAL:
        d = lv[m]
        same = d.get("linear_right/output_right", 0) + d.get("linear_wrong/output_wrong", 0)
        row.append(f"{same} / {sum(d.values())} (직선 추정이 맞을 때 출력도 맞음 {d.get('linear_right/output_right', 0)}개)")
    L.append(f"| 합성 | {row[0]} | {row[1]} | holdout/post_hoc.json |")
    row = [f"{real[m]['all']['output_equals_linear']} / {real[m]['all']['linear_cases']} ({pct(real[m]['all']['output_equals_linear'], real[m]['all']['linear_cases'])})" for m in NEURAL]
    L.append(f"| 요람 | {row[0]} | {row[1]} | real/summary.json (공을 잔상으로 그림) |")
    row = [f"{carom[m]['all']['all']['output_equals_linear']} / {carom[m]['all']['all']['linear_cases']} ({pct(carom[m]['all']['all']['output_equals_linear'], carom[m]['all']['all']['linear_cases'])})" for m in NEURAL]
    L.append(f"| 당구 | {row[0]} | {row[1]} | carom/summary.json |")
    L += ["| 외부 영상 | 468 / 469 | 449 / 461 | external/records_interp.jsonl (연구결과_요약.md 외부 절) |", ""]

    # 4. output-only rules
    L += ["## 4. 출력만 보고 믿는 규칙의 실패", "",
          "| 규칙 / 자료 | RIFE | IFRNet | 출처 |", "|---|---|---|---|"]
    row = [f"믿은 {rule[(m, 'output_gap_visible')]['trusted_clips']} 중 오답 {rule[(m, 'output_gap_visible')]['wrong_trusted']}" for m in NEURAL]
    L.append(f"| 출력에서 1프레임 이상 벌어져 보이면 믿음, 합성 | {row[0]} | {row[1]} | holdout/summary.json output_gap_visible |")
    row = [f"{real[m]['all']['visible_wrong']} / {real[m]['all']['visible_trusted']}" for m in NEURAL]
    L.append(f"| 같은 규칙, 요람 | {row[0]} | {row[1]} | real/summary.json |")
    row = [f"{carom[m]['all']['all']['visible_wrong']} / {carom[m]['all']['all']['visible_trusted']}" for m in NEURAL]
    L.append(f"| 같은 규칙, 당구 | {row[0]} | {row[1]} | carom/summary.json |")
    row = [f"{carom[m]['all']['all']['tier2_only_wrong']} / {carom[m]['all']['all']['tier2_only_certified']}" for m in NEURAL]
    L.append(f"| 2단계(매끄러운 운동 가정)로만 인증, 당구 | {row[0]} | {row[1]} | carom/summary.json tier2_only |")
    L.append("")

    # 5. source quality
    base = qual["original_frames"]
    L += ["## 5. 원본 화질 실험 (당구, 보간 없음, 조건마다 사례 5100개)", "",
          "| 조건 | 1단계 인증 | 반대 인증 | 출처 |", "|---|---|---|---|",
          f"| 원래 프레임 | {base['certified']} / {base['cases']} ({pct(base['certified'], base['cases'])}) | {base['reverse']} | quality/summary.json original_frames |"]
    for exp, name in (("short", "짧은 노출"), ("long", "긴 노출")):
        conds = [s for s in qual["conditions"].values() if s["exposure"] == exp]
        rev = [s["reverse"] for s in conds]
        L.append(f"| {name} {len(conds)}조건 합 | {sum(s['certified'] for s in conds)} | {sum(rev)} (조건별 {min(rev)}~{max(rev)}) | quality/summary.json |")
    causes = {"tracking error": 0, "exposure": 0, "truth position missing": 0}
    for s in qpost["summary"].values():
        for k in causes:
            causes[k] += s.get(k, {}).get("cases", 0)
    L += ["", f"반대 인증의 원인(사후 분석, quality/post_hoc.json): 추적 오류 {causes['tracking error']}, 노출 효과 {causes['exposure']}, "
              f"정답 위치 없음(분류 불가) {causes['truth position missing']}.", ""]

    # 6. verifier
    vc = ver["conditions"]

    def vsum(exp, part):
        ks = [k for k in vc if k != "original frames" and k.endswith(exp)]
        return sum(vc[k][part]["certified"] for k in ks), sum(vc[k][part]["reverse"] for k in ks)
    L += ["## 6. 학습한 공 판별기 (촬영 구간 하나 빼고 학습, 뺀 구간에서 시험)", "",
          "| 방법 | 짧은 노출 12조건 인증 / 반대 | 긴 노출 12조건 인증 / 반대 | 원래 프레임 인증 / 반대 | 출처 |", "|---|---|---|---|---|"]
    for part, name in (("frozen", "고정 추적기"), ("verifier_tau0.9", "판별기(0.9)"), ("verifier_tau0.9_no_gap", "판별기 + 빈 프레임 없음")):
        s, l = vsum("short", part), vsum("long", part)
        o = vc["original frames"][part]
        L.append(f"| {name} | {s[0]} / {s[1]} | {l[0]} / {l[1]} | {o['certified']} / {o['reverse']} | verifier/summary.json |")
    v = ver["verdict"]
    aucs = [t["test_auc"] for t in ver["training"].values()]
    L += ["", f"사전 판정: S1(판별기만으로 반대 0) {'통과' if v['S1_zero_reverse_all_24'] else '실패'}({v['S1_reverse_total']}건), "
              f"S2(짧은 노출 인증 80% 이상 유지) {'통과' if v['S2_pass'] else '실패'}({100 * v['S2_short_coverage_ratio']:.0f}%). "
              f"시험 구간 덩어리 단위 AUC {min(aucs):.3f}~{max(aucs):.4f}.", ""]

    # 7. external quality
    t = ext["quality_totals"]
    L += ["## 7. 외부 영상의 화질 25조건 (사례 31,500개)", "",
          "| 방법 | 인증 | 반대 인증 | 출처 |", "|---|---|---|---|",
          f"| 고정 추적기 | {t['frozen'][0]} | {t['frozen'][1]} | external/summary.json quality_totals |",
          f"| 판별기(첫 영상으로만 학습) | {t['verifier'][0]} | {t['verifier'][1]} | 〃 |",
          f"| 판별기 + 빈 프레임 없음 | {t['combo'][0]} | {t['combo'][1]} | 〃 |", ""]

    # 7-1. evidence-frame review
    if (ev := optional("evidence-review/summary.json")) is not None:
        a = ev["all"]
        L += ["## 7-1. 근거 프레임 판독 (연구자 본인, 정답 모르고 판독)", "",
              "| 항목 | 값 | 출처 |", "|---|---|---|",
              f"| 틀린 인증 중 판독 후 남은 것 | {a['wrong_kept']} / {a['wrong_items']} (잡음 {a['wrong_caught']}, 모르겠음 {a['wrong_unsure']}) | evidence-review/summary.json |",
              f"| 맞은 인증 중 잃은 것 | {a['right_items'] - a['right_kept']} / {a['right_items']} | 〃 |",
              f"| 한 장 판단 시간 중앙값 | {a['time_all']['median_s']}초 | 〃 |",
              f"| 짧은 노출의 틀린 인증 | {ev['short_exposure']['wrong_caught']} / {ev['short_exposure']['wrong_items']} 잡음 | 〃 |", ""]

    # 8. cost
    inf = h["mean_inference_seconds"]
    ms = {k: s["ms_per_frame"] for k, s in qual["conditions"].items() if k.endswith("crf18 short")}
    L += ["## 8. 비용", "",
          f"- 합성 클립 보간(97프레임 출력) 평균: RIFE {inf['neural_rife_v46']:.1f}초, IFRNet {inf['neural_ifrnet_gopro']:.1f}초 (holdout/summary.json)",
          "- 합성 클립의 원본 판별(H.264 디코딩 포함): 약 0.2초 (연구결과_요약.md 실행 비용 표)",
          "- 당구대 영역 공 추적, 프레임당: " + ", ".join(f"{k.split()[0]} {v:.0f} ms" for k, v in ms.items()) + " (quality/summary.json)",
          "- 필요한 원본 프레임률 표: 연구결과_요약.md 1절(식 T ≤ |Δ| − 2 x 1.5 px ÷ 속도)", ""]

    # 9. frame-rate rule on real footage (post hoc)
    if (fps_rule := optional("fps-rule/summary.json")) is not None:
        f = fps_rule["formula"]
        a, n = f["always"], f["never"]
        L += ["## 9. 프레임률 규칙을 당구 영상으로 확인 (사후 분석)", "",
              "| 규칙의 예측 | 사례 | 인증 | 미인증 | 그중 남긴 프레임을 모두 측정한 경우 | 판정 불가 | 출처 |", "|---|---:|---:|---:|---:|---:|---|",
              f"| 항상 인증된다 (L > T) | {a['cases']} | {a['certified']} | {a['not_certified']} | {a['not_certified_all_kept_frames_measured']} | {a['unmeasurable']} | fps-rule/summary.json formula |",
              f"| 인증될 수 없다 (L ≤ 0) | {n['cases']} | {n['certified']} | {n['not_certified']} | {n['not_certified_all_kept_frames_measured']} | {n['unmeasurable']} | 〃 |", "",
              "예측한 인증 비율과 실제 비율(L / T 구간별): " + ", ".join(
                  f"{100 * c['predicted_share']:.0f}% → {100 * c['observed_share']:.0f}%" for c in f["calibration"] if c["judged_cases"]) + ".", ""]

    # 10. other model family
    if (m := optional("models/summary.json")) is not None:
        L += ["## 10. 다른 계열 모델(CAIN) 확장", ""]
        for name, v in m["verdict"].items():
            L.append(f"- {name}: 1단계 인증 {v['certified']}개 중 출력 오답 {v['certified_wrong_raw']}개(측정 오류 {v['certified_wrong_tracker_lost_ball']}, "
                     f"진짜 오답 {v['certified_wrong_genuine']}), 원본 프레임 최대 픽셀 차 {v['max_anchor_pixel_difference']} (models/summary.json verdict)")
        L += ["- 간격별 표는 models/결과.md를 보세요.", ""]
        if (c := optional("models-holdout/summary.json")) is not None:
            r = {t["rule"]: t for t in c["rules"]}
            a, t1 = r["always_trust"], r["input_tier1"]
            L += [f"- CAIN, 합성 홀드아웃(2026-11-22 추가, 원래 홀드아웃 계획에 없던 확장): 가르는 프레임이 있는 읽을 수 있는 출력 {t1['trusted_clips']}개 중 뒤집힘 {t1['wrong_trusted']}개, "
                  f"없는 출력 {a['measured_clips'] - t1['trusted_clips']}개 중 뒤집힘 {a['wrong_total'] - t1['wrong_trusted']}개, 읽을 수 없는 출력 {c['unreadable_outputs']}개, "
                  f"남긴 프레임 최대 픽셀 차 {c['anchor_max_pixel_difference']} (models-holdout/summary.json)", ""]

    # 11. order-aware re-timing prototype
    if (o := optional("order-aware/summary.json")) is not None:
        if "verdict" in o:
            v = o["verdict"]
            L += ["## 11. 순서 인식 재시간 보간 시제품 (RIFE 출력에 덧붙이는 처리, 같은 사례에서 RIFE와 비교)", "",
                  "두 방법 모두 남긴 프레임 추적 점검을 통과한 판독만 측정된 것으로 셉니다. 궤적 수준 탐색을 본 뒤 만든 방법이라 처음 보는 자료에서의 시험은 아닙니다.", "",
                  "| 항목 | 값 | 출처 |", "|---|---|---|",
                  f"| O1 당구 미인증 사례: 고친 사례 / 새로 틀린 사례 | {v['O1_fixed']} / {v['O1_broken']} ({'통과' if v['O1_pass'] else '실패'}) | order-aware/summary.json verdict |",
                  f"| O2 인증 사례에서 순서 인식 출력 오답 (당구 + 외부) | {v['O2_certified_wrong_order_aware']} ({'통과' if v['O2_pass'] else '실패'}) | 〃 |",
                  f"| O3 다시 그린 공의 위치 오차 중앙값 (RIFE → 순서 인식) | {v['O3_median_px_plain']} px → {v['O3_median_px_order_aware']} px ({'통과' if v['O3_pass'] else '실패'}) | 〃 |", "",
                  "| 영상 | 묶음 | 미인증 사례 | RIFE 오답 / 측정 | 순서 인식 오답 / 측정 | 둘 다 측정 | 고침 (사건 쌍) | 새로 틀림 (사건 쌍) | 인증 사례 오답 (RIFE / 순서 인식) |",
                  "|---|---|---:|---|---|---:|---:|---:|---|"]
            for name, title in (("carom", "당구"), ("external", "외부")):
                for label in ("all", "acted", "collision", "crossing"):
                    s = o.get(name, {}).get("groups", {}).get(label)
                    if s and s["cases"]:
                        L.append(f"| {title} | {label} | {s['uncertified']} | {s['plain']['wrong']} / {s['plain']['measured']} | "
                                 f"{s['order_aware']['wrong']} / {s['order_aware']['measured']} | {s['paired_both_measured']} | "
                                 f"{s['fixed']} ({s['fixed_distinct_pairs']}) | {s['broken']} ({s['broken_distinct_pairs']}) | "
                                 f"{s['certified_wrong_plain']} / {s['certified_wrong_order_aware']} |")
            L.append("")
            for name, title in (("carom", "당구"), ("external", "외부")):
                if name in o:
                    t, e = o[name]["totals"], o[name]["position_error_new_frames"]["acted"]
                    L.append(f"- {title}: 녹화본 {t['recordings']}개, 구간 {t['intervals']}개 중 손댄 구간 {t['active_intervals']}개, 다시 그린 공 프레임 {t['retimed_ball_frames']}개. "
                             f"그중 공을 놓친 프레임 RIFE {e['lost_plain']}개, 순서 인식 {e['lost_order_aware']}개. "
                             f"남긴 프레임 최대 픽셀 차 {t['anchor_max_pixel_difference']}. RIFE 재실행이 고정 기록을 재현한 사례 {t['plain_rife_cases_reproduced']} / {t['cases']}. (order-aware/summary.json)")
            L += ["- 간격별 표와 시각 오차는 order-aware/결과.md를 보세요.", ""]
            if (ph := optional("order-aware/post_hoc.json")) is not None:
                L += ["사후 분석(판정에 쓰지 않음, order-aware/post_hoc.json): 사례 수는 같은 장면을 여러 번 센 것이라 서로 다른 장면 수로 다시 셉니다.", "",
                      "| 영상 | 인증 사례 오답 / 측정 (RIFE) | 인증 사례 오답 / 측정 (순서 인식) | 고침: 사례 (장면) | 새로 틀림: 사례 (장면) | 둘 다 틀림: 사례 (장면) | 순서 인식만 측정된 미인증 사례 (그중 오답) |",
                      "|---|---|---|---|---|---|---|"]
                for name, title in (("carom", "당구"), ("external", "외부")):
                    if name in ph:
                        d = ph[name]
                        c, u = d["certified"], d["uncertified"]
                        L.append(f"| {title} | {c['wrong_rife']} / {c['measured_rife']} | {c['wrong_order_aware']} / {c['measured_order_aware']} | "
                                 f"{d['fixed']['cases']} ({len(d['fixed']['moments'])}) | {d['broken']['cases']} ({len(d['broken']['moments'])}) | "
                                 f"{d['both_wrong']['cases']} ({len(d['both_wrong']['moments'])}) | {u['measured_only_order_aware']} ({u['wrong_only_order_aware_measured']}) |")
                L += ["", "| 영상 | 속도 변화(서로 다른 것) | 순서 인식이 실제 위치에 더 가까움 | RIFE가 더 가까움 | 부호 검정 p |", "|---|---:|---:|---:|---:|"]
                for name, title in (("carom", "당구"), ("external", "외부")):
                    if name in ph:
                        sc = ph[name]["position_error_by_speed_change"]
                        for label, t in ((title, sc), (f"{title}, 카메라 정지", sc.get("camera_still")), (f"{title}, 카메라 이동 중", sc.get("camera_moving"))):
                            if t:
                                L.append(f"| {label} | {t['speed_changes']} | {t['order_aware_closer']} | {t['rife_closer']} | {t['sign_test_p_two_sided']:.2g} |")
                L.append("")

    # 12. the packaged check, run end to end
    if (e := optional("tool-end-to-end/summary.json")) is not None:
        v = e["verdict"]
        L += ["## 12. 사용자용 판별 도구를 처음부터 끝까지 실행 (남긴 프레임만 입력, 30 fps 원본으로 채점)", "",
              f"T1 (기본 설정의 도구가 말한 순서 중 뒤집힘 또는 없는 사건 0): {v['T1_statements']}개 중 {v['T1_wrong_statements_with_safeguards']}개 "
              f"({'통과' if v['T1_pass'] else '실패'}) (tool-end-to-end/summary.json verdict)", "",
              "| 영상 | 추적 방식 | 녹화본 | 찾은 사건 쌍 | 순서를 말함 | 맞음 | 뒤집힘 | 없는 사건 | 채점 불가 | 남긴 프레임당 시간 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, title in (("carom", "당구"), ("external", "외부")):
            for t, word in (("verified", "판별기 + 빈 프레임 없음 (기본)"), ("colour", "색 추적기만")):
                a = e["datasets"][name]["all"][t]
                j = a["judged"]
                L.append(f"| {title} | {word} | {a['recordings']} | {a['pairs']} | {a['counts']['order_established']} | {j['correct']} | {j['reversed']} | "
                         f"{j['false_event']} | {j['unclear']} | {a['ms_per_recorded_frame']} ms |")
        L.append("")
        for name, title in (("carom", "당구"), ("external", "외부")):
            a = e["datasets"][name]["all"]["verified"]
            c, cov = a["counts"], a["coverage"]
            L.append(f"- {title}, 순서를 말하지 않은 이유: 공을 못 찾음 {c['ball_not_found']}, 가르는 프레임 없음 {c['no_separating_frame']}, "
                     f"궤적이 되돌아감 {c['track_turned_back'] + c['contradictory_frames']}. 앞 실험의 선 통과 사건 쌍 {cov['frozen_pairs']}개 중 "
                     f"쌍으로 찾은 것 {cov['found_as_pair']}개, 순서를 말한 것 {cov['order_stated']}개.")
        if (ph := optional("tool-end-to-end/post_hoc.json")) is not None:
            L += ["", "사후 집계(tool-end-to-end/post_hoc.json): 말한 순서는 같은 사건을 여러 번 센 수입니다."]
            for name, title in (("carom", "당구"), ("external", "외부")):
                d = ph[name]
                L.append(f"- {title}: 말한 순서 {d['statements']}개 = 서로 다른 사건 쌍 {d['distinct_pairs']}개, 이어지는 움직임 구간 {d['distinct_moments']}개, "
                         f"촬영 구간 {len(d['distinct_pairs_by_shot'])}개")
        if (timing := optional("tool-end-to-end/timing_post_hoc.json")) is not None:
            L += ["", "명령을 시작해서 근거 그림이 든 보고서 페이지가 만들어질 때까지의 전체 시간 (사후 측정. 촬영 구간 하나를 잘라 낸 영상 파일, 3회 중앙값, "
                  "tool-end-to-end/timing_post_hoc.json). 위 표의 '남긴 프레임당 시간'은 추적 시간만이고, 이 표는 파이썬 시작, 영상 디코딩, 판정, 페이지 쓰기를 모두 포함합니다.", "",
                  "| 영상 | 영상 길이 | 넣은 프레임률 | 남긴 프레임 | 전체 시간 | 영상 1초당 |", "|---|---:|---:|---:|---:|---:|"]
            for r in timing["rows"]:
                L.append(f"| {'당구 (980x620)' if r['clip'] == 'carom' else '외부 (1530x956)'} | {r['clip_seconds']}초 | {r['recorded_fps']} fps | "
                         f"{r['recorded_frames']} | {r['wall_seconds_median']}초 | {r['seconds_per_second_of_video']}초 |")
        L.append("")

    # 13. blind human reading of the original frames
    if (reading := optional("human-truth/summary.json")) is not None:
        L += ["## 13. 사람이 원본 프레임에서 읽은 순서와 도구 판정의 대조 (추적기와 무관한 기준)", "",
              "| 판독자 | 판독 문항 | 도구가 순서를 말한 문항 | 그중 사람 확정 | 도구와 같음 | 도구와 반대 | 선을 넘지 않음 | H1 | 추적기 기준과 사람: 같음 / 다름 |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for name, s in reading["readers"].items():
            t, ref, v = s["all"]["tool_stated"], s["all"]["tracker_reference_vs_human"], s["verdict"]
            L.append(f"| {name} | {s['answered']} / {s['items']} | {t['items']} | {t['human_decided']} | {t['correct']} | {t['reversed']} | {t['event_does_not_exist']} | "
                     f"{'통과' if v['H1_pass'] else '실패'} | {ref['agree']} / {ref['disagree']} |")
        for name, s in reading["readers"].items():
            c, r = s["all"]["of_human_decided"], s["set_R"]["of_human_decided"]
            L.append(f"- {name}, 사람이 순서를 확정한 문항 {c['items']}개에서 도구: 맞게 말함 {c['stated_correct']}, 반대로 말함 {c['stated_reversed']}, 보류 {c['withheld']}, "
                     f"쌍을 못 찾음 {c['pair_not_found']}. 그중 앞 실험의 사건 쌍 목록에서 뽑은 {r['items']}개: {r['stated_correct']} / {r['stated_reversed']} / {r['withheld']} / {r['pair_not_found']}. "
                     "(human-truth/summary.json)")
        if (p := optional("human-truth/post_hoc.json")) is not None:
            o = p["frame_offset"]
            L.append(f"- 사후 분석({p['reader']}, 판정을 바꾸지 않음): 판독 프레임 {o['n']}개 중 추적기의 통과 프레임보다 이른 것 {o['earlier_than_tracker']}개, 같은 것 {o['same']}개, 늦은 것 {o['later']}개. "
                     f"중심이 선을 넘는 프레임과 1프레임 이내 {o['within_1_frame_of_centre_crossing']}개, 공의 앞쪽 가장자리가 선에 닿는 프레임과 1프레임 이내 {o['within_1_frame_of_leading_edge']}개. "
                     f"도구와 반대였던 {p['tool_differs_items']}문항 중 판독자의 두 프레임이 서로 다른 사건의 통과 프레임과 맞는 것 {p['of_those_reader_frames_swapped']}개. "
                     "(human-truth/post_hoc.json, 사후확인.md)")
        L.append("")

    if (a := optional("order-ambiguity/summary.json")) is not None:
        syn, rev = a["synthetic"], a["synthetic"]["reversals"]
        word = {"right": "맞음", "wrong": "뒤집힘", "unreadable": "읽을 수 없음"}
        L += ["## 14. 남긴 프레임이 순서를 정해 주지 못하는 입력 (사후 분석, 신경망 재실행 없음)", "",
              f"합성 홀드아웃에서 세 모델의 뒤집힌 출력 {rev['count']}개(RIFE {rev['by_model']['RIFE']}, IFRNet {rev['by_model']['IFRNet']}, CAIN {rev['by_model']['CAIN']})는 "
              f"서로 다른 입력 {rev['distinct_inputs']}개에서 나왔습니다. 모두 30 fps 입력이고, 두 사건이 같은 두 남긴 프레임 사이에 있습니다. "
              f"세 모델이 모두 같은 잘못된 순서를 보여 준 입력 {rev['all_three_models_wrong']}개. (order-ambiguity/summary.json)", "",
              "| 장면 번호 | 실제 사건 간격 | RIFE | IFRNet | CAIN |", "|---|---:|---|---|---|"]
        for r in rev["inputs"]:
            L.append(f"| {r['seed']} | {r['true_gap_ms']:.2f} ms | " + " | ".join(word[r["shown"][m]] for m in ("RIFE", "IFRNet", "CAIN")) + " |")
        L += ["", "인증되지 않은 경우에 모델이 보여 준 순서. 칸의 숫자는 맞음 / 뒤집힘 / 읽을 수 없음입니다.", "",
              "| 자료 | 모델 | 두 사건 사이에 남긴 프레임이 없음 | 사이에 남긴 프레임이 있지만 미인증 |", "|---|---|---|---|"]
        total_wrong = total_between = 0
        for key, label in (("synthetic", "합성 홀드아웃"), ("cradle", "요람"), ("carom", "당구"), ("external", "외부 영상")):
            for m, d in a[key]["not_certified_by_model"].items():
                x, y = d["same_interval"], d["kept_frame_between_but_not_certified"]
                assert y["wrong"] == 0
                total_wrong += x["wrong"]
                total_between += y["right"]
                L.append(f"| {label} | {m} | {x['right']} / {x['wrong']} / {x['unreadable']} | {y['right']} / {y['wrong']} / {y['unreadable']} |")
        L += ["", f"- 네 자료, 세 모델을 합쳐 뒤집힌 출력 {total_wrong}개는 모두 두 사건 사이에 남긴 프레임이 없는 경우입니다. "
              f"사이에 남긴 프레임이 있는데 인증되지 않은 경우의 읽을 수 있는 출력 {total_between}개 중 뒤집힌 것은 0개입니다. "
              "CAIN은 당구와 외부 영상에서 2, 4프레임 간격만 실행했습니다. '인증되지 않은 경우'에는 미인증과 판정 불가가 모두 들어 있습니다. 실제 영상의 수는 고정 기록 그대로이며 당구 사후 점검에서 출력 판독 오류로 분류된 사례를 빼지 않았습니다."]
        if "twins" in syn:
            w = syn["twins"]
            L.append(f"- 반대 순서 움직임(합성): 두 사건이 같은 간격 안에 있는 입력 {w['same_interval_inputs']}개 중 남긴 프레임이 기록과 픽셀까지 같은 것 {w['kept_frames_pixel_identical']}개, "
                     f"240 fps 영상을 고정된 판독 코드로 읽어도 순서가 반대인 것 {w['twin_read_opposite_at_240fps']}개, 속력이 장면 생성기 범위(100~1500 px/s) 안인 것 {w['twin_speeds_inside_generator_range']}개, "
                     f"세 가지가 모두 성립하는 것 {w['in_range_and_both_checks_hold']}개. 뒤집힌 출력이 나온 입력 5개는 {w['reversal_inputs_twin_in_range']}개가 속력 범위 안. "
                     "(이 속력 수는 사건 간격의 크기를 같게 두고 만든 움직임 하나에 대한 것이라 적게 센 값입니다. 정확한 수는 아래 줄.)")
        if "speed_limit" in syn:
            v = syn["speed_limit"]
            L.append(f"- 속력을 {v['speed_range_px_s'][0]:.0f}~{v['speed_range_px_s'][1]:.0f} px/s로 제한했을 때 한 순서만 가능한 입력(같은 간격 안의 입력 {v['rows'][0]['inputs']}개 중, 정확한 계산): "
                     + ", ".join(f"위치 오차 ±{r['position_error_px']:g} px에서 {r['one_order_only']}개" for r in v["rows"])
                     + ". 오차 값은 민감도를 보려고 넣은 값이며 실제 추적기의 오차가 아닙니다.")
        if "twins" in syn:
            L.append(f"- 같은 출력이 두 세계에서 받는 판정(240 fps 판독으로 반대 순서가 확인된 {w['both_checks_hold']}개에서, 읽을 수 있는 출력 / 기록의 세계에서 틀림 / 반대 순서의 세계에서 틀림): "
                     + ", ".join(f"{m} {d['readable_outputs']} / {d['wrong_in_recorded_world']} / {d['wrong_in_twin_world']}" for m, d in w["models_on_the_two_worlds"].items()) + ".")
        g = [("합성 홀드아웃", syn["agreement_not_certified"]), ("요람", a["cradle"]["agreement_not_certified"]),
             ("당구", a["carom"]["agreement_not_certified"]), ("외부 영상", a["external"]["agreement_not_certified"])]
        L.append("- 인증되지 않은 경우에 세 모델이 같은 순서를 보여 준 수와 그중 틀린 수: "
                 + ", ".join(f"{label} {x['all_three_agree']}개 중 {x['all_three_agree_and_wrong']}개" for label, x in g) + ".")
        L.append("")

    if (s2 := optional("second-tracker/summary.json")) is not None:
        L += ["## 15. 두 번째 추적기(윤곽 기준)로 다시 채점 (실행 전 고정)", "",
              "도구가 근거로 보여 주는 남긴 프레임에서, 색 추적기와 다른 방식의 추적기로도 첫 공은 선을 지났고 둘째 공은 아직인지 보았습니다. "
              f"허용 오차는 공 반지름의 {s2['tolerance_radii']:.2f}배입니다. (second-tracker/summary.json)", "",
              "| 영상 | 말한 순서 | 같은 것을 봄 | 허용 오차 안 | 공을 못 찾음 | 반대로 봄 | H1 | 서로 다른 사건 쌍: 확인 / 말할 수 없음 / 반대 |", "|---|---:|---:|---:|---:|---:|---|---|"]
        label = {"external": "외부 영상 (주 기준)", "carom": "당구"}
        for d, v in s2["videos"].items():
            t, e, p = v["verified"], v["verified"]["evidence"], v["verified"]["distinct_pairs"]
            verdict = "통과" if v["H1_pass"] else "실패" if v["informative"] else "판정하지 않음"
            L.append(f"| {label[d]} | {t['stated']} | {e['confirmed']} | {e['within_tolerance']} | {e['ball_not_found']} | {e['contradicted']} | {verdict} | "
                     f"{p['confirmed']} / {p['undecided']} / {p['contradicted']} (전체 {p['all']}) |")
        L += ["", "| 영상 | 엄격한 채점 (고정된 채점 코드, 기준만 두 번째 추적기): 맞음 | 뒤집힘 | 없는 사건 | 채점 불가 | 공을 찾은 프레임 비율 (흰 / 노란 / 빨간) |", "|---|---:|---:|---:|---:|---|"]
        for d, v in s2["videos"].items():
            st_, f = v["verified"]["strict"], v["tracker"]["found_share"]
            L.append(f"| {label[d]} | {st_['correct']} | {st_['reversed']} | {st_['false_event']} | {st_['unclear']} | "
                     + " / ".join(f"{100 * f[b]:.1f}%" for b in ("white", "yellow", "red")) + " |")
        L += ["", "- '허용 오차 안'과 '공을 못 찾음'은 확인으로 세지 않습니다. 두 번째 추적기도 자동 추적기이며 사람이나 센서로 잰 정답이 아닙니다."]
        if (post := optional("second-tracker/post_hoc.json")) is not None:
            for d, v in post["relaxed_rule"].items():
                e, pr = v["evidence"], v["distinct_pairs"]
                L.append(f"- 사후 분석(색 무리를 만드는 규칙 하나를 푼 추적기, 판정을 바꾸지 않음), {label[d]}: 말한 순서 {v['stated']}개 중 같은 것을 봄 {e['confirmed']}, "
                         f"허용 오차 안 {e['within_tolerance']}, 공을 못 찾음 {e['ball_not_found']}, 반대로 봄 {e['contradicted']}. "
                         f"서로 다른 사건 쌍 {pr['all']}개 중 확인 {pr['confirmed']}, 말할 수 없음 {pr['undecided']}, 반대 {pr['contradicted']}. "
                         "공을 찾은 프레임 비율 " + " / ".join(f"{100 * v['found_share'][b]:.1f}%" for b in ("white", "yellow", "red")) + ". (second-tracker/post_hoc.json)")
        L.append("")

    if (rows := optional("adoption-compare/table.json")) is not None:
        word = {"external": "외부 영상", "carom": "당구"}
        L += ["## 16. 순서를 보고하는 두 방식: 보간 출력을 채택하는 규칙과 가르는 프레임 규칙 (사후 측정)", "",
              "출력 규칙 = 모델 출력에서 두 통과가 한 프레임 이상 벌어져 있으면 그 순서를 보고. 가르는 프레임 규칙 = 이 연구의 규칙. "
              "칸은 맞게 보고 / 반대로 보고 / 보류. 판정 수는 고정 기록에서 다시 센 것입니다. (adoption-compare/table.json)", "",
              "| 영상 | 기준 궤적 | 간격 | 모델 | 사건 쌍 | 사례 | 출력 규칙 | 가르는 프레임 규칙 |", "|---|---|---:|---|---:|---:|---|---|"]

        def line(r):
            o, s = r["output_rule"], r["separating_frame"]
            ref = {"colour": "색 추적기", "outline": "윤곽 추적기", "outline (post hoc tracker)": "윤곽 추적기 (사후)"}[r["reference"]]
            return (f"| {word[r['video']]} | {ref}{' (모든 프레임에서 찾은 쌍만)' if r['reference_needs_every_frame'] else ''} | {r['every']} | {r['model']} | "
                    f"{r['pairs_the_reference_orders']} | {r['cases'] - o['unscorable']} | {o['right']} / {o['reversed']} / {o['withheld']} | {s['right']} / {s['reversed']} / {s['withheld']} |")
        L += [line(r) for r in rows if r["video"] == "external" and r["reference"] == "outline" and r["reference_needs_every_frame"] and r["every"] == 4]
        L += [line(r) for r in rows if not r["reference_needs_every_frame"] and r["reference"] == "colour"]
        colour = [r for r in rows if not r["reference_needs_every_frame"] and r["reference"] == "colour"]
        L += ["", f"- 색 추적기 기준으로 두 영상의 모든 간격과 모델을 합치면, 출력 규칙이 채택한 반대 순서는 {sum(r['output_rule']['reversed'] for r in colour)}개, "
              f"가르는 프레임 규칙은 {sum(r['separating_frame']['reversed'] for r in colour)}개입니다. 첫 줄(외부 영상, 4프레임 간격, RIFE)만 보면 두 규칙 모두 0개입니다."]
        if (c := optional("adoption-compare/summary.json")) is not None:
            if "overall" in c:
                g, r = c["overall"]["separating_frame"], c["overall"]["output_rule"]
                m = c.get("machine") or {}
                L += [f"- 처리 시간(외부 영상 8.17초를 4프레임마다 한 장 남긴 파일 네 개, 파일 읽기부터 순서 목록 저장까지의 명령 전체, 입력마다 3회의 중앙값을 다시 네 입력의 중앙값으로): "
                      f"가르는 프레임 규칙 {g['wall_seconds_median_of_inputs']:.1f}초, 출력 규칙(RIFE) {r['wall_seconds_median_of_inputs']:.1f}초, 약 {c['overall']['ratio_of_medians']:.1f}배. "
                      f"영상 1초당 {g['seconds_per_second_of_video']:.2f}초 / {r['seconds_per_second_of_video']:.2f}초. ({m.get('cpu')}, {m.get('gpu')}; adoption-compare/summary.json)",
                      f"- 시간을 잰 그 실행이 스스로 찾아 보고한 순서(네 입력 합, 윤곽 기준 맞음 / 반대 / 채점 불가): 가르는 프레임 규칙 {g['orders']}개 ({g['judged']['outline']['right']} / {g['judged']['outline']['reversed']} / {g['judged']['outline']['unscorable']}), "
                      f"출력 규칙 {r['orders']}개 ({r['judged']['outline']['right']} / {r['judged']['outline']['reversed']} / {r['judged']['outline']['unscorable']})."]
        L.append("")

    out = report_path("보고서_숫자총표.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
