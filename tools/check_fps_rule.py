"""Does the frame-rate rule hold on real footage? (carom clip, existing records only)

The rule behind the frame-rate table: two events a time gap G apart, read off balls that move
at speeds v1 and v2 (px per frame) across their lines, are separated by an input frame at
EVERY sampling phase when

    L = G - m / v1 - m / v2  >  T          (T = kept-frame interval, m = position margin)

because the stretch in which the first event is surely over and the second surely not yet
has length L. For L <= 0 no phase can certify, and in between about L / T of the phases should.

This script takes, for every usable event pair of the carom truth, G and the two crossing
speeds from the 30 fps truth, and compares the rule's prediction with what the input-only
check actually did at every kept-frame interval and phase (tier-1 results in the frozen
records; they do not depend on the interpolator). It also computes L without assuming a
constant speed ("exact": from the truth track, the time the second ball reaches -m minus the
time the first ball passes +m), to show how much the constant-speed shortcut costs.

Descriptive and post hoc: the records existed before this check was written.
Writes trust-study/fps-rule/summary.json and 결과.md.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from project_files import read_jsonl  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_real_carom as rc  # noqa: E402
from run_real_cradle import crossing  # noqa: E402

OUT = ROOT / "trust-study" / "fps-rule"
BINS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


def crossing_speed(times: np.ndarray, prog: np.ndarray) -> float | None:
    """Progress gained per frame over the two measured frames that bracket the line."""
    ok = np.flatnonzero(~np.isnan(prog))
    for i, j in zip(ok, ok[1:]):
        if prog[i] < 0 <= prog[j]:
            return float((prog[j] - prog[i]) / (times[j] - times[i]))
    return None


def rule_length(gap: float, v1: float | None, v2: float | None, margin: float) -> float | None:
    if v1 is None or v2 is None or v1 <= 0 or v2 <= 0:
        return None
    return gap - margin / v1 - margin / v2


def exact_length(times: np.ndarray, p1: np.ndarray, p2: np.ndarray, margin: float) -> float | None:
    """Time the second event's progress reaches -margin minus the time the first passes +margin."""
    start = float(times[0])
    t_first, _ = crossing(times, p1 - margin, start)
    t_second, _ = crossing(times, p2 + margin, start)
    return None if t_first is None or t_second is None else t_second - t_first


def rule_class(length: float | None, stride: int) -> str:
    if length is None:
        return "no_speed"
    return "always" if length > stride else "never" if length <= 0 else "sometimes"


def tally(groups: list[dict]) -> dict:
    """groups: one per (pair, stride) with the tier-1 result of every phase."""
    out = {}
    for cls in ("always", "sometimes", "never", "no_speed"):
        mine = [g for g in groups if g["class"] == cls]
        res = [o for g in mine for o in g["tier1"]]
        full = [o for g in mine for o, c in zip(g["tier1"], g["complete"]) if c]
        out[cls] = {"pair_strides": len(mine), "cases": len(res),
                    "certified": sum(o == "cause_first" for o in res),
                    "not_certified": sum(o == "not_certified" for o in res),
                    "not_certified_all_kept_frames_measured": sum(o == "not_certified" for o in full),
                    "unmeasurable": sum(o == "unmeasurable" for o in res),
                    "reverse": sum(o == "effect_first" for o in res)}
    cal = []
    for lo, hi in BINS:
        mine = [g for g in groups if g["class"] == "sometimes" and lo < g["length"] / g["stride"] <= hi]
        res = [o for g in mine for o, c in zip(g["tier1"], g["complete"]) if c and o in ("cause_first", "not_certified")]
        cal.append({"bin": [lo, hi], "pair_strides": len(mine), "judged_cases": len(res),
                    "predicted_share": float(np.mean([g["length"] / g["stride"] for g in mine])) if mine else None,
                    "observed_share": sum(o == "cause_first" for o in res) / len(res) if res else None})
    out["calibration"] = cal
    return out


def main() -> None:
    truth = json.loads((ROOT / "trust-study/carom/truth.json").read_text(encoding="utf-8"))
    pos = np.load(ROOT / "trust-study/carom/truth_positions.npy")
    rows = read_jsonl(ROOT / "trust-study/carom/records.jsonl")
    tier1 = {}
    for r in rows:
        if r["method"] == "baseline_nearest":            # tier 1 looks at the kept frames only: any method's rows carry it
            tier1.setdefault((r["pair_id"], r["stride"]), {})[r["phase"]] = (
                r["tier1"]["order"], r["input_frames_measured"] == r["input_frames_in_window"])
    margin = rc.MARGIN
    formula, exact, speeds = [], [], []
    for p in truth["pairs"]:
        if not p["usable"]:
            continue
        w0, w1 = p["window"]
        times = np.arange(w0, w1 + 1, dtype=float)
        p1, p2 = rc.progress(pos[w0:w1 + 1], p["first"]), rc.progress(pos[w0:w1 + 1], p["second"])
        v1, v2 = crossing_speed(times, p1), crossing_speed(times, p2)
        lf = rule_length(p["true_gap_frames"], v1, v2, margin)
        le = exact_length(times, p1, p2, margin)
        if v1 and v2:
            speeds += [v1, v2]
        for stride in rc.STRIDES:
            per_phase = [tier1[(p["pair_id"], stride)][ph] for ph in sorted(tier1.get((p["pair_id"], stride), {}))]
            base = {"pair_id": p["pair_id"], "family": p["family"], "stride": stride, "gap": p["true_gap_frames"],
                    "tier1": [o for o, _ in per_phase], "complete": [c for _, c in per_phase]}
            formula.append({**base, "length": lf, "class": rule_class(lf, stride)})
            exact.append({**base, "length": le, "class": rule_class(le, stride)})
    surprises = [g for g in formula if g["class"] == "always" and "not_certified" in g["tier1"]]     # the rule said "always", the frames did not certify
    summary = {"margin_px": margin, "pairs": len(formula) // len(rc.STRIDES),
               "speed_px_per_frame_quantiles": [float(q) for q in np.quantile(speeds, [0, .1, .5, .9, 1])],
               "formula": tally(formula), "exact": tally(exact),
               "formula_always_but_not_certified": [
                   {k: g[k] for k in ("pair_id", "family", "stride", "gap", "length")} | {"tier1": g["tier1"]} for g in surprises][:40]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    def table(t: dict) -> list[str]:
        names = {"always": "항상 인증된다 (L > T)", "sometimes": "시작 위치에 따라 다르다 (0 < L ≤ T)", "never": "인증될 수 없다 (L ≤ 0)",
                 "no_speed": "속도를 잴 수 없음"}
        lines = ["| 규칙의 예측 | 사건 쌍 x 간격 | 사례 | 인증 | 미인증 | 그중 남긴 프레임을 모두 측정한 경우 | 판정 불가 | 반대 인증 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for cls, name in names.items():
            s = t[cls]
            if s["cases"]:
                lines.append(f"| {name} | {s['pair_strides']} | {s['cases']} | {s['certified']} | {s['not_certified']} | "
                             f"{s['not_certified_all_kept_frames_measured']} | {s['unmeasurable']} | {s['reverse']} |")
        return lines

    def calib(t: dict) -> list[str]:
        lines = ["| L / T 구간 | 판정된 사례 | 규칙이 예측한 인증 비율 | 실제 인증 비율 |", "|---|---:|---:|---:|"]
        for c in t["calibration"]:
            if c["judged_cases"]:
                lines.append(f"| {c['bin'][0]:.2f}~{c['bin'][1]:.2f} | {c['judged_cases']} | {100 * c['predicted_share']:.0f}% | {100 * c['observed_share']:.0f}% |")
        return lines

    q = summary["speed_px_per_frame_quantiles"]
    md = ["# 프레임률 규칙을 실제 영상으로 확인 (당구, 사후 분석)", "",
          "이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다. 새 실행 없이 당구 실험의 고정 기록만 썼고, 기록을 본 뒤에 만든 분석이라 사전 등록이 아닙니다.", "",
          "규칙: 두 사건의 간격 G, 선을 넘는 순간의 두 공 속도 v1 / v2, 위치 여유 m, 남긴 프레임 간격 T일 때 "
          "L = G − m / v1 − m / v2 가 T보다 크면 어떤 시작 위치에서도 1단계 인증이 됩니다. 보고서의 프레임률 표는 이 식에서 나왔습니다.", "",
          f"사건 쌍 {summary['pairs']}개, 간격 2 / 4 / 6프레임, 모든 시작 위치. 여유 m = {margin:g} px. "
          f"선을 넘는 순간의 공 속도는 프레임당 {q[0]:.1f}~{q[4]:.1f} px(중앙값 {q[2]:.1f})입니다.", "",
          "## 식 그대로 (선을 넘는 순간의 속도가 일정하다고 가정)", ""] + table(summary["formula"]) + [""] + calib(summary["formula"]) + [
          "", "## 속도 변화를 반영한 경우 (정답 궤적에서 L을 직접 잼)", ""] + table(summary["exact"]) + [""] + calib(summary["exact"]) + [
          "", "## 읽는 법", "",
          "- \"항상 인증된다\" 줄에서 '남긴 프레임을 모두 측정한 경우'의 미인증이 0에 가까우면 규칙이 실제 영상에서도 지켜진 것입니다. "
          "창 안의 남긴 프레임 중 공을 못 찾은 프레임이 있으면 그 프레임이 순서를 갈라 주는 프레임이었을 수 있어 규칙의 가정 밖입니다. 판정 불가(궤적이 되돌아감 등)도 가정 밖입니다.",
          "- \"인증될 수 없다\" 줄에서 인증이 0이 아니면, 선 근처에서 공의 속도가 바뀌어 식이 실제보다 비관적이었다는 뜻입니다.",
          "- 아래 표는 규칙이 \"시작 위치에 따라 다르다\"고 한 경우에 예측한 인증 비율(L / T)과 실제 비율을 비교한 것입니다(남긴 프레임을 모두 측정한 사례만)."]
    (OUT / "결과.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for name in ("formula", "exact"):
        t = summary[name]
        print(name, {k: (v["cases"], v["certified"], v["not_certified"], v["not_certified_all_kept_frames_measured"], v["unmeasurable"])
                     for k, v in t.items() if k != "calibration"})
        print("   calibration", [(c["bin"], c["judged_cases"], None if c["predicted_share"] is None else round(c["predicted_share"], 2),
                                 None if c["observed_share"] is None else round(c["observed_share"], 2)) for c in t["calibration"]])
    print("formula 'always' but not certified:", len(surprises))


if __name__ == "__main__":
    main()
