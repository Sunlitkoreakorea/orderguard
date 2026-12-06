"""Exploratory probe (post hoc, no pre-registration): would an interpolator that looks at FOUR
kept frames instead of two show the right event order more often?

Two-frame interpolators draw an object on the straight line between the two kept frames
(shown in this project for RIFE, IFRNet and CAIN). Here the event time is predicted at the
trajectory level, without rendering any frame, from the kept-frame positions:

  linear       straight line between the two kept frames around the event (what the tested models show)
  cubic        Catmull-Rom curve through the four kept frames around it
  one_switch   constant speed before and after ONE change inside the interval; the speeds come from the
               outer kept frames and the change time from continuity (falls back to linear when the
               four frames do not fit that picture)

Scored on the cases the input-only check could NOT certify (the only cases where the shown order
is a guess): how often is the predicted order of the two events wrong, and how far off are the
predicted event times. The orders that RIFE / IFRNet / CAIN actually showed on the same cases come
from the frozen records for comparison.

Kept-frame positions: exact analytic positions for the synthetic scenes; the 30 fps truth tracks
for the carom and external videos (the checker's own sparse tracking differs slightly).
Writes trust-study/order-aware-probe/summary.json and 결과.md.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_external_check as ex  # noqa: E402
import run_real_carom as rc  # noqa: E402
import run_trust_study as ts  # noqa: E402

OUT = ROOT / "trust-study" / "order-aware-probe"
METHODS = ("linear", "cubic", "one_switch")
MIN_SPEED_CHANGE = 0.15      # relative; below this the four frames show no change and linear is used
FIT_TOLERANCE = 0.02         # the change time may lie this fraction of an interval outside it


def bracket(g: np.ndarray) -> int | None:
    """Index k of the first kept interval in which progress goes from below the line to on / past it."""
    for k in range(len(g) - 1):
        if np.isfinite(g[k]) and np.isfinite(g[k + 1]) and g[k] < 0 <= g[k + 1]:
            return k
    return None


def linear_time(g0: float, g1: float) -> float:
    return -g0 / (g1 - g0)


def cubic_time(gm: float, g0: float, g1: float, g2: float) -> float | None:
    """First root in [0, 1] of the Catmull-Rom curve through four equally spaced values."""
    s = np.linspace(0, 1, 401)
    v = 0.5 * ((2 * g0) + (-gm + g1) * s + (2 * gm - 5 * g0 + 4 * g1 - g2) * s ** 2 + (-gm + 3 * g0 - 3 * g1 + g2) * s ** 3)
    i = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
    if not len(i):
        return None
    i = int(i[0])
    return float(s[i] + (0 - v[i]) / (v[i + 1] - v[i]) * (s[i + 1] - s[i]))


def one_switch_time(gm: float, g0: float, g1: float, g2: float) -> float | None:
    """Speed a before (from the two earlier frames) and b after (from the two later frames), one
    change at s inside the interval: g0 + a s + b (1 - s) = g1. Returns the crossing time in [0, 1]."""
    a, b = g0 - gm, g2 - g1
    if abs(a - b) <= MIN_SPEED_CHANGE * max(abs(a), abs(b), 1e-9):
        return None
    s = (g1 - g0 - b) / (a - b)
    if not -FIT_TOLERANCE <= s <= 1 + FIT_TOLERANCE:
        return None
    s = float(np.clip(s, 0, 1))
    at_switch = g0 + a * s
    if at_switch >= 0:                      # crossed before the change
        return -g0 / a if a > 0 else None
    return s + (0 - at_switch) / b if b > 0 else None


def predict(g: np.ndarray, times: np.ndarray) -> dict[str, float | None]:
    """Event time by each method from the progress values g at the kept-frame times."""
    k = bracket(g)
    if k is None:
        return dict.fromkeys(METHODS)
    step = times[k + 1] - times[k]
    lin = linear_time(g[k], g[k + 1])
    out = {"linear": times[k] + lin * step, "cubic": times[k] + lin * step, "one_switch": times[k] + lin * step}
    if k >= 1 and k + 2 < len(g) and np.isfinite(g[k - 1]) and np.isfinite(g[k + 2]):
        c = cubic_time(g[k - 1], g[k], g[k + 1], g[k + 2])
        s = one_switch_time(g[k - 1], g[k], g[k + 1], g[k + 2])
        if c is not None:
            out["cubic"] = times[k] + c * step
        if s is not None and 0 <= s <= 1:
            out["one_switch"] = times[k] + s * step
    return out


def score(cases: list[dict]) -> dict:
    """cases: {'certified', 'true': (t1, t2), 'pred': {method: (t1, t2)}, 'shown': {model: bool | None}}"""
    out = {}
    for name, sel in (("uncertified", [c for c in cases if not c["certified"]]), ("certified", [c for c in cases if c["certified"]])):
        block = {"cases": len(sel)}
        for m in METHODS:
            ok = [c for c in sel if c["pred"][m][0] is not None and c["pred"][m][1] is not None]
            wrong = int(sum(c["pred"][m][0] >= c["pred"][m][1] for c in ok))
            err = [abs(c["pred"][m][i] - c["true"][i]) for c in ok for i in (0, 1)]
            block[m] = {"predicted": len(ok), "wrong_order": wrong,
                        "median_time_error": float(np.median(err)) if err else None,
                        "p90_time_error": float(np.quantile(err, 0.9)) if err else None}
        for model in sorted({k for c in sel for k in c["shown"]}):
            seen = [c["shown"][model] for c in sel if c["shown"].get(model) is not None]
            block[f"shown_by_{model}"] = {"measured": len(seen), "wrong_order": sum(not s for s in seen)}
        # the cases where the straight line gets the order wrong: what do the four-frame methods do there?
        hard = [c for c in sel if c["pred"]["linear"][0] is not None and c["pred"]["linear"][1] is not None
                and c["pred"]["linear"][0] >= c["pred"]["linear"][1]]
        block["linear_wrong_cases"] = {"cases": len(hard), **{f"{m}_right": int(sum(
            c["pred"][m][0] is not None and c["pred"][m][1] is not None and c["pred"][m][0] < c["pred"][m][1] for c in hard))
            for m in METHODS[1:]}}
        easy = [c for c in sel if c["pred"]["linear"][0] is not None and c["pred"]["linear"][1] is not None
                and c["pred"]["linear"][0] < c["pred"]["linear"][1]]
        block["linear_right_cases"] = {"cases": len(easy), **{f"{m}_wrong": int(sum(
            c["pred"][m][0] is not None and c["pred"][m][1] is not None and c["pred"][m][0] >= c["pred"][m][1] for c in easy))
            for m in METHODS[1:]}}
        out[name] = block
    return out


def synthetic() -> dict:
    """Holdout scenes: exact positions at the kept frames (every 2nd / 4th / 8th of 240 fps)."""
    scenes = {s["seed"]: s for s in json.loads((ROOT / "trust-study/holdout/scenes.json").read_text(encoding="utf-8"))}
    rows = [json.loads(l) for f in ("records_shard0.jsonl", "records_shard1.jsonl")
            for l in (ROOT / "trust-study/holdout" / f).read_text(encoding="utf-8").splitlines()]
    by_family: dict[str, list[dict]] = {}
    done = set()
    shown = {}
    for r in rows:
        if r["method"].startswith("neural"):
            shown.setdefault((r["seed"], r["stride"]), {})[r["method"]] = r["output_correct"]
    for r in rows:
        key = (r["seed"], r["stride"])
        if key in done:
            continue
        done.add(key)
        scene = scenes[r["seed"]]
        times = np.arange(0, ts.FRAMES, r["stride"]) / ts.FPS
        first, second = ("red", "blue") if scene["true_gap_ms"] > 0 else ("blue", "red")
        pred = {}
        g = {c: np.array([ts.progress_at(t, scene["family"], ts.Motion(**scene["motions"][c])) for t in times]) for c in (first, second)}
        p1, p2 = predict(g[first], times), predict(g[second], times)
        for m in METHODS:
            pred[m] = (p1[m], p2[m])
        case = {"certified": r["tier1"]["order"] == r["true_order"], "pred": pred, "shown": shown.get(key, {}),
                "true": (scene["motions"][first]["crossing"], scene["motions"][second]["crossing"])}
        by_family.setdefault(scene["family"], []).append(case)
        by_family.setdefault("all", []).append(case)
    return {fam: score(cases) for fam, cases in by_family.items()}


def real(name: str) -> dict:
    """Carom / external: truth positions at the kept frames of every recording."""
    if name == "carom":
        truth = json.loads((ROOT / "trust-study/carom/truth.json").read_text(encoding="utf-8"))
        pos = np.load(ROOT / "trust-study/carom/truth_positions.npy")
        rows = [json.loads(l) for l in (ROOT / "trust-study/carom/records.jsonl").read_text(encoding="utf-8").splitlines()]
        rows += [json.loads(l) for l in (ROOT / "trust-study/models/carom/records.jsonl").read_text(encoding="utf-8").splitlines()]
        stretch = {s0: (lo, hi) for s0, lo, hi in rc.stretches([p for p in truth["pairs"] if p["usable"]])}
        kept = lambda p, stride, phase: np.arange(stretch[p["segment"][0]][0] + (phase - stretch[p["segment"][0]][0]) % stride,
                                                  stretch[p["segment"][0]][1] + 1, stride)  # noqa: E731
    else:
        truth = json.loads((ROOT / "trust-study/external/truth.json").read_text(encoding="utf-8"))
        pos = np.load(ROOT / "trust-study/external/truth_positions.npy")
        rows = [json.loads(l) for l in (ROOT / "trust-study/external/records_interp.jsonl").read_text(encoding="utf-8").splitlines()]
        rows += [json.loads(l) for l in (ROOT / "trust-study/models/external/records_interp.jsonl").read_text(encoding="utf-8").splitlines()]
        n = ex.SEGMENT[1] - ex.SEGMENT[0] + 1
        kept = lambda p, stride, phase: np.arange(phase, n, stride)  # noqa: E731
    pairs = {p["pair_id"]: p for p in truth["pairs"] if p["usable"]}
    tier1, shown = {}, {}
    for r in rows:
        key = (r["pair_id"], r["stride"], r["phase"])
        if r["method"] == "baseline_nearest":
            tier1[key] = r["tier1"]["order"] == "cause_first"
        if r["method"].startswith("neural"):
            shown.setdefault(key, {})[r["method"]] = r["output_correct"]
    groups: dict[str, list[dict]] = {}
    for (pid, stride, phase), certified in tier1.items():
        p = pairs[pid]
        idx = kept(p, stride, phase)
        w0, w1 = p["window"]
        times = idx.astype(float)
        pred = {}
        res = []
        for spec in (p["first"], p["second"]):
            g = rc.progress(pos[idx], spec)
            # the event is looked for inside the pair's window (as the study does); the two outer kept
            # frames that the four-frame methods need may lie just outside it
            inside = (times >= w0 - stride) & (times <= w1 + stride)
            g = np.where(inside, g, np.nan)
            res.append(predict(g, times))
        for m in METHODS:
            pred[m] = (res[0][m], res[1][m])
        case = {"certified": certified, "pred": pred, "shown": shown.get((pid, stride, phase), {}),
                "true": (p["first_time"], p["second_time"])}
        for g in (p["family"], "all", f"stride {stride}"):
            groups.setdefault(g, []).append(case)
    return {g: score(cases) for g, cases in groups.items()}


def main() -> None:
    summary = {"synthetic": synthetic(), "carom": real("carom"), "external": real("external")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    names = {"synthetic": "합성 홀드아웃(시간 단위: 초)", "carom": "3쿠션 당구(시간 단위: 프레임)", "external": "외부 영상(시간 단위: 프레임)"}
    md = ["# 탐색: 앞뒤 네 장을 보는 순서 인식 보간은 효과가 있을까 (사후 탐색, 사전 등록 아님)", "",
          "이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다. 프레임을 그리지 않고 궤적 수준에서만 본 탐색입니다.", "",
          "- linear: 사건 앞뒤 두 장을 직선으로 이음(시험한 세 모델이 실제로 보여 주는 것과 거의 같음)",
          "- cubic: 앞뒤 네 장을 지나는 곡선",
          "- one_switch: 구간 안에서 속도가 한 번 바뀐다고 보고, 바깥 두 장에서 앞뒤 속도를 재서 바뀐 시점을 계산(맞지 않으면 직선으로 대체)", "",
          "원본만 보는 판별이 인증하지 못한 사례(보간 결과가 추측인 사례)만 채점했습니다.", ""]
    for key, data in summary.items():
        md += [f"## {names[key]}", "",
               "| 묶음 | 미인증 사례 | linear 오답 | cubic 오답 | one_switch 오답 | RIFE 실제 출력 오답 / 측정 | IFRNet | CAIN | 시각 오차 중앙값(linear / cubic / one_switch) |",
               "|---|---:|---:|---:|---:|---|---|---|---|"]
        for group, s in data.items():
            u = s["uncertified"]
            if not u["cases"]:
                continue
            shown = lambda m: (f"{u[m]['wrong_order']} / {u[m]['measured']}" if m in u else "-")  # noqa: E731
            err = " / ".join("NA" if u[m]["median_time_error"] is None else f"{u[m]['median_time_error']:.3g}" for m in METHODS)
            md.append(f"| {group} | {u['cases']} | {u['linear']['wrong_order']} | {u['cubic']['wrong_order']} | {u['one_switch']['wrong_order']} | "
                      f"{shown('shown_by_neural_rife_v46')} | {shown('shown_by_neural_ifrnet_gopro')} | {shown('shown_by_neural_cain')} | {err} |")
        a = data["all"]["uncertified"]
        md += ["", f"직선이 순서를 틀린 {a['linear_wrong_cases']['cases']}개 중 cubic이 맞힌 것 {a['linear_wrong_cases']['cubic_right']}개, "
                   f"one_switch가 맞힌 것 {a['linear_wrong_cases']['one_switch_right']}개. "
                   f"직선이 맞힌 {a['linear_right_cases']['cases']}개 중 cubic이 틀린 것 {a['linear_right_cases']['cubic_wrong']}개, "
                   f"one_switch가 틀린 것 {a['linear_right_cases']['one_switch_wrong']}개.", ""]
    (OUT / "결과.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[9:]))


if __name__ == "__main__":
    main()
