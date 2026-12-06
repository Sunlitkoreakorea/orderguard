"""Post hoc: inputs whose kept frames cannot decide the order, and what the three models showed there.

Written after the results were known (2026-11-22). Runs no network. It reads the frozen records of the
synthetic holdout (RIFE, IFRNet: trust-study/holdout; CAIN: trust-study/models-holdout) and of the three
real videos (cradle, carom, overhead replay), and does three things.

1. same interval   For each input, do the two crossings fall between the same two kept frames?
                   Then no kept frame can lie between the events.
2. twin world      For every such synthetic input, build a second motion that passes through exactly the
                   same positions at every kept frame but crosses in the opposite order (inside that one
                   interval each ball goes straight to the line, then straight on to its next kept
                   position; the gap between the two crossings keeps its size and changes its sign, and
                   the pair of crossing times is placed where the speeds stay most moderate).
                   Render it with the frozen renderer and check
                     - its kept frames are pixel-identical to the recorded input frames (SHA-256),
                     - read at 240 fps with the frozen reader, its order is the opposite one,
                     - its speeds stay inside the range the scene generator itself uses.
                   A model's output depends only on the kept frames, so the recorded output is also its
                   output for the twin world. It is therefore wrong in exactly one of the two worlds.
3. agreement       How often the three models show the same order where the order is not certified, and
                   how often that shared order is wrong.

Writes trust-study/order-ambiguity/summary.json and 결과.md.
Usage: python tools/describe_order_ambiguity.py [--no-twins | --reuse]
       --reuse takes the twin checks from the last summary.json instead of rendering them again (about 7 minutes).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_trust_study as rts  # noqa: E402

TS = ROOT / "trust-study"
OUT = TS / "order-ambiguity"
MODELS = {"neural_rife_v46": "RIFE", "neural_ifrnet_gopro": "IFRNet", "neural_cain": "CAIN"}
GENERATOR_SPEED = (100.0, 1500.0)      # px/s: slowest and fastest speed draw_motion can produce (stress family: 100-250, times 3-6)


def load(*paths: Path) -> list[dict]:
    return [json.loads(line) for p in paths for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def shown(r: dict) -> str:
    """right / wrong / unreadable, for one model output."""
    return "unreadable" if r["output_correct"] is None else "right" if r["output_correct"] else "wrong"


# ---------------------------------------------------------------- synthetic holdout

def interval_of(t: float, step: float) -> int:
    return math.floor(t / step)


def twin_progress(scene: dict, color: str, t: float, lo: float, hi: float, cross: float) -> float:
    """Same as the scene outside (lo, hi); inside, straight to the line at `cross`, then straight to the next kept position."""
    m = rts.Motion(**scene["motions"][color])
    if t <= lo or t >= hi:
        return rts.progress_at(t, scene["family"], m)
    a, b = rts.progress_at(lo, scene["family"], m), rts.progress_at(hi, scene["family"], m)
    return a * (cross - t) / (cross - lo) if t <= cross else b * (t - cross) / (hi - cross)


def twin_crossings(scene: dict, lo: float, hi: float) -> tuple[dict, float, list]:
    """Crossing times of the twin world: the same gap size in the opposite order.

    Where the two crossings sit inside the interval is free; it is chosen so that the four straight
    pieces (each ball before and after its crossing) stay as close to the generator's speed range as
    possible. Returns the times and the worst ratio by which a speed leaves that range (<= 1: inside)."""
    cross = {c: scene["motions"][c]["crossing"] for c in ("red", "blue")}
    late, early = sorted(cross, key=cross.get)            # the ball that crossed first becomes the later one
    gap = abs(cross["red"] - cross["blue"])
    ends = {c: (rts.progress_at(lo, scene["family"], rts.Motion(**scene["motions"][c])),
                rts.progress_at(hi, scene["family"], rts.Motion(**scene["motions"][c]))) for c in cross}
    best = None
    for s in np.linspace(lo, hi - gap, 402)[1:-1]:
        times = {early: float(s), late: float(s + gap)}
        speeds = [v for c in cross for v in (-ends[c][0] / (times[c] - lo), ends[c][1] / (hi - times[c]))]
        cost = max(max(speeds) / GENERATOR_SPEED[1], GENERATOR_SPEED[0] / min(speeds))
        if best is None or cost < best[1]:
            best = (times, cost, speeds)
    return best[0], best[1], best[2]


def twin_check(scene: dict, stride: int, record: dict) -> dict:
    step = stride / rts.FPS
    cross = {c: scene["motions"][c]["crossing"] for c in ("red", "blue")}
    k = interval_of(cross["red"], step)
    lo, hi = k * step, (k + 1) * step
    swapped, cost, twin_speeds = twin_crossings(scene, lo, hi)

    def center_x(s: dict, color: str, t: float) -> float:
        d, r = s["direction"], s["radius"]
        return s["finish_x"] - d * r + d * twin_progress(s, color, t, lo, hi, swapped[color])

    original = rts.center_x
    rts.center_x = center_x
    try:
        frames = np.stack([rts.render(scene, i / rts.FPS) for i in range(rts.FRAMES)])
    finally:
        rts.center_x = original
    kept = [rts.sha256_array(frames[i]) for i in range(0, rts.FRAMES, stride)]
    read = rts.read_order(scene, frames)
    speeds = twin_speeds
    opposite = "blue_first" if record["true_order"] == "red_first" else "red_first"
    return {"kept_frames_identical": kept == record["input_sha256"], "kept_frames": len(kept),
            "twin_order": opposite, "twin_read_at_240fps": read["order"], "twin_read_is_opposite": read["order"] == opposite,
            "twin_gap_ms": 1000 * abs(swapped["red"] - swapped["blue"]),
            "twin_speed_min": min(speeds), "twin_speed_max": max(speeds),
            "twin_speed_in_generator_range": bool(cost <= 1.0)}


def crossing_window(a: float, b: float, lo: float, hi: float, error: float) -> tuple[float, float]:
    """Earliest and latest time a ball can cross, when it is at a (< 0) at the kept frame lo and at b (> 0) at the kept
    frame hi, moves forward only with a speed inside the generator's range, and each position is known to +-error px."""
    slow, fast = GENERATOR_SPEED
    before = (max(-a - error, 0.0), -a + error)          # shortest and longest distance still to go at lo
    after = (max(b - error, 0.0), b + error)             # shortest and longest distance past the line at hi
    earliest = max(lo + before[0] / fast, hi - after[1] / slow)
    latest = min(lo + before[1] / slow, hi - after[0] / fast)
    return max(earliest, lo), min(latest, hi)


def speed_limit(scenes: dict, keys: list, errors=(0.0, 0.25, 0.5, 1.0, 1.5)) -> dict:
    """With speeds limited to the generator's range, can the two balls still cross in either order?
    Exact for any forward motion inside the speed range (no built example needed). 'shown inside' also asks that the
    kept frames themselves show both crossings inside the interval once the position error is allowed for."""
    rows = []
    for e in errors:
        n = Counter()
        for seed, stride in keys:
            s, step = scenes[seed], stride / rts.FPS
            m = {c: rts.Motion(**s["motions"][c]) for c in ("red", "blue")}
            first, second = sorted(m, key=lambda c: m[c].crossing)
            lo = interval_of(m[first].crossing, step) * step
            hi = lo + step
            p = {c: (rts.progress_at(lo, s["family"], m[c]), rts.progress_at(hi, s["family"], m[c])) for c in m}
            # the opposite order needs the ball that really crossed first to be able to cross after the other one
            both = crossing_window(*p[first], lo, hi, e)[1] > crossing_window(*p[second], lo, hi, e)[0]
            shown = all(p[c][0] < -e and p[c][1] > e for c in m)
            n["both_orders_possible" if both else "one_order_only"] += 1
            if shown:
                n["shown_inside"] += 1
                n["shown_inside_one_order_only"] += not both
        rows.append({"position_error_px": e, "inputs": len(keys), "one_order_only": n["one_order_only"], "both_orders_possible": n["both_orders_possible"],
                     "kept_frames_show_both_crossings_inside": n["shown_inside"], "of_those_one_order_only": n["shown_inside_one_order_only"]})
    return {"speed_range_px_s": list(GENERATOR_SPEED), "rows": rows}


def synthetic(twins: bool, reuse: dict | None = None) -> dict:
    rows = [r for r in load(TS / "holdout" / "records_shard0.jsonl", TS / "holdout" / "records_shard1.jsonl",
                            TS / "models-holdout" / "records_shard0.jsonl") if r["method"] in MODELS]
    scenes = {s["seed"]: s for s in json.loads((TS / "holdout" / "scenes.json").read_text(encoding="utf-8"))}
    inputs: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        inputs[(r["seed"], r["stride"])][MODELS[r["method"]]] = r
    assert all(len(d) == 3 for d in inputs.values())

    info = {}
    for (seed, stride), d in inputs.items():
        r0, s = d["RIFE"], scenes[seed]
        step = stride / rts.FPS
        tr, tb = s["motions"]["red"]["crossing"], s["motions"]["blue"]["crossing"]
        info[(seed, stride)] = {"seed": seed, "stride": stride, "input_fps": r0["input_fps"], "family": r0["family"],
                                "true_gap_ms": abs(r0["true_gap_ms"]), "true_order": r0["true_order"],
                                "certified": r0["tier1"]["order"] in ("red_first", "blue_first"), "tier1": r0["tier1"]["order"],
                                "same_interval": interval_of(tr, step) == interval_of(tb, step),
                                "shown": {m: shown(d[m]) for m in MODELS.values()},
                                "shown_order": {m: d[m]["output"]["order"] for m in MODELS.values()}}

    # the reversals, by input
    reversal_inputs = sorted(k for k, v in info.items() if not v["certified"] and "wrong" in v["shown"].values())
    reversals = [{**{f: info[k][f] for f in ("seed", "stride", "input_fps", "family", "true_gap_ms", "same_interval", "shown")},
                  "models_wrong": sum(v == "wrong" for v in info[k]["shown"].values())} for k in reversal_inputs]

    # same interval or not, against certification and against what each model showed
    table = Counter((v["same_interval"], v["certified"]) for v in info.values())
    per_model = {}
    for m in MODELS.values():
        c = Counter((v["same_interval"], v["shown"][m]) for v in info.values() if not v["certified"])
        per_model[m] = {"same_interval": {s: c[(True, s)] for s in ("right", "wrong", "unreadable")},
                        "kept_frame_between_but_not_certified": {s: c[(False, s)] for s in ("right", "wrong", "unreadable")}}

    # agreement of the three models
    def agreement(keys):
        n = Counter()
        for k in keys:
            v = info[k]
            if "unreadable" in v["shown"].values():
                n["some_output_unreadable"] += 1
            elif len(set(v["shown_order"].values())) == 1:
                n["all_three_agree"] += 1
                n["all_three_agree_and_wrong"] += v["shown"]["RIFE"] == "wrong"
            else:
                n["models_disagree"] += 1
        return {f: n[f] for f in ("all_three_agree", "all_three_agree_and_wrong", "models_disagree", "some_output_unreadable")}

    out = {"inputs": len(info),
           "reversals": {"count": sum(r["models_wrong"] for r in reversals), "distinct_inputs": len(reversals),
                         "by_model": {m: sum(r["shown"][m] == "wrong" for r in reversals) for m in MODELS.values()},
                         "all_in_same_interval": all(r["same_interval"] for r in reversals),
                         "all_three_models_wrong": sum(r["models_wrong"] == 3 for r in reversals),
                         "true_gap_ms_range": [min(r["true_gap_ms"] for r in reversals), max(r["true_gap_ms"] for r in reversals)],
                         "inputs": reversals},
           "same_interval_vs_certified": {"same_interval_certified": table[(True, True)], "same_interval_not_certified": table[(True, False)],
                                          "kept_frame_between_certified": table[(False, True)], "kept_frame_between_not_certified": table[(False, False)]},
           "not_certified_by_model": per_model,
           "agreement_not_certified": agreement([k for k, v in info.items() if not v["certified"]]),
           "agreement_same_interval": agreement([k for k, v in info.items() if v["same_interval"]]),
           "agreement_all_inputs": agreement(list(info))}
    out["speed_limit"] = speed_limit(scenes, [k for k, v in info.items() if v["same_interval"]])

    if twins:
        checks = {}
        for k in sorted(k for k, v in info.items() if v["same_interval"]):
            checks[k] = reuse[k] if reuse else twin_check(scenes[k[0]], k[1], inputs[k]["RIFE"])
            print("twin", k, {f: checks[k][f] for f in ("kept_frames_identical", "twin_read_is_opposite", "twin_speed_in_generator_range")}, flush=True)
        ok = [k for k, c in checks.items() if c["kept_frames_identical"] and c["twin_read_is_opposite"]]
        both = {}
        for m in MODELS.values():
            c = Counter(info[k]["shown"][m] for k in ok)
            # the same output video: right in the recorded world means wrong in the twin world, and the other way round
            both[m] = {"readable_outputs": c["right"] + c["wrong"], "wrong_in_recorded_world": c["wrong"], "wrong_in_twin_world": c["right"],
                       "unreadable": c["unreadable"]}
        out["twins"] = {"same_interval_inputs": len(checks),
                        "by_input_fps": {str(int(f)): n for f, n in sorted(Counter(info[k]["input_fps"] for k in checks).items())},
                        "kept_frames_pixel_identical": sum(c["kept_frames_identical"] for c in checks.values()),
                        "twin_read_opposite_at_240fps": sum(c["twin_read_is_opposite"] for c in checks.values()),
                        "both_checks_hold": len(ok),
                        "not_resolved_at_240fps": {"inputs": len(checks) - len(ok),
                                                   "twin_gap_ms": [min((c["twin_gap_ms"] for k, c in checks.items() if k not in ok), default=None),
                                                                   max((c["twin_gap_ms"] for k, c in checks.items() if k not in ok), default=None)],
                                                   "with_speed_inside_generator_range": sum(c["twin_speed_in_generator_range"] for k, c in checks.items() if k not in ok)},
                        "in_range_and_both_checks_hold": sum(checks[k]["twin_speed_in_generator_range"] for k in ok),
                        "twin_speeds_inside_generator_range": sum(c["twin_speed_in_generator_range"] for c in checks.values()),
                        "in_range_by_input_fps": {str(int(f)): sum(c["twin_speed_in_generator_range"] for k, c in checks.items() if info[k]["input_fps"] == f)
                                                  for f in sorted({info[k]["input_fps"] for k in checks})},
                        "reversal_inputs_twin_in_range": sum(checks[k]["twin_speed_in_generator_range"] for k in reversal_inputs),
                        "generator_speed_range_px_s": list(GENERATOR_SPEED),
                        "twin_speed_px_s": [min(c["twin_speed_min"] for c in checks.values()), max(c["twin_speed_max"] for c in checks.values())],
                        "models_on_the_two_worlds": both,
                        "per_input": [{"seed": k[0], "stride": k[1], **c} for k, c in checks.items()]}
    return out


# ---------------------------------------------------------------- real videos

def real(name: str, record_paths: list[Path]) -> dict:
    rows = [r for r in load(*record_paths) if r["method"] in MODELS]
    truth = {p["pair_id"]: p for p in json.loads((TS / name / "truth.json").read_text(encoding="utf-8"))["pairs"]}
    cases: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        cases[(r["pair_id"], r["stride"], r["phase"])][MODELS[r["method"]]] = r

    def same_interval(pair_id: int, stride: int, phase: int) -> bool:
        p = truth[pair_id]                 # kept frames are the frames whose index is phase modulo stride
        return math.floor((p["first_time"] - phase) / stride) == math.floor((p["second_time"] - phase) / stride)

    per_model = {}
    for m in MODELS.values():
        c = Counter()
        for (pid, stride, phase), d in cases.items():
            if m in d and d[m]["tier1"]["order"] != "cause_first":
                c[(same_interval(pid, stride, phase), shown(d[m]))] += 1
        per_model[m] = {"same_interval": {s: c[(True, s)] for s in ("right", "wrong", "unreadable")},
                        "kept_frame_between_but_not_certified": {s: c[(False, s)] for s in ("right", "wrong", "unreadable")}}

    n, wrong_pairs = Counter(), set()
    for (pid, stride, phase), d in cases.items():
        if len(d) < 3 or d["RIFE"]["tier1"]["order"] == "cause_first":
            continue                       # only cases all three models ran on (CAIN: 2- and 4-frame spacing), order not certified
        s = [shown(d[m]) for m in MODELS.values()]
        if "unreadable" in s:
            n["some_output_unreadable"] += 1
        elif len(set(s)) == 1:
            n["all_three_agree"] += 1
            if s[0] == "wrong":
                n["all_three_agree_and_wrong"] += 1
                wrong_pairs.add(pid)
        else:
            n["models_disagree"] += 1
    return {"not_certified_by_model": per_model,
            "agreement_not_certified": {f: n[f] for f in ("all_three_agree", "all_three_agree_and_wrong", "models_disagree", "some_output_unreadable")},
            "all_three_wrong_pairs": [{"pair_id": p, "label": truth[p]["label"], "family": truth[p]["family"],
                                       "true_gap_frames": truth[p]["true_gap_frames"]} for p in sorted(wrong_pairs)]}


def cradle() -> dict:
    """The Newton's cradle video: one case = (impact, side, distance, spacing, start); all three models ran on every case."""
    rows = [r for r in load(TS / "real" / "records.jsonl", TS / "models" / "cradle" / "records.jsonl") if r["method"] in MODELS]
    events = {(e["contact_frame"], e["side"], e["d"]): e
              for e in json.loads((TS / "real" / "truth.json").read_text(encoding="utf-8"))["events"]}
    cases: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        cases[(r["contact_frame"], r["side"], r["d"], r["stride"], r["phase"])][MODELS[r["method"]]] = r

    def same_interval(key: tuple) -> bool:
        e, stride, phase = events[key[:3]], key[3], key[4]      # kept frames are the frames whose index is phase modulo stride
        return math.floor((e["cause_frame"] - phase) / stride) == math.floor((e["effect_frame"] - phase) / stride)

    per_model = {}
    for m in MODELS.values():
        c = Counter((same_interval(k), shown(d[m])) for k, d in cases.items() if m in d and d[m]["tier1"]["order"] != "cause_first")
        per_model[m] = {"same_interval": {s: c[(True, s)] for s in ("right", "wrong", "unreadable")},
                        "kept_frame_between_but_not_certified": {s: c[(False, s)] for s in ("right", "wrong", "unreadable")}}
    n, impacts = Counter(), set()
    for k, d in cases.items():
        if len(d) < 3 or d["RIFE"]["tier1"]["order"] == "cause_first":
            continue
        s = [shown(d[m]) for m in MODELS.values()]
        if "unreadable" in s:
            n["some_output_unreadable"] += 1
        elif len(set(s)) == 1:
            n["all_three_agree"] += 1
            if s[0] == "wrong":
                n["all_three_agree_and_wrong"] += 1
                impacts.add(k[0])
        else:
            n["models_disagree"] += 1
    return {"not_certified_by_model": per_model,
            "agreement_not_certified": {f: n[f] for f in ("all_three_agree", "all_three_agree_and_wrong", "models_disagree", "some_output_unreadable")},
            "all_three_wrong_impacts": sorted(impacts)}


# ---------------------------------------------------------------- report

def report(s: dict) -> str:
    syn, rev = s["synthetic"], s["synthetic"]["reversals"]
    mark = {"right": "맞음", "wrong": "**뒤집힘**", "unreadable": "읽을 수 없음"}
    L = ["# 남긴 프레임이 순서를 정해 주지 못하는 입력과, 그 입력에서 세 모델이 보여 준 것 (사후 분석)", "",
         "이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다. 결과를 본 뒤에 만든 분석이고, 신경망을 새로 실행하지 않았습니다. "
         "고정된 기록(합성 홀드아웃, 요람, 당구, 외부 영상)과 고정된 장면 생성 코드만 썼습니다. 도구: `tools/describe_order_ambiguity.py`", "",
         "## 1. 뒤집힌 출력 12개는 입력 5개에서 나왔습니다 (합성 홀드아웃)", "",
         f"세 모델의 뒤집힌 출력은 모두 {rev['count']}개(RIFE {rev['by_model']['RIFE']}, IFRNet {rev['by_model']['IFRNet']}, CAIN {rev['by_model']['CAIN']})이고, "
         f"서로 다른 입력 {rev['distinct_inputs']}개에서 나왔습니다. 다섯 입력 모두 두 사건이 같은 두 남긴 프레임 사이에서 일어났습니다. "
         f"실제 사건 간격은 {rev['true_gap_ms_range'][0]:.2f}~{rev['true_gap_ms_range'][1]:.2f} ms이고, 남긴 프레임 간격은 33.3 ms입니다.", "",
         "| 입력 (장면 번호) | 입력 프레임률 | 실제 사건 간격 | 두 사건이 같은 남긴 프레임 간격 안 | RIFE | IFRNet | CAIN |", "|---|---:|---:|---|---|---|---|"]
    for r in rev["inputs"]:
        L.append(f"| {r['seed']} | {r['input_fps']:.0f} fps | {r['true_gap_ms']:.2f} ms | {'예' if r['same_interval'] else '아니오'} | "
                 + " | ".join(mark[r["shown"][m]] for m in MODELS.values()) + " |")
    L += ["", f"세 모델이 모두 같은 잘못된 순서를 보여 준 입력은 {rev['all_three_models_wrong']}개입니다.", ""]

    t = syn["same_interval_vs_certified"]
    L += ["## 2. 두 사건이 같은 남긴 프레임 간격 안에 있으면 인증되지 않습니다", "",
          f"합성 홀드아웃의 입력 {syn['inputs']}개(장면 120개 x 간격 3가지)를 나눈 표입니다.", "",
          "| | 인증됨 | 인증 안 됨 |", "|---|---:|---:|",
          f"| 두 사건이 같은 간격 안 (사이에 남긴 프레임 없음) | {t['same_interval_certified']} | {t['same_interval_not_certified']} |",
          f"| 두 사건 사이에 남긴 프레임이 있음 | {t['kept_frame_between_certified']} | {t['kept_frame_between_not_certified']} |", "",
          "인증되지 않은 입력에서 모델이 보여 준 순서:", "",
          "| 모델 | 같은 간격 안: 맞음 / 뒤집힘 / 읽을 수 없음 | 사이에 남긴 프레임이 있지만 여유 안이라 미인증: 맞음 / 뒤집힘 / 읽을 수 없음 |", "|---|---|---|"]
    for m, d in syn["not_certified_by_model"].items():
        a, b = d["same_interval"], d["kept_frame_between_but_not_certified"]
        L.append(f"| {m} | {a['right']} / {a['wrong']} / {a['unreadable']} | {b['right']} / {b['wrong']} / {b['unreadable']} |")
    L.append("")

    if "twins" in syn:
        w = syn["twins"]
        L += ["## 3. 같은 남긴 프레임, 반대 순서: 반대 순서 움직임을 실제로 만들었습니다", "",
              f"두 사건이 같은 간격 안에 있는 입력 {w['same_interval_inputs']}개마다, 모든 남긴 프레임에서 두 물체의 위치가 기록과 똑같고 "
              "그 한 간격 안에서만 선을 넘는 순서가 반대인 움직임을 만들었습니다. 사건 간격의 크기는 기록과 같게 두고 순서만 바꿨으며, "
              "간격 안에서 두 통과 시각을 어디에 둘지는 속력이 가장 덜 극단적이 되도록 골랐습니다. 고정된 그리기 코드로 그렸습니다.", "",
              "| 확인한 것 | 입력 |", "|---|---:|",
              f"| 반대 순서 움직임의 남긴 프레임이 기록된 입력 프레임과 픽셀까지 같음 (SHA-256) | {w['kept_frames_pixel_identical']} / {w['same_interval_inputs']} |",
              f"| 반대 순서 움직임의 통과 시각은 만든 방식대로 반대 순서임 (계산값) | {w['same_interval_inputs']} / {w['same_interval_inputs']} |",
              f"| 반대 순서 움직임을 그린 240 fps 영상을 고정된 판독 코드로 읽어도 순서가 반대임 | {w['twin_read_opposite_at_240fps']} / {w['same_interval_inputs']} |",
              f"| 반대 순서 움직임의 속력이 장면 생성기가 쓰는 범위({w['generator_speed_range_px_s'][0]:.0f}~{w['generator_speed_range_px_s'][1]:.0f} px/s) 안 | "
              f"{w['twin_speeds_inside_generator_range']} / {w['same_interval_inputs']} |",
              f"| 위 세 가지(픽셀 일치, 240 fps 판독, 속력 범위)가 모두 성립 | {w['in_range_and_both_checks_hold']} / {w['same_interval_inputs']} |", "",
              f"240 fps 판독이 반대 순서를 읽지 못한 {w['not_resolved_at_240fps']['inputs']}개는 반대 순서 움직임의 사건 간격이 "
              f"{w['not_resolved_at_240fps']['twin_gap_ms'][0]:.2f}~{w['not_resolved_at_240fps']['twin_gap_ms'][1]:.2f} ms로 240 fps의 한 프레임(4.17 ms)보다 짧고, "
              f"속력이 범위 밖인 경우입니다(범위 안인 것 {w['not_resolved_at_240fps']['with_speed_inside_generator_range']}개). "
              "240 fps 영상에서도 두 사건 사이에 프레임이 없어 판독 코드의 직선 추정이 순서를 가르지 못했습니다. 아래 표는 이 입력들을 빼고 셌습니다.", "",
              f"반대 순서 움직임의 속력 범위는 {w['twin_speed_px_s'][0]:.0f}~{w['twin_speed_px_s'][1]:.0f} px/s입니다. "
              "입력 프레임률별 수(전체 / 속력이 범위 안): "
              + ", ".join(f"{k} fps {v}개 / {w['in_range_by_input_fps'][k]}개" for k, v in w["by_input_fps"].items()) + ". "
              f"뒤집힌 출력이 나온 입력 5개의 반대 순서 움직임 중 속력이 범위 안인 것은 {w['reversal_inputs_twin_in_range']}개입니다.", "",
              f"**주의:** 위의 '속력이 범위 안 {w['twin_speeds_inside_generator_range']}개'는 사건 간격의 크기를 기록과 같게 두고 만든 움직임 하나에 대한 수입니다. "
              "간격의 크기를 자유롭게 두면 범위 안에서 반대 순서가 가능한 입력은 더 많습니다. 정확한 수는 아래 3-1절에 있습니다.", "",
              "모델의 출력은 남긴 프레임만으로 정해지므로, 기록된 출력은 반대 순서 움직임에 대한 출력이기도 합니다. "
              "따라서 기록의 세계에서 맞은 출력은 반대 순서의 세계에서는 틀린 출력입니다.", "",
              "| 모델 | 읽을 수 있는 출력 | 기록의 세계에서 틀림 | 반대 순서의 세계에서 틀림 | 읽을 수 없음 |", "|---|---:|---:|---:|---:|"]
        for m, d in w["models_on_the_two_worlds"].items():
            L.append(f"| {m} | {d['readable_outputs']} | {d['wrong_in_recorded_world']} | {d['wrong_in_twin_world']} | {d['unreadable']} |")
        L += ["", "기록의 세계에서 틀린 수가 적은 것은 장면 생성기가 만든 움직임에서 직선으로 이은 추정이 대부분 맞기 때문입니다. "
              "반대 순서의 세계는 직선 추정이 틀리도록 골라 만든 움직임이므로, 두 열의 수를 오류율로 비교하면 안 됩니다. "
              "이 표가 보여 주는 것은 '어떤 출력이든 두 세계 중 정확히 한 곳에서 틀린다'는 점입니다.", ""]

    v = syn["speed_limit"]
    L += ["## 3-1. 속력에 한계를 두면 순서가 정해지는가, 그리고 위치 오차를 넣으면", "",
          f"두 사건이 같은 간격 안에 있는 입력 {v['rows'][0]['inputs']}개에서, 두 물체가 앞으로만 움직이고 속력이 장면 생성기의 범위"
          f"({v['speed_range_px_s'][0]:.0f}~{v['speed_range_px_s'][1]:.0f} px/s) 안이라고 가정했을 때 각 물체가 선을 넘을 수 있는 가장 이른 시각과 가장 늦은 시각을 계산했습니다. "
          "실제로 먼저 넘은 물체의 가장 늦은 시각이 다른 물체의 가장 이른 시각보다 늦으면 두 순서가 모두 가능합니다. 움직임을 따로 만들 필요가 없는 정확한 계산입니다.", "",
          "| 남긴 프레임의 위치 오차 | 한 순서만 가능 | 두 순서 모두 가능 | 남긴 프레임이 '두 통과가 이 간격 안'임을 보여 주는 입력 | 그중 한 순서만 가능 |", "|---|---:|---:|---:|---:|"]
    for r in v["rows"]:
        L.append(f"| ±{r['position_error_px']:.2f} px | {r['one_order_only']} | {r['both_orders_possible']} | {r['kept_frames_show_both_crossings_inside']} | {r['of_those_one_order_only']} |")
    L += ["", "- 위치를 정확히 안다고 하면 속력 한계만으로 순서가 정해지는 입력이 있습니다. 한 물체가 남긴 프레임에서 선에 아주 가까이 있어, 가장 느리게 움직여도 곧 넘을 수밖에 없는 경우입니다.",
          "- 위치에 오차를 허용하면 그런 입력이 줄어들고, ±1 px에서는 없습니다. 선에 그만큼 가까운 위치는 오차 안에서 이미 넘었는지조차 알 수 없기 때문입니다.",
          "- 오차 값은 민감도를 보려고 넣은 값이며 실제 추적기의 오차를 잰 것이 아닙니다. 합성 자료의 인증 여유는 1.5 px입니다.",
          "- 속력 범위는 이 합성 자료를 만든 범위입니다. 실제 영상에서는 물체가 낼 수 있는 속력의 범위를 따로 알아야 하고, 충돌처럼 속력이 갑자기 바뀌는 경우에는 범위가 넓어집니다.", ""]

    L += ["## 4. 세 모델이 같은 순서를 보여 줘도 그 순서가 맞다는 뜻은 아닙니다", "",
          "| 자료 (인증되지 않은 경우만) | 세 모델이 같은 순서 | 그중 틀린 순서 | 모델끼리 다름 | 읽을 수 없는 출력 있음 |", "|---|---:|---:|---:|---:|"]
    for label, a in (("합성 홀드아웃", syn["agreement_not_certified"]), ("요람 (2, 4, 8프레임 간격)", s["cradle"]["agreement_not_certified"]),
                     ("당구 (2, 4프레임 간격)", s["carom"]["agreement_not_certified"]),
                     ("외부 영상 (2, 4프레임 간격)", s["external"]["agreement_not_certified"])):
        L.append(f"| {label} | {a['all_three_agree']} | **{a['all_three_agree_and_wrong']}** | {a['models_disagree']} | {a['some_output_unreadable']} |")
    if s["cradle"]["all_three_wrong_impacts"]:
        L.append(f"- 요람에서 세 모델이 모두 틀린 사례가 나온 충돌 {len(s['cradle']['all_three_wrong_impacts'])}개 (충돌 프레임 "
                 + ", ".join(str(x) for x in s["cradle"]["all_three_wrong_impacts"]) + ")")
    for name, label in (("carom", "당구"), ("external", "외부 영상")):
        p = s[name]["all_three_wrong_pairs"]
        if p:
            L.append(f"- {label}에서 세 모델이 모두 틀린 사례의 사건 쌍 {len(p)}개: " + "; ".join(f"{x['label']} (실제 간격 {x['true_gap_frames']:.2f}프레임)" for x in p))
    L += ["", "실제 영상에서 인증되지 않은 경우에 모델이 보여 준 순서 (맞음 / 뒤집힘 / 읽을 수 없음):", "",
          "| 자료 | 모델 | 두 사건이 같은 간격 안 | 사이에 남긴 프레임이 있지만 미인증 |", "|---|---|---|---|"]
    for name, label in (("cradle", "요람"), ("carom", "당구"), ("external", "외부 영상")):
        for m, d in s[name]["not_certified_by_model"].items():
            a, b = d["same_interval"], d["kept_frame_between_but_not_certified"]
            L.append(f"| {label} | {m} | {a['right']} / {a['wrong']} / {a['unreadable']} | {b['right']} / {b['wrong']} / {b['unreadable']} |")
    L += ["", "## 해석 범위", "",
          "- 사후 분석입니다. 판정 기준을 미리 정하지 않았습니다.",
          "- 반대 순서 움직임은 합성 장면에서만 만들었습니다. 합성 장면은 노출 시간이 없는 그림이라 남긴 프레임이 위치만 담습니다. "
          "실제 영상의 프레임에는 움직임 번짐이 있어 노출 동안의 속력 정보가 조금 들어 있습니다. 그래도 노출과 노출 사이에 일어난 일은 들어 있지 않습니다.",
          "- 같은 간격 안에 있는 입력이 모두 뒤집히는 것은 아닙니다. 모델은 대부분 직선으로 이은 추정과 같은 순서를 보여 주고, 그 추정은 대부분 맞습니다.",
          "- 실제 영상의 '뒤집힘' 수는 고정된 기록 그대로입니다. 당구 실험의 사후 점검에서 출력의 공을 잘못 읽은 것으로 분류된 사례를 빼지 않았습니다.",
          "- 사례는 서로 독립이 아닙니다(같은 장면, 같은 사건 쌍이 여러 간격과 시작 위치에서 반복됨).", ""]
    return "\n".join(L)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    reuse = None
    if "--reuse" in sys.argv:
        old = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        reuse = {(c["seed"], c["stride"]): {k: v for k, v in c.items() if k not in ("seed", "stride")} for c in old["synthetic"]["twins"]["per_input"]}
    s = {"synthetic": synthetic(twins="--no-twins" not in sys.argv, reuse=reuse),
         "cradle": cradle(),
         "carom": real("carom", [TS / "carom" / "records.jsonl", TS / "models" / "carom" / "records.jsonl"]),
         "external": real("external", [TS / "external" / "records_interp.jsonl", TS / "models" / "external" / "records_interp.jsonl"])}
    (OUT / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "결과.md").write_text(report(s), encoding="utf-8")
    brief = json.loads(json.dumps(s))
    brief["synthetic"].get("twins", {}).pop("per_input", None)
    print(json.dumps(brief, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
