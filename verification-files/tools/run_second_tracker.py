"""Scoring the tool's stated orders again, against a second tracker that measures balls by their outline.

The end-to-end test (tools/run_tool_end_to_end.py) judged every stated order against a dense 30 fps
track made with the same colour tracker the tool itself uses. If both followed a wrong object in the
same way, that test could not see it. Here the dense reference is made by tools/shape_tracker.py,
which shares no code, threshold or position with the colour tracker.

Stages (plan: trust-study/second-tracker/PROTOCOL.md, frozen before `track` and `score` were run)

  dev     the two trackers side by side on the development shot (carom frames 0-250, in no evaluation)
  track   the outline tracker on the dense frames of every evaluation shot -> positions_<video>.npy
  score   rerun the tool on every recording (it is deterministic) and, for every order it states,
            strict     the frozen judge of the end-to-end test, with the outline track as reference
            evidence   at the recorded frame the tool shows as evidence, does the outline tracker also
                       see the first ball past its line and the second one short of its own?
  report  summary.json and 결과.md

Usage: python tools/run_second_tracker.py dev | track | score | report
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import orderguard_check as og  # noqa: E402
import run_external_check as external  # noqa: E402
import run_order_aware as oa  # noqa: E402
import run_real_carom as rc  # noqa: E402
import run_tool_end_to_end as e2e  # noqa: E402
import shape_tracker as st  # noqa: E402

OUT = ROOT / "trust-study" / "second-tracker"
DATASETS = ("external", "carom")          # the overhead replay (camera fixed) is the primary video
TOLERANCE_RADII = 0.18                    # the two trackers' centres may differ by this share of a ball radius (3 px at the carom radius)
MIN_FOUND = 0.80                          # a video is informative only if the outline tracker finds each ball in this share of frames ...
MIN_DECIDED = 0.50                        # ... and can say confirmed / contradicted for this share of the stated orders
EVIDENCE = ("confirmed", "within_tolerance", "ball_not_found", "contradicted")
FROZEN = ("tools/shape_tracker.py", "tools/run_second_tracker.py", "tests/test_second_tracker.py", "trust-study/second-tracker/PROTOCOL.md",
          "tools/orderguard_check.py", "tools/run_tool_end_to_end.py", "tools/run_real_carom.py", "tools/run_external_check.py",
          "trust-study/tool-end-to-end/records.jsonl", "trust-study/carom/truth_positions.npy", "trust-study/external/truth_positions.npy")


# ---------------------------------------------------------------- the outline track of every evaluation shot

def shots(dataset: str):
    """(shot start, first dense frame, dense frames, table area) for every evaluation shot of a video."""
    source, _, video = oa.SOURCES[dataset]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    pairs = [p for p in truth["pairs"] if p["usable"]]
    if dataset == "carom":
        _, _, w, h = rc.CROP
        for s0, lo, hi in rc.stretches(pairs):
            yield s0, lo, rc.read_frames(video, lo, hi), rc.polygon_mask(truth["table_polygons"][truth["cuts"].index(s0)], w, h)
    else:
        _, _, w, h = external.CROP
        yield 0, 0, external.read_segment(video), rc.polygon_mask(truth["table_polygon"], w, h)


def compare(colour: np.ndarray, outline: np.ndarray, radius: float | None) -> dict:
    """How the two trackers' positions agree, ball by ball, over the same frames."""
    out = {}
    for j, ball in enumerate(rc.BALLS):
        a, b = ~np.isnan(colour[:, j, 0]), ~np.isnan(outline[:, j, 0])
        both = a & b
        diff = outline[both, j] - colour[both, j]
        d = np.hypot(diff[:, 0], diff[:, 1])
        # the outline position of this ball sits on another ball of the colour tracker: the two disagree about which ball is which
        other = [k for k in range(len(rc.BALLS)) if k != j]
        swapped = sum(bool(both[i]) and any(not np.isnan(colour[i, k, 0]) and np.hypot(*(outline[i, j] - colour[i, k])) < 5.0 for k in other)
                      and np.hypot(*(outline[i, j] - colour[i, j])) > 5.0 for i in range(len(colour)))
        out[ball] = {"frames": int(len(colour)), "colour_found": int(a.sum()), "outline_found": int(b.sum()), "both_found": int(both.sum()),
                     "median_distance_px": float(np.median(d)) if len(d) else None, "p95_distance_px": float(np.percentile(d, 95)) if len(d) else None,
                     "max_distance_px": float(d.max()) if len(d) else None,
                     "mean_offset_px": [float(diff[:, 0].mean()), float(diff[:, 1].mean())] if len(d) else None,
                     "farther_than_one_radius": int((d > radius).sum()) if radius and len(d) else None,
                     "on_another_ball": int(swapped)}
    return out


def dev() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source, _, video = oa.SOURCES["carom"]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    lo, hi = truth["cuts"][0], truth["cuts"][1] - 1
    _, _, w, h = rc.CROP
    pos, info = st.track_shot(rc.read_frames(video, lo, hi), rc.polygon_mask(truth["table_polygons"][0], w, h))
    colour = np.load(source / "truth_positions.npy")[lo:hi + 1]
    out = {"frames": [lo, hi], "tracker": info, "agreement": compare(colour, pos, info["usual_radius"])}
    (OUT / "dev_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def track() -> None:
    assert (OUT / "freeze.json").exists(), "freeze the plan first"
    info = {}
    for dataset in DATASETS:
        colour = np.load(oa.SOURCES[dataset][0] / "truth_positions.npy")
        pos = np.full(colour.shape, np.nan)
        info[dataset] = {}
        for s0, lo, frames, area in shots(dataset):
            started = time.perf_counter()
            p, shot = st.track_shot(frames, area)
            pos[lo:lo + len(frames)] = p
            shot.update(first_frame=int(lo), seconds=round(time.perf_counter() - started, 1),
                        agreement=compare(colour[lo:lo + len(frames)], p, shot["usual_radius"]))
            info[dataset][str(s0)] = shot
            print(dataset, s0, {k: shot[k] for k in ("frames", "usual_radius", "blurred_taken", "found", "seconds")}, flush=True)
        np.save(OUT / f"positions_{dataset}.npy", pos)
    (OUT / "tracking.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- scoring the stated orders

def evidence_status(decision: dict, frame: int, outline: np.ndarray, tolerance: float) -> dict:
    """Does the outline tracker see the tool's separating frame? Signed px past the line, for the first and the second event."""
    first = decision[decision["first"]]
    second = decision["b" if decision["first"] == "a" else "a"]
    past = [float(e["direction"] * (outline[frame, rc.BALLS.index(e["ball"]), "xy".index(e["axis"])] - e["line"])) for e in (first, second)]
    if any(np.isnan(v) for v in past):
        status = "ball_not_found"
    elif past[0] > 0 and past[1] < 0:
        status = "confirmed"
    elif past[0] > -tolerance and past[1] < tolerance:
        status = "within_tolerance"
    else:
        status = "contradicted"
    return {"evidence": status, "first_past_px": None if np.isnan(past[0]) else past[0], "second_past_px": None if np.isnan(past[1]) else past[1]}


def score() -> None:
    assert (OUT / "freeze.json").exists() and (OUT / "tracking.json").exists(), "freeze the plan and run `track` first"
    tracking = json.loads((OUT / "tracking.json").read_text(encoding="utf-8"))
    frozen = {(r["dataset"], r["segment_start"], r["stride"], r["phase"]): r
              for r in map(json.loads, (e2e.OUT / "records.jsonl").read_text(encoding="utf-8").splitlines())}
    log = OUT / "records.jsonl"
    log.unlink(missing_ok=True)
    reproduced = {}
    for dataset in DATASETS:
        colour, _ = e2e.truth_of(dataset)
        outline = np.load(OUT / f"positions_{dataset}.npy")
        models, same = {}, True
        for rec in e2e.recordings(dataset):
            key = (dataset, int(rec["segment_start"]), int(rec["stride"]), int(rec["phase"]))
            model = models.setdefault(key[1], e2e.model_for(dataset, key[1]))
            tolerance = TOLERANCE_RADII * (tracking[dataset][str(key[1])]["usual_radius"] or 0.0)
            report = og.check(rec["inputs"], float(rec["stride"]), model)
            rows = []
            for name, t in report["trackers"].items():
                stated = [d for d in t["decisions"] if d["decision"] == "order_established"]
                same &= len(stated) == frozen[key]["trackers"][name]["counts"]["order_established"]
                for d in stated:
                    frame = int(rec["idx"][d["evidence_frame"]])
                    strict = e2e.judge(d, rec["idx"], outline)
                    rows.append({"dataset": dataset, "shot": key[1], "stride": key[2], "phase": key[3], "tracker": name,
                                 "pair": sorted([list(e2e.identity(d["a"])), list(e2e.identity(d["b"]))]), "first": list(e2e.identity(d[d["first"]])),
                                 "evidence_dense_frame": frame, "colour_verdict": e2e.judge(d, rec["idx"], colour)["verdict"],
                                 "outline_verdict": strict["verdict"], "outline_times": strict["true_times"],
                                 **evidence_status(d, frame, outline, tolerance), "tolerance_px": tolerance})
            with log.open("a", encoding="utf-8") as handle:
                for r in rows:
                    handle.write(json.dumps(r) + "\n")
            mine = [r for r in rows if r["tracker"] == "verified"]
            print(*key, "stated", len(mine), dict(Counter(r["evidence"] for r in mine)), dict(Counter(r["outline_verdict"] for r in mine)), flush=True)
        reproduced[dataset] = bool(same)
    (OUT / "run.json").write_text(json.dumps({"finished": datetime.now(timezone.utc).isoformat(), "rerun_reproduces_frozen_counts": reproduced}, indent=1),
                                  encoding="utf-8")


# ---------------------------------------------------------------- report

def tally(rows: list[dict]) -> dict:
    pairs: dict[tuple, set] = {}
    for r in rows:
        pairs.setdefault((r["shot"], json.dumps(r["pair"])), set()).add(r["evidence"])
    status = Counter("contradicted" if "contradicted" in s else "confirmed" if "confirmed" in s else "undecided" for s in pairs.values())
    return {"stated": len(rows),
            "evidence": {k: sum(r["evidence"] == k for r in rows) for k in EVIDENCE},
            "strict": {v: sum(r["outline_verdict"] == v for r in rows) for v in e2e.VERDICTS},
            "colour": {v: sum(r["colour_verdict"] == v for r in rows) for v in e2e.VERDICTS},
            "evidence_by_strict": {v: {k: sum(r["outline_verdict"] == v and r["evidence"] == k for r in rows) for k in EVIDENCE} for v in e2e.VERDICTS},
            "distinct_pairs": {"all": len(pairs), **{k: status[k] for k in ("confirmed", "undecided", "contradicted")}}}


def summarise() -> dict:
    rows = [json.loads(line) for line in (OUT / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    tracking = json.loads((OUT / "tracking.json").read_text(encoding="utf-8"))
    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    out = {"tolerance_radii": TOLERANCE_RADII, "rerun_reproduces_frozen_counts": run["rerun_reproduces_frozen_counts"], "videos": {}}
    for dataset in DATASETS:
        mine = [r for r in rows if r["dataset"] == dataset]
        found = {b: sum(s["found"][b] for s in tracking[dataset].values()) / sum(s["frames"] for s in tracking[dataset].values()) for b in rc.BALLS}
        agree = {}
        for b in rc.BALLS:
            parts = [s["agreement"][b] for s in tracking[dataset].values()]
            n = sum(p["both_found"] for p in parts)
            agree[b] = {"both_found": n, "colour_found": sum(p["colour_found"] for p in parts), "outline_found": sum(p["outline_found"] for p in parts),
                        "median_distance_px_by_shot": [p["median_distance_px"] for p in parts], "p95_distance_px_by_shot": [p["p95_distance_px"] for p in parts],
                        "mean_offset_px_by_shot": [p["mean_offset_px"] for p in parts],
                        "farther_than_one_radius": sum(p["farther_than_one_radius"] or 0 for p in parts), "on_another_ball": sum(p["on_another_ball"] for p in parts)}
        v = {"tracker": {"usual_radius_by_shot": {k: s["usual_radius"] for k, s in tracking[dataset].items()}, "found_share": found,
                         "blurred_taken": sum(s["blurred_taken"] for s in tracking[dataset].values()), "frames": sum(s["frames"] for s in tracking[dataset].values())},
             "agreement": agree,
             "verified": tally([r for r in mine if r["tracker"] == "verified"]), "colour_only": tally([r for r in mine if r["tracker"] != "verified"])}
        t = v["verified"]
        decided = (t["evidence"]["confirmed"] + t["evidence"]["contradicted"]) / max(t["stated"], 1)
        v["informative"] = bool(min(found.values()) >= MIN_FOUND and decided >= MIN_DECIDED)
        v["decided_share"] = decided
        v["H1_pass"] = bool(v["informative"] and t["evidence"]["contradicted"] == 0 and run["rerun_reproduces_frozen_counts"][dataset])
        out["videos"][dataset] = v
    return out


def report() -> None:
    s = summarise()
    (OUT / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    name = {"external": "외부 영상 (카메라 고정, 주 기준)", "carom": "당구 (카메라 이동 있음)"}
    L = ["# 두 번째 추적기(윤곽 기준)로 다시 채점한 결과", "",
         "도구가 말한 순서를, 도구와 같은 색 추적기가 아니라 공의 윤곽으로 위치를 재는 두 번째 추적기의 30 fps 궤적과 대조했습니다. "
         "계획은 [PROTOCOL.md](PROTOCOL.md)에 실행 전에 고정했습니다. 이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다.", ""]
    for d in DATASETS:
        v = s["videos"][d]
        t = v["verified"]
        L += [f"## {name[d]}", "",
              f"- **H1 (근거 프레임에서 두 번째 추적기가 허용 오차를 넘어 반대로 본 것 0개):** 말한 순서 {t['stated']}개 중 반대 {t['evidence']['contradicted']}개 → "
              + ("통과" if v["H1_pass"] else "실패" if v["informative"] else "판정하지 않음(두 번째 추적기의 범위가 기준에 못 미침)"),
              f"- 두 번째 추적기가 확인 또는 반대를 말할 수 있었던 비율: {100 * v['decided_share']:.1f}% (기준 {100 * MIN_DECIDED:.0f}% 이상). "
              "공을 찾은 프레임 비율: " + ", ".join(f"{b} {100 * v['tracker']['found_share'][b]:.1f}%" for b in rc.BALLS) + f" (기준 {100 * MIN_FOUND:.0f}% 이상).",
              f"- 도구를 다시 실행했을 때 고정 기록의 수와 같음: {'예' if s['rerun_reproduces_frozen_counts'][d] else '아니오'}", "",
              "| 근거 프레임에서 두 번째 추적기가 본 것 | 말한 순서 | 서로 다른 사건 쌍 |", "|---|---:|---:|",
              f"| 같은 것을 봄 (첫 공은 선을 지났고 둘째 공은 아직) | {t['evidence']['confirmed']} | {t['distinct_pairs']['confirmed']} |",
              f"| 허용 오차 안 (두 추적기의 중심 차이로 설명되는 범위) | {t['evidence']['within_tolerance']} | |",
              f"| 공을 찾지 못함 | {t['evidence']['ball_not_found']} | |",
              f"| 위 두 줄 합: 말할 수 없음 | {t['evidence']['within_tolerance'] + t['evidence']['ball_not_found']} | {t['distinct_pairs']['undecided']} |",
              f"| **반대로 봄 (허용 오차를 넘음)** | **{t['evidence']['contradicted']}** | **{t['distinct_pairs']['contradicted']}** |",
              f"| 합계 | {t['stated']} | {t['distinct_pairs']['all']} |", "",
              "사건 쌍은 한 번이라도 반대가 있으면 반대, 그렇지 않고 한 번이라도 확인되면 확인으로 셌습니다.", "",
              "| 엄격한 채점 (앞 실험의 고정된 채점 코드, 기준 궤적만 두 번째 추적기로 바꿈) | 말한 순서 | 그중 근거 프레임: 확인 / 허용 오차 안 / 못 찾음 / 반대 |", "|---|---:|---|"]
        for verdict, label in (("correct", "맞음"), ("reversed", "뒤집힘"), ("false_event", "없는 사건"), ("unclear", "채점 불가")):
            e = t["evidence_by_strict"][verdict]
            L.append(f"| {label} | {t['strict'][verdict]} | {e['confirmed']} / {e['within_tolerance']} / {e['ball_not_found']} / {e['contradicted']} |")
        c = v["colour_only"]
        L += ["", f"색 추적기만 쓴 설정: 말한 순서 {c['stated']}개, 확인 {c['evidence']['confirmed']} / 허용 오차 안 {c['evidence']['within_tolerance']} / "
              f"못 찾음 {c['evidence']['ball_not_found']} / 반대 {c['evidence']['contradicted']}.", "",
              "| 공 | 두 추적기가 모두 찾은 프레임 | 거리 중앙값 (촬영 구간별, px) | 평균 차이 x, y (촬영 구간별, px) | 공 반지름보다 멀리 | 다른 공 위에 있음 |", "|---|---:|---|---|---:|---:|"]
        for b in rc.BALLS:
            a = v["agreement"][b]
            L.append(f"| {b} | {a['both_found']} | " + ", ".join("NA" if m is None else f"{m:.2f}" for m in a["median_distance_px_by_shot"]) + " | "
                     + "; ".join("NA" if m is None else f"{m[0]:+.2f}, {m[1]:+.2f}" for m in a["mean_offset_px_by_shot"])
                     + f" | {a['farther_than_one_radius']} | {a['on_another_ball']} |")
        L += ["", "두 번째 추적기의 공 반지름(촬영 구간별): " + ", ".join("NA" if r is None else f"{r:.1f}" for r in v["tracker"]["usual_radius_by_shot"].values())
              + f" px. 허용 오차는 반지름의 {s['tolerance_radii']:.2f}배입니다. 번진 공으로 찾은 프레임 {v['tracker']['blurred_taken']}개.", ""]
    L += ["## 해석 범위", "",
          "- 두 번째 추적기는 공의 위치를 윤곽(원)으로 재고, 세 공은 촬영 구간 안에서 가장 자주 나오는 색 비율 세 무리로 구분합니다. 색 추적기의 코드, 문턱값, 위치를 쓰지 않습니다. "
          "다만 두 추적기 모두 같은 영상을 보므로, 가려짐이나 번짐처럼 영상 자체에서 오는 문제는 함께 겪습니다.",
          "- '같은 것을 봄'은 두 번째 추적기의 중심으로도 그 프레임에서 한 공만 선을 지났다는 뜻입니다. '허용 오차 안'은 반대라고 할 수 없지만 두 번째 추적기만으로 확인되지도 않은 경우입니다.",
          "- 두 추적기의 중심은 공마다 일정하게 다릅니다(개발 구간에서 흰 공은 세로로 +2.2 px, 노란 공은 -2.7 px). 그래서 엄격한 채점에서는 두 사건이 가까운 쌍의 순서가 중심 정의에 따라 달라질 수 있습니다.",
          "- 영상은 앞 실험과 같은 두 편이고, 사례는 서로 독립이 아닙니다.", ""]
    (OUT / "결과.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({d: {k: v[k] for k in ("informative", "decided_share", "H1_pass")} | {"verified": v["verified"]} for d, v in s["videos"].items()}, indent=1))


def freeze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"frozen_at": datetime.now(timezone.utc).isoformat(),
           "files": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN}}
    (OUT / "freeze.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dev", "freeze", "track", "score", "report"))
    args = parser.parse_args()
    {"dev": dev, "freeze": freeze, "track": track, "score": score, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
