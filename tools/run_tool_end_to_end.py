"""End-to-end test of the user-facing check (tools/orderguard_check.py).

The check gets what a user would have: the recorded (thinned) frames of a clip and a trained
verifier. It finds the balls, finds the line-crossing pairs and states an order only where a
recorded frame establishes it. This tool then judges every stated order against the dense
30 fps video, which the check never sees:

  correct       each event has exactly one crossing inside its bracket in the dense track, and
                the stated order is the true one
  reversed      as above, but the stated order is the opposite one
  false_event   the dense track does not cross that line inside the bracket at all
  unclear       the dense track is missing there, crosses more than once, or the two times are equal

Recordings: the same thinned recordings as the frozen carom and external studies (every 2nd /
4th / 6th frame, every starting offset). Verifier for a carom shot: the model trained without
that shot; for the external video: the model trained on the carom video only.

Stages: dev (first camera shot of the carom video, used by no study) -> run -> report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import orderguard_check as og  # noqa: E402
import run_order_aware as oa  # noqa: E402
import run_real_carom as rc  # noqa: E402

OUT = ROOT / "trust-study" / "tool-end-to-end"
VERDICTS = ("correct", "reversed", "false_event", "unclear")
SAMPLE = ("carom", 251, 4, 0)            # the recording whose report page is kept as an example of what a user gets


def model_for(dataset: str, segment_start: int):
    path = ROOT / "trust-study" / ("external/verifier_first_video.pkl" if dataset != "carom"
                                   else f"verifier/model_heldout_{segment_start}.pkl")
    with path.open("rb") as f:
        return pickle.load(f)


def recordings(dataset: str):
    """(dataset, segment_start, stride, phase, kept-frame indices, kept frames)."""
    if dataset == "dev":
        source, _, video = oa.SOURCES["carom"]
        cuts = json.loads((source / "truth.json").read_text(encoding="utf-8"))["cuts"]
        lo, hi = cuts[0], cuts[1] - 1
        frames = rc.read_frames(video, lo, hi)
        for stride in rc.STRIDES:
            for phase in range(stride):
                idx = np.arange(lo + phase, hi + 1, stride)
                yield {"dataset": "dev", "segment_start": lo, "stride": stride, "phase": phase, "idx": idx, "inputs": frames[idx - lo]}
    else:
        for r in oa.recordings_of(dataset):
            yield {"dataset": dataset, **{k: r[k] for k in ("segment_start", "stride", "phase", "idx", "inputs")}}


# ---------------------------------------------------------------- judging a stated order against the dense video

def true_crossing(pos_truth: np.ndarray, event: dict, t_lo: int, t_hi: int) -> tuple[float | None, str]:
    """Time (dense frames) at which the dense track crosses the event's line between t_lo and t_hi."""
    s = event["direction"] * (pos_truth[t_lo:t_hi + 1, rc.BALLS.index(event["ball"]), "xy".index(event["axis"])] - event["line"])
    if np.isnan(s).any():
        return None, "unclear"
    up = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    down = np.flatnonzero((s[:-1] >= 0) & (s[1:] < 0))
    if len(up) == 0:
        return None, "false_event"
    if len(up) > 1 or len(down):
        return None, "unclear"
    q = int(up[0])
    return t_lo + q + float(-s[q] / (s[q + 1] - s[q])), "ok"


def judge(decision: dict, idx: np.ndarray, pos_truth: np.ndarray) -> dict:
    times = {}
    for key in ("a", "b"):
        e = decision[key]
        times[key], status = true_crossing(pos_truth, e, int(idx[e["i"]]), int(idx[e["k"]]))
        if status == "false_event":
            return {"verdict": "false_event", "true_times": None}
        if status != "ok":
            return {"verdict": "unclear", "true_times": None}
    if times["a"] == times["b"]:
        return {"verdict": "unclear", "true_times": [times["a"], times["b"]]}
    first = "a" if times["a"] < times["b"] else "b"
    return {"verdict": "correct" if first == decision["first"] else "reversed", "true_times": [times["a"], times["b"]]}


def identity(event: dict) -> tuple:
    return event["ball"], event["axis"], event["line"], event["direction"]


def frozen_identity(spec: dict) -> tuple:
    """The same identity for an event of the frozen studies' crossing pairs."""
    axis = 0 if spec["u"][0] != 0 else 1
    direction = 1 if spec["u"][axis] > 0 else -1
    return spec["ball"], "xy"[axis], int(round(direction * spec["offset"])), direction


def coverage(decisions: list[dict], frozen_pairs: list[dict], idx: np.ndarray) -> dict:
    """Of the frozen studies' crossing pairs that this recording brackets: how many did the check
    find as a pair, and for how many did it state an order."""
    found = {frozenset((identity(d["a"]), identity(d["b"]))): d for d in decisions}
    inside = [p for p in frozen_pairs if p["family"] == "crossing" and idx[0] <= p["window"][0] and idx[-1] >= p["window"][1]]
    hits = [found.get(frozenset((frozen_identity(p["first"]), frozen_identity(p["second"])))) for p in inside]
    return {"frozen_pairs": len(inside), "found_as_pair": sum(h is not None for h in hits),
            "order_stated": sum(h is not None and h["decision"] == "order_established" for h in hits)}


def evaluate(rec: dict, model, pos_truth: np.ndarray, frozen_pairs: list[dict]) -> tuple[dict, dict]:
    report = og.check(rec["inputs"], float(rec["stride"]), model)
    row = {k: (int(rec[k]) if k != "dataset" else rec[k]) for k in ("dataset", "segment_start", "stride", "phase")}
    row.update(recorded_frames=report["recorded_frames"], seconds=report["seconds"], trackers={})
    for name, t in report["trackers"].items():
        stated = [d for d in t["decisions"] if d["decision"] == "order_established"]
        judged = [{**{k: d[k] for k in ("a", "b", "first", "evidence_frame")}, **judge(d, rec["idx"], pos_truth)} for d in stated]
        row["trackers"][name] = {"balls_found_share": t["balls_found_share"], "crossings": t["crossings"], "pairs": t["pairs"], "counts": t["counts"],
                                 "judged": {v: sum(j["verdict"] == v for j in judged) for v in VERDICTS},
                                 "coverage": coverage(t["decisions"], frozen_pairs, rec["idx"]),
                                 "problems": [j for j in judged if j["verdict"] in ("reversed", "false_event")]}
    return row, report


def truth_of(dataset: str) -> tuple[np.ndarray, list[dict]]:
    source = oa.SOURCES["carom" if dataset == "dev" else dataset][0]
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    return np.load(source / "truth_positions.npy"), [p for p in truth["pairs"] if p["usable"]]


def run_dataset(dataset: str, log: Path) -> None:
    done = set()
    if log.exists():
        done = {(r["dataset"], r["segment_start"], r["stride"], r["phase"]) for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())}
    pos_truth, frozen_pairs = truth_of(dataset)
    models = {}
    for rec in recordings(dataset):
        key = (rec["dataset"], int(rec["segment_start"]), int(rec["stride"]), int(rec["phase"]))
        if key in done:
            continue
        model = models.setdefault(key[1], model_for(dataset, key[1]))
        row, report = evaluate(rec, model, pos_truth, frozen_pairs)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if key == SAMPLE:
            og.html_report(rec["inputs"], report, OUT / "sample_report.html")
        v = row["trackers"]["verified"]
        print(*key, "frames", row["recorded_frames"], "pairs", v["pairs"], "stated", v["counts"]["order_established"], "judged", v["judged"],
              f"{row['seconds']['total']:.0f}s", flush=True)


# ---------------------------------------------------------------- report

def total(rows: list[dict], tracker: str) -> dict:
    t = [r["trackers"][tracker] for r in rows]
    frames = sum(r["recorded_frames"] for r in rows)
    out = {"recordings": len(rows), "recorded_frames": frames, "pairs": sum(x["pairs"] for x in t),
           "counts": {k: sum(x["counts"][k] for x in t) for k in og.REASONS},
           "judged": {v: sum(x["judged"][v] for x in t) for v in VERDICTS},
           "coverage": {k: sum(x["coverage"][k] for x in t) for k in ("frozen_pairs", "found_as_pair", "order_stated")},
           "recordings_with_a_stated_order": sum(x["counts"]["order_established"] > 0 for x in t),
           "ms_per_recorded_frame": round(1000 * sum(r["seconds"][tracker] + (r["seconds"]["colour"] if tracker == "verified" else 0) for r in rows) / frames, 1) if frames else None}
    return out


def report(args) -> None:
    rows = [json.loads(l) for l in (OUT / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = {"datasets": {}}
    for dataset in ("carom", "external"):
        mine = [r for r in rows if r["dataset"] == dataset]
        if not mine:
            continue
        summary["datasets"][dataset] = {
            "all": {t: total(mine, t) for t in og.TRACKERS},
            "by_stride": {str(s): {t: total([r for r in mine if r["stride"] == s], t) for t in og.TRACKERS} for s in rc.STRIDES},
            "problems": [{"segment_start": r["segment_start"], "stride": r["stride"], "phase": r["phase"], **p}
                         for r in mine for p in r["trackers"]["verified"]["problems"]]}
    both = [summary["datasets"][d]["all"]["verified"]["judged"] for d in summary["datasets"]]
    wrong = sum(j["reversed"] + j["false_event"] for j in both)
    summary["verdict"] = {"T1_wrong_statements_with_safeguards": wrong, "T1_statements": sum(sum(j.values()) for j in both),
                          "T1_pass": wrong == 0 and len(summary["datasets"]) == 2}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    names = {"carom": "3쿠션 당구", "external": "외부 영상"}
    label = {"colour": "색 추적기만", "verified": "판별기 + 빈 프레임 없음 (도구의 기본)"}
    v = summary["verdict"]
    md = ["# 사용자용 판별 도구를 처음부터 끝까지 실행한 결과", "",
          "`tools/orderguard_check.py`에 솎은 프레임과 학습된 판별기만 주고 실행했습니다. 도구는 공을 찾고, 선 통과 사건 쌍을 스스로 찾고, "
          "남긴 프레임이 순서를 정해 줄 때만 순서를 말합니다. 그 뒤 도구가 보지 못한 30 fps 원본으로 말한 순서를 하나씩 채점했습니다. "
          "이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다.", "",
          "## 사전 판정", "",
          f"- T1 (안전장치를 켠 도구가 말한 순서 중 틀린 것 0): 말한 순서 {v['T1_statements']}개 중 뒤집힘 또는 없는 사건 {v['T1_wrong_statements_with_safeguards']}개 → "
          f"{'통과' if v['T1_pass'] else '실패'}", ""]
    for dataset, s in summary["datasets"].items():
        md += [f"## {names[dataset]}", "",
               "| 추적 방식 | 녹화본 | 찾은 사건 쌍 | 순서를 말함 | 맞음 | 뒤집힘 | 없는 사건 | 채점 불가 | 순서를 말한 녹화본 | 남긴 프레임당 시간 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t in og.TRACKERS:
            a = s["all"][t]
            j = a["judged"]
            md.append(f"| {label[t]} | {a['recordings']} | {a['pairs']} | {a['counts']['order_established']} | {j['correct']} | **{j['reversed']}** | "
                      f"**{j['false_event']}** | {j['unclear']} | {a['recordings_with_a_stated_order']} | {a['ms_per_recorded_frame']} ms |")
        md += ["", "순서를 말하지 않은 이유 (도구의 기본 설정)", "", "| 간격 | 사건 쌍 | 순서를 말함 | 공을 못 찾음 | 가르는 프레임 없음 | 궤적이 되돌아감 | 앞 실험의 사건 쌍 중 찾은 수 / 순서를 말한 수 |",
               "|---|---:|---:|---:|---:|---:|---|"]
        for stride, both_t in s["by_stride"].items():
            a = both_t["verified"]
            c = a["counts"]
            md.append(f"| {stride} | {a['pairs']} | {c['order_established']} | {c['ball_not_found']} | {c['no_separating_frame']} | "
                      f"{c['track_turned_back'] + c['contradictory_frames']} | {a['coverage']['found_as_pair']} / {a['coverage']['order_stated']} (전체 {a['coverage']['frozen_pairs']}) |")
        md.append("")
    md += ["## 해석 범위", "",
           "영상은 앞 실험에서 쓴 두 편입니다. 새로 시험한 것은 사건을 남긴 프레임만으로 찾는 단계와, 모든 단계를 하나의 명령으로 이어서 실행하는 것입니다. "
           "같은 장면이 간격과 시작 프레임을 바꿔 여러 번 들어가므로 말한 순서의 수는 독립 표본 수가 아닙니다. 채점의 기준이 되는 30 fps 위치도 같은 색 추적기로 잰 값입니다."]
    (OUT / "결과.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary["verdict"]))
    for dataset, s in summary["datasets"].items():
        for t in og.TRACKERS:
            a = s["all"][t]
            print(dataset, t, "pairs", a["pairs"], "stated", a["counts"]["order_established"], a["judged"], "coverage", a["coverage"], a["ms_per_recorded_frame"], "ms/frame")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("dev", "run", "report"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "dev":
        log = OUT / "dev_records.jsonl"
        log.unlink(missing_ok=True)
        run_dataset("dev", log)
    elif args.stage == "run":
        freeze = OUT / "run_freeze.json"
        if not freeze.exists():
            freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": {
                p: oa.cradle.sha256_file(ROOT / p) for p in ("tools/orderguard_check.py", "tools/run_tool_end_to_end.py", "tools/run_real_carom.py",
                                                              "tools/run_verifier_study.py", "src/trust_guard.py")}}, indent=1), encoding="utf-8")
        for dataset in ("carom", "external"):
            run_dataset(dataset, OUT / "records.jsonl")
    else:
        report(args)


if __name__ == "__main__":
    main()
