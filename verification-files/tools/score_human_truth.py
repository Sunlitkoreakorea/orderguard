"""Scores the blind human reading built by make_human_truth.py.

For every item (a distinct pair of line crossings) there are three independent statements:
  the reader   first original frame in which each ball's centre is past its line (or: does not cross / cannot tell)
  the tool     an order stated from the thinned recording, a withheld decision, or the pair not found
  the tracker  crossing times from the dense colour-tracker track (the reference of the earlier scoring)

The reader's order counts as decided when the two marked frames are at least DECIDE frames apart;
one frame apart is reported separately as 'adjacent', equal frames as 'same_frame'.

Reads trust-study/human-truth/key.txt and every human_truth_results_*.json in that folder.
Writes summary.json and 결과.md there.
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "trust-study" / "human-truth"
DECIDE = 2


def human_status(events: list[dict]) -> tuple[str, int | None]:
    """(status, which event came first: 1 or 2)."""
    a, b = events
    if "none" in (a["answer"], b["answer"]):
        return "no_event", None
    if "unsure" in (a["answer"], b["answer"]):
        return "unsure", None
    diff = b["frame"] - a["frame"]
    if diff == 0:
        return "same_frame", None
    return ("decided" if abs(diff) >= DECIDE else "adjacent"), (1 if diff > 0 else 2)


def tool_status(item: dict) -> str:
    if not item["tool"]["found"]:
        return "pair_not_found"
    return "stated" if item["tool"]["decision"] == "order_established" else "withheld"


def tracker_first(item: dict) -> int | None:
    t1, t2 = item["tracker_times"]
    if t1 is None or t2 is None or t1 == t2:
        return None
    return 1 if t1 < t2 else 2


def rows_for(items: list[dict], answers: list[dict]) -> list[dict]:
    by_id = {a["id"]: a for a in answers}
    rows = []
    for item in items:
        a = by_id.get(item["id"])
        if a is None:
            continue
        status, first = human_status(a["events"])
        offsets = []                                    # reader's frame minus the first frame past the line in the tracker's track
        for e, t in zip(a["events"], item["tracker_times"]):
            if e["answer"] == "frame" and t is not None:
                offsets.append(item["window"][0] + e["frame"] - (math.floor(t) + 1))
        rows.append({"id": item["id"], "dataset": item["dataset"], "shot": item["shot"], "set": item["set"], "human": status, "human_first": first,
                     "tool": tool_status(item), "tool_first": item["tool"]["first"], "tool_decision": item["tool"]["decision"],
                     "tracker_first": tracker_first(item), "frame_offsets": offsets, "seconds": a.get("seconds")})
    return rows


def block(rows: list[dict]) -> dict:
    stated = [r for r in rows if r["tool"] == "stated"]
    decided = [r for r in rows if r["human"] == "decided"]
    close = [r for r in stated if r["human"] == "adjacent"]
    both = [r for r in decided if r["tracker_first"] is not None]
    return {
        "items": len(rows),
        "human": {s: sum(r["human"] == s for r in rows) for s in ("decided", "adjacent", "same_frame", "no_event", "unsure")},
        "tool_stated": {
            "items": len(stated),
            "human_decided": sum(r["human"] == "decided" for r in stated),
            "correct": sum(r["human"] == "decided" and r["tool_first"] == r["human_first"] for r in stated),
            "reversed": sum(r["human"] == "decided" and r["tool_first"] != r["human_first"] for r in stated),
            "event_does_not_exist": sum(r["human"] == "no_event" for r in stated),
            "adjacent_agree": sum(r["tool_first"] == r["human_first"] for r in close),
            "adjacent_disagree": sum(r["tool_first"] != r["human_first"] for r in close),
            "same_frame": sum(r["human"] == "same_frame" for r in stated),
            "unsure": sum(r["human"] == "unsure" for r in stated)},
        "of_human_decided": {
            "items": len(decided),
            "stated_correct": sum(r["tool"] == "stated" and r["tool_first"] == r["human_first"] for r in decided),
            "stated_reversed": sum(r["tool"] == "stated" and r["tool_first"] != r["human_first"] for r in decided),
            "withheld": sum(r["tool"] == "withheld" for r in decided),
            "pair_not_found": sum(r["tool"] == "pair_not_found" for r in decided)},
        "tracker_reference_vs_human": {"items": len(both), "agree": sum(r["tracker_first"] == r["human_first"] for r in both),
                                       "disagree": sum(r["tracker_first"] != r["human_first"] for r in both)},
    }


def score(items: list[dict], answers: list[dict]) -> dict:
    rows = rows_for(items, answers)
    offsets = [o for r in rows for o in r["frame_offsets"]]
    seconds = [r["seconds"] for r in rows if r["seconds"] is not None]
    everything = block(rows)
    s = everything["tool_stated"]
    wrong = s["reversed"] + s["event_does_not_exist"]
    return {
        "answered": len(rows), "items": len(items),
        "all": everything, "set_R": block([r for r in rows if r["set"] == "R"]), "set_P": block([r for r in rows if r["set"] == "P"]),
        "by_video": {d: block([r for r in rows if r["dataset"] == d]) for d in ("carom", "external")},
        "frame_offset_reader_minus_tracker": {"n": len(offsets), "median": statistics.median(offsets) if offsets else None,
                                              "within_1_frame": sum(abs(o) <= 1 for o in offsets), "largest": max(map(abs, offsets), default=None)},
        "seconds_per_item_median": round(statistics.median(seconds), 1) if seconds else None,
        "verdict": {"H1_wrong_among_stated": wrong, "H1_stated_and_decided": s["human_decided"],
                    "H1_pass": wrong == 0 and len(rows) == len(items)},
        "problems": [r for r in rows if r["tool"] == "stated" and (r["human"] == "no_event" or (r["human"] == "decided" and r["tool_first"] != r["human_first"]))],
        "tracker_disagreements": [r for r in rows if r["human"] == "decided" and r["tracker_first"] is not None and r["tracker_first"] != r["human_first"]],
    }


def agreement(a: list[dict], b: list[dict]) -> dict:
    """Two readers on the same items."""
    pa, pb = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    ids = sorted(set(pa) & set(pb))
    both = [i for i in ids if pa[i]["human"] == "decided" and pb[i]["human"] == "decided"]
    return {"items": len(ids), "same_status": sum(pa[i]["human"] == pb[i]["human"] for i in ids), "both_decided": len(both),
            "same_order": sum(pa[i]["human_first"] == pb[i]["human_first"] for i in both)}


def main() -> None:
    key = json.loads(base64.b64decode((OUT / "key.txt").read_text(encoding="utf-8")).decode("utf-8"))
    files = sorted(OUT.glob("human_truth_results_*.json"))
    if not files:
        raise SystemExit(f"no human_truth_results_*.json in {OUT}")
    summary = {"primary_recording": key["primary"], "readers": {}}
    rows = {}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        summary["readers"][data["reviewer"]] = score(key["items"], data["answers"])
        rows[data["reviewer"]] = rows_for(key["items"], data["answers"])
    names = sorted(rows)
    if len(names) > 1:
        summary["reader_agreement"] = {f"{x} / {y}": agreement(rows[x], rows[y]) for i, x in enumerate(names) for y in names[i + 1:]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    md = ["# 원본 프레임을 사람이 판독한 순서와 도구 판정의 대조", "",
          "도구 판정과 추적기의 값을 가린 채, 원본 30 fps 프레임에서 공의 중심이 선을 넘어선 첫 프레임을 사람이 골랐습니다. "
          f"두 프레임이 {DECIDE}프레임 이상 떨어져 있을 때만 사람의 순서를 확정으로 봅니다. 이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다.", ""]
    for name in names:
        s = summary["readers"][name]
        v, a = s["verdict"], s["all"]
        t, c, ref, off = a["tool_stated"], a["of_human_decided"], a["tracker_reference_vs_human"], s["frame_offset_reader_minus_tracker"]
        r = s["set_R"]["of_human_decided"]
        md += [f"## 판독자 {name}", "", f"문항 {s['answered']} / {s['items']}개 판독, 문항당 시간 중앙값 {s['seconds_per_item_median']}초.", "",
               f"- **H1 (도구가 순서를 말한 문항 가운데 뒤집힘과 없는 사건이 0):** 확정 문항 {v['H1_stated_and_decided']}개 중 뒤집힘 {t['reversed']}개, "
               f"없는 사건 {t['event_does_not_exist']}개 → {'통과' if v['H1_pass'] else '실패'}", "",
               "| 사람의 판독 | 문항 |", "|---|---:|"]
        md += [f"| {label} | {a['human'][k]} |" for k, label in (("decided", "순서 확정"), ("adjacent", "한 프레임 차이"), ("same_frame", "같은 프레임"),
                                                                 ("no_event", "선을 넘지 않음"), ("unsure", "판단 불가"))]
        md += ["", "| 도구가 순서를 말한 문항 | 수 |", "|---|---:|", f"| 전체 | {t['items']} |", f"| 사람 확정, 도구와 같음 | {t['correct']} |",
               f"| 사람 확정, 도구와 반대 | **{t['reversed']}** |", f"| 사람: 선을 넘지 않음 | **{t['event_does_not_exist']}** |",
               f"| 한 프레임 차이 (같음 / 반대) | {t['adjacent_agree']} / {t['adjacent_disagree']} |", f"| 같은 프레임 | {t['same_frame']} |", f"| 판단 불가 | {t['unsure']} |", "",
               "| 사람이 순서를 확정한 문항에서 도구는 | 전체 | 그중 묶음 R (앞 실험의 사건 쌍) |", "|---|---:|---:|",
               f"| 문항 수 | {c['items']} | {r['items']} |", f"| 순서를 맞게 말함 | {c['stated_correct']} | {r['stated_correct']} |",
               f"| 순서를 반대로 말함 | {c['stated_reversed']} | {r['stated_reversed']} |", f"| 판정 보류 | {c['withheld']} | {r['withheld']} |",
               f"| 사건 쌍을 찾지 못함 | {c['pair_not_found']} | {r['pair_not_found']} |", "",
               f"- 추적기 기준과 사람 판독의 순서 비교: {ref['items']}개 중 같음 {ref['agree']}개, 다름 {ref['disagree']}개.",
               f"- 사람이 고른 프레임과 추적기 궤적이 선을 넘은 첫 프레임의 차이: {off['n']}개 중 1프레임 이내 {off['within_1_frame']}개, 중앙값 {off['median']}, 가장 큰 차이 {off['largest']}프레임.", ""]
    if "reader_agreement" in summary:
        md += ["## 판독자 사이의 일치", ""] + [f"- {k}: 같은 분류 {v['same_status']} / {v['items']}, 둘 다 확정한 {v['both_decided']}개 중 같은 순서 {v['same_order']}개"
                                         for k, v in summary["reader_agreement"].items()] + [""]
    md += ["## 해석 범위", "",
           "영상은 앞 실험과 같은 두 편입니다. 묶음 R의 후보는 추적기가 30 fps 영상에서 찾은 사건 쌍 목록에서 뽑았으므로, 추적기가 아예 보지 못한 사건은 표본에 없습니다. "
           "사람의 눈으로 고른 프레임에는 한 프레임 정도의 오차가 있습니다. 판독자는 연구 내용을 아는 사람이고, 문항별 도구 판정은 판독 중에 보지 않았습니다."]
    (OUT / "결과.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for name in names:
        print(name, json.dumps(summary["readers"][name]["verdict"]), summary["readers"][name]["all"]["tool_stated"])


if __name__ == "__main__":
    main()
