"""Score the evidence-frame review (see trust-study/evidence-review/PROTOCOL.md).

Decision rule fixed before the review: a certification is kept only when the reviewer
answered "correct" (both marks on the named balls). "unsure" counts as not kept.
Primary outcomes: wrong certifications still kept after the review, and right
certifications lost by the review. Writes summary.json and 결과.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_key(path: Path) -> dict:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    return json.loads(base64.b64decode("".join(lines)).decode())


def _times(rows):
    ms = [r["ms"] for r in rows]
    if not ms:
        return None
    q = statistics.quantiles(ms, n=4) if len(ms) > 1 else [ms[0]] * 3
    return {"median_s": round(statistics.median(ms) / 1000, 2), "q1_s": round(q[0] / 1000, 2), "q3_s": round(q[2] / 1000, 2),
            "max_s": round(max(ms) / 1000, 2)}


def score(results: dict, key: dict) -> dict:
    answers = results["answers"]
    ids = [a["id"] for a in answers]
    if len(set(ids)) != len(ids):
        raise ValueError("an item was answered twice")
    missing = sorted(set(key) - set(ids))
    rows = [{**a, **key[a["id"]], "exposure": key[a["id"]]["condition"].split()[-1]} for a in answers if a["id"] in key]

    def block(sel):
        wrong = [r for r in sel if r["kind"] == "wrong"]
        right = [r for r in sel if r["kind"] == "right"]
        count = lambda rows, ans: sum(r["answer"] == ans for r in rows)  # noqa: E731
        return {
            "wrong_items": len(wrong), "wrong_caught": count(wrong, "wrong"), "wrong_unsure": count(wrong, "unsure"),
            "wrong_kept": count(wrong, "correct"),
            "right_items": len(right), "right_kept": count(right, "correct"), "right_unsure": count(right, "unsure"),
            "right_rejected": count(right, "wrong"),
            "time_all": _times(sel), "time_wrong": _times(wrong), "time_right": _times(right),
        }

    out = {"answered": len(rows), "missing": missing, "all": block(rows),
           "short_exposure": block([r for r in rows if r["exposure"] == "short"]),
           "long_exposure": block([r for r in rows if r["exposure"] == "long"]),
           "started": results.get("started"), "finished": results.get("finished")}
    out["missed_items"] = [{k: r[k] for k in ("id", "condition", "label", "errors_px", "answer", "ms")}
                           for r in rows if r["kind"] == "wrong" and r["answer"] != "wrong"]
    out["rejected_right_items"] = [{k: r[k] for k in ("id", "condition", "label", "errors_px", "answer", "ms")}
                                   for r in rows if r["kind"] == "right" and r["answer"] != "correct"]
    return out


def report(s: dict) -> str:
    a = s["all"]

    def line(name, b):
        t = b["time_all"]
        return (f"| {name} | {b['wrong_kept']} / {b['wrong_items']} (못 잡음) · 잡음 {b['wrong_caught']}, 모르겠음 {b['wrong_unsure']} | "
                f"{b['right_items'] - b['right_kept']} / {b['right_items']} (잃음) · 틀림 {b['right_rejected']}, 모르겠음 {b['right_unsure']} | "
                f"{'NA' if t is None else str(t['median_s']) + '초'} |")
    lines = ["# 근거 프레임 판독 결과", "",
             f"판독 {s['answered']}장, 빠진 항목 {len(s['missing'])}개. 판단 규칙(사전 고정): \"맞음\"이라고 답한 인증만 남김.", "",
             "| 범위 | 틀린 인증 중 판독 후에도 남은 것 | 맞은 인증 중 판독으로 잃은 것 | 한 장 판단 시간(중앙값) |",
             "|---|---|---|---|",
             line("전체", a), line("짧은 노출", s["short_exposure"]), line("긴 노출", s["long_exposure"]), "",
             "## 못 잡은 틀린 인증", ""]
    lines += [f"- {m['id']}: {m['condition']}, {m['label']}, 표시 위치 오차 {m['errors_px']} px, 답 {m['answer']}, {m['ms'] / 1000:.1f}초"
              for m in s["missed_items"]] or ["- 없음"]
    lines += ["", "## 판독으로 잃은 맞은 인증", ""]
    lines += [f"- {m['id']}: {m['condition']}, {m['label']}, 답 {m['answer']}, {m['ms'] / 1000:.1f}초"
              for m in s["rejected_right_items"]] or ["- 없음"]
    lines += ["", "## 해석 범위", "",
              "판독자는 연구자 한 명이고 연구 내용을 알고 있습니다(어느 그림이 틀린 인증인지는 모름). 그림은 당구 영상 한 편의 화질 실험에서 골랐습니다. "
              "다른 사람, 다른 영상에서 같은 결과가 나온다는 보장은 없습니다."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=ROOT / "trust-study" / "evidence-review")
    ap.add_argument("--results", type=Path)
    args = ap.parse_args()
    results = json.loads((args.results or args.dir / "evidence_review_results.json").read_text(encoding="utf-8"))
    s = score(results, read_key(args.dir / "key.txt"))
    (args.dir / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.dir / "결과.md").write_text(report(s), encoding="utf-8")
    a = s["all"]
    print(f"wrong kept {a['wrong_kept']}/{a['wrong_items']} (caught {a['wrong_caught']}, unsure {a['wrong_unsure']}); "
          f"right lost {a['right_items'] - a['right_kept']}/{a['right_items']}; median {a['time_all']['median_s']} s")


if __name__ == "__main__":
    main()
