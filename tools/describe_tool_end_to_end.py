"""Post hoc description of the end-to-end tool test (written after the results were seen; changes no verdict).

The frozen run counts stated orders per recording. The same pair of crossings is stated again in
other recordings (other spacing, other starting offset), and neighbouring grid lines of the same
ball give many pairs for one moment. This tool reruns the check (it is deterministic), keeps every
stated order of the default tracker and counts:

  distinct pairs    same camera shot and the same two (ball, line, direction) crossings
  distinct moments  same camera shot, true event times chained within MOMENT_FRAMES

It also checks that the rerun reproduces the frozen counts.
Writes trust-study/tool-end-to-end/post_hoc.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
from project_files import read_jsonl  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import orderguard_check as og  # noqa: E402
import run_tool_end_to_end as e2e  # noqa: E402

MOMENT_FRAMES = 12


def main() -> None:
    frozen = {(r["dataset"], r["segment_start"], r["stride"], r["phase"]): r
              for r in read_jsonl(e2e.OUT / "records.jsonl")}
    out = {}
    for dataset in ("carom", "external"):
        pos_truth, _ = e2e.truth_of(dataset)
        models, stated, reproduced, recordings = {}, [], True, 0
        for rec in e2e.recordings(dataset):
            key = (dataset, int(rec["segment_start"]), int(rec["stride"]), int(rec["phase"]))
            if key[1] not in models:                       # one verifier per camera shot, loaded once
                models[key[1]] = e2e.model_for(dataset, key[1])
            t = og.check(rec["inputs"], float(rec["stride"]), models[key[1]])["trackers"]["verified"]
            mine = [d for d in t["decisions"] if d["decision"] == "order_established"]
            reproduced &= len(mine) == frozen[key]["trackers"]["verified"]["counts"]["order_established"]
            recordings += 1
            for d in mine:
                j = e2e.judge(d, rec["idx"], pos_truth)
                stated.append({"shot": key[1], "pair": tuple(sorted((e2e.identity(d["a"]), e2e.identity(d["b"])))),
                               "balls": tuple(sorted((d["a"]["ball"], d["b"]["ball"]))), "verdict": j["verdict"],
                               "time": None if j["true_times"] is None else min(j["true_times"])})
        timed = sorted((s for s in stated if s["time"] is not None), key=lambda s: (s["shot"], s["time"]))
        moments = []
        for s in timed:
            if moments and moments[-1]["shot"] == s["shot"] and s["time"] - moments[-1]["last"] <= MOMENT_FRAMES:
                moments[-1]["last"] = s["time"]
                moments[-1]["statements"] += 1
            else:
                moments.append({"shot": s["shot"], "first": s["time"], "last": s["time"], "statements": 1})
        pairs = {(s["shot"], s["pair"]) for s in stated}
        out[dataset] = {
            "recordings": recordings, "rerun_reproduces_frozen_counts": bool(reproduced), "statements": len(stated),
            "verdicts": {v: sum(s["verdict"] == v for s in stated) for v in e2e.VERDICTS},
            "distinct_pairs": len(pairs),
            "distinct_pairs_by_shot": {str(shot): len({p for sh, p in pairs if sh == shot}) for shot in sorted({s["shot"] for s in stated})},
            "ball_pairs": {" + ".join(b): sum(s["balls"] == b for s in stated) for b in sorted({s["balls"] for s in stated})},
            "distinct_moments": len(moments),
            "moments": [{"shot": m["shot"], "frames": [round(m["first"], 1), round(m["last"], 1)], "statements": m["statements"]} for m in moments]}
        print(dataset, {k: v for k, v in out[dataset].items() if k != "moments"}, flush=True)
    (e2e.OUT / "post_hoc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
