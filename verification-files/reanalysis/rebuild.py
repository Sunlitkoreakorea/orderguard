from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

def run(project):
    sys.path.insert(0, str(project / "tools"))
    import compare_adoption_rules as study

    case_rows, resampling, all_sources = [], [], set()
    codes = {"cause_first": "first", "effect_first": "second"}
    for video, logs in study.LOGS.items():
        path = study.TS / video / "truth.json"
        all_sources.add(path)
        truth = json.loads(path.read_text(encoding="utf-8"))
        pairs = {p["pair_id"]: p for p in truth["pairs"] if p["usable"] and p["family"] == "crossing"}
        frozen_outline = study.TS / "second-tracker" / ("positions_carom.npy" if video == "carom" else "positions_external.npy")
        colour = study.REFERENCES[video]["colour"]
        relaxed_outline = study.REFERENCES[video].get("outline (post hoc tracker)", frozen_outline)
        paths = {"colour": colour, "outline_frozen": frozen_outline,
                 "outline_relaxed": relaxed_outline}
        all_sources.update(paths.values())
        orders = {}
        for name, path in paths.items():
            pos = np.load(path)
            orders[name] = {
                pid: {"all": study.reference_order(pos, pair, False),
                      "complete": study.reference_order(pos, pair, True)}
                for pid, pair in pairs.items()
            }
        tier1 = {}
        for log in logs:
            all_sources.add(log)
            for line in log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                pair_id, method = row["pair_id"], row["method"]
                if pair_id not in pairs or method not in study.NAMES:
                    continue
                phase, stride = row["phase"], row["stride"]
                key = (pair_id, stride, phase)
                measured = (row["tier1"]["order"], row["tier1"]["reason"])
                if key in tier1:
                    assert tier1[key] == measured
                tier1[key] = measured
                output = row["output"]
                order = codes.get(output["order"])
                accepted = bool(order and abs(output["gap_frames"]) >= study.MIN_GAP)
                reference = orders["colour"][pair_id]["all"]
                if accepted and reference and order != reference:
                    case_rows.append({
                        "video":video,"pair_id":pair_id,"shot":pairs[pair_id].get("segment_start"),
                        "model":study.NAMES[method],"stride":stride,"phase":phase,
                        "order":order,"gap_frames":output["gap_frames"],
                        "separating_order":codes.get(measured[0]),
                        "reference_orders":{k:v[pair_id] for k,v in orders.items()}
                    })
        for (pair_id, stride, phase), slow in tier1.items():
            if stride != 4:
                continue
            # The every-fourth sample is a subset of this every-second sample.
            faster = tier1[pair_id,2,phase%2]
            resampling.append({
                "video":video,"pair_id":pair_id,"low_stride":4,"low_phase":phase,
                "high_stride":2,"high_phase":phase%2,
                "low_order":slow[0],"low_reason":slow[1],
                "high_order":faster[0],"high_reason":faster[1],
            })
    return {
        "source_files": {
            p.relative_to(project).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(all_sources)
        },
        "reversed_cases":case_rows,
        "frame_rate_cases":resampling,
    }

def summarize(r):
    errs = r["reversed_cases"]
    assert len(errs)==17 and len({(e["video"],e["pair_id"]) for e in errs})==7
    assert all(e["separating_order"] is None for e in errs)
    frozen = [e for e in errs if e["reference_orders"]["outline_frozen"]["complete"]]
    assert len(frozen)==5 and len({(e["video"],e["pair_id"]) for e in frozen})==3
    assert all(e["reference_orders"]["outline_frozen"]["complete"] != e["order"] for e in frozen)
    sensitivity = [e for e in errs if e["reference_orders"]["outline_relaxed"]["all"]]
    assert len(sensitivity)==16 and all(e["reference_orders"]["outline_relaxed"]["all"] != e["order"] for e in sensitivity)
    rows=r["frame_rate_cases"]
    assert all(v["high_stride"]==2 and v["low_stride"]==4 and v["high_phase"] == v["low_phase"] %2 for v in rows)
    lack=[v for v in rows if v["low_reason"]=="no_separating_input_frame"]
    turn=[v for v in rows if v["low_reason"]=="nonmonotonic_input_track"]
    found=[v for v in lack if v["high_order"]=="cause_first" and v["high_reason"]=="separating_input_frame"]
    assert len(lack)==529 and len(turn)==394 and len(found)==200
    assert all(v["high_reason"]=="nonmonotonic_input_track" for v in turn)
    earlier=[v for v in rows if v["low_order"]=="cause_first"]
    newly_nonmono=[v for v in earlier if v["high_reason"]=="nonmonotonic_input_track"]
    assert len(newly_nonmono)==103
    print("Confirmed colour-reference reversals:",len(frozen),"of",len(errs),"in",len({(e["video"],e["pair_id"]) for e in frozen}),"event pairs")
    print("Recovered missing-frame orders:",len(found),"of",len(lack),"by",Counter(v["video"] for v in found))
    print("Persistent track reversals:",len(turn),"New nonmonotonic tracks from previously accepted cases:",len(newly_nonmono))

if __name__ == "__main__":
    p, out = map(Path,sys.argv[1:3])
    payload=run(p.resolve())
    summarize(payload)
    out.write_text(json.dumps(payload,indent=1)+"\n",encoding="utf-8")
