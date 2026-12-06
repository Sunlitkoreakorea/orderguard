from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median
import json

base = Path(__file__).resolve().parent

def load(study, filename="summary.json"):
    return json.loads((base / "trust-study" / study / filename).read_text(encoding="utf-8"))

def rows(study, filename="records.jsonl"):
    with (base / "trust-study" / study / filename).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]

for line in (base / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    digest, path = line.split("  ", 1)
    assert sha256((base / path).read_bytes()).hexdigest() == digest, path

holdout = load("models-holdout")
original_rules = holdout["earlier_models"]
separating = [rules["input_tier1"] for rules in original_rules.values()]
separating += [r for r in holdout["rules"] if r["rule"] == "input_tier1"]
assert sum(r["trusted_clips"] for r in separating) == 467
assert sum(r["wrong_trusted"] for r in separating) == 0
ambiguity = load("order-ambiguity")["synthetic"]
assert ambiguity["inputs"] == 360
assert ambiguity["same_interval_vs_certified"] == {
    "same_interval_certified": 0, "same_interval_not_certified": 125,
    "kept_frame_between_certified": 156, "kept_frame_between_not_certified": 79,
}
speed = ambiguity["speed_limit"]["rows"]
assert speed[0]["both_orders_possible"] == 117
assert speed[3]["both_orders_possible"] == 125
assert speed[3]["kept_frames_show_both_crossings_inside"] == 72
assert ambiguity["twins"]["twin_read_opposite_at_240fps"] == 114
assert ambiguity["twins"]["in_range_and_both_checks_hold"] == 70
print("Synthetic results: 156 / 360 separating inputs, 0 / 467 reversals in readable neural outputs.")

runs = rows("tool-end-to-end")
example, = [r for r in runs if (r["dataset"],r["segment_start"],r["stride"],r["phase"]) == ("carom",251,4,0)]
v = example["trackers"]["verified"]
assert v["pairs"] == 424
assert [v["counts"][k] for k in ("order_established","no_separating_frame","track_turned_back")] == [150,32,242]
report = (base/"trust-study/tool-end-to-end/sample_report.html").read_text(encoding="utf-8")
assert "recorded frame 23" in report and "white ball crosses x = 120" in report and "yellow ball crosses x = 520" in report
for name,detections,stated,known,reported in (("carom",13891,5385,5040,2204),("external",3248,1928,1236,737)):
    records = [r["trackers"]["verified"] for r in runs if r["dataset"] == name]
    assert sum(r["pairs"] for r in records) == detections
    assert sum(r["counts"]["order_established"] for r in records) == stated
    assert sum(r["coverage"]["frozen_pairs"] for r in records) == known
    assert sum(r["coverage"]["order_stated"] for r in records) == reported
print("Archived report example, detected-pair coverage, and catalogued-pair totals verified.")

tracked = rows("second-tracker")
overhead = [r for r in tracked if r["dataset"] == "external" and r["tracker"] == "verified"]
carom = [r for r in tracked if r["dataset"] == "carom" and r["tracker"] == "verified"]
assert len(overhead) == 1928 and len(carom) == 5385
assert Counter(r["evidence"] for r in overhead)["confirmed"] == 1906
assert Counter(r["evidence"] for r in carom)["contradicted"] == 8
assert load("second-tracker")["videos"]["carom"]["verified"]["strict"]["false_event"] == 75
human = load("human-truth")["readers"]["reviewer1"]["verdict"]
assert human["H1_stated_and_decided"] == 45 and human["H1_wrong_among_stated"] == 3 and not human["H1_pass"]
retimed = load("order-aware")["carom"]["groups"]["all"]
assert [retimed[k] for k in ("paired_both_measured", "fixed", "broken")] == [1665, 9, 2]
sampling = load("fps-rule")["exact"]["always"]
assert sampling["cases"]-sampling["unmeasurable"] == 1419
assert sampling["not_certified"] == 25 and sampling["not_certified_all_kept_frames_measured"] == 0
print("Outline tracker, human discrepancies, paired retiming, and frame sampling checked.")

t = defaultdict(list)
for r in rows("adoption-compare","timing_records.jsonl"):
    t[r["method"],r["start"]].append(r)
assert len(t) == 8 and all(len(v)==3 for v in t.values())
sep = median(median(r["wall_seconds"] for r in t["separating_frame",i]) for i in range(4))
rife = median(median(r["wall_seconds"] for r in t["output_rule",i]) for i in range(4))
rest = median(median(r["wall_seconds"] for r in t["output_rule",i])
              - median(r["inner_seconds"]["interpolation"] for r in t["output_rule",i])
              for i in range(4))
assert [round(v,2) for v in (sep,rife,rest)] == [10.55,76.89,35.83]
comparisons = load("adoption-compare","table.json")
strict, = [r for r in comparisons if r["video"]=="external" and r["model"]=="RIFE" and r["every"]==4
           and r["reference"]=="outline" and r["reference_needs_every_frame"]]
assert strict["pairs_the_reference_orders"] == 87
assert strict["cases"]-strict["output_rule"]["unscorable"] == 348
assert [strict[k]["right"] for k in ("output_rule","separating_frame")] == [307,223]
assert all(strict[k]["reversed"] == 0 for k in ("output_rule","separating_frame"))
color = [r for r in comparisons if r["reference"]=="colour" and not r["reference_needs_every_frame"]]
assert sum(r["output_rule"]["reversed"] for r in color)==17
assert sum(r["separating_frame"]["reversed"] for r in color)==0
print("Matched timing and separate order comparison verified.")

rev = json.loads((base/"reanalysis/decision_rows.json").read_text(encoding="utf-8"))
errs = rev["reversed_cases"]
assert len(errs)==17 and len({(e["video"],e["pair_id"]) for e in errs})==7
assert all(e["separating_order"] is None and e["order"]!=e["reference_orders"]["colour"]["all"] for e in errs)
frozen = [e for e in errs if e["reference_orders"]["outline_frozen"]["complete"]]
assert len(frozen)==5 and len({(e["video"],e["pair_id"]) for e in frozen})==3
assert all(e["reference_orders"]["outline_frozen"]["complete"]!=e["order"] for e in frozen)
relaxed = [e for e in errs if e["reference_orders"]["outline_relaxed"]["all"]]
assert len(relaxed)==16 and all(e["reference_orders"]["outline_relaxed"]["all"]!=e["order"] for e in relaxed)
pairs = rev["frame_rate_cases"]
assert all(r["high_stride"]==2 and r["low_stride"]==4 and r["high_phase"]==r["low_phase"]%2 for r in pairs)
missing = [r for r in pairs if r["low_reason"]=="no_separating_input_frame"]
turning = [r for r in pairs if r["low_reason"]=="nonmonotonic_input_track"]
assert (len(missing),len(turning))==(529,394)
assert sum(r["high_reason"]=="separating_input_frame" for r in missing)==200
assert all(r["high_reason"]=="nonmonotonic_input_track" for r in turning)
assert sum(r["low_reason"]=="separating_input_frame" and r["high_reason"]=="nonmonotonic_input_track" for r in pairs)==103
print("Paired checks: 5 of 17 reversals corroborated by complete frozen outline tracks; 200 of 529 missing-frame cases recovered.")

data = json.loads((base/"review/audit.json").read_text(encoding="utf-8"))
syn=data["synthetic"]
assert syn["common_readable_inputs"]==357 and syn["fixed_gap_exact"]==71
assert [syn["models"][m]["unreadable"] for m in ("RIFE","IFRNet","CAIN")]==[0,3,0]
assert [syn["models"][m]["common_reversed"] for m in ("RIFE","IFRNet","CAIN")]==[3,3,4]
assert not any(x["kept_changed"] for x in syn["models"].values())
assert list(syn["intervening_frame_margin_check"].values())==[79,79,45,18,0]
sweep=data["sparse_margin_sweep"]
for name, size, low, high in (("carom",5100,2607,1527),("external",1260,745,376)):
    series=sweep[name]["sweep"]
    assert sweep[name]["logged_cases_reproduced"]==size
    assert series["2"]["reference_match"]==low and series["9"]["reference_match"]==high
    assert all(sum(v.values())==size and not v.get("reference_reversal",0) for v in series.values())
dense=data["recorded_output"]
for video,total,supported in (("cradle",46,46),("carom",41,6),("external",12,0)):
    values=[v for k,v in dense[video].items() if k!="common"]
    assert sum(v["reversal"] for v in values)==total
    assert sum(v["dense_separating"] for v in values)==supported
adopted=[r for rows in data["adopted_reversals"].values() for r in rows]
assert len(adopted)==17 and sum(r["dense_separating"] for r in adopted)==3
print("November 30 checks reproduced: source support 3 of 17, margin sweep, common-input cohort, ambiguity checks.")
