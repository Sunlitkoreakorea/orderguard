"""Two ways of reporting an order from a thinned recording, side by side (a post hoc measurement; it tests no hypothesis).

  output rule       interpolate back to 30 fps with a model, track the balls in the output and report an order
                    when the two crossings are at least one output frame apart
  separating frame  report an order when a kept frame shows one ball past its line and the other short of its own
                    (the rule of this project)

Stages
  table    counts from the frozen logs, no new run: right / reversed / withheld for both rules, for every video,
           frame spacing, model and reference track
  inputs   the overhead replay thinned to every 4th frame from each of its four starting frames, written as four
           lossless video files (--work)
  run      one pipeline on one input file -> one JSON result file. This is the timed unit and runs as its own process
  time     wall time of `run` for both pipelines on every input, REPEATS times, the order of the two alternating
  report   summary.json and 결과.md

Usage: python tools/compare_adoption_rules.py table
       python tools/compare_adoption_rules.py inputs --work <folder outside the project>
       python tools/compare_adoption_rules.py time --work <same folder> [--repeat 0]
       python tools/compare_adoption_rules.py report --work <same folder>
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import orderguard_check as og  # noqa: E402
import run_external_check as external  # noqa: E402
import run_real_carom as rc  # noqa: E402
import run_real_cradle as cradle  # noqa: E402
import run_tool_end_to_end as e2e  # noqa: E402

TS = ROOT / "trust-study"
OUT = TS / "adoption-compare"
MIN_GAP = 1.0                 # output frames: the output rule reports an order only if the two crossings are this far apart
SPACING = 4                   # the timed inputs keep every 4th frame (about 7.49 fps)
REPEATS = 3
MODEL = "neural_rife_v46"
VERIFIER = TS / "external" / "verifier_first_video.pkl"
NAMES = {"neural_rife_v46": "RIFE", "neural_ifrnet_gopro": "IFRNet", "neural_cain": "CAIN"}
LOGS = {"external": [TS / "external" / "records_interp.jsonl", TS / "models" / "external" / "records_interp.jsonl"],
        "carom": [TS / "carom" / "records.jsonl", TS / "models" / "carom" / "records.jsonl"]}
REFERENCES = {"external": {"colour": TS / "external" / "truth_positions.npy", "outline": TS / "second-tracker" / "positions_external.npy"},
              "carom": {"colour": TS / "carom" / "truth_positions.npy", "outline (post hoc tracker)": TS / "second-tracker" / "post_hoc" / "positions_carom_relaxed.npy"}}
SEARCH = 6                    # dense frames either side of an output crossing in which the reference crossing is looked for


# ---------------------------------------------------------------- table: both rules on the frozen logs

def reference_order(pos: np.ndarray, pair: dict, strict: bool) -> str | None:
    """Which of the pair's two crossings comes first on a reference track (None: the track cannot say).
    strict: the track must have found both balls in every frame of the pair's window."""
    w0, w1 = pair["window"]
    if strict and np.isnan(pos[w0:w1 + 1][:, [rc.BALLS.index(pair[k]["ball"]) for k in ("first", "second")]]).any():
        return None
    gap = rc.pair_truth(pos, pair)["true_gap_frames"]
    return None if gap is None or gap == 0 else "first" if gap > 0 else "second"


def count(rows: list[dict], order: dict) -> dict:
    n = {"output_rule": Counter(), "separating_frame": Counter()}
    for r in rows:
        ref = order[r["pair_id"]]
        o = r["output"]
        said = {"output_rule": ("first" if o["order"] == "cause_first" else "second")
                if o["order"] in ("cause_first", "effect_first") and abs(o["gap_frames"]) >= MIN_GAP else None,
                "separating_frame": ("first" if r["tier1"]["order"] == "cause_first" else "second")
                if r["tier1"]["order"] in ("cause_first", "effect_first") else None}
        for rule, s in said.items():
            n[rule]["unscorable" if ref is None else "withheld" if s is None else "right" if s == ref else "reversed"] += 1
    return {rule: {k: c[k] for k in ("right", "reversed", "withheld", "unscorable")} for rule, c in n.items()}


def table() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for video, logs in LOGS.items():
        truth = json.loads((TS / video / "truth.json").read_text(encoding="utf-8"))
        pairs = [p for p in truth["pairs"] if p["usable"] and p["family"] == "crossing"]
        rows = [json.loads(line) for log in logs for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        for ref_name, path in REFERENCES[video].items():
            pos = np.load(path)
            for strict in (False, True):
                order = {p["pair_id"]: reference_order(pos, p, strict) for p in pairs}
                for spacing in sorted({r["stride"] for r in rows}):
                    for method, name in NAMES.items():
                        mine = [r for r in rows if r["method"] == method and r["stride"] == spacing and r["pair_id"] in order]
                        if not mine:
                            continue
                        out.append({"video": video, "reference": ref_name, "reference_needs_every_frame": strict, "every": spacing, "model": name,
                                    "pairs": len(pairs), "pairs_the_reference_orders": sum(v is not None for v in order.values()),
                                    "reference_orders_them_the_other_way": sum(v == "second" for v in order.values()), "cases": len(mine), **count(mine, order)})
    (OUT / "table.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out:
        if not r["reference_needs_every_frame"] or (r["video"] == "external" and r["reference"] == "outline"):
            print(r["video"], r["reference"], "strict" if r["reference_needs_every_frame"] else "", "every", r["every"], r["model"], "pairs", r["pairs_the_reference_orders"],
                  "| output rule", r["output_rule"], "| separating frame", r["separating_frame"])


# ---------------------------------------------------------------- inputs: four thinned recordings as lossless files

def make_inputs(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    frames = external.read_segment(TS / "external" / "source" / "replay_video.webm")
    h, w = frames.shape[1:3]
    info = {"source_frames": int(len(frames)), "source_fps": rc.FPS, "every": SPACING, "files": {}}
    for start in range(SPACING):
        idx = np.arange(start, len(frames), SPACING)
        path = work / f"overhead_every{SPACING}_start{start}.mkv"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{rc.FPS / SPACING:.6f}", "-i", "-",
                        "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast", str(path)], input=frames[idx].tobytes(), check=True)
        back = og.read_video(path, None, 1)
        assert back.shape == frames[idx].shape and (back == frames[idx]).all(), "the file does not decode to the kept frames"
        info["files"][path.name] = {"start": start, "frames": int(len(idx)), "seconds": round(len(idx) * SPACING / rc.FPS, 2),
                                    "megabytes": round(path.stat().st_size / 1e6, 1), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        print(path.name, info["files"][path.name], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inputs.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- run: one pipeline, one input file, one result file

def event_key(e: dict) -> list:
    return [e["ball"], e["axis"], int(e["line"]), int(e["direction"]), int(e["i"]), int(e["k"])]


def run(method: str, source: Path, result: Path, work: Path, vendor: Path) -> None:
    started = time.perf_counter()
    kept = og.read_video(source, None, 1)
    with VERIFIER.open("rb") as f:
        model = pickle.load(f)
    read = time.perf_counter() - started
    inner = {"read": read}
    if method == "separating_frame":
        report = og.check(kept, float(SPACING), model)
        t = report["trackers"]["verified"]
        orders = [{"a": event_key(d["a"]), "b": event_key(d["b"]), "first": d["first"], "evidence_frame": d["evidence_frame"]}
                  for d in t["decisions"] if d["decision"] == "order_established"]
        inner.update(tracking=report["seconds"]["colour"] + report["seconds"]["verified"])
        out = {"method": method, "frames_tracked": int(len(kept)), "pairs": t["pairs"], "orders": orders, "withheld": t["pairs"] - len(orders)}
    else:
        dense, inner["interpolation"] = cradle.neural_dense(MODEL, kept, SPACING, work, vendor)
        tracks = og.track(dense, 1.0, model)
        inner["tracking"] = tracks["seconds"]["colour"] + tracks["seconds"]["verified"]
        pos = tracks["verified"]
        orders, withheld = [], 0
        found = og.pairs(og.crossings(pos, 1.0, (dense.shape[2], dense.shape[1])), 1.0)
        for a, b in found:
            ta, sa = e2e.true_crossing(pos, a, a["i"], a["k"])
            tb, sb = e2e.true_crossing(pos, b, b["i"], b["k"])
            if sa == "ok" and sb == "ok" and abs(ta - tb) >= MIN_GAP:
                orders.append({"a": event_key(a), "b": event_key(b), "first": "a" if ta < tb else "b", "times": [ta, tb]})
            else:
                withheld += 1
        out = {"method": method, "frames_tracked": int(len(dense)), "pairs": len(found), "orders": orders, "withheld": withheld}
    out["kept_frames"] = int(len(kept))
    out["inner_seconds"] = {k: round(float(v), 3) for k, v in inner.items()}
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(out), encoding="utf-8")


# ---------------------------------------------------------------- time

def machine() -> dict:
    def ask(command: str) -> str | None:
        try:
            return subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=60).stdout.strip() or None
        except Exception:
            return None
    return {"cpu": ask("(Get-CimInstance Win32_Processor).Name"), "logical_processors": os.cpu_count(),
            "gpu": ask("(Get-CimInstance Win32_VideoController).Name -join '; '"), "system": f"{platform.system()} {platform.release()}",
            "python": platform.python_version()}


def time_all(work: Path, vendor: Path, only_repeat: int | None) -> None:
    info = json.loads((OUT / "inputs.json").read_text(encoding="utf-8"))
    log = OUT / "timing_records.jsonl"
    done = set()
    if log.exists():
        done = {(r["input"], r["method"], r["repeat"]) for r in map(json.loads, log.read_text(encoding="utf-8").splitlines())}
    if not (OUT / "machine.json").exists():
        (OUT / "machine.json").write_text(json.dumps(machine(), indent=1), encoding="utf-8")
    for repeat in range(REPEATS):
        if only_repeat is not None and repeat != only_repeat:
            continue
        for name, meta in info["files"].items():
            methods = ["separating_frame", "output_rule"]
            if (repeat + meta["start"]) % 2:
                methods.reverse()                              # which pipeline goes first alternates
            for place, method in enumerate(methods):
                if (name, method, repeat) in done:
                    continue
                result = work / "results" / f"{Path(name).stem}_{method}_{repeat}.json"
                started = time.perf_counter()
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "run", "--method", method, "--input", str(work / name), "--result", str(result),
                                "--work", str(work / "tmp"), "--vendor", str(vendor)], check=True, capture_output=True)
                wall = time.perf_counter() - started
                r = json.loads(result.read_text(encoding="utf-8"))
                row = {"input": name, "start": meta["start"], "method": method, "repeat": repeat, "ran_first": place == 0, "wall_seconds": round(wall, 2),
                       "kept_frames": r["kept_frames"], "frames_tracked": r["frames_tracked"], "pairs": r["pairs"], "orders": len(r["orders"]),
                       "withheld": r["withheld"], "inner_seconds": r["inner_seconds"]}
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")
                print(row, flush=True)


# ---------------------------------------------------------------- report

def judge_orders(result: dict, start: int, dense_step: int, reference: np.ndarray) -> dict:
    """Stated orders of one result file against a reference track (frame j of the result's track = source frame start + j * dense_step)."""
    n = Counter()
    for o in result["orders"]:
        times = []
        for key in (o["a"], o["b"]):
            e = dict(zip(("ball", "axis", "line", "direction", "i", "k"), key))
            lo = max(start + e["i"] * dense_step - SEARCH, 0)
            hi = min(start + e["k"] * dense_step + SEARCH, len(reference) - 1)
            t, status = e2e.true_crossing(reference, e, lo, hi)
            times.append(t if status == "ok" else None)
        if None in times or times[0] == times[1]:
            n["unscorable"] += 1
        else:
            n["right" if ("a" if times[0] < times[1] else "b") == o["first"] else "reversed"] += 1
    return {k: n[k] for k in ("right", "reversed", "unscorable")}


def median(values: list[float]) -> float:
    return float(np.median(values))


def report(work: Path) -> None:
    rows = json.loads((OUT / "table.json").read_text(encoding="utf-8"))
    info = json.loads((OUT / "inputs.json").read_text(encoding="utf-8"))
    out = {"min_gap_output_frames": MIN_GAP, "inputs": info, "machine": json.loads((OUT / "machine.json").read_text(encoding="utf-8")) if (OUT / "machine.json").exists() else None}
    timing = [json.loads(line) for line in (OUT / "timing_records.jsonl").read_text(encoding="utf-8").splitlines()] if (OUT / "timing_records.jsonl").exists() else []
    refs = {name: np.load(path) for name, path in REFERENCES["external"].items()}
    per_input = []
    for name, meta in info["files"].items():
        entry = {"input": name, "start": meta["start"], "kept_frames": meta["frames"], "video_seconds": meta["seconds"]}
        for method, dense_step in (("separating_frame", SPACING), ("output_rule", 1)):
            mine = [t for t in timing if t["input"] == name and t["method"] == method]
            if not mine:
                continue
            first = work / "results" / f"{Path(name).stem}_{method}_0.json"
            same = None
            if first.exists():
                texts = [json.loads(p.read_text(encoding="utf-8"))["orders"] for p in sorted((work / "results").glob(f"{Path(name).stem}_{method}_*.json"))]
                same = all(t == texts[0] for t in texts)
            entry[method] = {"wall_seconds": [t["wall_seconds"] for t in mine], "wall_seconds_median": median([t["wall_seconds"] for t in mine]),
                             "frames_tracked": mine[0]["frames_tracked"], "pairs": mine[0]["pairs"], "orders": mine[0]["orders"], "withheld": mine[0]["withheld"],
                             "inner_seconds_median": {k: median([t["inner_seconds"][k] for t in mine]) for k in mine[0]["inner_seconds"]},
                             "same_orders_in_every_repeat": same,
                             "judged": {ref: judge_orders(json.loads(first.read_text(encoding="utf-8")), meta["start"], dense_step, pos) for ref, pos in refs.items()} if first.exists() else None}
        per_input.append(entry)
    out["per_input"] = per_input
    both = [e for e in per_input if "separating_frame" in e and "output_rule" in e]
    if both:
        out["overall"] = {m: {"wall_seconds_median_of_inputs": median([e[m]["wall_seconds_median"] for e in both]),
                              "wall_seconds_all_runs": sorted(t["wall_seconds"] for t in timing if t["method"] == m),
                              "seconds_per_second_of_video": median([e[m]["wall_seconds_median"] / e["video_seconds"] for e in both]),
                              "orders": sum(e[m]["orders"] for e in both), "withheld": sum(e[m]["withheld"] for e in both),
                              "judged": {ref: {k: sum(e[m]["judged"][ref][k] for e in both) for k in ("right", "reversed", "unscorable")} for ref in refs}}
                          for m in ("separating_frame", "output_rule")}
        out["overall"]["ratio_of_medians"] = out["overall"]["output_rule"]["wall_seconds_median_of_inputs"] / out["overall"]["separating_frame"]["wall_seconds_median_of_inputs"]
        rest = median([e["output_rule"]["wall_seconds_median"] - e["output_rule"]["inner_seconds_median"]["interpolation"] for e in both])
        out["overall"]["output_rule_without_interpolation_seconds"] = rest
        out["overall"]["ratio_without_interpolation"] = rest / out["overall"]["separating_frame"]["wall_seconds_median_of_inputs"]
        firsts = {m: {str(f): median([t["wall_seconds"] for t in timing if t["method"] == m and t["ran_first"] == f]) for f in (True, False)} for m in ("separating_frame", "output_rule")}
        out["overall"]["median_by_whether_it_ran_first"] = firsts
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    word = {"external": "외부 영상", "carom": "당구"}
    L = ["# 순서를 보고하는 두 방식의 비교: 보간 출력을 채택하는 규칙과 가르는 프레임 규칙 (사후 측정)", "",
         "이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다. 판정 수는 고정된 기록에서 다시 센 것이고(새 실행 없음), 처리 시간만 새로 쟀습니다. 가설을 시험한 것이 아니라 측정입니다. "
         "도구: `tools/compare_adoption_rules.py`", "",
         "- **출력 규칙:** 솎은 녹화본을 모델로 30 fps로 되돌리고, 출력에서 공을 추적해 두 통과 시각이 출력 한 프레임 이상 벌어져 있으면 그 순서를 보고합니다.",
         "- **가르는 프레임 규칙:** 남긴 프레임 한 장에서 한 공은 선을 지났고 다른 공은 아직 못 미쳤으면 그 순서를 보고합니다(이 연구의 규칙).", "",
         "## 1. 판정 수 (고정된 기록, 선 통과 사건 쌍)", "",
         "칸의 숫자는 맞게 보고 / 반대로 보고 / 보류입니다. 사례 = 사건 쌍 x 시작 프레임.", "",
         "| 영상 | 기준 궤적 | 간격 | 모델 | 사건 쌍 | 사례 | 출력 규칙 | 가르는 프레임 규칙 |", "|---|---|---:|---|---:|---:|---|---|"]
    def line(r):
        o, s = r["output_rule"], r["separating_frame"]
        scored = r["cases"] - o["unscorable"]
        ref = {"colour": "색 추적기", "outline": "윤곽 추적기", "outline (post hoc tracker)": "윤곽 추적기 (사후)"}[r["reference"]]
        return (f"| {word[r['video']]} | {ref}{' (모든 프레임에서 공을 찾은 쌍만)' if r['reference_needs_every_frame'] else ''} | {r['every']} | {r['model']} | "
                f"{r['pairs_the_reference_orders']} | {scored} | {o['right']} / {'**' + str(o['reversed']) + '**' if o['reversed'] else 0} / {o['withheld']} | "
                f"{s['right']} / {'**' + str(s['reversed']) + '**' if s['reversed'] else 0} / {s['withheld']} |")
    main_rows = [r for r in rows if r["video"] == "external" and r["reference"] == "outline" and r["reference_needs_every_frame"] and r["every"] == SPACING]
    L += [line(r) for r in main_rows]
    L += ["", "위 표는 제안된 조건(외부 영상, 네 프레임마다 한 장, 윤곽 추적기가 모든 프레임에서 두 공을 찾은 사건 쌍)입니다. 아래는 같은 규칙을 다른 조건에 적용한 수입니다.", "",
          "| 영상 | 기준 궤적 | 간격 | 모델 | 사건 쌍 | 사례 | 출력 규칙 | 가르는 프레임 규칙 |", "|---|---|---:|---|---:|---:|---|---|"]
    L += [line(r) for r in rows if not r["reference_needs_every_frame"] and r["reference"] == "colour"]
    L += ["", "| 영상 | 기준 궤적 | 간격 | 모델 | 사건 쌍 | 사례 | 출력 규칙 | 가르는 프레임 규칙 |", "|---|---|---:|---|---:|---:|---|---|"]
    L += [line(r) for r in rows if not r["reference_needs_every_frame"] and r["reference"] != "colour"]
    total = Counter()
    for r in rows:
        if not r["reference_needs_every_frame"] and r["reference"] == "colour":
            total["output"] += r["output_rule"]["reversed"]
            total["frame"] += r["separating_frame"]["reversed"]
    L += ["", f"- 색 추적기 기준으로, 두 영상의 모든 간격과 모델을 합치면 출력 규칙이 채택한 반대 순서는 {total['output']}개이고 가르는 프레임 규칙은 {total['frame']}개입니다.",
          "- 외부 영상에서 네 프레임 간격으로 쓴 조건(사건 쌍 87개)만 보면 세 모델 모두 두 규칙에서 반대가 0개이고 출력 규칙이 더 많이 보고합니다. "
          "같은 영상에서 사건 쌍 103개 전체로 세면 IFRNet이 1개, 당구 영상에서는 네 프레임 간격의 IFRNet과 여섯 프레임 간격의 RIFE, IFRNet에서 출력 규칙이 반대 순서를 채택합니다.",
          "- CAIN은 2, 4프레임 간격만 실행했습니다. 당구 영상의 윤곽 기준은 사후에 규칙 하나를 푼 추적기의 궤적입니다.", ""]

    if both:
        ov = out["overall"]
        g, r = ov["separating_frame"], ov["output_rule"]
        L += ["## 2. 처리 시간 (새로 잰 것)", "",
              f"입력은 외부 영상(8.17초)을 네 프레임마다 한 장 남긴 무손실 영상 파일 네 개(시작 프레임 0~3, 약 7.49 fps, {both[0]['kept_frames']}장 안팎)입니다. "
              "두 방식 모두 같은 파일을 읽는 것에서 시작해 순서 목록을 JSON 파일로 저장하는 것으로 끝나는 명령 하나를 따로 실행했고, 그 명령의 전체 시간을 쟀습니다. "
              f"입력마다 두 방식을 번갈아 먼저 실행하며 각각 {REPEATS}회 쟀습니다.", "",
              "| 입력 (시작 프레임) | 남긴 프레임 | 가르는 프레임 규칙: 중앙값 (3회) | 출력 규칙(RIFE): 중앙값 (3회) | 추적한 프레임: 가르는 / 출력 |", "|---|---:|---|---|---|"]
        for e in both:
            a, b = e["separating_frame"], e["output_rule"]
            L.append(f"| {e['start']} | {e['kept_frames']} | {a['wall_seconds_median']:.1f}초 ({', '.join(f'{v:.1f}' for v in a['wall_seconds'])}) | "
                     f"{b['wall_seconds_median']:.1f}초 ({', '.join(f'{v:.1f}' for v in b['wall_seconds'])}) | {a['frames_tracked']} / {b['frames_tracked']} |")
        gi = {k: median([e["separating_frame"]["inner_seconds_median"][k] for e in both]) for k in both[0]["separating_frame"]["inner_seconds_median"]}
        ri = {k: median([e["output_rule"]["inner_seconds_median"][k] for e in both]) for k in both[0]["output_rule"]["inner_seconds_median"]}
        L += ["", f"- 네 입력의 중앙값: 가르는 프레임 규칙 {g['wall_seconds_median_of_inputs']:.1f}초, 출력 규칙 {r['wall_seconds_median_of_inputs']:.1f}초. 출력 규칙이 약 {ov['ratio_of_medians']:.1f}배 걸립니다.",
              f"- 영상 1초당: 가르는 프레임 규칙 {g['seconds_per_second_of_video']:.2f}초, 출력 규칙 {r['seconds_per_second_of_video']:.2f}초.",
              f"- 안쪽 시간의 중앙값(초): 가르는 프레임 규칙은 파일 읽기 {gi['read']:.1f}, 추적 {gi['tracking']:.1f}. 출력 규칙은 파일 읽기 {ri['read']:.1f}, 보간 {ri['interpolation']:.1f}, 추적 {ri['tracking']:.1f}. "
              "나머지는 파이썬 시작과 결과 저장입니다.",
              f"- 보간 시간은 그래픽 장치에 따라 크게 달라집니다. 보간 시간을 0으로 쳐도 출력 규칙은 {ov['output_rule_without_interpolation_seconds']:.1f}초로 "
              f"가르는 프레임 규칙의 약 {ov['ratio_without_interpolation']:.1f}배입니다. 추적할 프레임이 네 배이기 때문입니다.",
              f"- 먼저 실행했을 때와 나중에 실행했을 때의 중앙값: 가르는 프레임 규칙 {ov['median_by_whether_it_ran_first']['separating_frame']['True']:.1f} / {ov['median_by_whether_it_ran_first']['separating_frame']['False']:.1f}초, "
              f"출력 규칙 {ov['median_by_whether_it_ran_first']['output_rule']['True']:.1f} / {ov['median_by_whether_it_ran_first']['output_rule']['False']:.1f}초.", ""]
        if out["machine"]:
            m = out["machine"]
            L += [f"측정한 컴퓨터: {m['cpu']}, 논리 프로세서 {m['logical_processors']}개, 그래픽 {m['gpu']}, {m['system']}, Python {m['python']}. RIFE는 ncnn-Vulkan 배포판으로 GPU에서 실행했고, 추적은 CPU에서 실행했습니다.", ""]
        L += ["### 시간을 잰 그 실행이 보고한 순서", "",
              "시간을 잰 명령은 사건 쌍을 스스로 찾습니다(40 px 격자선 통과). 그래서 위 1절의 사건 쌍과 수가 다릅니다.", "",
              "| 방식 | 찾은 사건 쌍 | 순서를 보고 | 보류 | 윤곽 기준: 맞음 / 반대 / 채점 불가 | 색 기준: 맞음 / 반대 / 채점 불가 |", "|---|---:|---:|---:|---|---|"]
        for m, label in (("separating_frame", "가르는 프레임 규칙"), ("output_rule", "출력 규칙 (RIFE)")):
            v = ov[m]
            L.append(f"| {label} | {v['orders'] + v['withheld']} | {v['orders']} | {v['withheld']} | "
                     + " | ".join(f"{v['judged'][ref]['right']} / {v['judged'][ref]['reversed']} / {v['judged'][ref]['unscorable']}" for ref in ("outline", "colour")) + " |")
        same = all(e[m]["same_orders_in_every_repeat"] for e in both for m in ("separating_frame", "output_rule"))
        L += ["", f"네 입력의 합입니다. 세 번의 반복에서 보고한 순서가 모두 같음: {'예' if same else '아니오'}. "
              f"기준 궤적에서는 출력의 통과 시각 앞뒤 {SEARCH}프레임 안에서 그 공의 통과를 찾았습니다.", ""]
    L += ["## 해석 범위", "",
          "- 사후 측정입니다. 판정 수는 이미 있던 기록을 다시 센 것이고, 어떤 조건을 표에 올릴지는 결과를 아는 상태에서 정했습니다.",
          "- 처리 시간은 이 컴퓨터 한 대, 이 영상 한 편(8.17초, 1530x956), 네 프레임 간격에서 잰 값입니다. RIFE의 시간에는 프레임을 PNG로 쓰고 읽는 시간이 들어 있고, 다른 구현에서는 달라집니다.",
          "- 두 방식 모두 같은 공 추적기(색 추적기와 판별기)를 씁니다. 출력 규칙은 추적할 프레임이 네 배입니다.",
          "- 사례는 서로 독립이 아닙니다(같은 사건 쌍이 시작 프레임마다 반복됨).", ""]
    (OUT / "결과.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.get("overall", {}).items()}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("table", "inputs", "run", "time", "report"))
    ap.add_argument("--work", type=Path)
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    ap.add_argument("--method", choices=("separating_frame", "output_rule"))
    ap.add_argument("--input", type=Path)
    ap.add_argument("--result", type=Path)
    ap.add_argument("--repeat", type=int)
    args = ap.parse_args()
    if args.stage == "table":
        table()
    elif args.stage == "inputs":
        make_inputs(args.work)
    elif args.stage == "run":
        run(args.method, args.input, args.result, args.work, args.vendor.resolve())
    elif args.stage == "time":
        time_all(args.work, args.vendor.resolve(), args.repeat)
    else:
        report(args.work)


if __name__ == "__main__":
    main()
