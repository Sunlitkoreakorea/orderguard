"""CAIN on the synthetic holdout: the one cell of the model x data grid that had not been run.

The holdout study (trust-study/PROTOCOL.md) left CAIN out because its executable wrote black
frames and can only make midpoints. Both are handled since the model-family extension
(run_model_extension.cain_dense: pad to a multiple of 64, repeat the 2x step, stop on a black
frame), and the holdout's kept-frame spacings 2, 4 and 8 are all powers of two.

This tool calls the frozen scene code of the holdout (run_trust_study.run_scene) with CAIN as the
only method, so the scenes, the kept frames, the input-only check and the reading of the output are
the frozen ones. Every record is checked against the frozen run: same kept-frame hashes, same
input-only decision. The tables come from the frozen analysis functions.

Stages: run -> report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import analyze_trust_study as at  # noqa: E402
import run_model_extension as me  # noqa: E402
import run_trust_study as ts  # noqa: E402

METHOD = "neural_cain"
EARLIER = ("neural_rife_v46", "neural_ifrnet_gopro")
HOLDOUT = ROOT / "trust-study" / "holdout"
OUT = ROOT / "trust-study" / "models-holdout"
LOG = "records_shard0.jsonl"            # the name the frozen loader reads


def cain_frames(model: str, inputs: list[np.ndarray], stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    """Stands in for run_trust_study.neural_frames: the same kept frames in, the same number of frames out."""
    frames, seconds = me.cain_dense(np.stack(inputs), stride, work, vendor)
    if len(frames) != ts.FRAMES:
        raise RuntimeError(f"CAIN returned {len(frames)} frames, the holdout clips have {ts.FRAMES}")
    return frames, seconds


def plain(value):
    """As it reads back from a JSON file (tuples become lists), for comparing with the frozen records."""
    return json.loads(json.dumps(value))


def frozen_inputs() -> dict[tuple, tuple]:
    """(seed, stride) -> (kept-frame hashes, input-only decision) in the frozen holdout run."""
    return {(r["seed"], r["stride"]): (r["input_sha256"], r["tier1"]) for r in at.load(HOLDOUT) if r["method"] == EARLIER[0]}


def scene_records(scene: dict, expected: dict, work: Path, vendor: Path) -> list[dict]:
    """The frozen scene code with CAIN as its only method; refuses records whose kept frames or
    input-only decision are not those of the frozen run."""
    frozen = ts.NEURAL, ts.BASELINES, ts.neural_frames
    ts.NEURAL, ts.BASELINES, ts.neural_frames = (METHOD,), (), cain_frames
    try:
        records = ts.run_scene(scene, work, vendor)
    finally:
        ts.NEURAL, ts.BASELINES, ts.neural_frames = frozen
    for r in records:
        if (r["input_sha256"], plain(r["tier1"])) != expected[(r["seed"], r["stride"])]:
            raise RuntimeError(f"seed {r['seed']} stride {r['stride']}: kept frames or input-only decision differ from the frozen run")
    return records


def run(args) -> None:
    scenes = ts.scenes_for("holdout")
    if plain(scenes) != json.loads((HOLDOUT / "scenes.json").read_text(encoding="utf-8")):
        raise RuntimeError("the scenes differ from the frozen holdout scenes")
    expected = frozen_inputs()
    (OUT / "scenes.json").write_text(json.dumps(scenes, indent=2), encoding="utf-8")
    log = OUT / LOG
    done = {json.loads(line)["seed"] for line in log.read_text(encoding="utf-8").splitlines() if line} if log.exists() else set()
    work = args.work.resolve() / "holdout_cain"
    for n, scene in enumerate(scenes, 1):
        if scene["seed"] in done:
            continue
        started = time.perf_counter()
        records = scene_records(scene, expected, work, args.vendor.resolve())
        with log.open("a", encoding="utf-8") as handle:         # one scene = three records, written together
            handle.write("".join(json.dumps(r) + "\n" for r in records))
        print(f"scene {n}/{len(scenes)} seed={scene['seed']} family={scene['family']} seconds={time.perf_counter() - started:.0f}", flush=True)
    print("DONE", len(scenes))


def prepared(rows: list[dict], scenes: dict) -> list[dict]:
    for r in rows:                      # the two fields the frozen analysis adds before its tables
        r["valid_reference"] = r["reference_order"] == r["true_order"]
        r["predicted_tier1"] = at.predicted_certification(r, scenes[r["seed"]])
    return rows


def tables(rows: list[dict], methods: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """The frozen rule and family tables for the given methods."""
    frozen = at.METHODS
    at.METHODS = methods
    try:
        return at.rule_table(rows), at.family_table(rows)
    finally:
        at.METHODS = frozen


def by_rate(rows: list[dict]) -> dict:
    out = {}
    for stride in ts.STRIDES:
        members = [r for r in rows if r["stride"] == stride and r["valid_reference"]]
        read = [r for r in members if r["output"]["measured"]]
        cert = [r for r in read if at.trust_rules(r)["input_tier1"]]
        rest = [r for r in read if not at.trust_rules(r)["input_tier1"]]
        out[f"{ts.FPS // stride} fps"] = {"clips": len(members), "unreadable": len(members) - len(read),
                                         "separating_frame": len(cert), "separating_frame_reversed": sum(not r["output_correct"] for r in cert),
                                         "no_separating_frame": len(rest), "no_separating_frame_reversed": sum(not r["output_correct"] for r in rest)}
    return out


def report(args) -> None:
    scenes = {s["seed"]: s for s in json.loads((OUT / "scenes.json").read_text(encoding="utf-8"))}
    rows = prepared(at.load(OUT), scenes)
    rules, families = tables(rows, (METHOD,))
    old = prepared(at.load(HOLDOUT), scenes)
    old_rules, _ = tables(old, EARLIER)
    rule = {(t["method"], t["rule"]): t for t in rules + old_rules}
    tier1, everything = rule.get((METHOD, "input_tier1")), rule.get((METHOD, "always_trust"))
    anchor = max((r["anchor_max_pixel_difference"] for r in rows), default=None)
    summary = {
        "scenes": len({r["seed"] for r in rows}), "clips": len(rows), "complete": len(rows) == len(scenes) * len(ts.STRIDES),
        "unreadable_outputs": sum(not r["output"]["measured"] for r in rows),
        "anchor_max_pixel_difference": anchor,
        "mean_inference_seconds": float(np.mean([r["inference_seconds"] for r in rows])) if rows else None,
        "rules": rules, "families": families, "by_rate": by_rate(rows),
        "earlier_models": {m: {k: rule[(m, k)] for k in ("always_trust", "input_tier1")} for m in EARLIER},
        "verdict": {"H0_kept_frames_unchanged": anchor == 0,
                    "H1_reversed_with_separating_frame": None if tier1 is None else tier1["wrong_trusted"],
                    "H1_pass": tier1 is not None and tier1["wrong_trusted"] == 0 and len(rows) == len(scenes) * len(ts.STRIDES)},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    yes = lambda ok: "통과" if ok else "실패"  # noqa: E731
    names = {"neural_rife_v46": "RIFE v4.6", "neural_ifrnet_gopro": "IFRNet GoPro", METHOD: "CAIN"}
    md = ["# 합성 홀드아웃에서 CAIN (모델 확장의 남은 칸)", "",
          "홀드아웃의 고정된 장면 코드에 CAIN만 바꿔 끼웠습니다. 장면, 남긴 프레임, 원본만 보는 판정, 출력 읽는 방법은 홀드아웃 실행과 같고, "
          "기록마다 남긴 프레임의 해시와 원본 판정이 고정 기록과 같은지 확인했습니다. 이 문서는 개발 기록이며 IMLO 제출 보고서가 아닙니다.", "",
          f"장면 {summary['scenes']}개, 출력 {summary['clips']}개({'전부 실행' if summary['complete'] else '일부만 실행'}), 읽을 수 없는 출력 {summary['unreadable_outputs']}개, "
          f"남긴 프레임 최대 픽셀 차 {anchor}, 클립당 평균 실행 시간 {summary['mean_inference_seconds']:.1f}초.", "",
          "## 사전 판정", "",
          f"- H0 (남긴 프레임이 원본과 같음): 최대 픽셀 차 {anchor} → {yes(summary['verdict']['H0_kept_frames_unchanged'])}",
          f"- H1 (가르는 프레임이 있는 읽을 수 있는 출력에서 뒤집힌 순서 0): {summary['verdict']['H1_reversed_with_separating_frame']}개 → {yes(summary['verdict']['H1_pass'])}", "",
          "## 모델별 비교 (RIFE와 IFRNet은 홀드아웃 고정 기록을 같은 함수로 다시 센 값)", "",
          "| 모델 | 읽을 수 있는 출력 | 그중 뒤집힘 | 가르는 프레임 있음 | 그중 뒤집힘 | 가르는 프레임 없음 | 그중 뒤집힘 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m in (*EARLIER, METHOD):
        a, t = rule.get((m, "always_trust")), rule.get((m, "input_tier1"))
        if a and t:
            md.append(f"| {names[m]} | {a['measured_clips']} | {a['wrong_total']} | {t['trusted_clips']} | {t['wrong_trusted']} | "
                      f"{a['measured_clips'] - t['trusted_clips']} | {a['wrong_total'] - t['wrong_trusted']} |")
    md += ["", "## CAIN, 입력 프레임률별", "",
           "| 입력 | 출력 | 읽을 수 없음 | 가르는 프레임 있음 | 그중 뒤집힘 | 가르는 프레임 없음 | 그중 뒤집힘 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for label, s in summary["by_rate"].items():
        md.append(f"| {label} | {s['clips']} | {s['unreadable']} | {s['separating_frame']} | {s['separating_frame_reversed']} | "
                  f"{s['no_separating_frame']} | {s['no_separating_frame_reversed']} |")
    md += ["", "## CAIN, 운동 계열별 (읽을 수 있는 출력)", "", "| 계열 | 가르는 프레임 | 출력 | 뒤집힘 |", "|---|---|---:|---:|"]
    for f in families:
        md.append(f"| {f['family']} | {'있음' if f['tier1'] == 'certified' else '없음'} | {f['clips']} | {f['wrong']} |")
    md += ["", "## 해석 범위", "",
           "CAIN은 홀드아웃을 고정할 때의 계획에 없던 모델입니다. 다른 두 모델의 홀드아웃 결과와 CAIN의 실제 영상 결과를 본 뒤에 추가했고, 판정 기준은 이 실행 전에 따로 고정했습니다. "
           "같은 장면이 프레임률 세 가지로 들어가므로 출력 수는 독립 표본 수가 아닙니다."]
    (OUT / "결과.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary["verdict"], indent=1))
    if everything and tier1:
        print(f"CAIN: readable {everything['measured_clips']} reversed {everything['wrong_total']} | separating frame {tier1['trusted_clips']} "
              f"reversed {tier1['wrong_trusted']} | unreadable {summary['unreadable_outputs']} | clips {summary['clips']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("run", "report"))
    ap.add_argument("--work", type=Path)
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report(args)
        return
    if args.work is None:
        ap.error("--work is required (keep it outside OneDrive)")
    freeze = OUT / "run_freeze.json"
    if not freeze.exists():
        freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": {
            p: me.cradle.sha256_file(ROOT / p) for p in ("tools/run_holdout_cain.py", "tools/run_trust_study.py", "tools/analyze_trust_study.py",
                                                          "tools/run_model_extension.py", "src/trust_guard.py", "src/guarded_detector.py")}},
            indent=1), encoding="utf-8")
    run(args)


if __name__ == "__main__":
    main()
