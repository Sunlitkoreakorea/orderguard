"""External check on a second, independent video: an overhead replay of a three-cushion shot
from a different billiard hall, camera and lighting (Wikimedia Commons, CC BY 3.0).

Nothing is tuned on this video. The ball tracker and event rules are the frozen ones from
run_real_carom.py; the learned ball verifier is trained only on the first video (all four of
its camera shots, the same settings as run_verifier_study.py).

  interp   the main finding again: certify each event pair from the kept frames (every 2nd /
           4th / 6th frame, all phases) and check what RIFE / IFRNet show in between
  quality  the checker on poorer copies of the kept frames (the 24 conditions of
           run_carom_quality.py plus the original frames), with the frozen tracker and with the
           verifier (+ the no-gap rule)

Stages: truth -> interp; train -> quality; report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_carom_quality as cq  # noqa: E402
import run_real_carom as rc  # noqa: E402
import run_verifier_study as vs  # noqa: E402
from run_real_cradle import baseline_dense, neural_dense, sha256_file  # noqa: E402

SOURCE = {
    "title": "File:(ENG) 당구 여신 차유람 당황시킨 대환장 당구 내기... (운동뭐하니-) Ep.05.webm",
    "page": "https://commons.wikimedia.org/wiki/File:(ENG)_%EB%8B%B9%EA%B5%AC_%EC%97%AC%EC%8B%A0_%EC%B0%A8%EC%9C%A0%EB%9E%8C_"
            "%EB%8B%B9%ED%99%A9%EC%8B%9C%ED%82%A8_%EB%8C%80%ED%99%98%EC%9E%A5_%EB%8B%B9%EA%B5%AC_%EB%82%B4%EA%B8%B0..._"
            "(%EC%9A%B4%EB%8F%99%EB%AD%90%ED%95%98%EB%8B%88-)_Ep.05.webm",
    "author": "힙으뜸", "license": "CC BY 3.0",
}
SEGMENT = (356, 600)                 # frames of the overhead replay (inclusive), between the cut at 348 and at 601
CROP = (230, 60, 1530, 956)          # x, y, w, h: the table in that replay
METHODS = ("neural_rife_v46", "neural_ifrnet_gopro", "baseline_nearest")
TAU = 0.9


def read_segment(video: Path) -> np.ndarray:
    x, y, w, h = CROP
    lo, hi = SEGMENT
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                          f"trim=start_frame={lo}:end_frame={hi + 1},crop={w}:{h}:{x}:{y}", "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(frames) != hi - lo + 1:
        raise RuntimeError(f"decoded {len(frames)} frames, expected {hi - lo + 1}")
    return frames


def scaled_size(scale: float) -> tuple[int, int]:
    return int(round(CROP[2] * scale / 2)) * 2, int(round(CROP[3] * scale / 2)) * 2


def recordings(frames: np.ndarray, pairs: list[dict]):
    """(stride, phase, kept indices) of every recording whose kept frames bracket at least one pair window."""
    n = len(frames)
    for stride in rc.STRIDES:
        for phase in range(stride):
            idx = np.arange(phase, n, stride)
            if any(idx[0] <= p["window"][0] and idx[-1] >= p["window"][1] for p in pairs):
                yield stride, phase, idx


def truth_stage(args) -> None:
    frames = read_segment(args.video)
    n = len(frames)
    _, _, w, h = CROP
    polygon = rc.table_polygon(list(frames[::10]))
    area = rc.polygon_mask(polygon, w, h)
    pos = rc.track(frames, area)
    cuts = [0, n]
    collisions = rc.find_collisions(pos, cuts)
    pairs = [rc.pair_truth(pos, p) for p in rc.collision_pairs(pos, collisions)]
    crossings = rc.find_crossings(pos, cuts)
    pairs += [rc.pair_truth(pos, p) for p in rc.crossing_pairs(pos, crossings)]
    for i, p in enumerate(pairs):
        p["pair_id"] = i
        gap = p["true_gap_frames"]
        p["usable"] = gap is not None and gap > 0 and (p["family"] == "collision" or gap >= rc.MIN_TRUE_GAP)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "truth_positions.npy", pos)
    (args.output / "truth.json").write_text(json.dumps({
        "source": SOURCE, "video_sha256": sha256_file(args.video), "segment": SEGMENT, "crop": CROP, "fps": rc.FPS,
        "table_polygon": polygon, "collisions": collisions, "crossings": len(crossings), "pairs": pairs}, indent=1,
        ensure_ascii=False), encoding="utf-8")
    use = [p for p in pairs if p["usable"]]
    print(f"frames {n}, found {[round(float(np.mean(~np.isnan(pos[:, j, 0]))), 3) for j in range(3)]}, "
          f"collisions {len(collisions)}, usable pairs {len(use)} "
          f"({sum(p['family'] == 'collision' for p in use)} collision, {sum(p['family'] == 'crossing' for p in use)} crossing)")


def load(args):
    truth = json.loads((args.output / "truth.json").read_text(encoding="utf-8"))
    return truth, [p for p in truth["pairs"] if p["usable"]]


def interp_stage(args) -> None:
    truth, pairs = load(args)
    frames = read_segment(args.video)
    _, _, w, h = CROP
    area = rc.polygon_mask(truth["table_polygon"], w, h)
    out = args.output / "records_interp.jsonl"
    done = {(r["method"], r["stride"], r["phase"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} \
        if out.exists() else set()
    for stride, phase, idx in recordings(frames, pairs):
        inputs = frames[idx]
        input_pos = rc.track(inputs, area, step=stride)
        todo = [p for p in pairs if idx[0] <= p["window"][0] and idx[-1] >= p["window"][1]]
        for method in METHODS:
            if (method, stride, phase) in done:
                continue
            started = time.perf_counter()
            if method.startswith("neural"):
                dense, infer = neural_dense(method, inputs, stride, args.work, args.vendor.resolve())
            else:
                dense, infer = baseline_dense(method, inputs, stride), 0.0
            anchor = int(np.abs(dense[::stride].astype(int) - inputs.astype(int)).max())
            out_pos = rc.track(dense, area)
            out_times = idx[0] + np.arange(len(dense), dtype=float)
            rows = [rc.evaluate(p, idx.astype(float), input_pos, out_times, out_pos) for p in todo]
            with out.open("a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps({**r, "method": method, "stride": stride, "phase": phase, "anchor_max_pixel_difference": anchor,
                                        "inference_seconds": infer}) + "\n")
            print(f"{method} stride={stride} phase={phase} pairs={len(rows)} seconds={time.perf_counter() - started:.0f}", flush=True)


def train_stage(args) -> None:
    """Final verifier: all four camera shots of the first video, the run_verifier_study settings."""
    data = [np.load(p) for p in sorted(args.features.glob("features_*.npz"))]
    if len(data) != 4:
        raise RuntimeError(f"expected the 4 feature files of the first video in {args.features}, found {len(data)}")
    X = np.concatenate([d["X"] for d in data])
    y = np.concatenate([d["y"] for d in data])
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                           class_weight="balanced", random_state=0).fit(X, y)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "verifier_first_video.pkl").open("wb") as f:
        pickle.dump(model, f)
    (args.output / "verifier_training.json").write_text(json.dumps({"blobs": int(len(y)), "balls": int(y.sum()),
                                                                    "files": [p.name for p in sorted(args.features.glob("features_*.npz"))]},
                                                                   indent=1), encoding="utf-8")
    print("trained on", len(y), "blobs")


def quality_stage(args) -> None:
    truth, pairs = load(args)
    frames = read_segment(args.video)
    n = len(frames)
    with (args.output / "verifier_first_video.pkl").open("rb") as f:
        model = pickle.load(f)
    out = args.output / "records_quality.jsonl"
    done = {(r["condition"], r["stride"], r["phase"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} \
        if out.exists() else set()
    polygon = np.asarray(truth["table_polygon"])
    for cond in vs.all_conditions():
        key = vs.key_of(cond)
        size = (CROP[2], CROP[3]) if cond["resolution"] == "original" else scaled_size(cond["scale"])
        sx, sy = size[0] / CROP[2], size[1] / CROP[3]
        wpoly = cq.to_working(polygon, sx, sy).tolist()
        area = rc.polygon_mask(wpoly, *size, grow=max(2, int(round(6 * (sx + sy) / 2))))
        edge = vs.polygon_inside_distance(wpoly, *size)
        for stride, phase, idx in recordings(frames, pairs):
            if (key, stride, phase) in done:
                continue
            if cond["resolution"] == "original":
                kept, times = frames[idx], idx.astype(float)
            else:
                ex, times = cq.exposed(frames, 0, idx, stride, cond["exposure"], n)
                kept = cq.degrade(ex, size, cond["crf"], rc.FPS / stride, args.work)
            with cq.tracker_scale(sx, sy):
                frozen_pos = cq.to_original(rc.track(kept, area, step=stride), sx, sy)
                per_frame = [vs.frame_candidates(f, area, edge, cond, (sx + sy) / 2) for f in kept]
                ver_pos = cq.to_original(vs.track_with_probs(per_frame, vs.predict(model, per_frame), TAU, stride), sx, sy)
                rows = []
                for p in pairs:
                    if not (times[0] <= p["window"][0] and times[-1] >= p["window"][1]):
                        continue
                    a = rc.evaluate(p, times, frozen_pos, times, frozen_pos)
                    b = rc.evaluate(p, times, ver_pos, times, ver_pos)
                    rows.append({"pair_id": p["pair_id"], "family": p["family"],
                                 "frozen": {"tier1": a["tier1"]["order"], "measured": a["input_frames_measured"],
                                            "in_window": a["input_frames_in_window"]},
                                 "verifier": {"tier1": b["tier1"]["order"], "measured": b["input_frames_measured"],
                                              "in_window": b["input_frames_in_window"]}})
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"condition": key, **cond, "stride": stride, "phase": phase, "cases": rows}) + "\n")
            rev = sum(r["verifier"]["tier1"] == "effect_first" for r in rows), sum(r["frozen"]["tier1"] == "effect_first" for r in rows)
            print(f"{key} stride={stride} phase={phase} cases={len(rows)} reverse verifier/frozen={rev}", flush=True)


def report_stage(args) -> None:
    truth, pairs = load(args)
    lines = ["# 외부 영상 확인: 다른 당구장의 천장 카메라 리플레이", "",
             f"원본: Wikimedia Commons \"{SOURCE['title'][5:]}\" (작성자 {SOURCE['author']}, {SOURCE['license']}), 프레임 {SEGMENT[0]}~{SEGMENT[1]}. "
             f"이 영상에서는 아무것도 조정하지 않았습니다(첫 영상의 고정 추적기 / 사건 규칙, 첫 영상으로만 학습한 판별기).", "",
             f"사용 가능한 사건 쌍 {len(pairs)}개(충돌 {sum(p['family'] == 'collision' for p in pairs)}, 선 통과 {sum(p['family'] == 'crossing' for p in pairs)}).", ""]
    summary = {}
    ip = args.output / "records_interp.jsonl"
    if ip.exists():
        rows = [json.loads(l) for l in ip.read_text(encoding="utf-8").splitlines()]
        lines += ["## E1 / E4: 보간 출력 (원래 프레임)", "",
                  "| 방법 | 사례 / 측정 | 1단계 인증 | 인증 중 오답 | 미인증(판정 불가 포함) | 미인증 중 오답 | 원본 프레임 보존(최대 픽셀 차) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            mine = [r for r in rows if r["method"] == m]
            meas = [r for r in mine if r["output_correct"] is not None]
            cert = [r for r in meas if r["tier1"]["order"] == "cause_first"]
            unc = [r for r in meas if r["tier1"]["order"] in ("not_certified", "unmeasurable")]
            s = {"cases": len(mine), "measured": len(meas), "certified": len(cert), "certified_wrong": sum(not r["output_correct"] for r in cert),
                 "uncertified": len(unc), "uncertified_wrong": sum(not r["output_correct"] for r in unc),
                 "tier1_reverse": sum(r["tier1"]["order"] == "effect_first" for r in mine),
                 "anchor": max((r["anchor_max_pixel_difference"] for r in mine), default=None)}
            summary[m] = s
            lines.append(f"| {m} | {s['cases']} / {s['measured']} | {s['certified']} | **{s['certified_wrong']}** | {s['uncertified']} | "
                         f"{s['uncertified_wrong']} | {s['anchor']} |")
        lines.append("")
    qp = args.output / "records_quality.jsonl"
    if qp.exists():
        rows = [json.loads(l) for l in qp.read_text(encoding="utf-8").splitlines()]
        lines += ["## E2 / E3: 화질 조건별 원본만 보는 판별", "",
                  "| 조건 | 사례 | 고정 추적기 인증 / 반대 | 판별기 인증 / 반대 | 판별기 + 빈 프레임 없음 인증 / 반대 |", "|---|---:|---|---|---|"]
        tot = {"frozen": [0, 0], "verifier": [0, 0], "combo": [0, 0]}
        q = {}
        for cond in vs.all_conditions():
            k = vs.key_of(cond)
            cs = [c for r in rows if r["condition"] == k for c in r["cases"]]
            if not cs:
                continue
            f = (sum(c["frozen"]["tier1"] == "cause_first" for c in cs), sum(c["frozen"]["tier1"] == "effect_first" for c in cs))
            v = (sum(c["verifier"]["tier1"] == "cause_first" for c in cs), sum(c["verifier"]["tier1"] == "effect_first" for c in cs))
            full = [c for c in cs if c["verifier"]["measured"] == c["verifier"]["in_window"]]
            g = (sum(c["verifier"]["tier1"] == "cause_first" for c in full), sum(c["verifier"]["tier1"] == "effect_first" for c in full))
            q[k] = {"cases": len(cs), "frozen": f, "verifier": v, "combo": g}
            for name, val in (("frozen", f), ("verifier", v), ("combo", g)):
                tot[name][0] += val[0]
                tot[name][1] += val[1]
            lines.append(f"| {k} | {len(cs)} | {f[0]} / **{f[1]}** | {v[0]} / **{v[1]}** | {g[0]} / **{g[1]}** |")
        summary["quality"] = q
        summary["quality_totals"] = tot
        lines += ["", f"합계(25조건): 고정 추적기 {tot['frozen'][0]} / {tot['frozen'][1]}, 판별기 {tot['verifier'][0]} / {tot['verifier'][1]}, "
                      f"판별기 + 빈 프레임 없음 {tot['combo'][0]} / {tot['combo'][1]} (인증 / 반대)", ""]
    e1 = all(summary.get(m, {}).get("certified_wrong", 1) == 0 for m in METHODS[:2]) if ip.exists() else None
    e2 = summary.get("quality_totals", {}).get("combo", [None, None])[1] == 0 if qp.exists() else None
    summary["verdict"] = {"E1_certified_outputs_never_wrong": e1, "E2_combo_zero_reverse": e2}
    lines += ["## 사전 판정", "",
              f"- E1 (신경망 출력, 1단계 인증 사례 오답 0): {'통과' if e1 else '실패' if e1 is not None else '미실행'}",
              f"- E2 (판별기 + 빈 프레임 없음, 25조건 반대 인증 0): {'통과' if e2 else '실패' if e2 is not None else '미실행'}", "",
              "## 해석 범위", "",
              "샷 하나(8초)의 리플레이라 사건 쌍이 적고 서로 독립이 아닙니다. 다른 당구장 / 카메라 / 조명에서도 같은 결과가 나오는지 보는 작은 외부 확인이며, 오류율 추정이 아닙니다. "
              "정답 위치는 같은 고정 추적기로 원래 프레임에서 읽었습니다."]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.output / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["verdict"]), json.dumps(summary.get("quality_totals")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("truth", "interp", "train", "quality", "report"))
    ap.add_argument("--video", type=Path, default=ROOT / "trust-study" / "external" / "source" / "replay_video.webm")
    ap.add_argument("--output", type=Path, default=ROOT / "trust-study" / "external")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--features", type=Path, help="folder with features_*.npz from run_verifier_study.py features")
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    args = ap.parse_args()
    if args.stage in ("interp", "quality") and args.work is None:
        ap.error("--work is required (keep it outside OneDrive)")
    if args.stage in ("interp", "quality"):
        freeze = args.output / f"run_freeze_{args.stage}.json"
        if not freeze.exists():
            freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": {
                p: sha256_file(ROOT / p) for p in ("tools/run_external_check.py", "tools/run_real_carom.py",
                                                    "tools/run_verifier_study.py", "tools/run_carom_quality.py",
                                                    "src/trust_guard.py")}}, indent=1), encoding="utf-8")
    {"truth": truth_stage, "interp": interp_stage, "train": train_stage, "quality": quality_stage,
     "report": report_stage}[args.stage](args)


if __name__ == "__main__":
    main()
