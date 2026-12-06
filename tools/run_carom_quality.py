"""Does the input-only check stay safe on poorer source video? (carom clip, no interpolation)

The frozen carom truth (trust-study/carom) is kept. Only the kept frames that the
checker sees are made worse, the way a cheap or low frame-rate camera would record them:

  resolution  1080p (the original) / 720p / 480p / 360p of the table crop
  compression H.264 CRF 18 / 28 / 38 (the thinned clip is encoded as its own video)
  exposure    short = the real 1/30 s frame; long = the average of all frames in the
              recording interval, as a camera that integrates light for the whole interval

The ball tracker is the frozen one from run_real_carom.py; only its pixel-size settings
are scaled with the resolution (areas by the square, lengths by the scale). The
certification margin stays 2 px in the pixels of the poorer video. Positions are mapped
back to the original crop, so the event lines and the true order are unchanged.

A certification of the wrong order here is a failure of the checker itself; every
interpolator that keeps the input frames would then show the wrong order as certain.

Stages: run -> report.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_real_carom as rc  # noqa: E402
from run_real_cradle import sha256_file  # noqa: E402

SCALES = {"1080p": 1.0, "720p": 2 / 3, "480p": 4 / 9, "360p": 1 / 3}
CRFS = (18, 28, 38)
EXPOSURES = ("short", "long")
MARGIN_WORKING_PX = 2.0
CROP_W, CROP_H = rc.CROP[2], rc.CROP[3]
TRACKER_SIZES = ("MIN_AREA", "MAX_AREA", "TYPICAL_AREA", "ROUND_AREA", "MAX_JUMP", "RING", "MARGIN")


def scaled_size(scale: float) -> tuple[int, int]:
    """Even frame size (yuv420p needs even sides) of the table crop at `scale`."""
    return int(round(CROP_W * scale / 2)) * 2, int(round(CROP_H * scale / 2)) * 2


@contextmanager
def tracker_scale(sx: float, sy: float):
    """Run the frozen tracker with its pixel sizes scaled; restores the frozen values afterwards."""
    saved = {k: getattr(rc, k) for k in TRACKER_SIZES}
    a, s = sx * sy, (sx + sy) / 2
    try:
        rc.MIN_AREA = max(4, int(round(saved["MIN_AREA"] * a)))
        rc.MAX_AREA = saved["MAX_AREA"] * a
        rc.TYPICAL_AREA = saved["TYPICAL_AREA"] * a
        rc.ROUND_AREA = saved["ROUND_AREA"] * a
        rc.MAX_JUMP = saved["MAX_JUMP"] * s
        rc.RING = (max(1, int(round(saved["RING"][0] * s))), max(2, int(round(saved["RING"][1] * s))))
        rc.MARGIN = MARGIN_WORKING_PX / s          # 2 px of the poorer video, in original-crop pixels
        yield
    finally:
        for k, v in saved.items():
            setattr(rc, k, v)


def to_working(points: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Original-crop pixel coordinates -> scaled-video coordinates (pixel-centre convention)."""
    return (np.asarray(points, float) + 0.5) * np.array([sx, sy]) - 0.5


def to_original(points: np.ndarray, sx: float, sy: float) -> np.ndarray:
    return (np.asarray(points, float) + 0.5) / np.array([sx, sy]) - 0.5


def exposed(frames: np.ndarray, first: int, idx: np.ndarray, stride: int, exposure: str,
            seg_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Recorded frames and their times. `frames[i]` is dense frame `first + i`.
    short: the dense frame itself. long: the mean of the `stride` dense frames of the recording
    interval around it (cut at the end of the camera shot); its time is the mean frame index."""
    if exposure == "short":
        return frames[idx - first], idx.astype(float)
    before = (stride - 1) // 2
    out, times = [], []
    for t in idx:
        span = np.arange(t - before, min(t - before + stride, seg_end))
        span = span[span >= first]
        out.append(np.round(frames[span - first].astype(np.float32).mean(axis=0)).astype(np.uint8))
        times.append(float(span.mean()))
    return np.stack(out), np.array(times)


def degrade(frames: np.ndarray, size: tuple[int, int], crf: int, fps: float, work: Path) -> np.ndarray:
    """Scale to `size` and round-trip through H.264 (libx264, CRF `crf`, yuv420p)."""
    n, h, w, _ = frames.shape
    width, height = size
    work.mkdir(parents=True, exist_ok=True)
    path = work / "quality.mp4"
    enc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", f"{fps:.6f}", "-i", "-", "-vf", f"scale={width}:{height}:flags=bicubic",
                          "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)],
                         input=frames.tobytes(), capture_output=True)
    if enc.returncode != 0:
        raise RuntimeError(enc.stderr.decode(errors="replace"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)
    if len(out) != n:
        raise RuntimeError(f"encoded {n} frames, decoded {len(out)}")
    return out


def conditions() -> list[dict]:
    return [{"resolution": r, "scale": SCALES[r], "crf": c, "exposure": e}
            for e in EXPOSURES for r in SCALES for c in CRFS]


def condition_key(c: dict) -> str:
    return f"{c['resolution']} crf{c['crf']} {c['exposure']}"


def run(args) -> None:
    truth = json.loads((args.carom / "truth.json").read_text(encoding="utf-8"))
    pos_truth = np.load(args.carom / "truth_positions.npy")
    pairs = [p for p in truth["pairs"] if p["usable"]]
    cuts = truth["cuts"]
    args.output.mkdir(parents=True, exist_ok=True)
    out_path = args.output / "records.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["condition"], r["segment_start"], r["stride"], r["phase"]))
    wanted = [c for c in conditions() if args.only is None or condition_key(c) in args.only]
    for s0, lo, hi in rc.stretches(pairs):
        if args.shots and s0 not in args.shots:
            continue
        s1 = cuts[cuts.index(s0) + 1]
        last = min(hi + max(rc.STRIDES), s1 - 1)
        frames = rc.read_frames(args.video, lo, last)
        polygon = np.asarray(truth["table_polygons"][cuts.index(s0)])
        seg_pairs = [p for p in pairs if p["segment"][0] == s0]
        for cond in wanted:
            size = scaled_size(cond["scale"])
            sx, sy = size[0] / CROP_W, size[1] / CROP_H
            area = rc.polygon_mask(to_working(polygon, sx, sy).tolist(), *size, grow=max(2, int(round(6 * (sx + sy) / 2))))
            for stride in rc.STRIDES:
                if args.strides and stride not in args.strides:
                    continue
                for phase in range(stride):
                    key = (condition_key(cond), s0, stride, phase)
                    if key in done:
                        continue
                    idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
                    kept, times = exposed(frames, lo, idx, stride, cond["exposure"], s1)
                    started = time.perf_counter()
                    small = degrade(kept, size, cond["crf"], rc.FPS / stride, args.work)
                    encode_s = time.perf_counter() - started
                    started = time.perf_counter()
                    with tracker_scale(sx, sy):
                        pos = rc.track(small, area, step=stride)
                        pos = to_original(pos, sx, sy)
                        track_s = time.perf_counter() - started
                        rows = []
                        for p in seg_pairs:
                            if not (times[0] <= p["window"][0] and times[-1] >= p["window"][1]):
                                continue
                            r = rc.evaluate(p, times, pos, times, pos)
                            entry = {"pair_id": p["pair_id"], "family": p["family"],
                                     "tier1": r["tier1"]["order"], "tier1_reason": r["tier1"]["reason"],
                                     "tier2": r["tier2"]["order"], "input_frames_measured": r["input_frames_measured"]}
                            if r["tier1"]["order"] == "effect_first" or r["tier2"]["order"] == "effect_first":
                                entry["detail"] = reverse_detail(p, times, pos, pos_truth)
                            rows.append(entry)
                    with out_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({
                            "condition": condition_key(cond), **cond, "segment_start": s0, "stride": stride, "phase": phase,
                            "frames": len(kept), "size": list(size), "encode_seconds": encode_s, "track_seconds": track_s,
                            "ball_found_share": [float(np.mean(~np.isnan(pos[:, j, 0]))) for j in range(len(rc.BALLS))],
                            "cases": rows}) + "\n")
                    print(f"shot {s0} {condition_key(cond)} stride={stride} phase={phase} cases={len(rows)} "
                          f"reverse={sum(r['tier1'] == 'effect_first' for r in rows)}", flush=True)


def reverse_detail(pair: dict, times: np.ndarray, pos: np.ndarray, pos_truth: np.ndarray) -> dict:
    """Where the checker went wrong: the tracked vs the true ball positions at the kept frames in the window."""
    w0, w1 = pair["window"]
    sel = (times >= w0) & (times <= w1)
    worst = 0.0
    for spec in (pair["first"], pair["second"]):
        j = rc.BALLS.index(spec["ball"])
        for t, p in zip(times[sel], pos[sel, j]):
            ti = int(round(t))
            if np.isnan(p).any() or np.isnan(pos_truth[ti, j]).any():
                continue
            worst = max(worst, float(np.hypot(*(p - pos_truth[ti, j]))))
    return {"label": pair["label"], "true_gap_frames": pair["true_gap_frames"],
            "first_progress": [None if np.isnan(v) else round(float(v), 2) for v in rc.progress(pos[sel], pair["first"])],
            "second_progress": [None if np.isnan(v) else round(float(v), 2) for v in rc.progress(pos[sel], pair["second"])],
            "times": [round(float(t), 2) for t in times[sel]],
            "max_position_error_px": round(worst, 2)}


def summarise(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        s = out.setdefault(r["condition"], {k: r[k] for k in ("resolution", "scale", "crf", "exposure")} | {
            "cases": 0, "certified": 0, "reverse": 0, "not_certified": 0, "unmeasurable": 0,
            "tier2_only": 0, "tier2_reverse": 0, "collision_cases": 0, "collision_certified": 0,
            "frames": 0, "track_seconds": 0.0, "encode_seconds": 0.0, "found": [], "reverse_cases": []})
        s["frames"] += r["frames"]
        s["track_seconds"] += r["track_seconds"]
        s["encode_seconds"] += r["encode_seconds"]
        s["found"].append(r["ball_found_share"])
        for c in r["cases"]:
            s["cases"] += 1
            s["certified"] += c["tier1"] == "cause_first"
            s["reverse"] += c["tier1"] == "effect_first"
            s["not_certified"] += c["tier1"] == "not_certified"
            s["unmeasurable"] += c["tier1"] == "unmeasurable"
            s["tier2_only"] += c["tier1"] != "cause_first" and c["tier2"] == "cause_first"
            s["tier2_reverse"] += c["tier2"] == "effect_first"
            s["collision_cases"] += c["family"] == "collision"
            s["collision_certified"] += c["family"] == "collision" and c["tier1"] == "cause_first"
            if "detail" in c:
                s["reverse_cases"].append({"stride": r["stride"], "phase": r["phase"], "pair_id": c["pair_id"],
                                           "tier1": c["tier1"], "tier2": c["tier2"], **c["detail"]})
    for s in out.values():
        found = np.array(s.pop("found"))
        s["ball_found_share"] = [float(v) for v in found.mean(axis=0)] if len(found) else None
        s["coverage"] = s["certified"] / s["cases"] if s["cases"] else None
        s["ms_per_frame"] = 1000 * s["track_seconds"] / s["frames"] if s["frames"] else None
    return out


def report(args) -> None:
    rows = [json.loads(l) for l in (args.output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = summarise(rows)
    base = json.loads((args.carom / "input_check.json").read_text(encoding="utf-8"))["counts"]
    base_tot = {k: sum(c[k] for c in base.values()) for k in ("cases", "certified", "reverse", "unmeasurable", "tier2_reverse")}
    (args.output / "summary.json").write_text(json.dumps({"original_frames": base_tot, "conditions": summary},
                                                         indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["# 원본 화질이 나쁠 때 원본만 보는 판정은 안전한가 (당구 영상, 보간 없음)", "",
             "당구 영상의 정답(`trust-study/carom`)은 그대로 두고, 판정이 보는 남긴 프레임만 해상도 / 압축 / 노출을 바꿔 나쁘게 만들었습니다. "
             "판정 여유는 나빠진 영상의 픽셀로 2 px입니다. 사례 = 사건 쌍 x 간격(2 / 4 / 6) x 시작 위치.", "",
             f"기준(원본 프레임 그대로, 고정 실험의 입력 점검): 사례 {base_tot['cases']}개, 1단계 인증 {base_tot['certified']}개"
             f"({100 * base_tot['certified'] / base_tot['cases']:.1f}%), 반대 인증 {base_tot['reverse']}개.", "",
             "| 노출 | 해상도 | CRF | 사례 | 1단계 인증 | 인증 비율 | **반대 인증** | 판정 불가 | 2단계 반대 인증 | 공 검출률(흰 / 노랑 / 빨강) | 추적 ms/프레임 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for c in conditions():
        s = summary.get(condition_key(c))
        if s is None:
            continue
        found = " / ".join(f"{100 * v:.0f}%" for v in s["ball_found_share"])
        lines.append(f"| {'짧음' if c['exposure'] == 'short' else '긺'} | {c['resolution']} | {c['crf']} | {s['cases']} | {s['certified']} | "
                     f"{100 * s['coverage']:.1f}% | **{s['reverse']}** | {s['unmeasurable']} | {s['tier2_reverse']} | {found} | {s['ms_per_frame']:.0f} |")
    lines += ["", "## 반대 인증 사례", ""]
    any_rev = False
    for key, s in summary.items():
        for rc_ in s["reverse_cases"]:
            any_rev = True
            lines.append(f"- {key}, 간격 {rc_['stride']} 시작 {rc_['phase']}: {rc_['label']} (실제 간격 {rc_['true_gap_frames']:.2f}프레임), "
                         f"1단계 {rc_['tier1']} / 2단계 {rc_['tier2']}, 남긴 프레임 위치 오차 최대 {rc_['max_position_error_px']} px")
    if not any_rev:
        lines.append("- 없음")
    lines += ["", "## 해석 범위", "",
              "영상 한 편(당구), 추적기 하나입니다. 압축은 x264 한 가지 인코더 설정이고, 긴 노출은 프레임 평균으로 흉내 낸 것입니다(실제 카메라의 셔터 / 센서 처리와 다를 수 있음). "
              "보간 모델은 실행하지 않았습니다. 판정이 맞으면 원본 프레임을 바꾸지 않는 보간기의 출력도 맞다는 앞 실험의 결과에 기대고 있습니다."]
    (args.output / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for c in conditions():
        s = summary.get(condition_key(c))
        if s:
            print(f"{condition_key(c):22s} cases {s['cases']:5d} certified {s['certified']:5d} ({100 * s['coverage']:5.1f}%) "
                  f"reverse {s['reverse']} tier2_reverse {s['tier2_reverse']} unmeasurable {s['unmeasurable']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("run", "report"))
    ap.add_argument("--video", type=Path, default=ROOT / "trust-study" / "carom" / "source" / "carom_billiards.webm")
    ap.add_argument("--carom", type=Path, default=ROOT / "trust-study" / "carom")
    ap.add_argument("--output", type=Path, default=ROOT / "trust-study" / "quality")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--only", nargs="+", help="condition keys, e.g. '1080p crf18 short' (pipeline checks)")
    ap.add_argument("--shots", nargs="+", type=int)
    ap.add_argument("--strides", nargs="+", type=int)
    args = ap.parse_args()
    if args.stage == "report":
        report(args)
        return
    if args.work is None:
        ap.error("--work is required for run (keep it outside OneDrive)")
    freeze = args.output / "run_freeze.json"
    args.output.mkdir(parents=True, exist_ok=True)
    if not freeze.exists() and args.only is None:
        freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                      "source_hashes": {p: sha256_file(ROOT / p) for p in (
                                          "tools/run_carom_quality.py", "tools/run_real_carom.py", "src/trust_guard.py",
                                          "trust-study/carom/truth.json")}}, indent=1), encoding="utf-8")
    run(args)


if __name__ == "__main__":
    main()
