"""Model-family extension: do the findings hold for interpolators of other designs?

RIFE and IFRNet, used so far, both estimate optical flow between the two input frames.
Here a model of another design is run through the three real-footage checks:

  CAIN  channel attention, no optical flow (Choi et al., AAAI 2020). It only makes the
        middle frame, so 2x is applied repeatedly: kept-frame intervals of 2, 4 and 8.

(DAIN, depth-aware flow, Bao et al. CVPR 2019, is wired in as well, but its ncnn-vulkan
build crashes on the notebook used here, so it was not run; see trust-study/models/PROTOCOL.md.)

Version 2 (see the amendment in PROTOCOL.md): the first run was void because this executable
writes black frames for frame sizes that are not a multiple of 64. Frames are now padded for the
executable and cropped back, and a black output frame stops the run.

Nothing else changes. Each study's frozen run code is called as it is, with the new model
plugged in at run time (the frozen files are not edited), on the same kept frames, the same
events, the same input-only certification and the same output reading.

Stages: cradle | carom | external -> check -> report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import analyze_real_carom as carom_analysis  # noqa: E402
import analyze_real_cradle as cradle_analysis  # noqa: E402
import run_external_check as external  # noqa: E402
import run_real_carom as carom  # noqa: E402
import run_real_cradle as cradle  # noqa: E402
from run_neural_benchmark import run_process, sha256  # noqa: E402

SPECS = {
    "neural_cain": {"package": "cain/cain-ncnn-vulkan-20220728-windows", "executable": "cain-ncnn-vulkan.exe", "model": "cain"},
    "neural_dain": {"package": "dain/dain-ncnn-vulkan-20220728-windows", "executable": "dain-ncnn-vulkan.exe", "model": "best"},
}
NAMES = {"neural_cain": "CAIN", "neural_dain": "DAIN", "neural_rife_v46": "RIFE v4.6", "neural_ifrnet_gopro": "IFRNet GoPro"}
EARLIER = ("neural_rife_v46", "neural_ifrnet_gopro")
OUT = ROOT / "trust-study" / "models"


def power_of_two(stride: int) -> bool:
    return stride >= 2 and stride & (stride - 1) == 0


def _write_frames(frames: np.ndarray, folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for i, frame in enumerate(frames, 1):
        Image.fromarray(frame).save(folder / f"{i:08d}.png")


def _read_frames(paths: list[Path]) -> np.ndarray:
    return np.stack([np.array(Image.open(p).convert("RGB")) for p in paths])


PAD_MULTIPLE = 64      # cain-ncnn-vulkan 20220728 writes black frames in directory mode for other frame sizes
BLACK_MAX = 8          # a frame whose brightest value is below this is a failed (black) output


def pad_frames(frames: np.ndarray, multiple: int = PAD_MULTIPLE) -> np.ndarray:
    """Grow the bottom and right edges (repeating the edge pixels) to a multiple of `multiple`."""
    h, w = frames.shape[1:3]
    return np.pad(frames, ((0, 0), (0, -h % multiple), (0, -w % multiple), (0, 0)), mode="edge")


def cain_dense(inputs: np.ndarray, stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    """Repeated 2x: every pass puts one new frame between each neighbouring pair. Frames are
    padded to a multiple of 64 for the executable and cropped back; a black output frame stops the run."""
    if not power_of_two(stride):
        raise ValueError(f"CAIN only doubles: stride {stride} is not a power of two")
    spec = SPECS["neural_cain"]
    package = vendor / spec["package"]
    current = work / "cain_0"
    height, width = inputs.shape[1:3]
    _write_frames(pad_frames(inputs), current)
    seconds = 0.0
    for level in range(1, int(math.log2(stride)) + 1):
        out = work / f"cain_{level}"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        seconds += run_process([str(package / spec["executable"]), "-i", str(current), "-o", str(out),
                                "-m", str(package / spec["model"]), "-j", "1:2:2"], package)
        n_in = len(list(current.glob("*.png")))
        paths = sorted(out.glob("*.png"))
        if len(paths) != 2 * n_in:
            raise RuntimeError(f"CAIN pass {level}: {len(paths)} frames, expected {2 * n_in}")
        if sha256(paths[-1]) != sha256(paths[-2]):
            raise RuntimeError(f"CAIN pass {level}: the padding frame after the last input is not a copy of it")
        paths[-1].unlink()
        shutil.rmtree(current)
        current = out
    frames = _read_frames(sorted(current.glob("*.png")))[:, :height, :width]
    shutil.rmtree(current)
    if len(frames) != (len(inputs) - 1) * stride + 1:
        raise RuntimeError(f"CAIN: {len(frames)} frames, expected {(len(inputs) - 1) * stride + 1}")
    black = int(sum(f.max() < BLACK_MAX for f in frames))
    if black and min(int(f.max()) for f in inputs) >= 4 * BLACK_MAX:
        raise RuntimeError(f"CAIN wrote {black} black frames out of {len(frames)}: the executable failed, not a model output")
    return frames, seconds


def dain_dense(inputs: np.ndarray, stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    """Directory mode like RIFE: count x stride outputs give t = i / stride; keep (count - 1) x stride + 1."""
    spec = SPECS["neural_dain"]
    package = vendor / spec["package"]
    source, raw = work / "dain_in", work / "dain_out"
    _write_frames(inputs, source)
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True)
    count = len(inputs)
    seconds = run_process([str(package / spec["executable"]), "-i", str(source), "-o", str(raw), "-n", str(count * stride),
                           "-m", str(package / spec["model"]), "-j", "1:2:2"], package)
    paths = sorted(raw.glob("*.png"))
    if len(paths) != count * stride:
        raise RuntimeError(f"DAIN: {len(paths)} frames, expected {count * stride}")
    frames = _read_frames(paths[:(count - 1) * stride + 1])
    shutil.rmtree(source), shutil.rmtree(raw)
    return frames, seconds


def dense(method: str, inputs: np.ndarray, stride: int, work: Path, vendor: Path) -> tuple[np.ndarray, float]:
    if method == "neural_cain":
        return cain_dense(inputs, stride, work, vendor)
    if method == "neural_dain":
        return dain_dense(inputs, stride, work, vendor)
    return cradle.neural_dense(method, inputs, stride, work, vendor)


def strides_for(method: str, strides: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(s for s in strides if method != "neural_cain" or power_of_two(s))


# ---------------------------------------------------------------- stages (frozen run code, new model plugged in)

def _prepare(name: str, source: Path, files: tuple[str, ...]) -> Path:
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        if not (folder / f).exists():
            shutil.copy2(source / f, folder / f)
    return folder


def cradle_stage(args) -> None:
    folder = _prepare("cradle", ROOT / "trust-study" / "real", ("truth.json", "static_columns.npy"))
    cradle.NEURAL = (*EARLIER, *SPECS)
    cradle.neural_dense = dense
    video = ROOT / "trust-study" / "real" / "source" / "newtons_cradle_slo_mo.webm"
    for method in args.methods:                      # cradle strides are 2 / 4 / 8: every model can do all of them
        cradle.run(argparse.Namespace(video=video, output=folder, work=args.work, vendor=args.vendor.resolve(),
                                      methods=[method], all_phases=True))


def carom_stage(args) -> None:
    folder = _prepare("carom", ROOT / "trust-study" / "carom", ("truth.json",))
    carom.NEURAL = (*EARLIER, *SPECS)
    carom.neural_dense = dense
    all_strides = carom.STRIDES
    frozen_stretches = carom.stretches

    def stretches(pairs):                            # the dense stretch of each shot stays the one of the frozen run
        now, carom.STRIDES = carom.STRIDES, all_strides
        try:
            return frozen_stretches(pairs)
        finally:
            carom.STRIDES = now
    carom.stretches = stretches
    video = ROOT / "trust-study" / "carom" / "source" / "carom_billiards.webm"
    try:
        for method in args.methods:
            carom.STRIDES = strides_for(method, all_strides)
            carom.run(argparse.Namespace(video=video, output=folder, work=args.work, vendor=args.vendor.resolve(),
                                         methods=[method]))
    finally:
        carom.STRIDES, carom.stretches = all_strides, frozen_stretches


def external_stage(args) -> None:
    folder = _prepare("external", ROOT / "trust-study" / "external", ("truth.json",))
    external.neural_dense = dense
    frozen_methods, frozen_recordings = external.METHODS, external.recordings
    video = ROOT / "trust-study" / "external" / "source" / "replay_video.webm"
    try:
        for method in args.methods:
            allowed = strides_for(method, carom.STRIDES)
            external.METHODS = (method,)
            external.recordings = lambda frames, pairs, allowed=allowed: (
                r for r in frozen_recordings(frames, pairs) if r[0] in allowed)
            external.interp_stage(argparse.Namespace(video=video, output=folder, work=args.work, vendor=args.vendor.resolve()))
    finally:
        external.METHODS, external.recordings = frozen_methods, frozen_recordings


# ---------------------------------------------------------------- kept-frame tracking check

AGREE_PX = 3.0      # as tools/check_carom_tracking.py: a larger kept-frame disagreement = the output tracker lost the ball


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def kept_frame_agreement(out_pos: np.ndarray, pos_truth: np.ndarray, idx: np.ndarray, pair: dict) -> dict:
    """Largest distance between the output tracker and the truth at the kept frames inside the pair's
    window, over the pair's two balls; and how often the output tracker has no ball where the truth has one."""
    w0, w1 = pair["window"]
    worst, missing = 0.0, 0
    for ball in sorted({pair["first"]["ball"], pair["second"]["ball"]}):
        j = carom.BALLS.index(ball)
        for t in idx:
            if not w0 <= t <= w1:
                continue
            a, b = out_pos[t - idx[0], j], pos_truth[t, j]
            if np.isnan(b).any():
                continue
            if np.isnan(a).any():
                missing += 1
            else:
                worst = max(worst, float(np.hypot(*(a - b))))
    return {"kept_frame_max_disagreement_px": round(worst, 2), "kept_frames_ball_lost": missing,
            "reading": "consistent" if worst <= AGREE_PX and missing == 0 else "tracker_lost_ball"}


def tracking_check(args) -> None:
    """For every wrong-order output of a new model on the carom and external videos: rebuild the
    output and compare the tracked ball positions at the kept frames (which are the real frames)
    with the truth positions. A disagreement means the tracker lost the ball in the model's
    frames, so the wrong order is a measurement failure and not something the output shows."""
    out = []
    for name in ("carom", "external"):
        records = OUT / name / ("records.jsonl" if name == "carom" else "records_interp.jsonl")
        wrong = [r for r in _rows(records) if r["method"] in SPECS and r["output_correct"] is False]
        if not wrong:
            continue
        truth = json.loads((OUT / name / "truth.json").read_text(encoding="utf-8"))
        pairs = {p["pair_id"]: p for p in truth["pairs"]}
        groups: dict[tuple, list[dict]] = {}
        for r in wrong:
            groups.setdefault((r["method"], r["stride"], r["phase"], r.get("segment_start", 0)), []).append(r)
        if name == "carom":
            video = ROOT / "trust-study/carom/source/carom_billiards.webm"
            pos_truth = np.load(ROOT / "trust-study/carom/truth_positions.npy")
            stretch = {s0: (lo, hi) for s0, lo, hi in carom.stretches([p for p in truth["pairs"] if p["usable"]])}
            _, _, w, h = carom.CROP
        else:
            frames_all = external.read_segment(ROOT / "trust-study/external/source/replay_video.webm")
            pos_truth = np.load(ROOT / "trust-study/external/truth_positions.npy")
            _, _, w, h = external.CROP
            area = carom.polygon_mask(truth["table_polygon"], w, h)
        for (method, stride, phase, s0), cases in sorted(groups.items()):
            if name == "carom":
                lo, hi = stretch[s0]
                idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
                frames = carom.read_frames(video, idx[0], idx[-1])
                inputs = frames[idx - idx[0]]
                area = carom.polygon_mask(truth["table_polygons"][truth["cuts"].index(s0)], w, h)
            else:
                idx = np.arange(phase, len(frames_all), stride)
                inputs = frames_all[idx]
            out_pos = carom.track(dense(method, inputs, stride, args.work, args.vendor.resolve())[0], area)
            for r in cases:
                out.append({"dataset": name, "method": method, "stride": stride, "phase": phase, "segment_start": s0,
                            "pair_id": r["pair_id"], "family": r["family"], "label": r["label"], "tier1": r["tier1"]["order"],
                            **kept_frame_agreement(out_pos, pos_truth, idx, pairs[r["pair_id"]])})
            print(name, method, stride, phase, s0, len(cases), flush=True)
    (OUT / "tracking_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print({k: sum(o["reading"] == k for o in out) for k in ("consistent", "tracker_lost_ball")})


# ---------------------------------------------------------------- report


def external_stats(rows: list[dict]) -> dict:
    """The definitions of run_external_check.report_stage, plus the straight-line comparison."""
    meas = [r for r in rows if r["output_correct"] is not None]
    cert = [r for r in meas if r["tier1"]["order"] == "cause_first"]
    unc = [r for r in meas if r["tier1"]["order"] in ("not_certified", "unmeasurable")]
    lin = [r for r in unc if r["linear"]["order"] in ("cause_first", "effect_first")]
    return {"cases": len(rows), "measured": len(meas), "certified": len(cert),
            "certified_wrong": sum(not r["output_correct"] for r in cert),
            "uncertified": len(unc), "uncertified_wrong": sum(not r["output_correct"] for r in unc),
            "linear_cases": len(lin), "output_equals_linear": sum(r["output"]["order"] == r["linear"]["order"] for r in lin),
            "anchor": max((r["anchor_max_pixel_difference"] for r in rows), default=None)}


def _anchor(rows: list[dict]):
    return max((r["anchor_max_pixel_difference"] for r in rows), default=None)


def collect() -> dict:
    """Per dataset -> method -> stride -> the frozen analysis statistics (new models and, for the
    same strides, the two earlier models from their own frozen records)."""
    out = {"cradle": {}, "carom": {}, "external": {}}
    methods = (*EARLIER, *SPECS)
    # cradle: analyze_real_cradle.summarise, per stride
    rows = _rows(ROOT / "trust-study/real/records.jsonl") + _rows(OUT / "cradle/records.jsonl")
    keep, cradle_analysis.METHODS = cradle_analysis.METHODS, methods
    try:
        summary = cradle_analysis.summarise(rows)
    finally:
        cradle_analysis.METHODS = keep
    for m, per in summary.items():
        out["cradle"][m] = {s: {**per[s], "anchor": _anchor([r for r in rows if r["method"] == m and str(r["stride"]) == s])}
                            for s in ("2", "4", "8") if per[s]["cases"]}
    # carom: analyze_real_carom.summarise, family "all", per stride
    rows = _rows(ROOT / "trust-study/carom/records.jsonl") + _rows(OUT / "carom/records.jsonl")
    keep, carom_analysis.METHODS = carom_analysis.METHODS, methods
    try:
        summary = carom_analysis.summarise(rows)
    finally:
        carom_analysis.METHODS = keep
    for m, per in summary.items():
        out["carom"][m] = {s: {**per["all"][s], "collision": per["collision"][s],
                               "anchor": _anchor([r for r in rows if r["method"] == m and str(r["stride"]) == s])}
                           for s in ("2", "4", "6") if per["all"][s]["cases"]}
    # external
    rows = _rows(ROOT / "trust-study/external/records_interp.jsonl") + _rows(OUT / "external/records_interp.jsonl")
    for m in methods:
        mine = [r for r in rows if r["method"] == m]
        per = {str(s): external_stats([r for r in mine if r["stride"] == s]) for s in (2, 4, 6)}
        if mine:
            out["external"][m] = {s: v for s, v in per.items() if v["cases"]}
    return out


def verdict(stats: dict, checks: list[dict]) -> dict:
    """M1 per new model: certified cases whose output showed the wrong order, over every dataset and
    stride run. Carom / external cases that the kept-frame tracking check marks as a lost ball are
    measurement failures and do not count (the raw count is reported as well). A wrong carom /
    external case that was not checked keeps M1 from passing."""
    out = {}
    for m in SPECS:
        cert = wrong = cradle_wrong = 0
        anchors = []
        for name, data in stats.items():
            for s in data.get(m, {}).values():
                cert += s["certified"]
                wrong += s["certified_wrong"]
                cradle_wrong += s["certified_wrong"] if name == "cradle" else 0
                anchors.append(s["anchor"])
        if not anchors:
            continue
        mine = [c for c in checks if c["method"] == m and c["tier1"] == "cause_first"]
        lost = sum(c["reading"] == "tracker_lost_ball" for c in mine)
        unchecked = wrong - cradle_wrong - len(mine)
        out[m] = {"certified": cert, "certified_wrong_raw": wrong, "certified_wrong_tracker_lost_ball": lost,
                  "certified_wrong_genuine": wrong - lost, "certified_wrong_not_checked": unchecked,
                  "max_anchor_pixel_difference": max(a for a in anchors if a is not None),
                  "M1_pass": wrong - lost == 0 and unchecked == 0}
    return out


def report(args) -> None:
    stats = collect()
    check_path = OUT / "tracking_check.json"
    checks = json.loads(check_path.read_text(encoding="utf-8")) if check_path.exists() else []
    v = verdict(stats, checks)
    genuine: dict[str, dict] = {}
    for c in checks:
        if c["reading"] == "consistent" and c["tier1"] != "cause_first":
            g = genuine.setdefault(f"{c['dataset']} {c['method']}", {"cases": 0, "pairs": set(), "collision": 0})
            g["cases"] += 1
            g["pairs"].add(c["pair_id"])
            g["collision"] += c["family"] == "collision"
    genuine = {k: {"cases": g["cases"], "pairs": len(g["pairs"]), "collision": g["collision"]} for k, g in genuine.items()}
    (OUT / "summary.json").write_text(json.dumps({"verdict": v, "uncertified_wrong_after_tracking_check": genuine, "stats": stats},
                                                 indent=1, ensure_ascii=False), encoding="utf-8")
    titles = {"cradle": "뉴턴의 요람 슬로모션", "carom": "3쿠션 당구 30 fps", "external": "외부 영상(다른 당구장 리플레이)"}
    lines = ["# 다른 계열 보간 모델로의 확장", "",
             "RIFE와 IFRNet(광학 흐름 방식) 외에 CAIN(흐름을 쓰지 않음, 2배씩 반복)을 같은 남긴 프레임, 같은 사건, 같은 판정으로 실행했습니다. "
             "RIFE / IFRNet 줄은 앞 실험의 고정 기록에서 같은 간격만 다시 센 것입니다.", "",
             "## 사전 판정 M1: 1단계 인증 사례에서 출력 순서 오답 0", ""]
    for m, s in v.items():
        lines.append(f"- {NAMES[m]}: 인증 {s['certified']}개 중 오답 {s['certified_wrong_raw']}개"
                     f"(추적기가 공을 놓친 측정 오류 {s['certified_wrong_tracker_lost_ball']}개, 진짜 오답 {s['certified_wrong_genuine']}개, "
                     f"점검 안 됨 {s['certified_wrong_not_checked']}개) → {'통과' if s['M1_pass'] else '실패'}. "
                     f"원본 프레임 보존(최대 픽셀 차) {s['max_anchor_pixel_difference']}")
    if genuine:
        lines += ["", "미인증 사례의 오답 중 추적 점검을 통과한 것(순서가 실제로 뒤집혀 보인 출력):", ""]
        lines += [f"- {k}: {g['cases']}개(사건 쌍 {g['pairs']}개, 그중 충돌 쌍 사례 {g['collision']}개)" for k, g in genuine.items()]
    for key, data in stats.items():
        lines += ["", f"## {titles[key]}", "",
                  "| 간격 | 방법 | 사례 / 측정 | 1단계 인증 | 인증 중 오답 | 미인증 | 미인증 중 오답 | 출력 = 직선 추정 | 원본 프레임 보존 |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        strides = sorted({s for per in data.values() for s in per}, key=int)
        for s in strides:
            for m in (*EARLIER, *SPECS):
                st = data.get(m, {}).get(s)
                if st is None:
                    continue
                lin = "NA" if not st["linear_cases"] else f"{st['output_equals_linear']} / {st['linear_cases']} ({100 * st['output_equals_linear'] / st['linear_cases']:.0f}%)"
                lines.append(f"| {s} | {NAMES[m]} | {st['cases']} / {st['measured']} | {st['certified']} | **{st['certified_wrong']}** | "
                             f"{st['uncertified']} | {st['uncertified_wrong']} | {lin} | {st['anchor']} |")
    lines += ["", "## 해석 범위", "",
              "CAIN은 2배씩만 늘릴 수 있어 2 / 4 / 8프레임 간격만 시험했습니다(당구와 외부 영상의 6프레임 간격은 없음). "
              "nihui의 ncnn-Vulkan 배포판이며 원 저자의 구현과 같은 환경이 아닙니다. 사례는 서로 독립이 아닙니다. "
              "'사례 / 측정'에서 측정 수가 적은 줄은 출력에서 공을 읽을 수 없었던 경우가 많다는 뜻입니다."]
    (OUT / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(v, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("cradle", "carom", "external", "check", "report"))
    ap.add_argument("--methods", nargs="+", default=["neural_cain"], choices=list(SPECS))
    ap.add_argument("--work", type=Path)
    ap.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        report(args)
        return
    if args.work is None:
        ap.error("--work is required (keep it outside OneDrive)")
    if args.stage == "check":
        tracking_check(args)
        return
    freeze = OUT / f"run_freeze_{args.stage}.json"
    if not freeze.exists():
        freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": {
            p: cradle.sha256_file(ROOT / p) for p in ("tools/run_model_extension.py", "tools/run_real_cradle.py",
                                                       "tools/run_real_carom.py", "tools/run_external_check.py",
                                                       "src/trust_guard.py")}}, indent=1), encoding="utf-8")
    {"cradle": cradle_stage, "carom": carom_stage, "external": external_stage}[args.stage](args)


if __name__ == "__main__":
    main()
