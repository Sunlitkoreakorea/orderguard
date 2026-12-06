"""Learned ball verifier: can a small classifier stop the tracking errors that broke the
input-only check on poorer video? (carom clip, no interpolation)

The frozen tracker (run_real_carom.py) finds ball-shaped blobs of each colour. Here every
such blob gets a probability of being the real ball from a gradient-boosting classifier;
blobs below a threshold are dropped, so an unsure frame becomes "not found" (safe) instead
of a wrong position (dangerous). Labels come for free from the clean 1080p truth: a blob
within 6 px of the true ball is a ball, one 20 px or more away is not.

Leave-one-shot-out: the four camera shots take turns as the test shot; the classifier for a
test shot never saw any frame of it. The test repeats the source-quality study
(run_carom_quality.py: same frames, exposure, encoding, scaled tracker sizes, 2 px margin)
plus the original frames, and certifies every pair from the kept frames alone.

Stages: features -> train -> run -> report.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import pickle
import sys
import time
import warnings

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import run_carom_quality as cq  # noqa: E402
import run_real_carom as rc  # noqa: E402
from run_real_cradle import sha256_file  # noqa: E402

POS_PX, NEG_PX = 6.0, 20.0          # label radii around the true ball (original-crop pixels)
TAUS = (0.9, 0.5)                    # primary and secondary acceptance thresholds
TRAIN_PHASE = 0                      # training recordings: phase 0 of every stride
FEATURES = ("log_area", "fill", "aspect", "share", "cloth_share", "other_ball_share",
            "hue_cos", "hue_sin", "sat", "val", "val_std", "ring_val", "ring_sat",
            "edge_dist", "n_same_colour", "is_white", "is_yellow", "is_red",
            "scale", "long_exposure", "crf")
ORIGINAL = {"resolution": "original", "scale": 1.0, "crf": 0, "exposure": "short"}


def all_conditions() -> list[dict]:
    return [ORIGINAL] + cq.conditions()


def key_of(cond: dict) -> str:
    return "original frames" if cond["resolution"] == "original" else cq.condition_key(cond)


# ---------------------------------------------------------------- candidates and features

def polygon_inside_distance(polygon: list, w: int, h: int) -> np.ndarray:
    """Distance (px) of every pixel to the outside of the table polygon (0 outside)."""
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in polygon], fill=1)
    return ndimage.distance_transform_edt(np.array(img, bool))


def candidates_with_features(frame: np.ndarray, masks: dict, colour: str, edge: np.ndarray,
                             cond: dict, scale: float) -> list[tuple[float, float, list[float]]]:
    """The frozen tracker's candidate rules (size, shape, cloth band) with a feature vector
    for every blob that passes them. Uses the module sizes as set by cq.tracker_scale."""
    others = np.logical_or.reduce([masks[o] for o in rc.BALLS if o != colour])
    lab, _ = ndimage.label(masks[colour])
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        comp = lab[sl] == k
        a = int(comp.sum())
        if not rc.MIN_AREA <= a <= rc.MAX_AREA:
            continue
        hh, ww = comp.shape
        aspect = max(hh, ww) / max(1, min(hh, ww))
        fill = a / (hh * ww)
        if aspect > rc.MAX_ASPECT or fill < rc.MIN_FILL:
            continue
        inner, outer = rc.RING
        y0, y1 = max(0, sl[0].start - outer), min(lab.shape[0], sl[0].stop + outer)
        x0, x1 = max(0, sl[1].start - outer), min(lab.shape[1], sl[1].stop + outer)
        cw = lab[y0:y1, x0:x1] == k
        ring = ndimage.binary_dilation(cw, iterations=outer) & ~ndimage.binary_dilation(cw, iterations=inner)
        if not ring.any():
            continue
        rh, rs, rv = rc.hsv(frame[y0:y1, x0:x1][ring])
        cloth = (rh > 195) & (rh < 235) & (rs > 0.4) & (rv > 0.25)
        oth = others[y0:y1, x0:x1][ring]
        share = float(np.mean(cloth | oth))
        round_ = fill >= rc.ROUND_FILL and aspect <= rc.ROUND_ASPECT and a >= rc.ROUND_AREA
        if share < (rc.ROUND_CLOTH_SHARE if round_ else rc.MIN_CLOTH_SHARE):
            continue
        ys, xs = np.nonzero(comp)
        cx, cy = float(xs.mean() + sl[1].start), float(ys.mean() + sl[0].start)
        bh, bs, bv = rc.hsv(frame[sl][comp])
        ang = np.deg2rad(bh)
        feats = [math.log(a / rc.TYPICAL_AREA), fill, aspect, share, float(cloth.mean()), float(oth.mean()),
                 float(np.cos(ang).mean()), float(np.sin(ang).mean()), float(bs.mean()), float(bv.mean()), float(bv.std()),
                 float(rv.mean()), float(rs.mean()),
                 float(edge[min(int(round(cy)), edge.shape[0] - 1), min(int(round(cx)), edge.shape[1] - 1)]) / scale,
                 0.0, float(colour == "white"), float(colour == "yellow"), float(colour == "red"),
                 scale, float(cond["exposure"] == "long"), cond["crf"] / 38.0]
        out.append((cx, cy, feats))
    for c in out:
        c[2][FEATURES.index("n_same_colour")] = float(len(out))
    return out


def frame_candidates(frame, area, edge, cond, scale) -> dict[str, list]:
    masks = rc.ball_masks(frame, area)
    return {b: candidates_with_features(frame, masks, b, edge, cond, scale) for b in rc.BALLS}


def track_with_probs(per_frame: list[dict], probs: list[dict], tau: float, step: float) -> np.ndarray:
    """The frozen tracker's continuity rule (reach = MAX_JUMP x step x (frames since last found)),
    but only blobs with verifier probability >= tau count, and the most probable one wins
    (nearer breaks ties). Positions in working-image pixels."""
    pos = np.full((len(per_frame), len(rc.BALLS), 2), np.nan)
    prev, age = [None] * len(rc.BALLS), [0] * len(rc.BALLS)
    for i, (cands, ps) in enumerate(zip(per_frame, probs)):
        for j, b in enumerate(rc.BALLS):
            reach = rc.MAX_JUMP * step * (age[j] + 1)
            best = None
            for (x, y, _), p in zip(cands[b], ps[b]):
                if p < tau:
                    continue
                d = 0.0 if prev[j] is None else math.hypot(x - prev[j][0], y - prev[j][1])
                if prev[j] is not None and d > reach:
                    continue
                if best is None or (p, -d) > (best[0], -best[1]):
                    best = (p, d, x, y)
            if best is None:
                age[j] += 1
                continue
            pos[i, j], prev[j], age[j] = (best[2], best[3]), (best[2], best[3]), 0
    return pos


def predict(model, per_frame: list[dict]) -> list[dict]:
    rows = [(i, b, c[2]) for i, cands in enumerate(per_frame) for b in rc.BALLS for c in cands[b]]
    out = [{b: [] for b in rc.BALLS} for _ in per_frame]
    if not rows:
        return out
    p = model.predict_proba(np.array([r[2] for r in rows]))[:, 1]
    for (i, b, _), v in zip(rows, p):
        out[i][b].append(float(v))
    return out


# ---------------------------------------------------------------- recordings

class Recordings:
    """Kept frames of one recording, exactly as run_carom_quality made them (or untouched for
    the original-frames condition), for one camera shot at a time."""

    def __init__(self, video: Path, truth: dict, work: Path):
        self.video, self.truth, self.work, self.cuts = video, truth, work, truth["cuts"]
        self.stretch = {s0: (lo, hi) for s0, lo, hi in rc.stretches([p for p in truth["pairs"] if p["usable"]])}
        self.s0, self.frames = None, None

    def load(self, s0: int):
        if self.s0 != s0:
            lo, hi = self.stretch[s0]
            s1 = self.cuts[self.cuts.index(s0) + 1]
            self.frames = rc.read_frames(self.video, lo, min(hi + max(rc.STRIDES), s1 - 1))
            self.s0 = s0

    def get(self, cond: dict, s0: int, stride: int, phase: int):
        self.load(s0)
        lo, hi = self.stretch[s0]
        s1 = self.cuts[self.cuts.index(s0) + 1]
        idx = np.arange(lo + (phase - lo) % stride, hi + 1, stride)
        if cond["resolution"] == "original":
            kept, times, size = self.frames[idx - lo], idx.astype(float), (cq.CROP_W, cq.CROP_H)
        else:
            size = cq.scaled_size(cond["scale"])
            ex, times = cq.exposed(self.frames, lo, idx, stride, cond["exposure"], s1)
            kept = cq.degrade(ex, size, cond["crf"], rc.FPS / stride, self.work)
        sx, sy = size[0] / cq.CROP_W, size[1] / cq.CROP_H
        polygon = cq.to_working(np.asarray(self.truth["table_polygons"][self.cuts.index(s0)]), sx, sy).tolist()
        area = rc.polygon_mask(polygon, *size, grow=max(2, int(round(6 * (sx + sy) / 2))))
        edge = polygon_inside_distance(polygon, *size)
        return {"kept": kept, "times": times, "sx": sx, "sy": sy, "area": area, "edge": edge,
                "lo": lo, "seg_end": s1, "idx": idx}


def expected_positions(pos_truth: np.ndarray, times: np.ndarray, rec: dict, stride: int, exposure: str) -> np.ndarray:
    """True ball positions a kept frame should show: the frame itself (short exposure) or the
    mean over the averaged frames (long exposure). (n, 3, 2), NaN where the truth is missing."""
    out = np.full((len(times), len(rc.BALLS), 2), np.nan)
    before = (stride - 1) // 2
    for i, (t, k) in enumerate(zip(times, rec["idx"])):
        if exposure == "short":
            out[i] = pos_truth[int(k)]
        else:
            span = np.arange(k - before, min(k - before + stride, rec["seg_end"]))
            span = span[span >= rec["lo"]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN column -> NaN
                out[i] = np.nanmean(pos_truth[span], axis=0)
    return out


# ---------------------------------------------------------------- stages

def features_stage(args, truth, pos_truth) -> None:
    recs = Recordings(args.video, truth, args.work)
    args.work.mkdir(parents=True, exist_ok=True)
    for s0 in recs.stretch:
        path = args.work / f"features_{s0}.npz"
        if path.exists():
            continue
        X, y, meta = [], [], []
        for cond in all_conditions():
            for stride in rc.STRIDES:
                rec = recs.get(cond, s0, stride, TRAIN_PHASE)
                expect = expected_positions(pos_truth, rec["times"], rec, stride, cond["exposure"])
                with cq.tracker_scale(rec["sx"], rec["sy"]):
                    for i, f in enumerate(rec["kept"]):
                        cands = frame_candidates(f, rec["area"], rec["edge"], cond, (rec["sx"] + rec["sy"]) / 2)
                        for j, b in enumerate(rc.BALLS):
                            for cx, cy, feats in cands[b]:
                                p = cq.to_original(np.array([cx, cy]), rec["sx"], rec["sy"])
                                if np.isnan(expect[i, j]).any():
                                    continue
                                d = float(np.hypot(*(p - expect[i, j])))
                                if d <= POS_PX or d >= NEG_PX:
                                    X.append(feats)
                                    y.append(int(d <= POS_PX))
                                    meta.append((cond["scale"], cond["crf"], cond["exposure"] == "long", stride, i, j))
            print(f"features shot {s0} {key_of(cond)}: {len(y)} labelled blobs so far", flush=True)
        np.savez_compressed(path, X=np.array(X, np.float32), y=np.array(y, np.int8), meta=np.array(meta, np.float32))


def train_stage(args, truth) -> None:
    shots = sorted({int(p.stem.split("_")[1]) for p in args.work.glob("features_*.npz")})
    data = {s: np.load(args.work / f"features_{s}.npz") for s in shots}
    info = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for held in shots:
        X = np.concatenate([data[s]["X"] for s in shots if s != held])
        y = np.concatenate([data[s]["y"] for s in shots if s != held])
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                               l2_regularization=1.0, class_weight="balanced", random_state=0)
        model.fit(X, y)
        with (args.output / f"model_heldout_{held}.pkl").open("wb") as f:
            pickle.dump(model, f)
        p_tr = model.predict_proba(X)[:, 1]
        Xt, yt = data[held]["X"], data[held]["y"]
        p_te = model.predict_proba(Xt)[:, 1]
        info[str(held)] = {
            "train_blobs": int(len(y)), "train_balls": int(y.sum()), "train_auc": float(roc_auc_score(y, p_tr)),
            "test_blobs": int(len(yt)), "test_balls": int(yt.sum()), "test_auc": float(roc_auc_score(yt, p_te)),
            **{f"tau{t}": {"test_non_ball_accepted": int(((p_te >= t) & (yt == 0)).sum()),
                           "test_non_ball": int((yt == 0).sum()),
                           "test_ball_rejected": int(((p_te < t) & (yt == 1)).sum()),
                           "test_ball": int((yt == 1).sum())} for t in TAUS}}
        print(held, info[str(held)], flush=True)
    (args.output / "training.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def run_stage(args, truth, pos_truth) -> None:
    pairs = [p for p in truth["pairs"] if p["usable"]]
    recs = Recordings(args.video, truth, args.work)
    out_path = args.output / "records.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["condition"], r["segment_start"], r["stride"], r["phase"]))
    for s0 in sorted(recs.stretch):
        if args.shots and s0 not in args.shots:
            continue
        with (args.output / f"model_heldout_{s0}.pkl").open("rb") as f:
            model = pickle.load(f)
        seg_pairs = [p for p in pairs if p["segment"][0] == s0]
        for cond in all_conditions():
            if args.only and key_of(cond) not in args.only:
                continue
            for stride in rc.STRIDES:
                if args.strides and stride not in args.strides:
                    continue
                for phase in range(stride):
                    if (key_of(cond), s0, stride, phase) in done:
                        continue
                    started = time.perf_counter()
                    rec = recs.get(cond, s0, stride, phase)
                    times = rec["times"]
                    scale = (rec["sx"] + rec["sy"]) / 2
                    with cq.tracker_scale(rec["sx"], rec["sy"]):
                        per_frame = [frame_candidates(f, rec["area"], rec["edge"], cond, scale) for f in rec["kept"]]
                        probs = predict(model, per_frame)
                        results = {}
                        for tau in TAUS:
                            pos = cq.to_original(track_with_probs(per_frame, probs, tau, stride), rec["sx"], rec["sy"])
                            rows = []
                            for p in seg_pairs:
                                w0, w1 = p["window"]
                                if not (times[0] <= w0 and times[-1] >= w1):
                                    continue
                                r = rc.evaluate(p, times, pos, times, pos)
                                rows.append({"pair_id": p["pair_id"], "family": p["family"], "tier1": r["tier1"]["order"],
                                             "tier2": r["tier2"]["order"], "measured": r["input_frames_measured"],
                                             "in_window": r["input_frames_in_window"]})
                            results[str(tau)] = {"cases": rows,
                                                 "found": [float(np.mean(~np.isnan(pos[:, j, 0]))) for j in range(len(rc.BALLS))]}
                    with out_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"condition": key_of(cond), **cond, "segment_start": s0, "stride": stride,
                                                 "phase": phase, "frames": len(times),
                                                 "seconds": time.perf_counter() - started, "taus": results}) + "\n")
                    rev = {t: sum(c["tier1"] == "effect_first" for c in v["cases"]) for t, v in results.items()}
                    print(f"shot {s0} {key_of(cond)} stride={stride} phase={phase} reverse={rev}", flush=True)


def tally(cases: list[dict], no_gap: bool = False) -> dict:
    keep = [c for c in cases if not no_gap or c["measured"] == c["in_window"]]
    return {"cases": len(cases),
            "certified": sum(c["tier1"] == "cause_first" for c in keep),
            "reverse": sum(c["tier1"] == "effect_first" for c in keep)}


def report_stage(args, truth) -> None:
    rows = [json.loads(l) for l in (args.output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    frozen = [json.loads(l) for l in (ROOT / "trust-study/quality/records.jsonl").read_text(encoding="utf-8").splitlines()]
    base = json.loads((ROOT / "trust-study/carom/input_check.json").read_text(encoding="utf-8"))["counts"]
    training = json.loads((args.output / "training.json").read_text(encoding="utf-8"))
    summary = {}
    for cond in all_conditions():
        k = key_of(cond)
        mine = [r for r in rows if r["condition"] == k]
        if not mine:
            continue
        s = {}
        for tau in TAUS:
            cases = [c for r in mine for c in r["taus"][str(tau)]["cases"]]
            s[f"verifier_tau{tau}"] = tally(cases)
            s[f"verifier_tau{tau}_no_gap"] = tally(cases, no_gap=True)
        if k == "original frames":
            s["frozen"] = {"cases": sum(c["cases"] for c in base.values()), "certified": sum(c["certified"] for c in base.values()),
                           "reverse": sum(c["reverse"] for c in base.values())}
        else:
            fc = [c for r in frozen if r["condition"] == k for c in r["cases"]]
            s["frozen"] = {"cases": len(fc), "certified": sum(c["tier1"] == "cause_first" for c in fc),
                           "reverse": sum(c["tier1"] == "effect_first" for c in fc)}
        summary[k] = s

    def total(part, exposure=None, skip_original=True):
        ks = [key_of(c) for c in all_conditions() if (not skip_original or c["resolution"] != "original")
              and (exposure is None or c["exposure"] == exposure) and key_of(c) in summary]
        return {f: sum(summary[k][part][f] for k in ks) for f in ("cases", "certified", "reverse")}

    p = f"verifier_tau{TAUS[0]}"
    s1 = total(p)["reverse"] == 0
    short_ratio = total(p, "short")["certified"] / max(1, total("frozen", "short")["certified"])
    verdict = {"S1_zero_reverse_all_24": s1, "S1_reverse_total": total(p)["reverse"],
               "S2_short_coverage_ratio": short_ratio, "S2_pass": short_ratio >= 0.8,
               "original_frames_reverse": summary.get("original frames", {}).get(p, {}).get("reverse")}
    (args.output / "summary.json").write_text(json.dumps({"verdict": verdict, "conditions": summary,
                                                          "training": training}, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["# 학습 기반 공 판별기: 화질이 나쁜 원본에서 판별을 지킬 수 있나", "",
             "촬영 구간 4개를 번갈아 시험 구간으로 두고(시험 구간은 학습에 쓰지 않음), 화질 실험 24조건과 원래 프레임에서 원본만 보는 판별을 다시 했습니다. "
             "고정 추적기 결과는 `trust-study/quality`(원래 프레임은 `trust-study/carom/input_check.json`)입니다.", "",
             "## 사전 판정", "",
             f"- S1 (안전): 판별기(기준 {TAUS[0]}) 24조건 반대 인증 합계 = {verdict['S1_reverse_total']} → {'통과' if s1 else '실패'}",
             f"- S2 (쓸모): 짧은 노출 12조건 인증 수가 고정 추적기의 {100 * short_ratio:.1f}% → {'통과' if verdict['S2_pass'] else '실패'} (기준 80%)",
             f"- 원래 프레임에서 반대 인증: {verdict['original_frames_reverse']}", "",
             "## 조건별 (사례 5100개씩)", "",
             "| 조건 | 고정 추적기 인증 / 반대 | 판별기 0.9 인증 / 반대 | 판별기 0.9 + 빈 프레임 없음 | 판별기 0.5 인증 / 반대 |",
             "|---|---|---|---|---|"]
    for k, s in summary.items():
        f, a, b, c = s["frozen"], s[f"verifier_tau{TAUS[0]}"], s[f"verifier_tau{TAUS[0]}_no_gap"], s[f"verifier_tau{TAUS[1]}"]
        lines.append(f"| {k} | {f['certified']} / **{f['reverse']}** | {a['certified']} / **{a['reverse']}** | "
                     f"{b['certified']} / **{b['reverse']}** | {c['certified']} / **{c['reverse']}** |")
    lines += ["", "## 판별기 학습 (구간별, 후보 덩어리 단위)", "",
              "| 시험 구간 | 학습 덩어리(공) | 학습 AUC | 시험 덩어리(공) | 시험 AUC | 0.9에서 공 아닌 것을 받아들인 수 | 0.9에서 놓친 공 |",
              "|---|---|---:|---|---:|---:|---:|"]
    for held, t in training.items():
        q = t[f"tau{TAUS[0]}"]
        lines.append(f"| {held} | {t['train_blobs']} ({t['train_balls']}) | {t['train_auc']:.4f} | {t['test_blobs']} ({t['test_balls']}) | "
                     f"{t['test_auc']:.4f} | {q['test_non_ball_accepted']} / {q['test_non_ball']} | {q['test_ball_rejected']} / {q['test_ball']} |")
    lines += ["", "## 해석 범위", "",
              "영상 한 편 안에서 촬영 구간만 나눠 시험했습니다. 같은 경기장, 같은 공, 같은 카메라라 다른 영상으로의 일반화는 확인하지 않았습니다. "
              "학습 라벨은 1080p 정답 추적에서 자동으로 얻었으므로 정답 추적의 오류가 라벨에 섞일 수 있습니다."]
    (args.output / "결과.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("features", "train", "run", "report"))
    ap.add_argument("--video", type=Path, default=ROOT / "trust-study" / "carom" / "source" / "carom_billiards.webm")
    ap.add_argument("--output", type=Path, default=ROOT / "trust-study" / "verifier")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--shots", nargs="+", type=int)
    ap.add_argument("--strides", nargs="+", type=int)
    args = ap.parse_args()
    truth = json.loads((ROOT / "trust-study/carom/truth.json").read_text(encoding="utf-8"))
    pos_truth = np.load(ROOT / "trust-study/carom/truth_positions.npy")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("features", "train", "run") and args.work is None:
        ap.error("--work is required (keep it outside OneDrive)")
    if args.stage == "features":
        features_stage(args, truth, pos_truth)
    elif args.stage == "train":
        train_stage(args, truth)
    elif args.stage == "run":
        freeze = args.output / "run_freeze.json"
        if not freeze.exists() and not args.only:
            freeze.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                          "source_hashes": {p: sha256_file(ROOT / p) for p in (
                                              "tools/run_verifier_study.py", "tools/run_carom_quality.py",
                                              "tools/run_real_carom.py", "src/trust_guard.py")}}, indent=1), encoding="utf-8")
        run_stage(args, truth, pos_truth)
    else:
        report_stage(args, truth)


if __name__ == "__main__":
    main()
