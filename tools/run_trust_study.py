"""When can the event order in an interpolated clip be trusted? Run one split.

Scenes are random draws from fixed distributions (seeded). Each scene is rendered
at 240 fps, subsampled to 120 / 60 / 30 fps inputs, and reconstructed back to
240 fps by RIFE v4.6, IFRNet GoPro and two simple baselines. The input-side
checks in src/trust_guard.py are compared with the order shown in each output.
Interpolated frames are measured in memory and deleted; only records are kept.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from guarded_detector import evaluate_frames  # noqa: E402
from run_neural_benchmark import MODELS, run_process, sha256  # noqa: E402
from trust_guard import (certify_order, measure_center, point_crossing,  # noqa: E402
                         progress_from_center, smooth_motion_order)

WIDTH, HEIGHT, FPS, DURATION = 640, 360, 240, 0.4
FRAMES = round(DURATION * FPS) + 1
STRIDES = (2, 4, 8)
NEURAL = ("neural_rife_v46", "neural_ifrnet_gopro")
BASELINES = ("baseline_nearest", "baseline_blend")
FAMILIES = ("constant_velocity", "smooth_acceleration", "abrupt_velocity_change", "stress_strong_change")
LANE_Y = {"red": 130, "blue": 230}
LANE_X = (40, 600)
COLORS = {"red": (232, 75, 75), "blue": (59, 133, 230)}
BACKGROUND, LANE_FILL, LINE = (7, 11, 20), (11, 18, 31), (238, 242, 248)
SUPERSAMPLE = 4
SPLITS = {"dev": range(1000, 1060), "holdout": range(5000, 5120)}
# The development run used the first three families. The stress family was added
# after it showed that order errors were rare (see trust-study/PROTOCOL.md).
SPLIT_FAMILIES = {"dev": FAMILIES[:3], "holdout": FAMILIES}


@dataclass(frozen=True)
class Motion:
    crossing: float
    v1: float          # px/s before the change (or at the crossing)
    v2: float          # px/s after the change (abrupt family only)
    change_time: float  # abrupt family only
    acceleration: float  # px/s^2, smooth family only


def progress_at(t: float, family: str, m: Motion) -> float:
    """Signed pixels past the line, zero exactly at the crossing time."""
    u = t - m.crossing
    if family == "constant_velocity":
        return m.v1 * u
    if family == "smooth_acceleration":
        return m.v1 * u + .5 * m.acceleration * u * u
    s = m.change_time - m.crossing  # abrupt and stress families
    if s >= 0:
        return m.v1 * u if u <= s else m.v1 * s + m.v2 * (u - s)
    return m.v2 * u if u >= s else m.v2 * s + m.v1 * (u - s)


def draw_motion(rng: np.random.Generator, family: str, crossing: float) -> Motion:
    log_uniform = lambda lo, hi: float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    v1 = log_uniform(250, 750)
    v2, change, accel = v1, crossing, 0.0
    if family == "smooth_acceleration":
        accel = float(rng.choice((-1, 1)) * rng.uniform(.3, 1.0) * min(1500, (v1 - 150) / .25))
    elif family == "abrupt_velocity_change":
        v2 = log_uniform(250, 750)
        change = crossing + float(rng.uniform(-.040, .040))
    elif family == "stress_strong_change":
        # Stress test: a 3-6x speed change close to the line (braking / contact).
        slow = log_uniform(100, 250)
        fast = slow * log_uniform(3, 6)
        v1, v2 = (slow, fast) if rng.random() < .5 else (fast, slow)
        change = crossing + float(rng.uniform(-.020, .020))
    return Motion(crossing, v1, v2, change, accel)


def sample_scene(seed: int, family: str) -> dict:
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        direction = int(rng.choice((-1, 1)))
        radius = int(rng.integers(14, 21))
        finish_x = int(rng.integers(260, 381))
        gap = float(rng.choice((-1, 1)) * math.exp(rng.uniform(math.log(.002), math.log(.080))))
        t_red = float(rng.uniform(.16, .24))
        motions = {"red": draw_motion(rng, family, t_red),
                   "blue": draw_motion(rng, family, t_red + gap)}
        scene = {"seed": seed, "family": family, "direction": direction, "radius": radius,
                 "finish_x": finish_x, "true_gap_ms": gap * 1000,
                 "motions": {c: asdict(m) for c, m in motions.items()}}
        if all(_inside(scene, c) for c in ("red", "blue")):
            return scene
    raise RuntimeError(f"no valid scene for seed {seed}")


def center_x(scene: dict, color: str, t: float) -> float:
    m = Motion(**scene["motions"][color])
    d, r = scene["direction"], scene["radius"]
    return scene["finish_x"] - d * r + d * progress_at(t, scene["family"], m)


def _inside(scene: dict, color: str) -> bool:
    m = Motion(**scene["motions"][color])
    times = np.linspace(0, DURATION, FRAMES)
    speeds = np.diff([progress_at(t, scene["family"], m) for t in times])
    xs = [center_x(scene, color, t) for t in times]
    r = scene["radius"]
    return bool(np.all(speeds > 0) and min(xs) - r >= LANE_X[0] + 4 and max(xs) + r <= LANE_X[1] - 4)


def render(scene: dict, t: float) -> np.ndarray:
    s = SUPERSAMPLE
    image = Image.new("RGB", (WIDTH * s, HEIGHT * s), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for y in (130, 230):
        draw.rounded_rectangle((40 * s, (y - 40) * s, 600 * s, (y + 40) * s), radius=16 * s, fill=LANE_FILL)
    fx = scene["finish_x"]
    draw.rectangle(((fx - 2) * s, 70 * s, (fx + 2) * s, 290 * s), fill=LINE)
    for color in ("red", "blue"):
        x, y, r = center_x(scene, color, t), LANE_Y[color], scene["radius"]
        draw.ellipse(((x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s), fill=COLORS[color],
                     outline=(245, 248, 255), width=2 * s)
    return np.array(image.resize((WIDTH, HEIGHT), Image.BOX))


def progress_track(scene: dict, frames: list[np.ndarray] | np.ndarray, color: str):
    centers = [measure_center(f, color, scene["radius"]) for f in frames]
    track = [progress_from_center(c.x, scene["finish_x"], scene["radius"], scene["direction"]) for c in centers]
    return centers, track


def read_order(scene: dict, frames: np.ndarray) -> dict:
    """Order as a reader of the output clip would see it (point estimates)."""
    result = {}
    for color in ("red", "blue"):
        centers, _ = progress_track(scene, frames, color)
        t, reason = point_crossing(FPS, centers, scene["finish_x"], scene["radius"], scene["direction"])
        result[color] = {"crossing_s": t, "reason": reason}
    t_red, t_blue = result["red"]["crossing_s"], result["blue"]["crossing_s"]
    if t_red is None or t_blue is None:
        return {"measured": False, "order": "unmeasurable", "gap_ms": None, **result}
    gap = (t_blue - t_red) * 1000
    order = "red_first" if gap > 0 else "blue_first" if gap < 0 else "simultaneous"
    return {"measured": True, "order": order, "gap_ms": gap, **result}


def neural_frames(model: str, inputs: list[np.ndarray], stride: int, work: Path, vendor: Path):
    spec = MODELS[model]
    package = vendor / spec["package"]
    source, raw = work / "in", work / "out"
    for d in (source, raw):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i, frame in enumerate(inputs, 1):
        Image.fromarray(frame).save(source / f"{i:08d}.png")
    count = len(inputs)
    # ncnn directory mode: t = i * count / requested. Requesting count*stride
    # frames gives t = i / stride; the final padded interval is discarded.
    seconds = run_process([str(package / spec["executable"]), "-i", str(source), "-o", str(raw),
                           "-n", str(count * stride), "-m", str(package / spec["model"]),
                           "-j", "1:2:2"], package)
    paths = sorted(raw.glob("*.png"))
    if len(paths) != count * stride:
        raise RuntimeError(f"{model}: {len(paths)} frames, expected {count * stride}")
    frames = np.stack([np.array(Image.open(p).convert("RGB")) for p in paths[:FRAMES]])
    shutil.rmtree(source), shutil.rmtree(raw)
    return frames, seconds


def baseline_frames(mode: str, inputs: list[np.ndarray], stride: int) -> np.ndarray:
    out = []
    for i in range(FRAMES):
        left, offset = divmod(i, stride)
        right = min(left + 1, len(inputs) - 1)
        if mode == "baseline_nearest":
            out.append(inputs[right if offset * 2 >= stride else left])
        else:
            w = offset / stride
            out.append(np.round(inputs[left] * (1 - w) + inputs[right] * w).astype(np.uint8))
    return np.stack(out)


def run_scene(scene: dict, work: Path, vendor: Path) -> list[dict]:
    times = [i / FPS for i in range(FRAMES)]
    reference = np.stack([render(scene, t) for t in times])
    truth = {c: scene["motions"][c]["crossing"] for c in ("red", "blue")}
    true_order = "red_first" if scene["true_gap_ms"] > 0 else "blue_first"
    ref_read = read_order(scene, reference)
    ref_errors = {c: abs(ref_read[c]["crossing_s"] - truth[c]) * 1000
                  if ref_read[c]["crossing_s"] is not None else None for c in truth}
    records = []
    for stride in STRIDES:
        indices = list(range(0, FRAMES, stride))
        inputs = [reference[i] for i in indices]
        in_times = [i / FPS for i in indices]
        tracks = {c: progress_track(scene, inputs, c)[1] for c in ("red", "blue")}
        tier1 = certify_order(tracks["red"], tracks["blue"])
        tier2 = smooth_motion_order(in_times, tracks["red"], tracks["blue"])
        base = {"seed": scene["seed"], "family": scene["family"], "stride": stride,
                "input_fps": FPS / stride, "input_interval_ms": 1000 * stride / FPS,
                "true_gap_ms": scene["true_gap_ms"], "true_order": true_order,
                "gap_over_interval": abs(scene["true_gap_ms"]) / (1000 * stride / FPS),
                "tier1": tier1.to_dict(), "tier2": tier2.to_dict(),
                "reference_order": ref_read["order"], "reference_error_ms": ref_errors,
                "input_sha256": [sha256_array(f) for f in inputs]}
        for method in (*NEURAL, *BASELINES):
            started = time.perf_counter()
            if method in NEURAL:
                frames, seconds = neural_frames(method, inputs, stride, work, vendor)
            else:
                frames, seconds = baseline_frames(method, inputs, stride), 0.0
            anchor_diff = max(int(np.abs(frames[i].astype(np.int16) - reference[i].astype(np.int16)).max())
                              for i in indices)
            read = read_order(scene, frames)
            guarded = evaluate_frames(frames, fps=FPS, finish_x=scene["finish_x"],
                                      radius=scene["radius"], direction=scene["direction"])
            records.append({**base, "method": method, "inference_seconds": seconds,
                            "measure_seconds": time.perf_counter() - started - seconds,
                            "anchor_max_pixel_difference": anchor_diff,
                            "output": read, "output_correct": read["order"] == true_order if read["measured"] else None,
                            "guarded_output_order": guarded["order"],
                            "output_sha256": sha256_array(frames)})
    return records


def sha256_array(array: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def scenes_for(split: str) -> list[dict]:
    families = SPLIT_FAMILIES[split]
    return [sample_scene(seed, families[i % len(families)]) for i, seed in enumerate(SPLITS[split])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(SPLITS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="transient frame directory outside OneDrive")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th scene starting at i")
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = ["src/trust_guard.py", "tools/run_trust_study.py", "src/guarded_detector.py"]
    freeze_path = out / "run_freeze.json"
    freeze = {"split": args.split, "seeds": [SPLITS[args.split].start, SPLITS[args.split].stop],
              "source_hashes": {p: sha256(ROOT / p) for p in sources},
              "model_hashes": {m: sha256(args.vendor / MODELS[m]["package"] / MODELS[m]["executable"]) for m in NEURAL}}
    if freeze_path.exists():
        prior = json.loads(freeze_path.read_text(encoding="utf-8"))
        if {k: prior[k] for k in freeze} != freeze:
            raise ValueError("code, models or split changed since this run started; use a new output directory")
    else:
        freeze["started_utc"] = datetime.now(timezone.utc).isoformat()
        freeze_path.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    log = out / f"records_shard{shard}.jsonl"
    done = set()
    if log.exists():
        done = {json.loads(line)["seed"] for line in log.read_text(encoding="utf-8").splitlines() if line}
    scenes = scenes_for(args.split)[: args.limit]
    (out / "scenes.json").write_text(json.dumps(scenes, indent=2), encoding="utf-8")
    work = args.work.resolve() / f"{args.split}_{shard}"
    for n, scene in enumerate(scenes, 1):
        if scene["seed"] in done or (n - 1) % shards != shard:
            continue
        started = time.perf_counter()
        records = run_scene(scene, work, args.vendor.resolve())
        with log.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        print(f"scene {n}/{len(scenes)} seed={scene['seed']} family={scene['family']} "
              f"gap={scene['true_gap_ms']:.1f}ms seconds={time.perf_counter() - started:.1f}", flush=True)
    print("DONE", len(scenes))


if __name__ == "__main__":
    main()
