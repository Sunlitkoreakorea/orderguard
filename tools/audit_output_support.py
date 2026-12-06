"""A component-based diagnostic, not independent ground truth for neural outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orderguard import probe_video, decode_rgb
from evaluate_benchmark_outputs import input_group


def candidates(frame: np.ndarray, color: str, radius: float) -> list[float]:
    y0, y1 = (90, 171) if color == "red" else (190, 271)
    r, g, b = [frame[y0:y1, :, i].astype(np.int16) for i in range(3)]
    if color == "red":
        mask = (r > 40) & (r - g > 20) & (r - b > 20)
    else:
        mask = (b > 40) & (b - r > 20) & (b - g > 10)
    labels, n = ndimage.label(mask)
    components = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        ys, xs = np.nonzero(labels[box] == index)
        area = len(xs)
        if area >= max(20, .05 * math.pi * radius**2):
            components.append((area, float(np.median(xs) + box[1].start)))
    # Ignore tiny fragments relative to the strongest component.
    largest = max((a for a, _ in components), default=0)
    return [x for area, x in components if area >= .25 * largest]


def support_interval(centers: list[list[float]], scene: dict) -> tuple[float | None, float | None]:
    """Envelope under fixed-radius, monotonic-motion and candidate-completeness assumptions."""
    direction = int(scene["direction"])
    crossing = scene["finish_x"] - direction * scene["object_radius"]
    last_before = None
    for index, xs in enumerate(centers):
        if not xs:
            continue
        progress = [direction * (x - crossing) for x in xs]
        if max(progress) < 0:
            last_before = index
        if min(progress) >= 0 and last_before is not None:
            return last_before / scene["target_fps"], index / scene["target_fps"]
    return None, None


def audit(scene: dict, video: Path) -> dict:
    frames = decode_rgb(video, probe_video(video))
    row = {"scene_id": scene["scene_id"], "input_group": input_group(scene),
           "split": scene["validation_split"], "algorithm": video.stem}
    intervals = []
    for color in ("red", "blue"):
        centers = [candidates(f, color, scene["object_radius"]) for f in frames]
        low, high = support_interval(centers, scene)
        row.update({f"{color}_missing_frames": sum(not c for c in centers),
                    f"{color}_multiple_frames": sum(len(c) > 1 for c in centers),
                    f"{color}_support_low_ms": low * 1000 if low is not None else None,
                    f"{color}_support_high_ms": high * 1000 if high is not None else None,
                    f"{color}_support_width_ms": (high - low) * 1000 if low is not None else None})
        intervals.append((low, high))
    (rl, rh), (bl, bh) = intervals
    if rl is not None and bl is not None:
        low_gap, high_gap = (bl - rh) * 1000, (bh - rl) * 1000
        # Round-off tolerance only; this is not a perceptual threshold.
        supported_order = low_gap > 1e-6 or high_gap < -1e-6
    else:
        low_gap = high_gap = supported_order = None
    row.update({"gap_support_low_ms": low_gap, "gap_support_high_ms": high_gap,
                "order_sign_supported": supported_order})
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plan_file = args.output.with_suffix(".plan.json")
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if plan_file.exists():
        if json.loads(plan_file.read_text(encoding="utf-8"))["code_sha256"] != code_hash:
            raise RuntimeError("component diagnostic changed after freeze")
    else:
        plan_file.write_text(json.dumps({"code_sha256": code_hash,
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "fixed diagnostic; not independent labels or guaranteed uncertainty bounds",
            "assumptions": ["candidate components include the object", "known fixed radius", "monotonic motion"]}, indent=2), encoding="utf-8")
    if args.freeze_only:
        print(f"diagnostic_frozen={plan_file}")
        return
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    cache = {}
    rows = []
    for scene in manifest["scenes"]:
        paths = sorted((args.benchmark / scene["scene_id"] / "outputs").glob("*.mp4"))
        pending = []
        for path in paths:
            key = (input_group(scene), path.stem)
            if key not in cache:
                pending.append(path)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for path, result in zip(pending, pool.map(lambda p: audit(scene, p), pending)):
                cache[(input_group(scene), path.stem)] = result
        for path in paths:
            row = dict(cache[(input_group(scene), path.stem)])
            row["scene_id"] = scene["scene_id"]
            row["split"] = scene["validation_split"]
            rows.append(row)
        print(f"support_scene={scene['scene_id']} distinct_outputs={len(cache)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"support_rows={len(rows)} distinct_outputs={len(cache)}")


if __name__ == "__main__":
    main()
