from __future__ import annotations

import argparse
import csv
import json
import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orderguard import evaluate_video, probe_video, score_order  # noqa: E402


def input_group(scene: dict) -> str:
    value = scene["input_frame_0_sha256"] + scene["input_frame_1_sha256"]
    return hashlib.sha256(value.encode("ascii")).hexdigest()[:16]


def wait_for_neural_outputs(benchmark: Path, scene_id: str, models: list[str], timeout: float = 7200) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            log = json.loads((benchmark / "neural_run_manifest.json").read_text(encoding="utf-8"))
            ready = {r["model"] for r in log["runs"] if r["scene_id"] == scene_id}
            if set(models) <= ready:
                return
        except (OSError, json.JSONDecodeError):
            # The producer may currently be writing the progress checkpoint.
            pass
        time.sleep(1)
    raise TimeoutError(f"model outputs did not finish for {scene_id}")


def quality_metrics(video: Path, reference: Path) -> dict:
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-i", str(video), "-i", str(reference),
        "-filter_complex",
        "[0:v]split=2[a][b];[1:v]split=2[c][d];[a][c]ssim[s];[b][d]psnr[p]",
        "-map", "[s]", "-map", "[p]", "-f", "null", "-",
    ], capture_output=True, text=True, check=True)
    ssim = re.search(r"SSIM .*All:([0-9.eE+-]+)", result.stderr)
    psnr = re.search(r"PSNR .*average:([0-9.eE+inf-]+)", result.stderr)
    if not ssim or not psnr:
        raise RuntimeError(f"quality metrics missing for {video}")
    return {"ssim_full_frame": float(ssim[1]), "psnr_full_frame_db": float(psnr[1])}


def evaluate_output(scene: dict, video: Path, reference: Path, quality: bool, cached: dict | None = None) -> dict:
    info = probe_video(video)
    ref_info = probe_video(reference)
    if info != ref_info:
        raise RuntimeError(f"incompatible frame geometry/timing: {video}: {info} != {ref_info}")
    start = float(scene["start_time"])
    true_red = float(scene["red_crossing_time"]) - start
    true_blue = float(scene["blue_crossing_time"]) - start
    if cached is None:
        metrics = evaluate_video(video, finish_x=float(scene["finish_x"]),
            object_radius=float(scene["object_radius"]), direction=int(scene["direction"]),
            true_red_crossing_seconds=true_red, true_blue_crossing_seconds=true_blue)
    else:
        # Reuse only measured coordinates of identical output bytes, never its truth-dependent score.
        metrics = score_order(cached["red_crossing_seconds"], cached["blue_crossing_seconds"],
            true_red, true_blue, cached["detected_red_frames"], cached["detected_blue_frames"])
    return {"scene_id": scene["scene_id"], "input_group": input_group(scene),
        "input_identifiable": scene.get("input_identifiable", False),
        "validation_split": scene.get("validation_split", "pilot"),
        "geometry_variant": scene.get("geometry_variant", ""),
        "ambiguity_pair": scene["ambiguity_pair"], "algorithm": video.stem,
        "gap_ms": scene["gap_ms"], "first": scene["first"],
        "direction": scene["direction"], "motion_profile": scene["motion_profile"],
        "textured_background": scene["textured_background"], **metrics.to_dict(),
        **(quality_metrics(video, reference) if quality else {})}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wait-for-neural", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(
        (args.benchmark / "manifest.json").read_text(encoding="utf-8")
    )
    rows: list[dict[str, object]] = []
    cache = {}
    models = json.loads((args.benchmark / "validation_plan.json").read_text(encoding="utf-8"))["models"] if args.wait_for_neural else []
    for scene in manifest["scenes"]:
        if args.wait_for_neural:
            wait_for_neural_outputs(args.benchmark, scene["scene_id"], models)
        outputs = args.benchmark / scene["scene_id"] / "outputs"
        if not outputs.exists():
            continue
        reference = args.benchmark / scene["scene_id"] / "ground_truth.mp4"
        videos = sorted(outputs.glob("*.mp4"))
        keys = {v: (hashlib.sha256(v.read_bytes()).hexdigest(), scene["finish_x"],
                    scene["object_radius"], scene["direction"]) for v in videos}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            evaluated = list(pool.map(lambda video: evaluate_output(scene, video, reference, args.quality,
                                                                    cache.get(keys[video])), videos))
        for video, row in zip(videos, evaluated):
            cache[keys[video]] = row
            rows.append(row)
        print(f"evaluated_scene={scene['scene_id']} cumulative_outputs={len(rows)}", flush=True)
    if not rows:
        raise SystemExit("no algorithm outputs found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"evaluated_outputs={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()

