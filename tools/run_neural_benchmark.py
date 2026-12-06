from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path


MODELS = {
    "neural_rife_v46": {
        "package": "rife/rife-ncnn-vulkan-20221029-windows",
        "executable": "rife-ncnn-vulkan.exe",
        "model": "rife-v4.6",
        "release": "20221029",
        "strategy": "direct_33_frames_time_aligned",
    },
    "neural_ifrnet_gopro": {
        "package": "ifrnet/ifrnet-ncnn-vulkan-20220720-windows",
        "executable": "ifrnet-ncnn-vulkan.exe",
        "model": "IFRNet_GoPro",
        "release": "20220720",
        "strategy": "direct_33_frames_time_aligned",
    },
    "neural_cain": {
        "package": "cain/cain-ncnn-vulkan-20220728-windows",
        "executable": "cain-ncnn-vulkan.exe",
        "model": "cain",
        "release": "20220728",
        "strategy": "recursive_midpoint_5_levels",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_process(command: list[str], cwd: Path) -> float:
    started = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        errors="replace",
    )
    seconds = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(
            f"command failed with {result.returncode}: {' '.join(command)}\n"
            f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-2000:]}"
        )
    return seconds


def direct_frames(
    package: Path,
    executable: str,
    model: str,
    input_dir: Path,
    frames_dir: Path,
) -> float:
    frames_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = frames_dir.parent / "raw_64_time_aligned"
    raw_dir.mkdir(parents=True, exist_ok=True)
    # ncnn directory mode uses t = i * input_count / requested_count.
    # For two inputs, n=64 gives t=i/32. The first 33 frames span [0, 1].
    # n=33 incorrectly compresses the motion into the first ~17 frames.
    command = [
        str(package / executable),
        "-i",
        str(input_dir),
        "-o",
        str(raw_dir),
        "-n",
        "64",
        "-m",
        str(package / model),
        "-j",
        "1:2:2",
    ]
    seconds = run_process(command, package)
    generated = sorted(raw_dir.glob("*.png"))
    if len(generated) != 64:
        raise RuntimeError(f"expected 64 raw directory-mode frames, got {len(generated)}")
    for index, source in enumerate(generated[:33], 1):
        shutil.copy2(source, frames_dir / f"{index:08d}.png")
    return seconds


def recursive_cain_frames(
    package: Path,
    executable: str,
    model: str,
    input_dir: Path,
    work_dir: Path,
) -> tuple[Path, float]:
    level_input = work_dir / "level_0"
    level_input.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_dir / "frame_0.png", level_input / "00000001.png")
    shutil.copy2(input_dir / "frame_1.png", level_input / "00000002.png")
    total_seconds = 0.0
    for level in range(1, 6):
        level_output = work_dir / f"level_{level}"
        level_output.mkdir(parents=True, exist_ok=True)
        command = [
            str(package / executable),
            "-i",
            str(level_input),
            "-o",
            str(level_output),
            "-m",
            str(package / model),
            "-j",
            "1:2:2",
        ]
        total_seconds += run_process(command, package)
        input_count = len(list(level_input.glob("*.png")))
        outputs = sorted(level_output.glob("*.png"))
        if len(outputs) != input_count * 2:
            raise RuntimeError(
                f"CAIN level {level} produced {len(outputs)} frames, expected {input_count * 2}"
            )
        if sha256(outputs[-1]) != sha256(outputs[-2]):
            raise RuntimeError(f"CAIN level {level} final padding frame is not duplicated")
        outputs[-1].unlink()
        level_input = level_output
    return level_input, total_seconds


def encode_video(frames_dir: Path, output: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        "1",
        "-i",
        str(frames_dir / "%08d.png"),
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    subprocess.run(command, check=True)


def frame_count(video: Path) -> int:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is required")
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames",
        "-of",
        "default=nokey=1:noprint_wrappers=1",
        str(video),
    ]
    return int(subprocess.run(command, capture_output=True, check=True, text=True).stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model", choices=tuple(MODELS))
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    vendor = args.vendor.resolve()
    manifest = json.loads((benchmark / "manifest.json").read_text(encoding="utf-8"))
    scenes = manifest["scenes"]
    if args.limit is not None:
        scenes = scenes[: args.limit]
    selected = {args.model: MODELS[args.model]} if args.model else MODELS
    records: list[dict[str, object]] = []
    log = benchmark / "neural_run_manifest.json"
    existing = json.loads(log.read_text(encoding="utf-8"))["runs"] if log.exists() else []
    keyed = {(item["scene_id"], item["model"]): item for item in existing}
    cache: dict[tuple, tuple[Path, str]] = {}
    for scene in scenes:
        scene_dir = benchmark / scene["scene_id"]
        input_hashes = tuple(sha256(scene_dir / "input" / f"frame_{i}.png") for i in (0, 1))
        if input_hashes != tuple(scene[f"input_frame_{i}_sha256"] for i in (0, 1)):
            raise RuntimeError(f"input hash mismatch: {scene['scene_id']}")
        for model_name, spec in selected.items():
            output = scene_dir / "outputs" / f"{model_name}.mp4"
            output.parent.mkdir(exist_ok=True)
            key = (model_name, *input_hashes, scene["frame_count"], scene["target_fps"])
            prior = keyed.get((scene["scene_id"], model_name), {})
            compatible = prior.get("strategy") == spec["strategy"]
            if output.exists() and compatible and frame_count(output) == int(scene["frame_count"]):
                cache.setdefault(key, (output, scene["scene_id"]))
                if (scene["scene_id"], model_name) not in keyed:
                    keyed[(scene["scene_id"], model_name)] = {
                        "scene_id": scene["scene_id"], "model": model_name,
                        "release": spec["release"], "model_path": spec["model"],
                        "strategy": spec["strategy"], "inference_seconds": None,
                        "provenance": "existing output; inference time not recorded",
                        "video_sha256": sha256(output),
                    }
                print(f"skip scene={scene['scene_id']} model={model_name}", flush=True)
                continue
            if output.exists():
                archive = scene_dir / "neural_work" / "legacy_outputs"
                archive.mkdir(parents=True, exist_ok=True)
                saved = archive / f"{model_name}_{sha256(output)}.mp4"
                if not saved.exists():
                    shutil.copy2(output, saved)
            if key in cache:
                source, source_scene = cache[key]
                shutil.copy2(source, output)
                record = {
                    "scene_id": scene["scene_id"], "model": model_name,
                    "release": spec["release"], "model_path": spec["model"],
                    "strategy": spec["strategy"], "inference_seconds": None,
                    "reused_from_scene": source_scene, "video_sha256": sha256(output),
                }
                records.append(record)
                keyed[(scene["scene_id"], model_name)] = record
                log.write_text(json.dumps({"runner_version": "vista02-neural-v2",
                    "runs": list(keyed.values())}, indent=2), encoding="utf-8")
                print(f"reuse scene={scene['scene_id']} model={model_name} source={source_scene}", flush=True)
                continue
            package = vendor / str(spec["package"])
            executable = str(spec["executable"])
            model = str(spec["model"])
            work = scene_dir / "neural_work" / model_name
            if spec["strategy"] == "recursive_midpoint_5_levels":
                frames, seconds = recursive_cain_frames(
                    package, executable, model, scene_dir / "input", work
                )
            else:
                frames = work / "frames"
                seconds = direct_frames(
                    package, executable, model, scene_dir / "input", frames
                )
            if len(list(frames.glob("*.png"))) != int(scene["frame_count"]):
                raise RuntimeError(f"{scene['scene_id']} {model_name} did not produce 33 frames")
            encode_video(frames, output, int(scene["target_fps"]))
            if frame_count(output) != int(scene["frame_count"]):
                raise RuntimeError(f"{output} has the wrong frame count")
            record = {
                "scene_id": scene["scene_id"],
                "model": model_name,
                "release": spec["release"],
                "model_path": model,
                "strategy": spec["strategy"],
                "inference_seconds": round(seconds, 4),
                "video_sha256": sha256(output),
            }
            records.append(record)
            cache[key] = (output, scene["scene_id"])
            keyed[(scene["scene_id"], model_name)] = record
            log.write_text(json.dumps({"runner_version": "vista02-neural-v2",
                "runs": list(keyed.values())}, indent=2), encoding="utf-8")
            print(
                f"done scene={scene['scene_id']} model={model_name} seconds={seconds:.2f}",
                flush=True,
            )
    log.write_text(
        json.dumps(
            {"runner_version": "vista02-neural-v2", "runs": list(keyed.values())},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"completed_new={len(records)} log={log}")


if __name__ == "__main__":
    main()
