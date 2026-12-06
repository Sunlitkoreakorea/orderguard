from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from PIL import Image, ImageDraw


WIDTH = 640
HEIGHT = 360
TARGET_FPS = 80
START_TIME = 0.30
END_TIME = 0.70
FRAME_COUNT = round((END_TIME - START_TIME) * TARGET_FPS) + 1
FINISH_X = 420
RADIUS = 18
TRAVEL_DISTANCE = 60.0
LANE_Y = (130, 230)
RED = (232, 75, 75)
BLUE = (59, 133, 230)
BACKGROUND = (7, 11, 20)


@dataclass(frozen=True)
class Scene:
    scene_id: str
    gap_ms: int
    first: str
    direction: int
    motion_profile: str
    textured_background: bool
    red_crossing_time: float
    blue_crossing_time: float
    ambiguity_pair: str
    input_identifiable: bool = False
    finish_x: int = FINISH_X
    object_radius: int = RADIUS
    travel_distance: float = TRAVEL_DISTANCE


def build_scenes(variants: int = 1, include_controls: bool = False) -> list[Scene]:
    scenes: list[Scene] = []
    index = 1
    profiles = ("balanced", "asymmetric", "linear_control") if include_controls else ("balanced", "asymmetric")
    for variant, gap_ms, first, direction, profile, textured in product(
        range(variants),
        (40, 80),
        ("red", "blue"),
        (-1, 1),
        profiles,
        (False, True),
    ):
        half_gap = gap_ms / 2000
        red_time = 0.50 - half_gap if first == "red" else 0.50 + half_gap
        blue_time = 0.50 - half_gap if first == "blue" else 0.50 + half_gap
        pair = f"v{variant}_g{gap_ms}_d{direction}_p{profile}_b{int(textured)}"
        rng = random.Random(20261102 + variant)
        finish_x, radius, distance = (FINISH_X, RADIUS, TRAVEL_DISTANCE) if variant == 0 else (
            rng.randint(240, 460), rng.randint(12, 24), float(rng.randint(48, 100))
        )
        scenes.append(
            Scene(
                scene_id=f"scene_{index:03d}",
                gap_ms=gap_ms,
                first=first,
                direction=direction,
                motion_profile=profile,
                textured_background=textured,
                red_crossing_time=red_time,
                blue_crossing_time=blue_time,
                ambiguity_pair=pair,
                input_identifiable=profile == "linear_control",
                finish_x=finish_x, object_radius=radius, travel_distance=distance,
            )
        )
        index += 1
    return scenes


def progress(time_seconds: float, crossing_time: float, profile: str, color: str,
             distance: float = TRAVEL_DISTANCE) -> float:
    if profile == "linear_control":
        return 2 * distance * (time_seconds - crossing_time) / (END_TIME - START_TIME)
    if profile == "balanced":
        before_power = after_power = 1.0
    elif profile == "asymmetric":
        before_power, after_power = ((1.25, 0.85) if color == "red" else (0.85, 1.25))
    else:
        raise ValueError(f"unsupported profile: {profile}")

    if time_seconds < crossing_time:
        fraction = (crossing_time - time_seconds) / (crossing_time - START_TIME)
        return -distance * fraction**before_power
    fraction = (time_seconds - crossing_time) / (END_TIME - crossing_time)
    return distance * fraction**after_power


def display_x(progress_value: float, direction: int, finish_x: float = FINISH_X,
              radius: float = RADIUS) -> float:
    return finish_x - direction * radius + direction * progress_value


def draw_object(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int],
                radius: float = RADIUS) -> None:
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=color,
        outline=(245, 248, 255),
        width=2,
    )


def render(scene: Scene, frame_index: int) -> Image.Image:
    time_seconds = START_TIME + frame_index / TARGET_FPS
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    if scene.textured_background:
        for x in range(0, WIDTH, 32):
            shade = 13 + (x // 32) % 2 * 4
            draw.rectangle((x, 0, x + 31, HEIGHT), fill=(shade, shade + 4, shade + 10))
    draw.rounded_rectangle((40, 90, 600, 170), radius=16, fill=(11, 18, 31))
    draw.rounded_rectangle((40, 190, 600, 270), radius=16, fill=(11, 18, 31))
    draw.line((scene.finish_x, 70, scene.finish_x, 290), fill=(238, 242, 248), width=4)
    red_x = display_x(
        progress(time_seconds, scene.red_crossing_time, scene.motion_profile, "red", scene.travel_distance),
        scene.direction, scene.finish_x, scene.object_radius,
    )
    blue_x = display_x(
        progress(time_seconds, scene.blue_crossing_time, scene.motion_profile, "blue", scene.travel_distance),
        scene.direction, scene.finish_x, scene.object_radius,
    )
    draw_object(draw, red_x, LANE_Y[0], RED, scene.object_radius)
    draw_object(draw, blue_x, LANE_Y[1], BLUE, scene.object_radius)
    return image


def encode_reference(frames_dir: Path, output: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(TARGET_FPS),
        "-i",
        str(frames_dir / "frame_%03d.png"),
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    subprocess.run(command, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_scene(scene: Scene, output_root: Path) -> dict[str, object]:
    scene_dir = output_root / scene.scene_id
    frames_dir = scene_dir / "ground_truth"
    input_dir = scene_dir / "input"
    frames_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    for index in range(FRAME_COUNT):
        render(scene, index).save(frames_dir / f"frame_{index:03d}.png")
    shutil.copy2(frames_dir / "frame_000.png", input_dir / "frame_0.png")
    shutil.copy2(frames_dir / f"frame_{FRAME_COUNT - 1:03d}.png", input_dir / "frame_1.png")
    reference_video = scene_dir / "ground_truth.mp4"
    encode_reference(frames_dir, reference_video)
    return {
        **asdict(scene),
        "target_fps": TARGET_FPS,
        "frame_count": FRAME_COUNT,
        "start_time": START_TIME,
        "end_time": END_TIME,
        "input_frame_0_sha256": sha256(input_dir / "frame_0.png"),
        "input_frame_1_sha256": sha256(input_dir / "frame_1.png"),
        "ground_truth_video_sha256": sha256(reference_video),
    }


def verify_ambiguity_pairs(records: list[dict[str, object]]) -> None:
    grouped: dict[str, list[dict[str, object]]] = {}
    for record in records:
        if record.get("input_identifiable", False):
            continue
        grouped.setdefault(str(record["ambiguity_pair"]), []).append(record)
    for pair, members in grouped.items():
        if len(members) != 2:
            raise RuntimeError(f"ambiguity pair {pair} does not have two members")
        for key in ("input_frame_0_sha256", "input_frame_1_sha256"):
            if members[0][key] != members[1][key]:
                raise RuntimeError(f"ambiguity pair {pair} has unequal input endpoints")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--variants", type=int, default=1)
    parser.add_argument("--include-controls", action="store_true")
    args = parser.parse_args()
    if args.variants < 1:
        parser.error("--variants must be positive")
    if (args.output / "manifest.json").exists():
        parser.error("output already contains a benchmark; use a new directory")
    scenes = build_scenes(args.variants, args.include_controls)
    if args.limit is not None:
        scenes = scenes[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    records = [generate_scene(scene, args.output) for scene in scenes]
    if args.limit is None:
        verify_ambiguity_pairs(records)
    manifest = {
        "benchmark_version": "vista02-orderguard-v3",
        "geometry_variants": args.variants,
        "includes_identifiable_controls": args.include_controls,
        "paired_endpoints_identical": args.limit is None,
        "scene_count": len(records),
        "scenes": records,
    }
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"generated={len(records)} manifest={manifest_path}")


if __name__ == "__main__":
    main()

