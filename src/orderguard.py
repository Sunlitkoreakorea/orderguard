from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int


@dataclass(frozen=True)
class OrderMetrics:
    red_crossing_seconds: float | None
    blue_crossing_seconds: float | None
    estimated_gap_ms: float | None
    true_gap_ms: float
    temporal_gap_error_ms: float | None
    order_reversal: bool | None
    signed_order_evidence_ms: float | None
    opposite_order_strength_ms: float | None
    detected_red_frames: int
    detected_blue_frames: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def first_crossing_time(
    progress: list[float | None], fps: float, max_missing_frames: int = 6
) -> float | None:
    """Estimate a crossing, bridging at most 75 ms at the 80 fps benchmark rate."""
    previous_index: int | None = None
    previous_value: float | None = None
    for index, value in enumerate(progress):
        if value is None:
            continue
        if previous_index is not None and previous_value is not None:
            missing_frames = index - previous_index - 1
            if missing_frames <= max_missing_frames and previous_value < 0 <= value:
                if value == previous_value:
                    return index / fps
                fraction = -previous_value / (value - previous_value)
                return (previous_index + fraction * (index - previous_index)) / fps
            if previous_value == 0:
                return previous_index / fps
        previous_index = index
        previous_value = value
    return None


def score_order(
    red_crossing_seconds: float | None,
    blue_crossing_seconds: float | None,
    true_red_crossing_seconds: float,
    true_blue_crossing_seconds: float,
    detected_red_frames: int = 0,
    detected_blue_frames: int = 0,
) -> OrderMetrics:
    true_gap = true_blue_crossing_seconds - true_red_crossing_seconds
    if math.isclose(true_gap, 0.0, abs_tol=1e-9):
        raise ValueError("true crossing times must define a non-zero event order")

    if red_crossing_seconds is None or blue_crossing_seconds is None:
        return OrderMetrics(
            red_crossing_seconds=red_crossing_seconds,
            blue_crossing_seconds=blue_crossing_seconds,
            estimated_gap_ms=None,
            true_gap_ms=true_gap * 1000,
            temporal_gap_error_ms=None,
            order_reversal=None,
            signed_order_evidence_ms=None,
            opposite_order_strength_ms=None,
            detected_red_frames=detected_red_frames,
            detected_blue_frames=detected_blue_frames,
        )

    estimated_gap = blue_crossing_seconds - red_crossing_seconds
    true_sign = 1.0 if true_gap > 0 else -1.0
    signed_evidence = -true_sign * estimated_gap
    opposite_strength = max(0.0, signed_evidence)
    reversal = estimated_gap * true_gap < 0
    return OrderMetrics(
        red_crossing_seconds=red_crossing_seconds,
        blue_crossing_seconds=blue_crossing_seconds,
        estimated_gap_ms=estimated_gap * 1000,
        true_gap_ms=true_gap * 1000,
        temporal_gap_error_ms=abs(estimated_gap - true_gap) * 1000,
        order_reversal=reversal,
        signed_order_evidence_ms=signed_evidence * 1000,
        opposite_order_strength_ms=opposite_strength * 1000,
        detected_red_frames=detected_red_frames,
        detected_blue_frames=detected_blue_frames,
    )


def _parse_rate(value: str) -> float:
    return float(Fraction(value))


def probe_video(path: Path) -> VideoInfo:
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
        "stream=width,height,avg_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, check=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=_parse_rate(stream["avg_frame_rate"]),
        frame_count=int(stream["nb_frames"]),
    )


def decode_rgb(path: Path, info: VideoInfo) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required")
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(command, capture_output=True, check=True)
    frame_size = info.width * info.height * 3
    if len(result.stdout) % frame_size:
        raise RuntimeError(f"decoded byte count is invalid for {path}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        -1, info.height, info.width, 3
    )


def _centroid_x(frame: np.ndarray, color: str) -> float | None:
    red = frame[:, :, 0].astype(np.int16)
    green = frame[:, :, 1].astype(np.int16)
    blue = frame[:, :, 2].astype(np.int16)
    if color == "red":
        mask = (red > 130) & (red - green > 60) & (red - blue > 45)
    elif color == "blue":
        mask = (blue > 130) & (blue - red > 55) & (blue - green > 25)
    else:
        raise ValueError(f"unsupported color: {color}")
    y_indices, x_indices = np.nonzero(mask)
    if len(x_indices) < 40:
        return None
    return float(np.median(x_indices))


def _progress_from_center(
    center_x: float | None, finish_x: float, radius: float, direction: int
) -> float | None:
    if center_x is None:
        return None
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    crossing_center_x = finish_x - direction * radius
    return direction * (center_x - crossing_center_x)


def evaluate_video(
    path: Path,
    *,
    finish_x: float,
    object_radius: float,
    direction: int,
    true_red_crossing_seconds: float,
    true_blue_crossing_seconds: float,
) -> OrderMetrics:
    info = probe_video(path)
    frames = decode_rgb(path, info)
    red_progress: list[float | None] = []
    blue_progress: list[float | None] = []
    for frame in frames:
        red_progress.append(
            _progress_from_center(
                _centroid_x(frame, "red"), finish_x, object_radius, direction
            )
        )
        blue_progress.append(
            _progress_from_center(
                _centroid_x(frame, "blue"), finish_x, object_radius, direction
            )
        )

    return score_order(
        first_crossing_time(red_progress, info.fps),
        first_crossing_time(blue_progress, info.fps),
        true_red_crossing_seconds,
        true_blue_crossing_seconds,
        sum(value is not None for value in red_progress),
        sum(value is not None for value in blue_progress),
    )

