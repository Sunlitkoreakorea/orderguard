"""Conservative event-time measurement for the controlled two-lane benchmark.

Intervals are conditional engineering bounds, not probabilistic confidence intervals.
The legacy detector is deliberately unchanged for reproducibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from orderguard import decode_rgb, probe_video


@dataclass(frozen=True)
class Policy:
    pixel_margin: float = 1.5
    max_interval_ms: float = 25.0
    second_component_strength_ratio: float = .5
    min_area_fraction: float = .10


@dataclass(frozen=True)
class Observation:
    center_x: float | None
    ambiguous: bool
    reason: str


@dataclass(frozen=True)
class Crossing:
    accepted: bool
    reason: str
    estimate_seconds: float | None
    lower_seconds: float | None
    upper_seconds: float | None
    missing_frames: int
    ambiguous_frames: int


def observe(frame: np.ndarray, color: str, radius: float, policy: Policy = Policy()) -> Observation:
    y0, y1 = (90, 171) if color == "red" else (190, 271)
    r, g, b = [frame[y0:y1, :, i].astype(np.int16) for i in range(3)]
    if color == "red":
        contrast = r - np.maximum(g, b)
        mask = (r > 35) & (r - g > 20) & (r - b > 20)
    elif color == "blue":
        contrast = b - np.maximum(r, g)
        mask = (b > 35) & (b - r > 20) & (b - g > 10)
    else:
        raise ValueError("color must be red or blue")
    labels, _ = ndimage.label(mask)
    components = []
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        part = labels[box] == label
        area = int(np.count_nonzero(part))
        if area < max(20, policy.min_area_fraction * math.pi * radius**2):
            continue
        strength = float(np.maximum(contrast[box][part], 0).sum())
        _, xs = np.nonzero(part)
        center = float(np.median(xs) + box[1].start)
        components.append((strength, center))
    components.sort(reverse=True)
    if not components:
        return Observation(None, False, "missing")
    if len(components) > 1 and components[1][0] >= policy.second_component_strength_ratio * components[0][0]:
        return Observation(None, True, "multiple_objects")
    return Observation(components[0][1], False, "single_dominant_object")


def crossing_from_observations(observations: list[Observation], *, fps: float, finish_x: float,
                               radius: float, direction: int, policy: Policy = Policy()) -> Crossing:
    if fps <= 0 or direction not in (-1, 1):
        raise ValueError("positive fps and direction +/-1 required")
    missing = sum(o.center_x is None and not o.ambiguous for o in observations)
    ambiguous = sum(o.ambiguous for o in observations)
    def rejected(reason, low=None, high=None):
        return Crossing(False, reason, None, low, high, missing, ambiguous)
    if ambiguous:
        return rejected("multiple_objects")
    target_center = finish_x - direction * radius
    measured = [(i, direction * (o.center_x - target_center))
                for i, o in enumerate(observations) if o.center_x is not None]
    if any(b[1] < a[1] - 2 * policy.pixel_margin for a, b in zip(measured, measured[1:])):
        return rejected("nonmonotonic_track")
    last_definitely_before = None
    bounds = None
    for index, progress in measured:
        if progress + policy.pixel_margin < 0:
            last_definitely_before = index
        if progress - policy.pixel_margin >= 0 and last_definitely_before is not None:
            bounds = (last_definitely_before / fps, index / fps)
            break
    if bounds is None:
        return rejected("no_crossing_bracket")
    low, high = bounds
    if (high - low) * 1000 > policy.max_interval_ms + 1e-8:
        return rejected("crossing_interval_too_wide", low, high)
    return Crossing(True, "accepted", (low + high) / 2, low, high, missing, ambiguous)


def evaluate_frames(frames: np.ndarray, *, fps: float, finish_x: float, radius: float,
                    direction: int, policy: Policy = Policy()) -> dict:
    result = {}
    crossings = []
    for color in ("red", "blue"):
        observations = [observe(frame, color, radius, policy) for frame in frames]
        crossing = crossing_from_observations(observations, fps=fps, finish_x=finish_x,
            radius=radius, direction=direction, policy=policy)
        result[color] = asdict(crossing)
        crossings.append(crossing)
    red, blue = crossings
    accepted = red.accepted and blue.accepted
    if accepted:
        low = (blue.lower_seconds - red.upper_seconds) * 1000
        high = (blue.upper_seconds - red.lower_seconds) * 1000
        order = "red_first" if low > 1e-6 else "blue_first" if high < -1e-6 else "undetermined"
        estimate = (blue.estimate_seconds - red.estimate_seconds) * 1000
    else:
        low = high = estimate = None
        order = "unmeasurable"
    result.update(accepted=accepted, gap_estimate_ms=estimate,
        gap_lower_ms=low, gap_upper_ms=high, order=order, policy=asdict(policy))
    return result


def evaluate_video(path: Path, *, finish_x: float, radius: float, direction: int,
                   policy: Policy = Policy()) -> dict:
    info = probe_video(path)
    frames = decode_rgb(path, info)
    return evaluate_frames(frames, fps=info.fps, finish_x=finish_x, radius=radius,
                           direction=direction, policy=policy)
