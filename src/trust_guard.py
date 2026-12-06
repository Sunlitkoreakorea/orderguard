"""Input-side trust check for event order in frame-interpolated video.

Tier 1 assumes only continuous monotone motion: the order is certified when one
recorded input frame shows one object definitely past the line and the other
definitely before it. Tier 2 additionally assumes smooth motion and bounds the
linear crossing-time error with the velocity change seen in neighbouring input
intervals. Neither tier looks at interpolated output frames.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy import ndimage

PIXEL_MARGIN = 1.5
LANES = {"red": (90, 171), "blue": (190, 271)}


@dataclass(frozen=True)
class Center:
    x: float | None
    status: str  # ok / missing / multiple_objects


@dataclass(frozen=True)
class OrderCheck:
    order: str  # red_first / blue_first / not_certified / unmeasurable
    reason: str
    gap_ms: float | None = None
    bound_ms: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def measure_center(frame: np.ndarray, color: str, radius: float,
                   second_ratio: float = .5, min_area_fraction: float = .10) -> Center:
    """Contrast-weighted centroid of the dominant colour component in its lane."""
    y0, y1 = LANES[color]
    r, g, b = [frame[y0:y1, :, i].astype(np.int16) for i in range(3)]
    if color == "red":
        contrast = r - np.maximum(g, b)
        mask = (r > 35) & (r - g > 20) & (r - b > 20)
    else:
        contrast = b - np.maximum(r, g)
        mask = (b > 35) & (b - r > 20) & (b - g > 10)
    labels, _ = ndimage.label(mask)
    components = []
    for label, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        part = labels[box] == label
        if np.count_nonzero(part) < max(20, min_area_fraction * math.pi * radius**2):
            continue
        weights = np.where(part, np.maximum(contrast[box], 0), 0).astype(float)
        strength = float(weights.sum())
        if strength <= 0:
            continue
        xs = np.arange(box[1].start, box[1].stop, dtype=float) + .5  # pixel centres
        components.append((strength, float((weights.sum(axis=0) * xs).sum() / strength)))
    components.sort(reverse=True)
    if not components:
        return Center(None, "missing")
    if len(components) > 1 and components[1][0] >= second_ratio * components[0][0]:
        return Center(None, "multiple_objects")
    return Center(components[0][1], "ok")


def progress_from_center(center_x: float | None, finish_x: float, radius: float,
                         direction: int) -> float | None:
    """Signed pixels past the moment the leading edge touches the line."""
    if center_x is None:
        return None
    return direction * (center_x - (finish_x - direction * radius))


def _monotone(progress: list[float], margin: float) -> bool:
    return all(b >= a - 2 * margin for a, b in zip(progress, progress[1:]))


def certify_order(red: list[float | None], blue: list[float | None],
                  margin: float = PIXEL_MARGIN) -> OrderCheck:
    """Tier 1: an input frame with exactly one object definitely past the line."""
    if any(p is None for p in (*red, *blue)):
        return OrderCheck("unmeasurable", "input_object_not_measured")
    if not (_monotone(red, margin) and _monotone(blue, margin)):
        return OrderCheck("unmeasurable", "nonmonotonic_input_track")
    red_first = any(r > margin and b < -margin for r, b in zip(red, blue))
    blue_first = any(b > margin and r < -margin for r, b in zip(red, blue))
    if red_first and blue_first:
        return OrderCheck("unmeasurable", "contradictory_frames")
    if red_first:
        return OrderCheck("red_first", "separating_input_frame")
    if blue_first:
        return OrderCheck("blue_first", "separating_input_frame")
    return OrderCheck("not_certified", "no_separating_input_frame")


def linear_crossing(times: list[float], progress: list[float],
                    margin: float = PIXEL_MARGIN) -> tuple[float, float] | None:
    """Linear crossing estimate and a smooth-motion error bound (seconds)."""
    for k in range(len(progress) - 1):
        if progress[k] < 0 <= progress[k + 1]:
            break
    else:
        return None
    if k < 1 or k + 2 >= len(progress):
        return None
    step = times[k + 1] - times[k]
    v_prev, v_cur, v_next = [(progress[i + 1] - progress[i]) / (times[i + 1] - times[i])
                             for i in (k - 1, k, k + 1)]
    if min(v_prev, v_cur, v_next) <= 0:
        return None
    estimate = times[k] + step * -progress[k] / (progress[k + 1] - progress[k])
    # Constant acceleration a gives chord error a*T^2/8 and adjacent-interval
    # velocity change a*T. Factor 2 safety plus the position margin.
    dv = max(abs(v_cur - v_prev), abs(v_next - v_cur))
    return estimate, step * dv / (4 * v_cur) + margin / v_cur


def smooth_motion_order(times: list[float], red: list[float | None], blue: list[float | None],
                        margin: float = PIXEL_MARGIN) -> OrderCheck:
    """Tier 2: certify when the two linear estimates differ by more than their bounds."""
    if any(p is None for p in (*red, *blue)):
        return OrderCheck("unmeasurable", "input_object_not_measured")
    estimates = [linear_crossing(times, p, margin) for p in (red, blue)]
    if None in estimates:
        return OrderCheck("not_certified", "no_interior_crossing_interval")
    (t_red, b_red), (t_blue, b_blue) = estimates
    gap, bound = t_blue - t_red, b_red + b_blue
    if abs(gap) <= bound:
        return OrderCheck("not_certified", "gap_within_smooth_motion_bound", gap * 1000, bound * 1000)
    return OrderCheck("red_first" if gap > 0 else "blue_first", "gap_exceeds_bound",
                      gap * 1000, bound * 1000)


def point_crossing(fps: float, centers: list[Center], finish_x: float, radius: float,
                   direction: int, margin: float = PIXEL_MARGIN,
                   max_missing: int = 2, ambiguity_window: int = 3) -> tuple[float | None, str]:
    """Sub-frame crossing time read from an output clip, or a rejection reason."""
    progress = [progress_from_center(c.x, finish_x, radius, direction) for c in centers]
    measured = [(i, p) for i, p in enumerate(progress) if p is not None]
    if not _monotone([p for _, p in measured], margin):
        return None, "nonmonotonic_track"
    for (i, a), (j, b) in zip(measured, measured[1:]):
        if a < 0 <= b:
            if j - i - 1 > max_missing:
                return None, "crossing_inside_missing_frames"
            window = centers[max(0, i - ambiguity_window): j + ambiguity_window + 1]
            if any(c.status == "multiple_objects" for c in window):
                return None, "multiple_objects_near_crossing"
            return (i + (j - i) * -a / (b - a)) / fps, "accepted"
    return None, "no_crossing"
