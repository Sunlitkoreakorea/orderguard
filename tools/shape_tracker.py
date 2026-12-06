"""A second ball tracker that measures positions from the ball's outline, not from its colour blob.

The colour tracker (run_real_carom.track) finds, for each ball, the blob of pixels inside fixed hue /
saturation / value limits and takes the blob's centre. This tracker shares no code, threshold or
position with it:

  1. object image     how far every pixel is in RGB from the cloth colour (the median colour inside
                      the table outline); anything lying on the cloth is bright in this image. A pixel
                      that has the cloth's own colour, only darker, is a shadow and is set to zero
  2. outline          circles of ball size in that image (Hough transform on its edges)
  3. checks           the disc must be filled with object pixels and surrounded by enough cloth, and
                      its centre must lie on the table
  4. centre           the centre of the object pixels inside the circle
  5. which ball       no fixed colour limits: over one camera shot the circles' colour ratios
                      (green / red, blue / red) are counted over the circles that stand free on the
                      cloth, and the three most frequent groups are the three balls (a ball stands free
                      in nearly every frame; a hand is attached to an arm).
                      The group with the least green is red; of the other two, the one with more blue
                      is white and the other yellow
  6. size             a circle whose radius is far from the usual radius of that ball's circles in the
                      shot is dropped (a hand or a sleeve gives circles of any size)
  6b. blurred ball    a fast ball is smeared along its path and has no circular outline. In a frame
                      where a ball has no circle, a separate patch of object pixels is taken instead if
                      it is as wide as that ball, at most STREAK_LONG times as long, has cloth around
                      it, and its colour is that ball's colour with at most MAX_CLOTH_MIX of the cloth
                      colour mixed in (a smear lets the cloth show through). Its centre is the centre
                      of the patch
  7. motion           if several circles could be the same ball, the one nearest to where the ball
                      was heading; a jump of more than MAX_JUMP ball radii per frame is refused

It is used only as a second reference for scoring (tools/run_second_tracker.py).
"""
from __future__ import annotations

import cv2
import numpy as np

BALLS = ("white", "yellow", "red")
RADIUS = (8, 26)             # px, radius range searched; wide enough for both videos, so no per-video size is needed
OBJECT = 60.0                # RGB distance from the cloth colour above which a pixel is "not cloth"
SHADOW = 0.97                # a darker pixel whose colour direction matches the cloth's this closely (cosine) is a shadow
EDGE, VOTES = 120, 14        # Hough: upper Canny threshold on the object image, votes a circle needs
MIN_FILL = 0.75              # share of the inner disc (0.8 r) that must be object pixels
RING = (3, 7)                # px outside the circle: the band that must contain cloth
MIN_RING_CLOTH = 0.5         # share of that band that must not be object pixels
FREE_RING = 0.85             # with this much cloth around it a circle "stands free"; only such circles define the colour groups
CENTRE_REACH = 1.3           # the centre is taken over object pixels within this many radii
CORE = 0.6                   # the colour is read inside this share of the radius
BIN = 0.05                   # width of the cells in which colour ratios are counted
GROUP_REACH = 0.10           # a circle belongs to a colour group if both ratios are within this of the group's centre
RADIUS_BAND = (0.75, 1.35)   # allowed radius, as a share of the usual radius of that ball in the shot
STREAK_AREA = (150, 8000)    # px, size of a patch that may be a blurred ball (checked against the ball's radius later)
STREAK_WIDE = (0.7, 1.3)     # half-width of the patch across its long direction, as a share of the ball's usual radius
STREAK_LONG = 3.5            # the patch may be this many times longer than wide
MAX_CLOTH_MIX = 0.3          # share of cloth colour that may be mixed into a blurred ball's colour
MAX_JUMP = 4.0               # ball radii per dense frame


def cloth_colour(frame: np.ndarray, area: np.ndarray) -> np.ndarray:
    return np.median(frame[area].reshape(-1, 3), axis=0).astype(np.float32)


def object_image(frame: np.ndarray, area: np.ndarray) -> np.ndarray:
    """RGB distance of every pixel from the cloth colour; zero on shadows (the cloth's colour, only darker)."""
    cloth = cloth_colour(frame, area)
    f = frame.astype(np.float32)
    dist = np.linalg.norm(f - cloth, axis=2)
    size = np.linalg.norm(f, axis=2)
    alike = (f @ cloth) / (np.maximum(size, 1.0) * float(np.linalg.norm(cloth)))
    dist[(alike > SHADOW) & (size < float(np.linalg.norm(cloth)))] = 0.0
    return dist


def _disc(shape: tuple[int, int], x: float, y: float, r_in: float, r_out: float):
    """Boolean window, its bounds and pixel coordinates for the band r_in <= distance < r_out around (x, y)."""
    x0, x1 = max(int(x - r_out) - 1, 0), min(int(x + r_out) + 2, shape[1])
    y0, y1 = max(int(y - r_out) - 1, 0), min(int(y + r_out) + 2, shape[0])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    return (d >= r_in) & (d < r_out), (y0, y1, x0, x1), xx, yy


def patches(frame: np.ndarray, dist: np.ndarray, area: np.ndarray) -> list[dict]:
    """Separate patches of object pixels on the table that could be a blurred ball: centre, half-width, half-length, colour ratios."""
    solid = (dist > OBJECT) & area
    count, labels, stats, centres = cv2.connectedComponentsWithStats(solid.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, count):
        if not STREAK_AREA[0] <= stats[k, cv2.CC_STAT_AREA] <= STREAK_AREA[1]:
            continue
        x0, y0, w, h = (int(stats[k, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        own = labels[y0:y0 + h, x0:x0 + w] == k
        yy, xx = np.nonzero(own)
        spread = np.linalg.eigvalsh(np.cov(np.vstack([xx, yy])))            # a uniform disc of radius r has spread r^2 / 4
        wide, long = 2.0 * float(np.sqrt(max(spread[0], 1e-6))), 2.0 * float(np.sqrt(max(spread[1], 1e-6)))
        pad = RING[1]
        Y0, Y1, X0, X1 = max(y0 - pad, 0), min(y0 + h + pad, dist.shape[0]), max(x0 - pad, 0), min(x0 + w + pad, dist.shape[1])
        me = labels[Y0:Y1, X0:X1] == k
        around = cv2.dilate(me.astype(np.uint8), np.ones((2 * RING[1] + 1, 2 * RING[1] + 1), np.uint8)).astype(bool)             & ~cv2.dilate(me.astype(np.uint8), np.ones((2 * RING[0] + 1, 2 * RING[0] + 1), np.uint8)).astype(bool)
        if not around.any() or (dist[Y0:Y1, X0:X1][around] <= OBJECT).mean() < MIN_RING_CLOTH:
            continue
        strong = own & (dist[y0:y0 + h, x0:x0 + w] >= np.median(dist[y0:y0 + h, x0:x0 + w][own]))     # the less smeared half
        red, green, blue = (float(v) for v in frame[y0:y0 + h, x0:x0 + w][strong].mean(axis=0))
        out.append({"x": float(centres[k][0]), "y": float(centres[k][1]), "wide": wide, "long": long, "rgb": (red, green, blue)})
    return out


def cloth_mix(rgb, cloth, centre) -> float | None:
    """Smallest share of cloth colour which, taken out of rgb, leaves the colour ratios of a group (None: no share up to the limit does)."""
    for share in np.arange(0.0, MAX_CLOTH_MIX + 1e-9, 0.05):
        red, green, blue = ((v - share * c) / (1.0 - share) for v, c in zip(rgb, cloth))
        if red > 1.0 and max(abs(green / red - centre[0]), abs(blue / red - centre[1])) <= GROUP_REACH:
            return float(share)
    return None


def detect(frame: np.ndarray, area: np.ndarray) -> dict:
    dist = object_image(frame, area)
    return {"circles": circles(frame, area, dist), "patches": patches(frame, dist, area), "cloth": cloth_colour(frame, area)}


def circles(frame: np.ndarray, area: np.ndarray, dist: np.ndarray | None = None) -> list[dict]:
    """Ball-like circles of one frame: centre, radius and the colour ratios inside."""
    dist = object_image(frame, area) if dist is None else dist
    img = cv2.GaussianBlur(np.clip(dist, 0, 255).astype(np.uint8), (5, 5), 1.2)
    found = cv2.HoughCircles(img, cv2.HOUGH_GRADIENT, dp=1, minDist=RADIUS[0] * 1.6, param1=EDGE, param2=VOTES,
                             minRadius=RADIUS[0], maxRadius=RADIUS[1])
    out = []
    solid = dist > OBJECT
    for x, y, r in ([] if found is None else found[0]):
        if not (0 <= int(round(y)) < area.shape[0] and 0 <= int(round(x)) < area.shape[1]) or not area[int(round(y)), int(round(x))]:
            continue
        inner, (y0, y1, x0, x1), _, _ = _disc(dist.shape, x, y, 0, 0.8 * r)
        if not inner.any() or solid[y0:y1, x0:x1][inner].mean() < MIN_FILL:
            continue
        band, (y0, y1, x0, x1), _, _ = _disc(dist.shape, x, y, r + RING[0], r + RING[1])
        if not band.any() or (~solid[y0:y1, x0:x1])[band].mean() < MIN_RING_CLOTH:
            continue
        ring = float((~solid[y0:y1, x0:x1])[band].mean())
        reach, (y0, y1, x0, x1), xx, yy = _disc(dist.shape, x, y, 0, CENTRE_REACH * r)
        w = reach & solid[y0:y1, x0:x1]
        if w.sum() < 20:
            continue
        cx, cy = float(xx[w].mean()), float(yy[w].mean())
        core, (y0, y1, x0, x1), _, _ = _disc(dist.shape, cx, cy, 0, CORE * r)
        if not core.any():
            continue
        red, green, blue = (float(v) for v in frame[y0:y1, x0:x1][core].mean(axis=0))
        out.append({"x": cx, "y": cy, "r": float(r), "ring": ring, "green": green / max(red, 1.0), "blue": blue / max(red, 1.0)})
    return out


def colour_groups(found: list[list[dict]]) -> dict | None:
    """Centres (green / red, blue / red) of the three most frequent colour groups over one camera shot, named."""
    ratios = np.array([(c["green"], c["blue"]) for frame in found for c in frame if c["ring"] >= FREE_RING])
    if len(ratios) < 3:
        return None
    left = np.ones(len(ratios), bool)
    centres = []
    for _ in range(3):
        if not left.any():
            return None
        cells, counts = np.unique(np.floor(ratios[left] / BIN).astype(int), axis=0, return_counts=True)
        centre = (cells[counts.argmax()] + 0.5) * BIN
        for _ in range(5):                                # settle on the middle of the group around the fullest cell
            near = left & (np.abs(ratios - centre).max(axis=1) <= GROUP_REACH)
            centre = np.median(ratios[near], axis=0)
        centres.append(centre)
        left &= np.abs(ratios - centre).max(axis=1) > 0.3                 # the next group must lie clearly apart
    centres.sort(key=lambda c: c[0])
    red, a, b = centres
    white, yellow = (a, b) if a[1] > b[1] else (b, a)
    return {"white": white, "yellow": yellow, "red": red}


def name_circles(found: list[list[dict]], groups: dict | None) -> None:
    for frame in found:
        for c in frame:
            c["ball"] = None
            if groups is None:
                continue
            gaps = {b: max(abs(c["green"] - g[0]), abs(c["blue"] - g[1])) for b, g in groups.items()}
            best = min(gaps, key=gaps.get)
            if gaps[best] <= GROUP_REACH:
                c["ball"] = best
    for b in BALLS:                                        # drop circles of an unusual size for that ball
        radii = [c["r"] for frame in found for c in frame if c["ball"] == b]
        if radii:
            usual = float(np.median(radii))
            for frame in found:
                for c in frame:
                    if c["ball"] == b and not RADIUS_BAND[0] * usual <= c["r"] <= RADIUS_BAND[1] * usual:
                        c["ball"] = None


def add_blurred(found: list[list[dict]], loose: list[list[dict]], cloths: list, groups: dict | None) -> int:
    """In frames where a ball has no circle, take a patch that fits that ball (see 6b). Returns how many were taken."""
    if groups is None:
        return 0
    usual = {b: [c["r"] for frame in found for c in frame if c["ball"] == b] for b in BALLS}
    usual = {b: float(np.median(v)) for b, v in usual.items() if v}
    taken = 0
    for frame, spots, cloth in zip(found, loose, cloths):
        for b in usual:
            if any(c["ball"] == b for c in frame):
                continue
            fits = [s for s in spots
                    if STREAK_WIDE[0] * usual[b] <= s["wide"] <= STREAK_WIDE[1] * usual[b] and s["long"] <= STREAK_LONG * s["wide"]
                    and cloth_mix(s["rgb"], cloth, groups[b]) is not None
                    and not any(c["ball"] and np.hypot(c["x"] - s["x"], c["y"] - s["y"]) < usual[b] for c in frame)]
            for s in fits:
                frame.append({"x": s["x"], "y": s["y"], "r": s["wide"], "ball": b, "blurred": True})
                taken += 1
    return taken


def link(found: list[list[dict]], step: float = 1.0) -> np.ndarray:
    pos = np.full((len(found), len(BALLS), 2), np.nan)
    named = [c["r"] for frame in found for c in frame if c["ball"]]
    reach = MAX_JUMP * (float(np.median(named)) if named else 0.0) * step
    last = [None] * len(BALLS)            # (frame index, position) of the last sighting, and of the one before it
    before = [None] * len(BALLS)
    for i, frame in enumerate(found):
        for j, b in enumerate(BALLS):
            cands = [c for c in frame if c["ball"] == b]
            if not cands:
                continue
            if last[j] is None:
                c = max(cands, key=lambda c: c["r"])
            else:
                gap = i - last[j][0]
                aim = np.array(last[j][1])
                if before[j] is not None and last[j][0] - before[j][0] == 1:
                    aim = aim + (np.array(last[j][1]) - np.array(before[j][1])) * gap      # where it was heading
                c = min(cands, key=lambda c: np.hypot(c["x"] - aim[0], c["y"] - aim[1]))
                if np.hypot(c["x"] - last[j][1][0], c["y"] - last[j][1][1]) > reach * gap:
                    continue
            pos[i, j] = (c["x"], c["y"])
            before[j], last[j] = last[j], (i, (c["x"], c["y"]))
    return pos


def track_shot(frames, area: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, dict]:
    """Centres (n, 3, 2) of the white, yellow and red balls over one camera shot (NaN = not found), from outlines,
    and what the tracker settled on for this shot (colour groups, usual radius, how many blurred balls it took)."""
    seen = [detect(f, area) for f in frames]
    found = [d["circles"] for d in seen]
    groups = colour_groups(found)
    name_circles(found, groups)
    radii = [c["r"] for frame in found for c in frame if c["ball"]]
    blurred = add_blurred(found, [d["patches"] for d in seen], [d["cloth"] for d in seen], groups)
    pos = link(found, step)
    info = {"frames": len(seen), "colour_groups": None if groups is None else {b: [round(float(v), 3) for v in g] for b, g in groups.items()},
            "usual_radius": float(np.median(radii)) if radii else None, "blurred_taken": int(blurred),
            "found": {b: int((~np.isnan(pos[:, j, 0])).sum()) for j, b in enumerate(BALLS)}}
    return pos, info


def track(frames, area: np.ndarray, step: float = 1.0) -> np.ndarray:
    return track_shot(frames, area, step)[0]
