"""
A fish as depth shows it, whatever it lies on or against: the table, a box, a block it is
propped on, partly over nothing. The model's outline of a white fish in a white-lined box
took in the box; depth tells the fish by its shape instead: a body standing out as a ridge
from what is on either side of it, along its length.

From a frame's depth, a top-down height map in {B} (HEIGHT_CELL cells). The highest part of
the model's outline is the fish's core (the most prominent thing the model saw); its long
axis is the body's. Along that axis, every STATION_STEP: the cross-section's peak near the
spine, what lies beside the body past its widest (a low percentile: one side may be a wall),
and the body's edges where the cross-section comes down to near that. The body runs on from
the core while stations stand out (prominence), and ends where they stop. No surface under
the fish is assumed; other fish the model outlined are left out (not what it lies beside).
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from rfp_vision.geometry import polygon_mask, to_frame

HEIGHT_CELL = 0.005  # m, the height map's cells
STATION_STEP = 0.01  # m between cross-sections along the body
CORE_SHARE = 0.6  # the core: the top 40% of the heights inside the model's outline
BESIDE = 0.08  # m past the body's widest where what lies beside it is measured
SIDE_SHARE = 0.35  # the body's edge: this share of its prominence above what is beside it
# (lower, the printed pectoral fins came and went from frame to frame)
RIDGE_DIP = 0.02  # m a cross-section may rise again going out from the spine (a fin's base)
SPINE_SHIFT = 0.02  # m the spine may move sideways from one station to the next (a bend)
END_SHARE = 0.3  # the body ends where it stands out less than this share of its median
GAP_STATIONS = 2  # stations that don't stand out the body may run on over (a fin, a hole)
GRID = 320  # depth samples across the region, at most


@dataclass
class DepthFish:
    outline_px: np.ndarray  # (n, 2) the outline in the image
    outline: np.ndarray  # (n, 3) its points in {B}, each where depth puts it
    thickness: float  # m: how far the body stands out from what is beside it (median)
    beside_z: float  # m: z in {B} of what lies beside the body (median over its length)
    tilt: float  # rad: the spine's slope along the body, end to end
    took_in: float  # share of the model's outline more than 3 cm off this body
    width: float  # m across the body at half its prominence, around its middle (no fins)


def fish_from_depth(frame, polygon, t_base_camera, settings, others=()) -> DepthFish | None:
    """The fish the model outlined, by its shape in depth (module docstring); None where
    depth can't tell (too little of it, no body standing out). `others`: the outlines (px)
    of the other fish the model saw, not what this one lies beside (_cloud)."""
    s = settings
    width_max = s.fish.width_range_m[1]
    length_max = s.fish.length_range_m[1]
    cloud = _cloud(frame, polygon, t_base_camera, s, width_max, others)
    if cloud is None:
        return None
    points, in_model = cloud
    origin = points[:, :2].min(axis=0) - 0.02
    shape = tuple(np.ceil((points[:, :2].max(axis=0) - origin) / HEIGHT_CELL).astype(int) + 2)
    cells = np.floor((points[:, :2] - origin) / HEIGHT_CELL).astype(int)
    flat = cells[:, 1] * shape[0] + cells[:, 0]
    height = np.full(shape[0] * shape[1], -np.inf)
    np.maximum.at(height, flat, points[:, 2])
    model = np.zeros(shape[0] * shape[1], bool)
    model[flat[in_model]] = True
    height = height.reshape(shape[1], shape[0]).astype(np.float32)  # rows: y, columns: x
    model = model.reshape(shape[1], shape[0])
    filled = cv2.dilate(height, np.ones((3, 3), np.uint8))  # cells between samples
    height = np.where(np.isfinite(height), height, filled)
    height[~np.isfinite(height)] = np.nan
    model = cv2.morphologyEx(model.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0

    inside = model & np.isfinite(height)
    if inside.sum() < 50:
        return None
    low, high = np.percentile(height[inside], (3, 97))
    if high - low < 0.03:
        return None
    core = (inside & (height > low + CORE_SHARE * (high - low))).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if count < 2:
        return None
    core = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rows, columns = np.nonzero(core)
    xy = np.column_stack([columns, rows]) * HEIGHT_CELL + origin + HEIGHT_CELL / 2
    middle = xy.mean(axis=0)
    _, _, axes = np.linalg.svd(xy - middle, full_matrices=False)
    along, across = axes[0], np.array([-axes[0][1], axes[0][0]])
    span = (xy - middle) @ along

    def sample(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        c = np.floor((x - origin[0]) / HEIGHT_CELL).astype(int)
        r = np.floor((y - origin[1]) / HEIGHT_CELL).astype(int)
        ok = (c >= 0) & (c < shape[0]) & (r >= 0) & (r < shape[1])
        values = np.full(x.shape, np.nan)
        values[ok] = height[r[ok], c[ok]]
        return values

    offsets = np.arange(-(width_max / 2 + BESIDE), width_max / 2 + BESIDE + 1e-9, HEIGHT_CELL)
    half = width_max / 2

    def station(at: float, spine: float, before):
        """(spine offset, peak z, beside z, left edge, right edge, (left, right) beside z) of
        the cross-section `at` along the body, or a reason it shows no body there. What lies
        beside it is taken on each side on its own: a propped fish may have a box's floor on
        one side and the table on the other."""
        base = middle + along * at
        profile = sample(base[0] + across[0] * offsets, base[1] + across[1] * offsets)
        near = np.abs(offsets - spine) <= SPINE_SHIFT
        if not np.isfinite(profile[near]).any():
            return "no depth at the spine"
        top = int(np.nanargmax(np.where(near, profile, np.nan)))
        peak, spine = float(profile[top]), float(offsets[top])
        levels = []
        for side, last in ((-1, before[0] if before else None), (1, before[1] if before else None)):
            away = (offsets - spine) * side
            band = profile[(away >= half) & (away <= half + BESIDE) & np.isfinite(profile)]
            levels.append(float(np.percentile(band, 20)) if len(band) >= 3 else last)
        if levels[0] is None and levels[1] is None:
            return "nothing measured beside it"
        levels = [
            level if level is not None else other for level, other in zip(levels, levels[::-1])
        ]
        beside = max(levels)  # what it surely stands out from
        rise = peak - beside
        if rise < s.outline_min_rise_m:
            return f"stands {rise * 1000:.0f} mm out"
        sides, tops, halves = [], [], []
        for direction, level in zip((-1, 1), levels):
            edge = level + max(SIDE_SHARE * (peak - level), s.outline_min_rise_m)
            k, last, lowest = top, top, peak
            while 0 <= k + direction < len(offsets):
                k += direction
                value = profile[k]
                if np.isfinite(value):
                    # one ridge: rising again past a dip is something else (a wall it lies
                    # against, another fish)
                    if value < edge or value > lowest + RIDGE_DIP:
                        break
                    lowest = min(lowest, value)
                    last = k
                elif abs(k - last) > 2:  # a hole wider than two cells: the edge was before it
                    break
            sides.append(float(offsets[last]))
            tops.append(float(profile[last]))
            span = profile[min(top, last) : max(top, last) + 1]
            halves.append(int(np.sum(np.nan_to_num(span, nan=-1.0) >= (peak + level) / 2)))
        if sides[1] - sides[0] > width_max + 0.02:
            return f"{(sides[1] - sides[0]) * 1000:.0f} mm wide"
        half_width = (halves[0] + halves[1] - 1) * HEIGHT_CELL
        return spine, peak, beside, sides[0], sides[1], tuple(levels), tuple(tops), half_width

    found = {}
    start, end = float(span.min()), float(span.max())
    for direction in (1, -1):
        at = 0.0 if direction == 1 else -STATION_STEP
        spine, levels, misses = 0.0, None, 0
        while abs(at) <= length_max:
            result = station(at, spine, levels)
            inside_core = start <= at <= end
            if isinstance(result, str):
                misses += 1
                if misses > GAP_STATIONS and not inside_core:
                    break
            else:
                misses = 0
                found[at] = result
                spine, levels = result[0], result[5]
            at += direction * STATION_STEP
    if len(found) < 5:
        return None
    # its ends where it stands out END_SHARE of its usual prominence: at a fixed few cm the
    # tapering tail's end moved 5 cm from frame to frame
    keys = sorted(found)
    rises = np.array([found[k][1] - found[k][2] for k in keys])
    strong = np.nonzero(rises >= END_SHARE * np.median(rises))[0]
    keys = keys[strong[0] : strong[-1] + 1]
    if len(keys) < 5:
        return None
    total = keys[-1] - keys[0]
    if total > length_max * 1.1:  # ran on along something else: keep the core's part
        keys = [k for k in keys if start - 0.05 <= k <= end + 0.05]
        if len(keys) < 5:
            return None
    # each edge as its neighbors along the body have it: a cross-section that ran onto a fin
    # or a floor sticks out of the rest
    lefts = _smoothed([found[k][3] for k in keys], 9, 0.01)
    rights = _smoothed([found[k][4] for k in keys], 9, 0.01)
    left = [middle + along * k + across * t for k, t in zip(keys, lefts)]
    right = [middle + along * k + across * t for k, t in zip(keys, rights)]
    outline_xy = np.array(left + right[::-1])
    peaks = np.array([found[k][1] for k in keys])
    besides = np.array([found[k][2] for k in keys])
    # where each edge is seen: the body's height there (placed lower, the head propped 30 cm
    # up was drawn 190 px toward the image's middle)
    edge_z = [found[k][6][0] for k in keys] + [found[k][6][1] for k in keys[::-1]]
    outline = np.column_stack([outline_xy, edge_z])
    camera = np.linalg.inv(t_base_camera)
    seen = to_frame(camera, outline)
    if (seen[:, 2] <= 0).any():
        return None
    px = frame.intrinsics.project(seen)
    tilt = math.atan2(abs(peaks[-1] - peaks[0]), max(keys[-1] - keys[0], 1e-6))
    # the model's outline away from this body (more than 3 cm): what else it took in
    body = polygon_mask((outline_xy - origin) / HEIGHT_CELL, model.shape)
    near_body = cv2.dilate(body, np.ones((13, 13), np.uint8)) > 0
    took_in = float((model & ~near_body).sum() / max(model.sum(), 1))
    return DepthFish(
        outline_px=px,
        outline=outline,
        thickness=float(np.median(peaks - besides)),
        beside_z=float(np.median(besides)),
        tilt=float(tilt),
        took_in=took_in,
        width=float(
            np.median([found[k][7] for k in keys[len(keys) // 3 : 2 * len(keys) // 3 + 1]])
        ),
    )


def _smoothed(values: list[float], size: int = 7, reach: float = 0.015) -> np.ndarray:
    """Each value, kept within `reach` of the running median of `size` around it."""
    values = np.asarray(values, float)
    half = size // 2
    padded = np.pad(values, half, mode="edge")
    median = np.array([np.median(padded[i : i + size]) for i in range(len(values))])
    return np.clip(values, median - reach, median + reach)


def _cloud(frame, polygon, t_base_camera, s, width_max, others=()):
    """((n, 3) points in {B} of the valid depth around the model's outline, (n,) whether
    each is inside it), or None. None where another fish the model outlined lies (unless that
    outline is mostly inside this one: the same fish twice): beside another fish as tall,
    the body seemed to end, and the tail lost put its middle 6-15 cm toward the head."""
    h, w = frame.depth.shape[:2]
    fx = frame.intrinsics.fx
    distance = max(float(np.median(frame.depth[frame.depth > 0])) if (frame.depth > 0).any()
                   else 0.5, 0.1)  # fmt: skip
    margin = round((width_max / 2 + BESIDE) * fx / distance)
    x0, y0 = np.maximum(np.floor(polygon.min(axis=0)).astype(int) - margin, 0)
    x1, y1 = np.minimum(np.ceil(polygon.max(axis=0)).astype(int) + margin + 1, (w, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    step = max(1, int(max(x1 - x0, y1 - y0)) // GRID)
    depth = frame.depth[y0:y1:step, x0:x1:step].astype(np.float32)
    depth = cv2.medianBlur(depth, 5)  # specks of noise off
    valid = (depth >= s.depth_range_m[0]) & (depth <= s.depth_range_m[1])
    inside = polygon_mask((polygon - (x0, y0)) / step, depth.shape).astype(bool)
    for other in others:
        theirs = polygon_mask((np.asarray(other, float) - (x0, y0)) / step, depth.shape) > 0
        if 2 * (theirs & inside).sum() < theirs.sum():
            valid &= inside | ~theirs
    if (valid & inside).sum() < 30:
        return None
    rows, columns = np.nonzero(valid)
    pixels = np.column_stack([x0 + columns * step, y0 + rows * step])
    points = to_frame(t_base_camera, frame.intrinsics.rays(pixels) * depth[valid][:, None])
    return points, inside[valid]
