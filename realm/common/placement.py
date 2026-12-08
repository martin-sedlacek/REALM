"""Collision-free placement of object footprints inside a spawn rectangle (pure numpy).

``bounding_box`` is an env-frame AABB EXTENT, never half-sizes; ``position[2]`` is the AABB centre resting on
the surface. The draw order is the specification: ``rng.shuffle`` of the objects to place, then per object
and attempt ``rng.uniform`` for x then y; on exhaustion the fallbacks in order (the spawn rectangle at
PLACEMENT_FALLBACK_SEPARATION, then the ``support`` at the normal and the fallback gap); none fits:
``PlacementError``, never a blind placement.
"""
from __future__ import annotations

import numpy as np

from realm.common import plan_math as pm
from realm.config.shared import (
    DEFAULT_BBOX_EXTENT,
    DISTRACTOR_MAX_DIM,
    PLACEMENT_FALLBACK_SEPARATION,
    PLACEMENT_MIN_SEPARATION,
    SUPPORT_AXIS_TOLERANCE_DEG,
    SUPPORT_EDGE_MARGIN,
)


class PlacementError(ValueError):
    """The sampler found no free, fully supported spot for an object; the plan must not be built."""


class Top:
    """The usable top of a support in the env frame; ``bounds`` ``(x_min, x_max, y_min, y_max)``, ``tuple(top)``.

A round top (``radius``) or one turned off the env axes (``half``, ``yaw`` rad) is less than its bounds."""

    def __init__(self, bounds, centre=None, radius=None, half=None, yaw=0.0):
        self.bounds = tuple(float(v) for v in bounds)
        self.centre = None if radius is None and half is None else (float(centre[0]), float(centre[1]))
        self.radius = None if radius is None else float(radius)
        self.half = None if half is None else (float(half[0]), float(half[1]))
        self.yaw = float(yaw)

    @property
    def round(self) -> bool:
        return self.radius is not None

    @property
    def turned(self) -> bool:
        return self.half is not None

    @property
    def shaped(self) -> bool:
        "Whether the top is less than its bounds: a disc or a turned rectangle."
        return self.round or self.turned

    @property
    def empty(self) -> bool:
        x0, x1, y0, y1 = self.bounds
        return (x0 >= x1 or y0 >= y1 or (self.round and self.radius <= 0)
                or (self.turned and min(self.half) <= 0))

    def clipped(self, x_min, x_max, y_min, y_max) -> Top:
        "The same top with its bounds cut to the rectangle."
        x0, x1, y0, y1 = self.bounds
        return Top((max(x0, x_min), min(x1, x_max), max(y0, y_min), min(y1, y_max)), self.centre, self.radius,
                   self.half, self.yaw)

    def whole(self) -> Top:
        "A round or turned top without the clipping of its bounds: the disc / the turned rectangle itself."
        cx, cy = self.centre
        rx, ry = (self.radius, self.radius) if self.round else self._across(*self.half)
        return Top((cx - rx, cx + rx, cy - ry, cy + ry), self.centre, self.radius, self.half, self.yaw)

    def _across(self, half_width, half_depth):
        """Half extent of a box of those half sides along the other frame's axes (env <-> the turned top's own)."""
        c, s = abs(pm.cos(self.yaw)), abs(pm.sin(self.yaw))
        return half_width * c + half_depth * s, half_width * s + half_depth * c

    def own(self, x, y):
        "``(u, v)``: the env point in a turned top's own frame (origin at its centre, axes along its sides)."
        dx, dy = np.asarray(x, float) - self.centre[0], np.asarray(y, float) - self.centre[1]
        c, s = pm.cos(self.yaw), pm.sin(self.yaw)
        return dx * c + dy * s, dy * c - dx * s

    def env(self, u, v):
        "The inverse of ``own``: a point of the turned top's own frame in the env frame."
        c, s = pm.cos(self.yaw), pm.sin(self.yaw)
        return float(self.centre[0] + u * c - v * s), float(self.centre[1] + u * s + v * c)

    def centre_half(self, half_width, half_depth):
        """Half sides, own axes, of the centres where a footprint has all four corners on the top (negative: none)."""
        fu, fv = self._across(half_width, half_depth)
        return self.half[0] - fu, self.half[1] - fv

    def holds(self, x, y, half_width=0.0, half_depth=0.0, tol=0.0):
        """Whether the axis-aligned footprint at ``(x, y)`` (arrays allowed) lies on the top, ``tol`` past its edge."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        x0, x1, y0, y1 = self.bounds
        held = ((x - half_width >= x0 - tol) & (x + half_width <= x1 + tol)
                & (y - half_depth >= y0 - tol) & (y + half_depth <= y1 + tol))
        if self.round:
            far_x = np.abs(x - self.centre[0]) + half_width      # the corner farthest from the centre
            far_y = np.abs(y - self.centre[1]) + half_depth
            held = held & (far_x * far_x + far_y * far_y <= (self.radius + tol) ** 2)
        elif self.turned:
            u, v = self.own(x, y)                                # the corner farthest along each own axis
            au, av = self.centre_half(half_width, half_depth)
            held = held & (np.abs(u) <= au + tol) & (np.abs(v) <= av + tol)
        return bool(held) if np.ndim(held) == 0 else held

    def __iter__(self):
        return iter(self.bounds)

    def __getitem__(self, i):
        return self.bounds[i]

    def __len__(self):
        return 4

    def __repr__(self):
        shape = ""
        if self.round:
            shape = f"disc r={self.radius:.3f} at ({self.centre[0]:.3f}, {self.centre[1]:.3f}), "
        elif self.turned:
            shape = (f"rectangle {2 * self.half[0]:.3f} x {2 * self.half[1]:.3f} at ({self.centre[0]:.3f}, "
                     f"{self.centre[1]:.3f}) turned {np.degrees(self.yaw):.1f} deg, ")
        return "Top(" + shape + "x {:.3f}..{:.3f}, y {:.3f}..{:.3f})".format(*self.bounds)


def off_axes(yaw_deg, tolerance_deg=SUPPORT_AXIS_TOLERANCE_DEG) -> bool:
    """Whether ``yaw_deg`` is more than ``tolerance_deg`` from 0 / 90 / 180 / 270 deg (a turned top)."""
    return abs((float(yaw_deg) + 45.0) % 90.0 - 45.0) > tolerance_deg


def support_top(surface_centre, top_extent, margin=0.0, disc=False, yaw=None) -> Top:
    """The top inset by ``margin``: ``disc`` the inscribed disc; with ``yaw`` [rad] ``top_extent`` is in the
table's own frame and the inset is taken there."""
    c, e = [float(v) for v in surface_centre], [float(v) for v in top_extent]
    if disc:
        r = min(e[0], e[1]) / 2 - margin
        return Top((c[0] - r, c[0] + r, c[1] - r, c[1] + r), c[:2], r)
    if yaw is not None:
        return Top((0.0, 0.0, 0.0, 0.0), c[:2], half=(e[0] / 2 - margin, e[1] / 2 - margin), yaw=yaw).whole()
    return Top((c[0] - e[0] / 2 + margin, c[0] + e[0] / 2 - margin, c[1] - e[1] / 2 + margin, c[1] + e[1] / 2 - margin))


def support_region(spawn_bbox, surface_centre, surface_extent, margin=SUPPORT_EDGE_MARGIN, grow=None,
                   z_tol=0.01, disc=False, yaw=None):
    """``(region, support)``: the spawn bbox clipped to the usable top, and that top (a ``Top``).

A spawn bbox off the top (height off by more than ``z_tol``, or missing it) gives the whole usable top as
region; an empty usable top gives ``(None, None)``."""
    top = float(surface_centre[2]) + float(surface_extent[2]) / 2
    support = support_top(surface_centre, surface_extent, margin, disc, yaw)
    if support.empty:
        return None, None
    b = spawn_bbox
    region = support.clipped(b["x_min"], b["x_max"], b["y_min"], b["y_max"])
    z = b["z"]   # the task's surface height: what the authored objects stand at
    if abs(b["z"] - top) > z_tol or region.empty:
        region, z = support, top
    if grow is not None:
        grown = support.clipped(b["x_min"] - grow, b["x_max"] + grow, b["y_min"] - grow, b["y_max"] + grow)
        if not grown.empty:
            support = grown
    region = {"x_min": region[0], "x_max": region[1], "y_min": region[2], "y_max": region[3], "z": z}
    return region, support


def _half_footprint(cfg):
    return cfg["bounding_box"][0] / 2.0, cfg["bounding_box"][1] / 2.0


def _partition_configs(obj_cfg, main_object_names, objects_to_skip, maximum_dim):
    """(placed footprints, objects to place); a skipped object's footprint is a shrunk COPY of its extent."""
    placed_objects_info = []
    objects_to_randomly_place = []

    for i, cfg in enumerate(obj_cfg):
        if cfg["name"] in main_object_names:
            if cfg.get("bounding_box") is None or cfg.get("position") is None:
                raise KeyError(
                    f"main object '{cfg['name']}' needs 'position' and 'bounding_box' before placement")
            placed_objects_info.append((cfg["position"][0], cfg["position"][1], *_half_footprint(cfg)))
        elif cfg["name"] in objects_to_skip:
            extent = np.array(cfg["bounding_box"] if cfg.get("bounding_box") is not None
                              else DEFAULT_BBOX_EXTENT, dtype=float)
            max_dim = float(np.max(extent))
            new_scale_factor = maximum_dim / max_dim if max_dim > 0 else 1.0
            if new_scale_factor < 1.0:
                extent = extent * new_scale_factor
            if cfg.get("position") is None or len(cfg["position"]) < 2:
                continue
            placed_objects_info.append(
                (cfg["position"][0], cfg["position"][1], extent[0] / 2.0, extent[1] / 2.0))
        else:
            objects_to_randomly_place.append((cfg, i))

    return placed_objects_info, objects_to_randomly_place


def _collides(x, y, placed, half_width, half_depth, min_separation):
    return any(abs(x - px) < half_width + phw + min_separation and abs(y - py) < half_depth + phd + min_separation
               for px, py, phw, phd in placed)


#: Boundary candidates sit this far inside a boundary, so rounding cannot put them on the wrong side.
_HAIR = 1e-9


def _centre_bounds(xmin, xmax, ymin, ymax, half_width, half_depth):
    "``(lo, hi)``: the corners of the rectangle of centres whose footprint lies inside the rectangle."
    return (xmin + half_width, ymin + half_depth), (xmax - half_width, ymax - half_depth)


def _edge_coordinates(placed, half_width, half_depth, lo, hi, min_separation, at):
    """Candidate x and y of the nearest free centre: ``at``'s (clipped), centre-rectangle sides, grown faces."""
    xs = {min(max(float(at[0]), lo[0]), hi[0]), lo[0], hi[0]}
    ys = {min(max(float(at[1]), lo[1]), hi[1]), lo[1], hi[1]}
    for px, py, phw, phd in placed:
        gap_x, gap_y = half_width + phw + min_separation + _HAIR, half_depth + phd + min_separation + _HAIR
        xs.update(v for v in (px - gap_x, px + gap_x) if lo[0] <= v <= hi[0])
        ys.update(v for v in (py - gap_y, py + gap_y) if lo[1] <= v <= hi[1])
    return xs, ys


def _closest_allowed(X, Y, placed, half_width, half_depth, lo, hi, min_separation, at, top):
    """The candidate closest to ``at`` on ``top``, inside ``lo``..``hi`` and clear, or None; ties: smaller (x, y)."""
    ok = top.holds(X, Y, half_width, half_depth) & (lo[0] <= X) & (hi[0] >= X) & (lo[1] <= Y) & (hi[1] >= Y)
    for px, py, phw, phd in placed:
        ok &= ~((np.abs(X - px) < half_width + phw + min_separation) & (np.abs(Y - py) < half_depth + phd + min_separation))
    if not ok.any():
        return None
    X, Y = X[ok], Y[ok]
    d2 = np.round((X - at[0]) ** 2 + (Y - at[1]) ** 2, 12)
    i = np.lexsort((Y, X, d2))[0]
    return float(X[i]), float(Y[i])


def _sample_free_position(rng, placed, half_width, half_depth,
                          xmin, xmax, ymin, ymax, min_separation, max_attempts, top=None):
    for _ in range(max_attempts):
        x_center = rng.uniform(xmin + half_width, xmax - half_width)
        y_center = rng.uniform(ymin + half_depth, ymax - half_depth)
        if top is not None and not top.holds(x_center, y_center, half_width, half_depth):
            continue   # inside the rectangle, past the edge of the round / turned top

        if not _collides(x_center, y_center, placed, half_width, half_depth, min_separation):
            return x_center, y_center
    return None


def get_non_colliding_positions_for_objects(
        xmin, xmax, ymin, ymax, z, obj_cfg, rng,
        main_object_names,
        min_separation=PLACEMENT_MIN_SEPARATION,
        max_attempts_per_object=2500,
        objects_to_skip=None,
        maximum_dim=DISTRACTOR_MAX_DIM,
        support=None,
):
    """Write a free ``position`` into every cfg neither main nor skipped; ``z`` is the SURFACE height.

``support`` takes what the spawn rectangle cannot; a round or turned ``Top`` also rejects off-top draws (the
draws are spent). Marks ``"overflow"`` / ``"tight"``; raises ``PlacementError`` when an object fits nowhere."""
    if objects_to_skip is None:
        objects_to_skip = []

    placed_objects_info, objects_to_randomly_place = _partition_configs(
        obj_cfg, main_object_names, objects_to_skip, maximum_dim)

    rng.shuffle(objects_to_randomly_place)

    # the disc / the turned rectangle alone: each rung draws in its own rectangle, as on a rectangular top
    disc = support.whole() if isinstance(support, Top) and support.shaped else None
    fallbacks = [((xmin, xmax, ymin, ymax), PLACEMENT_FALLBACK_SEPARATION, False)]
    if support is not None:
        fallbacks.append((tuple(support), min_separation, True))
        fallbacks.append((tuple(support), PLACEMENT_FALLBACK_SEPARATION, True))
    for cfg, original_idx in objects_to_randomly_place:
        if cfg.get("bounding_box") is None:
            cfg["bounding_box"] = list(DEFAULT_BBOX_EXTENT)
        half_width, half_depth = _half_footprint(cfg)
        z_center = z + cfg["bounding_box"][2] / 2.0

        position = None
        if xmax - xmin >= 2 * half_width and ymax - ymin >= 2 * half_depth:   # else straight to the fallbacks
            position = _sample_free_position(rng, placed_objects_info, half_width, half_depth,
                                             xmin, xmax, ymin, ymax, min_separation,
                                             max_attempts_per_object, disc)
        overflow = tight = False
        for (fx0, fx1, fy0, fy1), separation, outside in fallbacks:
            if position is not None:
                break
            if fx1 - fx0 < 2 * half_width or fy1 - fy0 < 2 * half_depth:
                continue
            position = _sample_free_position(rng, placed_objects_info, half_width, half_depth,
                                             fx0, fx1, fy0, fy1, separation, max_attempts_per_object, disc)
            overflow = outside and position is not None
            tight = not outside and position is not None
        if position is not None:
            x_center, y_center = position
            placed_objects_info.append((x_center, y_center, half_width, half_depth))
            obj_cfg[original_idx]["position"] = [float(x_center), float(y_center), float(z_center)]
            if overflow:
                obj_cfg[original_idx]["overflow"] = True
            if tight:
                obj_cfg[original_idx]["tight"] = True
        else:
            tried = [f"spawn rectangle ({xmin:.3f}..{xmax:.3f}, {ymin:.3f}..{ymax:.3f})"] + [
                f"{'the support' if outside else 'the spawn rectangle'} at a {separation * 100:.0f} cm gap"
                for _, separation, outside in fallbacks]
            raise PlacementError(
                f"no free spot for {cfg['name']!r} (footprint {2 * half_width:.3f} x {2 * half_depth:.3f} m) "
                f"among {len(placed_objects_info)} placed footprints after {max_attempts_per_object} "
                f"draws in each of: {'; '.join(tried)}")

    return obj_cfg


def place_within(spawn_bbox, obj_cfg, rng, **kwargs):
    """The placement over ``spawn_bbox``: an EnvSpec dict or ``(xmin, xmax, ymin, ymax, z)``."""
    if isinstance(spawn_bbox, dict):
        xmin, xmax = spawn_bbox["x_min"], spawn_bbox["x_max"]
        ymin, ymax, z = spawn_bbox["y_min"], spawn_bbox["y_max"], spawn_bbox["z"]
    else:
        xmin, xmax, ymin, ymax, z = spawn_bbox
    return get_non_colliding_positions_for_objects(
        xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, z=z, obj_cfg=obj_cfg, rng=rng, **kwargs)


def nearest_free_position(placed, half_width, half_depth, xmin, xmax, ymin, ymax, min_separation, at, top=None):
    """The free centre closest to ``at`` for the footprint in the rectangle, ``min_separation`` clear, or None.

Exact, no draws: every pair of ``at``'s (clipped) coordinates and free-set edges is tried; ties: smaller (x, y)."""
    if top is not None and top.round:
        return _nearest_on_disc(placed, half_width, half_depth, xmin, xmax, ymin, ymax, min_separation, at, top)
    if top is not None and top.turned:
        return _nearest_on_turned(placed, half_width, half_depth, xmin, xmax, ymin, ymax, min_separation, at, top)
    lo, hi = _centre_bounds(xmin, xmax, ymin, ymax, half_width, half_depth)
    if lo[0] > hi[0] or lo[1] > hi[1]:
        return None
    xs, ys = _edge_coordinates(placed, half_width, half_depth, lo, hi, min_separation, at)
    best = None
    for x in sorted(xs):
        for y in sorted(ys):
            if _collides(x, y, placed, half_width, half_depth, min_separation):
                continue
            d = (x - at[0]) ** 2 + (y - at[1]) ** 2
            if best is None or d < best[0] - 1e-12:
                best = (d, x, y)
    return None if best is None else (float(best[1]), float(best[2]))


#: Spacing (m) of the search grid ``_nearest_on_disc`` lays over a round top.
DISC_SEARCH_GRID_M = 0.0025


def _nearest_on_disc(placed, half_width, half_depth, xmin, xmax, ymin, ymax, min_separation, at, top):
    """``nearest_free_position`` on a round ``top``, no draws: exact candidates plus a ``DISC_SEARCH_GRID_M`` grid,
which bounds the error where a neighbour and the rim constrain the spot together; ties: smaller (x, y)."""
    lo, hi = _centre_bounds(xmin, xmax, ymin, ymax, half_width, half_depth)
    if lo[0] > hi[0] or lo[1] > hi[1]:
        return None
    cx, cy, r = top.centre[0], top.centre[1], top.radius
    xs, ys = _edge_coordinates(placed, half_width, half_depth, lo, hi, min_separation, at)
    points = [(x, y) for x in xs for y in ys]
    shrink = 1 - _HAIR   # rim candidates sit a hair inside
    for sx in (-1, 1):
        for sy in (-1, 1):
            ox, oy = cx + sx * half_width, cy + sy * half_depth      # one of the four shifted discs
            d = float(np.hypot(at[0] - ox, at[1] - oy))
            if d > r:
                points.append((ox + (at[0] - ox) * r * shrink / d, oy + (at[1] - oy) * r * shrink / d))
    for x in xs:   # the rim on each edge line: |x - cx| + hw and |y - cy| + hd on the circle
        reach = r * r - (abs(x - cx) + half_width) ** 2
        if reach >= half_depth ** 2:
            points += [(x, cy + s * (np.sqrt(reach) - half_depth) * shrink) for s in (-1, 1)]
    for y in ys:
        reach = r * r - (abs(y - cy) + half_depth) ** 2
        if reach >= half_width ** 2:
            points += [(cx + s * (np.sqrt(reach) - half_width) * shrink, y) for s in (-1, 1)]
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + DISC_SEARCH_GRID_M / 2, DISC_SEARCH_GRID_M),
                         np.arange(lo[1], hi[1] + DISC_SEARCH_GRID_M / 2, DISC_SEARCH_GRID_M), indexing="ij")
    X = np.concatenate([np.array([p[0] for p in points], float), gx.ravel()])
    Y = np.concatenate([np.array([p[1] for p in points], float), gy.ravel()])
    return _closest_allowed(X, Y, placed, half_width, half_depth, lo, hi, min_separation, at, top)


def _nearest_on_turned(placed, half_width, half_depth, xmin, xmax, ymin, ymax, min_separation, at, top):
    """``nearest_free_position`` on a turned ``top``: exact, no draws (projections onto, and meets of, the
bounding lines); ties: smaller (x, y)."""
    lo, hi = _centre_bounds(xmin, xmax, ymin, ymax, half_width, half_depth)
    au, av = top.centre_half(half_width, half_depth)
    if lo[0] > hi[0] or lo[1] > hi[1] or au < 0 or av < 0:
        return None
    au, av = au * (1 - _HAIR), av * (1 - _HAIR)   # candidates on a turned side sit a hair inside
    xs, ys = _edge_coordinates(placed, half_width, half_depth, lo, hi, min_separation, at)
    points = [(x, y) for x in xs for y in ys] + [(float(at[0]), float(at[1]))]
    u0, v0 = (float(w) for w in top.own(at[0], at[1]))
    cu, cv = min(max(u0, -au), au), min(max(v0, -av), av)
    if (cu, cv) != (u0, v0):                                                   # off the turned rectangle (else ``at``
        points.append(top.env(cu, cv))                                         # itself is tried, bit for bit): straight in
    points += [top.env(su * au, sv * av) for su in (-1, 1) for sv in (-1, 1)]  # the corners of the turned rectangle
    points += [top.env(su * au, v0) for su in (-1, 1)] + [top.env(u0, sv * av) for sv in (-1, 1)]   # onto each side's line
    c, s = pm.cos(top.yaw), pm.sin(top.yaw)
    cx, cy = top.centre
    # where an axis line (x or y constant) meets a turned side: u = dx c + dy s = +-au, v = dy c - dx s = +-av
    for x in xs:
        dx = x - cx
        if abs(s) > 1e-12:
            points += [(x, cy + (k - dx * c) / s) for k in (-au, au)]
        if abs(c) > 1e-12:
            points += [(x, cy + (k + dx * s) / c) for k in (-av, av)]
    for y in ys:
        dy = y - cy
        if abs(c) > 1e-12:
            points += [(cx + (k - dy * s) / c, y) for k in (-au, au)]
        if abs(s) > 1e-12:
            points += [(cx + (dy * c - k) / s, y) for k in (-av, av)]
    X = np.array([p[0] for p in points], float)
    Y = np.array([p[1] for p in points], float)
    return _closest_allowed(X, Y, placed, half_width, half_depth, lo, hi, min_separation, at, top)


def nearest_spot(at, placed, half_width, half_depth, support, separation=PLACEMENT_FALLBACK_SEPARATION):
    """``nearest_free_position`` on ``support`` at the layout gap ``separation``: ``(x, y)`` or ``PlacementError``."""
    x0, x1, y0, y1 = support
    spot = nearest_free_position(placed, half_width, half_depth, x0, x1, y0, y1, separation, at,
                                 top=support if isinstance(support, Top) else None)
    if spot is None:
        raise PlacementError(f"no free spot for a footprint {2 * half_width:.3f} x {2 * half_depth:.3f} m near "
                             f"({at[0]:.3f}, {at[1]:.3f}) among {len(placed)} placed footprints at a "
                             f"{separation * 100:.0f} cm gap on the support ({x0:.3f}..{x1:.3f}, {y0:.3f}..{y1:.3f})")
    return spot
