"""Env-frame footprints of an ``EnvSpec``'s objects and the usable top of its surface. Plan time, no draw."""
from __future__ import annotations

import numpy as np

from realm.config.shared import SUPPORT_EDGE_MARGIN
from realm.environments.spec import ObjectSpec
from realm.common.geometry import rotate_extent
from realm.common.placement import PlacementError, support_region, support_top


#: Footprint overlap (m) above which two objects cross (``crossing``).
CROSSING_MIN_OVERLAP_M = 1e-3


def fixed_obstacles(spec, region=None):
    """Immutable objects whose footprint overlaps ``region`` (default the spawn bbox): kept, blocking samples only."""
    b = spec.spawn_bbox if region is None else region
    if not isinstance(b, dict):
        b = dict(zip(("x_min", "x_max", "y_min", "y_max"), b))
    out = []
    for o in spec.objects:
        if o.role != "immutable":
            continue
        ext = env_extent(o) or [0.0, 0.0, 0.0]
        lo = [o.position[0] - ext[0] / 2, o.position[1] - ext[1] / 2]
        hi = [o.position[0] + ext[0] / 2, o.position[1] + ext[1] / 2]
        if lo[0] <= b["x_max"] and hi[0] >= b["x_min"] and lo[1] <= b["y_max"] and hi[1] >= b["y_min"]:
            out.append(o)
    return out


def spawn_centre(spec) -> list:
    "The centre of the spawn bbox at its height: where a new object starts before it is placed."
    box = spec.spawn_bbox
    return [(box["x_min"] + box["x_max"]) / 2, (box["y_min"] + box["y_max"]) / 2, box["z"]]


def placement_region(spec, margin=SUPPORT_EDGE_MARGIN, grow=None):
    """``(region, support)``: the spawn bbox clipped to the usable top inset by ``margin``, and that top."""
    surface = _surface(spec)
    if surface is None:
        raise PlacementError(f"stage {spec.stage!r} has no surface object of known extent to place objects on")
    region, support = support_region(spec.spawn_bbox, surface.position, top_extent(spec, surface), margin=margin,
                                     grow=grow, disc=round_top(spec), yaw=top_yaw(spec))
    if region is None:
        raise PlacementError(f"stage {spec.stage!r}: the top of {surface.name!r} is narrower than twice the "
                             f"{margin * 100:.0f} cm edge margin; nothing can be placed on it")
    if abs(spec.spawn_bbox["z"] - region["z"]) > 0.01:
        spec.notes.append(f"placement: the spawn bbox (z {spec.spawn_bbox['z']:.3f}) is not on the top of "
                          f"{surface.name} (z {region['z']:.3f}); objects are placed on that top instead")
    return region, support


def _surface(spec):
    "The stage's surface object, when it has a known extent; else None."
    surface = next((o for o in spec.objects if o.role == "surface"), None)
    return None if surface is None or surface.extent is None else surface


def _free_objects(spec) -> list:
    "The objects a layout rule may move: not the surface, not fixed-base, of known size."
    return [o for o in spec.objects if o.role != "surface" and not o.fixed_base and o.extent is not None]


def _half_footprint(obj) -> tuple:
    "(half width, half depth) of ``obj``'s env-frame footprint."
    half_w, half_d = (v / 2 for v in env_extent(obj)[:2])
    return half_w, half_d


def env_extent(obj: ObjectSpec) -> list[float] | None:
    """The object's env-frame AABB extent, if its size is known."""
    extent = obj.extent
    if extent is None:
        return None
    return rotate_extent(extent, obj.orientation)


def round_top(spec) -> bool:
    """Whether the surface top is round (``top_shape: disc``): the usable top is the inscribed disc."""
    return spec.extras.get("surface_top") == "disc"


def turned_top(spec) -> dict | None:
    """``extras["surface_top"]`` of a rectangular top turned off the env axes (own-frame extent, yaw), else None."""
    top = spec.extras.get("surface_top")
    return top if isinstance(top, dict) and top.get("shape") == "rectangle" else None


def top_yaw(spec) -> float | None:
    "The turn (radians) of a rectangular top off the env axes (``turned_top``), else None."
    turned = turned_top(spec)
    return None if turned is None else float(np.radians(turned["yaw_deg"]))


def top_extent(spec, surface) -> list[float]:
    """Extent of the top for ``realm.common.placement.support_top``: AABB, a round top's own, or a turned top's own-frame."""
    turned = turned_top(spec)
    if turned is not None:
        return [float(turned["extent"][0]), float(turned["extent"][1]), float(surface.extent[2])]
    return list(surface.extent) if round_top(spec) else env_extent(surface)


def surface_top(spec, margin=0.0):
    """The surface top inset by ``margin`` (a ``realm.common.placement.Top``), or None without a surface of known size."""
    surface = _surface(spec)
    if surface is None:
        return None
    return support_top(surface.position, top_extent(spec, surface), margin, disc=round_top(spec), yaw=top_yaw(spec))


def _footprint(obj):
    ext = env_extent(obj)
    return (np.asarray(obj.position[:2], float) - np.asarray(ext[:2]) / 2,
            np.asarray(obj.position[:2], float) + np.asarray(ext[:2]) / 2)


def _neighbours(spec, obj):
    """What ``obj`` keeps clear of: other sized objects but its riders, the surface, fixed scenery over the support."""
    riders = {o.name for o in spec.riders(obj.name)}
    top = surface_top(spec)
    out = []
    for o in spec.objects:
        if o is obj or o.name in riders or o.role == "surface" or o.extent is None:
            continue
        if o.fixed_base and top is not None:
            lo, hi = _footprint(o)
            slo, shi = np.array([top[0], top[2]]), np.array([top[1], top[3]])
            if (lo > shi).any() or (hi < slo).any():
                continue
        out.append(o)
    return out


def crossing(spec, obj) -> set[str]:
    """Neighbours whose footprint ``obj``'s overlaps by more than CROSSING_MIN_OVERLAP_M."""
    lo, hi = _footprint(obj)
    out = set()
    for o in _neighbours(spec, obj):
        olo, ohi = _footprint(o)
        if (np.minimum(hi, ohi) - np.maximum(lo, olo) > CROSSING_MIN_OVERLAP_M).all():
            out.add(o.name)
    return out


def leaves_support(spec, obj) -> bool:
    """Whether ``obj``'s footprint reaches past the usable top (disc or turned rectangle included)."""
    top = surface_top(spec)
    if top is None:
        return False
    half_w, half_d = _half_footprint(obj)
    return not top.holds(obj.position[0], obj.position[1], half_w, half_d, tol=1e-6)


def footprints(objects, grow=None) -> list[tuple]:
    """``(x, y, half_width, half_depth)`` env-frame footprints; ``grow`` ({name: m}) widens one on every side."""
    grow = grow or {}
    return [(o.position[0], o.position[1], *(v / 2 + grow.get(o.name, 0.0) for v in env_extent(o)[:2]))
            for o in objects]
