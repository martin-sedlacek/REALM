"""Layout-rule moves (``layout_rules.LAYOUT_RULES``) to the nearest free spot on the usable top; no draw."""
from __future__ import annotations

import numpy as np

from realm.common import plan_math as pm
from realm.config.shared import PLACEMENT_FALLBACK_SEPARATION, SPAWN_DROP_M
from realm.environments.footprints import (
    _footprint,
    _free_objects,
    _half_footprint,
    _neighbours,
    crossing,
    env_extent,
    footprints,
    leaves_support,
    placement_region,
    surface_top,
)
from realm.environments.masses import plan_mass
from realm.environments.resting import _inside_footprint, solid_overlap
from realm.common.placement import PlacementError, nearest_spot


def move_to_nearest_free(spec, obj, why, placed=None, kept=None, support=None):
    """Move ``obj`` and its riders to the nearest free spot at the layout gap; ``(was, to)`` in mm, None when kept."""
    if support is None:
        _, support = placement_region(spec)
    if placed is None:
        placed = footprints(_neighbours(spec, obj))
    half_w, half_d = _half_footprint(obj)
    was = [round(v, 3) for v in obj.position[:2]]
    try:
        x, y = nearest_spot(obj.position[:2], placed, half_w, half_d, support)
    except PlacementError:
        if kept is None:
            raise
        spec.notes.append(f"placement: {kept} at {was}; no free spot, kept")
        return None
    spec.move_object(obj.name, x, y)
    to = [round(x, 3), round(y, 3)]
    if why is not None:
        spec.notes.append(f"placement: {obj.name} {why} at {was}; moved to the nearest free spot {to}")
    return was, to


def keep_on_support(spec, obj, allowed_crossings=frozenset(), authored=False) -> bool:
    """Move a swapped, rescaled or authored object whose footprint leaves the top or crosses a new neighbour."""
    if obj.fixed_base or obj.extent is None:
        return False
    crossed = crossing(spec, obj) - set(allowed_crossings)
    if not crossed and not leaves_support(spec, obj):
        return False
    _, support = placement_region(spec)
    placed = footprints(_neighbours(spec, obj))
    if authored and not crossed and surface_top(spec).holds(obj.position[0], obj.position[1]):
        detour = authored_detour(obj.position[:2], placed, *_half_footprint(obj), support)
        if detour is None or detour > PLACEMENT_FALLBACK_SEPARATION:
            spec.notes.append(f"placement: {obj.name} reaches past the support's edge at "
                              f"{[round(v, 3) for v in obj.position[:2]]}; "
                              + ("no free spot holds its whole footprint" if detour is None else
                                 f"its neighbours force a {detour * 100:.1f} cm detour to the nearest free spot")
                              + "; kept, its centre is on the top")
            return False
    why = ("crosses " + ", ".join(sorted(crossed))) if crossed else "leaves the support"
    move_to_nearest_free(spec, obj, why, placed=placed, support=support)
    return True


def authored_detour(at, placed, half_w, half_d, support) -> float | None:
    """Extra distance (m) to the nearest free spot over the nearest spot on an empty ``support``; None: no spot."""
    try:
        spot = nearest_spot(at, placed, half_w, half_d, support)
        bare = nearest_spot(at, [], half_w, half_d, support)
    except PlacementError:
        return None
    return float(np.hypot(spot[0] - at[0], spot[1] - at[1])) - float(np.hypot(bare[0] - at[0], bare[1] - at[1]))


def keep_authored_on_support(spec) -> list[str]:
    """``keep_on_support(authored=True)`` for each free object of the task's own layout; the names moved."""
    return [obj.name for obj in _free_objects(spec)
            if leaves_support(spec, obj) and keep_on_support(spec, obj, crossing(spec, obj), authored=True)]


def replace_on_support(spec, new) -> bool:
    """``EnvSpec.replace_object`` then ``keep_on_support`` with the replaced object's crossings; whether it moved."""
    allowed = crossing(spec, spec.object(new.name))
    spec.replace_object(new.name, new)
    return keep_on_support(spec, new, allowed)


#: Which of two objects planned inside one another moves: the lower-ranked one, the later one among equals.
_SOLID_RANK = {"main": 0, "target": 1, "immutable": 2, "distractor": 3}
_LOWEST_RANK = 3


def _rank(obj) -> int:
    return _SOLID_RANK.get(obj.role, _LOWEST_RANK)


def _move_order(free) -> dict:
    "``{name: (rank, index)}`` of ``free``: the lowest-ranked, latest object moves first (sorted in reverse)."
    return {o.name: (_rank(o), i) for i, o in enumerate(free)}


def separate_solids(spec) -> list[str]:
    """Move the lower-ranked of two solids planned inside one another (box-only overlaps stay); the names moved."""
    moved = []
    free = _free_objects(spec)
    order = _move_order(free)
    for obj in sorted(free, key=lambda o: order[o.name], reverse=True):
        riders = {o.name for o in spec.riders(obj.name)}
        inside = [o for o in free if o is not obj and order[o.name] < order[obj.name] and o.name not in riders
                  and obj.name not in {r.name for r in spec.riders(o.name)} and solid_overlap(obj, o) > 0.0]
        if not inside:
            continue
        names = ", ".join(o.name for o in inside)
        if move_to_nearest_free(spec, obj, f"was planned inside {names}", kept=f"{obj.name} is planned inside {names}"):
            moved.append(obj.name)
    return moved


#: A body lighter than ``1 / LIGHT_BODY_RATIO`` of another's mass is not planned under it or where it can fall.
LIGHT_BODY_RATIO = 50.0


def _distance_to_footprint(point, obj) -> float:
    lo, hi = _footprint(obj)
    return float(pm.norm(np.maximum(np.maximum(lo - point, point - hi), 0.0)))


def pinch_pairs(spec, ratio=LIGHT_BODY_RATIO) -> list[tuple]:
    """``(heavy, light)`` movable pairs, light under ``1/ratio`` of heavy, heavy on it or able to topple onto it."""
    mass = {}
    for o in _free_objects(spec):
        m = plan_mass(o)
        if m and m > 0.0:
            mass[o.name] = m
    movable = [o for o in spec.objects if o.name in mass]
    out = []
    for heavy in movable:
        ext = env_extent(heavy)
        tall = float(heavy.extent[2]) > min(ext[:2])
        centre = np.asarray(heavy.position[:2], float)
        for light in movable:
            if light is heavy or mass[light.name] * ratio >= mass[heavy.name]:
                continue
            above = heavy.name in {r.name for r in spec.riders(light.name)}
            reach = tall and _distance_to_footprint(centre, light) < float(heavy.extent[2])
            if above or reach:
                out.append((heavy, light))
    return out


def separate_light_bodies(spec, ratio=LIGHT_BODY_RATIO) -> list[str]:
    """Move the lower-ranked object of each :func:`pinch_pairs` pair clear of the heavy one's reach; the names moved."""
    moved = []
    for _ in range(len(spec.objects)):
        pairs = [(h, l) for h, l in pinch_pairs(spec, ratio) if not any(f"{h.name}/{l.name}" in n for n in spec.notes)]
        if not pairs:
            break
        heavy, light = pairs[0]
        obj, other = (light, heavy) if _rank(light) > _rank(heavy) else (heavy, light)
        reach = float(heavy.extent[2]) if heavy.extent is not None else 0.0
        placed = footprints(_neighbours(spec, obj), grow={other.name: reach})
        done = move_to_nearest_free(spec, obj, None, placed, kept=f"light body {heavy.name}/{light.name}")
        if done is None:
            continue
        was, to = done
        spec.notes.append(f"placement: {obj.name} moved from {was} to {to}: "
                          f"{light.name} weighs under 1/{ratio:g} of {heavy.name}")
        moved.append(obj.name)
    return moved


#: Sample points per axis of a robot box without measured cells (``_robot_points``).
ROBOT_BOX_SAMPLES = 5


def _robot_points(box):
    """Env-frame sample points of one robot box: measured cube centres, else a ROBOT_BOX_SAMPLES^3 grid."""
    if box.get("cells") is not None and len(box["cells"]):
        local = np.asarray(box["cells"], float)
    else:
        steps = np.linspace(0.0, 1.0, ROBOT_BOX_SAMPLES)
        grid = np.array([[a, b, c] for a in steps for b in steps for c in steps])
        local = np.asarray(box["lower"], float) + grid * (np.asarray(box["upper"], float) - np.asarray(box["lower"], float))
    pose = np.asarray(box["pose"], float)
    return pm.matmul(local, pose[:3, :3].T) + pose[:3, 3]


def robot_overlap(obj, robot_points, cell: float = 0.0) -> list[str]:
    """Robot boxes reaching into ``obj``'s footprint between its rest and the reset drop above (SPAWN_DROP_M)."""
    if obj.extent is None or obj.bottom is None:
        return []
    hit = []
    for name, points in robot_points.items():
        level = points[(points[:, 2] >= obj.bottom - cell / 2)
                       & (points[:, 2] <= obj.bottom + obj.height + SPAWN_DROP_M + cell / 2)]
        if len(level) and _inside_footprint(obj, level[:, :2], -cell / 2).any():
            hit.append(name)
    return hit


def clear_robot(spec, robot_boxes) -> list[str]:
    """Move a movable object planned inside the robot's reset-posture boxes (plan frame); the names moved."""
    if not robot_boxes:
        return []
    points = {box["name"]: _robot_points(box) for box in robot_boxes}
    cell = max((float(box.get("cell_m", 0.0)) for box in robot_boxes), default=0.0)
    moved = []
    free = _free_objects(spec)
    riding = {r.name for o in free for r in spec.riders(o.name)}
    order = _move_order(free)
    for obj in sorted(free, key=lambda o: order[o.name], reverse=True):
        if obj.name in riding:                       # moves with what it stands on
            continue
        group = [obj] + spec.riders(obj.name)
        inside = sorted({name for o in group for name in robot_overlap(o, points, cell)})
        if not inside:
            continue
        bottom = min(o.bottom for o in group) - cell / 2
        top = max(o.bottom + o.height for o in group) + SPAWN_DROP_M + cell / 2
        placed = footprints(_neighbours(spec, obj)) + robot_footprints(points, bottom, top, cell)
        where = f"inside the robot ({', '.join(inside)})"
        if move_to_nearest_free(spec, obj, f"was planned {where}", placed, kept=f"{obj.name} is planned {where}"):
            moved.append(obj.name)
    return moved


def robot_footprints(points, bottom, top, cell=0.0) -> list[tuple]:
    """``(x, y, half_width, half_depth)`` per robot box between heights ``bottom`` and ``top``, grown by ``cell`` / 2."""
    out = []
    for pts in points.values():
        level = pts[(pts[:, 2] >= bottom) & (pts[:, 2] <= top)]
        if len(level):
            lo, hi = level[:, :2].min(0) - cell / 2, level[:, :2].max(0) + cell / 2
            out.append((*((lo + hi) / 2), *((hi - lo) / 2)))
    return out
