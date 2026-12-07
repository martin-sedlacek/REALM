"""A51.5 reset-geometry audit (host): does any plan put two bodies inside one another when the episode resets?

    uv run python -m tooling.physics.reset_geometry --out tmp/p8/reset_geometry [--jobs 16] [--suites twin native]
        [--robots DROID G1D] [--kinds V-SC] [--seeds 0 1234 2026] [--repeats 25]

Companion of the stage-predicate audit (``tooling.physics.reset_audit``): that one asks whether a plan already
credits a stage; this one asks whether it is physically placeable. It walks the stream census's cells
(``tooling.physics.stream_census.cells``: the twin suite on every robot and the native shared suites on every shared
robot, every kind) at each seed, plans rollouts ``0..repeats-1`` on one generator as the drivers do, and places every
body the build spawns as oriented boxes in the env frame:

* native (shared planner): registry meshes as their ``bounding_box`` (the spawn scales the mesh AABB to it; a hull or
  CoACD set lies inside it), primitives as their box, generated open boxes as their five wall plates
  (``realm.sim.assets.open_box_usd``), the table, a ``scene.conveyor`` slab and the floor;
* twin (``EnvSpec``): each object's planned box (extent turned by its orientation about its AABB centre, clipped to
  ``ObjectSpec.bottom`` .. ``bottom + height``: the delivered collider's vertical bound where the planner rests that,
  ``realm.environments.collider_hull.planned_z``);
* twin, delivered (``delivered_*`` per cell): the same pairs on each object's delivered collider (the hull of the
  colliders both engines spawn, ``rest_poses.yaml``: its own-frame box turned, clipped to the turned hull's AABB), and
  every movable object whose delivered collider's bottom is not its planned bottom (``bound_rows``: ``sink`` below
  it, into its support; ``float`` above it);
* the robot at its plan's start pose: its occupancy model's link boxes (``realm.robots.occupancy``).

Boxes are upper bounds of the colliders, so a reported depth is an upper bound too. Depth of two boxes is the SAT
minimum overlap over the 15 axes. Every pair with a dynamic body is judged: dynamic-dynamic, dynamic-static
(table, slab, floor, fixed or surface objects), dynamic-robot. A pair deeper than ``TOLERANCE_M`` is a violation
unless an exception names its reason (:data:`EXCEPTIONS`): an object planned inside an open container's footprint
and above its floor is held there by design (the box of a container is not its collider).

Writes ``<out>.json`` (every violation and exception, per-cell counts) and ``<out>.md`` (counts per suite, robot and
kind; the deepest violations). Host only; numpy at module scope, realm imported in functions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

#: A planned pair deeper than this (m) is a violation.
TOLERANCE_M = 1e-3
#: Reasons a pair deeper than TOLERANCE_M is allowed, by key.
EXCEPTIONS = {
    "contained": "held in an open container by design: its centre is over the container's footprint, above its floor",
    "under-support": "static scenery whose box spans the support the object rests on (a chair pushed under the desk): "
                     "its collider cannot reach above the support's top inside its footprint",
    "scenery-bound": "a robot link inside the box of twin scenery (a built table, chair or counter model): that box "
                     "bounds legs, seat and back with open space between them, so it is no evidence of contact (GPU "
                     "2026-11-21: robot joints moved 0.00 deg at reset on pick_water_bottle G1D / YAM_bimanual and "
                     "put_banana_into_box G1D / YAM, boxes 26-98 mm deep)",
}
#: Open-box wall thickness (m), ``realm.sim.assets.WALL`` (that module imports the simulator).
WALL = 0.006
_UNIT = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


# ------------------------------------------------------------------------------------------------
# boxes
# ------------------------------------------------------------------------------------------------
def corners(part) -> np.ndarray:
    "(8, 3) corners of one box ``(centre, R, half)``."
    centre, rot, half = part
    return centre + (_UNIT * half) @ rot.T


def sat_depth(a, b) -> float:
    "Penetration depth (m) of two boxes ``(centre (3,), R (3, 3), half (3,))``: > 0 overlapping, <= 0 separated."
    ca, ra, ha = a
    cb, rb, hb = b
    axes = [ra[:, i] for i in range(3)] + [rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(ra[:, i], rb[:, j])
            n = np.linalg.norm(c)
            if n > 1e-9:
                axes.append(c / n)
    axes = np.array(axes)
    d = np.abs(axes @ (cb - ca))
    reach = np.abs(axes @ ra) @ ha + np.abs(axes @ rb) @ hb
    return float(np.min(reach - d))


def body(name, kind, parts, container=False, round_=False, surface=False, exact=False, ground=False, aabb=None):
    """One body: ``kind`` dynamic / static / robot, its boxes, its AABB, whether it is an open container, an upright
    round body (one box; its footprint is then the circle of its larger half side, an upper bound) or a support;
    ``exact``: its boxes are its collider, not a bound of it (the table slab, a conveyor slab); ``ground``: the floor
    the robot stands on; ``aabb``: ``(lower, upper)``, an env-frame box that bounds the collider too (the planned
    box of a rotated object, the delivered collider's): the body's AABB is the boxes' AABB clipped to it."""
    pts = np.vstack([corners(p) for p in parts])
    lower, upper = pts.min(0), pts.max(0)
    if aabb is not None:
        lower, upper = np.maximum(lower, np.asarray(aabb[0], float)), np.minimum(upper, np.asarray(aabb[1], float))
    return dict(name=name, kind=kind, parts=parts, lower=lower, upper=upper, container=container,
                round=round_, surface=surface, exact=exact, ground=ground, clipped=aabb is not None)


def _round_depth(disc, other) -> float:
    "Depth of an upright round body (its vertical cylinder) and ``other``'s boxes: lateral or vertical, the smaller."
    centre, _, half = disc["parts"][0]
    radius = float(max(half[0], half[1]))
    best = -np.inf
    for c, rot, h in other["parts"]:
        local = np.abs(rot.T @ np.r_[centre[:2] - c[:2], 0.0])[:2]   # the box's own frame, upright boxes
        if abs(rot[2, 2]) < 0.999:   # a tilted box: its AABB footprint
            local, h = np.abs(centre[:2] - c[:2]), (np.abs(rot) @ h)
        q = np.maximum(local - h[:2], 0.0)
        lateral = radius - float(np.hypot(*q)) if q.any() else radius + float(np.min(h[:2] - local))
        vertical = min(disc["upper"][2], c[2] + h[2]) - max(disc["lower"][2], c[2] - h[2])
        best = max(best, min(lateral, vertical))
    return best


def _cells_depth(cells, cell_m, other) -> float:
    "Deepest overlap (m) of surface cubes (centres ``cells`` (K, 3), side ``cell_m``) and ``other``'s boxes."
    best = -np.inf
    for centre, rot, half in other["parts"]:
        local = np.abs((cells - centre) @ rot)
        best = max(best, float(np.max(np.min(half + cell_m / 2 - local, axis=1))))
    return best


def depth(a, b) -> float:
    """Deepest overlap (m) of two bodies; AABB-disjoint bodies are separated. A robot link is its box, refined by its
    occupancy surface cubes (a frame's or a cage's box bounds mostly empty space)."""
    if np.any(a["upper"] < b["lower"]) or np.any(b["upper"] < a["lower"]):
        return 0.0
    d = max(sat_depth(p, q) for p in a["parts"] for q in b["parts"])
    if a.get("clipped") or b.get("clipped"):   # both AABBs bound the colliders too: the shallower overlap holds
        d = min(d, float(np.min(np.minimum(a["upper"], b["upper"]) - np.maximum(a["lower"], b["lower"]))))
    if a["round"] or b["round"]:
        d = min(d, _round_depth(a, b) if a["round"] else _round_depth(b, a))
    for link, other in ((a, b), (b, a)):
        if d > TOLERANCE_M and link.get("cells") is not None:
            d = min(d, _cells_depth(link["cells"], link["cell_m"], other))
    return d


def _rests_on(obj, surface) -> bool:
    "Whether ``obj``'s centre is over ``surface``'s footprint and its bottom at or above its top."
    centre = (obj["lower"] + obj["upper"]) / 2
    return bool(np.all(centre[:2] >= surface["lower"][:2]) and np.all(centre[:2] <= surface["upper"][:2])
                and obj["lower"][2] >= surface["upper"][2] - TOLERANCE_M)


def exception(a, b, surfaces=()):
    "The EXCEPTIONS key that allows the pair ``a``, ``b``, or None."
    if {a["kind"], b["kind"]} == {"robot", "static"} and (a.get("bound") or b.get("bound")):
        return "scenery-bound"
    for scenery, other in ((a, b), (b, a)):
        if scenery["kind"] == "static" and not scenery["surface"] and other["kind"] == "dynamic" and any(
                _rests_on(other, s) and depth(scenery, s) > TOLERANCE_M for s in surfaces):
            return "under-support"
    for box, other in ((a, b), (b, a)):
        if not box["container"] or other["kind"] == "robot":
            continue
        centre = (other["lower"] + other["upper"]) / 2
        if (np.all(centre[:2] >= box["lower"][:2]) and np.all(centre[:2] <= box["upper"][:2])
                and other["lower"][2] >= box["lower"][2] - TOLERANCE_M):
            return "contained"
    return None


#: Pair kinds in the order a pair is named (``dynamic-static``, ``robot-static``, ``static-static``).
_KIND_ORDER = ("dynamic", "robot", "static")


def judged(a, b) -> bool:
    """Whether the pair ``a``, ``b`` is judged: any pair with a dynamic body; the robot at its start pose against fixed
    scenery (it does not move, so the settle pushes the robot off its hold pose), but not the floor it stands on;
    fixed scenery against a support whose boxes are its collider (a fixed object authored into the table slab).
    Robot links among themselves, links welded to the robot's root against fixed scenery (neither moves: a mount frame
    in a stand changes no state) and scenery among bounds of scenery (a chair pushed under a desk) are not."""
    kinds = {a["kind"], b["kind"]}
    if "dynamic" in kinds:
        return True
    if kinds == {"robot", "static"}:
        return not (a["ground"] or b["ground"] or a.get("rooted") or b.get("rooted"))
    return kinds == {"static"} and (a["exact"] or b["exact"]) and not (a["ground"] or b["ground"])


def pair_rows(bodies) -> list:
    """Every judged overlapping pair (:func:`judged`): ``dict(a, b, pair, depth, exception)``."""
    rows, surfaces = [], [b for b in bodies if b["surface"]]
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            if not judged(a, b):
                continue
            d = depth(a, b)
            if d > TOLERANCE_M:
                pair = "-".join(sorted((a["kind"], b["kind"]), key=_KIND_ORDER.index))
                rows.append(dict(a=a["name"], b=b["name"], pair=pair, depth=round(d, 5), exception=exception(a, b, surfaces)))
    return rows


# ------------------------------------------------------------------------------------------------
# bodies of a plan
# ------------------------------------------------------------------------------------------------
def rooted_links(model) -> frozenset:
    "The links of an occupancy model welded to its root (the root and every link fixed to it): they never move."
    from realm.robots import occupancy

    children = {joint["child"] for joint in model["joints"]}
    return frozenset().union(*(occupancy.rigid_group(model, link) for link in model["links"] if link not in children))


def robot_bodies(boxes, rooted=frozenset()) -> list:
    """Occupancy link boxes (``dict(name, pose, lower, upper, cells, cell_m)``) as robot bodies; a link in ``rooted``
    (:func:`rooted_links`) never moves, so against fixed scenery it is scenery too (``rooted``)."""
    out = []
    for box in boxes:
        pose = np.asarray(box["pose"], float)
        lower, upper = np.asarray(box["lower"], float), np.asarray(box["upper"], float)
        centre = pose[:3, 3] + pose[:3, :3] @ ((lower + upper) / 2)
        link = body(f"robot:{box['name']}", "robot", [(centre, pose[:3, :3], (upper - lower) / 2)])
        link["rooted"] = box["name"] in rooted
        cells = np.asarray(box.get("cells", ()), float).reshape(-1, 3)
        if len(cells):
            link.update(cells=pose[:3, 3] + cells @ pose[:3, :3].T, cell_m=float(box["cell_m"]))
        out.append(link)
    return out


def _native_container(obj, reg) -> bool:
    from realm.assets.registry import stand_in_categories
    from realm.environments.task_specs import asset_key

    asset = obj["asset"]
    if asset.get("source") == "generated":
        return False   # its five walls are modelled exactly
    entry = reg.get(asset_key(asset)) or {}
    return bool(entry.get("vessel")) or asset.get("category") in stand_in_categories()["containers"]


def _native_round(obj, rot) -> bool:
    "An upright cylinder / sphere primitive, or a registry model whose plan view is round (top_profiles.yaml)."
    from realm.environments.resting import load_profiles

    asset = obj["asset"]
    if rot[2, 2] <= 0.999 and asset.get("primitive_type") != "Sphere":
        return False
    if asset.get("source") == "primitive":
        return asset.get("primitive_type") in ("Cylinder", "Sphere")
    return f"{asset.get('category')}__{asset.get('model')}" in load_profiles()["round"]


def _native_parts(obj, centre, rot):
    size = np.asarray(obj.get("bounding_box") or (0.05, 0.05, 0.05), float)
    asset = obj["asset"]
    if asset.get("source") == "generated" and asset.get("kind", "open_box") == "open_box" and not asset.get("opening"):
        sx, sy, sz = size
        plates = [((0, 0, -sz / 2 + WALL / 2), (sx, sy, WALL)), ((-sx / 2 + WALL / 2, 0, 0), (WALL, sy, sz)),
                  ((sx / 2 - WALL / 2, 0, 0), (WALL, sy, sz)), ((0, -sy / 2 + WALL / 2, 0), (sx, WALL, sz)),
                  ((0, sy / 2 - WALL / 2, 0), (sx, WALL, sz))]
        return [(centre + rot @ np.asarray(c, float), rot, np.asarray(s, float) / 2) for c, s in plates]
    return [(centre, rot, size / 2)]


def native_scene(plan, robot) -> tuple:
    "(torso pose in base, table heights, static bodies, robot bodies) of a native shared plan."
    from realm.environments import view_setup
    from realm.sim.scene_constants import TABLE_FRONT_IN_TORSO, TABLE_SIZE
    from realm.sim.step_rules import table_heights

    spec = plan["task"]
    T = np.asarray(robot.torso_in_base(), float)
    h = table_heights(T, robot.knobs.table_z, spec.get("scene") or {}, robot.table_z_in_torso(), robot.floor_z)
    eye = np.eye(3)
    static = [body("table", "static", [(np.array([T[0, 3] + TABLE_FRONT_IN_TORSO + TABLE_SIZE[0] / 2, T[1, 3],
                                                  h.table_top_z - TABLE_SIZE[2] / 2]), eye,
                                        np.asarray(TABLE_SIZE, float) / 2)], surface=True, exact=True),
              body("floor", "static", [(np.array([0.0, 0.0, h.floor_z - 0.5]), eye, np.array([50.0, 50.0, 0.5]))],
                   ground=True)]
    conv = (spec.get("scene") or {}).get("conveyor")
    if conv:
        cx, cy = conv["centre_xy_torso"]
        length, width, height = conv["size"]
        centre = (T @ np.r_[cx, cy, h.table_z_in_torso + height / 2, 1.0])[:3]
        static.append(body("conveyor", "static", [(centre, eye, np.array([width, length, height]) / 2)], exact=True))
    start = plan.get("robot_start")
    poses, model = view_setup.shared_link_poses(robot, None if start is None else np.asarray(start, float)[0])
    from realm.robots import occupancy

    return T, h, static, robot_bodies(occupancy.boxes(model, poses), rooted_links(model))


def native_bodies(plan, episode, scene, reg) -> list:
    "Every body of one episode of a native shared plan at its reset (the scene's from :func:`native_scene`)."
    from scipy.spatial.transform import Rotation

    T, h, static, robot = scene
    out = list(static) + list(robot)
    for obj in plan["task"]["objects"] + plan["pool"]:
        record = episode["poses"].get(obj["name"], obj)
        x, y = record["xy_torso"]
        centre = (T @ np.r_[x, y, h.table_z_in_torso + record["centre_z_above_table"], 1.0])[:3]
        rot = T[:3, :3] @ Rotation.from_quat(record["orientation_torso_xyzw"]).as_matrix()
        parts = _native_parts(obj, centre, rot)
        out.append(body(obj["name"], "static" if obj.get("fixed_base") else "dynamic", parts,
                        container=_native_container(obj, reg), round_=len(parts) == 1 and _native_round(obj, rot)))
    return out


def _env_spec(env_spec: dict):
    from realm.environments.spec import CameraSpec, EnvSpec, LightSpec, ObjectSpec, RobotSpec, RobotTransfer

    e = dict(env_spec)   # ScenePlan.from_dict's decoding of one env
    e.update(robot=RobotSpec(**e["robot"]), objects=[ObjectSpec(**o) for o in e["objects"]],
             cameras=[CameraSpec(**c) for c in e["cameras"]], lights=[LightSpec(**light) for light in e["lights"]],
             transfer=RobotTransfer(**e["transfer"]) if e.get("transfer") is not None else None)
    return EnvSpec(**e)


def planned_box(obj):
    """``(lower, upper)``: the env-frame planned box of a twin object, the one placement rests (``ObjectSpec``): its
    rotated extent's footprint, from ``bottom`` to ``bottom + height`` (the delivered collider's vertical bound under
    the planned orientation where it is not the box's, ``realm.environments.collider_hull.planned_z``)."""
    from realm.environments.view_setup import planned_aabb

    lower, upper = (np.array(v, float) for v in planned_aabb(obj))
    lower[2], upper[2] = obj.bottom, obj.bottom + obj.height
    return lower, upper


def delivered_parts(obj):
    """``(parts, (lower, upper))`` of a twin object's delivered collider, env frame: the box of its measured hull
    (``realm.environments.collider_hull.delivered_hull``) in its own frame, turned by the planned orientation, and the
    env-frame AABB of the turned hull; None when no hull is measured (the planned box stands for it)."""
    from scipy.spatial.transform import Rotation

    from realm.environments.collider_hull import delivered_hull

    hull = delivered_hull(obj)
    if hull is None:
        return None
    rot = Rotation.from_quat(obj.orientation).as_matrix()
    centre = np.asarray(obj.position, float)
    lo, hi = hull.min(0), hull.max(0)
    turned = centre + hull @ rot.T
    return [(centre + rot @ ((lo + hi) / 2), rot, (hi - lo) / 2)], (turned.min(0), turned.max(0))


def twin_bodies(env_spec: dict, robot: str, delivered=False) -> list:
    """Every body of one twin ``EnvSpec`` dict (any robot) at its reset, DROID env frame: each object's planned box
    (:func:`planned_box`), or with ``delivered`` its delivered collider's (:func:`delivered_parts`) where measured."""
    from scipy.spatial.transform import Rotation

    from realm.environments.resting import container_top, is_round
    from realm.environments.collider_hull import planned_z
    from tooling.physics.reset_audit import droid_robot, shared_robot

    spec = _env_spec(env_spec)
    out = []
    for obj in spec.objects:
        if obj.extent is None:
            continue
        rot = Rotation.from_quat(obj.orientation).as_matrix()
        static = obj.fixed_base or obj.role in ("surface", "immutable")
        parts = [(np.asarray(obj.position, float), rot, np.asarray(obj.extent, float) / 2)]
        lower, upper = planned_box(obj)
        aabb = None if planned_z(obj) is None else (lower, upper)   # the box is not the planned bound
        got = delivered_parts(obj) if delivered else None
        if got is not None:
            parts, aabb = got
        out.append(body(obj.name, "static" if static else "dynamic", parts, container=container_top(obj) is not None,
                        round_=is_round(obj), surface=obj.role == "surface", aabb=aabb))
        out[-1]["bound"] = static   # twin scenery: its extent bounds a built furniture model
    _, boxes, _ = (shared_robot if spec.transfer is not None else droid_robot)(spec)
    return out + robot_bodies(boxes, _twin_rooted(spec))


#: A twin object whose delivered collider's bottom lies this far (m) from its planned box bottom is flagged: below,
#: the collider starts inside what the plan rests it on; above, it is planned hanging over its rest.
BOUND_TOLERANCE_M = TOLERANCE_M


def fallback_objects(env_spec: dict) -> Counter:
    """``{asset: count}`` of the movable, non-primitive twin objects with no measured hull: their planned box is the
    rotated extent box (``collider_hull.MISSING_HULLS``' fallback), so the delivered check cannot judge them."""
    from realm.environments.collider_hull import delivered_hull
    from realm.environments.resting import profile_key
    from realm.environments.spec import MOVABLE_ROLES

    return Counter(profile_key(o) or o.usd_path or o.asset for o in _env_spec(env_spec).objects
                   if o.extent is not None and o.role in MOVABLE_ROLES and not o.fixed_base and o.kind != "primitive"
                   and delivered_hull(o) is None)


def bound_rows(env_spec: dict) -> list:
    """Every movable twin object whose planned box is not the bound of its delivered collider at the bottom (by more
    than BOUND_TOLERANCE_M): ``dict(a, pair="bound", depth, side)``, ``side`` ``sink`` (the collider reaches below the
    planned bottom) or ``float`` (it starts above it)."""
    from realm.environments.collider_hull import delivered_z
    from realm.environments.spec import MOVABLE_ROLES

    rows = []
    for obj in _env_spec(env_spec).objects:
        if obj.extent is None or obj.role not in MOVABLE_ROLES or obj.fixed_base:
            continue
        z = delivered_z(obj)
        if z is None:
            continue
        gap = float(obj.position[2] + z[0] - obj.bottom)
        if abs(gap) > BOUND_TOLERANCE_M + 1e-9:   # the rule keeps the box up to the tolerance itself
            rows.append(dict(a=obj.name, b="planned box", pair="bound", depth=round(abs(gap), 5),
                             side="float" if gap > 0 else "sink", exception=None))
    return rows


def _twin_rooted(spec) -> frozenset:
    "The welded links of a twin ``EnvSpec``'s robot (:func:`rooted_links`); DROID's base column too."
    from realm.environments import view_setup
    from realm.robots import occupancy
    from realm.robots.registry import shared_profiles

    PROFILES = shared_profiles()

    if spec.transfer is not None:
        return rooted_links(occupancy.load(occupancy.shared_occupancy_name(PROFILES[spec.transfer.robot]())))
    _, model, _ = view_setup.droid_link_poses(spec.robot)
    return rooted_links(model) | {"base_column"}


# ------------------------------------------------------------------------------------------------
# cells
# ------------------------------------------------------------------------------------------------
def _summarise(cell, rows, rollouts) -> dict:
    violations = [r for r in rows if r["exception"] is None]
    excepted = Counter(r["exception"] for r in rows if r["exception"] is not None)
    worst = max(violations, key=lambda r: r["depth"], default=None)
    return dict(cell, status="ok", rollouts=rollouts, violations=len(violations), excepted=dict(excepted),
                max_depth=0.0 if worst is None else worst["depth"], rows=violations[:20],
                worst=None if worst is None else f"run {worst['run']}: {worst['a']} x {worst['b']} "
                                                 f"{worst['depth'] * 1000:.1f} mm ({worst['pair']})")


def native_cell(robot, task, kind, seed, repeats) -> dict:
    "Audit of one native shared cell: rollouts 0..repeats-1 on one generator, as ``shared_eval`` plans them."
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.shared_planner import build_plan, refuse_empty_clutter
    from realm.environments.task_specs import load_spec, registry
    from realm.placement import PlacementError
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    cell = dict(suite="native", robot=robot, task=task, kind=kind, seed=seed)
    profile, spec, reg = ROBOTS[robot](), load_spec(task), registry()
    rng = np.random.default_rng(seed)
    rows, plans, scene = [], [], None
    try:
        for run_id in range(repeats):
            plan = build_plan(spec, profile, rng, [run_id], kind, "studio")
            plans.append(plan)
            scene = scene or native_scene(plan, profile)
            for episode in plan["episodes"]:
                bodies = native_bodies(plan, episode, scene, reg)
                rows += [dict(r, run=episode["run_id"]) for r in pair_rows(bodies)]
        refuse_empty_clutter(plans)
    except UnsupportedCell as exc:
        return dict(cell, status="refused", reason=str(exc)[:200])
    except PlacementError as exc:
        return dict(cell, status="unplannable", reason=str(exc)[:200])
    except Exception as exc:  # noqa: BLE001 - a planning failure is a row, not a crash of the audit
        return dict(cell, status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
    out = _summarise(cell, rows, len(plans))
    clutter = [e["clutter"] for p in plans for e in p["episodes"] if "clutter" in e]
    if clutter:
        out["clutter"] = {k: sum(c[k] for c in clutter) for k in clutter[0]}
        out["clutter_dropped_per_rollout"] = dict(Counter(c["dropped"] for c in clutter))
    return out


def twin_cell(robot, task, kind, seed, repeats) -> dict:
    "Audit of one twin cell: ``layout_diversity.plan_env`` per rollout on one generator."
    from realm.environments.capabilities import UnsupportedCell
    from realm.placement import PlacementError
    from tooling.physics.layout_diversity import plan_env

    cell = dict(suite="twin", robot=robot, task=task, kind=kind, seed=seed)
    rng = np.random.default_rng(seed)
    rows, delivered, fallback = [], [], Counter()
    try:
        for run_id in range(repeats):
            env_spec = plan_env(robot, task, kind, rng, run_id, seed)
            rows += [dict(r, run=run_id) for r in pair_rows(twin_bodies(env_spec, robot))]
            delivered += [dict(r, run=run_id) for r in pair_rows(twin_bodies(env_spec, robot, delivered=True))
                          + bound_rows(env_spec)]
            fallback.update(fallback_objects(env_spec))
    except (UnsupportedCell, NotImplementedError) as exc:
        return dict(cell, status="refused", reason=f"{type(exc).__name__}: {exc}"[:200])
    except PlacementError as exc:   # the drivers' third outcome (stream_preflight.UnplannableCell)
        return dict(cell, status="unplannable", reason=str(exc)[:200])
    except Exception as exc:  # noqa: BLE001
        return dict(cell, status="error", reason=f"{type(exc).__name__}: {exc}"[:300])
    out = _summarise(cell, rows, repeats)
    flagged = [r for r in delivered if r["exception"] is None]
    worst = max(flagged, key=lambda r: r["depth"], default=None)
    out.update(fallback=dict(fallback), delivered_violations=len(flagged), delivered_rows=flagged[:20],
               delivered_kinds=dict(Counter(r.get("side", r["pair"]) for r in flagged)),
               delivered_worst=None if worst is None else f"run {worst['run']}: {worst['a']} x {worst['b']} "
                                                          f"{worst['depth'] * 1000:.1f} mm ({worst.get('side', worst['pair'])})")
    return out


def audit_cell(args) -> dict:
    suite, robot, task, kind, seed, repeats = args
    return (twin_cell if suite == "twin" else native_cell)(robot, task, kind, seed, repeats)


def cells(suites=("twin", "native"), robots=None, tasks=None, kinds=None, seeds=None, repeats=25) -> list:
    "The stream census's cells at each seed: ``(suite, robot, task, kind, seed, repeats)``."
    from realm.config.shared import DEFAULT_SEED
    from tooling.physics.stream_census import cells as census_cells

    return [(*c, seed, repeats) for c in census_cells(tuple(suites), robots, tasks, kinds)
            for seed in (seeds or (DEFAULT_SEED,))]


def run(groups, jobs=1) -> list:
    if jobs <= 1:
        return [audit_cell(g) for g in groups]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(audit_cell, groups, chunksize=2))


def summary(results) -> dict:
    "Counts per suite / robot / kind: cells, cells with a violation, violations, excepted pairs."
    table = defaultdict(Counter)
    for r in results:
        key = (r["suite"], r["robot"], r["kind"])
        table[key]["cells"] += 1
        table[key][r["status"]] += 1
        if r["status"] == "ok":
            table[key]["violating_cells"] += r["violations"] > 0
            table[key]["violations"] += r["violations"]
            table[key]["excepted"] += sum(r["excepted"].values())
    return {" ".join(k): dict(v) for k, v in sorted(table.items())}


def markdown(results) -> str:
    ok = [r for r in results if r["status"] == "ok"]
    bad = sorted((r for r in ok if r["violations"]), key=lambda r: -r["max_depth"])
    lines = ["# Reset-geometry audit", "",
             f"{len(results)} cells: {len(ok)} audited, {sum(r['status'] == 'refused' for r in results)} refused, "
             f"{sum(r['status'] == 'error' for r in results)} errors; {len(bad)} cells with a violation "
             f"(> {TOLERANCE_M * 1000:.0f} mm), {sum(r['violations'] for r in ok)} violating pairs; "
             f"{sum(sum(r['excepted'].values()) for r in ok)} excepted pairs.", "",
             f"Delivered colliders (twin cells): {sum(bool(r.get('delivered_violations')) for r in ok)} cells flagged, "
             f"{sum(r.get('delivered_violations', 0) for r in ok)} rows "
             f"({dict(sum((Counter(r.get('delivered_kinds') or {}) for r in ok), Counter()))}); "
             f"objects on the extent-box fallback (no measured hull): "
             f"{dict(sum((Counter(r.get('fallback') or {}) for r in ok), Counter()))}.", "",
             "| suite | robot | kind | cells | violating cells | violations | excepted |", "|---|---|---|---|---|---|---|"]
    for key, c in summary(results).items():
        suite, robot, kind = key.split(" ")
        lines.append(f"| {suite} | {robot} | {kind} | {c.get('cells', 0)} | {c.get('violating_cells', 0)} | "
                     f"{c.get('violations', 0)} | {c.get('excepted', 0)} |")
    lines += ["", "## Violating cells", ""]
    lines += [f"- {r['suite']} {r['robot']} {r['task']} {r['kind']} seed {r['seed']}: {r['violations']} pairs, "
              f"worst {r['worst']}" for r in bad] or ["none"]
    flagged = sorted((r for r in ok if r.get("delivered_violations")), key=lambda r: (r["task"], r["kind"], r["seed"]))
    lines += ["", "## Cells flagged on delivered colliders", ""]
    lines += [f"- {r['suite']} {r['robot']} {r['task']} {r['kind']} seed {r['seed']}: {r['delivered_violations']} rows "
              f"{r['delivered_kinds']}, worst {r['delivered_worst']}" for r in flagged] or ["none"]
    errors = [r for r in results if r["status"] == "error"]
    if errors:
        lines += ["", "## Errors", ""] + [f"- {r['suite']} {r['robot']} {r['task']} {r['kind']}: {r['reason']}"
                                          for r in errors]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=["twin", "native"])
    parser.add_argument("--robots", nargs="*")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--kinds", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    from realm.realm_logging import registry_sha256

    results = run(cells(args.suites, args.robots, args.tasks, args.kinds, args.seeds, args.repeats), args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(registry_sha256=registry_sha256(), tolerance_m=TOLERANCE_M, exceptions=EXCEPTIONS,
                   summary=summary(results), cells=results)
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=1, default=float) + "\n")
    text = markdown(results)
    args.out.with_suffix(".md").write_text(text)
    print(text.split("\n## ")[0])
    violating = sum(r.get("violations", 0) + r.get("delivered_violations", 0) for r in results)
    errors = sum(r["status"] == "error" for r in results)
    return 1 if violating or errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
