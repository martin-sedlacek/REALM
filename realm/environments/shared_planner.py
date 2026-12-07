"Sample complete bimanual episodes before constructing a scene."

from __future__ import annotations

import copy
import hashlib
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm
from realm.assets import semantics
from realm.assets.registry import stand_in_categories
from realm.config.shared import DEFAULT_BELT_SPEED, DEFAULT_SEED
from realm.geometry import quat_rows_xyzw
from realm.assets.wrappers import is_built, pool_extent
from realm.environments.perturbations.structural import STRUCTURAL, change_task
from realm.environments.perturbations.semantic_variants import variants
from realm.environments.availability import is_twin
from realm.environments.capabilities import UnsupportedCell, check_task
from realm.environments.perturbations.registry import PERTURBATION_FNS
from realm.environments.perturbations.v_bg import draw_room
from realm.environments.seeding import task_stream
from realm.environments.shared_reader import stage_named
from realm.environments.task_specs import asset_key, for_embodiment, prepare_spec, registry
from realm.environments.view_setup import shared_robot_boxes
from realm.sim.step_rules import FLOOR_CLEARANCE, TABLE_CLEARANCE, table_heights

KINDS = tuple(PERTURBATION_FNS)

#: V-SC: candidate models per distractor slot, and the largest extent (m) a candidate is drawn at (shrunk to it).
POOL_SIZE = 4
POOL_MAX_DIM = 0.12
#: Spare pool models wait off the table on a grid (torso frame, m), POOL_DROP_M above the floor.
POOL_ORIGIN = (-0.6, -0.75)
POOL_PITCH = (0.25, 0.3)
POOL_COLUMNS = 6
POOL_FLOOR_Z = -0.75
POOL_DROP_M = 0.005
#: Where a V-SC slot's own (replaced) object is parked on the floor: (x, y0) plus SLOT_PARK_PITCH per slot.
SLOT_PARK = (-0.6, 1.0)
SLOT_PARK_PITCH = 0.3
#: Sampling zones (x_min, x_max, y_min, y_max; torso frame) of VB-POSE's main object and V-SC's swapped slots.
VB_POSE_ZONE = (0.24, 0.44, -0.22, 0.22)
V_SC_ZONE = (0.20, 0.55, -0.40, 0.40)
#: VB-POSE yaw noise std (rad): small for a lid (its hinge must stay reachable), a full turn otherwise.
LID_YAW_STD = 0.15
LID_TASK_TYPES = ("open_lid", "close_lid")
#: Footprint radius (m) reserved around each hand, and the second disc reserved ahead of it.
HAND_RADIUS = 0.05
HAND_AHEAD = [0.07, 0]
#: Clearance (m) between sampled footprints and the draws before a slot keeps its authored spot.
FREE_SPOT_GAP = 0.035
FREE_SPOT_TRIES = 4000
#: ``R[2, 2]`` above which an object stands upright: its footprint is its own rectangle turned by its yaw.
UPRIGHT_MIN_COS = 0.999
#: The torso frame's x / y axes: the footprint frame of an axis-aligned rectangle.
AXES = ((1.0, 0.0), (0.0, 1.0))
#: V-VIEW: head-camera translation (m) and pitch / yaw (deg) jitter bounds.
VIEW_SHIFT_M = 0.02
VIEW_TURN_DEG = 5
#: V-LIGHT: largest key-light tilt (deg).
LIGHT_TILT_MAX_DEG = 40


def pool_origin_x(robot) -> float:
    """The pool grid's first row (torso-frame x, m): POOL_ORIGIN's, or farther back so the largest pool model keeps
    FREE_SPOT_GAP from the robot's start-pose occupancy (YAM's mount frame reaches torso x -0.55)."""
    rear = min(float(pts[:, 0].min()) for pts in _robot_corners(robot))
    return min(POOL_ORIGIN[0], rear - FREE_SPOT_GAP - POOL_MAX_DIM / 2)


def _robot_corners(robot):
    "Per start-pose occupancy box of ``robot``: its eight corners in the torso frame, (8, 3)."
    to_torso = pm.inv(np.asarray(robot.torso_in_base(), float))
    for box in shared_robot_boxes(robot):
        lo, hi = box["lower"], box["upper"]
        corners = np.array([[a, b, c, 1.0] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        yield pm.matmul(pm.matmul(corners, np.asarray(box["pose"], float).T), to_torso.T)[:, :3]


def robot_footprints(robot, table_z_in_torso) -> list:
    """``(rect, bottom, top)`` per start-pose occupancy box of ``robot``: its torso-frame AABB footprint and its height
    range (m above the table). An object whose height range meets it keeps clear of ``rect``."""
    out = []
    for pts in _robot_corners(robot):
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        rect = (((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2), ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2), AXES)
        out.append((rect, float(lo[2]) - table_z_in_torso, float(hi[2]) - table_z_in_torso))
    return out


def pool_specs(spec, origin_x=POOL_ORIGIN[0]):
    """A fixed four-candidate pool per slot keeps clone topology independent of episode draws; the spare models wait
    on the floor grid from ``origin_x`` (``pool_origin_x``) back."""
    entries = registry()
    taken = {o["asset"].get("category") for o in spec["objects"]}
    used = {asset_key(o["asset"]) for o in spec["objects"]}
    protected = set().union(*(semantics.package_codes(semantics.registry_package(asset_key(o["asset"]),
                              entries.get(asset_key(o["asset"]), {})))
                              for o in spec["objects"] if o["role"] in ("main", "target")))
    candidates = sorted(
        k for k, r in entries.items()
        if is_built(r)
        and k not in used and r["category"] not in taken
        and not semantics.package_codes(semantics.registry_package(k, r)) & protected
        and not r.get("joints"))
    pools, objects = {}, []
    # A51.4: what a stage reads (main, target, the rubric's placements / pyramid) is never replaced.
    immutable = {i["name"] if isinstance(i, dict) else i for i in (spec.get("rubric") or {}).get("immutables", ())}
    immutable |= stage_named(spec)
    for obj in spec["objects"]:
        if obj["role"] != "distractor" or obj["name"] in immutable:
            continue
        offset = int.from_bytes(hashlib.sha256(obj["name"].encode()).digest()[:4], "little")
        pools[obj["name"]] = []
        for i in range(min(POOL_SIZE, len(candidates))):
            key = candidates[(offset + i) % len(candidates)]
            size = pool_extent(entries[key], POOL_MAX_DIM)
            name = f"vsc_{obj['name']}_{i}"
            pools[obj["name"]].append(name)
            objects.append(dict(
                name=name, role="pool", bounding_box=list(size),
                asset=dict(source="registry", key=key, category=entries[key]["category"]),
                xy_torso=[origin_x - POOL_PITCH[0] * (len(objects) // POOL_COLUMNS),
                          POOL_ORIGIN[1] + POOL_PITCH[1] * (len(objects) % POOL_COLUMNS)],
                orientation_torso_xyzw=[0, 0, 0, 1],
                centre_z_above_table=POOL_FLOOR_Z + size[2] / 2 + POOL_DROP_M))
    return pools, objects


def _rect_distance_sq(xy, rect) -> float:
    "Squared distance (m^2) from torso-frame point ``xy`` to ``rect`` = (centre, half, axes) (0 inside)."
    (cx, cy), (hx, hy), ((ax, ay), (bx, by)) = rect
    dx, dy = xy[0] - cx, xy[1] - cy
    qx, qy = max(abs(ax * dx + ay * dy) - hx, 0.0), max(abs(bx * dx + by * dy) - hy, 0.0)
    return qx * qx + qy * qy


def _clear_of_areas(xy, radius, areas, supports) -> bool:
    """Whether a disc of ``radius`` at ``xy`` keeps FREE_SPOT_GAP from every rectangle of ``areas`` and lies wholly on
    or wholly off every static support of ``supports`` (a straddling draw is redrawn)."""
    for rect in areas:
        limit = radius + FREE_SPOT_GAP
        if _rect_distance_sq(xy, rect) < limit * limit:
            return False
    for support in supports:
        (cx, cy), (hx, hy) = support["centre"], support["half"]
        inside = abs(xy[0] - cx) + radius <= hx and abs(xy[1] - cy) + radius <= hy
        if not inside and _rect_distance_sq(xy, (support["centre"], support["half"], AXES)) < radius * radius:
            return False
    return True


def _free_spot(rng, occupied, radius, zone, areas=(), supports=()):
    """A uniform spot in ``zone`` FREE_SPOT_GAP clear of ``occupied`` discs and ``areas`` rectangles and not
    straddling a static support (``_clear_of_areas``), else None; two draws per try."""
    bounds = [(lo + radius, hi - radius) if hi - lo > 2 * radius else ((lo + hi) / 2,) * 2
              for lo, hi in (zone[:2], zone[2:])]
    checks = []
    for pos, other in occupied:
        limit = radius + other + FREE_SPOT_GAP
        # The scalar sum can round unlike NumPy's dot: near the boundary keep the original norm (bit identity).
        lower = upper = float("nan")
        if 1e-100 < limit < 1e100 and np.isfinite(pos).all() and np.asarray(pos).dtype.itemsize <= 8:
            squared = float(limit) ** 2
            margin = 8 * np.finfo(float).eps * squared
            lower, upper = squared - margin, squared + margin
        checks.append((pos, limit, lower, upper, float(pos[0]), float(pos[1])))
    for _ in range(FREE_SPOT_TRIES):
        xy = [rng.uniform(*bound) for bound in bounds]
        for pos, limit, lower, upper, px, py in checks:
            dx, dy = xy[0] - px, xy[1] - py
            squared = dx * dx + dy * dy
            if squared >= upper:
                continue
            if squared < lower or not pm.norm(np.asarray(xy) - pos) >= limit:
                break
        else:
            if _clear_of_areas(xy, radius, areas, supports):
                return xy
    return None


def scene_supports(spec) -> list:
    """The supports a task's ``scene:`` builds besides the table, torso frame: ``centre`` (x, y), ``half`` (x, y),
    ``top`` (m above the table) and ``moving`` (a surface velocity: the shared engine drives what rests on it)."""
    out = []
    conv = (spec.get("scene") or {}).get("conveyor")
    if conv:
        length, width, height = (float(v) for v in conv["size"])   # along the belt (y), across (x), height
        out.append(dict(centre=tuple(float(v) for v in conv["centre_xy_torso"]), half=(width / 2, length / 2),
                        top=height, moving=float(conv.get("speed", DEFAULT_BELT_SPEED)) != 0.0))
    return out


def footprint(obj) -> tuple:
    """(centre, half, axes) of an object's torso-frame footprint: its own rectangle turned by its yaw when upright,
    else the footprint of its rotated box's AABB."""
    rows = quat_rows_xyzw(obj["orientation_torso_xyzw"])
    half = [float(v) / 2 for v in obj["bounding_box"]]
    centre = (float(obj["xy_torso"][0]), float(obj["xy_torso"][1]))
    if rows[2][2] > UPRIGHT_MIN_COS:
        return centre, (half[0], half[1]), ((rows[0][0], rows[1][0]), (rows[0][1], rows[1][1]))
    return centre, tuple(sum(abs(rows[i][j]) * half[j] for j in range(3)) for i in range(2)), AXES


def footprint_radius(obj) -> float:
    "Radius (m) of the circle about its centre that holds ``obj``'s plan view at any yaw (its oriented box's)."
    rows = quat_rows_xyzw(obj["orientation_torso_xyzw"])
    half = [float(v) / 2 for v in obj["bounding_box"]]
    return max(pm.norm(np.array([sum(rows[i][j] * s[j] * half[j] for j in range(3)) for i in range(2)]))
               for s in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)))


def vertical_half(obj) -> float:
    "Half the vertical extent (m) of ``obj``'s box in its authored orientation (yaw about z keeps it)."
    rows = quat_rows_xyzw(obj["orientation_torso_xyzw"])
    return sum(abs(rows[2][j]) * float(obj["bounding_box"][j]) / 2 for j in range(3))


def _rect_overlap(a, b) -> float:
    "Overlap (m) of footprints ``a`` and ``b`` ((centre, half, axes)): the SAT minimum over their 4 axes, <= 0 apart."
    (ac, ah, aa), (bc, bh, ba) = a, b
    d = (bc[0] - ac[0], bc[1] - ac[1])
    best = float("inf")
    for axis in (*aa, *ba):
        reach = sum(h * abs(u[0] * axis[0] + u[1] * axis[1]) for h, u in zip(ah, aa))
        reach += sum(h * abs(u[0] * axis[0] + u[1] * axis[1]) for h, u in zip(bh, ba))
        best = min(best, reach - abs(d[0] * axis[0] + d[1] * axis[1]))
    return best


def main_conflicts(spec, robot_rects) -> dict:
    """What the main object of ``spec`` cuts at reset, with the footprint overlap (m): every object it overlaps by
    more than 1 mm at an overlapping height (an open container holding it excepted), and the robot's start-pose
    boxes (``robot_footprints`` indices) that meet its height range."""
    main = next(o for o in spec["objects"] if o["role"] == "main")
    rect, half = footprint(main), vertical_half(main)
    low, high = main["centre_z_above_table"] - half, main["centre_z_above_table"] + half
    out, centre = {}, main["xy_torso"]
    for other in spec["objects"]:
        if other is main or (_open_container(other) and _rect_distance_sq(centre, footprint(other)) == 0.0):
            continue   # held in an open container by design
        other_half = vertical_half(other)
        if min(high, other["centre_z_above_table"] + other_half) - max(low, other["centre_z_above_table"] - other_half) \
                > 1e-3:
            out[other["name"]] = _rect_overlap(rect, footprint(other))
    out.update({("robot", i): _rect_overlap(rect, r) for i, (r, bottom, top) in enumerate(robot_rects)
                if bottom < high and top > low})
    return {key: depth for key, depth in out.items() if depth > 1e-3}


def _open_container(obj) -> bool:
    "A generated open box, a registry vessel or a container stand-in category (``stand_in_shapes.yaml``)."
    asset = obj["asset"]
    return (asset.get("source") == "generated" or bool((registry().get(asset_key(asset)) or {}).get("vessel"))
            or asset.get("category") in stand_in_categories()["containers"])


def no_worse(changed: dict, authored: dict) -> bool:
    "Whether ``changed`` conflicts (``main_conflicts``) add nothing to ``authored``'s and deepen none by over 1 mm."
    return all(depth <= authored.get(key, 0.0) + 1e-3 for key, depth in changed.items())


def refuse_empty_clutter(plans) -> None:
    """A51.2: a V-SC stream that substitutes no clutter model in any rollout is a declared refusal, not a Default."""
    episodes = [e for plan in plans if plan.get("perturbation") == "V-SC" for e in plan.get("episodes", ())
                if "clutter" in e]
    if episodes and not any(e["clutter"]["substituted"] for e in episodes):
        raise UnsupportedCell("V-SC: no clutter model fits anywhere in this stream (every draw was dropped or kept)")


def build_plan(task, robot, rng, run_ids, kind="Default", background="studio", *, hand_positions=None,
               seed=DEFAULT_SEED):
    """One shared-engine plan. ``seed`` is the run's seed, provenance only (the draws come from ``rng``): a twin's
    ``ScenePlan`` records it, a native plan has no seed field."""
    from realm.environments import twin_transfer

    if is_twin(task):
        return twin_transfer.build_plan(task, robot, rng, run_ids, kind, background, seed=seed)
    if kind not in KINDS:
        raise ValueError(f"unknown perturbation {kind!r}; choose from {KINDS}")
    spec = for_embodiment(prepare_spec(task, robot.knobs), robot)
    check_task(spec, robot)
    if kind in STRUCTURAL:
        if len(run_ids) != 1:
            raise ValueError(f"{kind} changes scene topology; evaluate it with one environment per wave")
        table_z = table_heights(robot.torso_in_base(), robot.knobs.table_z, spec.get("scene") or {},
                                robot.table_z_in_torso(), robot.floor_z).table_z_in_torso
        rects, authored = robot_footprints(robot, table_z), spec
        spec = change_task(spec, kind, task_stream(rng, task),
                           fits=lambda out: no_worse(main_conflicts(out, rects), main_conflicts(authored, rects)))
        check_task(spec, robot)
    pools, extras = pool_specs(spec, pool_origin_x(robot)) if kind == "V-SC" else ({}, [])
    if kind == "V-SC" and not pools:
        raise UnsupportedCell("V-SC: task has no replaceable distractor slots")
    objects = {o["name"]: o for o in spec["objects"] + extras}
    hands = robot.planning_hand_positions() if hand_positions is None else hand_positions
    moved = {o["name"] for o in spec["objects"] if o["role"] == "main"} if kind == "VB-POSE" else set(pools)
    heights = table_heights(robot.torso_in_base(), robot.knobs.table_z, spec.get("scene") or {},
                            robot.table_z_in_torso(), robot.floor_z)
    robot_rects = robot_footprints(robot, heights.table_z_in_torso) if kind in ("VB-POSE", "V-SC") else []
    episodes = []
    for run_id in run_ids:
        episode_rng = task_stream(rng, task)
        episode = dict(run_id=int(run_id), prompt=spec["prompt"], poses={}, camera=None, light=None, room=None)
        occupied = [(hand[:2], HAND_RADIUS) for hand in hands]
        occupied += [(hand[:2] + HAND_AHEAD, HAND_RADIUS) for hand in hands]
        if kind.startswith("S-"):
            choices = variants(spec, kind)
            episode["prompt"] = choices[int(episode_rng.integers(len(choices)))]
        elif kind == "V-AUG":
            from realm.environments.perturbations.v_aug import draw_image_aug

            episode["image_aug"] = draw_image_aug(episode_rng)
        elif kind == "B-HOBJ":
            from realm.environments.perturbations.b_hobj import draw_physics_factors

            episode["physics"] = draw_physics_factors(episode_rng)
        elif kind in ("VB-POSE", "V-SC"):
            _place_moved(spec, episode, episode_rng, moved, pools, objects, occupied,
                         Surroundings(heights.floor_z - heights.table_top_z, tuple(robot_rects)))
        elif kind == "V-VIEW":
            episode["camera"] = dict(
                translation=episode_rng.uniform(-VIEW_SHIFT_M, VIEW_SHIFT_M, 3).tolist(),
                angles=episode_rng.uniform(-np.radians(VIEW_TURN_DEG), np.radians(VIEW_TURN_DEG), 2).tolist())
        elif kind == "V-BG":
            episode["room"] = draw_room(episode_rng)
        elif kind == "V-LIGHT":
            from realm.environments.perturbations.v_light import draw_light

            light = draw_light(episode_rng)
            episode["light"] = dict(scale=light["scale"], color=light["color"],
                                    tilt=float(episode_rng.uniform(0, LIGHT_TILT_MAX_DEG)),
                                    azimuth=float(episode_rng.uniform(-np.pi, np.pi)))
        episodes.append(episode)
    placeholders = [o["name"] for o in spec["objects"]
                    if o["asset"]["source"] not in ("primitive", "generated") and asset_key(o["asset"]) not in registry()]
    plan = dict(schema_version=1, configuration=robot.knobs.as_dict(), robot=robot.key, task=copy.deepcopy(spec),
                perturbation=kind, background=background, pool=extras, episodes=episodes, placeholders=placeholders)
    if hasattr(robot, "provenance"):
        plan["robot_provenance"] = robot.provenance
    return plan


class Surroundings(NamedTuple):
    """What a moved object keeps clear of besides other objects: the floor's depth below the table (m, negative) and
    the robot's start-pose boxes as ``(rect, bottom, top)`` (``robot_footprints``)."""
    floor_below_table: float
    robot_rects: tuple = ()


def _place_moved(spec, episode, rng, moved, pools, objects, occupied, around: Surroundings):
    """A new spot and yaw per moved slot in spec order; V-SC (``pools``: its candidate models per slot; empty under
    VB-POSE) first draws the slot's model from its pool. Each pose is the object's resting place in the torso frame,
    as the task's objects are given (``xy_torso``, ``centre_z_above_table``, ``orientation_torso_xyzw``).

    A spot keeps clear of the hands and the placed models (``occupied`` discs), of every object not moved (its own
    footprint), of every moving support (A51.1: a belt is occupied area, never a rest surface), of the robot's
    start-pose boxes that meet the object's height range (``around.robot_rects``) and, under V-SC, of the
    replaced slots' authored footprints; a draw straddling a static support is redrawn. VB-POSE keeps the
    object's height; V-SC rests the drawn model on the highest static support under it (else the table) by its
    oriented box, and parks the slot's own object on the floor (``around.floor_below_table``). With no free
    spot a slot keeps its authored pose whole; a drawn pool model is dropped (V-SC: ``episode["clutter"]`` counts
    the substituted, the relocated and the dropped)."""
    kind = "V-SC" if pools else "VB-POSE"
    supports = scene_supports(spec)
    static = [support for support in supports if not support["moving"]]
    areas = [(support["centre"], support["half"], AXES) for support in supports if support["moving"]]
    areas += [footprint(o) for o in spec["objects"] if o["name"] not in moved]
    if kind == "V-SC":
        areas += [footprint(objects[slot]) for slot in moved]
    clutter = dict(substituted=0, relocated=0, dropped=0)
    for slot in (o["name"] for o in spec["objects"] if o["name"] in moved):
        name = slot
        if kind == "V-SC":
            choices = [slot] + pools[slot]
            name = choices[int(rng.integers(len(choices)))]
            episode["poses"][slot] = _resting(
                objects[slot], [SLOT_PARK[0], SLOT_PARK[1] + SLOT_PARK_PITCH * list(pools).index(slot)],
                around.floor_below_table + vertical_half(objects[slot]) + FLOOR_CLEARANCE)
        radius = footprint_radius(objects[name])
        if kind == "VB-POSE":
            low = objects[name]["centre_z_above_table"] - vertical_half(objects[name])
            high = low + 2 * vertical_half(objects[name])
        else:
            low, high = 0.0, max([s["top"] for s in static], default=0.0) + 2 * vertical_half(objects[name]) + TABLE_CLEARANCE
        reach = areas + [rect for rect, bottom, top in around.robot_rects if bottom < high and top > low]
        xy = _free_spot(rng, occupied, radius, VB_POSE_ZONE if kind == "VB-POSE" else V_SC_ZONE, reach, static)
        if kind == "VB-POSE":
            yaw = float(rng.normal(0, LID_YAW_STD if spec["task_type"] in LID_TASK_TYPES else np.pi))
            height = objects[name]["centre_z_above_table"]
        else:
            yaw = float(rng.uniform(-np.pi, np.pi))
        if xy is None:
            if name == slot:   # its authored pose, whole
                obj = objects[name]
                episode["poses"][name] = dict(xy_torso=[float(v) for v in obj["xy_torso"]],
                                              centre_z_above_table=float(obj["centre_z_above_table"]),
                                              orientation_torso_xyzw=[float(v) for v in obj["orientation_torso_xyzw"]])
                occupied.append((np.asarray(obj["xy_torso"], float), radius))
            else:
                clutter["dropped"] += 1   # the slot's own object stays parked; the drawn model stays in the pool
            continue
        if kind == "V-SC":
            under = [s["top"] for s in static if abs(xy[0] - s["centre"][0]) + radius <= s["half"][0]
                     and abs(xy[1] - s["centre"][1]) + radius <= s["half"][1]]
            height = max(under, default=0.0) + vertical_half(objects[name]) + TABLE_CLEARANCE
            clutter["substituted" if name != slot else "relocated"] += 1
        episode["poses"][name] = _resting(objects[name], xy, height, yaw)
        occupied.append((np.asarray(xy), radius))
    if kind == "V-SC":
        episode["clutter"] = clutter


def _resting(obj, xy, height, yaw=None) -> dict:
    "``obj`` at ``xy`` with its box centre ``height`` over the table, turned ``yaw`` (rad) about the torso's z."
    orientation = obj["orientation_torso_xyzw"]
    if yaw is not None:
        orientation = (Rotation.from_euler("z", yaw) * Rotation.from_quat(orientation)).as_quat()
    return dict(xy_torso=[float(v) for v in xy], centre_z_above_table=float(height),
                orientation_torso_xyzw=[float(v) for v in orientation])
