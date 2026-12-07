"""The open hand's envelope against the scene's delivered colliders (R5.3, A-R62.3 / A-R65): where a reference grasp
may put the open Robotiq at the end of its descent.

A reference pinch is clear when, with the hand open at the grasp pose (fingers down, closing along the pinch axis),
no delivered collider of the scene comes within ``its rest offset + MARGIN_M`` of any of the hand's colliders, the
volume between the two pads excepted (that is where the grasped object goes). The scripts (``reference_rollouts``)
take, among the candidate pinches, the clear one whose pad centre is nearest the object's centre of mass; with none
clear the cell's reference says "no clear pinch" (``grasp["clear"]`` False) and keeps today's pinch.

* **The hand** is the robot's collider census: ``realm/robots/occupancy/<asset>.json``, one box per link measured on
  the delivered colliders in the container (``tooling.robots.measure_occupancy``), posed at the reset posture with
  the gripper open (``view_setup.droid_link_poses``). The open hand is the gripper's base (the palm), both knuckles
  and both fingers of each side, as boxes in the EE frame (:func:`hand_boxes`).
* **The scene** is every planned object but the support surfaces, each as points sampled over the surface of the
  colliders the engine spawns (:func:`object_surfaces`: on PhysX the shipped SimReady package with its PhysX variant
  enabled, ``realm.assets.shipped``; a mesh collider is its triangles, a ``convexHull`` one the hull of its points,
  primitives their own shape), with each collider's authored ``physxCollision:restOffset`` (0 where unauthored).
  The support surface is the table plane: no hand collider below its top plus the margin.
* **The margin** ``MARGIN_M`` = 3 mm: the descent's tracking error, measured: the largest ``|EE - command|`` along z at
  the end of the descent among the unobstructed Default references of the R5.3 second pass (PhysX, 16 envs,
  173cd169: green block 2.3, spoon 2.4, marker 1.9, stack_cubes 2.7 mm; laneA/r53/p2_pinch_regress_*), rounded up.

The checks are numpy only (host-testable); reading the colliders needs pxr (the container, or a host env with
usd-core). VERIFY-IN-CONTAINER: the occupancy boxes are the delivered colliders (they are measured there), the shipped
packages' collider prims and rest offsets as PhysX reads them.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

#: The descent's tracking error, measured (module docstring), m.
MARGIN_M = 0.003
#: Surface sampling spacing (m): points closer than this cover a collider's faces.
SAMPLE_M = 0.002
#: The open hand: the gripper base (the palm) and the Robotiq's knuckles and fingers.
HAND_LINKS = ("base_link", "left_outer_knuckle", "left_outer_finger", "left_inner_finger", "left_inner_knuckle",
              "right_outer_knuckle", "right_outer_finger", "right_inner_finger", "right_inner_knuckle")
PAD_LINKS = ("left_inner_finger", "right_inner_finger")


# ------------------------------------------------------------------------------------------------
# the hand
# ------------------------------------------------------------------------------------------------
def hand_boxes(robot) -> list:
    """[(link, 4x4 pose in the EE frame, lower (3,), upper (3,))] of the open hand at the reset posture (the occupancy
    census' boxes, each in its link frame)."""
    from realm.environments import view_setup

    from scipy.spatial.transform import Rotation

    poses, model, definition = view_setup.droid_link_poses(robot)
    ee = poses[definition.ee_link].copy()
    # the EE frame the controller commands is the ee_link frame turned by ee_offset_rot (definition.ee_quat)
    ee[:3, :3] = ee[:3, :3] @ Rotation.from_quat(np.asarray(definition.ee_offset_rot, float)).as_matrix()
    inv = np.linalg.inv(ee)
    out = []
    for link in HAND_LINKS:
        if link not in model["links"] or link not in poses:
            continue
        box = model["links"][link]
        out.append((link, inv @ poses[link], np.asarray(box["lower"], float), np.asarray(box["upper"], float)))
    return out


def ee_matrix(ee_pos, ee_quat) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(np.asarray(ee_quat, float)).as_matrix()
    m[:3, 3] = np.asarray(ee_pos, float)
    return m


def _to_box_frame(points, pose):
    "Points (P, 3) of the env frame in a box's frame ``pose`` (4x4, env frame)."
    inv = np.linalg.inv(pose)
    return np.asarray(points, float) @ inv[:3, :3].T + inv[:3, 3]


def box_distance(local, lower, upper) -> np.ndarray:
    "(P,) each point's distance to the box (0 inside, local box frame)."
    d = np.maximum(np.maximum(lower - local, local - upper), 0.0)
    return np.linalg.norm(d, axis=1)


def pad_gap(boxes, ee_pose) -> tuple:
    """(4x4 env pose, lower, upper) of the volume between the two pads (the inner fingers' boxes): across, the space
    from one pad's inner face to the other's; along the other two axes, the overlap of the two pads' extents. Both
    inner fingers share the gripper base frame at the open posture (franka.usd authors them there)."""
    pads = [b for b in boxes if b[0] in PAD_LINKS]
    if len(pads) != 2:
        raise ValueError("pad_gap: the two inner fingers' boxes are needed")
    (_, pose, lo0, hi0), (_, pose1, lo1, hi1) = pads
    if not np.allclose(pose, pose1, atol=1e-6):
        raise ValueError("pad_gap: the inner fingers' frames differ at the open posture")
    across = int(np.argmax(np.abs((lo0 + hi0) / 2 - (lo1 + hi1) / 2)))
    lower, upper = np.maximum(lo0, lo1), np.minimum(hi0, hi1)
    a, b = sorted([(lo0, hi0), (lo1, hi1)], key=lambda x: x[0][across])
    lower[across], upper[across] = a[1][across], b[0][across]
    return ee_pose @ pose, lower, upper


# ------------------------------------------------------------------------------------------------
# the check
# ------------------------------------------------------------------------------------------------
def clearance(ee_pos, ee_quat, boxes, surfaces, table_z=None, margin=MARGIN_M) -> dict:
    """The open hand at (``ee_pos``, ``ee_quat``) (EE frame, env frame) against ``surfaces`` ([dict(name, points (P, 3)
    env frame, rest_offset)]): per (link, object) the smallest distance less that object's rest offset, the volume
    between the pads excepted; the table plane ``table_z`` as one more object. Returns dict(clear, clearance_m (the
    smallest such distance), blocking (link, object) of it, pairs)."""
    ee_pose = ee_matrix(ee_pos, ee_quat)
    gap_pose, gap_lo, gap_hi = pad_gap(boxes, ee_pose)
    best, worst = np.inf, None
    pairs = {}
    for s in surfaces:
        pts = np.asarray(s["points"], float)
        if not len(pts):
            continue
        in_gap = box_distance(_to_box_frame(pts, gap_pose), gap_lo, gap_hi) <= 0.0
        pts = pts[~in_gap]
        if not len(pts):
            continue
        for link, pose, lo, hi in boxes:
            d = float(box_distance(_to_box_frame(pts, ee_pose @ pose), lo, hi).min()) - float(s.get("rest_offset", 0.0))
            pairs[(link, s["name"])] = d
            if d < best:
                best, worst = d, (link, s["name"])
    if table_z is not None:
        for link, pose, lo, hi in boxes:
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            world = corners @ (ee_pose @ pose)[:3, :3].T + (ee_pose @ pose)[:3, 3]
            d = float(world[:, 2].min() - table_z)
            pairs[(link, "table")] = d
            if d < best:
                best, worst = d, (link, "table")
    return dict(clear=bool(best >= margin), clearance_m=float(best), blocking=worst, pairs=pairs)


# ------------------------------------------------------------------------------------------------
# the scene's delivered colliders (pxr)
# ------------------------------------------------------------------------------------------------
def _sample_triangles(tri, spacing=SAMPLE_M, rng=None) -> np.ndarray:
    "Points over triangles (T, 3, 3): every vertex plus area-weighted samples at about ``spacing``."
    rng = np.random.default_rng(0) if rng is None else rng
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.ceil(np.nan_to_num(area, nan=0.0) / (spacing * spacing)).astype(int).clip(0)
    idx = np.repeat(np.arange(len(tri)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
    return np.concatenate([tri.reshape(-1, 3), pts])


def _box_triangles(lo, hi) -> np.ndarray:
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return np.array([[c[q[0]], c[q[1]], c[q[2]]] for q in quads] + [[c[q[0]], c[q[2]], c[q[3]]] for q in quads])


def _hull_triangles(points) -> np.ndarray:
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    return points[hull.simplices]


def _expand(path: str) -> str:
    return os.path.expandvars(path.replace("${REALM_ASSET_ROOT}", os.environ.get("REALM_ASSET_ROOT", "")))


@lru_cache(maxsize=64)
def usd_collider_points(usd_path: str) -> tuple:
    """(points (P, 3) in the file frame (m), rest offset (m)) over the PhysX colliders of ``usd_path``: every prim with
    the collision API (the ``PhysX`` variant set to Enabled where one exists), a mesh as its triangles, a
    ``convexHull`` / ``boundingCube`` approximation as the hull / box of its points, a primitive as its extent box.
    The rest offset is the largest authored ``physxCollision:restOffset`` (0 unauthored)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(_expand(usd_path))
    root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    for prim in [root] + list(root.GetChildren()):
        sets = prim.GetVariantSets()
        if "PhysX" in sets.GetNames():
            sets.GetVariantSet("PhysX").SetVariantSelection("Enabled")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    cache = UsdGeom.XformCache()
    tris, rest = [], 0.0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        enabled = prim.GetAttribute("physics:collisionEnabled")
        if enabled and enabled.Get() is False:
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), float).T
        r = prim.GetAttribute("physxCollision:restOffset")
        if r and r.Get() is not None and np.isfinite(float(r.Get())):
            rest = max(rest, float(r.Get()) * mpu)
        approx = prim.GetAttribute("physics:approximation")
        approx = approx.Get() if approx else None
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get(), float)
            pts = (pts @ m[:3, :3].T + m[:3, 3]) * mpu
            if approx in ("convexHull", "convexDecomposition"):
                tri = _hull_triangles(pts)
            elif approx == "boundingCube":
                tri = _box_triangles(pts.min(0), pts.max(0))
            else:
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
                index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
                faces, k = [], 0
                for cnt in counts:
                    f = index[k:k + cnt]
                    faces += [(f[0], f[j], f[j + 1]) for j in range(1, cnt - 1)]
                    k += cnt
                tri = pts[np.asarray(faces, int)]
        else:
            bound = UsdGeom.Boundable(prim).ComputeLocalBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_)
            rng = bound.GetRange()
            lo, hi = np.asarray(rng.GetMin(), float), np.asarray(rng.GetMax(), float)
            box = _box_triangles(lo, hi).reshape(-1, 3)
            tri = ((box @ m[:3, :3].T + m[:3, 3]) * mpu).reshape(-1, 3, 3)
        tris.append(tri)
    if not tris:
        raise ValueError(f"{usd_path}: no collider")
    return _sample_triangles(np.concatenate(tris)), rest


def object_surfaces(spec, physics_family: str = "physx") -> list:
    """[dict(name, role, points (P, 3) env frame, rest_offset)] of every planned object but the support surfaces, as
    the engine spawns it (``realm.assets.shipped.engine_object``); a primitive as its planned box."""
    from realm.assets.shipped import engine_object
    from realm.sim.frames import aabb_bounds
    from tooling.physics import reference_rollouts as rr

    out = []
    main = spec.main_object()
    for obj in spec.objects:
        if obj.role == "surface" or obj.extent is None:
            continue
        lo, hi = (np.asarray(v, float) for v in aabb_bounds(obj.position, obj.extent, obj.orientation))
        gap = np.maximum(np.maximum(lo[:2] - np.asarray(main.position, float)[:2],
                                    np.asarray(main.position, float)[:2] - hi[:2]), 0.0)
        if obj.name != main.name and float(np.linalg.norm(gap)) > NEAR_M:
            continue            # beyond the reach of the open hand at any pinch of the main object: not read
        o = engine_object(obj, physics_family)
        source, why = "colliders", None
        if o.kind != "primitive" and o.usd_path:
            try:
                local, rest = usd_collider_points(o.usd_path)
                out.append(dict(name=obj.name, role=obj.role, points=np.asarray(rr.file_to_env(o, local), float),
                                rest_offset=rest, source=source))
                continue
            except Exception as exc:  # noqa: BLE001 - the planned box stands in, said so
                source, why = "planned box", f"{type(exc).__name__}: {str(exc).strip()[:120]}"
        else:
            source = "primitive box"
        lo, hi = (np.asarray(v, float) for v in aabb_bounds(o.position, o.extent, o.orientation))
        out.append(dict(name=obj.name, role=obj.role, points=_sample_triangles(_box_triangles(lo, hi)),
                        rest_offset=0.0, source=source, why=why))
    return out


def table_top(spec):
    "The support surface's top (env frame z), None without one."
    s = next((o for o in spec.objects if o.role == "surface"), None)
    return None if s is None else float(s.position[2] + s.height / 2)


# ------------------------------------------------------------------------------------------------
# the pinch
# ------------------------------------------------------------------------------------------------
#: Candidate shifts along the closing axis (m): the stroke the pads may slide while the chord stays inside them.
SHIFT_STEP_M = 0.002
PAD_HALF_OPEN = 0.0425
CHORD_INSET_M = 0.003


def _chord(point, closing, points, half_width) -> tuple:
    "(lo, hi) along ``closing`` from ``point`` of the main's points within COLUMN_RADIUS of the closing line."
    from tooling.physics import reference_rollouts as rr

    if points is None or not len(points):
        return -half_width, half_width
    rel = np.asarray(points, float)[:, :2] - np.asarray(point, float)[:2]
    u = np.asarray(closing, float)[:2]
    t = rel @ u
    near = np.linalg.norm(rel - t[:, None] * u, axis=1) <= rr.COLUMN_RADIUS
    return (float(t[near].min()), float(t[near].max())) if near.any() else (-half_width, half_width)


def centre_of_mass(surfaces, name) -> np.ndarray:
    "The main object's centre of mass, as the centroid of its collider surface samples (env frame)."
    s = next(s for s in surfaces if s["name"] == name)
    return np.asarray(s["points"], float).mean(axis=0)


#: Grasp depth (A-R66.1): the pinch may rise from the height rule's value in DEPTH_STEP_M steps while the pads keep at
#: least MIN_PAD_OVERLAP_M of the object between them (the pad span: finger points to tips, 35 mm). The floor is the
#: smallest pad overlap of a twin whose reference holds 16/16 with a body pinch: rotate_marker, 20.6 mm (R5.3 second
#: pass, 173cd169, laneA/r53/p2_pinch_regress_rotate_marker). pick_spoon's 2.9 mm (a 7.7 mm teaspoon pinched near its
#: bottom) is a thin-object special case and does not license thin grips elsewhere (A-R67). Of the clear heights the
#: deepest is taken.
DEPTH_STEP_M = 0.002
MIN_PAD_OVERLAP_M = 0.0206
#: Local thickness (A-R66.2): stations along the main object's principal axis (table plane) every STATION_M between
#: the 10th and 90th percentile of its points; at each, the cross-section of the points within COLUMN_RADIUS of the
#: station line, pinched across it (closing along the perpendicular) where it fits the stroke.
STATION_M = 0.01
#: Points farther than this (table plane) from the main object's centre cannot touch the open hand at its grasp.
NEAR_M = 0.30
#: The search stops at the first clear candidate in the order of the choice, and never looks farther than this from
#: the centre of mass (m): a pinch that far off cannot carry the object (the banana carries 10/16 at 30 mm off). The
#: chosen pinches of the ten twins lie within 30 mm (host table, lane_tables/r53/envelope_table2.md).
SEARCH_COM_M = 0.04


def pad_overlap(z, top, bottom) -> float:
    "The object's height between the pads (m) with the grasp point at ``z``: finger points to tips."
    from tooling.physics import reference_rollouts as rr

    return min(top, z + rr.GRASP_BEYOND_POINTS) - max(bottom, z - (rr.TIP_BEYOND_POINTS - rr.GRASP_BEYOND_POINTS))


def grasp_height(top, bottom, centre_z) -> float:
    "The height rule of ``reference_rollouts.grasp_for``: tips TIP_CLEARANCE above the bottom, pads OVERLAP_BELOW_TOP in."
    from tooling.physics import reference_rollouts as rr

    low = bottom + rr.TIP_CLEARANCE + (rr.TIP_BEYOND_POINTS - rr.GRASP_BEYOND_POINTS)
    return max(low, min(centre_z, top - rr.OVERLAP_BELOW_TOP))


def depths(z0, top, bottom, minimum=MIN_PAD_OVERLAP_M, step=DEPTH_STEP_M) -> list:
    "The grasp heights from ``z0`` upward in ``step`` while the pad overlap stays at least ``minimum`` (``z0`` first)."
    out, z = [z0], z0 + step
    while pad_overlap(z, top, bottom) >= minimum - 1e-12 and z <= top:
        out.append(round(z, 6))
        z += step
    return out


def thickness_stations(points, centre) -> list:
    """[(point (3,) at the height rule, closing (3,), half chord, top, bottom)] across the main object's own
    cross-section at stations along its principal axis (table plane), where the cross-section fits the stroke."""
    from tooling.physics import reference_rollouts as rr

    pts = np.asarray(points, float)
    if len(pts) < 10:
        return []
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    a = np.r_[vt[0], 0.0]
    b = np.r_[-vt[0][1], vt[0][0], 0.0]
    c = np.r_[pts[:, :2].mean(axis=0), 0.0]
    along = (pts - c) @ a
    across = (pts - c) @ b
    out = []
    lo, hi = np.percentile(along, [10, 90])
    for t in np.arange(np.ceil(lo / STATION_M) * STATION_M, hi + 1e-9, STATION_M):
        slab = np.abs(along - t) <= rr.COLUMN_RADIUS
        if slab.sum() < 3:
            continue
        w0, w1 = float(across[slab].min()), float(across[slab].max())
        if w1 - w0 > rr.MAX_PINCH_M:
            continue
        top, bottom = float(pts[slab, 2].max()), float(pts[slab, 2].min())
        z = grasp_height(top, bottom, (top + bottom) / 2)
        point = c + a * t + b * (w0 + w1) / 2
        out.append((np.r_[point[:2], z], b, (w1 - w0) / 2, top, bottom))
    return out


def envelope_pinch(spec, hand, surfaces, boxes=None, points=None, keep=False) -> dict:
    """``reference_rollouts.grasp_for``'s pinch, chosen by the open hand's envelope. Candidates (A-R62.3, A-R66):
    today's (the box centre, or both walls), and the main object's own cross-sections along its principal axis
    (:func:`thickness_stations`); each slid along its closing axis in SHIFT_STEP_M steps as far as the pads still span
    its chord, and raised in DEPTH_STEP_M steps while the pads keep MIN_PAD_OVERLAP_M (:func:`depths`). The hand is
    aimed fingers down. Choice: when today's pinch is clear it stays; otherwise the clear candidate whose pad centre lies nearest the centre of mass (table plane), the deepest
    of those; with none clear today's stays, ``clear`` False ("no clear pinch"). Adds ``clear``, ``clearance_m``,
    ``blocking``, ``com_distance_m``, ``moved_m``, ``overlap``, ``source`` and the candidate counts."""
    from tooling.physics import reference_rollouts as rr

    main = spec.main_object()
    boxes = hand_boxes(spec.robot) if boxes is None else boxes
    top_z = table_top(spec)
    own = next(s for s in surfaces if s["name"] == main.name)["points"]
    pts = own if points is None else points
    base = rr.grasp_for(main, rr._robot_xy(spec), pts)
    com = centre_of_mass(surfaces, main.name)
    centre = np.asarray(main.position, float)
    near = [dict(s, points=np.asarray(s["points"], float)[np.linalg.norm(np.asarray(s["points"], float)[:, :2]
                                                                            - centre[:2], axis=1) <= NEAR_M])
            for s in surfaces]
    (narrow, width), (wide, length) = rr.horizontal_axes(main)
    starts = []          # (point at today's height, closing, half chord, top, bottom, source)
    if base["how"] == "whole":
        starts.append((base["point"], base["closing"], width / 2, base["top"], base["bottom"], "box"))
        if length <= rr.MAX_PINCH_M:
            starts.append((base["point"], wide, length / 2, base["top"], base["bottom"], "box"))
    else:
        for s in (1.0, -1.0):
            c = centre + s * narrow * (width / 2 - rr.WALL_INSET)
            starts.append((np.r_[c[:2], base["point"][2]], base["closing"], rr.WALL_INSET, base["top"],
                           base["bottom"], "wall"))
    for point, closing, half, top, bottom in thickness_stations(own, centre):
        starts.append((point, closing, half, top, bottom, "thickness"))
    cands = []
    for start, closing, half, top, bottom, source in starts:
        closing = np.asarray(closing, float)
        lo, hi = _chord(start, closing, pts, half)
        s_lo, s_hi = hi - PAD_HALF_OPEN + CHORD_INSET_M, lo + PAD_HALF_OPEN - CHORD_INSET_M
        shifts = sorted({0.0, *np.round(np.arange(np.ceil(s_lo / SHIFT_STEP_M), np.floor(s_hi / SHIFT_STEP_M) + 1)
                                        * SHIFT_STEP_M, 6).tolist()}, key=abs)
        quat = hand.aim([0.0, 0.0, -1.0], closing)
        for shift in shifts:
            xy = (np.asarray(start, float) + closing * shift)[:2]
            for z in depths(float(start[2]), top, bottom):
                point = np.r_[xy, z]
                cands.append(dict(point=point, closing=closing, quat=quat, shift=shift, z=z, source=source,
                                  overlap=pad_overlap(z, top, bottom), top=top, bottom=bottom,
                                  com_distance_m=float(np.linalg.norm(point[:2] - com[:2]))))

    def evaluate(t):
        t.update(clearance(hand.ee_for(t["point"], t["quat"]), t["quat"], boxes, near, top_z))
        return t

    # today's pinch first (a clear pinch as shipped stays: the only clearance another can add to it is to the table,
    # which no reference needs); then in the order of the choice (nearest the centre of mass, the deepest first), up to
    # SEARCH_COM_M from it, stopping at the first clear one: the full sweep's choice, without evaluating the rest
    today = evaluate(cands[0])
    tried = [today]
    pick = today if today["clear"] else None
    rest = sorted(cands[1:], key=lambda t: (round(t["com_distance_m"], 4), -t["overlap"]))
    if pick is None or keep:
        for t in rest:
            if not keep and t["com_distance_m"] > SEARCH_COM_M:
                break
            tried.append(evaluate(t))
            if pick is None and t["clear"] and t["com_distance_m"] <= SEARCH_COM_M:
                pick = t
                if not keep:
                    break
    clear = [t for t in tried if t["clear"]]
    out = dict(base)
    if pick is None:
        out.update(clear=False, clearance_m=today["clearance_m"], blocking=today["blocking"],
                   com_distance_m=today["com_distance_m"], moved_m=0.0, source="today")
        best = max(tried, key=lambda t: t["clearance_m"])
        out["best_blocked"] = dict(point=best["point"].tolist(), clearance_m=best["clearance_m"],
                                   blocking=best["blocking"], source=best["source"], overlap=best["overlap"])
    else:
        out.update(point=pick["point"], closing=pick["closing"], clear=bool(pick["clear"]),
                   clearance_m=pick["clearance_m"], blocking=pick["blocking"], com_distance_m=pick["com_distance_m"],
                   moved_m=float(np.linalg.norm(pick["point"] - base["point"])), overlap=pick["overlap"],
                   top=pick["top"], bottom=pick["bottom"], source="today" if pick is today else pick["source"])
    out["candidates"] = len(cands)
    out["evaluated"] = len(tried)
    out["clear_candidates"] = len(clear)
    if keep:        # every candidate tried (host tables): point, source, overlap, clear, clearance, blocking
        out["tried"] = [{k: t[k] for k in ("point", "source", "shift", "z", "overlap", "clear", "clearance_m",
                                            "blocking", "com_distance_m")} for t in tried]
    return out


# ------------------------------------------------------------------------------------------------
# prepare once, on the host (A-R68): the pinch per env spec, cached by the spec's hash
# ------------------------------------------------------------------------------------------------
#: The rule's constants that a cached pinch depends on (a change of any invalidates the cache).
RULE_KEY = dict(margin=MARGIN_M, floor=MIN_PAD_OVERLAP_M, search_com=SEARCH_COM_M, near=NEAR_M, sample=SAMPLE_M,
                shift=0.002, depth=DEPTH_STEP_M, station=STATION_M)


def spec_key(spec) -> str:
    "sha256 of an env spec (its plan dict, keys sorted) and the rule's constants: the cache key of its pinch."
    import hashlib
    import json
    from dataclasses import asdict, is_dataclass

    body = asdict(spec) if is_dataclass(spec) else dict(spec)
    text = json.dumps(dict(spec=body, rule=RULE_KEY), sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _jsonable(grasp) -> dict:
    out = {}
    for k, v in grasp.items():
        if k == "tried":
            continue
        out[k] = v.tolist() if isinstance(v, np.ndarray) else (list(v) if isinstance(v, tuple) else v)
    return out


def cached_pinch(spec, cache_dir):
    "The prepared pinch of ``spec`` (a ``grasp_for``-shaped dict, arrays restored), None when not prepared."
    import json
    from pathlib import Path

    path = Path(cache_dir) / f"{spec_key(spec)}.json"
    if not path.exists():
        return None
    g = json.loads(path.read_text())
    for k in ("point", "closing"):
        g[k] = np.asarray(g[k], float)
    g["cached"] = path.name
    return g


def prepare(task, kind, seed, num_envs, cache_dir, physics_family="physx") -> list:
    """The envelope pinch of every env of a cell, computed on the host and written to ``cache_dir/<spec key>.json``
    (the GPU cell reads it with ``reference_rollouts --envelope --envelope_cache``). Returns [(env, key, facts)]."""
    import json
    from pathlib import Path

    from tooling.physics import reference_rollouts as rr

    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, spec in enumerate(rr.plan_specs(task, kind, seed, num_envs)):
        if spec.task_type not in ("pick", "put", "stack", "rotate"):
            continue
        key = spec_key(spec)
        path = out_dir / f"{key}.json"
        if not path.exists():
            surfaces = object_surfaces(spec, physics_family)
            own = next(s for s in surfaces if s["name"] == spec.main_object().name)["points"]
            g = envelope_pinch(spec, rr.Hand.at_reset(spec), surfaces, points=own)
            path.write_text(json.dumps(_jsonable(g), default=str))
        rows.append((i, key, json.loads(path.read_text())))
    return rows


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description="prepare the envelope pinches of a reference cell (pxr needed)")
    parser.add_argument("--task", required=True)
    parser.add_argument("--kind", default="Default")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sim_preset", default="physx")
    a = parser.parse_args()
    t0 = time.time()
    for env, key, g in prepare(a.task, a.kind, a.seed, a.num_envs, a.out, "newton" if a.sim_preset == "newton" else "physx"):
        print(f"ENVELOPE env {env} {key[:12]} clear={g.get('clear')} point={np.round(g['point'], 4).tolist()} "
              f"source={g.get('source')} evaluated={g.get('evaluated')}/{g.get('candidates')}", flush=True)
    print(f"ENVELOPE prepared in {time.time() - t0:.1f} s", flush=True)
