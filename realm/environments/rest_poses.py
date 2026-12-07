"""Measured rest poses: free objects planned off a stable rest of their collision hull are turned onto one; no draw."""
from __future__ import annotations

import copy
import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from realm import plan_math as pm
from realm.environments.footprints import _half_footprint, crossing, placement_region
from realm.environments.legalize import keep_on_support, move_to_nearest_free
from realm.environments.resting import (box_half_z, box_rest_height, container_top, rest_height)
from realm.environments.spec import MOVABLE_ROLES, RIDER_TOL_M
from realm.geometry import quat_to_matrix_xyzw
from realm.environments.collider_hull import (  # noqa: F401 - re-exported: the rest-pose data and the planned box
    COLLIDER_BOUND_TOL_M, QUANTUM_M, REST_POSES_PATH, delivered_hull, delivered_z, load_rest_poses, planned_z, _shape)
from realm.placement import PlacementError

#: Bumped whenever the predicate, its thresholds or the measurement change: the data file records it.
METHOD_VERSION = 1
#: Hull facets within this distance (m) of coplanar are one face (Qhull ``C-`` pre-merge).
MERGE_M = 0.0005
#: A rest holds firmly when its centre of mass sits at least this tip angle (deg) inside the face ...
MIN_TIP_DEG = 9.5
#: ... and must rise at least this far (m) before the body can tumble into a lower rest (LOWER_REST_M lower).
MIN_BARRIER_M = 0.0013
#: The reset drop does not tip a body whose centre of mass is below LOW_COM_M or above HIGH_COM_M (m) over its face.
LOW_COM_M = 0.015
HIGH_COM_M = 0.045
#: A non-lowest rest the centre of mass must rise this far (m) to leave toward a lower one holds whatever its tip.
DEEP_BARRIER_M = 0.02
#: A rest to turn an object ONTO holds by tip and barrier alone and takes at least this share of all orientations ...
MIN_TARGET_BASIN = 0.02
#: ... and, below MIN_TARGET_BASIN_WIDE of them, tips at least MIN_TARGET_TIP_DEG (deg).
MIN_TARGET_TIP_DEG = 12.0
MIN_TARGET_BASIN_WIDE = 0.03
#: A planned orientation holds when the body reaches a stable rest within this centre-of-mass travel (m).
MAX_TRAVEL_M = 0.006
#: Only a rest whose centre of mass is at least this much lower (m) counts as one to tumble into.
LOWER_REST_M = 0.002
#: Height (m) below which a centre of mass counts as on the face (keeps the tip angle finite).
_MIN_HEIGHT_M = 1e-12


@dataclass(frozen=True)
class Rest:
    """One hull face as a rest: ``down`` its outward normal (object frame); the worst values over the centres of mass."""

    down: tuple
    tip_deg: float
    barrier_m: float
    basin: float
    rest: bool
    #: a rest for every centre of mass, held firmly or by a centre of mass the drop cannot tip
    firm: bool = False
    #: a rest to turn an object onto (``rest_orientation``): firm by tip and barrier alone, MIN_TARGET_BASIN basin
    target: bool = False
    #: per centre of mass, the face the body rolls onto from this one (itself for a rest; -1: none)
    sinks: tuple = ()
    #: worst centre-of-mass travel (m) from this face to a stable rest, and that rest (-1: none, a ball)
    travel_m: float = 0.0
    end: int = -1

    @property
    def stable(self) -> bool:
        return self.firm


def _faces(points: np.ndarray):
    """(normals, offsets, triangles, boundary edges) per merged hull face, counter-clockwise from outside."""
    try:
        hull = ConvexHull(points, qhull_options=f"Qt C-{MERGE_M}")
    except Exception:  # noqa: BLE001 - a body thinner than the merge (a card): its own facets are its faces
        hull = ConvexHull(points)
    simplices = hull.simplices.copy()
    neighbours = hull.neighbors.copy()
    a, b, c = (points[simplices[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    simplices[inward] = simplices[inward][:, ::-1]
    neighbours[inward] = neighbours[inward][:, ::-1]
    _, group = np.unique(np.round(hull.equations, 12), axis=0, return_inverse=True)
    group = group.reshape(-1)
    # faces ordered by their first simplex: independent of np.unique's sort
    order = {}
    for g in group:
        order.setdefault(int(g), len(order))
    face_of = np.array([order[int(g)] for g in group])
    n_faces = len(order)
    normals, offsets = np.zeros((n_faces, 3)), np.zeros(n_faces)
    triangles = [[] for _ in range(n_faces)]
    edges = [[] for _ in range(n_faces)]
    for s, f in enumerate(face_of):
        triangles[f].append(simplices[s])
        normals[f], offsets[f] = hull.equations[s, :3], hull.equations[s, 3]
        v = simplices[s]
        for j in range(3):
            other = face_of[neighbours[s, j]]
            if other != f:
                edges[f].append((int(v[(j + 1) % 3]), int(v[(j + 2) % 3]), int(other)))
    return normals, offsets, [np.array(t) for t in triangles], edges


def _solid_angle(o, tri_points) -> float:
    "Solid angle of the triangles (T, 3, 3) seen from ``o`` (Van Oosterom & Strackee)."
    r = tri_points - o
    a, b, c = r[:, 0], r[:, 1], r[:, 2]
    la, lb, lc = (pm.norm(v, axis=1) for v in (a, b, c))
    num = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
    den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", a, c) * lb + np.einsum("ij,ij->i", b, c) * la
    return float((2 * pm.arctan2(num, den)).sum())


def _analyse(points, normals, offsets, triangles, edges, com):
    """Per face for one centre of mass: (margin m, height m, roll-to face, basin fraction, barrier m)."""
    n_faces = len(normals)
    height = -(pm.matmul(normals, com) + offsets)
    margin, roll, nearest, edge_r = np.zeros(n_faces), np.arange(n_faces), np.arange(n_faces), []
    for f in range(n_faces):
        p = com + height[f] * normals[f]
        best, best_to, radii = math.inf, f, {}
        for a, b, other in edges[f]:
            pa, pb = points[a], points[b]
            inward = np.cross(normals[f], pb - pa)
            length = pm.norm(inward)
            if length <= 1e-15:
                continue
            s = float(pm.matmul(p - pa, inward) / length)
            if s < best:
                best, best_to = s, other
            axis = (pb - pa) / pm.norm(pb - pa)
            r = float(pm.norm(np.cross(com - pa, axis)))
            radii[other] = min(radii.get(other, math.inf), r)
        margin[f] = best
        nearest[f] = best_to
        roll[f] = f if best > 0 else best_to
        edge_r.append(radii)
    sink = np.arange(n_faces)
    for f in range(n_faces):
        seen, g = {f}, f
        while roll[g] != g and roll[g] not in seen:
            seen.add(roll[g])
            g = roll[g]
        sink[f] = g if roll[g] == g else -1                  # a cycle: numerically flat, no rest
    angle = np.array([_solid_angle(com, points[t]) for t in triangles])
    total = angle.sum() or 1.0
    basin = np.zeros(n_faces)
    barrier = np.zeros(n_faces)
    for f in range(n_faces):
        if sink[f] != f:
            continue
        basin[f] = angle[sink == f].sum() / total
        # minimax pass over the edges rolled across to a rest at least LOWER_REST_M lower; none: about the lowest
        level = {f: height[f]}
        heap = [(height[f], f)]
        out = math.inf
        while heap:
            h, g = heapq.heappop(heap)
            if h > level.get(g, math.inf):
                continue
            if sink[g] >= 0 and height[sink[g]] <= height[f] - LOWER_REST_M:
                out = h
                break
            for k, r in edge_r[g].items():
                new = max(h, r)
                if new < level.get(k, math.inf):
                    level[k] = new
                    heapq.heappush(heap, (new, k))
        barrier[f] = out - height[f]
    return margin, height, sink, basin, barrier, roll, nearest


def _travel(normals, height, roll, start):
    """(centre-of-mass travel m, face it stops on or -1) of a body set down on face ``start``, rolling quasi-statically."""
    travel, face, seen = 0.0, start, {start}
    while roll[face] != face:
        nxt = roll[face]
        if nxt in seen:
            return math.inf, -1
        turn = math.acos(float(np.clip(pm.matmul(normals[face], normals[nxt]), -1.0, 1.0)))
        travel += max(height[face], 0.0) * turn
        face = nxt
        seen.add(face)
    return travel, int(face)


def _tip_deg(margin, height) -> float:
    "The angle (deg) the body leans before the vertical through its centre of mass leaves the face."
    return math.degrees(math.atan2(margin, max(height, _MIN_HEIGHT_M)))


def rests(points, coms) -> list:
    """Every face of the hull of ``points`` as a ``Rest`` (the worst over ``coms``), in the hull's face order."""
    points = np.asarray(points, float)
    normals, offsets, triangles, edges = _faces(points)
    results = [_analyse(points, normals, offsets, triangles, edges, np.asarray(c, float)) for c in coms]
    n_faces = len(normals)
    firm_each = np.zeros((len(results), n_faces), bool)
    held_each = np.zeros((len(results), n_faces), bool)       # held by tip and barrier alone
    for c, (margin, height, sink, basin, barrier, roll, _) in enumerate(results):
        for f in range(n_faces):
            tip = _tip_deg(margin[f], height[f])
            here = bool(sink[f] == f and margin[f] > 0)
            held_each[c, f] = here and tip >= MIN_TIP_DEG and barrier[f] >= MIN_BARRIER_M
            firm_each[c, f] = held_each[c, f] or (here and (not LOW_COM_M <= height[f] <= HIGH_COM_M
                                                             or DEEP_BARRIER_M <= barrier[f] < math.inf))
    firm = firm_each.all(axis=0)
    held = held_each.all(axis=0)
    out = []
    for f in range(n_faces):
        tips, barriers, basins, rest, walks = [], [], [], True, []
        for margin, height, sink, basin, barrier, roll, _ in results:
            rest = rest and bool(sink[f] == f and margin[f] > 0)
            tips.append(_tip_deg(margin[f], height[f]))
            barriers.append(barrier[f])
            basins.append(basin[f])
            walks.append(_travel(normals, height, roll, f))
        # each engine's centre of mass must stop on a firm rest (the engines' centres differ)
        worst = max(walks)
        end = worst[1] if all(w[1] >= 0 and firm_each[c, w[1]] for c, w in enumerate(walks)) else -1
        out.append(Rest(down=tuple(float(v) for v in normals[f]), tip_deg=float(min(tips)),
                        barrier_m=float(min(barriers)) if rest else 0.0,
                        basin=float(min(basins)) if rest else 0.0, rest=bool(rest), firm=bool(firm[f]),
                        target=bool(held[f] and min(basins) >= MIN_TARGET_BASIN
                                    and (min(basins) >= MIN_TARGET_BASIN_WIDE or min(tips) >= MIN_TARGET_TIP_DEG)),
                        sinks=tuple(int(r[2][f]) for r in results),
                        travel_m=float(worst[0]), end=int(end)))
    return out


def settles(faces, down):
    """(standing face, stable rest it ends on or None, travel m, angle deg to where it ends) of a body set ``down``."""
    normals = np.array([r.down for r in faces])
    standing = faces[int(np.argmax(pm.matmul(normals, down)))]
    end = faces[standing.end] if standing.end >= 0 else None
    turn = math.degrees(math.acos(float(np.clip(pm.dot(end.down, down), -1.0, 1.0)))) if end is not None else 180.0
    return standing, end, standing.travel_m, turn


def holds(faces, down) -> bool:
    """Whether a body set ``down`` reaches a stable rest within MAX_TRAVEL_M of travel."""
    _, end, travel, _ = settles(faces, down)
    return bool(end is not None and travel <= MAX_TRAVEL_M)


def rest_authored(spec) -> list:
    """Rest the twin's authored layout on planned boxes (:func:`planned_z`). The twin authors each free object's
    extent box resting on the object holding it (the support, a receiver); bottom-up, an object that no longer
    stands on its holder's planned rest (its own planned box is not its box, or its holder was rested) is rested
    there: its planned bottom on the holder's planned top or container surface. No draw; the names rested.
    Objects already at rest keep their pose bit for bit, so a second pass rests nothing."""
    sized = [o for o in spec.objects if o.extent is not None]
    box_bottom = {o.name: o.position[2] - box_half_z(o) for o in sized}
    free = sorted((o for o in sized if o.role in MOVABLE_ROLES and not o.fixed_base and not o.is_articulated),
                  key=lambda o: box_bottom[o.name])
    rested = []
    for obj in free:
        others = [u for u in sized if u is not obj and u.covers(obj.position)]
        if any(u.name not in rested and abs(obj.bottom - (u.bottom + rest_height(u, obj))) < RIDER_TOL_M
               for u in others):
            continue                                    # on its holder's planned rest already
        holder = next((u for u in others
                       if abs(box_bottom[obj.name] - (box_bottom[u.name] + box_rest_height(u, obj))) < RIDER_TOL_M),
                      None)
        if holder is None:
            continue
        obj.rest_bottom_at(holder.bottom + rest_height(holder, obj))
        rested.append(obj.name)
    return rested


@lru_cache(maxsize=512)
def _rests_cached(points_key, coms_key):
    points = np.frombuffer(points_key, float).reshape(-1, 3)
    coms = np.frombuffer(coms_key, float).reshape(-1, 3)
    return tuple(rests(points, coms))


def object_rests(obj, data=None):
    """The faces of ``obj``'s hull as ``Rest`` s at its planned size, or None when nothing is known."""
    data = load_rest_poses() if data is None else data
    shape = _shape(obj, data)
    if shape is None:
        return None
    points, coms = shape
    return _rests_cached(np.round(points, 9).tobytes(), np.round(coms, 9).tobytes())


def _down(obj) -> np.ndarray:
    "The env's down direction in ``obj``'s own frame at its planned orientation."
    return pm.matmul(quat_to_matrix_xyzw(obj.orientation).T, np.array([0.0, 0.0, -1.0]))


def at_rest(obj, data=None):
    """Whether ``obj``'s planned orientation holds (``holds``); None when unknown or a sphere."""
    faces = object_rests(obj, data)
    return holds(faces, _down(obj)) if faces else None


def rest_orientation(obj, data=None):
    """xyzw orientation of the nearest target rest, tilted about a horizontal axis (yaw kept); None if it holds."""
    faces = object_rests(obj, data)
    if not faces or at_rest(obj, data) is not False:
        return None
    stable = [r for r in faces if r.target]
    if not stable:
        return None
    rot = quat_to_matrix_xyzw(obj.orientation)
    down = _down(obj)
    best = max(stable, key=lambda r: (round(float(pm.dot(r.down, down)), 9), r.basin))
    current = pm.matmul(rot, np.asarray(best.down, float))      # env frame
    target = np.array([0.0, 0.0, -1.0])
    axis = np.cross(current, target)
    s, c = float(pm.norm(axis)), float(pm.dot(current, target))
    if s < 1e-12:
        tilt = Rotation.identity() if c > 0 else Rotation.from_rotvec([np.pi, 0.0, 0.0])
    else:
        tilt = Rotation.from_rotvec(axis / s * math.atan2(s, c))
    q = (tilt * Rotation.from_matrix(rot)).as_quat()
    q = q if q[3] >= 0 else -q
    return [float(v) for v in q]


def _within_margin(spec, obj) -> bool:
    "Whether ``obj``'s footprint lies on the usable top inset by the samplers' edge margin (``placement_region``)."
    try:
        _, support = placement_region(spec)
    except PlacementError:
        return False
    half_w, half_d = _half_footprint(obj)
    return bool(support.holds(obj.position[0], obj.position[1], half_w, half_d, tol=1e-6))


def settle_rests(spec, data=None) -> list:
    """Turn free objects planned off a stable rest onto the nearest one (no draw); objects in open containers stay."""
    data = load_rest_poses() if data is None else data
    turned = []
    held = {r.name for u in spec.objects if container_top(u) is not None for r in spec.riders(u.name)}
    for obj in list(spec.objects):
        if obj.role not in MOVABLE_ROLES or obj.fixed_base or obj.is_articulated or obj.name in held:
            continue
        quat = rest_orientation(obj, data)
        if quat is None:
            continue
        allowed = crossing(spec, obj)
        inset = _within_margin(spec, obj)
        new = copy.deepcopy(obj)
        new.orientation = quat
        spec.replace_object(obj.name, new)
        tilt = math.degrees(2 * math.acos(min(1.0, abs(float(pm.dot(quat, obj.orientation))))))
        spec.notes.append(f"rest pose: {obj.name} planned off its rest poses; turned {tilt:.0f} deg onto the "
                          "nearest stable one")
        try:
            moved = keep_on_support(spec, new, allowed)
            if not moved and inset and not _within_margin(spec, new):
                # it left the samplers' edge margin: back in
                move_to_nearest_free(spec, new, None)
        except PlacementError as exc:
            # no room for the turned footprint: the planned orientation and spot stay
            spec.replace_object(obj.name, copy.deepcopy(obj))
            spec.object(obj.name).position = list(obj.position)
            spec.notes.append(f"rest pose: {obj.name}: no free spot for that footprint ({exc}); kept as planned")
            continue
        turned.append(obj.name)
    return turned
