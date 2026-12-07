"""Engine-independent contact geometry of the drawer probe (host, numpy + scipy): convex colliders in their body frame,
posed by the simulator's body poses, and the signed distance between two of them.

A collider is the convex hull of its own-frame vertices taken into its body's rigid frame (``usd_colliders`` in
``tooling.physics.twin_engines`` reads them off the stage; a box is its 8 corners). :func:`signed_distance` of two posed
hulls is negative when they overlap: then it is minus the penetration depth, exact (the smallest overlap over the
separating-axis candidates of two polytopes: both face normal sets and every edge-edge cross product). When they are
apart it is the separating-axis lower bound, refined to the exact distance (the minimum-norm point of the Minkowski
difference, a non-negative least-squares problem) when that bound is below ``refine_m``.

Used by ``tooling.physics.drawer_contacts`` (the per-step rows of ``drawer_probe --contact_rows``) and
``tooling.physics.sweep_contact_summary``. No simulator import.
"""
from __future__ import annotations

import numpy as np

#: Separated pairs whose separating-axis bound is below this (m) get the exact distance.
REFINE_M = 0.03
#: Axes shorter than this after a cross product are parallel edges: dropped.
_AXIS_EPS = 1e-9
#: Weight of the sum-to-one row of the minimum-norm least-squares problem.
_SIMPLEX_WEIGHT = 1e3


def primitive_points(shape: dict, segments: int = 16) -> np.ndarray:
    """Own-frame vertices of a ``twin_engines._usd_geometry`` shape: a ``points`` shape's own, an analytic primitive
    (sphere, cylinder, capsule, cone) sampled on its surface (``segments`` around its axis)."""
    kind = shape["type"]
    if kind == "points":
        return np.asarray(shape["points"], float)
    r, half = float(shape["radius"]), float(shape.get("height", 0.0)) / 2
    t = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    ring = np.c_[np.cos(t), np.sin(t)] * r
    if kind == "sphere":
        lat = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)
        pts = np.array([[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)] for a in lat for b in t]) * r
        return np.unique(np.round(pts, 12), axis=0)
    if kind == "cylinder":
        pts = np.r_[np.c_[ring, np.full(segments, -half)], np.c_[ring, np.full(segments, half)]]
    elif kind == "cone":
        pts = np.r_[np.c_[ring, np.full(segments, -half)], [[0.0, 0.0, half]]]
    elif kind == "capsule":
        lat = np.linspace(0.0, np.pi / 2, segments // 4 + 1)
        cap = np.array([[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)] for a in lat for b in t]) * r
        pts = np.r_[cap + [0.0, 0.0, half], cap * [1.0, 1.0, -1.0] - [0.0, 0.0, half]]
    else:
        raise ValueError(f"unsupported collider type {kind!r}")
    axis = int(shape.get("axis", 2))
    return np.roll(pts, axis - 2, axis=1)        # the primitive's axis is z above; USD names x, y or z


def convex_shape(points_body, name: str = "", **extra) -> dict:
    """A convex collider in its body frame from its vertices (m): the hull's vertices, face planes (unit normal n and
    offset d with n . p + d <= 0 inside) and the unique edge directions."""
    from scipy.spatial import ConvexHull

    pts = np.asarray(points_body, float)
    hull = ConvexHull(pts)
    verts = pts[hull.vertices]
    planes = _unique_rows(hull.equations, decimals=9)
    edges = []
    for simplex in hull.simplices:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            d = pts[simplex[b]] - pts[simplex[a]]
            n = np.linalg.norm(d)
            if n > _AXIS_EPS:
                d = d / n
                edges.append(d if (d[np.argmax(np.abs(d))] > 0) else -d)
    return dict(name=name, points=verts, planes=planes, edges=_unique_rows(np.asarray(edges), decimals=6), **extra)


def _unique_rows(rows, decimals: int):
    rows = np.asarray(rows, float)
    _, idx = np.unique(np.round(rows, decimals), axis=0, return_index=True)
    return rows[np.sort(idx)]


def box_shape(centre, half, rotation=None, name: str = "", **extra) -> dict:
    "An oriented box (centre, half sizes, 3x3 rotation into the body frame) as a :func:`convex_shape`."
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * np.asarray(half, float)
    rot = np.eye(3) if rotation is None else np.asarray(rotation, float)
    return convex_shape(corners @ rot.T + np.asarray(centre, float), name=name, **extra)


def quat_xyzw_matrix(q) -> np.ndarray:
    "The 3x3 rotation of a unit quaternion (x, y, z, w)."
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def posed(shape: dict, rotation, translation) -> dict:
    "The shape in the world: its vertices, face normals and edge directions under the body pose (R, t)."
    r, t = np.asarray(rotation, float), np.asarray(translation, float)
    return dict(points=shape["points"] @ r.T + t, normals=shape["planes"][:, :3] @ r.T, edges=shape["edges"] @ r.T)


def _axes(a: dict, b: dict) -> np.ndarray:
    cross = np.cross(a["edges"][:, None, :], b["edges"][None, :, :]).reshape(-1, 3)
    norm = np.linalg.norm(cross, axis=1)
    cross = cross[norm > _AXIS_EPS] / norm[norm > _AXIS_EPS, None]
    return np.r_[a["normals"], b["normals"], cross]


def sat_distance(a: dict, b: dict):
    """(value, axis): the largest gap between the two posed hulls' projections over the separating-axis candidates.
    Negative: they overlap and -value is the penetration depth (exact); positive: a lower bound on the distance."""
    axes = _axes(a, b)
    pa, pb = a["points"] @ axes.T, b["points"] @ axes.T            # (Va, K), (Vb, K)
    gap = np.maximum(pb.min(0) - pa.max(0), pa.min(0) - pb.max(0))
    k = int(np.argmax(gap))
    return float(gap[k]), axes[k]


def exact_distance(points_a, points_b) -> float:
    """The distance between the convex hulls of two vertex sets (0 when they overlap): the minimum-norm point of their
    Minkowski difference, by non-negative least squares with a heavily weighted sum-to-one row."""
    from scipy.optimize import nnls

    k = (np.asarray(points_a, float)[:, None, :] - np.asarray(points_b, float)[None, :, :]).reshape(-1, 3)
    m = np.r_[k.T, np.full((1, len(k)), _SIMPLEX_WEIGHT)]
    w, _ = nnls(m, np.r_[0.0, 0.0, 0.0, _SIMPLEX_WEIGHT])
    w = w / max(w.sum(), 1e-12)
    return float(np.linalg.norm(k.T @ w))


def signed_distance(a: dict, b: dict, refine_m: float = REFINE_M):
    """(signed distance m, exact): negative is minus the penetration depth (exact); a separated pair closer than
    ``refine_m`` by its separating-axis bound is exact, a farther one keeps a lower bound (its world boxes' gap or the
    separating-axis bound, ``exact`` False)."""
    lo_a, hi_a, lo_b, hi_b = a["points"].min(0), a["points"].max(0), b["points"].min(0), b["points"].max(0)
    box_gap = float(np.linalg.norm(np.maximum(np.maximum(lo_b - hi_a, lo_a - hi_b), 0.0)))
    if box_gap >= refine_m:              # the world boxes alone bound the distance from below
        return box_gap, False
    value, _ = sat_distance(a, b)
    if value <= 0.0:
        return value, True
    if value < refine_m:
        return max(value, exact_distance(a["points"], b["points"])), True
    return value, False


def point_plane_distance(shape: dict, point_body) -> float:
    """Largest plane value of a body-frame point against the hull: minus the depth inside, the distance to the nearest
    face plane outside (a lower bound near an edge). Used to name the collider a contact point lies on."""
    planes = shape["planes"]
    return float(np.max(planes[:, :3] @ np.asarray(point_body, float) + planes[:, 3]))


def nearest_shape(shapes, point_body) -> int:
    "Index of the body-frame hull the point lies on or nearest to (smallest plane value)."
    return int(np.argmin([point_plane_distance(s, point_body) for s in shapes]))


def handle_roles(shapes, bar_centre, bar_size) -> list:
    """Per drawer collider (body frame): ``bar`` / ``post`` for the handle's colliders, else ``drawer``. A handle
    collider is small (largest extent at most the handle mesh's longest side plus 1 cm) and centred within half that
    side plus 1 cm of the handle mesh's centre; among them the longest is the bar, the others posts. Geometry only, no
    names: the same rule for any handle of bar-and-post form."""
    length = float(np.max(bar_size))
    centre = np.asarray(bar_centre, float)
    extents, near = [], []
    for s in shapes:
        lo, hi = s["points"].min(0), s["points"].max(0)
        extents.append(float(np.max(hi - lo)))
        near.append(np.linalg.norm((lo + hi) / 2 - centre) <= length / 2 + 0.01 and extents[-1] <= length + 0.01)
    roles = ["drawer"] * len(shapes)
    handle = [i for i, ok in enumerate(near) if ok]
    if handle:
        bar = max(handle, key=lambda i: extents[i])
        for i in handle:
            roles[i] = "bar" if i == bar else "post"
    return roles


def aggregate_contacts(contacts, axis) -> list:
    """Per (link, drawer shape): the summed force on the drawer (world, N), its component along the drawer joint axis
    ``axis`` (opening direction), the force-weighted contact point, the contact count and the smallest separation the
    engine reported. ``contacts``: dicts with ``link``, ``shape``, ``force`` (3,), ``point`` (3,), optional ``sep``."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    groups = {}
    for c in contacts:
        groups.setdefault((c["link"], c["shape"]), []).append(c)
    rows = []
    for (link, shape), cs in groups.items():
        f = np.array([c["force"] for c in cs], float)
        p = np.array([c["point"] for c in cs], float)
        w = np.linalg.norm(f, axis=1)
        point = (p * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else p.mean(0)
        total = f.sum(0)
        seps = [c["sep"] for c in cs if c.get("sep") is not None]
        rows.append(dict(link=link, shape=shape, force=np.round(total, 4).tolist(),
                         axial=round(float(total @ axis), 4), point=np.round(point, 5).tolist(), n=len(cs),
                         sep_min=round(float(min(seps)), 6) if seps else None))
    return sorted(rows, key=lambda r: -float(np.linalg.norm(r["force"])))


def face_of(shape: dict, point_body, edge_tol: float = 0.001):
    """(face index, second face index or None, plane value): the hull face plane a body-frame point lies on (the
    largest plane value), and a second face whose plane is within ``edge_tol`` of it (the point is on their edge)."""
    planes = shape["planes"]
    v = planes[:, :3] @ np.asarray(point_body, float) + planes[:, 3]
    order = np.argsort(-v)
    second = int(order[1]) if len(order) > 1 and v[order[0]] - v[order[1]] <= edge_tol else None
    return int(order[0]), second, float(v[order[0]])


def face_label(normal, axis, up) -> str:
    """A face's outward normal named against the drawer (same frame): ``front`` / ``back`` along +/- the opening
    ``axis``, ``top`` / ``bottom`` along +/- ``up``, else ``side``."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    a = float(n @ (np.asarray(axis, float) / np.linalg.norm(axis)))
    u = float(n @ (np.asarray(up, float) / np.linalg.norm(up)))
    if abs(a) >= 0.9:
        return "front" if a > 0 else "back"
    if abs(u) >= 0.9:
        return "top" if u > 0 else "bottom"
    return "side"


def split_force(force, n_out):
    """(normal N, tangential N) of a contact force on a body: the component along ``n_out`` (the unit normal from the
    robot into the body; positive pushes the body) and the size of the rest."""
    f, n = np.asarray(force, float), np.asarray(n_out, float) / np.linalg.norm(n_out)
    fn = float(f @ n)
    return fn, float(np.linalg.norm(f - fn * n))


def best_frame(candidates: dict, reference) -> tuple:
    """(name, mismatch m): of named candidate point sets (e.g. a cooked hull set under two frame readings), the one
    whose bounding box is closest to the reference points' box (largest corner difference)."""
    ref = np.asarray(reference, float)
    lo, hi = ref.min(0), ref.max(0)
    scores = {k: float(max(np.abs(np.asarray(p).min(0) - lo).max(), np.abs(np.asarray(p).max(0) - hi).max()))
              for k, p in candidates.items()}
    name = min(scores, key=scores.get)
    return name, scores[name]
