"""Mesh measurements in metres for the collider ladder and the mass rule (numpy / scipy, no pxr)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _on_triangles(v, f, n, rng):
    "``n`` points uniformly on the triangles ``f`` of vertices ``v`` (area-weighted)."
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        return v
    pick = rng.choice(len(f), n, p=area / area.sum())
    u, w = rng.random(n), rng.random(n)
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + w[:, None] * (c[pick] - a[pick])


def _cylinder_shell(pts, axis: int, n: int, rng):
    "``n`` points on the smallest cylinder along ``axis``, about the AABB centre, that holds ``pts``."
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    u, v = (k for k in range(3) if k != axis)
    radius = float(np.hypot(pts[:, u] - centre[u], pts[:, v] - centre[v]).max())
    height = float(hi[axis] - lo[axis])
    side, cap = 2 * np.pi * radius * height, np.pi * radius ** 2
    on_side = rng.random(n) < side / max(side + 2 * cap, 1e-18)
    t = rng.random(n) * 2 * np.pi
    r = np.where(on_side, radius, radius * np.sqrt(rng.random(n)))
    z = np.where(on_side, lo[axis] + rng.random(n) * height, np.where(rng.random(n) < 0.5, lo[axis], hi[axis]))
    out = np.empty((n, 3))
    out[:, u], out[:, v], out[:, axis] = centre[u] + r * np.cos(t), centre[v] + r * np.sin(t), z
    return out


def surface_area(points, faces) -> float:
    "Total area of the triangles ``faces`` (M, 3) of ``points`` (N, 3) (m^2)."
    pts, f = np.asarray(points, float).reshape(-1, 3), np.asarray(faces, int).reshape(-1, 3)
    if not len(f):
        return 0.0
    return float(np.linalg.norm(np.cross(pts[f[:, 1]] - pts[f[:, 0]], pts[f[:, 2]] - pts[f[:, 0]]), axis=1).sum() / 2)


def concavity_depth(points, faces, approximation: str = "convexHull", samples: int = 20000,
                    seed: int = 0) -> float:
    """Depth (m, 99th percentile) of a coarse collider's surface (hull / box / sphere / cylinder) from the mesh."""
    pts = np.asarray(points, float).reshape(-1, 3)
    faces = np.asarray(faces, int).reshape(-1, 3)
    if len(pts) < 4 or len(faces) == 0 or np.ptp(pts, axis=0).min() <= 0:
        return 0.0
    if approximation == "cylinder":
        return min(concavity_depth(pts, faces, f"cylinder{k}", samples, seed) for k in range(3))
    rng = np.random.default_rng(seed)

    if approximation in ("boundingSphere", "boundingSphereMean"):    # PhysX: AABB centre; Newton: vertex mean
        centre = (pts.min(0) + pts.max(0)) / 2 if approximation == "boundingSphere" else pts.mean(0)
        d = rng.normal(size=(samples, 3))
        shell = centre + d / np.linalg.norm(d, axis=1, keepdims=True) * np.linalg.norm(pts - centre, axis=1).max()
    elif approximation.startswith("cylinder"):
        shell = _cylinder_shell(pts, int(approximation[-1]), samples, rng)
    else:
        if approximation == "boundingCube":
            lo, hi = pts.min(0), pts.max(0)
            vertices = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        else:
            vertices = pts
        try:
            hull = ConvexHull(vertices)
        except Exception:  # noqa: BLE001 - flat or degenerate point sets have no hull volume to overfill
            return 0.0
        shell = _on_triangles(hull.points, hull.simplices, samples, rng)
    surface = np.r_[pts, _on_triangles(pts, faces, 3 * samples, rng)]
    gaps, _ = cKDTree(surface).query(shell)
    return float(np.percentile(gaps, 99))


def surface_gap(points, faces, ref_points, ref_faces, samples: int = 20000, seed: int = 0,
                percentile: float = 99.5) -> float:
    """How far the surface (``points``, ``faces``) strays from a reference surface (m, ``percentile``)."""
    rng = np.random.default_rng(seed)
    p, f = np.asarray(points, float).reshape(-1, 3), np.asarray(faces, int).reshape(-1, 3)
    q, g = np.asarray(ref_points, float).reshape(-1, 3), np.asarray(ref_faces, int).reshape(-1, 3)
    if len(p) == 0 or len(q) == 0 or len(f) == 0 or len(g) == 0:
        return float("nan")
    gaps, _ = cKDTree(np.r_[q, _on_triangles(q, g, 3 * samples, rng)]).query(_on_triangles(p, f, samples, rng))
    return float(np.percentile(gaps, percentile))


def weld(points, faces, tol: float = 1e-6):
    """Merge vertices closer than ``tol`` (m; UV seams split SimReady vertices) and drop degenerate faces."""
    pts = np.asarray(points, float).reshape(-1, 3)
    f = np.asarray(faces, int).reshape(-1, 3)
    if len(pts) == 0:
        return pts, f
    _, first, inverse = np.unique(np.round(pts / tol).astype(np.int64), axis=0, return_index=True,
                                  return_inverse=True)
    f = inverse.reshape(-1)[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return pts[first], f


def mesh_topology(points, faces) -> dict:
    """Closed-surface check after welding: watertight, open / non-manifold edge counts, components."""
    pts, f = weld(points, faces)
    if len(f) == 0:
        return dict(watertight=False, open_edges=0, nonmanifold_edges=0, components=0)
    edges = np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(pts), len(pts)))
    _, labels = connected_components(graph, directed=False)
    return dict(watertight=bool((counts == 2).all()), open_edges=int((counts == 1).sum()),
                nonmanifold_edges=int((counts > 2).sum()), components=int(len(np.unique(labels[np.unique(f)]))))


def solid_properties(points, faces):
    """(volume, centroid, inertia about the centroid at unit density) of a closed triangle surface."""
    v = np.asarray(points, float).reshape(-1, 3)
    f = np.asarray(faces, int).reshape(-1, 3)
    if len(f) == 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = det.sum() / 6.0
    if abs(volume) < 1e-15:
        return 0.0, v.mean(0), np.zeros((3, 3))
    centroid = (det[:, None] * (a + b + c)).sum(0) / (24.0 * volume)
    s = a + b + c        # integral of x x^T over the tetrahedra (origin, a, b, c)
    m2 = (np.einsum("k,ki,kj->ij", det, s, s) + np.einsum("k,ki,kj->ij", det, a, a)
          + np.einsum("k,ki,kj->ij", det, b, b) + np.einsum("k,ki,kj->ij", det, c, c)) / 120.0
    if volume < 0:
        volume, m2 = -volume, -m2
    m2 = m2 - volume * np.outer(centroid, centroid)
    return float(volume), centroid, np.trace(m2) * np.eye(3) - m2


def hull_mesh(points):
    """(vertices, triangles) of the convex hull of ``points``, or None when it is flat."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if len(pts) < 4 or np.ptp(pts, axis=0).min() <= 0:
        return None
    try:
        hull = ConvexHull(pts)
    except Exception:  # noqa: BLE001 - degenerate point set
        return None
    tri = hull.simplices.copy()
    a, b, c = (hull.points[tri[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    tri[inward] = tri[inward][:, ::-1]
    return hull.points, tri


def mesh_components(points, faces, tol: float = 1e-7) -> list:
    """[(vertices, triangles)] connected components of a triangle mesh, coincident vertices (``tol`` buckets: UV and
    normal seams) welded first: Newton's ``split_mesh_components``, which decomposes each component on its own."""
    pts = np.asarray(points, float).reshape(-1, 3)
    f = np.asarray(faces, int).reshape(-1, 3)
    if len(f) <= 1:
        return [(pts, f)]
    _, first, inverse = np.unique(np.round(pts / tol).astype(np.int64), axis=0, return_index=True,
                                  return_inverse=True)
    f, pts = inverse.reshape(-1)[f], pts[first]
    edges = np.r_[f[:, [0, 1]], f[:, [1, 2]]]
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(pts), len(pts)))
    _, labels = connected_components(graph, directed=False)
    face_label = labels[f[:, 0]]
    out = []
    for label in sorted(set(face_label.tolist()), key=lambda lab: int(np.flatnonzero(face_label == lab)[0])):
        component = f[face_label == label]
        used, local = np.unique(component.reshape(-1), return_inverse=True)
        out.append((pts[used], local.reshape(-1, 3)))
    return out


def hull_distance(points, piece) -> np.ndarray:
    """Per point, its Euclidean distance outside the convex ``piece`` (vertices, triangles); 0 inside or on it."""
    p = np.asarray(points, float).reshape(-1, 3)
    v, f = np.asarray(piece[0], float), np.asarray(piece[1], int).reshape(-1, 3)
    eq = ConvexHull(v[np.unique(f)]).equations
    out = np.zeros(len(p))
    beyond = np.flatnonzero((p @ eq[:, :3].T + eq[:, 3]).max(1) > 0)
    if not len(beyond):
        return out
    q = p[beyond][:, None, :]                                  # (P, 1, 3) against (1, F, 3) triangles
    a, b, c = (v[f[:, k]][None] for k in range(3))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    height = np.einsum("pfk,pfk->pf", q - a, np.broadcast_to(n, (len(q),) + n.shape[1:]))
    foot = q - height[..., None] * n
    inside = np.ones(height.shape, bool)
    for u, w in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("pfk,pfk->pf", np.cross(w - u, foot - u), np.broadcast_to(n, foot.shape)) >= 0

    def segment(u, w):
        t = np.clip(np.einsum("pfk,pfk->pf", q - u, np.broadcast_to(w - u, (len(q),) + u.shape[1:]))
                    / np.einsum("fk,fk->f", (w - u)[0], (w - u)[0]), 0, 1)
        return np.linalg.norm(q - (u + t[..., None] * (w - u)), axis=-1)

    edge = np.minimum(np.minimum(segment(a, b), segment(b, c)), segment(c, a))
    out[beyond] = np.where(inside, np.abs(height), edge).min(1)
    return out


def reduce_hull(points, tolerance: float):
    """(vertices, triangles) of the smallest-found sub-hull of ``points``' convex hull that every point lies within
    ``tolerance`` (m) of, or :func:`hull_mesh` when the full hull is that already or the set is degenerate.

    Quickhull with a stop distance: from the extreme points along the axes, each round adds, per face, the point
    farthest outside it, until no point is more than ``tolerance`` outside its face planes; then, while a point is
    more than ``tolerance`` from it in Euclidean distance (:func:`hull_distance`: beyond an edge or corner the
    planes under-read), that point is added. The result is inside the full hull and at most ``tolerance`` from it
    everywhere (its vertices are hull vertices)."""
    full = hull_mesh(points)
    if full is None or tolerance <= 0:
        return full
    pts = np.asarray(full[0], float)[np.unique(full[1])]       # the full hull's vertices
    chosen = set(int(i) for i in np.r_[pts.argmin(0), pts.argmax(0)])
    for _ in range(len(pts)):
        if len(chosen) >= len(pts):
            return full
        current = hull_mesh(pts[sorted(chosen)])
        if current is None:     # still flat: take the point farthest from the chosen ones' centroid
            chosen.add(int(np.linalg.norm(pts - pts[sorted(chosen)].mean(0), axis=1).argmax()))
            continue
        hull = ConvexHull(current[0])
        outside = pts @ hull.equations[:, :3].T + hull.equations[:, 3]   # (points, faces) signed distances
        far = outside.max(1)
        if far.max() <= tolerance:
            # the face planes under-read a point beyond an edge or corner: check the true distance
            distance = hull_distance(pts, current)
            if distance.max() <= tolerance:
                return current
            chosen.add(int(distance.argmax()))
            continue
        face = outside.argmax(1)
        before = len(chosen)
        for f in np.unique(face[far > tolerance]):
            members = np.flatnonzero((face == f) & (far > tolerance))
            chosen.add(int(members[far[members].argmax()]))
        if len(chosen) == before:
            return full
    return full


def hull_extent_ratio(points) -> float:
    """PhysX's GPU "oblong shape" measure of the convex hull of ``points`` (its own frame): the largest internal-box
    extent over the internal radius (``ConvexHullData::checkExtentRadiusRatio``, GPU-compatible below 100; the box as
    ``ComputeInternalExtent`` in PhysX's GuCookingConvexMeshBuilder.cpp grows it from the centre of mass)."""
    v = np.asarray(points, float).reshape(-1, 3)
    hull = ConvexHull(v)
    normal, offset = hull.equations[:, :3], hull.equations[:, 3]
    com = solid_properties(*hull_mesh(v))[1]               # hull_mesh winds every triangle outward
    radius = np.abs(normal @ com + offset).min()
    r = radius / np.sqrt(3.0)
    e = v[hull.vertices].max(0) - v[hull.vertices].min(0)
    big = int(np.argmax(e))
    e0, e1 = (big + 1) % 3, (big + 2) % 3
    if e[e0] < e[e1]:
        e0, e1 = e1, e0
    base = -offset - normal @ com
    extents = np.full(3, np.inf)
    along = normal[:, big]
    use = np.abs(along) >= 1e-7
    for s0 in (-1, 1):
        for s1 in (-1, 1):
            num = base[use] + s0 * r * normal[use, e0] + s1 * r * normal[use, e1]
            extents[big] = min(extents[big], np.maximum(np.abs(num / along[use]), r).min())
    for denum in (normal[:, e0] + normal[:, e1], normal[:, e0] - normal[:, e1]):
        use = np.abs(denum) >= 1e-7
        for sign in (-1, 1):
            num = base[use] + sign * extents[big] * normal[use, big]
            extents[e0] = min(extents[e0], np.maximum(np.abs(num / denum[use]), r).min())
    extents[e1] = extents[e0]
    return float(extents.max() / radius)


def compact_hull(piece):
    "``(vertices, triangles)`` of a hull with only the vertices its triangles use, renumbered."
    v, f = np.asarray(piece[0], float), np.asarray(piece[1], int)
    used, local = np.unique(f.reshape(-1), return_inverse=True)
    return v[used], local.reshape(-1, 3)


def clip_hull(points, normal, offset: float):
    "Points spanning the convex hull of ``points`` cut to the half-space ``x . normal <= offset``."
    hull = hull_mesh(points)
    if hull is None:
        return np.zeros((0, 3))
    v, f = compact_hull(hull)
    side = v @ np.asarray(normal, float) - offset
    edges = np.unique(np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1), axis=0)
    a, b = edges[(side[edges[:, 0]] < 0) != (side[edges[:, 1]] < 0)].T
    t = (side[a] / (side[a] - side[b]))[:, None]
    return np.r_[v[side <= 0], v[a] + t * (v[b] - v[a])]


def fit_hull(points, tolerance: float, limits: dict, frame_scale=(1.0, 1.0, 1.0), max_splits: int = 8) -> list:
    """[(vertices, triangles)] covering the convex hull of ``points`` within ``tolerance`` (m), each within
    ``limits``: at most ``max_hull_vertices`` vertices and ``max_hull_faces`` triangles (an upper bound on its
    polygons), and a :func:`hull_extent_ratio` under ``max_hull_extent_ratio`` in the frame the engine cooks it in
    (``points / frame_scale``: the authored mesh frame).

    The :func:`reduce_hull` sub-hull when it meets the limits; else the hull is cut in two through its centroid,
    across its longest principal axis in that frame (each half exactly the hull clipped to its side, so the halves
    together are the hull), and each half is fitted the same way. Every piece lies inside the hull. ValueError names
    what a piece still misses, and by how much, after ``max_splits`` cuts."""
    hull = hull_mesh(points)
    if hull is None:
        return []
    scale = np.asarray(frame_scale, float)
    piece = compact_hull(reduce_hull(points, tolerance) or hull)
    vertices, faces = len(piece[0]), len(piece[1])
    ratio = hull_extent_ratio(piece[0] / scale)
    if (vertices <= limits["max_hull_vertices"] and faces <= limits["max_hull_faces"]
            and ratio < limits["max_hull_extent_ratio"]):
        return [piece]
    if max_splits <= 0:
        raise ValueError(f"a support piece keeps {vertices} vertices (limit {limits['max_hull_vertices']}), {faces} "
                         f"faces (limit {limits['max_hull_faces']}) and extent ratio {ratio:.1f} (limit "
                         f"{limits['max_hull_extent_ratio']:g}) within {tolerance * 1e3:g} mm")
    full = compact_hull(hull)[0]
    centre = (full / scale).mean(0)
    axis = np.linalg.svd(full / scale - centre, full_matrices=False)[2][0]
    normal, offset = axis / scale, float(centre @ axis)        # the cut plane in the points' frame
    return [part for n, cut in ((normal, offset), (-normal, -offset))
            for part in fit_hull(clip_hull(full, n, cut), tolerance, limits, scale, max_splits - 1)]


def mesh_metrics(points, faces, samples: int = 20000, primitives: bool = True) -> dict:
    """Geometric quality of one mesh collider (m): hull depth, solidity, thickness and primitive overfills."""
    pts = np.asarray(points, float).reshape(-1, 3)
    f = np.asarray(faces, int).reshape(-1, 3)
    topo = mesh_topology(pts, f)
    hull = hull_mesh(pts)
    hull_volume = solid_properties(*hull)[0] if hull is not None else 0.0
    area = surface_area(pts, f)
    volume = solid_properties(*weld(pts, f))[0] if topo["watertight"] else float("nan")
    extent = pts.max(0) - pts.min(0) if len(pts) else np.zeros(3)
    return dict(
        vertices=int(len(pts)), triangles=int(len(f)), **topo,
        extent=[round(float(x), 5) for x in extent], area=area, volume=volume, hull_volume=hull_volume,
        solidity=volume / hull_volume if hull_volume > 0 and volume == volume else float("nan"),
        thickness=2 * volume / area if area > 0 and volume == volume else float("nan"),
        concavity_depth=concavity_depth(pts, f, "convexHull", samples),
        **(dict(cylinder_overfill=concavity_depth(pts, f, "cylinder", samples // 4),
                box_overfill=concavity_depth(pts, f, "boundingCube", samples // 4),
                sphere_overfill=max(concavity_depth(pts, f, "boundingSphere", samples // 4),
                                    concavity_depth(pts, f, "boundingSphereMean", samples // 4)))
           if primitives else {}),
    )


def piece_thickness(vertices) -> float:
    "A convex piece's extent along its thinnest principal direction (m)."
    v = np.asarray(vertices, float).reshape(-1, 3)
    if len(v) < 4:
        return 0.0
    c = v - v.mean(0)
    return float(np.ptp(c @ np.linalg.svd(c, full_matrices=False)[2][-1]))
