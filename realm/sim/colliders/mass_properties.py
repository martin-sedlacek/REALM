"""Mass properties on plain arrays; :mod:`realm.sim.mass` reads and authors them on the stage."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

from realm.assets.mass_rule import CLASSES, SOLID_MIN_FILL, group_volume
from realm.sim.colliders.geometry import hull_mesh, mesh_topology, solid_properties, surface_area, weld
from realm.sim.colliders.newton_coacd import MIN_DECOMPOSITION_PIECES

#: Factor by which an authored principal moment may exceed m r_max^2 or break I1 + I2 >= I3.
INERTIA_SLACK = 1.02

#: An authored centre of mass may lie this far outside the collider's hull (m).
COM_OUTSIDE_TOLERANCE_M = 0.002

#: A collider whose closed volume fills at least this share of its hull counts as its own hull (a convex piece).
CONVEX_PIECE_MIN_FILL = 0.98

#: Relative tolerance below which a spawned mass equals the authored one.
MASS_RTOL = 1e-6


def inertia_problems(mass: float, com, diagonal, points) -> list:
    """Impossible authored mass properties given collider ``points`` in the same frame (problem names)."""
    problems = []
    pts = np.asarray(points, float).reshape(-1, 3)
    if not mass or mass <= 0 or len(pts) < 4:
        return problems
    hull = hull_mesh(pts)
    c = np.asarray(com, float) if com is not None and np.isfinite(np.asarray(com, float)).all() else None
    if c is not None and hull is not None:
        eq = ConvexHull(pts).equations
        if (eq[:, :3] @ c + eq[:, 3]).max() > COM_OUTSIDE_TOLERANCE_M:
            problems.append("com_outside")
    d = np.asarray(diagonal, float) if diagonal is not None else np.zeros(3)
    if d.any():
        centre = c if c is not None and "com_outside" not in problems else solid_properties(*hull)[1] if hull else pts.mean(0)
        r2 = float((np.linalg.norm(pts - centre, axis=1) ** 2).max())
        if d.max() > INERTIA_SLACK * mass * r2:
            problems.append("inertia_bound")
        s = np.sort(d)
        if (s[0] + s[1]) * INERTIA_SLACK < s[2]:
            problems.append("inertia_triangle")
    return problems


def geometric_mass_properties(mass: float, points, faces, com=None):
    """(centre of mass, principal moments, axes as a (w, x, y, z) quaternion) of a solid of ``mass``."""
    pts, f = weld(points, faces)
    topo = mesh_topology(pts, f)
    volume, centroid, unit = solid_properties(pts, f) if topo["watertight"] else (0.0, None, None)
    if volume <= 0:
        hull = hull_mesh(pts)
        volume, centroid, unit = solid_properties(*hull) if hull else (0.0, pts.mean(0), np.zeros((3, 3)))
    if volume <= 0:
        return centroid, np.zeros(3), (1.0, 0.0, 0.0, 0.0)
    tensor = unit * (mass / volume)
    centre = centroid
    if com is not None:
        d = np.asarray(com, float) - centroid
        tensor = tensor + mass * (d @ d * np.eye(3) - np.outer(d, d))
        centre = np.asarray(com, float)
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 2] = -axes[:, 2]
    return centre, moments, _quaternion(axes)


def _quaternion(r):
    "(w, x, y, z) of a proper rotation matrix (column-vector convention)."
    w = np.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    q = np.array([w, x, y, z])
    return tuple(float(v) for v in q / np.linalg.norm(q))


def kept_com(problems, com):
    "The authored centre of mass a recomputation keeps: ``com`` unless it is outside the collider or unset / not finite."
    keep = "com_outside" not in problems and com is not None and np.isfinite(np.asarray(com, float)).all()
    return com if keep else None


def part_mass_geometry(points, faces, closed=None) -> dict:
    """What the mass rule weighs of one collider (m^2, m^3): closed / open area, solid and hull volume."""
    pts = np.asarray(points, float).reshape(-1, 3)
    f = np.asarray(faces, int).reshape(-1, 3)
    hull = hull_mesh(pts)
    hull_volume = float(solid_properties(*hull)[0]) if hull is not None else 0.0
    area = surface_area(pts, f)
    if closed is None:
        closed = bool(len(f)) and mesh_topology(pts, f)["watertight"]
    volume = float(abs(solid_properties(*weld(pts, f))[0])) if closed else 0.0
    solid = volume if closed and hull_volume > 0 and volume >= SOLID_MIN_FILL * hull_volume else hull_volume
    return dict(closed_m3=volume, closed_area_m2=area if closed else 0.0, open_area_m2=0.0 if closed else area,
                solid_m3=solid, hull_m3=hull_volume)


def summarise_body(parts, authored_kg=None, body_density=None, materials=()) -> dict:
    """The facts ``mass_rule.decide_body`` weighs for one body from its colliders ``parts``."""
    groups, carriers, covered = {}, {}, True
    for key, g, _, _, carrier in parts:
        acc = groups.setdefault(key, dict(closed_m3=0.0, closed_area_m2=0.0, open_area_m2=0.0, solid_m3=0.0))
        for k in acc:
            acc[k] += g[k]
        if carrier is None:
            covered = False
        else:
            carriers[carrier[0]] = carrier[1]
    hull = hull_mesh(np.concatenate([pts for _, _, pts, _, _ in parts]))
    authored = authored_kg
    if authored is None and covered and carriers:
        authored = float(sum(carriers.values()))
    density = next((d for _, _, _, d, _ in parts if d), None) or body_density
    pieces = len(parts) >= MIN_DECOMPOSITION_PIECES and all(
        g["closed_area_m2"] > 0 and g["closed_m3"] >= CONVEX_PIECE_MIN_FILL * g["hull_m3"] for _, g, _, _, _ in parts)
    return dict(groups={k: {kk: float(vv) for kk, vv in v.items()} for k, v in sorted(groups.items())},
                hull_m3=float(solid_properties(*hull)[0]) if hull is not None else 0.0,
                authored_kg=authored, authored_density=float(density) if density else None,
                convex_pieces=bool(pieces), materials=sorted(materials))


def part_weight(geometry: dict, cls: str, density: float) -> float:
    "One collider's weight in its body's split: its hull for a ``contents`` class, else density x class volume."
    if CLASSES[cls][1] == "contents":
        return float(geometry["hull_m3"])
    return density * group_volume(geometry, cls)


def mass_shares(decision: dict, parts) -> list:
    """kg of each collider of one body: ``decision`` split over ``parts`` by their share of the estimate."""
    cls_of = {g["group"]: (g["class"], g["density"]) for g in decision["groups"]}
    weights = [part_weight(geometry, *(cls_of.get(key) or cls_of["*"])) for key, geometry in parts]
    if not sum(weights) > 0:
        weights = [float(geometry["hull_m3"]) or 1.0 for _, geometry in parts]
    total = sum(weights)
    return [decision["mass_kg"] * w / total for w in weights]


def mass_changed(mass: float, authored) -> bool:
    "Whether a body spawns with another mass than it authors (relative tolerance :data:`MASS_RTOL`)."
    return authored is None or abs(mass - authored) > MASS_RTOL * mass


def mass_note(name: str, decision: dict) -> str:
    "One log line per weighed body: authored -> spawned kg, its classes, the decision and the estimate."
    mass, authored = float(decision["mass_kg"]), decision["authored_kg"]
    classes = "+".join(sorted({g["class"] for g in decision["groups"]}))
    was = f"{authored:.4g}" if authored else "none"
    return (f"{name} {was} -> {mass:.4g} kg ({classes}, {decision['decision']}; "
            f"estimate {decision['estimate_kg']:.4g})")


def point_payload(mass, com, inertia, extra_mass, extra_com):
    """Combine a link COM inertia and a point load, all expressed in link coordinates."""
    total = mass + extra_mass
    centre = (mass * com + extra_mass * extra_com) / total

    def shift(m, r):
        return m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    return total, centre, inertia + shift(mass, com - centre) + shift(extra_mass, extra_com - centre)
