"""What an object planned on another rests on: the box top, or an open container's measured surface under it."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from realm.common import plan_math as pm
from realm.assets.registry import registry
from realm.assets.wrappers import IDENTITY_AXES, axes, axes_matrix
from realm.config.io import load_yaml
from realm.config.shared import CONTAINER_REST_CLEARANCE
from realm.common.geometry import quat_rows_xyzw

PROFILES_PATH = Path(__file__).resolve().parents[1] / "config" / "objects" / "top_profiles.yaml"
#: Footprint samples per side: the rider's footprint is tested on a lattice of this many points each way.
FOOTPRINT_SAMPLES = 33
#: A container counts as open only this factor above the scale at which the collider ladder would close it.
CONTAINER_SCALE_MARGIN = 1.1
#: ``R[2, 2]`` above which an object stands upright (its z axis within about 2.6 deg of up).
UPRIGHT_MIN_COS = 0.999
#: Bisection steps of ``solid_overlap``'s depth search.
_OVERLAP_BISECTIONS = 20
_REGISTRY_USD = re.compile(r"assets/objects/([^/]+)/model\.usda$")
_PACKAGE_USD = re.compile(r"/([^/]+)/simready_usd/sm_\1_\d+\.usd[a-z]?$")


@lru_cache(maxsize=4)
def load_profiles(path=None) -> dict:
    """``{"containers": {key: (heights, open_above_scale)}, "round": keys}``; heights a fraction of asset height."""
    path = Path(path or PROFILES_PATH)
    if not path.exists():
        return {"containers": {}, "round": frozenset()}
    with open(path) as f:
        data = load_yaml(f) or {}
    containers = {}
    for key, entry in (data.get("containers") or {}).items():
        heights = np.array([[float(v) for v in row.split()] for row in entry["top"]]) / 100.0
        if heights.ndim != 2 or heights.shape[0] != heights.shape[1]:
            raise ValueError(f"{path}: container {key!r} top map is not square")
        containers[key] = (heights, float(entry.get("open_above_scale", 0.0)))
    return {"containers": containers, "round": frozenset(data.get("round") or ())}


def profile_key(obj) -> str | None:
    """An object's top_profiles.yaml key: SimReady package, ``registry/<row>`` (measured on the row's wrapper in
    source axes, :func:`registry_axes`) or shipped-collider package."""
    if obj.kind == "simready":
        return obj.asset
    path = getattr(obj, "usd_path", None) or ""
    m = _REGISTRY_USD.search(path)
    if m:
        return "registry/" + m.group(1)
    m = _PACKAGE_USD.search(path)
    return m.group(1) if m else None


def registry_axes(obj) -> tuple:
    """The axis permutation an object-list row's wrapper applies at the object's size (its ``native_extent``, the
    wrapper's extent, else its box): data measured in source axes is in the object's frame after it. Identity for
    anything else."""
    m = _REGISTRY_USD.search(getattr(obj, "usd_path", None) or "")
    row = registry().get(m.group(1)) if m else None
    if row is None:
        return IDENTITY_AXES
    return axes(row, getattr(obj, "native_extent", None) or getattr(obj, "bounding_box", None))


def turn_top(heights: np.ndarray, perm) -> np.ndarray | None:
    """A top map measured in source axes, in the axes ``perm`` gives (a quarter turn about z is a transpose and a
    flip); None when ``perm`` changes which axis is up (no top map then)."""
    if perm[2] != 2:
        return None
    rows = axes_matrix(perm)
    out = np.transpose(heights, (perm[0], perm[1]))
    for k in range(2):
        if rows[k][perm[k]] < 0:
            out = np.flip(out, axis=k)
    return out


def _rotation(quat_xyzw) -> np.ndarray:
    return np.array(quat_rows_xyzw(tuple(float(v) for v in quat_xyzw)))


def _upright(rot: np.ndarray) -> bool:
    return bool(rot[2, 2] > UPRIGHT_MIN_COS)


def container_top(obj, profiles=None):
    """The measured top map of an upright container of known size not scaled shut by the collider ladder, else None."""
    profiles = load_profiles() if profiles is None else profiles
    key = profile_key(obj)
    if key is None or key not in profiles["containers"] or obj.extent is None:
        return None
    heights, open_above_scale = profiles["containers"][key]
    if min(obj.scale) < open_above_scale * CONTAINER_SCALE_MARGIN or not _upright(_rotation(obj.orientation)):
        return None
    perm = registry_axes(obj)
    return heights if tuple(perm) == (0, 1, 2) else turn_top(heights, perm)


def is_round(obj, profiles=None) -> bool:
    """Whether the footprint is the inscribed ellipse: a sphere, upright cylinder or upright round asset."""
    if obj.kind == "primitive":
        shape = (obj.primitive or {}).get("shape")
        return shape == "sphere" or (shape == "cylinder" and _upright(_rotation(obj.orientation)))
    profiles = load_profiles() if profiles is None else profiles
    return (profile_key(obj) in profiles["round"] and registry_axes(obj)[2] == 2
            and _upright(_rotation(obj.orientation)))


def footprint_points(obj, profiles=None) -> np.ndarray:
    """(n, 2) env-frame lattice over the footprint: own rectangle (or ellipse) turned by yaw when upright, else AABB."""
    rot = _rotation(obj.orientation)
    extent = np.asarray(obj.extent, float)
    grid = np.linspace(-1.0, 1.0, FOOTPRINT_SAMPLES)
    u, v = (a.ravel() for a in np.meshgrid(grid, grid, indexing="ij"))
    if is_round(obj, profiles):
        keep = u * u + v * v <= 1.0 + 1e-12
        u, v = u[keep], v[keep]
    if _upright(rot):
        local = np.stack([u * extent[0] / 2, v * extent[1] / 2], axis=1)
        return pm.matmul(local, rot[:2, :2].T) + np.asarray(obj.position[:2], float)
    half = pm.matmul(np.abs(rot), extent / 2)
    return np.stack([u * half[0], v * half[1]], axis=1) + np.asarray(obj.position[:2], float)


#: Footprint overlap (m) below which two objects planned side by side are not treated as one inside the other.
SOLID_OVERLAP_TOL = 0.002


def _inside_footprint(obj, points, shrink, profiles=None) -> np.ndarray:
    "Which env-frame ``points`` lie in ``obj``'s footprint (``footprint_points``' shape) drawn in by ``shrink``."
    rot = _rotation(obj.orientation)
    extent = np.asarray(obj.extent, float)
    local = points - np.asarray(obj.position[:2], float)
    if _upright(rot):
        local, half = pm.matmul(local, rot[:2, :2]), extent[:2] / 2 - shrink
    else:
        half = pm.matmul(np.abs(rot), extent / 2)[:2] - shrink
    if (half <= 0).any():
        return np.zeros(len(points), bool)
    if is_round(obj, profiles):
        return (local[:, 0] / half[0]) ** 2 + (local[:, 1] / half[1]) ** 2 <= 1.0
    return (np.abs(local) <= half).all(axis=1)


def solid_overlap(a, b, tol=SOLID_OVERLAP_TOL, profiles=None) -> float:
    """Depth (m) to which two side-by-side objects are planned inside one another (open containers excluded)."""
    if a.extent is None or b.extent is None or a.bottom is None or b.bottom is None:
        return 0.0
    if container_top(a, profiles) is not None or container_top(b, profiles) is not None:
        return 0.0
    if min(a.bottom + a.height, b.bottom + b.height) - max(a.bottom, b.bottom) <= 1e-3:
        return 0.0
    points_a, points_b = footprint_points(a, profiles), footprint_points(b, profiles)

    def overlaps(shrink):
        return bool(_inside_footprint(b, points_a, shrink, profiles).any()
                    or _inside_footprint(a, points_b, shrink, profiles).any())

    if not overlaps(tol):
        return 0.0
    lo, hi = tol, float(min(*a.extent[:2], *b.extent[:2]) / 2)
    for _ in range(_OVERLAP_BISECTIONS):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if overlaps(mid) else (lo, mid)
    return float(lo)


def box_half_z(obj) -> float:
    "Half the env-frame AABB height of ``obj``'s extent box under its planned orientation (``ObjectSpec``'s box)."
    return sum(abs(r) * e for r, e in zip(quat_rows_xyzw(obj.orientation)[2], obj.extent)) / 2


def rest_height(under, rider, profiles=None) -> float:
    """Height above ``under``'s planned bottom where ``rider``'s planned bottom rests: the planned box top, or a
    container's surface (<= rim; measured on the extent box, so offset by the box bottom's distance to the planned
    bottom where the planned box is the delivered collider's, ``collider_hull.planned_z``)."""
    height = under.height
    top = container_top(under, profiles)
    if top is None or rider.extent is None:
        return height
    surface = box_rest_height(under, rider, profiles)
    z = under.planned_z()
    if z is None:
        return surface
    half = box_half_z(under)
    return height if surface >= 2 * half - 1e-9 else surface - half - z[0]   # the rim: the planned top


def box_rest_height(under, rider, profiles=None) -> float:
    """Height above ``under``'s extent-box bottom where ``rider``'s extent box rests as the twins author it: the box
    top, or an open container's measured surface under ``rider``'s footprint (<= rim)."""
    height = 2 * box_half_z(under)
    top = container_top(under, profiles)
    if top is None or rider.extent is None:
        return height
    rot = _rotation(under.orientation)
    extent = np.asarray(under.extent, float)
    local = pm.matmul(footprint_points(rider, profiles) - np.asarray(under.position[:2], float), rot[:2, :2])
    n = top.shape[0]
    i = np.floor((local[:, 0] / extent[0] + 0.5) * n).astype(int)
    j = np.floor((local[:, 1] / extent[1] + 0.5) * n).astype(int)
    over = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    if not over.any():
        return height
    surface = float(top[i[over], j[over]].max()) * extent[2]
    return float(surface if surface >= extent[2] - 1e-9 else min(surface + CONTAINER_REST_CLEARANCE, extent[2]))
