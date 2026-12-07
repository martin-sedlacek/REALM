"""The handheld device spec: ``realm/config/robots/handheld/<device>/spec.yaml`` -> :class:`HandheldSpec`.

One file per device (both hands use it), filled in by the device lanes; the schema is documented field by field in
``realm/robots/handheld/README.md`` (section *Device spec schema*). Units are SI (m, kg, N, s, rad) unless a key says
``_deg``; quaternions are ``xyzw``; rotation matrices are 3x3 rows-major with the rotated frame's axes as columns.

Frames (README, *Frames*):

- ``B``: the device's base link (its CAD ``base_link``); links, jaw joints, the TCP and the wrist camera live in it.
- REALM TCP ``T``: origin between the pads at the fingertips, ``+z`` the approach direction (out of the fingers),
  ``+y`` the opening axis (the left finger moves towards ``+y`` as the jaw opens), ``+x = y x z``.
- Torso ``O``: the planning frame of the shared engine; ``embodiment.start`` poses are ``T`` in ``O``.
- Dataset frames: the dataset's world and TCP conventions (``dataset``), mapped by ``realm.robots.handheld.frames``.

Meshes are referenced through ``mesh_root`` (``${REALM_HANDHELD_MESH_ROOT}`` and the usual ``${REALM_ASSET_ROOT}`` /
``${REALM_REPO}`` macros), never copied into the tree: a device whose meshes cannot ship (TacClaw: no licence) still
loads; the USD builder refuses a missing mesh unless the link names a primitive ``visual_fallback``.

Host-only: numpy + yaml.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from realm import plan_math as pm
from realm.config.io import load_yaml
from realm.geometry import quat_to_matrix_xyzw
from realm.robots.definition import expand_asset_path

SCHEMA = "realm.handheld/1"
SPEC_DIR = Path(__file__).resolve().parents[2] / "config" / "robots" / "handheld"
SPEC_FILE = "spec.yaml"
#: The fake device of the tests: clearly fake values, never a registered profile.
EXAMPLE_DEVICE = "_example"
MESH_ROOT_VARIABLE = "REALM_HANDHELD_MESH_ROOT"
SIDES = ("left", "right")
LENS_MODELS = ("opencv_fisheye", "opencv_pinhole")
SHAPES = ("box", "sphere", "capsule", "cylinder", "mesh")
JAW_TYPES = ("prismatic", "revolute")
JAW_COUPLINGS = ("mimic", "independent")
QUAT_ORDERS = ("xyzw", "wxyz")
AXES = ("x", "y", "z")
#: Rotation-matrix tolerance (orthonormal, det +1) and unit-quaternion tolerance.
ROTATION_TOL = 1e-6
#: The pair's physics rate [Hz] and the default control rate (the policy's action rate, the dataset's).
PHYSICS_HZ, DEFAULT_CONTROL_HZ = 240, 30
#: The jaw's default squeeze offset [m]: the drive targets this far inside the commanded opening (README, *Jaw*).
DEFAULT_SQUEEZE_OFFSET_M = 0.003


class SpecError(ValueError):
    "A device spec that does not validate; the message names the file and the key."


#: The maintainer's runtime values for what a device spec marks ``{missing: <why>}`` (README, *Missing values*).
DEFAULTS_FILE = "defaults.yaml"
#: The keys a spec may mark missing: the defaults file's key for each.
MISSABLE = {"mass_kg": "link_mass_kg", "com": "link_com", "inertia": "link_inertia",
            "force_limit_n": "jaw_force_limit_n", "latency_s": "stream_latency_s", "k": "lens_k"}


def is_missing(value) -> bool:
    "A ``{missing: <why>[, candidates: [...]]}`` marker: the sources do not give the value."
    return isinstance(value, dict) and "missing" in value


def load_defaults(root: Optional[Path] = None) -> dict:
    "``<root>/defaults.yaml``: the maintainer's values for missing keys, with their ``status``."
    path = Path(root or SPEC_DIR) / DEFAULTS_FILE
    data = load_yaml(path.read_text()) if path.is_file() else {}
    return dict(data or {}, source_path=str(path))


class _Filled:
    "The missing keys of one spec and the defaults that fill them (recorded on the spec as ``defaulted``)."

    def __init__(self, defaults):
        self.defaults, self.used = defaults or {}, []

    def value(self, key, data, where, parse, role=None):
        "``data[key]``, or the default for it when the spec marks it missing (refused when there is none)."
        raw = data[key]
        if not is_missing(raw):
            return parse(raw)
        name = MISSABLE[key]
        default = self.defaults.get(name)
        if isinstance(default, dict) and role is not None:      # per link role (base / finger)
            default = default.get(role)
        if default is None:
            raise SpecError(f"{where}.{key} is missing ({raw['missing']!r}) and {self.defaults.get('source_path')} "
                            f"has no {name}{'.' + role if role else ''}")
        self.used.append(f"{where}.{key}: {name} = {default!r} ({raw['missing']})")
        return default


# --- values --------------------------------------------------------------------------------------------------------

def _num(value, where, *, positive=False, nonnegative=False, lo=None, hi=None) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise SpecError(f"{where}: expected a number, got {value!r}") from None
    if not math.isfinite(out):
        raise SpecError(f"{where}: must be finite, got {value!r}")
    if positive and out <= 0:
        raise SpecError(f"{where}: must be positive, got {out}")
    if nonnegative and out < 0:
        raise SpecError(f"{where}: must be nonnegative, got {out}")
    if lo is not None and out < lo or hi is not None and out > hi:
        raise SpecError(f"{where}: must lie in [{lo}, {hi}], got {out}")
    return out


def _vec(value, n, where, **checks) -> tuple:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise SpecError(f"{where}: expected {n} numbers, got {value!r}")
    return tuple(_num(v, f"{where}[{i}]", **checks) for i, v in enumerate(value))


def _quat(value, where) -> tuple:
    quat = _vec(value, 4, where)
    if abs(pm.norm(np.asarray(quat)) - 1.0) > ROTATION_TOL:
        raise SpecError(f"{where}: must be a unit xyzw quaternion, got {list(quat)}")
    return quat


def _rotation(value, where) -> tuple:
    "A proper rotation matrix (orthonormal, det +1), rows-major; the rotated frame's axes are its columns."
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SpecError(f"{where}: expected a 3x3 matrix (three rows), got {value!r}")
    rows = tuple(_vec(row, 3, f"{where}[{i}]") for i, row in enumerate(value))
    matrix = np.asarray(rows)
    if np.abs(pm.matmul(matrix.T, matrix) - np.eye(3)).max() > ROTATION_TOL:
        raise SpecError(f"{where}: not orthonormal")
    if _det3(matrix) < 0:
        raise SpecError(f"{where}: a reflection (det -1); mirroring is `dataset.mirror`, not a rotation")
    return rows


def _det3(m) -> float:
    return float(m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                 + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def _keys(data, where, required=(), optional=()) -> dict:
    if not isinstance(data, dict):
        raise SpecError(f"{where}: expected a mapping, got {type(data).__name__}")
    missing = [k for k in required if k not in data]
    unknown = sorted(set(data) - set(required) - set(optional))
    if missing:
        raise SpecError(f"{where}: missing {missing}")
    if unknown:
        raise SpecError(f"{where}: unknown keys {unknown} (schema {SCHEMA}: README, Device spec schema)")
    return data


@dataclass(frozen=True)
class Pose:
    "A frame: ``position`` [m] and ``quat_xyzw`` of the child in its parent."
    position: tuple = (0.0, 0.0, 0.0)
    quat_xyzw: tuple = (0.0, 0.0, 0.0, 1.0)

    def matrix(self) -> np.ndarray:
        out = np.eye(4)
        out[:3, :3] = quat_to_matrix_xyzw(self.quat_xyzw)
        out[:3, 3] = self.position
        return out


def _pose(data, where) -> Pose:
    data = _keys(data, where, ("position", "quat_xyzw"))
    return Pose(_vec(data["position"], 3, f"{where}.position"), _quat(data["quat_xyzw"], f"{where}.quat_xyzw"))


# --- geometry ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Shape:
    """A collision or visual shape in its link's frame: ``box`` (``size`` full extents), ``sphere`` (``radius``),
    ``capsule`` / ``cylinder`` (``radius``, ``height`` along local +z), ``mesh`` (``mesh`` path under ``mesh_root``,
    ``scale``, and ``size``: its bounding box's full extents about ``pose``, what the planner keeps clear without
    reading the mesh; a collision mesh is its convex hull)."""
    kind: str
    pose: Pose = Pose()
    size: Optional[tuple] = None
    radius: Optional[float] = None
    height: Optional[float] = None
    mesh: Optional[str] = None
    scale: tuple = (1.0, 1.0, 1.0)
    rgba: Optional[tuple] = None


def _shape(data, where) -> Shape:
    data = _keys(data, where, ("kind",), ("pose", "size", "radius", "height", "mesh", "scale", "rgba"))
    kind = str(data["kind"])
    if kind not in SHAPES:
        raise SpecError(f"{where}.kind: one of {SHAPES}, got {kind!r}")
    needs = {"box": ("size",), "sphere": ("radius",), "capsule": ("radius", "height"),
             "cylinder": ("radius", "height"), "mesh": ("mesh", "size")}[kind]
    missing = [k for k in needs if data.get(k) is None]
    if missing:
        raise SpecError(f"{where}: a {kind} needs {missing}")
    return Shape(
        kind=kind, pose=_pose(data["pose"], f"{where}.pose") if data.get("pose") else Pose(),
        size=_vec(data["size"], 3, f"{where}.size", positive=True) if data.get("size") is not None else None,
        radius=_num(data["radius"], f"{where}.radius", positive=True) if data.get("radius") is not None else None,
        height=_num(data["height"], f"{where}.height", positive=True) if data.get("height") is not None else None,
        mesh=str(data["mesh"]) if data.get("mesh") is not None else None,
        scale=_vec(data.get("scale", (1.0, 1.0, 1.0)), 3, f"{where}.scale", positive=True),
        rgba=_vec(data["rgba"], 4, f"{where}.rgba", lo=0.0, hi=1.0) if data.get("rgba") is not None else None)


def shape_bounds(shape) -> tuple:
    "(lower, upper) of a shape's AABB in its link frame (a mesh: its declared ``size`` about its pose)."
    if shape.kind in ("box", "mesh"):
        half = 0.5 * np.asarray(shape.size, float) * (np.asarray(shape.scale) if shape.kind == "mesh" else 1.0)
    elif shape.kind == "sphere":
        half = np.full(3, shape.radius)
    else:  # capsule / cylinder along local z
        half = np.array([shape.radius, shape.radius,
                         0.5 * shape.height + (shape.radius if shape.kind == "capsule" else 0.0)])
    pose = shape.pose.matrix()
    extent = pm.matmul(np.abs(pose[:3, :3]), half)
    return pose[:3, 3] - extent, pose[:3, 3] + extent


def collision_mass_properties(shapes, mass) -> tuple:
    """(centre of mass, (ixx, iyy, izz, ixy, ixz, iyz)) of ``mass`` spread uniformly over the shapes' AABBs: the
    ``collision_centroid`` / ``collision_boxes`` defaults of a link whose spec marks them missing."""
    boxes = [shape_bounds(shape) for shape in shapes]
    volumes = np.array([float(np.prod(hi - lo)) for lo, hi in boxes])
    weights = volumes / volumes.sum()
    centres = np.array([(lo + hi) / 2 for lo, hi in boxes])
    com = (weights[:, None] * centres).sum(axis=0)
    inertia = np.zeros((3, 3))
    for w, (lo, hi), c in zip(weights, boxes, centres):
        a, b, h = hi - lo
        m = w * mass
        inertia += np.diag([m * (b * b + h * h), m * (a * a + h * h), m * (a * a + b * b)]) / 12.0
        d = c - com
        inertia += m * (float(pm.dot(d, d)) * np.eye(3) - d[:, None] * d[None, :])
    return tuple(float(v) for v in com), tuple(float(inertia[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1),
                                                                                  (0, 2), (1, 2)))


@dataclass(frozen=True)
class Link:
    """A rigid body of the device in ``B`` at zero jaw travel: mass [kg], centre of mass [m], inertia about the centre
    of mass [kg m^2] as ``(ixx, iyy, izz, ixy, ixz, iyz)`` in the link frame; collision and visual shapes.
    ``visual_fallback: collision`` renders the collision shapes when a visual mesh is not present on this host."""
    name: str
    mass_kg: float
    com: tuple
    inertia: tuple
    collision: tuple
    visual: tuple
    visual_fallback: Optional[str] = None

    def inertia_matrix(self) -> np.ndarray:
        ixx, iyy, izz, ixy, ixz, iyz = self.inertia
        return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


def _link(name, data, where, filled=None, role=None) -> Link:
    "A link; ``mass_kg``, ``com``, ``inertia`` may be ``{missing: ...}`` (``role``: base or finger, for the default)."
    data = _keys(data, where, ("mass_kg", "com", "inertia", "collision"), ("visual", "visual_fallback"))
    filled = filled or _Filled(None)
    collision = tuple(_shape(s, f"{where}.collision[{i}]") for i, s in enumerate(data["collision"] or []))
    if not collision:
        raise SpecError(f"{where}.collision: at least one shape (the hands touch the scene)")
    mass = float(filled.value("mass_kg", data, where, lambda v: _num(v, f"{where}.mass_kg", positive=True), role))
    derived_com, derived_inertia = collision_mass_properties(collision, mass)
    rules = {"collision_centroid": derived_com, "collision_boxes": derived_inertia}
    com = filled.value("com", data, where, lambda v: _vec(v, 3, f"{where}.com"))
    inertia = filled.value("inertia", data, where, lambda v: _vec(v, 6, f"{where}.inertia"))
    link = Link(
        name=str(name), mass_kg=mass, com=tuple(rules.get(com, com)) if isinstance(com, str) else tuple(com),
        inertia=tuple(rules.get(inertia, inertia)) if isinstance(inertia, str) else tuple(inertia),
        collision=collision,
        visual=tuple(_shape(s, f"{where}.visual[{i}]") for i, s in enumerate(data.get("visual") or [])),
        visual_fallback=data.get("visual_fallback"))
    if len(link.com) != 3 or len(link.inertia) != 6:
        raise SpecError(f"{where}: a default for com / inertia is a value or 'collision_centroid' / 'collision_boxes'")
    if link.visual_fallback not in (None, "collision"):
        raise SpecError(f"{where}.visual_fallback: null or 'collision', got {link.visual_fallback!r}")
    m = link.inertia_matrix()
    minors = (m[0][0], m[0][0] * m[1][1] - m[0][1] * m[1][0], _det3(m))
    if min(minors) <= 0:  # Sylvester's criterion
        raise SpecError(f"{where}.inertia: not positive definite")
    diagonal = (m[0][0], m[1][1], m[2][2])
    # I_xx + I_yy - I_zz = 2 int z^2 dm >= 0 in every frame: a physical body's diagonal obeys the triangle inequality
    if any(diagonal[i] + diagonal[j] < diagonal[k] * (1 - 1e-9) for i, j, k in ((0, 1, 2), (1, 2, 0), (0, 2, 1))):
        raise SpecError(f"{where}.inertia: its diagonal violates the triangle inequality (no physical body)")
    return link


# --- jaw -----------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class JawJoint:
    "One finger's joint: ``child`` link, ``axis`` (unit, ``B``), the child frame in ``B`` at q = 0, limit [m or rad]."
    name: str
    child: str
    axis: tuple
    origin: Pose
    limit: tuple


@dataclass(frozen=True)
class Jaw:
    """The jaw: ``map`` rows ``(opening_m, q_left, q_right)``, strictly increasing in opening, from the closed
    opening (first row) to the stroke (last row), interpolated piecewise linearly (a linkage gives several rows, a
    rack two); ``force_limit_n``: the squeeze force between the pads at which the drive saturates; ``max_speed_m_s``:
    the opening rate limit; ``squeeze_offset_m``: how far inside the commanded opening the drive targets (a handheld
    recording stops at the object's width: the offset turns it into the squeeze, README *Jaw*); ``coupling``:
    ``mimic`` keeps the fingers mirrored under load."""
    type: str
    joints: dict
    map: tuple
    force_limit_n: float
    max_speed_m_s: float
    squeeze_offset_m: float = DEFAULT_SQUEEZE_OFFSET_M
    coupling: str = "mimic"
    stiffness: Optional[float] = None
    damping: Optional[float] = None
    pad_links: tuple = ()
    #: How ``map`` was obtained: ``measured``, ``derived`` (e.g. sampled from CAD) or ``assumed``; ``map_note`` why.
    map_status: str = "measured"
    map_note: str = ""

    @property
    def min_opening_m(self) -> float:
        return self.map[0][0]

    @property
    def stroke_m(self) -> float:
        return self.map[-1][0]


MAP_STATUSES = ("measured", "derived", "assumed")


def _jaw_joints(data, where, links) -> dict:
    "{finger side: JawJoint} of a ``joints`` block."
    joints = {}
    for side in SIDES:
        jw = f"{where}.{side}"
        j = _keys((data or {}).get(side), jw, ("name", "child", "axis", "origin", "limit"))
        axis = np.asarray(_vec(j["axis"], 3, f"{jw}.axis"))
        if abs(pm.norm(axis) - 1.0) > ROTATION_TOL:
            raise SpecError(f"{jw}.axis: must be a unit vector, got {axis.tolist()}")
        limit = _vec(j["limit"], 2, f"{jw}.limit")
        if not limit[0] < limit[1]:
            raise SpecError(f"{jw}.limit: lower < upper, got {list(limit)}")
        if str(j["child"]) not in links:
            raise SpecError(f"{jw}.child: {j['child']!r} is not a link ({sorted(links)})")
        joints[side] = JawJoint(str(j["name"]), str(j["child"]), tuple(axis), _pose(j["origin"], f"{jw}.origin"),
                                limit)
    return joints


def _check_map(rows, joints, where):
    "Each finger's map values within its joint limit and monotone in the opening."
    for column, side in ((1, "left"), (2, "right")):
        q = [r[column] for r in rows]
        lo, hi = joints[side].limit
        if min(q) < lo - 1e-9 or max(q) > hi + 1e-9:
            raise SpecError(f"{where}.map: {side} finger values {min(q)}..{max(q)} leave its joint limit {lo}..{hi}")
        steps = np.diff(q)
        if not ((steps > 0).all() or (steps < 0).all()):
            raise SpecError(f"{where}.map: the {side} finger must move monotonically with the opening")


def _jaw(data, where, links, filled=None) -> Jaw:
    data = _keys(data, where, ("type", "joints", "map", "force_limit_n", "max_speed_m_s"),
                 ("squeeze_offset_m", "coupling", "stiffness", "damping", "pad_links", "map_status", "map_note"))
    filled = filled or _Filled(None)
    kind = str(data["type"])
    if kind not in JAW_TYPES:
        raise SpecError(f"{where}.type: one of {JAW_TYPES}, got {kind!r}")
    joints = _jaw_joints(data["joints"], f"{where}.joints", links)
    rows = tuple(_vec(r, 3, f"{where}.map[{i}]") for i, r in enumerate(data["map"] or []))
    if len(rows) < 2:
        raise SpecError(f"{where}.map: at least two rows (closed, stroke)")
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise SpecError(f"{where}.map: openings must increase strictly row by row")
    if rows[0][0] < 0:
        raise SpecError(f"{where}.map: the closed opening must be nonnegative, got {rows[0][0]}")
    _check_map(rows, joints, where)
    status = str(data.get("map_status", "measured"))
    if status not in MAP_STATUSES:
        raise SpecError(f"{where}.map_status: one of {MAP_STATUSES}, got {status!r}")
    coupling = str(data.get("coupling", "mimic"))
    if coupling not in JAW_COUPLINGS:
        raise SpecError(f"{where}.coupling: one of {JAW_COUPLINGS}, got {coupling!r}")
    pads = tuple(str(p) for p in (data.get("pad_links") or (joints["left"].child, joints["right"].child)))
    if any(p not in links for p in pads):
        raise SpecError(f"{where}.pad_links: {list(pads)} must name links")
    optional = {k: _num(data[k], f"{where}.{k}", positive=True) if data.get(k) is not None else None
                for k in ("stiffness", "damping")}
    force = filled.value("force_limit_n", data, where, lambda v: _num(v, f"{where}.force_limit_n", positive=True))
    return Jaw(type=kind, joints=joints, map=rows, force_limit_n=_num(force, f"{where}.force_limit_n", positive=True),
               map_status=status, map_note=str(data.get("map_note", "")),
               max_speed_m_s=_num(data["max_speed_m_s"], f"{where}.max_speed_m_s", positive=True),
               squeeze_offset_m=_num(data.get("squeeze_offset_m", DEFAULT_SQUEEZE_OFFSET_M),
                                     f"{where}.squeeze_offset_m", nonnegative=True),
               coupling=coupling, pad_links=pads, **optional)


# --- cameras -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Lens:
    """The calibrated lens at the recorded ``size``: ``opencv_fisheye`` (Kannala-Brandt, r = f (t + k1 t^3 + k2 t^5 +
    k3 t^7 + k4 t^9) of the off-axis angle t) or ``opencv_pinhole`` (k = k1, k2, p1, p2[, k3]); ``max_fov_deg``: the
    full angle over which the calibration is valid; ``circle_fov_deg``: the image circle's full angle (pixels outside
    it are black), default ``max_fov_deg``."""
    model: str
    fx: float
    fy: float
    cx: float
    cy: float
    k: tuple
    max_fov_deg: float
    circle_fov_deg: Optional[float] = None


@dataclass(frozen=True)
class WristCamera:
    """The wrist camera: ``mount`` is the camera frame in ``B`` in OpenCV axes (+z optical axis, +x image right, +y
    image down); ``size`` (W, H) the recorded resolution, which the policy receives raw; ``stream``: the camera's
    clock ``{rate_hz, latency_s}`` (``realm.sim.camera_stream``) or None (a live view)."""
    mount: Pose
    size: tuple
    lens: Lens
    near_m: float = 0.01
    stream: Optional[dict] = None


def _lens(data, where, size, filled=None) -> Lens:
    "A lens; ``k`` may be ``{missing: ...}`` (an equidistant fisheye's default is no distortion: ``lens_k``)."
    data = _keys(data, where, ("model", "fx", "fy", "cx", "cy", "k", "max_fov_deg"), ("circle_fov_deg",))
    model = str(data["model"])
    if model not in LENS_MODELS:
        raise SpecError(f"{where}.model: one of {LENS_MODELS}, got {model!r}")
    raw_k = (filled or _Filled(None)).value("k", data, where, lambda v: v)
    k = tuple(_num(v, f"{where}.k[{i}]") for i, v in enumerate(raw_k or []))
    if model == "opencv_fisheye" and len(k) != 4:
        raise SpecError(f"{where}.k: an opencv_fisheye lens has four coefficients k1..k4, got {len(k)}")
    if model == "opencv_pinhole" and len(k) not in (4, 5):
        raise SpecError(f"{where}.k: an opencv_pinhole lens has k1, k2, p1, p2[, k3], got {len(k)}")
    lens = Lens(model=model, fx=_num(data["fx"], f"{where}.fx", positive=True),
                fy=_num(data["fy"], f"{where}.fy", positive=True),
                cx=_num(data["cx"], f"{where}.cx", lo=0.0, hi=float(size[0])),
                cy=_num(data["cy"], f"{where}.cy", lo=0.0, hi=float(size[1])), k=k,
                max_fov_deg=_num(data["max_fov_deg"], f"{where}.max_fov_deg", positive=True, hi=360.0),
                circle_fov_deg=_num(data["circle_fov_deg"], f"{where}.circle_fov_deg", positive=True, hi=360.0)
                if data.get("circle_fov_deg") is not None else None)
    if model == "opencv_pinhole" and lens.max_fov_deg >= 180.0:
        raise SpecError(f"{where}.max_fov_deg: a pinhole lens sees less than 180 degrees")
    return lens


def _stream(data, where, filled=None):
    if data is None:
        return None
    data = _keys(data, where, ("rate_hz", "latency_s"))
    latency = (filled or _Filled(None)).value("latency_s", data, where,
                                              lambda v: _num(v, f"{where}.latency_s", nonnegative=True))
    return dict(rate_hz=_num(data["rate_hz"], f"{where}.rate_hz", positive=True),
                latency=_num(latency, f"{where}.latency_s", nonnegative=True))


def _wrist(data, where, filled=None, unit_lenses=None) -> dict:
    """{side: WristCamera}: one camera for both hands, with optional per-side overrides, then the selected unit's own
    calibration (``unit_lenses``: {side: partial lens}, from ``units``) over them; without one, the shared (fallback)
    lens."""
    data = _keys(data, where, ("mount", "size", "lens"), ("near_m", "stream", "sides"))
    sides = _keys(data.get("sides") or {}, f"{where}.sides", (), SIDES)
    out = {}
    for side in SIDES:
        merged = {k: v for k, v in data.items() if k != "sides"}
        override = _keys(sides.get(side) or {}, f"{where}.sides.{side}", (), ("mount", "lens", "stream", "near_m"))
        if "lens" in override:
            merged["lens"] = {**merged["lens"], **override["lens"]}
        if (unit_lenses or {}).get(side):
            merged["lens"] = {**merged["lens"], **unit_lenses[side]}
        merged.update({k: v for k, v in override.items() if k != "lens"})
        size = tuple(int(v) for v in _vec(merged["size"], 2, f"{where}.size", positive=True))
        out[side] = WristCamera(mount=_pose(merged["mount"], f"{where}.mount"), size=size,
                                lens=_lens(merged["lens"], f"{where}.lens", size, filled),
                                near_m=_num(merged.get("near_m", 0.01), f"{where}.near_m", positive=True),
                                stream=_stream(merged.get("stream"), f"{where}.stream", filled))
    return out


@dataclass(frozen=True)
class HeadCamera:
    """An optional pinhole head camera: its frame in the torso frame ``O`` in OpenCV axes, size and intrinsics.
    ``source``: ``calibrated`` (the device's, given as is) or ``realm_choice`` (a camera REALM chooses for a device
    without a calibrated one: centred, square pixels, ``hfov_deg`` across ``size``, mounted at ``mount``; recorded in
    every plan's provenance)."""
    pose: Pose
    size: tuple
    fx: float
    fy: float
    cx: float
    cy: float
    near_m: float = 0.01
    source: str = "calibrated"
    hfov_deg: Optional[float] = None
    mount: Optional[str] = None
    note: str = ""

    @property
    def status(self) -> str:
        return "realm_choice" if self.source == "realm_choice" else "calibrated"


HEAD_SOURCES = ("calibrated", "realm_choice")
#: Where a realm_choice head camera's ``pose`` is relative to: the dataset's head (its axes ``dataset.head_rotation``
#: in the camera), the torso frame ``O``, or the table top under the torso (``O``'s axes).
HEAD_MOUNTS = ("dataset_head", "torso", "table")


def _head(data, where) -> Optional[HeadCamera]:
    "The head camera block; a realm_choice camera's pose is relative to its mount until :func:`_mount_head`."
    if data is None:
        return None
    source = str(data.get("source", "calibrated"))
    if source not in HEAD_SOURCES:
        raise SpecError(f"{where}.source: one of {HEAD_SOURCES}, got {source!r}")
    if source == "calibrated":
        data = _keys(data, where, ("pose", "size", "fx", "fy", "cx", "cy"), ("near_m", "source"))
        size = tuple(int(v) for v in _vec(data["size"], 2, f"{where}.size", positive=True))
        return HeadCamera(pose=_pose(data["pose"], f"{where}.pose"), size=size,
                          fx=_num(data["fx"], f"{where}.fx", positive=True),
                          fy=_num(data["fy"], f"{where}.fy", positive=True),
                          cx=_num(data["cx"], f"{where}.cx", lo=0.0, hi=float(size[0])),
                          cy=_num(data["cy"], f"{where}.cy", lo=0.0, hi=float(size[1])),
                          near_m=_num(data.get("near_m", 0.01), f"{where}.near_m", positive=True))
    data = _keys(data, where, ("source", "size", "hfov_deg", "mount"), ("pose", "near_m", "status", "note"))
    if data.get("status", "realm_choice") != "realm_choice":
        raise SpecError(f"{where}.status: a realm_choice camera is marked realm_choice")
    mount = str(data["mount"])
    if mount not in HEAD_MOUNTS:
        raise SpecError(f"{where}.mount: one of {HEAD_MOUNTS}, got {mount!r}")
    if mount != "dataset_head" and data.get("pose") is None:
        raise SpecError(f"{where}.pose: a camera mounted on the {mount} states its pose there")
    size = tuple(int(v) for v in _vec(data["size"], 2, f"{where}.size", positive=True))
    hfov = _num(data["hfov_deg"], f"{where}.hfov_deg", positive=True, hi=170.0)
    f = 0.5 * size[0] / math.tan(math.radians(0.5 * hfov))
    return HeadCamera(pose=_pose(data["pose"], f"{where}.pose") if data.get("pose") else Pose(), size=size, fx=f, fy=f,
                      cx=0.5 * size[0], cy=0.5 * size[1],
                      near_m=_num(data.get("near_m", 0.01), f"{where}.near_m", positive=True), source=source,
                      hfov_deg=hfov, mount=mount, note=str(data.get("note", "")))


def _mount_head(head, dataset, embodiment, head_rotation_given, where):
    "A realm_choice head camera's pose in ``O`` from its mount (a calibrated one is already there)."
    if head is None or head.source != "realm_choice":
        return head
    relative = head.pose.matrix()
    if head.mount == "torso":
        pose = relative
    elif head.mount == "table":
        pose = relative.copy()
        pose[2, 3] += embodiment.table_height_m - float(embodiment.torso_position[2])
    else:
        if dataset.world_anchor != "fixed":
            raise SpecError(f"{where}.mount: dataset_head needs a fixed dataset world (not {dataset.world_anchor})")
        if not head_rotation_given:
            raise SpecError(f"{where}.mount: dataset_head needs dataset.head_rotation (the head's axes in the camera)")
        world = np.eye(4)
        rows, origin = dataset.world_for("left")
        world[:3, :3], world[:3, 3] = np.asarray(rows, float), origin
        axes = np.eye(4)
        axes[:3, :3] = np.asarray(dataset.head_rotation, float)
        # camera = W * (head in the dataset world) * (head in camera)^-1
        axes_inv = np.eye(4)
        axes_inv[:3, :3] = axes[:3, :3].T
        pose = pm.matmul(pm.matmul(world, relative), axes_inv)
    position = tuple(float(v) for v in pose[:3, 3])
    return replace(head, pose=Pose(position, _matrix_quat(pose[:3, :3])))


def _matrix_quat(r) -> tuple:
    "xyzw of a rotation matrix (scalar part nonnegative)."
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        k = (trace + 1.0) ** 0.5 * 2
        q = [(r[2][1] - r[1][2]) / k, (r[0][2] - r[2][0]) / k, (r[1][0] - r[0][1]) / k, 0.25 * k]
    else:
        i = max(range(3), key=lambda n: r[n][n])
        j, m = (i + 1) % 3, (i + 2) % 3
        k = (1.0 + r[i][i] - r[j][j] - r[m][m]) ** 0.5 * 2
        q = [0.0, 0.0, 0.0, (r[m][j] - r[j][m]) / k]
        q[i], q[j], q[m] = 0.25 * k, (r[j][i] + r[i][j]) / k, (r[m][i] + r[i][m]) / k
    n = sum(v * v for v in q) ** 0.5
    q = [v / n for v in q]
    return tuple(-v for v in q) if q[3] < 0 else tuple(q)


# --- controller, dataset, embodiment -------------------------------------------------------------------------------

@dataclass(frozen=True)
class AxisLimits:
    """One half of the pose controller: the closed-loop natural frequency [Hz] and damping ratio (>= 1: critically
    damped or slower, never oscillating), and the reference's speed and acceleration limits (m/s, m/s^2 for
    ``position``; rad/s, rad/s^2 for ``rotation``), set above the device's recorded envelope."""
    natural_freq_hz: float
    damping_ratio: float
    max_speed: float
    max_accel: float


def _axis(data, where) -> AxisLimits:
    data = _keys(data, where, ("natural_freq_hz", "damping_ratio", "max_speed", "max_accel"))
    return AxisLimits(natural_freq_hz=_num(data["natural_freq_hz"], f"{where}.natural_freq_hz", positive=True),
                      damping_ratio=_num(data["damping_ratio"], f"{where}.damping_ratio", lo=1.0, hi=10.0),
                      max_speed=_num(data["max_speed"], f"{where}.max_speed", positive=True),
                      max_accel=_num(data["max_accel"], f"{where}.max_accel", positive=True))


@dataclass(frozen=True)
class Controller:
    "The per-hand pose controller (README, *Controller*); ``workspace_half_extent_m``: TCP travel about the torso."
    position: AxisLimits
    rotation: AxisLimits
    workspace_half_extent_m: tuple


@dataclass(frozen=True)
class Mirror:
    "A reflection of one hand's poses: the dataset-world axis and the TCP axis reflected (README, *Frames*)."
    world: str
    tcp: str


ROTATION_ENCODINGS = ("quat", "rot6d")
WORLD_ANCHORS = ("fixed", "hand_start")


@dataclass(frozen=True)
class OpeningAngle:
    """The dataset's opening is an angle-like value ``a`` of finger ``finger``'s joint: ``q = offset + scale * a``,
    then the pad separation through ``jaw.map`` (``status``: measured, derived, assumed or uncertain)."""
    finger: str
    offset: float
    scale: float
    status: str = "measured"
    note: str = ""


@dataclass(frozen=True)
class WorldAnchor:
    """A world anchored at each hand's own start (``world_anchor: hand_start``): gravity-aligned (``+z`` up), its
    origin ``offset`` from the hand's dataset TCP in that TCP's frame at the start, its ``heading_world_axis`` the
    horizontal projection of the TCP's ``heading_axis`` there."""
    offset: tuple
    heading_axis: str
    heading_world_axis: str


@dataclass(frozen=True)
class Dataset:
    """How the training dataset writes poses and openings (README, *Frames* and *Policy interface*):
    ``world_rotation`` / ``world_origin`` (the dataset world in the torso frame; per side in ``world`` when the hands
    have their own worlds) or ``world_anchor: hand_start`` (each hand's world anchored at its start, ``anchor``); per
    side the dataset TCP frame in the REALM TCP frame (``tcp``: {side: (rotation rows, offset)}; the shared
    ``tcp_rotation`` / ``tcp_offset`` unless the side has its own); ``mirror`` per side; the wire's ``rotation``
    (``quat`` in ``quat_order``, or ``rot6d``: the first two columns of R); the opening: ``opening_scale`` x the
    pad separation + ``opening_offset_m``, or ``opening_angle`` per side (a finger joint angle, ``OpeningAngle``);
    ``head``: the head pose is on the wire (TacVerse's head-view layout), ``head_rotation`` the dataset head axes in
    the head camera's frame."""
    name: str
    quat_order: str
    world_rotation: tuple
    world_origin: tuple
    tcp_rotation: tuple
    tcp_offset: tuple
    mirror: dict
    opening_scale: float = 1.0
    opening_offset_m: float = 0.0
    tcp: dict = field(default_factory=dict)
    rotation: str = "quat"
    opening_angle: dict = field(default_factory=dict)
    head: bool = False
    head_rotation: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    world: dict = field(default_factory=dict)
    world_anchor: str = "fixed"
    anchor: Optional[WorldAnchor] = None

    def tcp_for(self, side) -> tuple:
        "(rotation rows, offset) of the dataset TCP in the REALM TCP frame for ``side``."
        return self.tcp.get(side) or (self.tcp_rotation, self.tcp_offset)

    def world_for(self, side) -> tuple:
        "(rotation rows, origin) of a fixed dataset world in the torso frame for ``side``."
        return self.world.get(side) or (self.world_rotation, self.world_origin)


IDENTITY_ROWS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
ANGLE_STATUSES = ("measured", "derived", "assumed", "uncertain")
DATASET_KEYS = ("quat_order", "world_rotation", "world_origin", "world_anchor", "anchor", "tcp_rotation",
                "tcp_offset", "sides", "mirror", "opening_scale", "opening_offset_m", "rotation", "opening_angle",
                "head", "head_rotation")


def _opening_angle(data, where, override=None) -> OpeningAngle:
    data = {**_keys(data, where, ("finger", "offset", "scale"), ("status", "note")), **(override or {})}
    if data["finger"] not in SIDES:
        raise SpecError(f"{where}.finger: the finger whose joint the angle drives, one of {SIDES}")
    status = str(data.get("status", "measured"))
    if status not in ANGLE_STATUSES:
        raise SpecError(f"{where}.status: one of {ANGLE_STATUSES}, got {status!r}")
    scale = _num(data["scale"], f"{where}.scale")
    if scale == 0:
        raise SpecError(f"{where}.scale: nonzero")
    return OpeningAngle(str(data["finger"]), _num(data["offset"], f"{where}.offset"), scale, status,
                        str(data.get("note", "")))


def _mirrors(data, where) -> dict:
    mirrors = _keys(data or {}, where, (), SIDES)
    mirror = {}
    for side in SIDES:
        m = mirrors.get(side)
        if m is None:
            mirror[side] = None
            continue
        m = _keys(m, f"{where}.{side}", ("world", "tcp"))
        if m["world"] not in AXES or m["tcp"] not in AXES:
            raise SpecError(f"{where}.{side}: world and tcp name an axis of {AXES}, got {m}")
        mirror[side] = Mirror(str(m["world"]), str(m["tcp"]))
    return mirror


def _dataset_sides(data, where) -> tuple:
    "({side: (tcp rotation, offset)}, {side: (world rotation, origin)}) of ``dataset.sides``."
    tcp, world = {}, {}
    for side, block in _keys(data or {}, where, (), SIDES).items():
        w = f"{where}.{side}"
        block = _keys(block, w, (), ("tcp_rotation", "tcp_offset", "world_rotation", "world_origin"))
        for name, out, rot, vec in (("tcp", tcp, "tcp_rotation", "tcp_offset"),
                                    ("world", world, "world_rotation", "world_origin")):
            if (rot in block) != (vec in block):
                raise SpecError(f"{w}: {rot} and {vec} together")
            if rot in block:
                out[side] = (_rotation(block[rot], f"{w}.{rot}"), _vec(block[vec], 3, f"{w}.{vec}"))
    return tcp, world


def _dataset(data, where, unit_angles=None) -> Dataset:
    data = _keys(data, where, ("name",), DATASET_KEYS)
    rotation = str(data.get("rotation", "quat"))
    if rotation not in ROTATION_ENCODINGS:
        raise SpecError(f"{where}.rotation: one of {ROTATION_ENCODINGS}, got {rotation!r}")
    order = str(data.get("quat_order", "xyzw"))
    if order not in QUAT_ORDERS:
        raise SpecError(f"{where}.quat_order: one of {QUAT_ORDERS}, got {order!r}")
    if rotation == "quat" and "quat_order" not in data:
        raise SpecError(f"{where}.quat_order: a quaternion wire states its order (xyzw or wxyz)")
    tcp, world = _dataset_sides(data.get("sides"), f"{where}.sides")
    shared = "tcp_rotation" in data and "tcp_offset" in data
    if not shared and set(tcp) != set(SIDES):
        raise SpecError(f"{where}: tcp_rotation and tcp_offset, shared or per side (sides.<side>) for both hands")
    anchor_kind = str(data.get("world_anchor", "fixed"))
    if anchor_kind not in WORLD_ANCHORS:
        raise SpecError(f"{where}.world_anchor: one of {WORLD_ANCHORS}, got {anchor_kind!r}")
    anchor = None
    if anchor_kind == "hand_start":
        a = _keys(data.get("anchor"), f"{where}.anchor", ("offset", "heading_axis", "heading_world_axis"))
        if a["heading_axis"] not in AXES or a["heading_world_axis"] not in ("x", "y"):
            raise SpecError(f"{where}.anchor: heading_axis one of {AXES}, heading_world_axis x or y")
        anchor = WorldAnchor(_vec(a["offset"], 3, f"{where}.anchor.offset"), str(a["heading_axis"]),
                             str(a["heading_world_axis"]))
    elif "world_rotation" not in data and set(world) != set(SIDES):
        raise SpecError(f"{where}: world_rotation and world_origin, shared or per side, or world_anchor: hand_start")
    angles = {}
    if data.get("opening_angle") is not None:
        if "opening_scale" in data or "opening_offset_m" in data:
            raise SpecError(f"{where}: opening_angle or opening_scale / opening_offset_m, not both")
        angles = {side: _opening_angle(data["opening_angle"], f"{where}.opening_angle", (unit_angles or {}).get(side))
                  for side in SIDES}
    return Dataset(name=str(data["name"]), quat_order=order, rotation=rotation,
                   world_rotation=_rotation(data["world_rotation"], f"{where}.world_rotation")
                   if "world_rotation" in data else IDENTITY_ROWS,
                   world_origin=_vec(data["world_origin"], 3, f"{where}.world_origin")
                   if "world_origin" in data else (0.0, 0.0, 0.0),
                   tcp_rotation=_rotation(data["tcp_rotation"], f"{where}.tcp_rotation") if shared else IDENTITY_ROWS,
                   tcp_offset=_vec(data["tcp_offset"], 3, f"{where}.tcp_offset") if shared else (0.0, 0.0, 0.0),
                   tcp=tcp, world=world, world_anchor=anchor_kind, anchor=anchor,
                   mirror=_mirrors(data.get("mirror"), f"{where}.mirror"),
                   opening_scale=_num(data.get("opening_scale", 1.0), f"{where}.opening_scale", positive=True),
                   opening_offset_m=_num(data.get("opening_offset_m", 0.0), f"{where}.opening_offset_m"),
                   opening_angle=angles, head=bool(data.get("head", False)),
                   head_rotation=_rotation(data["head_rotation"], f"{where}.head_rotation")
                   if data.get("head_rotation") is not None else IDENTITY_ROWS)


@dataclass(frozen=True)
class Embodiment:
    """Where the pair stands in a REALM scene: ``torso_position`` (the planning frame ``O`` in the env frame, the
    articulation root at the env origin), ``table_height_m`` (the table top in the env frame), ``start`` (REALM TCP in
    ``O`` per side), ``start_opening_m``, the optional head camera and ``control_hz`` (the policy's action rate, a
    divisor of :data:`PHYSICS_HZ`)."""
    torso_position: tuple
    table_height_m: float
    start: dict
    start_opening_m: float
    head_camera: Optional[HeadCamera] = None
    control_hz: int = DEFAULT_CONTROL_HZ


def _embodiment(data, where) -> Embodiment:
    data = _keys(data, where, ("torso_position", "table_height_m", "start", "start_opening_m"),
                 ("head_camera", "control_hz"))
    start = _keys(data["start"], f"{where}.start", SIDES)
    control_hz = int(_num(data.get("control_hz", DEFAULT_CONTROL_HZ), f"{where}.control_hz", positive=True))
    if PHYSICS_HZ % control_hz:
        raise SpecError(f"{where}.control_hz: must divide the physics rate {PHYSICS_HZ} Hz, got {control_hz}")
    return Embodiment(torso_position=_vec(data["torso_position"], 3, f"{where}.torso_position"),
                      table_height_m=_num(data["table_height_m"], f"{where}.table_height_m", positive=True),
                      start={s: _pose(start[s], f"{where}.start.{s}") for s in SIDES},
                      start_opening_m=_num(data["start_opening_m"], f"{where}.start_opening_m", nonnegative=True),
                      head_camera=_head(data.get("head_camera"), f"{where}.head_camera"), control_hz=control_hz)


# --- the spec ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class HandheldSpec:
    schema: str
    device: str
    profile: str
    example: bool
    description: str
    base_link: str
    tcp: Pose
    links: dict
    jaw: Jaw
    wrist_camera: dict
    controller: Controller
    dataset: Dataset
    embodiment: Embodiment
    mesh_root: Optional[str] = None
    provenance: tuple = ()
    source_path: Optional[str] = None
    extras: dict = field(default_factory=dict)
    #: {side: Hand} when the two hands are different models (``sides``); empty: both are ``links`` / ``jaw.joints``.
    hands: dict = field(default_factory=dict)
    #: The keys the spec marks missing, each with the default that filled it (``defaults.yaml``).
    defaulted: tuple = ()
    defaults_status: Optional[str] = None
    #: {side: unit serial} whose own calibration (``units``) this spec carries; absent: the shared values.
    units: dict = field(default_factory=dict)

    def links_of(self, side) -> dict:
        "The links of hand ``side``."
        return self.hands[side].links if side in self.hands else self.links

    def jaw_joints_of(self, side) -> dict:
        "The finger joints of hand ``side``."
        return self.hands[side].jaw_joints if side in self.hands else self.jaw.joints

    def urdf_of(self, side) -> Optional[str]:
        return self.hands[side].urdf if side in self.hands else None

    @property
    def total_mass_kg(self) -> float:
        "The heavier hand's mass [kg]."
        return float(max(sum(link.mass_kg for link in self.links_of(s).values()) for s in SIDES))

    def mesh_path(self, relative: str) -> str:
        """``relative`` under the expanded ``mesh_root`` (``${REALM_HANDHELD_MESH_ROOT}``, ``${REALM_ASSET_ROOT}``,
        ``${REALM_REPO}``); an absolute ``relative`` is kept. Existence is the USD builder's check."""
        if os.path.isabs(relative):
            return relative
        if self.mesh_root is None:
            raise SpecError(f"{self.source_path}: a mesh {relative!r} is named but mesh_root is null")
        return os.path.join(expand_mesh_root(self.mesh_root), relative)


@dataclass(frozen=True)
class Hand:
    "One hand's own model (``sides.<side>``): its links, its finger joints and the URDF they come from."
    links: dict
    jaw_joints: dict
    urdf: Optional[str] = None


def expand_mesh_root(root: str) -> str:
    "``mesh_root`` with its macros expanded; an unset ``${REALM_HANDHELD_MESH_ROOT}`` stays visible in the path."
    return expand_asset_path(root)


TOP_REQUIRED = ("schema", "device", "profile", "base_link", "tcp", "jaw", "wrist_camera", "controller",
                "dataset", "embodiment")
TOP_OPTIONAL = ("example", "description", "mesh_root", "provenance", "extras", "links", "sides", "units",
                "default_units")
UNIT_KEYS = ("lens", "opening_angle", "note", "calibration_date")
LENS_KEYS = ("model", "fx", "fy", "cx", "cy", "k", "max_fov_deg", "circle_fov_deg")


def _units(data, where, chosen) -> tuple:
    """({side: partial lens}, {side: partial opening angle}, {side: serial}) of the units ``chosen`` ({side: serial
    or None}; None: ``default_units``) from the ``units`` table: each unit's own calibration over the shared values."""
    table = data.get("units") or {}
    if not isinstance(table, dict):
        raise SpecError(f"{where}.units: a mapping of unit serial -> its calibration")
    for serial, unit in table.items():
        unit = _keys(unit, f"{where}.units.{serial}", (), UNIT_KEYS)
        _keys(unit.get("lens") or {}, f"{where}.units.{serial}.lens", (), LENS_KEYS)
        _keys(unit.get("opening_angle") or {}, f"{where}.units.{serial}.opening_angle", (), ("offset", "scale",
                                                                                            "status", "note"))
    default = _keys(data.get("default_units") or {}, f"{where}.default_units", (), SIDES)
    selected = {side: (chosen or {}).get(side, default.get(side)) for side in SIDES}
    lenses, angles = {}, {}
    for side, serial in selected.items():
        if serial is None:
            continue
        if serial not in table:
            raise SpecError(f"{where}: unit {serial!r} ({side} hand) is not in units ({sorted(table)})")
        lenses[side] = dict(table[serial].get("lens") or {})
        angles[side] = dict(table[serial].get("opening_angle") or {})
    return lenses, angles, {side: serial for side, serial in selected.items() if serial is not None}


def _links(data, where, base, filled) -> dict:
    "A ``links`` block: the base link and the two fingers (the defaults' role of each)."
    if not isinstance(data, dict):
        raise SpecError(f"{where}: a mapping of link name -> link")
    return {str(n): _link(n, v, f"{where}.{n}", filled, "base" if str(n) == base else "finger")
            for n, v in data.items()}


def _hands(data, where, base, jaw, filled) -> dict:
    "{side: Hand} of a ``sides`` block: per hand its links, finger joints and URDF, named as the other hand's."
    sides = _keys(data, where, (), SIDES)
    hands = {}
    for side, block in sides.items():
        block = _keys(block, f"{where}.{side}", ("links", "jaw_joints"), ("urdf",))
        links = _links(block["links"], f"{where}.{side}.links", base, filled)
        joints = _jaw_joints(block["jaw_joints"], f"{where}.{side}.jaw_joints", links)
        _check_map(jaw.map, joints, f"{where}.{side}.jaw_joints (jaw")
        hands[side] = Hand(links, joints, str(block["urdf"]) if block.get("urdf") else None)
    return hands


def parse_spec(data, source_path: Optional[str] = None, defaults: Optional[dict] = None,
               units: Optional[dict] = None) -> HandheldSpec:
    """A device spec mapping -> validated :class:`HandheldSpec` (:class:`SpecError` names the file and key);
    ``defaults`` (:func:`load_defaults` when None) fill the keys it marks ``{missing: ...}``; ``units`` ({side:
    serial}) select each hand's unit from ``units`` (None: ``default_units``; no unit: the shared values)."""
    where = str(source_path or "spec")
    data = _keys(data, where, TOP_REQUIRED, TOP_OPTIONAL)
    if data["schema"] != SCHEMA:
        raise SpecError(f"{where}.schema: this loader reads {SCHEMA!r}, got {data['schema']!r}")
    device, profile, example = str(data["device"]), str(data["profile"]), bool(data.get("example", False))
    if example != (device == EXAMPLE_DEVICE):
        raise SpecError(f"{where}: `example: true` is the fake test device {EXAMPLE_DEVICE!r} alone")
    if source_path is not None and Path(source_path).parent.name != device:
        raise SpecError(f"{where}.device: {device!r} must be its directory's name ({Path(source_path).parent.name!r})")
    defaults = load_defaults() if defaults is None else defaults
    unit_lenses, unit_angles, selected = _units(data, where, units)
    filled = _Filled(defaults)
    base = str(data["base_link"])
    sides = data.get("sides") or {}
    if data.get("links") is None and set(sides) != set(SIDES):
        raise SpecError(f"{where}: links, shared or per side (sides.<side>.links) for both hands")
    shared_links = data.get("links") if data.get("links") is not None else sides["left"]["links"]
    links = _links(shared_links, f"{where}.links", base, filled)
    if base not in links:
        raise SpecError(f"{where}.base_link: {base!r} is not a link ({sorted(links)})")
    jaw_data = dict(data["jaw"])
    if "joints" not in jaw_data and "left" in sides:
        jaw_data["joints"] = sides["left"].get("jaw_joints")
    jaw = _jaw(jaw_data, f"{where}.jaw", links, filled)
    if set(links) != {base, jaw.joints["left"].child, jaw.joints["right"].child}:
        raise SpecError(f"{where}.links: the base link and the two jaw children, got {sorted(links)}")
    hands = _hands(sides, f"{where}.sides", base, jaw, filled) if sides else {}
    for side, hand in hands.items():
        if set(hand.links) != set(links) or {k: j.name for k, j in hand.jaw_joints.items()} != {
                k: j.name for k, j in jaw.joints.items()}:
            raise SpecError(f"{where}.sides.{side}: the same link and joint names as the other hand")
    controller = _keys(data["controller"], f"{where}.controller", ("position", "rotation", "workspace_half_extent_m"))
    dataset = _dataset(data["dataset"], f"{where}.dataset", unit_angles)
    embodiment = _embodiment(data["embodiment"], f"{where}.embodiment")
    embodiment = replace(embodiment, head_camera=_mount_head(
        embodiment.head_camera, dataset, embodiment, (data["dataset"] or {}).get("head_rotation") is not None,
        f"{where}.embodiment.head_camera"))
    spec = HandheldSpec(
        schema=SCHEMA, device=device, profile=profile, example=example, description=str(data.get("description", "")),
        base_link=base, tcp=_pose(data["tcp"], f"{where}.tcp"), links=links, jaw=jaw,
        wrist_camera=_wrist(data["wrist_camera"], f"{where}.wrist_camera", filled, unit_lenses),
        controller=Controller(position=_axis(controller["position"], f"{where}.controller.position"),
                              rotation=_axis(controller["rotation"], f"{where}.controller.rotation"),
                              workspace_half_extent_m=_vec(controller["workspace_half_extent_m"], 3,
                                                           f"{where}.controller.workspace_half_extent_m",
                                                           positive=True)),
        dataset=dataset, units=selected,
        embodiment=embodiment,
        mesh_root=str(data["mesh_root"]) if data.get("mesh_root") is not None else None,
        provenance=tuple(str(p) for p in (data.get("provenance") or ())), source_path=source_path,
        extras=dict(data.get("extras") or {}), hands=hands, defaulted=tuple(dict.fromkeys(filled.used)),
        defaults_status=str(defaults.get("status")) if filled.used else None)
    _check_geometry(spec, where)
    return spec


def _check_geometry(spec: HandheldSpec, where: str) -> None:
    "Cross-field rules: the left finger opens towards TCP +y (prismatic jaws), start poses within the workspace."
    if spec.jaw.type == "prismatic":
        to_tcp = pm.inv(spec.tcp.matrix())[:3, :3]
        for side, sign in (("left", 1.0), ("right", -1.0)):
            joint = spec.jaw.joints[side]
            column = 1 if side == "left" else 2
            dq = spec.jaw.map[-1][column] - spec.jaw.map[0][column]
            travel = pm.matmul(to_tcp, np.asarray(joint.axis) * dq)
            if sign * float(travel[1]) <= 0:
                raise SpecError(f"{where}.jaw.joints.{side}: opening moves the {side} finger along TCP "
                                f"{'+' if sign < 0 else '-'}y; the left finger opens towards TCP +y")
    half = np.asarray(spec.controller.workspace_half_extent_m)
    for side, pose in spec.embodiment.start.items():
        if (np.abs(np.asarray(pose.position)) > half).any():
            raise SpecError(f"{where}.embodiment.start.{side}: {list(pose.position)} is outside the workspace "
                            f"+-{half.tolist()} about the torso")
    if not spec.jaw.min_opening_m <= spec.embodiment.start_opening_m <= spec.jaw.stroke_m:
        raise SpecError(f"{where}.embodiment.start_opening_m: within the jaw map's "
                        f"{spec.jaw.min_opening_m}..{spec.jaw.stroke_m} m")


def spec_path(device: str, root: Optional[Path] = None) -> Path:
    return Path(root or SPEC_DIR) / device / SPEC_FILE


def list_devices(root: Optional[Path] = None, include_example: bool = False) -> list:
    "The device directories that hold a ``spec.yaml``, sorted; the fake example only when asked."
    root = Path(root or SPEC_DIR)
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir()
                  if (d / SPEC_FILE).is_file() and (include_example or d.name != EXAMPLE_DEVICE))


def load_spec(device: str, root: Optional[Path] = None, units: Optional[dict] = None) -> HandheldSpec:
    "``<root>/<device>/spec.yaml`` -> validated :class:`HandheldSpec` (``units``: :func:`parse_spec`'s)."
    path = spec_path(device, root)
    if not path.is_file():
        raise FileNotFoundError(f"no handheld device spec at {path}; present: {list_devices(root, True)}")
    return parse_spec(load_yaml(path.read_text()) or {}, source_path=str(path), units=units)


def example_spec() -> HandheldSpec:
    "The fake test device (``_example``): clearly fake values, for host tests only."
    return load_spec(EXAMPLE_DEVICE)
