"""DM-DataClaw / DM-TacClaw kinematics on the realm.handheld/1 spec: jaw, vendor CAD reading, fisheye projection.

The spec is ``realm/config/robots/handheld/dm_dataclaw/spec.yaml``, the single source (read here as the raw YAML
mapping; the framework's ``realm.robots.handheld.spec.load_spec`` validates it). Everything here except
`VendorModel` runs without the vendor files. `VendorModel` reads the TacClaw-Infinity URDF and STL meshes from a
configurable checkout (no LICENSE upstream: internal use only, never committed); it is how the spec's CAD numbers
were measured and how they are re-checked (``python -m tooling.handheld.daimon.analysis cad``).

Link names are the spec's: ``base_link`` (CAD base_link + camera module), ``left_finger`` (CAD Link5 + pad Link7,
at +y) and ``right_finger`` (CAD Link4 + pad Link6, at -y); the CAD names are in ``extras.cad.vendor``.
"""

from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
SPEC_PATH = REPO / "realm" / "config" / "robots" / "handheld" / "dm_dataclaw" / "spec.yaml"
VENDOR_ENV = "REALM_DAIMON_VENDOR_ROOT"
SIDES = ("left", "right")


def load_spec(path=SPEC_PATH) -> dict:
    "The spec as its raw YAML mapping (``extras`` included)."
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# --- rotations -------------------------------------------------------------------------------------------

def rpy_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def axis_angle_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def matrix_to_quat_xyzw(m: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(m).as_quat()


def pose_matrix(pose: Optional[dict]) -> np.ndarray:
    "A spec pose ``{position, quat_xyzw}`` (None: identity) -> 4x4."
    from scipy.spatial.transform import Rotation

    out = np.eye(4)
    if pose:
        out[:3, :3] = Rotation.from_quat(pose.get("quat_xyzw", (0, 0, 0, 1))).as_matrix()
        out[:3, 3] = pose.get("position", (0, 0, 0))
    return out


def transform(xyz, rot) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = np.asarray(xyz, dtype=float)
    return t


# --- the spec's kinematic tree -----------------------------------------------------------------------------

def opening_angle(spec: dict, unit: Optional[str] = None) -> tuple:
    "(offset, scale) of q = offset + scale a, the unit's own offset / scale over the shared values."
    shared = spec["dataset"]["opening_angle"]
    own = ((spec.get("units") or {}).get(unit) or {}).get("opening_angle") or {}
    return float(own.get("offset", shared["offset"])), float(own.get("scale", shared["scale"]))


def data_angle_to_q(spec: dict, data_angle, unit: Optional[str] = None):
    """Recorded gripper_left/right a (rad) -> the finger joint q (rad; 0 open, 0.385773 pad contact)."""
    offset, scale = opening_angle(spec, unit)
    return offset + scale * np.asarray(data_angle, dtype=float)


def link_poses(spec: dict, data_angle=None, q=None, unit: Optional[str] = None) -> Dict[str, np.ndarray]:
    """4x4 pose of each spec link in base_link, at a recorded opening angle or a finger joint value q (mimic)."""
    if q is None:
        q = float(data_angle_to_q(spec, 0.0 if data_angle is None else data_angle, unit))
    poses = {spec["base_link"]: np.eye(4)}
    for side in SIDES:
        joint = spec["jaw"]["joints"][side]
        motion = np.eye(4)
        motion[:3, :3] = axis_angle_matrix(joint["axis"], q)
        poses[joint["child"]] = pose_matrix(joint["origin"]) @ motion
    return poses


def gap_table(spec: dict) -> tuple:
    "(columns, rows array) of extras.cad.gap_table: q and the pad separations min_gap, tcp_gap, tip_gap."
    table = spec["extras"]["cad"]["gap_table"]
    return table["columns"], np.asarray(table["rows"], dtype=float)


def jaw_width(spec: dict, data_angle, which: str = "tcp_gap", unit: Optional[str] = None):
    """Pad separation (m) at a recorded opening angle, from the CAD gap table (``tcp_gap`` is ``jaw.map``).

    Angles past the table's ends are extrapolated linearly from its end segments (the recorded range exceeds the
    CAD range), never below zero."""
    cols, table = gap_table(spec)
    q = np.asarray(data_angle_to_q(spec, data_angle, unit), dtype=float)
    x, y = table[:, cols.index("q")], table[:, cols.index(which)]
    order = np.argsort(x)
    x, y = x[order], y[order]
    out = np.interp(q, x, y)
    out = np.where(q < x[0], y[0] + (q - x[0]) * (y[1] - y[0]) / (x[1] - x[0]), out)
    out = np.where(q > x[-1], y[-1] + (q - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]), out)
    return np.maximum(out, 0.0)


# --- the wrist camera ------------------------------------------------------------------------------------

def camera_optical_pose(spec: dict) -> np.ndarray:
    """4x4 pose of the camera's OpenCV optical frame (x right, y down, z forward) in base_link."""
    return pose_matrix(spec["wrist_camera"]["mount"])


def optical_from_camera_link(spec: dict) -> np.ndarray:
    "The optical frame built from the CAD camera link (Link3) and extras.cad.optical_axes_in_camera_link."
    cad = spec["extras"]["cad"]
    mount = pose_matrix(spec["wrist_camera"]["mount"])
    link = rpy_matrix(cad["camera_link_rpy"])
    cols = []
    for axis in ("x", "y", "z"):
        name = cad["optical_axes_in_camera_link"][axis]
        cols.append((-1.0 if name.startswith("-") else 1.0) * link[:, "xyz".index(name[-1])])
    out = mount.copy()
    out[:3, :3] = np.column_stack(cols)
    return out


def project_equidistant(points_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                        dist: Sequence[float] = (0.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """OpenCV fisheye (Kannala-Brandt, k1..k4) projection of optical-frame points -> (N, 2) pixels."""
    p = np.atleast_2d(np.asarray(points_cam, dtype=float))
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    r = np.hypot(x, y)
    theta = np.arctan2(r, z)
    k1, k2, k3, k4 = (float(v) for v in dist)
    t2 = theta * theta
    theta_d = theta * (1.0 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
    scale = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 0.0)
    return np.column_stack([fx * x * scale + cx, fy * y * scale + cy])


def fisheye_fov_deg(fx: float, width: int, height: int, dist=(0.0, 0.0, 0.0, 0.0)) -> Dict[str, float]:
    """Horizontal / vertical / diagonal FOV of an equidistant camera with centred principal point (theta = r/f,
    exact when the distortion is zero)."""
    if any(abs(float(d)) > 0 for d in dist):
        raise NotImplementedError("FOV with non-zero k1..k4 needs a numeric inverse; none is published")
    half = {"horizontal": width / 2.0, "vertical": height / 2.0, "diagonal": float(np.hypot(width, height)) / 2.0}
    return {k: float(np.degrees(2.0 * v / fx)) for k, v in half.items()}


def lens_of(spec: dict, unit: Optional[str] = None) -> dict:
    "The wrist lens {fx, fy, cx, cy, k} of a unit (its K over the fallback), k zero when the spec marks it missing."
    lens = dict(spec["wrist_camera"]["lens"])
    lens.update(((spec.get("units") or {}).get(unit) or {}).get("lens") or {})
    if isinstance(lens.get("k"), dict):
        lens["k"] = [0.0, 0.0, 0.0, 0.0]
    return lens


# --- the vendor CAD ---------------------------------------------------------------------------------------

def read_stl(path) -> np.ndarray:
    """Vertices (3 per facet) of a binary or ASCII STL, in metres as exported."""
    data = Path(path).read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:512]:
        rows = [line.split()[1:4] for line in data.decode("ascii", "replace").splitlines()
                if line.strip().startswith("vertex")]
        return np.asarray(rows, dtype=float)
    count = struct.unpack("<I", data[80:84])[0]
    facets = np.frombuffer(data[84:84 + 50 * count],
                           dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return facets["v"].reshape(-1, 3).astype(float)


def mesh_shapes(spec: dict) -> Dict[str, list]:
    "{link: [(mesh path under mesh_root, 4x4 shape pose in the link, declared size)]} of the collision meshes."
    return {link: [(s["mesh"], pose_matrix(s.get("pose")), s.get("size")) for s in entry["collision"]
                   if s["kind"] == "mesh"] for link, entry in spec["links"].items()}


class VendorModel:
    """The TacClaw-Infinity PD04-EG URDF and meshes at a configurable path (`REALM_DAIMON_VENDOR_ROOT`)."""

    def __init__(self, spec: dict, root=None):
        root = root or os.environ.get(VENDOR_ENV)
        if not root:
            raise FileNotFoundError(f"set {VENDOR_ENV} to a TacClaw-Infinity checkout (or pass --vendor-root)")
        self.spec, self.root = spec, Path(root)
        cad = spec["extras"]["cad"]
        self.urdf_path = self.root / cad["package"] / cad["urdf"]
        self.tree = ET.parse(self.urdf_path).getroot()
        self._meshes = {}

    def joints(self) -> Dict[str, dict]:
        out = {}
        for j in self.tree.findall("joint"):
            o, a = j.find("origin"), j.find("axis")
            out[j.get("name")] = {
                "type": j.get("type"), "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                "xyz": [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()],
                "rpy": [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()],
                "axis": [float(v) for v in a.get("xyz").split()] if a is not None else None}
        return out

    def inertial(self, link: str) -> tuple:
        "(mass, com, 3x3 inertia about the com) of a URDF link (the exporter writes them with rpy 0)."
        node = next(n for n in self.tree.findall("link") if n.get("name") == link).find("inertial")
        mass = float(node.find("mass").get("value"))
        com = np.array([float(v) for v in node.find("origin").get("xyz").split()])
        i = {k: float(v) for k, v in node.find("inertia").attrib.items()}
        tensor = np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]],
                           [i["ixz"], i["iyz"], i["izz"]]])
        return mass, com, tensor

    def merged_inertial(self, parts) -> tuple:
        "(mass, com, inertia) of URDF links rigidly joined: parts = [(link, 4x4 pose of that link in the merged one)]."
        items = []
        for link, pose in parts:
            m, c, t = self.inertial(link)
            r = pose[:3, :3]
            items.append((m, r @ c + pose[:3, 3], r @ t @ r.T))
        mass = sum(m for m, _, _ in items)
        com = sum(m * c for m, c, _ in items) / mass
        tensor = np.zeros((3, 3))
        for m, c, t in items:
            d = c - com
            tensor += t + m * (float(d @ d) * np.eye(3) - np.outer(d, d))
        return mass, com, tensor

    def mesh(self, relative: str) -> np.ndarray:
        if relative not in self._meshes:
            self._meshes[relative] = read_stl(self.root / relative)
        return self._meshes[relative]

    def spec_mismatches(self, tol: float = 1e-6) -> list:
        """Spec values that differ from the vendor URDF: finger joint origins, pad and camera poses, the camera
        mount (empty when they agree)."""
        urdf, cad, out = self.joints(), self.spec["extras"]["cad"], []
        vendor = cad["vendor"]
        for side in SIDES:
            joint = self.spec["jaw"]["joints"][side]
            u = urdf[vendor[f"{side}_joint"]]
            if np.max(np.abs(np.subtract(joint["origin"]["position"], u["xyz"]))) > tol:
                out.append(f"jaw.joints.{side}.origin: spec {joint['origin']['position']} vendor {u['xyz']}")
            pad = urdf[vendor[f"{side}_pad"]]
            shape = next(s for s in self.spec["links"][joint["child"]]["collision"]
                         if Path(s["mesh"]).stem == vendor[f"{side}_pad"])
            if np.max(np.abs(np.subtract(shape["pose"]["position"], pad["xyz"]))) > tol:
                out.append(f"links.{joint['child']} pad pose: spec {shape['pose']['position']} vendor {pad['xyz']}")
        camera = urdf[vendor["camera"]]
        mount = self.spec["wrist_camera"]["mount"]["position"]
        if np.max(np.abs(np.subtract(mount, camera["xyz"]))) > tol:
            out.append(f"wrist_camera.mount: spec {mount} vendor {camera['xyz']}")
        if np.max(np.abs(np.subtract(cad["camera_link_rpy"], camera["rpy"]))) > tol:
            out.append(f"extras.cad.camera_link_rpy: spec {cad['camera_link_rpy']} vendor {camera['rpy']}")
        if np.max(np.abs(optical_from_camera_link(self.spec)[:3, :3] - camera_optical_pose(self.spec)[:3, :3])) > 1e-5:
            out.append("wrist_camera.mount: rotation differs from the CAD camera link's optical axes")
        return out

    def link_points(self, data_angle=None, q=None, stride: int = 1, unit=None) -> Dict[str, np.ndarray]:
        "{mesh stem (CAD link name): vertices in base_link} at a recorded angle or finger value q."
        poses = link_poses(self.spec, data_angle=data_angle, q=q, unit=unit)
        out = {}
        for link, shapes in mesh_shapes(self.spec).items():
            for relative, shape_pose, _ in shapes:
                pose = poses[link] @ shape_pose
                v = self.mesh(relative)[::stride]
                out[Path(relative).stem] = v @ pose[:3, :3].T + pose[:3, 3]
        return out

    def pads(self, q: float) -> tuple:
        "(left pad, right pad) vertices in base_link at finger value q."
        pts = self.link_points(q=q)
        vendor = self.spec["extras"]["cad"]["vendor"]
        return pts[vendor["left_pad"]], pts[vendor["right_pad"]]

    def pad_gaps(self, q: float, band: float = 0.002) -> Dict[str, float]:
        """At finger value q (m): the closest pad points, the inner faces in the TCP plane (within ``band`` of the
        spec's TCP z) and at the distal pad end."""
        from scipy.spatial import cKDTree

        left, right = self.pads(q)
        d, _ = cKDTree(left).query(right)
        z_tcp = float(self.spec["tcp"]["position"][2])
        zs = {"tcp_gap": z_tcp, "tip_gap": min(left[:, 2].max(), right[:, 2].max()) - 0.0015}
        out = {"min_gap": float(d.min())}
        for name, z in zs.items():
            lo, hi = right[np.abs(right[:, 2] - z) < band], left[np.abs(left[:, 2] - z) < band]
            out[name] = float(hi[:, 1].min() - lo[:, 1].max())   # the left pad at +y, the right pad at -y
        return out

    def grasp_point(self, q: float, tol: float = 0.0015) -> np.ndarray:
        """Centroid of the pad points within `tol` of the closest approach at finger value q (base_link, m)."""
        from scipy.spatial import cKDTree

        a, b = self.pads(q)
        da, _ = cKDTree(b).query(a)
        db, _ = cKDTree(a).query(b)
        near = np.vstack([a[da < da.min() + tol], b[db < db.min() + tol]])
        return near.mean(axis=0)

    def mesh_sizes(self) -> Dict[str, list]:
        "{mesh path: full extents 2 max |v| of its vertices about the mesh origin} (the spec's mesh `size`)."
        out = {}
        for shapes in mesh_shapes(self.spec).values():
            for relative, _, _ in shapes:
                v = self.mesh(relative)
                out[relative] = (2 * np.maximum(np.abs(v.min(axis=0)), np.abs(v.max(axis=0)))).round(4).tolist()
        return out
