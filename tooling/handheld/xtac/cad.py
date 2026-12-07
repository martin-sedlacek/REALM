"""Measure the XTac-UMI-G1 master (handheld) model: frames, collision primitives, the jaw-width curve.

    uv run --locked python -m tooling.handheld.xtac.cad --description <XTac-UMI-Description clone> \
        [--extrinsics <task>/meta/taccap_extrinsics.json] --out <dir>/xtac_cad.json [--check]

Reads ``ros/taccap_master_description/urdf/taccap_g1_master_<side>.urdf`` and its STL meshes (the
master URDF carries visuals only: no collision, no inertial), and writes per side

* the fixed frames in ``<side>_base_link``: EEF, wrist camera (+ optical), PICO tracker datum;
* per link, the axis-aligned box of its meshes in the link frame and the convex-hull volume, plus
  the box of each finger's distal ``PAD_DEPTH`` (the contact pad) -- the primitives in the spec;
* the jaw gap between the two fingers' distal pads against the finger angle, 0 to the URDF upper limit;
* with ``--extrinsics``: where the dataset's ``tracker_to_ee`` puts the recorded TCP in
  ``<side>_base_link``, next to the CAD EEF.

``--check`` compares these against ``realm/config/robots/handheld/xtac_umi_g1/spec.yaml`` (``extras.device``) and exits
non-zero on a difference above ``TOL`` (0.1 mm / 1e-6), so the spec can be re-derived after an upstream bump.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac import geometry as g

PACKAGE = "ros/taccap_master_description"
PAD_DEPTH = 0.015            # m: the distal length of a finger counted as its contact pad
ANGLES = 11                  # samples of the jaw curve, 0 .. upper limit
TOL = 1e-4
SIDES = ("left", "right")


SURFACE_STEP = 0.002         # m: surface sample spacing, so a region query sees flat faces, not only their corners


def surface_points(triangles, step=SURFACE_STEP):
    "Vertices plus a barycentric grid on every triangle, at most ``step`` apart along its longest edge."
    tri = np.asarray(triangles, dtype=np.float64)
    edges = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    out = [tri.reshape(-1, 3)]
    for n in np.unique(np.ceil(edges / step).astype(int)):
        if n < 2:
            continue
        sel = tri[np.ceil(edges / step).astype(int) == n]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        a, b = i[keep] / n, j[keep] / n
        w = np.stack([1 - a - b, a, b], axis=1)                     # (k, 3) barycentric weights
        out.append(np.einsum("kv,tvc->tkc", w, sel).reshape(-1, 3))
    return np.unique(np.concatenate(out).round(7), axis=0)


def _vertices(package, side, visuals):
    pts = []
    for visual in visuals:
        mesh = (Path(package) / "urdf" / visual["mesh"]).resolve()
        tri = g.read_stl(mesh)
        pts.append(surface_points(tri) @ visual["origin"][:3, :3].T + visual["origin"][:3, 3])
    return np.unique(np.concatenate(pts), axis=0) if pts else np.zeros((0, 3))


def _hull_volume(points):
    from scipy.spatial import ConvexHull
    return float(ConvexHull(points).volume) if len(points) >= 4 else 0.0


def _box(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return {"center": ((lo + hi) / 2).round(6).tolist(), "size": (hi - lo).round(6).tolist()}


def finger_joints(urdf):
    "``(driven, mimic)`` child-link names of the two finger joints (the mimic one names the other)."
    revolute = {c: j for c, j in urdf["joints"].items() if j["type"] == "revolute"}
    mimic = [c for c, j in revolute.items() if j["mimic"]]
    driven = [c for c in revolute if c not in mimic]
    if len(mimic) != 1 or len(driven) != 1:
        raise ValueError(f"expected one driven and one mimic finger joint, got {sorted(revolute)}")
    return driven[0], mimic[0]


def jaw_curve(urdf, finger_points, angles):
    """Gap between the fingers' distal pads at each driven-finger angle.

    ``finger_points``: ``{link: (n, 3) vertices in the link frame}`` for the two finger links. The pad
    is the part of a finger within ``PAD_DEPTH`` of its most distal point along the body +Z (measured
    closed). The gap is the separation along the body Y axis between the two pads' facing sides,
    which is the widest object the pads can close on at the fingertips.
    """
    driven, mimic = finger_joints(urdf)
    jd, jm = urdf["joints"][driven], urdf["joints"][mimic]
    multiplier, offset = jm["mimic"][1], jm["mimic"][2]
    tip = {link: pts[:, 2].max() for link, pts in finger_points.items()}
    pads = {link: pts[pts[:, 2] >= tip[link] - PAD_DEPTH] for link, pts in finger_points.items()}
    out = []
    for angle in angles:
        placed = {}
        for link, joint, q in ((driven, jd, angle), (mimic, jm, multiplier * angle + offset)):
            rot = joint["origin"][:3, :3] @ g.axis_rotation(joint["axis"], q)
            placed[link] = pads[link] @ rot.T + joint["origin"][:3, 3]
        lo_side = min(placed, key=lambda k: placed[k][:, 1].mean())
        hi_side = driven if lo_side == mimic else mimic
        gap = placed[hi_side][:, 1].min() - placed[lo_side][:, 1].max()
        out.append({"angle_rad": round(float(angle), 6), "gap_m": round(float(max(gap, 0.0)), 6),
                    "tip_z_m": round(float(max(placed[driven][:, 2].max(), placed[mimic][:, 2].max())), 6)})
    return out


def measure_side(description, side):
    package = Path(description) / PACKAGE
    urdf = g.parse_urdf(package / "urdf" / f"taccap_g1_master_{side}.urdf")
    base = f"{side}_base_link"
    frames = {}
    for link in (f"{side}_eef_link", f"{side}_camera_link", f"{side}_camera_optical_link", f"{side}_tracker_link",
                 f"{side}_follower_link"):
        pose = g.link_pose(urdf, link, base)
        frames[link.replace(f"{side}_", "")] = {"xyz": pose[:3, 3].round(9).tolist(), "R": pose[:3, :3].round(9).tolist()}
    links, finger_points = {}, {}
    driven, mimic = finger_joints(urdf)
    for name, link in urdf["links"].items():
        if not link["visuals"]:
            continue
        # the per-material visual parts together are the part (config/appearance.json splits one mesh)
        pts = _vertices(package, side, link["visuals"])
        entry = {"box": _box(pts), "hull_volume_m3": round(_hull_volume(pts), 9), "meshes": [v["mesh"] for v in link["visuals"]],
                 "urdf_collisions": link["collisions"], "urdf_inertial": link["inertial"]}
        if name in (driven, mimic):
            finger_points[name] = pts
            pad = pts[pts[:, 2] >= pts[:, 2].max() - PAD_DEPTH]
            entry["pad_box"] = _box(pad)
        links[name] = entry
    joints = {}
    for child, joint in urdf["joints"].items():
        if joint["type"] == "revolute":
            joints[joint["name"]] = {"child": child, "origin_xyz": joint["origin"][:3, 3].round(9).tolist(),
                                     "axis": joint["axis"].tolist(), "lower": joint["lower"], "upper": joint["upper"],
                                     "mimic": list(joint["mimic"]) if joint["mimic"] else None}
    upper = urdf["joints"][driven]["upper"]
    return {"urdf": f"{PACKAGE}/urdf/taccap_g1_master_{side}.urdf", "frames": frames, "links": links, "joints": joints,
            "driven_finger": driven, "mimic_finger": mimic,
            "jaw_curve": jaw_curve(urdf, finger_points, np.linspace(0.0, upper, ANGLES)), "_urdf": urdf}


def data_tcp(urdf, side, extrinsic):
    """The recorded TCP in ``<side>_base_link``: ``T_base_tracker @ T_tracker_ee`` from ``taccap_extrinsics.json``."""
    record = extrinsic[side]
    tracker = g.link_pose(urdf, f"{side}_tracker_link")
    pose = tracker @ g.transform(record["position_m"], g.quat_wxyz_to_matrix(record["quaternion_wxyz"]))
    return {"xyz": pose[:3, 3].round(9).tolist(), "R": pose[:3, :3].round(9).tolist()}


def mesh_hashes(description):
    "``{relative mesh: (sha256, expected from config/master.json)}``."
    package = Path(description) / PACKAGE
    expected = json.loads((package / "config/master.json").read_text()).get("mesh_sha256", {})
    return {rel: {"sha256": hashlib.sha256((package / "meshes" / rel).read_bytes()).hexdigest(), "expected": sha}
            for rel, sha in expected.items()}


def first_extrinsic(path):
    data = json.loads(Path(path).read_text())
    for record in data.get("episodes", []):
        if "tracker_to_ee" in record:
            return record["tracker_to_ee"]
    for profile in data.get("profiles", {}).values():
        if "tracker_to_ee" in profile:
            return profile["tracker_to_ee"]
    raise ValueError(f"{path}: no tracker_to_ee")


def check_spec(result, spec):
    "Differences between the measured values and the spec's, as ``[(path, measured, spec)]``."
    problems = []

    def near(path, measured, stated):
        if np.max(np.abs(np.asarray(measured, dtype=float) - np.asarray(stated, dtype=float))) > TOL:
            problems.append((path, measured, stated))

    for side in SIDES:
        m = result["sides"][side]
        s = spec["hands"][side]
        near(f"{side}.tcp_cad.xyz", m["frames"]["eef_link"]["xyz"], s["tcp_cad"]["xyz"]["value"])
        near(f"{side}.camera.xyz", m["frames"]["camera_link"]["xyz"], s["wrist_camera"]["mount_in_body"]["xyz"]["value"])
        near(f"{side}.tracker.xyz", m["frames"]["tracker_link"]["xyz"], s["tracker_in_body"]["xyz"]["value"])
        if "data_tcp" in m:
            near(f"{side}.tcp_data.xyz", m["data_tcp"]["xyz"], s["tcp_data"]["xyz"]["value"])
            near(f"{side}.tcp_data.R", m["data_tcp"]["R"], s["tcp_data"]["R_body_tcp"]["value"])
        for prim in s["collision"]["primitives"]:
            link = m["links"][prim["link"]]
            box = link["pad_box"] if prim.get("part") == "pad" else link["box"]
            near(f"{side}.collision.{prim['name']}.center", box["center"], prim["center"]["value"])
            near(f"{side}.collision.{prim['name']}.size", box["size"], prim["size"]["value"])
    curve = spec["jaw"]["width_curve_cad"]["value"]
    near("jaw.width_curve_cad", [p["gap_m"] for p in result["sides"]["right"]["jaw_curve"]], [p[1] for p in curve])
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--description", required=True, help="XTac-UMI-Description clone")
    parser.add_argument("--extrinsics", help="a TacVerse task's meta/taccap_extrinsics.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", action="store_true", help="compare with the committed device spec")
    args = parser.parse_args(argv)

    result = {"package": PACKAGE, "pad_depth_m": PAD_DEPTH, "meshes": mesh_hashes(args.description), "sides": {}}
    extrinsic = first_extrinsic(args.extrinsics) if args.extrinsics else None
    for side in SIDES:
        m = measure_side(args.description, side)
        urdf = m.pop("_urdf")
        if extrinsic:
            m["data_tcp"] = data_tcp(urdf, side, extrinsic)
            cad = np.array(m["frames"]["eef_link"]["xyz"])
            m["data_tcp_minus_cad_eef_mm"] = ((np.array(m["data_tcp"]["xyz"]) - cad) * 1e3).round(3).tolist()
        result["sides"][side] = m
    bad = [k for k, v in result["meshes"].items() if v["sha256"] != v["expected"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    problems = []
    if args.check:
        from tooling.handheld.xtac.spec import load_spec
        problems = check_spec(result, load_spec())
    print("XTAC_CAD " + json.dumps({"mesh_hash_mismatches": bad, "spec_differences": problems}, default=str))
    return 1 if bad or problems else 0


if __name__ == "__main__":
    sys.exit(main())
