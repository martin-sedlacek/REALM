"""Read and check the XTac-UMI-G1 device spec (``realm/config/robots/handheld/xtac_umi_g1/spec.yaml``).

    uv run --locked python -m tooling.handheld.xtac.spec [--spec PATH]

The file is the framework's ``realm.handheld/1`` spec; its ``extras.device`` block keeps every value with its
source (schema ``realm.handheld_device`` v1, documented in the file's header), which these tools read
(:func:`load_spec`). :func:`problems` returns every way ``extras.device`` breaks its schema: a number without a source, a quantity without a value or a missing marker without a reason, an
unknown ``status``, a rotation that is not one, and the frame identities the numbers must satisfy
(mirrored-v1 between the hands, tracker x tracker_to_tcp = tcp_data, camera-in-TCP = inv(TCP) x
camera-in-body, the jaw curve against the stroke); :func:`framework_problems` every place where the
framework blocks the loader reads disagree with those sourced values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tooling.handheld.xtac import geometry as g

SPEC = Path(__file__).resolve().parents[3] / "realm/config/robots/handheld/xtac_umi_g1/spec.yaml"
STATUSES = {"measured", "derived", "assumed", "reference"}
TOP_LEVEL = ("schema", "schema_version", "device", "sides", "sources", "mesh", "state_layout", "world_frame",
             "axis_convention", "jaw", "motion_envelope", "start_pose", "realm_frames", "wrist_camera_optics", "hands")
TOL = 1e-6


def load_framework_spec(path=SPEC):
    "The whole ``spec.yaml`` (the realm.handheld/1 blocks and ``extras``)."
    import yaml
    return yaml.safe_load(Path(path).read_text())


def load_spec(path=SPEC):
    "The sourced device values, ``extras.device`` of ``spec.yaml``."
    return load_framework_spec(path)["extras"]["device"]


def _unsourced(node, path, sourced, out):
    "Numeric leaves not inside a mapping that carries ``source`` or ``missing``."
    if isinstance(node, dict):
        here = sourced or "source" in node or "missing" in node
        if "value" in node and "source" not in node:
            out.append(f"{path}: has a value but no source")
        if "missing" in node and not (isinstance(node["missing"], str) and node["missing"].strip()):
            out.append(f"{path}: missing marker without a reason")
        if "status" in node and node["status"] not in STATUSES:
            out.append(f"{path}: unknown status {node['status']!r}")
        for key, value in node.items():
            _unsourced(value, f"{path}.{key}", here, out)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            _unsourced(value, f"{path}[{i}]", sourced, out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool) and not sourced:
        out.append(f"{path}: number {node} without a source")


def _rotation(m, path, out):
    m = np.asarray(m, dtype=np.float64)
    if m.shape != (3, 3) or np.abs(m @ m.T - np.eye(3)).max() > TOL or abs(np.linalg.det(m) - 1) > TOL:
        out.append(f"{path}: not a rotation matrix")
    return m


def _near(a, b, path, out, tol=TOL):
    if np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).max() > tol:
        out.append(f"{path}: {np.round(np.asarray(a, dtype=float), 7).tolist()} != {np.round(np.asarray(b, dtype=float), 7).tolist()}")


def problems(spec):
    out = []
    for key in TOP_LEVEL:
        if key not in spec:
            out.append(f"top level: no {key!r}")
    if out:
        return out
    if spec["schema"] != "realm.handheld_device" or spec["schema_version"] != 1:
        out.append("schema: expected realm.handheld_device version 1")
    _unsourced({k: v for k, v in spec.items() if k not in ("schema_version", "sources")}, "spec", False, out)

    conv = spec["axis_convention"]["R_body_tcp"]
    r_right = _rotation(conv["right"]["value"], "axis_convention.R_body_tcp.right", out)
    r_left = _rotation(conv["left"]["value"], "axis_convention.R_body_tcp.left", out)
    _near(r_left, r_right @ g.rot_x(np.pi), "mirrored-v1: left = right x Rx(180)", out)
    _near(r_right, g.rot_y(-np.pi / 2), "R_body_tcp.right = Ry(-90 deg) (the SDK relabel)", out)

    for side in spec["sides"]:
        hand = spec["hands"][side]
        links = {link["name"]: link for link in hand["links"]}
        for name, link in links.items():
            if link["parent"] != hand["body_link"] and link["parent"] not in links:
                out.append(f"{side}.links.{name}: parent {link['parent']} is not in the tree")
        for which in ("tcp_cad", "tcp_data"):
            _near(hand[which]["R_body_tcp"]["value"], conv[side]["value"], f"{side}.{which}.R_body_tcp vs axis_convention", out)
        _near(hand["tcp_cad"]["xyz"]["value"], links[f"{side}_eef_link"]["xyz"], f"{side}.tcp_cad vs the eef link", out)
        # tracker (URDF) x tracker_to_tcp (dataset) = tcp_data
        tracker = g.transform(hand["tracker_in_body"]["xyz"]["value"], g.rpy_matrix(hand["tracker_in_body"]["rpy"]["value"]))
        t2t = hand["tracker_to_tcp_data"]
        tcp = tracker @ g.transform(t2t["xyz"]["value"], g.quat_wxyz_to_matrix(t2t["quat_wxyz"]["value"]))
        _near(tcp[:3, 3], hand["tcp_data"]["xyz"]["value"], f"{side}: tracker x tracker_to_tcp_data position vs tcp_data", out)
        _near(tcp[:3, :3], hand["tcp_data"]["R_body_tcp"]["value"], f"{side}: tracker x tracker_to_tcp_data rotation vs tcp_data", out)
        tracker_link = links[f"{side}_tracker_link"]
        _near(tracker_link["xyz"], hand["tracker_in_body"]["xyz"]["value"], f"{side}: tracker link vs tracker_in_body", out)
        # the wrist camera, in the body and in both TCPs
        cam = hand["wrist_camera"]
        r_opt = _rotation(cam["mount_in_body"]["R_body_optical"]["value"], f"{side}.wrist_camera.R_body_optical", out)
        cam_link = links[f"{side}_camera_link"]
        optical = links[f"{side}_camera_optical_link"]
        _near(cam["mount_in_body"]["xyz"]["value"], cam_link["xyz"], f"{side}: camera mount vs camera link", out)
        _near(r_opt, g.rpy_matrix(cam_link["rpy"]) @ g.rpy_matrix(optical["rpy"]), f"{side}: R_body_optical vs the URDF chain", out)
        body_cam = g.transform(cam["mount_in_body"]["xyz"]["value"], r_opt)
        for which in ("tcp_cad", "tcp_data"):
            t = g.transform(hand[which]["xyz"]["value"], np.asarray(hand[which]["R_body_tcp"]["value"], dtype=float))
            rel = np.linalg.inv(t) @ body_cam
            stated = cam[f"mount_in_{which}"]
            _near(rel[:3, 3], stated["xyz"]["value"], f"{side}: camera in {which} position", out)
            _near(rel[:3, :3], stated["R_tcp_optical"]["value"], f"{side}: camera in {which} rotation", out)
        for prim in hand["collision"]["primitives"]:
            if prim["link"] != hand["body_link"] and prim["link"] not in links:
                out.append(f"{side}.collision.{prim['name']}: link {prim['link']} is not in the tree")
            if min(prim["size"]["value"]) <= 0:
                out.append(f"{side}.collision.{prim['name']}: non-positive size")

    realm = spec["realm_frames"]
    t_xyz = np.asarray(realm["T_in_body"]["xyz"]["value"], dtype=np.float64)
    r_bt = _rotation(realm["T_in_body"]["R_body_T"]["value"], "realm_frames.R_body_T", out)
    for side in spec["sides"]:
        hand = spec["hands"][side]
        links = {link["name"]: link for link in hand["links"]}
        pads = [p for p in hand["collision"]["primitives"] if p.get("part") == "pad"]
        mid = np.mean([np.asarray(links[p["link"]]["xyz"]) + p["center"]["value"] for p in pads], axis=0)
        _near(mid, t_xyz, f"{side}: realm T vs the pad midpoint", out, tol=1e-5)
        stated = realm["dataset_tcp_in_T"][side]
        _near(r_bt.T @ np.asarray(hand["tcp_data"]["R_body_tcp"]["value"], dtype=float), stated["R_T_tcp"]["value"],
              f"{side}: dataset tcp rotation in T", out)
        _near(r_bt.T @ (np.asarray(hand["tcp_data"]["xyz"]["value"]) - t_xyz), stated["xyz"]["value"],
              f"{side}: dataset tcp offset in T", out, tol=1e-5)

    jaw = spec["jaw"]
    curve = np.asarray(jaw["width_curve_cad"]["value"], dtype=np.float64)
    lo, hi = jaw["finger_joints"]["range"]["value"]
    if np.any(np.diff(curve[:, 0]) <= 0) or np.any(np.diff(curve[:, 1]) < 0):
        out.append("jaw.width_curve_cad: angle or gap not increasing")
    _near([curve[0, 0], curve[-1, 0]], [lo, hi], "jaw.width_curve_cad: spans the finger range", out, tol=1e-5)
    _near(curve[-1, 1], jaw["stroke_at_pads"]["value"], "jaw.stroke_at_pads vs the curve's end", out)
    return out


def _quat_matrix(q_xyzw):
    x, y, z, w = q_xyzw
    return g.quat_wxyz_to_matrix([w, x, y, z])


def framework_problems(full, tol=1e-6):
    """Where the realm.handheld/1 blocks of ``spec.yaml`` disagree with ``extras.device`` (the sourced values)."""
    dev, out = full["extras"]["device"], []
    realm = dev["realm_frames"]
    _near(full["tcp"]["position"], realm["T_in_body"]["xyz"]["value"], "tcp vs realm_frames.T_in_body", out, tol)
    _near(_quat_matrix(full["tcp"]["quat_xyzw"]), realm["T_in_body"]["R_body_T"]["value"], "tcp rotation", out, tol)
    for side in dev["sides"]:
        hand, mine = dev["hands"][side], full["sides"][side]
        stated = full["dataset"]["sides"][side]
        _near(stated["tcp_rotation"], realm["dataset_tcp_in_T"][side]["R_T_tcp"]["value"], f"dataset.sides.{side}.tcp_rotation", out, tol)
        _near(stated["tcp_offset"], realm["dataset_tcp_in_T"][side]["xyz"]["value"], f"dataset.sides.{side}.tcp_offset", out, tol)
        links = {link["name"]: link for link in hand["links"]}
        for which, device_link in (("left", f"{side}_left_link"), ("right", f"{side}_right_link")):
            joint = mine["jaw_joints"][which]
            _near(joint["origin"]["position"], links[device_link]["xyz"], f"sides.{side}.jaw_joints.{which}.origin", out, tol)
            _near(joint["limit"], links[device_link]["limits"], f"sides.{side}.jaw_joints.{which}.limit", out, tol)
        prims = {p["name"]: p for p in hand["collision"]["primitives"]}
        for link, name in (("base_link", "body"), ("left_finger", "pad_left"), ("right_finger", "pad_right")):
            boxes = [c for c in mine["links"][link]["collision"] if c["kind"] == "box"]
            if not any(np.allclose(b["size"], prims[name]["size"]["value"]) and
                       np.allclose(b["pose"]["position"], prims[name]["center"]["value"]) for b in boxes):
                out.append(f"sides.{side}.links.{link}: no collision box equal to extras primitive {name}")
        for link in mine["links"].values():
            for shape in link["collision"] + link.get("visual", []):
                if shape["kind"] == "mesh" and not shape.get("size"):
                    out.append(f"sides.{side}: mesh {shape['mesh']} without a size")
    mount = full["wrist_camera"]["mount"]
    cam = dev["hands"]["right"]["wrist_camera"]["mount_in_body"]
    _near(mount["position"], cam["xyz"]["value"], "wrist_camera.mount position", out, tol)
    _near(_quat_matrix(mount["quat_xyzw"]), cam["R_body_optical"]["value"], "wrist_camera.mount rotation", out, 1e-8)
    lens, ref = full["wrist_camera"]["lens"], dev["wrist_camera_optics"]["intrinsics"]["reference_640x480"]["value"]
    _near([lens[k] for k in ("fx", "fy", "cx", "cy")] + list(lens["k"]),
          [ref[k] for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4")], "wrist_camera.lens vs the SDK reference", out, tol)
    _near(full["wrist_camera"]["size"], dev["wrist_camera_optics"]["resolution"]["value"], "wrist_camera.size", out, tol)
    curve = np.asarray(dev["jaw"]["width_curve_cad"]["value"], dtype=float)
    jaw_map = np.asarray(full["jaw"]["map"], dtype=float)
    _near(jaw_map, np.column_stack([curve[:, 1], -curve[:, 0], curve[:, 0]]), "jaw.map vs jaw.width_curve_cad", out, tol)
    if full["jaw"].get("map_status") != "derived":
        out.append("jaw.map_status: the CAD curve is derived")
    angle = full["dataset"]["opening_angle"]
    _near(angle["scale"], dev["jaw"]["finger_joints"]["range"]["value"][1], "dataset.opening_angle.scale", out, tol)
    if angle.get("status") != "assumed":
        out.append("dataset.opening_angle.status: the linear map is assumed")
    if full["dataset"].get("rotation") != "rot6d" or not full["dataset"].get("head"):
        out.append("dataset: TacVerse's wire is rot6d with the head pose (29 values)")
    env = dev["motion_envelope"]
    ctrl = full["controller"]
    for key, block, what in (("lin_speed", "position", "max_speed"), ("lin_acc", "position", "max_accel"),
                             ("ang_speed", "rotation", "max_speed"), ("ang_acc", "rotation", "max_accel")):
        if ctrl[block][what] <= max(env[key]["value"]["max"]):
            out.append(f"controller.{block}.{what} {ctrl[block][what]} is not above the recorded maximum {env[key]['value']['max']}")
    for key in ("force_limit_n",):
        if not isinstance(full["jaw"][key], dict) or "missing" not in full["jaw"][key]:
            out.append(f"jaw.{key}: no source gives it, so it stays missing")
    return out


def opening_to_finger(spec, opening):
    "``gripper.pos`` -> driven finger angle under the spec's (assumed linear) map."
    lo, hi = spec["jaw"]["finger_joints"]["range"]["value"]
    return lo + np.clip(np.asarray(opening, dtype=np.float64), 0.0, 1.0) * (hi - lo)


def opening_to_width(spec, opening):
    "``gripper.pos`` -> CAD pad gap (m): the linear opening map, then the CAD width curve."
    curve = np.asarray(spec["jaw"]["width_curve_cad"]["value"], dtype=np.float64)
    return np.interp(opening_to_finger(spec, opening), curve[:, 0], curve[:, 1])


def width_to_opening(spec, width):
    "Pad gap (m) -> ``gripper.pos``: the inverse of :func:`opening_to_width` (the CAD curve, then the linear map)."
    curve = np.asarray(spec["jaw"]["width_curve_cad"]["value"], dtype=np.float64)
    lo, hi = spec["jaw"]["finger_joints"]["range"]["value"]
    angle = np.interp(np.asarray(width, dtype=np.float64), curve[:, 1], curve[:, 0])
    return (angle - lo) / (hi - lo)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", default=str(SPEC))
    args = parser.parse_args(argv)
    full = load_framework_spec(args.spec)
    found = problems(full["extras"]["device"]) + framework_problems(full)
    print("XTAC_SPEC " + json.dumps({"problems": found}))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
