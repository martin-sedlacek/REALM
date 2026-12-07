"""DM-DataClaw device spec (realm.handheld/1): it loads, every number is cited, the CAD tables agree with the
schema blocks, the camera and jaw are consistent; no vendor bytes or local paths in the tree."""

from __future__ import annotations

import numpy as np
import pytest

from realm.robots.handheld import spec as S
from tooling.handheld.daimon import kinematics

RAW = kinematics.load_spec()
SPEC = S.load_spec("dm_dataclaw")
SCHEMA_BLOCKS = ("tcp", "links", "jaw", "wrist_camera", "controller", "dataset", "units", "embodiment")


def _numbers(node, path=()):
    "Yield the key path of every number (bools excluded) under a node."
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield path
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _numbers(v, path + (str(k),))
    elif isinstance(node, list):
        for v in node:
            yield from _numbers(v, path)


def test_the_spec_loads_with_its_units_and_missing_values():
    assert SPEC.profile == "UMI_dm_dataclaw" and SPEC.jaw.type == "revolute"
    assert SPEC.units == {"left": "DAG911262R00207E", "right": "DAG911262R00197E"}
    assert SPEC.wrist_camera["left"].lens.fx == 832.105                     # a calibrated unit's own K
    assert SPEC.wrist_camera["right"].lens.fx == RAW["wrist_camera"]["lens"]["fx"]   # placeholder unit: fallback
    assert SPEC.wrist_camera["left"].lens.k == (0.0, 0.0, 0.0, 0.0)
    missing = " ".join(SPEC.defaulted)
    assert "force_limit_n" in missing and "latency_s" in missing and "lens.k" in missing
    assert SPEC.dataset.world_anchor == "hand_start" and SPEC.dataset.anchor.heading_axis == "z"
    assert SPEC.dataset.opening_angle["left"].offset == 0.35 and SPEC.dataset.opening_angle["right"].offset == 0.38
    assert {a.status for a in SPEC.dataset.opening_angle.values()} == {"uncertain"}
    head = SPEC.embodiment.head_camera            # no head data: a REALM-chosen camera on the table
    assert head.source == "realm_choice" and head.mount == "table" and "no head data" in head.note
    other = S.load_spec("dm_dataclaw", units={"left": None, "right": "DAG911262R000153"})
    assert other.wrist_camera["right"].lens.fx == 824.352 and other.dataset.opening_angle["right"].offset == 0.41


def test_every_number_is_cited():
    citations = RAW["extras"]["citations"]
    sources = set(RAW["extras"]["sources"])
    uncited = []
    for block in SCHEMA_BLOCKS:
        for path in _numbers(RAW[block], (block,)):
            if not any(".".join(path[:n]) in citations for n in range(1, len(path) + 1)):
                uncited.append(".".join(path))
    assert uncited == []
    for key, cited in citations.items():
        names = {part.split("(")[0].strip() for part in cited.split(";")}
        assert names <= sources | {"see each entry"}, (key, names - sources)


def test_no_local_paths_no_vendor_bytes_and_one_spec_file():
    text = kinematics.SPEC_PATH.read_text(encoding="utf-8")
    assert "/mnt/" not in text and "/home/" not in text and "sedlam" not in text.lower()
    assert SPEC.mesh_root == "${REALM_DAIMON_VENDOR_ROOT}"
    assert sorted(p.name for p in kinematics.SPEC_PATH.parent.iterdir()) == ["spec.yaml"]
    for link in SPEC.links.values():
        for shape in link.collision:
            assert shape.kind != "mesh" or (shape.size is not None and not shape.mesh.startswith("/"))


def test_the_jaw_map_is_the_cad_tcp_gap_column():
    cols, table = kinematics.gap_table(RAW)
    q, gap = table[:, cols.index("q")], table[:, cols.index("tcp_gap")]
    rows = np.asarray(SPEC.jaw.map)
    np.testing.assert_allclose(rows[::-1, 0], gap)
    np.testing.assert_allclose(rows[::-1, 1], q)
    np.testing.assert_allclose(rows[:, 1], rows[:, 2])
    assert np.all(np.diff(q) > 0)
    for name in ("min_gap", "tcp_gap", "tip_gap"):
        assert np.all(np.diff(table[:, cols.index(name)]) < 0)
    assert np.all(table[:, cols.index("min_gap")] <= table[:, cols.index("tcp_gap")] + 1e-9)
    # the working map: a = 0 near contact, the most open recorded angle extrapolates past the CAD's open
    assert kinematics.jaw_width(RAW, 0.2) == 0.0
    assert kinematics.jaw_width(RAW, RAW["extras"]["data"]["recorded_angle"]["min_max"][0]) > gap[0]


#: The pad meshes' bounding-box centres in their own CAD frames (Link7 left, Link6 right; analysis cad).
PAD_CENTRE = {"left": [-0.01, 0.01273, 0.00044], "right": [-0.01, -0.01273, 0.00044]}


def _pad(q, side):
    "The pad's centre in base_link at finger value q (as a 4x4 translation)."
    child = RAW["jaw"]["joints"][side]["child"]
    pose = kinematics.link_poses(RAW, q=q)[child] @ kinematics.pose_matrix(RAW["links"][child]["collision"][1]["pose"])
    return pose @ kinematics.transform(PAD_CENTRE[side], np.eye(3))


def test_fingers_mirror_and_close_with_q():
    for q in (0.0, 0.2, 0.385773):
        left, right = _pad(q, "left")[:3, 3], _pad(q, "right")[:3, 3]
        assert left[1] > 0 > right[1]                             # REALM's left finger at +y
        np.testing.assert_allclose(left * [1, -1, 1], right, atol=1e-9)
    assert _pad(0.385773, "left")[1, 3] < _pad(0.0, "left")[1, 3]  # +q closes


def test_camera_mount_and_projection():
    pose = kinematics.camera_optical_pose(RAW)
    r = pose[:3, :3]
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-6) and np.linalg.det(r) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(r, kinematics.optical_from_camera_link(RAW)[:3, :3], atol=1e-5)
    assert r[2, 2] > 0.95 and r[0, 1] < -0.95 and pose[0, 3] > 0.05
    inv = np.linalg.inv(pose)
    lens = kinematics.lens_of(RAW)
    for side, sign in (("left", 1), ("right", -1)):
        pc = inv[:3, :3] @ _pad(0.385773, side)[:3, 3] + inv[:3, 3]
        u, v = kinematics.project_equidistant(pc, lens["fx"], lens["fy"], lens["cx"], lens["cy"])[0]
        assert v > lens["cy"] and np.sign(u - lens["cx"]) == sign   # the +y (left) finger on the image right


def test_equidistant_projection_and_fov():
    for theta in (0.1, 0.8, 1.4):
        p = np.array([np.sin(theta), 0.0, np.cos(theta)])
        u, v = kinematics.project_equidistant(p, 800.0, 800.0, 960.0, 540.0)[0]
        assert u - 960.0 == pytest.approx(800.0 * theta) and v == pytest.approx(540.0)
    fov = kinematics.fisheye_fov_deg(830.0, 1920, 1080)
    assert fov["horizontal"] == pytest.approx(np.degrees(1920 / 830.0))
    assert fov["diagonal"] > RAW["wrist_camera"]["lens"]["max_fov_deg"]
    with pytest.raises(NotImplementedError):
        kinematics.fisheye_fov_deg(830.0, 1920, 1080, dist=(0.1, 0, 0, 0))


def test_the_realm_head_camera_sees_both_start_hands():
    head = SPEC.embodiment.head_camera
    pose = head.pose.matrix()                                   # in the torso frame after mounting on the table
    table_z = SPEC.embodiment.table_height_m - SPEC.embodiment.torso_position[2]
    assert pose[2, 3] == pytest.approx(table_z + 0.35)
    assert np.degrees(np.arcsin(-pose[2, 2])) == pytest.approx(45.0)   # optical axis 45 deg below horizontal
    inv = np.linalg.inv(pose)
    for side in ("left", "right"):
        p = inv[:3, :3] @ np.asarray(SPEC.embodiment.start[side].position) + inv[:3, 3]
        u, v = head.fx * p[0] / p[2] + head.cx, head.fy * p[1] / p[2] + head.cy
        assert p[2] > 0 and 0 < u < head.size[0] and 0 < v < head.size[1]
        assert np.sign(u - head.cx) == (-1 if side == "left" else 1)   # the left hand (torso +y) on the image left


def test_controller_limits_sit_above_the_recorded_envelope():
    env = RAW["extras"]["data"]["envelope_p999_smoothed"]
    worst = {k: max(env[s][k] for s in env) for k in env["left"]}
    assert SPEC.controller.position.max_speed > worst["speed"]
    assert SPEC.controller.position.max_accel > worst["accel"]
    assert SPEC.controller.rotation.max_speed > worst["angular_speed"]
    assert SPEC.controller.rotation.max_accel > worst["angular_accel"]


def test_rpy_matches_urdf_convention():
    assert np.allclose(kinematics.rpy_matrix([0.0, 0.0, np.pi / 2]) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    r = kinematics.rpy_matrix([np.pi / 2, 0.0, np.pi / 2])
    assert np.allclose(r, kinematics.rpy_matrix([0, 0, np.pi / 2]) @ kinematics.rpy_matrix([np.pi / 2, 0, 0]))


def test_stl_reader_binary_and_ascii(tmp_path):
    import struct

    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    binary = b"\0" * 80 + struct.pack("<I", 1) + np.zeros(3, "<f4").tobytes() + tri.tobytes() + b"\0\0"
    (tmp_path / "b.stl").write_bytes(binary)
    ascii_ = "solid t\nfacet normal 0 0 1\nouter loop\n" + "".join(f"vertex {a} {b} {c}\n" for a, b, c in tri) + \
        "endloop\nendfacet\nendsolid t\n"
    (tmp_path / "a.stl").write_text(ascii_)
    for name in ("a.stl", "b.stl"):
        assert np.allclose(kinematics.read_stl(tmp_path / name), tri)
