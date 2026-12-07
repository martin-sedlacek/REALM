"""The realm.handheld/1 additions the device lanes need, on spec shapes built like theirs from the fake example:
XTac (per-side dataset TCP, per-side models and URDFs, values marked missing, a CAD jaw curve with an assumed
opening-angle map, the 6D head-view wire) and Daimon (rotary mimic fingers with a per-unit angle zero, per-unit
lens K over a fallback with zero distortion by default, one gravity world per hand anchored at its start, jump
filtering, sign-flipped quaternions). Host only; the values are the lanes' where they matter, the rest fake."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.io import load_yaml
from realm.config.knobs import BimanualKnobs
from realm.robots.handheld import frames as F
from realm.robots.handheld import meshes, spec as S
from realm.robots.handheld.robot import HandheldRobot
from tooling.handheld import trajectory as T

EXAMPLE = load_yaml(S.spec_path(S.EXAMPLE_DEVICE).read_text())
DEFAULTS = S.load_defaults()
MISSING = {"missing": "not in the sources (test)"}
#: XTac's CAD jaw curve: [finger angle rad, pad gap m] (device.yaml jaw.width_curve_cad, 11 rows).
XTAC_CURVE = [[0.0, 0.0], [0.050475, 0.015406], [0.10095, 0.029671], [0.151425, 0.043758], [0.2019, 0.057834],
              [0.252375, 0.071865], [0.30285, 0.085814], [0.353324, 0.099647], [0.403799, 0.113327],
              [0.454274, 0.126821], [0.504749, 0.140092]]
XTAC_TCP = {"right": ([[0, 0, -1], [0, 1, 0], [1, 0, 0]], [0.007573, 0.005575, 0.003059]),
            "left": ([[0, 0, 1], [0, -1, 0], [1, 0, 0]], [0.007573, -0.004444, 0.001928])}
#: Daimon's CAD width table: [q, min_gap m] (dm_dataclaw.yaml jaw.width_table), q = 0 open.
DAIMON_TABLE = [[0.0, 0.03478], [0.048222, 0.03279], [0.096443, 0.02926], [0.144665, 0.02492], [0.192887, 0.02055],
                [0.241108, 0.01617], [0.28933, 0.01179], [0.337551, 0.00742], [0.385773, 0.00118]]


def _revolute_fingers(data, limit):
    for side, sign in (("left", -1.0), ("right", 1.0)):
        joint = data["jaw"]["joints"][side]
        joint["axis"], joint["limit"] = [1.0, 0.0, 0.0], ([-limit, 0.0] if sign < 0 else [0.0, limit])
    data["jaw"]["type"] = "revolute"


def xtac_like():
    "Per-side dataset TCP and models, missing masses / force / latency, the CAD curve, gripper.pos as an angle, 6D."
    data = copy.deepcopy(EXAMPLE)
    data.update(device="xtac_umi_g1", profile="UMI_xtac_g1", example=False, mesh_root="${REALM_XTAC_DESCRIPTION}")
    _revolute_fingers(data, 0.5047492196767601)
    data["jaw"]["map"] = [[gap, -q, q] for q, gap in XTAC_CURVE]
    data["jaw"].update(map_status="derived", map_note="CAD pad gap vs finger angle (cad.py)", force_limit_n=MISSING)
    links = data.pop("links")
    for name in links:
        links[name].update(mass_kg=MISSING, com=MISSING, inertia=MISSING)
    data["sides"] = {}
    for side in S.SIDES:
        hand = copy.deepcopy(links)
        if side == "left":   # the left master is its own CAD model: a narrower shell
            hand["base_link"]["collision"][0]["size"] = [0.08, 0.12, 0.10]
        data["sides"][side] = dict(links=hand, jaw_joints=copy.deepcopy(data["jaw"]["joints"]),
                                   urdf=f"ros/taccap_master_description/urdf/taccap_g1_master_{side}.urdf")
    del data["jaw"]["joints"]
    data["wrist_camera"]["stream"]["latency_s"] = MISSING
    dataset = data["dataset"]
    for key in ("tcp_rotation", "tcp_offset", "mirror", "quat_order"):
        dataset.pop(key)
    dataset.update(rotation="rot6d", head=True, sides={s: dict(tcp_rotation=r, tcp_offset=o) for s, (r, o) in
                                                        XTAC_TCP.items()},
                   opening_angle=dict(finger="right", offset=0.0, scale=0.5047492196767601, status="assumed",
                                      note="gripper.pos -> finger angle, endpoints only"))
    return data


def daimon_like():
    "Rotary mimic fingers (q = 0 open), q = 0.38 + 0.8 a per unit, per-unit K, zero distortion, worlds per hand."
    data = copy.deepcopy(EXAMPLE)
    data.update(device="dm_dataclaw", profile="UMI_dm_dataclaw", example=False, mesh_root="${REALM_DAIMON_VENDOR_ROOT}")
    _revolute_fingers(data, 0.385773)
    data["jaw"]["map"] = [[gap, -q, q] for q, gap in reversed(DAIMON_TABLE)]
    data["jaw"]["force_limit_n"] = MISSING
    data["embodiment"]["start_opening_m"] = 0.03
    lens = data["wrist_camera"]["lens"]
    lens.update(fx=1000.0, fy=1000.0, cx=960.0, cy=540.0, k=MISSING, max_fov_deg=150.0)
    data["wrist_camera"].update(size=[1920, 1080], sides={})
    data["units"] = {"DAG911262R000153": dict(lens=dict(fx=824.352, fy=824.011, cx=983.17, cy=576.67),
                                              opening_angle=dict(offset=0.41), calibration_date="2025-06-28"),
                     "DAG911262R00197E": dict(note="placeholder K only")}
    data["default_units"] = {"left": "DAG911262R000153", "right": None}
    dataset = data["dataset"]
    for key in ("world_rotation", "world_origin", "mirror"):
        dataset.pop(key)
    dataset.update(world_anchor="hand_start", anchor=dict(offset=[0.04, 0.04, -0.06], heading_axis="z",
                                                          heading_world_axis="y"),
                   opening_angle=dict(finger="right", offset=0.38, scale=0.8, status="uncertain"))
    return data


def _parse(data, **kwargs):
    return S.parse_spec(data, source_path=str(Path("/specs") / data["device"] / S.SPEC_FILE), defaults=DEFAULTS,
                        **kwargs)


def _robot(spec):
    robot = HandheldRobot(knobs=BimanualKnobs(), device=spec.device)
    robot.__dict__.update(spec=spec, spec_digest="0" * 64)   # a spec built here has no file
    return robot


def _same_action(wire, actions, state, atol=1e-5):
    """Canonical rows equal the state: chain values exactly, the jaw as an opening (the state's gripper column is the
    finger joint's fraction, an action's the opening's: the same where the jaw map is linear)."""
    actions = np.atleast_2d(actions)
    openings = wire.state_openings(state)
    for k, side in enumerate(wire.robot.sides):
        np.testing.assert_allclose(actions[:, 7 * k:7 * k + 6], np.tile(state[7 * k:7 * k + 6], (len(actions), 1)),
                                   atol=atol)
        np.testing.assert_allclose(wire.jaw.from_fraction(actions[:, 7 * k + 6]), openings[side], atol=atol)


# --- the schema -----------------------------------------------------------------------------------------------------

def test_the_fake_example_still_loads_unchanged():
    spec = S.example_spec()
    assert not spec.defaulted and not spec.hands and not spec.units and spec.dataset.rotation == "quat"
    assert spec.dataset.tcp_for("left") == spec.dataset.tcp_for("right") == (spec.dataset.tcp_rotation,
                                                                             spec.dataset.tcp_offset)


def test_missing_values_take_the_maintainer_defaults_and_say_so():
    spec = _parse(xtac_like())
    assert spec.defaults_status == DEFAULTS["status"]
    assert spec.links_of("right")["base_link"].mass_kg == DEFAULTS["link_mass_kg"]["base"]
    assert spec.links_of("right")["left_finger"].mass_kg == DEFAULTS["link_mass_kg"]["finger"]
    assert spec.jaw.force_limit_n == DEFAULTS["jaw_force_limit_n"]
    assert spec.wrist_camera["left"].stream["latency"] == DEFAULTS["stream_latency_s"]
    assert any("force_limit_n" in d for d in spec.defaulted) and any("latency_s" in d for d in spec.defaulted)
    # com / inertia from the collision boxes: the box's centre, a physical inertia
    base = spec.links_of("right")["base_link"]
    np.testing.assert_allclose(base.com, [0.0, 0.0, 0.05])
    m, (a, b, h) = base.mass_kg, (0.10, 0.12, 0.10)
    np.testing.assert_allclose(base.inertia[:3], [m * (b * b + h * h) / 12, m * (a * a + h * h) / 12,
                                                  m * (a * a + b * b) / 12])
    robot = _robot(spec)
    assert robot.provenance["defaulted"] and robot.provenance["defaults_status"] == "proposed"


def test_a_missing_value_without_a_default_is_refused():
    with pytest.raises(S.SpecError, match="has no link_mass_kg"):
        S.parse_spec(xtac_like(), source_path="/specs/xtac_umi_g1/spec.yaml", defaults={"status": "proposed"})


def test_each_hand_has_its_own_model_and_dataset_tcp():
    spec = _parse(xtac_like())
    assert spec.urdf_of("left").endswith("master_left.urdf") and spec.urdf_of("right").endswith("master_right.urdf")
    assert spec.links_of("left")["base_link"].collision[0].size == (0.08, 0.12, 0.10)
    assert spec.links_of("right")["base_link"].collision[0].size == (0.10, 0.12, 0.10)
    for side, (rows, offset) in XTAC_TCP.items():
        assert spec.dataset.tcp_for(side) == (tuple(map(tuple, map(lambda r: map(float, r), rows))),
                                             tuple(offset))
    # mirrored-v1 is a rotation: the left dataset TCP is the right's turned 180 degrees about its x
    right, left = (np.asarray(spec.dataset.tcp_for(s)[0]) for s in ("right", "left"))
    np.testing.assert_allclose(left, right @ np.diag([1.0, -1.0, -1.0]), atol=1e-12)


def test_hands_must_share_link_and_joint_names():
    data = xtac_like()
    data["sides"]["left"]["links"]["thumb"] = data["sides"]["left"]["links"].pop("left_finger")
    data["sides"]["left"]["jaw_joints"]["left"]["child"] = "thumb"
    with pytest.raises(S.SpecError, match="same link and joint names"):
        _parse(data)


def test_units_select_each_hands_calibration_over_the_fallback():
    spec = _parse(daimon_like())
    assert spec.units == {"left": "DAG911262R000153"}
    left, right = spec.wrist_camera["left"].lens, spec.wrist_camera["right"].lens
    assert (left.fx, left.cx) == (824.352, 983.17) and (right.fx, right.cx) == (1000.0, 960.0)   # fallback K
    assert left.k == right.k == (0.0, 0.0, 0.0, 0.0)                     # zero distortion: equidistant
    assert spec.dataset.opening_angle["left"].offset == 0.41 and spec.dataset.opening_angle["right"].offset == 0.38
    chosen = _parse(daimon_like(), units={"left": None, "right": "DAG911262R000153"})
    assert chosen.wrist_camera["left"].lens.fx == 1000.0 and chosen.wrist_camera["right"].lens.fx == 824.352
    with pytest.raises(S.SpecError, match="not in units"):
        _parse(daimon_like(), units={"left": "DAG000"})


@pytest.mark.parametrize("edit, message", [
    (lambda d: d["dataset"].pop("quat_order") and d["dataset"].update(rotation="quat"), "states its order"),
    (lambda d: d["dataset"]["opening_angle"].update(finger="thumb"), "finger"),
    (lambda d: d["dataset"].update(opening_scale=2.0), "not both"),
    (lambda d: d["jaw"].update(map_status="guessed"), "map_status"),
    (lambda d: d["dataset"]["sides"]["left"].pop("tcp_offset"), "together"),
    (lambda d: d["units"]["DAG911262R000153"].update(colour="red") if "units" in d else d.update(units={"x": {"f": 1}}),
     "unknown keys"),
], ids=["quat_order", "angle_finger", "angle_and_scale", "map_status", "half_tcp", "unit_key"])
def test_the_new_keys_refuse_bad_values(edit, message):
    data = xtac_like()
    data["dataset"]["quat_order"] = "xyzw"
    edit(data)
    with pytest.raises(S.SpecError, match=message):
        _parse(data)


# --- frames and the wire --------------------------------------------------------------------------------------------

def test_an_opening_angle_maps_through_the_jaw_curve_and_back():
    spec = _parse(daimon_like())
    frames = F.DatasetFrames(spec.dataset, "right", spec.embodiment.start["right"].matrix(), spec.jaw.map)
    # Daimon: q = 0.38 + 0.8 a; a = 0 -> q = 0.38 (near pad contact, a 1.5 mm gap), a = -0.475 -> q = 0 (open)
    assert frames.opening_from_dataset(-0.475) == pytest.approx(0.03478)
    assert frames.opening_from_dataset(0.0) == pytest.approx(np.interp(0.38, *np.asarray(DAIMON_TABLE).T))
    gaps = np.linspace(0.002, 0.034, 9)
    np.testing.assert_allclose(frames.opening_from_dataset(frames.opening_to_dataset(gaps)), gaps, atol=1e-12)
    xtac = _parse(xtac_like())
    pos = F.DatasetFrames(xtac.dataset, "left", jaw_map=xtac.jaw.map)
    assert pos.opening_from_dataset(1.0) == pytest.approx(0.140092)         # gripper.pos 1 = full open
    assert pos.opening_from_dataset(0.5) == pytest.approx(np.interp(0.25237, *np.asarray(XTAC_CURVE).T), abs=1e-5)


def test_a_hand_start_world_is_gravity_aligned_at_the_hands_start():
    spec = _parse(daimon_like())
    for side in S.SIDES:
        start = spec.embodiment.start[side].matrix()
        frames = F.DatasetFrames(spec.dataset, side, start, spec.jaw.map)
        np.testing.assert_allclose(frames.world[:3, 2], [0, 0, 1])                         # +z up
        dataset_tcp = start @ frames.tcp
        heading = dataset_tcp[:3, 2] * [1, 1, 0]
        np.testing.assert_allclose(frames.world[:3, 1], heading / np.linalg.norm(heading), atol=1e-12)   # +y heading
        np.testing.assert_allclose(frames.world[:3, 3], dataset_tcp[:3, 3] + dataset_tcp[:3, :3] @ [0.04, 0.04, -0.06])
        assert np.linalg.det(frames.world[:3, :3]) == pytest.approx(1.0)
    left, right = (F.DatasetFrames(spec.dataset, s, spec.embodiment.start[s].matrix(), spec.jaw.map) for s in S.SIDES)
    assert not np.allclose(left.world, right.world)                                         # one world per hand


def test_rot6d_wire_round_trips_and_quaternion_signs_do_not_matter():
    rng = np.random.default_rng(3)
    for _ in range(50):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        pose[:3, 3] = rng.normal(size=3)
        wire = F.wire_pose(pose, rotation="rot6d")
        assert wire.shape == (9,)
        np.testing.assert_allclose(wire[3:6], pose[:3, 0]) and np.testing.assert_allclose(wire[6:9], pose[:3, 1])
        noisy = wire.astype(np.float32).astype(float)                                       # a float32 wire
        np.testing.assert_allclose(F.pose_from_wire(noisy, rotation="rot6d"), pose, atol=1e-6)
        quat = F.wire_pose(pose, "xyzw")
        flipped = np.r_[quat[:3], -quat[3:]]
        np.testing.assert_allclose(F.pose_from_wire(flipped, "xyzw"), pose, atol=1e-12)


def test_the_head_view_wire_has_tacverses_29_values_and_round_trips():
    from realm.inference.handheld_client import HandheldWire

    robot = _robot(_parse(xtac_like()))
    wire = HandheldWire(robot)
    state = robot.start_canonical()
    obs = wire.observation(state)
    assert obs["observation/state"].shape == (29,) and obs["observation/quat_order"] == "rot6d"
    assert obs["observation/left/tcp_pose"].shape == (9,) and obs["observation/head_pose"].shape == (9,)
    rows = np.tile(obs["observation/state"].astype(float), (3, 1))
    _same_action(wire, wire.actions(rows, state), state)
    # the per-side dataset TCPs: the right hand's wire x axis is its REALM TCP's approach (+z)
    realm = F.joints_tcp(state[7:13])
    tcp = F.pose_from_wire(obs["observation/right/tcp_pose"], rotation="rot6d")
    np.testing.assert_allclose(tcp[:3, 0], realm[:3, 2], atol=1e-6)


def test_per_hand_worlds_round_trip_through_the_client():
    from realm.inference.handheld_client import HandheldWire

    robot = _robot(_parse(daimon_like()))
    wire = HandheldWire(robot)
    state = robot.start_canonical()
    obs = wire.observation(state)
    np.testing.assert_allclose(obs["observation/left/tcp_pose"][:3] - obs["observation/right/tcp_pose"][:3],
                               0.0, atol=1e-6)   # each hand at its own world's start: the same anchor offset
    _same_action(wire, wire.actions(obs["observation/state"][None].astype(float), state), state)


# --- replay helpers -------------------------------------------------------------------------------------------------

def test_the_jump_filter_drops_tracking_spikes_and_keeps_motion():
    t = np.arange(0, 2.0, 1 / 30)
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, 0, 3] = 0.3 * t                                  # 0.3 m/s: motion
    poses[20, 0, 3] += 1.43                                   # a 43 m/s spike, one frame
    poses[40:43, 1, 3] += 0.5                                 # a three-frame jump and back
    fixed, kept = T.jump_filter(t, poses)
    assert not kept[20] and not kept[40:43].any() and kept.sum() == len(t) - 4
    np.testing.assert_allclose(fixed[:, 0, 3], 0.3 * t, atol=1e-12)
    np.testing.assert_allclose(fixed[:, 1, 3], 0.0, atol=1e-12)


def _placement_replay(spec, shared):
    t = np.arange(0, 1.0, 1 / 30)
    out = {"t": t}
    for k, side in enumerate(S.SIDES):
        poses = np.tile(np.eye(4), (len(t), 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("y", 120, degrees=True).as_matrix()   # forward and down
        poses[:, 0, 3] = 0.2 + 0.05 * t
        poses[:, 1, 3] = (0.15 if side == "left" else -0.15) if shared else 0.0
        poses[:, 2, 3] = -0.6 - 0.1 * t
        if not shared:   # its own world: turned 90 degrees and offset
            poses = np.einsum("ij,njk->nik", np.c_[np.r_[Rotation.from_euler("z", 90 + 10 * k, degrees=True)
                                                       .as_matrix(), np.zeros((1, 3))], [1.0, 2.0, 0.5, 1.0]], poses)
        out[f"{side}_T_in_world"] = poses
        out[f"{side}_finger_angle"] = np.full(len(t), 0.2)
    return out


def test_one_shared_world_puts_the_lowest_tcp_on_the_table():
    robot = _robot(_parse(xtac_like()))
    replay = _placement_replay(robot.spec, shared=True)
    actions, kept, targets = T.placement_actions(robot, replay, "shared")
    top = robot.table_z_in_torso()
    assert min(targets[s][:, 2, 3].min() for s in S.SIDES) == pytest.approx(top)
    np.testing.assert_allclose(targets["left"][:, :3, 3] - targets["right"][:, :3, 3],
                               replay["left_T_in_world"][:, :3, 3] - replay["right_T_in_world"][:, :3, 3])
    assert all(k.all() for k in kept.values())
    opening = np.interp(0.2, *np.asarray(XTAC_CURVE).T)
    np.testing.assert_allclose(robot.jaw.from_fraction(actions[:, 6]), opening + robot.spec.jaw.squeeze_offset_m)
    for k, side in enumerate(S.SIDES):
        np.testing.assert_allclose(F.joints_tcp(actions[5, 7 * k:7 * k + 6]), targets[side][5], atol=1e-9)


def test_per_hand_worlds_are_each_dropped_onto_the_table_at_their_start():
    robot = _robot(_parse(daimon_like()))
    replay = _placement_replay(robot.spec, shared=False)
    _, _, targets = T.placement_actions(robot, replay, "per_hand")
    for side in S.SIDES:
        placed, start = targets[side], robot.start_pose(side)
        assert placed[:, 2, 3].min() == pytest.approx(robot.table_z_in_torso())
        np.testing.assert_allclose(placed[0, :2, 3], start[:2, 3], atol=1e-9)
        heading = lambda p: math.atan2(p[1, 2], p[0, 2])   # noqa: E731
        assert heading(placed[0]) == pytest.approx(heading(start))
        np.testing.assert_allclose(placed[:, 2, 3] - placed[0, 2, 3], -0.1 * replay["t"], atol=1e-9)   # gravity kept


# --- meshes ---------------------------------------------------------------------------------------------------------

def test_stl_and_obj_meshes_read_the_same_triangle(tmp_path):
    import struct

    triangle = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.02, 0.0]])
    binary = tmp_path / "t.stl"
    binary.write_bytes(b"\0" * 80 + struct.pack("<I", 1) + struct.pack("<12fH", 0, 0, 1, *triangle.ravel(), 0))
    ascii_ = tmp_path / "a.stl"
    ascii_.write_text("solid t\nfacet normal 0 0 1\nouter loop\n" + "".join(f"vertex {x} {y} {z}\n" for x, y, z in
                                                                            triangle) + "endloop\nendfacet\nendsolid\n")
    obj = tmp_path / "t.obj"
    obj.write_text("v 0 0 0\nv 0.01 0 0\nv 0 0.02 0\nv 0 0 0.03\nf 1 2 3\nf 1/1 3/1 4/1 2/1\n")
    for path in (binary, ascii_):
        vertices, faces = meshes.read_mesh(path)
        np.testing.assert_allclose(vertices, triangle, atol=1e-7) and np.testing.assert_array_equal(faces, [[0, 1, 2]])
    vertices, faces = meshes.read_mesh(obj)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 3, 1]]                  # a quad fanned into two triangles
    np.testing.assert_allclose(meshes.bounds(vertices)[1], [0.01, 0.02, 0.03])
    with pytest.raises(ValueError, match="USD"):
        meshes.read_mesh(tmp_path / "t.dae")


# --- REALM-chosen head cameras ---------------------------------------------------------------------------------------

HEAD_CHOICE = dict(source="realm_choice", size=[640, 480], hfov_deg=90.0, note="test")


def test_a_realm_choice_head_camera_sits_at_the_dataset_head():
    "XTac: no calibrated head camera; REALM's pinhole at the dataset head, looking along the head's gaze (+x)."
    data = xtac_like()
    data["dataset"]["head_rotation"] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]   # head +x gaze, +y left, +z up
    data["embodiment"].pop("head_camera")
    data["embodiment"]["head_camera"] = dict(HEAD_CHOICE, mount="dataset_head")
    spec = _parse(data)
    head = spec.embodiment.head_camera
    assert head.status == "realm_choice" and head.fx == head.fy == pytest.approx(320.0) and head.cx == 320.0
    pose = head.pose.matrix()
    np.testing.assert_allclose(pose[:3, 2], [1, 0, 0], atol=1e-12)          # optical axis along the head gaze
    np.testing.assert_allclose(pose[:3, 1], [0, 0, -1], atol=1e-12)         # image down = head down
    robot = _robot(spec)
    assert "head_left" in robot.camera_specs()
    assert robot.provenance["head_camera"]["status"] == "realm_choice"
    from realm.inference.handheld_client import HandheldWire

    obs = HandheldWire(robot).observation(robot.start_canonical())
    np.testing.assert_allclose(F.pose_from_wire(obs["observation/head_pose"], rotation="rot6d"), np.eye(4), atol=1e-6)


@pytest.mark.parametrize("mount", ["torso", "table"])
def test_a_realm_choice_head_camera_may_take_an_explicit_pose(mount):
    "Daimon: no head pose in the data; REALM's camera 0.35 m above the table, looking forward and 45 degrees down."
    data = daimon_like()
    forward = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])                 # OpenCV axes looking along torso +x
    quat = list(Rotation.from_matrix(forward @ Rotation.from_euler("x", -45, degrees=True).as_matrix()).as_quat())
    height = 0.35 if mount == "table" else 0.0                               # the torso is 0.35 m above the table
    data["embodiment"]["head_camera"] = dict(HEAD_CHOICE, mount=mount, pose=dict(position=[0.0, 0.0, height],
                                                                                 quat_xyzw=quat))
    data["embodiment"].update(torso_position=[0.0, 0.0, 1.15], table_height_m=0.80)
    spec = _parse(data)
    pose = spec.embodiment.head_camera.pose.matrix()
    assert pose[2, 3] == pytest.approx(0.0)                                  # both: 0.35 m above the 0.80 m table
    assert pose[:3, 2] @ [0, 0, -1] == pytest.approx(math.sin(math.radians(45)))   # looking 45 degrees down
    assert pose[:3, 2] @ [1, 0, 0] == pytest.approx(math.cos(math.radians(45)))


def test_a_realm_choice_head_camera_states_where_it_is():
    data = daimon_like()
    data["embodiment"]["head_camera"] = dict(HEAD_CHOICE, mount="torso")
    with pytest.raises(S.SpecError, match="states its pose"):
        _parse(data)
    data["embodiment"]["head_camera"] = dict(HEAD_CHOICE, mount="dataset_head")
    with pytest.raises(S.SpecError, match="fixed dataset world"):
        _parse(data)                                                          # Daimon: worlds per hand
    data = xtac_like()
    data["embodiment"]["head_camera"] = dict(HEAD_CHOICE, mount="dataset_head")
    with pytest.raises(S.SpecError, match="head_rotation"):
        _parse(data)
