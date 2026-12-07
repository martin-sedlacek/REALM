"""DM-DataClaw host tools: state layout, placeholder mask, frame and envelope analysis on synthetic sessions."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from tooling.handheld.daimon import analysis, kinematics, layout

SPEC = kinematics.load_spec()


def make_session(root, robot_type="dual_ugripper", episodes=2, frames=60, seed=0, shared=False):
    """A tiny LeRobot v3 session: straight-line hand motion at 0.3 m/s, gravity from a known IMU mount."""
    rng = np.random.default_rng(seed)
    names = list(layout.CARD_STATE_NAMES)
    hands = {"dual_ugripper": ["left", "right"], "ugripper_left": ["left"], "ugripper_right": ["right"]}[robot_type]
    lay = layout.StateLayout.from_names(names)
    r_bi = Rotation.from_euler("xyz", [90, 0, 90], degrees=True)  # IMU axes != base_link axes
    rows = []
    for e in range(episodes):
        world = Rotation.from_rotvec(rng.normal(size=3) * (0.0 if shared else 0.3))  # per-episode world tilt
        up_w = world.apply([0, 0, 1.0])
        for f in range(frames):
            s = np.full(114, layout.PLACEHOLDER)
            for k, side in enumerate(hands):
                p = np.array([0.01 * f / layout.FPS * 30, 0.1 * k, 0.0])
                r = Rotation.from_euler("xyz", [40 * np.sin(f / 40), 10 * k + 30 * np.sin(f / 31), 25 * np.cos(f / 23)],
                                        degrees=True)
                r_next = Rotation.from_euler("xyz", [40 * np.sin((f + 1) / 40), 10 * k + 30 * np.sin((f + 1) / 31),
                                                     25 * np.cos((f + 1) / 23)], degrees=True)
                w_body = (r.inv() * r_next).as_rotvec() * layout.FPS
                s[lay.pose[side][:3]] = p
                s[lay.pose[side][3:]] = r.as_quat()
                s[lay.gripper[side]] = -0.3 + 0.3 * f / frames
                acc_i = (r_bi.inv() * r.inv()).apply(9.80665 * up_w)  # static: specific force = +g up
                gyro = r_bi.inv().apply(w_body) if f < frames - 1 else np.zeros(3)
                s[lay.imu[side]] = np.r_[acc_i, gyro]
            rows.append({"observation.state": s.tolist(), "action": np.full(111, layout.PLACEHOLDER).tolist(),
                         "episode_index": e, "frame_index": f, "timestamp": f / layout.FPS})
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta").mkdir()
    frame = pd.DataFrame(rows)
    action_names = [n for n in names if not n.startswith(("left_Acc", "left_Gyro", "right_Acc", "right_Gyro", "left_eye",
                                                           "right_eye", "third"))][:111]
    # copy the pose/gripper columns into the action columns of the same name, as the release does
    acts = []
    for s in frame["observation.state"]:
        a = np.full(111, layout.PLACEHOLDER)
        for i, n in enumerate(action_names):
            a[i] = s[names.index(n)]
        acts.append(a.tolist())
    frame["action"] = acts
    frame.to_parquet(root / "data" / "chunk-000" / "file-000.parquet")
    info = {"robot_type": robot_type, "fps": 30, "features": {
        "observation.state": {"names": names}, "action": {"names": action_names},
        "observation.images.left_cam_left": {"intrinsics": {"1920x1080": {"fx": 830.0, "fy": 830.0, "ppx": 960.0, "ppy": 540.0}}},
        "observation.images.right_cam_right": {"intrinsics": {"1920x1080": {"fx": 1000.0, "fy": 1000.0, "ppx": 960.0, "ppy": 540.0}}}}}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    meta = {f"episode_{e:06d}": {"left_device_id": "DEVL", "right_device_id": "DEVR", "exist_pose": True, "calibration": {
        "left_calibration_info": {"calibration_status": "calibrated", "calibration_date": "2026-03-18"},
        "right_calibration_info": {"calibration_status": "uncalibrated", "calibration_date": "2025-01-09"}}}
        for e in range(episodes)}
    (root / "episodes_metadata.json").write_text(json.dumps(meta))
    return root


def test_card_names_resolve_to_the_documented_0_based_columns():
    lay = layout.StateLayout.from_names(layout.CARD_STATE_NAMES)
    assert len(layout.CARD_STATE_NAMES) == layout.STATE_DIM
    assert lay.card_mismatches() == []
    assert lay.pose["left"] == list(range(0, 7)) and lay.pose["right"] == list(range(7, 14))
    assert (lay.gripper["left"], lay.gripper["right"]) == (64, 65)
    assert lay.imu["left"] == list(range(102, 108)) and lay.imu["right"] == list(range(108, 114))
    # the spec's data block states the same 0-based layout
    d = SPEC["extras"]["data"]["layout_0based"]
    assert d["left_pose"] == [0, 7] and d["right_pose"] == [7, 14]
    assert (d["gripper_left"], d["gripper_right"]) == (64, 65)
    assert d["left_imu"] == [102, 108] and d["right_imu"] == [108, 114]


def test_a_reordered_release_is_caught():
    names = list(layout.CARD_STATE_NAMES)
    names[64], names[65] = names[65], names[64]
    assert any("gripper" in m for m in layout.StateLayout.from_names(names).card_mismatches())
    with pytest.raises(ValueError):
        layout.StateLayout.from_names(names[:-1])


def test_placeholder_mask():
    v = np.array([0.0, 9930.0, 9929.9, np.nan, -1.0])
    assert layout.valid_mask(v).tolist() == [True, False, True, False, True]


def test_session_checks_on_a_dual_fixture(tmp_path):
    session = layout.load_session(make_session(tmp_path / "pair"))
    assert session.hands == ["left", "right"]
    out = analysis.check_layout(session)
    assert out["names_equal_card"] and out["robot_type_matches_hands"]
    assert out["partially_valid_columns"] == [] and out["non_finite_values"] == 0
    assert out["quaternion"]["left"]["norm_max"] == pytest.approx(1.0)
    assert max(out["action_minus_state_max_abs"].values()) == 0.0
    assert out["dt"]["max"] == pytest.approx(1 / 30)
    cal = analysis.calibration_summary(session)
    assert set(cal) == {"left", "right"} and "left:DEVL:calibrated:2026-03-18" in cal["left"]
    intr = analysis.camera_intrinsics(session)
    assert intr["right_cam_right"]["placeholder"] and not intr["left_cam_left"]["placeholder"]


def test_single_hand_fixture_has_one_hand(tmp_path):
    session = layout.load_session(make_session(tmp_path / "one", robot_type="ugripper_right"))
    assert session.hands == ["right"]
    assert analysis.check_layout(session)["robot_type_matches_hands"]


def test_gravity_fit_recovers_imu_mount_and_per_episode_up(tmp_path):
    session = layout.load_session(make_session(tmp_path / "pair", episodes=3))
    g = analysis.fit_gravity(session, "left", static_rate=2.0)
    assert g["residual_deg"]["max"] < 0.5
    expect = Rotation.from_euler("xyz", [90, 0, 90], degrees=True).as_matrix()
    assert np.allclose(g["imu_in_base_matrix"], expect, atol=0.02)
    assert g["episode_up_spread_deg"]["max"] > 1.0  # tilted worlds per episode are seen as tilted


def test_dual_check_sees_hands_apart(tmp_path):
    session = layout.load_session(make_session(tmp_path / "pair", shared=True))
    grav = {s: analysis.fit_gravity(session, s, static_rate=2.0) for s in session.hands}
    d = analysis.dual_frame_check(session, grav)
    assert d["first_frame_left_right_distance_m"]["max"] == pytest.approx(0.1, abs=1e-6)
    assert d["same_episode_up_angle_deg"]["max"] < 0.5


def test_motion_envelope_of_a_constant_velocity_line():
    t = np.arange(90) / layout.FPS
    pose = np.zeros((90, 7))
    pose[:, 0] = 0.25 * t
    pose[:, 3:] = Rotation.from_rotvec(np.outer(np.radians(30) * t, [0, 0, 1.0])).as_quat()
    m = analysis.episode_motion(pose, np.linspace(-0.4, 0.0, 90))
    assert np.allclose(m["speed"], 0.25) and np.allclose(m["angular_speed"], np.radians(30))
    assert np.allclose(m["accel"], 0.0, atol=1e-9)
    assert np.allclose(m["grip_rate"], 0.4 / 89 * 30)
    s = analysis.episode_motion(pose, np.zeros(90), smooth=7)
    assert np.allclose(s["speed"], 0.25)


def test_start_pose_height_and_pitch(tmp_path):
    session = layout.load_session(make_session(tmp_path / "pair", shared=True))
    g = analysis.fit_gravity(session, "left", static_rate=2.0)
    sp = analysis.start_poses(session, "left", g)
    assert sp["episodes"] == 2
    # frame 0 of the fixture is a rotation about z only, so base_link +z (forward) points straight up
    assert sp["start_pitch_down_deg"]["max"] == pytest.approx(-90.0, abs=1.5)
    # the fixture moves along world x only, horizontal in the shared (identity) world
    assert sp["episode_vertical_travel_m"]["max"] < 1e-2  # 0.6 m of travel, up known to ~0.5 deg


def test_quantiles_ignore_non_finite():
    q = analysis.quantiles([1.0, 2.0, np.inf, np.nan, 3.0])
    assert q["max"] == 3.0 and q["p50"] == 2.0
