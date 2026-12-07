"""R3.2 DROID replay driver (tooling/robots/arm_replay/droid_replay.py) on a dummy episode: host, no dataset, no sim."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tooling.robots import inertial_compare
from tooling.robots.arm_replay import droid_replay as R

T = 12


def dummy_episode(root, episode=5, seed=0):
    "A LeRobot v2.1 DROID parquet with the columns the driver reads, under ``root``'s layout."
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1, 1, (T, 7))
    columns = {
        "action.joint_position": list(q + 0.01),
        "action.gripper_position": list(np.r_[np.zeros(T // 2), np.ones(T - T // 2)]),
        "observation.state.joint_position": list(q),
        "observation.state.gripper_position": list(np.linspace(0, 1, T)),
        "observation.state.cartesian_position": list(rng.normal(size=(T, 6))),
        "action.cartesian_position": list(rng.normal(size=(T, 6))),
        "action.cartesian_velocity": list(rng.uniform(-1, 1, (T, 6))),
        "language_instruction": ["put the block in the bowl"] * T,
    }
    path = R.episode_file(root, episode)
    path.parent.mkdir(parents=True)
    pd.DataFrame(columns).to_parquet(path)
    return q


def test_the_episode_list_is_frozen_data():
    episodes = R.episode_list()
    assert episodes == [0, 1, 3, 7, *range(50, 1000, 50)]
    assert tuple(episodes) == inertial_compare.EPISODES


def test_export_then_load_and_commands(tmp_path):
    q = dummy_episode(tmp_path / "droid")
    assert R.main(["export", "--root", str(tmp_path / "droid"), "--episodes", "5", "--out", str(tmp_path / "ep")]) == 0
    data = R.load_episode(tmp_path / "ep", 5)
    assert data["cmd"].shape == (T, 8) and data["meas"].shape == (T, 8) and str(data["task"]).startswith("put")
    np.testing.assert_array_equal(data["meas"][:, :7], q)
    joint = R.commands(data, "joint")
    np.testing.assert_allclose(joint[:, :7], q + 0.01)
    # closure-valued gripper: 0 -> open (+1), 1 -> closed (-1)
    assert list(joint[:, 7]) == [1.0] * (T // 2) + [-1.0] * (T - T // 2)
    np.testing.assert_allclose(R.commands(data, "ee_absolute")[:, :6], data["cart_cmd"])
    np.testing.assert_allclose(R.commands(data, "ee_delta")[:, :6], data["cart_vel"] * R.EE_DELTA_LIMITS)
    assert np.all(np.abs(R.commands(data, "ee_delta")[:, :3]) <= 0.075)
    assert R.load_episode(tmp_path / "ep", 5, max_steps=4)["cmd"].shape == (4, 8)
    with pytest.raises(ValueError):
        R.commands(data, "torque")
    assert R.run_stem(5, "physx", "joint") == "droid_ep000005_physx_joint"


def test_tracking_error_lag_and_compare(tmp_path):
    rng = np.random.default_rng(1)
    real = np.cumsum(rng.normal(size=(40, 8)), 0)
    assert R.REAL_OFFSET == 2               # sim after step t <-> real row t + 2 (the log's index convention)
    lagged = real[3:]                       # sim after step t equals real at t + 2 + 1: a 1-step real-arm delay
    assert R.best_lag(lagged, real) == 1
    assert np.allclose(R.tracking_error(lagged, real, 1), 0) and R.tracking_error(lagged, real).mean() > 0.1
    assert np.allclose(R.tracking_error(real, real, offset=0), 0)        # offset 0: the same-index comparison
    assert R.best_lag(lagged, real, offset=0) == 3
    for name, offset in (("current", 0.0), ("franka_ros", 0.001)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "droid_ep000005_physx_joint.npz", sim=real[2:] + offset, real=real)
    result = R.compare([tmp_path / "current", tmp_path / "franka_ros"])
    first, second = (result[str(tmp_path / n)]["droid_ep000005_physx_joint"] for n in ("current", "franka_ros"))
    assert np.allclose(first["error"], 0) and first["lag"] == 0
    assert np.allclose(second["error"][:7], 0.001) and first["error_same_index"].mean() > 0.1
    assert R.main(["compare", str(tmp_path / "current"), str(tmp_path / "franka_ros")]) == 0


def _trace(T=40, t0=10, onset=12, touch=True):
    "A --trace npz's arrays: close commanded at ``t0``, the finger moving ``onset`` steps later, a pad touching."
    cmd = np.zeros((T, 8))
    cmd[t0:, 7] = 0.8
    q = np.zeros(T)
    q[t0 + onset:] = np.linspace(0.05, 0.78, T - t0 - onset)
    body = np.zeros((T, 3))
    if touch:
        body[t0:t0 + onset, 2] = 5.0
    z = {f"trace_{k}": np.zeros(T) for k in R.TRACE_FIELDS}
    z.update(cmd=cmd, trace_grip_q=q, trace_grip_target=np.where(np.arange(T) >= t0, 0.785, 0.0),
             trace_grip_effort=np.where(np.arange(T) >= t0, 4.0, 0.0), trace_body_force=body,
             trace_finger_force=np.zeros((T, 2)), trace_env_force=body[:, 2].copy(),
             trace_body_names=np.asarray(["panda_hand", "left_inner_finger", "right_inner_finger"]))
    return z


def test_trace_summary_names_the_delay_and_what_touched():
    assert R.close_edges(_trace()["cmd"]) == [10]
    (edge,) = R.trace_summary(_trace())
    assert edge["step"] == 10 and edge["target_reached_after"] == 1 and edge["moved_after"] == 13
    assert edge["touching"] == ["right_inner_finger"] and edge["peak_forces"]["env_force"] == 5.0
    assert edge["effort_peak"] == 4.0
    (free,) = R.trace_summary(_trace(onset=0, touch=False))
    assert free["moved_after"] == 1 and free["touching"] == []
    (stuck,) = R.trace_summary(_trace(onset=30))
    assert stuck["moved_after"] is None and stuck["touching"] == ["right_inner_finger"]


def test_trace_flag_parses():
    assert set(R.TRACE_FIELDS) >= {"grip_target", "grip_q", "grip_effort", "body_force", "env_force"}


def test_bare_replay_scene_keeps_robot_and_support_and_drops_the_rest():
    from tooling.common import twin_config

    cfg = twin_config(R.DEFAULT_TASK)
    q0 = [0.1, -0.4, 0.0, -2.2, 0.0, 1.8, 0.7]
    hosted, bare = (R.replay_plan(cfg, scene, "joint", 1234, q0).env_specs[0] for scene in ("hosted", "bare"))
    assert {o.role for o in bare.objects} == {"surface", "main"}
    assert [o.role for o in bare.objects].count("main") == 1
    assert len(hosted.objects) > len(bare.objects)
    assert {o.role for o in hosted.objects} >= {"target", "distractor"}
    kept = {o.name: o for o in hosted.objects if o.role in R.BARE_ROLES}
    assert {o.name: o for o in bare.objects} == kept                     # same support and main, same poses
    assert bare.robot == hosted.robot and bare.robot.reset_joint_pos == q0
    assert bare.extras == hosted.extras and bare.cameras == hosted.cameras
    with pytest.raises(ValueError):
        R.replay_plan(cfg, "empty", "joint", 1234, q0)
