"""Motion metrics: the shared implementation reproduces the 1.x formulas bit for bit."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.shared import CONTROL_DT, SHORT_TRAJECTORY_SAMPLES
from realm.metrics import (
    EpisodeMetrics,
    RESULT_COLUMNS,
    failure_events,
    integrated_squared_jerk,
    motion_fields,
    motion_metrics,
    result_row,
    smoothness_metrics,
    sparc,
    tracking_rmse,
)
from tests._registered import needs_shared, profiles, shared_driver
from tests.fakes.droid_progression import ViewEnv
from realm.rollout import droid_row


def _reference(positions, dt):
    velocity = np.diff(positions, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    jerk = np.diff(acceleration, axis=0) / dt
    return (
        np.mean(np.var(velocity, axis=0) * len(velocity)),
        np.mean(np.var(acceleration, axis=0) * len(acceleration)),
        np.mean(np.linalg.norm(jerk, axis=1)),
        np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1)),
    )


def test_motion_metrics_match_the_inline_1x_formulas_exactly():
    rng = np.random.default_rng(3)
    qpos = np.cumsum(rng.normal(scale=0.01, size=(120, 8)), axis=0)
    ee = np.cumsum(rng.normal(scale=0.002, size=(120, 3)), axis=0)
    vel_var, acc_var, jerk, path = _reference(qpos[:, :7], CONTROL_DT)
    fields = motion_fields(qpos[:, :7], qpos[:, :7], ee, CONTROL_DT)
    assert (fields["joint_vel_var"], fields["joint_acc_var"], fields["joint_jerk"], fields["joint_path_length"]) == \
        (vel_var, acc_var, jerk, path)
    _, _, cjerk, cpath = _reference(ee, CONTROL_DT)
    assert (fields["cart_jerk"], fields["cart_path_length"]) == (cjerk, cpath)
    m = motion_metrics(qpos[:, :7], 1 / 30)
    assert m["jerk"] == _reference(qpos[:, :7], 1 / 30)[2] and m["jerk"] > jerk


def test_short_trajectories_score_zero():
    assert set(motion_metrics(np.zeros((SHORT_TRAJECTORY_SAMPLES, 3)), CONTROL_DT).values()) == {0.0}
    assert motion_metrics(np.zeros((SHORT_TRAJECTORY_SAMPLES + 1, 3)), CONTROL_DT)["path_length"] == 0.0


@needs_shared
def test_every_manipulator_maps_canonical_actions_through_the_shared_layout():
    rng = np.random.default_rng(0)
    for key, make in profiles().items():
        robot = make()
        action = rng.uniform(-1, 1, robot.action_dim)
        action[list(robot.gripper_indices)] = 1.0  # open: no finger overdrive, so the mapping inverts
        targets = robot.canonical_to_joint_targets(action)
        assert list(targets) == robot.canonical_joint_names(), key
        np.testing.assert_allclose(robot.joint_state_to_canonical(targets), action, atol=1e-6, err_msg=key)


def _min_jerk(n, hz, amplitude=1.0):
    t = np.linspace(0, 1, n)
    return amplitude * (10 * t**3 - 15 * t**4 + 6 * t**5)


def test_sparc_orders_smooth_before_rough_and_is_nan_when_stationary():
    hz = 30.0
    smooth = np.abs(np.gradient(_min_jerk(60, hz), 1 / hz))
    rough = smooth + 0.3 * smooth.max() * np.sin(2 * np.pi * 9 * np.arange(60) / hz) ** 2
    assert -2.0 < sparc(smooth, hz) < -1.0
    assert sparc(rough, hz) < sparc(smooth, hz)
    assert np.isnan(sparc(np.zeros(30), hz))


def test_isj_tracking_and_smoothness_metrics():
    hz = 30.0
    q = np.stack([_min_jerk(60, hz, a) for a in (0.5, 1.0, 1.5)], axis=1)
    assert integrated_squared_jerk(q, 1 / hz) > integrated_squared_jerk(q * 0.5, 1 / hz) > 0
    assert integrated_squared_jerk(q[:3], 1 / hz) == 0.0
    out = smoothness_metrics(q, 1 / hz, "joint")
    assert set(out) == {"joint_isj", "joint_sparc_mean"} and -2.0 < out["joint_sparc_mean"] < -1.0
    out = smoothness_metrics(q, 1 / hz, "ee")
    assert set(out) == {"ee_isj", "ee_sparc", "ee_speed_max", "ee_speed_mean"}
    assert out["ee_speed_max"] >= out["ee_speed_mean"] > 0
    commands = q[1:] + 0.01      # each command is reached one step later, up to 0.01
    np.testing.assert_allclose(tracking_rmse(commands, q), 0.01, atol=1e-12)
    np.testing.assert_allclose(tracking_rmse(q[1:], q), 0.0, atol=1e-12)
    np.testing.assert_allclose(tracking_rmse(q[1:2], q[:2]), 0.0, atol=1e-12)
    assert tracking_rmse(q[:1], q[:1]) is None


def test_failure_events_flag_fallen_tipped_and_disturbed_objects():
    roles = {"cup": "main", "box": "target", "pen": "distractor", "fork": "distractor"}
    up = np.array([0.0, 0.0, 0.0, 1.0])
    tipped = np.array([np.sin(np.radians(45)), 0.0, 0.0, np.cos(np.radians(45))])   # 90 deg about x
    initial = {"cup": ([0.5, 0.0, 0.80], up), "box": ([0.6, 0.1, 0.79], up), "pen": ([0.4, 0.1, 0.77], up),
               "fork": ([0.4, -0.1, 0.77], up)}
    final = {"cup": ([0.5, 0.0, 0.80], up), "box": ([0.6, 0.1, 0.79], up), "pen": ([0.4, 0.1, 0.77], up),
             "fork": ([0.45, -0.1, 0.77], up)}
    assert failure_events(initial, final, roles, 0.76) == {"main_out_of_scene": False, "main_tipped": False,
                                                           "distractors_moved": 1}
    final["cup"] = ([0.5, 0.0, 0.3], tipped)
    assert failure_events(initial, final, roles, 0.76) == {"main_out_of_scene": True, "main_tipped": True,
                                                           "distractors_moved": 1}


def test_main_planned_below_the_surface_top_is_not_out_of_scene():
    # Twin push_switch VB-POSE: the stage's spawn_bbox z is the switch's nominal height on the wall (1.2),
    # and a pose drawn 5.4 cm lower read as fallen in 2 of 8 envs (a PhysX GPU run). The floor is the
    # lower of the surface top and the object's own initial centre.
    up = np.array([0.0, 0.0, 0.0, 1.0])
    roles = {"light_switch": "main"}
    at = {"light_switch": ([0.6325, -0.057, 1.1457], up)}
    assert failure_events(at, at, roles, 1.2)["main_out_of_scene"] is False
    fallen = {"light_switch": ([0.6325, -0.057, 1.09], up)}
    assert failure_events(at, fallen, roles, 1.2)["main_out_of_scene"] is True
    # a table object (initial centre above the surface) keeps the surface as its floor
    cup = {"cup": ([0.5, 0.0, 0.80], up)}
    assert failure_events(cup, {"cup": ([0.5, 0.0, 0.72], up)}, {"cup": "main"}, 0.76)["main_out_of_scene"] is False
    assert failure_events(cup, {"cup": ([0.5, 0.0, 0.70], up)}, {"cup": "main"}, 0.76)["main_out_of_scene"] is True


def test_result_row_fills_the_shared_schema():
    row = result_row(run_id=3, task="t", perturbation="Default", binary_SR=1.0, qpos=[[0.0]])
    assert list(row)[: len(RESULT_COLUMNS)] == list(RESULT_COLUMNS) and row["qpos"] == [[0.0]]
    assert row["real2sim"] == "Simulated" and row["env"] == "REALM" and row["collisions_env"] is None
    with pytest.raises(KeyError):
        result_row(run_id=1, bogus=2)


def test_droid_rows_and_saved_trajectories_are_the_stacked_steps(tmp_path):
    import pandas as pd

    from realm import realm_logging
    from realm.trajectory import TrajectoryBuffer
    from realm.wave import StageProgress, WaveRun

    rng = np.random.default_rng(17)
    steps = {"qpos": rng.normal(size=(80, 8)).cumsum(axis=0), "actions": rng.normal(size=(80, 8)).astype(np.float32),
             "hands": rng.normal(size=(80, 3)).cumsum(axis=0)}
    trajectories = TrajectoryBuffer(90, 2)
    for t in range(85):
        for name, values in steps.items():
            trajectories.append(name, np.stack([values[min(t, 79)], np.zeros_like(values[0])]))
    metrics = EpisodeMetrics(2, CONTROL_DT)
    metrics.initial_poses[0] = metrics.final_poses[0] = {"main": ([0, 0, 0.8], [0, 0, 0, 1])}
    run = WaveRun(metrics, StageProgress(("grasp",), 2), trajectories, done=np.zeros(2, bool),
                  blown=np.zeros(2, bool), lengths=np.array([80, 5]), placed_at_end=np.zeros(2))
    env = SimpleNamespace(spec=SimpleNamespace(objects=[SimpleNamespace(name="main", role="main")],
                                              spawn_bbox={"z": 0.76}),
                          instruction="Pick up the object", robot_name="DROID", ee_control=False,
                          task_type="pick", task_progression={"grasp": False})
    row = droid_row(ViewEnv(env), run, 0, 2, "debug", "task", "Default")
    assert row["steps"] == 80 and row["stage"] == "grasp"
    assert row["qpos"] == steps["qpos"].tolist() and row["actions"] == steps["actions"].tolist()
    assert row["joint_path_length"] == motion_metrics(steps["qpos"][:, :7], CONTROL_DT)["path_length"]
    try:
        realm_logging.append_trajectory(str(tmp_path), "task", "Default", 2, run.trajectory("qpos", 0),
                                        run.trajectory("actions", 0))
        realm_logging.close_parquets()
        for name in ("qpos", "actions"):
            frame = pd.read_parquet(tmp_path / name / "task.parquet")
            np.testing.assert_array_equal(np.stack(frame.data[0]), steps[name])
            assert frame.repeat.tolist() == [2]
        assert run.trajectory("actions", 0).dtype == np.float32
    finally:
        realm_logging.close_parquets()


def test_sparc_of_a_diverged_profile_is_nan_not_an_error():
    # G1_unitree at 128 envs (2026-11-09): one world went non-finite and the FFT of its speed was
    # NaN everywhere, so the adaptive cut found no bin and report writing raised IndexError.
    speed = np.r_[np.linspace(0.0, 1.0, 40), np.nan, np.linspace(1.0, 0.0, 40)]
    assert np.isnan(sparc(speed, 30.0))
    assert np.isnan(sparc(np.r_[np.ones(10), np.inf], 30.0))
    assert np.isfinite(sparc(np.sin(np.linspace(0, np.pi, 64)), 30.0))


STAGE_LADDER = ("REACH", "GRASP", "ROTATED")


@pytest.mark.parametrize("passed, succeeded, expected", [
    ((), False, "REACH"),
    (("REACH",), False, "GRASP"),
    (("REACH", "ROTATED"), False, "GRASP"),            # out of order: the first stage never passed, not index 2
    (("ROTATED",), False, "REACH"),
    (STAGE_LADDER, False, "ROTATED"),                  # every stage passed at some step, the success did not hold
    (STAGE_LADDER, True, "SUCCESS"),
])
def test_failing_stage_is_the_first_stage_never_passed(passed, succeeded, expected):
    from realm.metrics import failing_stage

    assert failing_stage({s: s in passed for s in STAGE_LADDER}, succeeded) == expected


def _shared_row(reached, done):
    "realm.shared_eval._row over plain stand-ins: one env, a 4-step trajectory, ``reached`` stages timestamped."
    _row = shared_driver()._row
    T, pose = 4, ((0.0, 0.0, 0.8), (0.0, 0.0, 0.0, 1.0))
    trajectories = {"qpos": np.zeros((T, 3)), "hands": np.zeros((T, 3)), "actions": np.zeros((T, 3))}
    env = SimpleNamespace(robot=SimpleNamespace(action_dim=3, gripper_indices=[2]), stage_names=list(STAGE_LADDER),
                          collisions=None, prompts=["turn the marker"], plan={"robot": "G1D"},
                          spec={"objects": [{"name": "marker", "role": "main"}]}, table_top_z=0.75,
                          scene=SimpleNamespace(env_origins=np.zeros((1, 3))), placeholders=None,
                          scorer=SimpleNamespace(unsupported=None))
    metrics = SimpleNamespace(dt=1 / 30, object_drops=lambda i: 0, initial_poses=[{"marker": pose}],
                              final_poses=[{"marker": pose}],
                              contact_force_fields=lambda i: dict(env_contact_force_peak=None, env_contact_impulse=None))
    run = SimpleNamespace(trajectory=lambda channel, i: trajectories[channel], lengths=np.array([T]),
                          progress=SimpleNamespace(timestamps=[{s: k for k, s in enumerate(reached)}]),
                          metrics=metrics, sim_fault=lambda i, ok: (None, None), done=np.array([done]),
                          placed_at_end=np.array([0.0]), overflow_fields=lambda i: {})
    config = SimpleNamespace(perturbation="V-SC", policy=SimpleNamespace(model_type="debug"))
    return _row(env, run, 0, 0, config, "rotate_marker")


@pytest.mark.parametrize("reached, done, stage, progression", [
    (("REACH", "GRASP", "ROTATED"), False, "ROTATED", 1.0),   # was an IndexError (stages[len(reached)])
    (("ROTATED", "REACH"), False, "GRASP", 2 / 3),             # was "ROTATED" (stages[2])
    (("REACH",), False, "GRASP", 1 / 3),
    (("REACH", "GRASP", "ROTATED"), True, "SUCCESS", 1.0),
])
@needs_shared
def test_shared_row_names_the_failing_stage(reached, done, stage, progression):
    row = _shared_row(reached, done)
    assert row["stage"] == stage and row["task_progression"] == pytest.approx(progression)


def test_episode_metrics_keep_each_active_env_s_environment_force_peak_and_impulse():
    "The force behind collisions_env: a kN press reads as a kN press, not as one more onset (A30.1)."
    metrics = EpisodeMetrics(3, 0.5)
    assert metrics.contact_force_fields(0) == dict(env_contact_force_peak=None, env_contact_impulse=None)
    touching = np.array([[False, True]] * 3)
    metrics.contacts(touching, None, [2.0, 0.0, np.nan])                     # a blown world's force is not kept
    metrics.contacts(touching, np.array([True, False, True]), [3500.0, 9.0, 1.0])   # env 1 inactive
    metrics.contacts(touching, None, [-1.0, 0.0, 4.0])                       # a negative residual is no force
    assert metrics.collisions[:, 1].tolist() == [1, 1, 1]                  # one onset each, whatever the force
    assert [metrics.contact_force_fields(i) for i in range(3)] == [
        dict(env_contact_force_peak=3500.0, env_contact_impulse=1751.0),
        dict(env_contact_force_peak=0.0, env_contact_impulse=0.0),
        dict(env_contact_force_peak=4.0, env_contact_impulse=2.5)]
    blind = EpisodeMetrics(1, 0.5)                                           # flags without forces
    blind.contacts(np.array([[True, True]]))
    assert blind.collisions.tolist() == [[1, 1]] and blind.contact_force_fields(0)["env_contact_force_peak"] is None


def test_the_droid_environment_flag_is_its_force_over_the_threshold_in_the_device_s_precision():
    "env_logic.above: float32 forces compare against float32 COLLISION_FORCE_EPS, as torch compared on the device."
    from realm.config.shared import COLLISION_FORCE_EPS
    from realm.environments.env_logic import above

    eps32 = np.float32(COLLISION_FORCE_EPS)
    force = np.array([0.0, eps32, np.nextafter(eps32, np.float32(1)), 3.5e3, np.nan, -2.0], np.float32)
    assert above(force, COLLISION_FORCE_EPS).tolist() == [False, False, True, True, False, False]
    assert above(np.array([True, False]), COLLISION_FORCE_EPS).tolist() == [True, False]   # scripted flags


def test_both_engines_report_the_environment_force_columns():
    "DROID and the shared driver write the two columns from the same EpisodeMetrics fields."
    assert RESULT_COLUMNS.index("env_contact_force_peak") == RESULT_COLUMNS.index("collisions_env") + 1
    row = result_row(**EpisodeMetrics(1, 0.1).contact_force_fields(0))
    assert row["env_contact_force_peak"] is None and row["env_contact_impulse"] is None
