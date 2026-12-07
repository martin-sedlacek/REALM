"""A step read the wave cannot use ends that env alone as PHYSICS_NAN, on both drivers.

DROID: a finger or EE body pose that is non-finite or has a degenerate quaternion, while the joints stay finite
(``env_logic._assemble_states`` masks it; ``DroidReads.faults`` hands the mask to ``realm.wave``). Driven through
the env's host half on faked simulator data (tests/test_scoring_env.py) and through the drivers on the scripted
envs of tests/test_driver_replay.py. An env blown at step 0 still gets its row, with empty trajectories.
Shared engine: an object pose read that is non-finite or of degenerate quaternion, or a non-finite hand position
(``ObjectPoses`` through ``geometry.checked_poses``; ``SharedReads.faults``).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from realm.robots.definition import load_definition
from tests.fakes.sim_data import FakeTensor
from realm.trajectory import TrajectoryBuffer
from realm.wave import WaveRun
import realm.eval as droid_driver
from realm.assets.catalog import Catalog
from realm.environments.planner import build_plan
from realm.sim.presets import resolve_preset
from tests._registered import needs_shared
from tests.test_driver_replay import SHARED_TASK, FakeRealmEnv, FakeTaskEnv, droid_runner, shared_runner
from tests.test_scoring_env import fake_env, refresh, score_step

N, FAULTY = 4, 2
CORRUPT = {"nan": [np.nan, 0.0, 0.0, 1.0], "inf": [0.0, np.inf, 0.0, 1.0], "zero": [0.0, 0.0, 0.0, 0.0],
           "near_zero": [0.0, 0.0, 3e-4, 4e-4]}


def _droid_env(monkeypatch, simulator):
    """DROID's reader of a wave of ``N`` envs on faked simulator data, as ``env.DroidReader`` (its ``observe``
    included); same data each call."""
    from realm.environments.env import DroidReader

    rng = np.random.default_rng(5)
    env, step, _ = fake_env("put", N, rng, monkeypatch)
    env.__class__ = DroidReader
    env.definition = load_definition("droid")          # finger offsets and EE offset: both go through scipy
    env.h.cameras = {}
    env._images = {name: np.zeros((N, 2, 2, 3), np.uint8) for name in ("external_0", "wrist")}
    env._depth, env._masks, env.mask_labels = {}, {}, None
    step(rng)
    env.h.robot.data.body_link_quat_w.torch[:] = Rotation.random(N * 4, random_state=6).as_quat().reshape(N, 4, 4)
    return env


def _corrupt(env, where, value):
    if where == "object":
        env.h.objects["cube"].data.root_pose_w.torch[FAULTY, 3:7] = value
    else:
        link = env.h.finger_link_ids[1] if where == "finger" else env.h.ee_body_id
        env.h.robot.data.body_link_quat_w.torch[FAULTY, link] = value


def _env_of(reader, drive=None, dt=1 / 15):
    "The one env over a faked DROID ``reader`` and ``drive``, as ``droid_env`` composes them."
    from realm.config.shared import CONTROL_HZ
    from realm.environments.env import Env

    reader.h.num_envs, reader.h.control_dt = reader.num_envs, dt
    return Env(reader.h, drive, reader, reader.timings, CONTROL_HZ, reader._origins,
               reader._joint_vel_limits)


def _read(env):
    "What one step reads: the observation, the scorer's snapshot, the EnvStates and the progress after scoring."
    refresh(env)
    score_step(env)
    return env.observe(), env._snapshot, env.states, env._progress_values.copy()


def _rows(value, keep):
    return {k: _rows(v, keep) for k, v in vars(value).items()} if hasattr(value, "__dict__") else (
        np.asarray(value)[keep] if isinstance(value, np.ndarray) and value.ndim and len(value) == N else value)


@pytest.mark.parametrize("where", ["finger", "ee", "object"])
@pytest.mark.parametrize("kind", sorted(CORRUPT))
def test_a_bad_pose_in_one_env_faults_it_and_leaves_the_others_bit_for_bit(kind, where, monkeypatch, simulator):
    clean = _read(_droid_env(monkeypatch, simulator))
    env = _droid_env(monkeypatch, simulator)
    _corrupt(env, where, CORRUPT[kind])
    obs, snapshot, states, progress = _read(env)
    assert np.flatnonzero(env.pose_faults).tolist() == [FAULTY]
    keep = np.arange(N) != FAULTY
    for field in ("joint_pos", "gripper", "ee_pos", "ee_quat", "base_im", "wrist_im"):
        np.testing.assert_array_equal(getattr(obs, field)[keep], getattr(clean[0], field)[keep])
    for field in ("finger_points", "ee_position", "ee_orientation", "joint_pos", "gripper_q"):
        np.testing.assert_array_equal(getattr(snapshot, field)[keep], getattr(clean[1], field)[keep])
    for side in ("main", "target"):
        for field in ("position", "orientation", "aabb_min", "aabb_max"):
            np.testing.assert_array_equal(getattr(getattr(snapshot, side), field)[keep],
                                          getattr(getattr(clean[1], side), field)[keep])
    for i in np.flatnonzero(keep):
        np.testing.assert_array_equal(states[i].finger_positions, clean[2][i].finger_positions)
        np.testing.assert_array_equal(states[i].ee_orientation, clean[2][i].ee_orientation)
    np.testing.assert_array_equal(progress[keep], clean[3][keep])
    # The faulted env's step was converted with the identity quaternion: its observation carries the EE offset
    # rotation alone (``ee_quat`` of the identity) and its joints as read. The wave loop ends that env PHYSICS_NAN
    # on this step (``DroidReads.faults``), so the policy, which is only asked for active envs, never receives it.
    identity = env.definition.ee_quat(np.array([0.0, 0.0, 0.0, 1.0]))
    if where != "object":
        np.testing.assert_array_equal(obs.ee_quat[FAULTY], identity)
    np.testing.assert_array_equal(obs.joint_pos[FAULTY], clean[0].joint_pos[FAULTY])
    assert np.isfinite(snapshot.finger_points[FAULTY]).all()


def _quat_mul(a, b):
    "xyzw Hamilton product, rows of ``a`` and ``b``."
    (ax, ay, az, aw), (bx, by, bz, bw) = np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _subtract_frame_transforms(p1, q1, p2, q2):
    "Isaac Lab's ``subtract_frame_transforms`` (xyzw), unnormalised: a zero root quaternion gives a zero one."
    inverse = np.asarray(q1) * [-1.0, -1.0, -1.0, 1.0]
    v = np.concatenate([np.asarray(p2) - p1, np.zeros((len(p1), 1))], axis=1)
    with np.errstate(invalid="ignore"):               # inf * 0 in the corrupted env's row
        rotated, quat = _quat_mul(_quat_mul(inverse, v), np.asarray(q1)), _quat_mul(inverse, q2)
    return rotated[:, :3].view(FakeTensor), quat.view(FakeTensor)


def _ee_env(monkeypatch, simulator, mode, corrupt=None, joint_state=None):
    """``_droid_env`` under ``mode`` with its real ``EEControl`` read (Isaac Lab and the IK worker stood in), run
    through ``warmup`` and one ``step``; (env, IK worker calls, warm-up faults, step faults, observation)."""
    from realm.environments.env_logic import ee_resolve_substeps
    from realm.performance import Timings
    from realm.robots.droid_franka import DroidFranka
    from realm.robots.ee_control import EEControl

    simulator("isaaclab.utils.math", subtract_frame_transforms=_subtract_frame_transforms)
    reader = _droid_env(monkeypatch, simulator)
    data, h = reader.h.robot.data, reader.h
    rng = np.random.default_rng(7)
    root = np.c_[rng.normal(0, .1, (N, 3)), Rotation.random(N, random_state=8).as_quat()]
    body = np.c_[rng.normal(0, .5, (N, 4, 3)), Rotation.random(N * 4, random_state=9).as_quat().reshape(N, 4, 4)]
    data.root_pose_w = SimpleNamespace(torch=root.view(FakeTensor))
    data.body_link_pose_w = SimpleNamespace(torch=body.view(FakeTensor))
    data.joint_vel = SimpleNamespace(torch=np.zeros((N, 8)).view(FakeTensor))
    if corrupt is not None:
        root[FAULTY, 3:7] = corrupt              # the root-relative EE read alone goes bad
    if joint_state is not None:                  # the joint velocity the IK reads goes bad, positions stay finite
        data.joint_vel.torch[FAULTY, 2] = joint_state
    for spec in reader.plan.env_specs:
        spec.robot.control = mode
    calls, inputs = [], []
    ee = EEControl.__new__(EEControl)
    ee.robot, ee.arm_joint_ids, ee.ee_body_id, ee.mode = h.robot, h.arm_joint_ids, h.ee_body_id, mode
    ee.device, ee.height_offset, ee.ee_quat = "cpu", 0.02, reader.definition.ee_quat
    ee.worker = SimpleNamespace(solve=lambda q, qd, velocity: inputs.append((q.copy(), qd.copy()))
                                or calls.append(velocity.copy()) or np.zeros_like(q))
    robot = DroidFranka.__new__(DroidFranka)
    robot.h, robot.definition, robot.num_envs, robot.timings = h, reader.definition, N, Timings()
    robot.control, robot.ee_control, robot.warmup_steps = mode, True, reader.definition.warmup_steps
    robot._ee, robot._ee_command, robot._ee_faults, robot.parked_arm = ee, None, np.zeros(N, bool), None
    robot._torch = SimpleNamespace(as_tensor=lambda x, **_: np.asarray(x), tensor=lambda x, **_: np.asarray(x),
                                   float32=np.float32)
    robot._resolve = ee_resolve_substeps(1 / 120, 8)
    reader.ee_control = True
    monkeypatch.setattr(sys.modules["realm.environments.env"], "torch", SimpleNamespace(
        as_tensor=lambda x, **_: np.asarray(x), float32=np.float32, zeros_like=np.zeros_like,
        zeros=lambda *shape, **_: np.zeros(shape)))
    # The faulted env is parked from its first read (realm.sim.divergence, pinned in tests/test_divergence.py); here
    # the IK inputs and the targets the IK hands on are under test, so the held rows are not substituted.
    robot._held = lambda targets: targets
    robot._controller = SimpleNamespace(apply=lambda target: None)
    reader._read_states = lambda: refresh(reader)
    h.dt, h.decimation, h.device = 1 / 120, 8, "cpu"
    h.preset = SimpleNamespace(slews_targets=False)
    h.scene = SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None)
    h.sim = SimpleNamespace(step=lambda render: None, render=lambda: None)
    h.robot.set_joint_position_target_index = lambda **_: None
    env = _env_of(reader, robot)
    env._hold_q = data.joint_pos.torch.copy()   # reset's start joints
    env._judge(refresh(reader))
    env.warmup(renders=0)
    warmup_faults = env.pose_faults.copy()
    obs = env.step(np.c_[rng.normal(0, .02, (N, 6)), np.ones(N)]).obs
    env.ik_inputs = inputs
    return env, calls, warmup_faults, env.pose_faults.copy(), obs


@pytest.mark.parametrize("mode", ["ee_absolute", "ee_delta"])
@pytest.mark.parametrize("kind", sorted(CORRUPT))
def test_a_bad_root_relative_ee_read_faults_its_env_in_warmup_and_step(kind, mode, monkeypatch, simulator):
    _, clean_calls, _, _, clean_obs = _ee_env(monkeypatch, simulator, mode)
    env, calls, warmup_faults, step_faults, obs = _ee_env(monkeypatch, simulator, mode, CORRUPT[kind])
    assert np.flatnonzero(warmup_faults).tolist() == np.flatnonzero(step_faults).tolist() == [FAULTY]
    keep = np.arange(N) != FAULTY
    assert len(calls) == len(clean_calls) > 0
    for velocity, clean in zip(calls, clean_calls):       # every IK solve of warm-up and step: same per healthy env
        np.testing.assert_array_equal(velocity[keep], clean[keep])
        assert np.isfinite(velocity[FAULTY]).all() or mode == "ee_delta"
    for field in ("joint_pos", "gripper", "ee_pos", "ee_quat"):
        np.testing.assert_array_equal(getattr(obs, field)[keep], getattr(clean_obs, field)[keep])
    # The faulted env's IK was solved from the identity orientation (its warm-up command too); the wave loop ends it
    # PHYSICS_NAN on this step, so the policy, asked for active envs only, never receives its observation.


@pytest.mark.parametrize("mode", ["ee_absolute", "ee_delta"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_non_finite_joint_state_skips_its_env_s_ik_and_faults_it(value, mode, monkeypatch, simulator):
    clean_env, clean_calls, _, _, clean_obs = _ee_env(monkeypatch, simulator, mode)
    env, calls, warmup_faults, step_faults, obs = _ee_env(monkeypatch, simulator, mode, joint_state=value)
    assert np.flatnonzero(warmup_faults).tolist() == np.flatnonzero(step_faults).tolist() == [FAULTY]
    keep = np.arange(N) != FAULTY
    assert len(calls) == len(clean_calls) > 0
    for (q, qd), want, velocity, clean in zip(env.ik_inputs, clean_env.ik_inputs, calls, clean_calls):
        np.testing.assert_array_equal(q[keep], want[0][keep])
        np.testing.assert_array_equal(qd[keep], want[1][keep])
        np.testing.assert_array_equal(velocity[keep], clean[keep])
        assert not (q[FAULTY].any() or qd[FAULTY].any() or velocity[FAULTY].any())    # the worker sees zeros
    targets, clean_targets = (np.asarray(e.drive._arm_target.args[0]) for e in (env, clean_env))   # torch stood in
    np.testing.assert_array_equal(targets[keep], clean_targets[keep])
    # Its targets are held: zeros, since it faulted on its first read (warm-up) and so has no valid targets to keep.
    # The wave loop ends it PHYSICS_NAN, so what it is held at is never recorded or scored.
    assert not targets[FAULTY].any()
    for field in ("joint_pos", "ee_pos", "ee_quat"):
        np.testing.assert_array_equal(getattr(obs, field)[keep], getattr(clean_obs, field)[keep])


def test_a_nan_joint_state_in_one_env_leaves_the_others_joint_mode_effort_bit_for_bit():
    """Default joint mode: no IK worker; DroidController's effort law is per env (batched matmul), so a NaN q / qd
    row stays in its env. The Coriolis term (MuJoCo, per-env trees) is pinned in tests/test_droid_torch.py."""
    from realm.robots.droid_control import EFFORT_LIMIT, KQ, KQD, KX, KXD, impedance_effort

    rng = np.random.default_rng(3)
    q, qd, target = rng.normal(0, .3, (3, N, 7))
    jacobian, compensation = rng.normal(0, .2, (N, 6, 7)), rng.normal(0, 1, (N, 7))
    gains = [np.asarray(v, float) for v in (KQ, KQD, KX, KXD, EFFORT_LIMIT)]
    clean = impedance_effort(q, qd, target, jacobian, *gains, compensation)
    q[FAULTY, 3], qd[FAULTY, 1] = np.nan, np.nan
    with np.errstate(invalid="ignore"):
        effort = impedance_effort(q, qd, target, jacobian, *gains, compensation)
    keep = np.arange(N) != FAULTY
    np.testing.assert_array_equal(effort[keep], clean[keep])


def test_the_step_converts_poses_only_through_checked_read():
    """On the step path of the env (``Env``), DROID's reader (``DroidReader`` / ``DroidWaveLogic``) and its robot
    ``DroidFranka`` (warm-up included) and in EEControl, no pose is converted to a rotation (scipy ``Rotation``,
    ``definition.ee_quat`` / ``finger_points``) except from what ``checked_read`` returned: the state snapshot
    (``_assemble_states``, ``observe``) or the EE-mode read (``_ee_pose``). Functions are named by owner:
    ``env.<name>`` (Env), ``reader.<name>`` (DroidReader / DroidWaveLogic), ``robot.<name>``."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "realm"
    owners = {"Env": "env", "DroidReader": "reader", "DroidWaveLogic": "reader", "DroidFranka": "robot"}
    functions = {}
    for name in ("environments/env.py", "environments/env_logic.py", "robots/droid_franka.py"):
        for node in ast.walk(ast.parse((root / name).read_text())):
            if isinstance(node, ast.ClassDef) and node.name in owners:
                functions.update({f"{owners[node.name]}.{f.name}": f for f in node.body
                                  if isinstance(f, ast.FunctionDef)})

    parts = {"env": {"reader": "reader", "drive": "robot"}, "reader": {"env": "env"}}

    def callees(owner, function):
        "``self.x(...)`` of the same owner; ``self.reader.x`` / ``self.drive.x`` from the env, ``self.env.x`` back."
        for c in ast.walk(function):
            if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)):
                continue
            value = c.func.value
            if isinstance(value, ast.Name) and value.id == "self":
                yield f"{owner}.{c.func.attr}"
            elif (isinstance(value, ast.Attribute) and value.attr in parts.get(owner, {})
                  and isinstance(value.value, ast.Name) and value.value.id == "self"):
                yield f"{parts[owner][value.attr]}.{c.func.attr}"

    reached, todo = set(), ["env.step", "reader.observe", "env.warmup"]
    while todo:
        name = todo.pop()
        if name in reached or name not in functions:
            continue
        reached.add(name)
        todo += list(callees(name.split(".")[0], functions[name]))
    assert {"reader._assemble_states", "reader.observe", "reader._read_states", "robot._ee_pose",
            "robot._warmup_ee_cmd"} <= reached

    def calls(function, *attrs):
        return [n for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr in attrs]

    def line_of_checked_read(function):
        return min(n.lineno for n in ast.walk(function) if isinstance(n, ast.Call)
                   and getattr(n.func, "id", None) == "checked_read")

    converters = {name: calls(functions[name], "from_quat", "ee_quat", "finger_points") for name in reached}
    converters = {name: found for name, found in converters.items() if found}
    assert set(converters) == {"reader._assemble_states", "reader.observe", "robot._ee_pose",
                               "robot._warmup_ee_cmd"}, converters
    for name in reached - {"robot._warmup_ee_cmd"}:
        assert not any(isinstance(n, ast.Name) and n.id == "Rotation" for n in ast.walk(functions[name])), name
    for name in ("reader._assemble_states", "robot._ee_pose"):
        checked = line_of_checked_read(functions[name])
        assert all(n.lineno > checked for n in converters[name]), name
    assemble = functions["reader._assemble_states"]
    reads = [n.lineno for n in ast.walk(assemble) if isinstance(n, ast.Name) and n.id in ("body_pos", "body_quat")]
    assert line_of_checked_read(assemble) < min(reads)
    writes = {name for name, f in functions.items() for n in ast.walk(f)
              if isinstance(n, ast.Attribute) and n.attr == "_robot_snapshot" and isinstance(n.ctx, ast.Store)}
    assert writes == {"reader.__init__", "reader._assemble_states"}  # None at construction, then the checked read only
    assert all("_robot_snapshot" in ast.unparse(n.args[0]) or ast.unparse(n.args[0]).startswith("body_quat")
               for n in converters["reader.observe"])
    warm = ast.unparse(functions["robot._warmup_ee_cmd"])
    assert "self._ee_pose()" in warm and "ee_pose_in_root" not in warm and "ee_link_pose_in_root" not in warm
    # The EE-mode read: only _ee_pose reads the simulator pose; joint_targets converts the pose it is handed.
    readers = {name for name, f in functions.items() if calls(f, "ee_link_pose_in_root", "ee_pose_in_root")}
    assert readers == {"robot._ee_pose"}
    ee = {f.name: f for f in ast.walk(ast.parse((root / "robots/ee_control.py").read_text()))
          if isinstance(f, ast.FunctionDef)}
    targets = ee["joint_targets"]
    assert not calls(targets, "ee_link_pose_in_root", "ee_pose_in_root", "ee_quat", "from_quat")
    assert [ast.unparse(n) for n in ast.walk(targets) if isinstance(n, ast.Call)
            and getattr(n.func, "id", None) == "pose_deltas"] == ["pose_deltas(commands, position, quat, self.mode)"]
    assert [a.arg for a in targets.args.args] == ["self", "commands", "position", "quat"]


def test_a_unit_quaternion_at_float32_rounding_is_a_pose():
    from realm.environments.env_logic import POSE_QUAT_MIN_NORM, usable_poses

    quat = np.tile(np.float32([0.0, 0.0, 0.70710677, 0.70710677]), (3, 2, 1)).astype(np.float64)
    quat[1, 0] *= 1.0 - 1e-6
    quat[2, 1] *= POSE_QUAT_MIN_NORM / 2
    assert usable_poses(np.zeros((3, 2, 3)), quat).tolist() == [True, True, False]


def _faulted_run(monkeypatch, tmp_path, faults, **kwargs):
    run = droid_runner(monkeypatch)
    monkeypatch.setattr(FakeRealmEnv, "FAULTS_AT", faults)
    return run(tmp_path, repeats=2, num_envs=2, no_record=True, **kwargs)


def test_a_pose_fault_ends_that_env_as_physics_nan_and_the_others_score_as_without_it(monkeypatch, tmp_path, capsys):
    clean = _faulted_run(monkeypatch, tmp_path / "clean", {})
    faulted = _faulted_run(monkeypatch, tmp_path / "faulted", {1: 3})
    assert "PHYSICS_NAN step 2 run_ids [1]" in capsys.readouterr().out
    assert faulted[0] == clean[0]
    assert faulted[1]["stage"] == "PHYSICS_NAN" and clean[1]["stage"] != "PHYSICS_NAN"
    assert faulted[1]["steps"] == 2
    assert faulted[1]["qpos"] == clean[1]["qpos"][:2] and np.isfinite(faulted[1]["qpos"]).all()
    stored = pd.read_parquet(tmp_path / "faulted" / "qpos" / "put_green_block_into_bowl.parquet")
    assert [len(data) for data in stored["data"]] == [clean[0]["steps"], 2]


def test_an_env_that_never_stepped_has_empty_trajectories_of_the_channel_s_width_and_dtype():
    buffer = TrajectoryBuffer(4, 2)
    buffer.append("qpos", np.ones((2, 8), np.float32))
    run = WaveRun(None, None, buffer, done=np.zeros(2, bool), blown=np.array([False, True]),
                  lengths=np.array([1, 0]), placed_at_end=np.zeros(2))
    empty = run.trajectory("qpos", 1)
    assert empty.shape == (0, 8) and empty.dtype == np.float32
    assert run.trajectory("qpos", 0).shape == (1, 8)


def test_a_droid_env_blown_at_step_0_gets_a_physics_nan_row_with_empty_trajectories(monkeypatch, tmp_path):
    rows = _faulted_run(monkeypatch, tmp_path, {1: 1})
    assert [row["run_id"] for row in rows] == [0, 1]
    assert rows[1]["stage"] == "PHYSICS_NAN" and rows[1]["steps"] == 0 and rows[1]["binary_SR"] == 0.0
    assert rows[1]["qpos"] == [] and rows[1]["actions"] == []
    for channel in ("qpos", "actions"):
        stored = pd.read_parquet(tmp_path / channel / "put_green_block_into_bowl.parquet")
        assert stored["repeat"].tolist() == [0, 1] and len(stored["data"][1]) == 0


@needs_shared
def test_a_shared_env_blown_at_step_0_gets_a_physics_nan_row_with_empty_trajectories(monkeypatch, tmp_path):
    run = shared_runner(monkeypatch)
    monkeypatch.setattr(FakeTaskEnv, "BLOWS_UP", {1: 1})
    rows = run(tmp_path, repeats=2, num_envs=2, no_record=True, no_render=True)
    assert [row["run_id"] for row in rows] == [0, 1]
    assert rows[1]["stage"] == "PHYSICS_NAN" and rows[1]["steps"] == 0 and rows[1]["binary_SR"] == 0.0
    name = SHARED_TASK.split("/")[-1]
    for channel in ("qpos", "actions"):
        stored = pd.read_parquet(tmp_path / channel / f"{name}.parquet")
        assert stored["repeat"].tolist() == [0, 1] and len(stored["data"][1]) == 0


# ---- ended envs are not checked: blank frames --------------------------------------------------------
def _frames(n, tick, flat=()):
    "(external_0, wrist) frames of ``n`` envs, textured, the ``flat`` envs' wrist one value."
    rng = np.random.default_rng(tick)
    external, wrist = (rng.integers(0, 255, (n, 8, 8, 3), dtype=np.uint8) for _ in range(2))
    wrist[list(flat)] = 7
    return external, wrist


#: Captures at 15 Hz that make BLANK_FRAMES_S (2.0 s) when every step renders.
PER_STEP_CAPTURES = 30


def test_an_ended_env_s_flat_view_is_not_checked_and_a_live_one_still_ends():
    from realm.sim.camera_rules import blank_envs, check_blank, check_views

    dt = 1 / 15
    ended = np.array([False, True, False, False])
    today, masked = {}, {}
    for tick in range(PER_STEP_CAPTURES + 5):
        blank = {name: blank_envs(images) for name, images in zip(("external_0", "wrist"), _frames(4, tick, {1}))}
        check_blank(blank, "fake", 4, masked, ended, tick * dt)
        if tick < PER_STEP_CAPTURES - 1:
            check_blank(blank, "fake", 4, today, None, tick * dt)   # without the mask the streak grows
    assert set(masked) == {"t"} and today[1][1] == PER_STEP_CAPTURES - 1
    streaks, plain = {}, {}
    for tick in range(PER_STEP_CAPTURES):          # nothing ended: the same streaks as without the mask
        blank = {name: blank_envs(images) for name, images in zip(("external_0", "wrist"), _frames(4, tick, {2}))}
        assert not check_blank(blank, "fake", 4, streaks, np.zeros(4, bool), tick * dt).any()
        check_blank(blank, "fake", 4, plain, None, tick * dt)
        assert streaks == plain
    assert check_blank(blank, "fake", 4, streaks, ended, PER_STEP_CAPTURES * dt).tolist() == [False, False, True, False]
    shared = {}                                    # the shared engine's check (TaskEnv.images) takes the same mask
    for tick in range(PER_STEP_CAPTURES + 5):
        check_views(dict(zip(("head_left", "left_wrist"), _frames(4, tick, {1}))), "fake", streaks=shared,
                    ended=ended, t=tick * dt)
    assert set(shared) == {"t"}


def test_the_droid_render_hands_the_ended_envs_to_the_blank_check(monkeypatch, simulator):
    from realm.sim.camera_rules import BlankFrameError

    reader = _droid_env(monkeypatch, simulator)
    reader.h.sim = SimpleNamespace(render=lambda: None)
    reader.definition = SimpleNamespace(wrist_camera=None)
    reader._stream, reader.preset = None, SimpleNamespace(renderer="fake")
    for spec in reader.plan.env_specs:
        spec.image_aug = None
    outputs = {name: {} for name in ("external_0", "wrist")}
    reader.h.cameras = {name: SimpleNamespace(data=SimpleNamespace(output=out), update=lambda dt, force_recompute: None)
                        for name, out in outputs.items()}
    env = _env_of(reader)
    ended = np.arange(N) == FAULTY

    def render(tick, mask):
        for name, images in zip(outputs, _frames(N, tick, {FAULTY})):
            outputs[name]["rgb"] = SimpleNamespace(torch=images.view(FakeTensor))
        env.t, env._ended = tick, mask                    # the render's sim time is t x dt
        env._capture(1)

    for tick in range(PER_STEP_CAPTURES + 5):
        render(tick, ended)
    assert not env.blank_faults.any()                     # an ended env's frames are not judged
    env._blank_streaks.clear()
    for tick in range(PER_STEP_CAPTURES):                 # under 2.0 s: counted, not ended
        render(tick, None)
    assert not env.blank_faults.any()
    render(PER_STEP_CAPTURES, None)                       # 2.0 s: it ends alone (P6s2b), no raise
    assert env.blank_faults.tolist() == [i == FAULTY for i in range(N)]
    assert BlankFrameError                                # still raised when every env is blank (test_blank_frames)


def test_a_faulted_env_rendering_flat_ends_physics_nan_without_losing_the_wave(monkeypatch, tmp_path):
    "A 4-env wave rendering every step: env 1 faults at step 2, then its wrist is flat for 37 captures."
    from realm.sim.camera_rules import blank_envs, check_blank

    class Rendering(FakeRealmEnv):
        FLAT_FROM: dict = {}

        def step(self, actions, render, passes, ended=None):
            result = super().step(actions, render, passes)
            if render:
                flat = {i for i, run_id in enumerate(self.plan.run_ids) if self.tick >= self.FLAT_FROM.get(run_id, 99)}
                frames = _frames(self.plan.num_envs, self.tick, flat)
                self.__dict__.setdefault("streaks", {})
                self._blank = self.blank_faults | check_blank(
                    {name: blank_envs(images) for name, images in zip(("external_0", "wrist"), frames)},
                    "fake", self.plan.num_envs, self.streaks, ended, self.tick / 15)  # as DroidReader.frames
            return result

        @property
        def blank_faults(self):
            blank = self.__dict__.get("_blank")
            return np.zeros(self.plan.num_envs, bool) if blank is None or len(blank) != self.plan.num_envs else blank

        def reset(self):
            self._blank, self.streaks = None, {}
            return super().reset()

    run = droid_runner(monkeypatch)
    monkeypatch.setattr(droid_driver, "_import_stack",
                        lambda: (Catalog, Rendering, build_plan, resolve_preset, lambda catalog: lambda spec: 1))
    monkeypatch.setattr(Rendering, "FAULTS_AT", {1: 3})
    monkeypatch.setattr(Rendering, "FLAT_FROM", {1: 3})
    rows = run(tmp_path / "faulted", repeats=4, num_envs=4, no_record=True, max_steps=40, render_on_demand=False)
    assert [row["stage"] == "PHYSICS_NAN" for row in rows] == [False, True, False, False]
    monkeypatch.setattr(Rendering, "FAULTS_AT", {})
    monkeypatch.setattr(Rendering, "FLAT_FROM", {2: 3})            # a live env going flat ends alone (P6s2b)
    rows = run(tmp_path / "live", repeats=4, num_envs=4, no_record=True, max_steps=40, render_on_demand=False)
    assert [row["stage"] for row in rows].count("BLANK_FRAMES") == 1 and rows[2]["stage"] == "BLANK_FRAMES"


# ---- shared engine: object and hand poses --------------------------------------------------------------
SHARED_CORRUPT = {"zero": [0.0, 0.0, 0.0, 0.0], "nan": [np.nan, 0.0, 0.0, 1.0]}


def _shared_poses(simulator, monkeypatch, corrupt=None):
    """``ObjectPoses`` over a plain object and a twin with a body offset (``prim_pose`` converts it), Isaac Lab
    xyzw root poses; ``corrupt`` replaces both objects' quaternion in env ``FAULTY``. (poses, uncached poses)."""
    import realm.sim.object_poses as objects

    rng = np.random.default_rng(11)
    data = {}
    for key in ("plain", "twin"):
        pose = np.c_[rng.normal(0, .3, (N, 3)), Rotation.random(N, random_state=len(key)).as_quat()]
        if corrupt is not None:
            pose[FAULTY, 3:7] = corrupt
        data[key] = SimpleNamespace(root_pose_w=pose, root_pos_w=pose[:, :3].copy(), root_quat_w=pose[:, 3:7].copy())
    twin = SimpleNamespace(body_offset=((.01, -.02, .03), Rotation.from_euler("z", .4).as_quat()),
                           spec=SimpleNamespace(scale=(1.0, 1.1, .9)))
    scene = {key: SimpleNamespace(data=d) for key, d in data.items()}
    specs = {"plain": SimpleNamespace(key="plain", twin=None, is_articulation=False),
             "twin": SimpleNamespace(key="twin", twin=twin, is_articulation=False)}
    frames = SimpleNamespace(num_envs=N, origins=np.zeros((N, 3)), T_base_torso=np.eye(4), T_torso_base=np.eye(4),
                             table_z_in_torso=0.0, floor_z=0.0, device="cpu")
    monkeypatch.setattr(objects, "snapshot_tensors", lambda fields: {k: np.asarray(v, float) for k, v in fields.items()})
    cached = objects.ObjectPoses(scene, specs, frames)
    cached.cache_object_poses({("robot", "hands"): np.zeros((N, 2, 3))})
    return cached, objects.ObjectPoses(scene, specs, frames)


@pytest.mark.parametrize("kind", sorted(SHARED_CORRUPT))
def test_a_bad_shared_object_pose_faults_its_env_and_leaves_the_others_bit_for_bit(kind, simulator, monkeypatch):
    clean, clean_uncached = _shared_poses(simulator, monkeypatch)
    poses, uncached = _shared_poses(simulator, monkeypatch, SHARED_CORRUPT[kind])
    keep = np.arange(N) != FAULTY
    for name in ("plain", "twin"):              # the twin's pose went through prim_pose's scipy conversion
        for got, want in ((poses, clean), (uncached, clean_uncached)):
            for a, b in zip(got.object_pose(name), want.object_pose(name)):
                np.testing.assert_array_equal(a[keep], b[keep])
                assert np.isfinite(a[FAULTY]).all()
    assert np.flatnonzero(poses.pose_faults).tolist() == np.flatnonzero(uncached.pose_faults).tolist() == [FAULTY]
    assert not clean.pose_faults.any()


@pytest.mark.parametrize("kind", sorted(SHARED_CORRUPT))
def test_a_pour_reset_places_the_balls_from_the_checked_source_pose(kind, simulator, monkeypatch):
    from realm.sim.solids import SolidPour

    def placed(corrupt):
        _, poses = _shared_poses(simulator, monkeypatch, corrupt)
        writes = []
        particles = {f"pour_particle_{i}": SimpleNamespace(
            write_root_pose_to_sim_index=lambda root_pose: writes.append(np.asarray(root_pose.args[0])),
            write_root_velocity_to_sim_index=lambda root_velocity: None) for i in range(5)}
        env = SimpleNamespace(scene=particles, object_pose=poses.object_pose, num_envs=N, device="cpu",
                              objects={"twin": SimpleNamespace(centre_offset=(0, 0, .02),
                                                               spec={"bounding_box": (.1, .1, .2)})})
        SolidPour(env, "twin", "plain", 5).reset()
        return writes, poses.pose_faults

    clean, _ = placed(None)
    writes, faults = placed(SHARED_CORRUPT[kind])
    keep = np.arange(N) != FAULTY
    assert np.flatnonzero(faults).tolist() == [FAULTY] and len(writes) == len(clean) == 5
    for got, want in zip(writes, clean):
        np.testing.assert_array_equal(got[keep], want[keep])
        assert np.isfinite(got[FAULTY]).all()


@pytest.mark.parametrize("fault_at", [1, 3])
@needs_shared
def test_a_shared_pose_fault_ends_that_env_as_physics_nan_and_the_others_as_without_it(fault_at, monkeypatch,
                                                                                         tmp_path):
    "Shared driver, 4 envs: run 1's object pose read goes bad at step ``fault_at - 1`` (step 0: a row, no crash)."
    run = shared_runner(monkeypatch)
    monkeypatch.setattr(FakeTaskEnv, "BLOWS_UP", {})
    clean = run(tmp_path / "clean", repeats=4, num_envs=4, no_record=True, no_render=True)
    monkeypatch.setattr(FakeTaskEnv, "FAULTS_AT", {1: fault_at})
    rows = run(tmp_path / "faulted", repeats=4, num_envs=4, no_record=True, no_render=True)
    assert [row["stage"] == "PHYSICS_NAN" for row in rows] == [False, True, False, False]
    assert rows[1]["steps"] == fault_at - 1
    for i in (0, 2, 3):
        assert rows[i] == clean[i]


def test_one_blank_env_of_four_ends_blank_frames_and_the_others_score_as_without_it(monkeypatch, tmp_path, capsys):
    """DROID driver, 4 envs: run 1's views stay blank from step 3 (RealmEnv.blank_faults, camera_rules.check_blank).
    It ends with its own verdict, not PHYSICS_NAN; the wave goes on and the other rows equal a clean run's."""
    run = droid_runner(monkeypatch)
    clean = run(tmp_path / "clean", repeats=4, num_envs=4, no_record=True)
    monkeypatch.setattr(FakeRealmEnv, "BLANK_AT", {1: 3})
    rows = run(tmp_path / "blank", repeats=4, num_envs=4, no_record=True)
    assert "BLANK_FRAMES step 2 run_ids [1]" in capsys.readouterr().out
    assert [row["stage"] for row in rows].count("BLANK_FRAMES") == 1 and rows[1]["stage"] == "BLANK_FRAMES"
    assert rows[1]["steps"] == 2 and rows[1]["binary_SR"] == 0.0
    for i in (0, 2, 3):
        assert rows[i] == clean[i]


@needs_shared
def test_one_blank_env_of_four_ends_blank_frames_on_the_shared_engine(monkeypatch, tmp_path):
    run = shared_runner(monkeypatch)
    monkeypatch.setattr(FakeTaskEnv, "BLOWS_UP", {})
    clean = run(tmp_path / "clean", repeats=4, num_envs=4, no_record=True, no_render=True)
    monkeypatch.setattr(FakeTaskEnv, "BLANK_AT", {1: 3})
    rows = run(tmp_path / "blank", repeats=4, num_envs=4, no_record=True, no_render=True)
    assert [row["stage"] for row in rows] == [clean[0]["stage"], "BLANK_FRAMES", clean[2]["stage"], clean[3]["stage"]]
    assert rows[1]["steps"] == 2
    for i in (0, 2, 3):
        assert rows[i] == clean[i]


def test_the_shared_step_converts_object_poses_only_through_checked_poses():
    """The shared engine converts a simulator pose to a rotation in two places, twins.prim_pose (every pose-cache
    refresh) and SolidPour.reset; both take poses ObjectPoses passed through ``checked_poses``. The env, its shared
    reader and ObjectPoses convert nothing with scipy."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "realm"

    def tree(rel):
        return ast.parse((root / rel).read_text())

    def scipy_calls(node):
        return [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "from_quat"]

    env = [n for n in tree("environments/env.py").body if isinstance(n, ast.ClassDef) and n.name in ("Env", "SharedReader")]
    assert len(env) == 2 and not any(map(scipy_calls, env)) and not scipy_calls(tree("sim/object_poses.py"))
    functions = {f.name: f for f in ast.walk(tree("sim/object_poses.py")) if isinstance(f, ast.FunctionDef)}
    callers = {name for name, f in functions.items() for n in ast.walk(f)
               if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "prim_pose"}
    assert callers == {"cache_object_poses", "object_pose"}
    for name in callers:                       # every pose prim_pose receives was checked first
        source = ast.unparse(functions[name])
        assert "self._checked(" in source and source.index("self._checked(") < source.index("prim_pose(")
    checked = ast.unparse(functions["_checked"])
    assert "checked_poses(" in checked
    reads = {name for name, f in functions.items() if any(isinstance(n, ast.Attribute) and n.attr in (
        "root_pose_w", "root_quat_w") for n in ast.walk(f))}
    assert reads == {"cache_object_poses", "object_pose"}
    twins = {f.name: f for f in ast.walk(tree("sim/shared_twins.py")) if isinstance(f, ast.FunctionDef)}
    assert {name for name, f in twins.items() if scipy_calls(f)} == {"prim_pose"}
    solids = {f.name: f for f in ast.walk(tree("sim/solids.py")) if isinstance(f, ast.FunctionDef)}
    assert {name for name, f in solids.items() if scipy_calls(f)} == {"reset"}
    assert "self.env.object_pose(self.source)" in ast.unparse(solids["reset"])


# ---- shared engine: V-VIEW head-camera nominal pose at reset ------------------------------------------
def _view(simulator, twin, corrupt=None):
    """``HeadRig.place`` over stand-in head cameras (left, right) of ``N`` envs; ``corrupt`` replaces both
    cameras' nominal quaternion in env ``FAULTY``. (faults, [(positions, orientations) written per camera])."""
    from realm.sim.head_rig import HeadRig

    rng = np.random.default_rng(13)
    written, sensors = [], {}
    for key in ("cam_head_left", "cam_head_right"):
        quat = Rotation.random(N, random_state=len(sensors) + 3).as_quat()
        if corrupt is not None:
            quat[FAULTY] = corrupt
        data = SimpleNamespace(pos_w=rng.normal(0, .5, (N, 3)).view(FakeTensor), quat_w_world=quat.view(FakeTensor),
                               quat_w_opengl=quat.view(FakeTensor))
        sensors[key] = SimpleNamespace(data=data, set_world_poses=lambda p, q, convention: written.append(
            (np.asarray(p).copy(), np.asarray(q).copy())))
    scene = type("Scene", (), {"__getitem__": lambda self, key: sensors[key], "keys": lambda self: sensors.keys()})()
    camera = (dict(position=[.1, 0, 1.2], orientation=list(Rotation.from_euler("y", .3).as_quat())) if twin
              else dict(angles=(.05, -.1), translation=[.01, .02, 0.]))
    faults = HeadRig().place(scene, rng.normal(0, 2, (N, 3)), [SimpleNamespace(camera=camera)] * N)
    return faults, written


@pytest.mark.parametrize("twin", [False, True])
@pytest.mark.parametrize("kind", sorted(SHARED_CORRUPT))
def test_a_bad_nominal_head_camera_pose_faults_its_env_at_reset(kind, twin, simulator):
    _, clean = _view(simulator, twin)
    faults, written = _view(simulator, twin, SHARED_CORRUPT[kind])
    keep = np.arange(N) != FAULTY
    assert np.flatnonzero(faults).tolist() == [FAULTY] and len(written) == len(clean) == 2
    for (p, q), (cp, cq) in zip(written, clean):
        np.testing.assert_array_equal(p[keep], cp[keep])
        np.testing.assert_array_equal(q[keep], cq[keep])


def test_a_reset_fault_joins_the_shared_env_s_faults_until_the_next_reset(simulator):
    "``SharedReader.pose_faults`` = the object / hand reads OR the reset's camera faults: step 0 ends that env."
    from realm.environments.env import SharedReader

    env = SharedReader.__new__(SharedReader)
    env.poses = SimpleNamespace(pose_faults=np.array([False, False, False, True]))
    env.rig_faults = None
    assert env.pose_faults.tolist() == [False, False, False, True]
    env.rig_faults = np.array([False, False, True, False])
    assert env.pose_faults.tolist() == [False, False, True, True]
