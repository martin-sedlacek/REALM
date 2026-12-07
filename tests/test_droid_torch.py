"""CPU tensor test of the runtime torque path, including permuted joints and rotated roots."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("compensate", [False, True])
@pytest.mark.parametrize("profile", [False, True])
def test_runtime_impedance_uses_robot_joint_order_and_root_frame_jacobian(monkeypatch, compensate, profile):
    from realm.robots.droid_control import DroidController, EFFORT_LIMIT, KQ, KQD, KX, KXD, impedance_effort
    from realm.performance import Timings

    for name in ("isaaclab", "isaaclab.utils", "isaaclab.utils.math"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["isaaclab.utils.math"].matrix_from_quat = lambda q: torch.tensor(
        Rotation.from_quat(q.numpy()).as_matrix(), dtype=q.dtype)
    torch.manual_seed(9)
    q, qd = torch.randn(2,7)*.1, torch.randn(2,7)*.1
    jac = torch.randn(2,9,6,7)*.1
    quat = torch.tensor(Rotation.from_euler("z", [[.4],[-.7]]).as_quat(), dtype=torch.float32)
    root = torch.cat((torch.zeros(2,3), quat), dim=1)
    data = SimpleNamespace(joint_pos=SimpleNamespace(torch=q), joint_vel=SimpleNamespace(torch=qd),
                           body_link_jacobian_w=SimpleNamespace(torch=jac), root_pose_w=SimpleNamespace(torch=root))
    writes = []
    robot = SimpleNamespace(data=data, is_fixed_base=True, num_base_dofs=0,
                            set_joint_effort_target_index=lambda **kw: writes.append(kw))
    ids = [2,0,1,3,4,6,5]
    timings = Timings(enabled=profile)
    controller = DroidController(robot, ids, 7, compensate=False, timings=timings)
    if compensate:
        controller.coriolis = lambda q, qd: q+2*qd
    target = torch.randn(2,7)*.1
    controller.apply(target)
    rot = Rotation.from_quat(quat.numpy()).as_matrix().transpose(0,2,1)
    world = jac[:,6].numpy()[:,:,ids]
    local = np.concatenate((rot @ world[:,:3], rot @ world[:,3:]), axis=1)
    expected = impedance_effort(q.numpy()[:,ids], qd.numpy()[:,ids], target.numpy(), local,
                                *[np.asarray(v) for v in (KQ,KQD,KX,KXD,EFFORT_LIMIT)],
                                compensation=(q.numpy()[:,ids]+2*qd.numpy()[:,ids]) if compensate else 0)
    assert writes[0]["joint_ids"] == ids
    np.testing.assert_allclose(writes[0]["target"].numpy(), expected, atol=3e-6)
    expected_phases = {"control_state", "control_effort"}
    if compensate:
        expected_phases |= {"control_dynamics"}
    assert set(timings.sections) == (expected_phases if profile else set())


@pytest.mark.parametrize("mode", ["ee_absolute", "ee_delta"])
def test_ee_joint_targets_send_the_per_env_original_velocities(mode):
    from realm.robots.ee_control import EEControl
    from tests.test_droid_controller import _scalar_pose_delta

    rng = np.random.default_rng(5)
    count = 9
    position = rng.normal(0, .3, (count, 3)).astype(np.float32)
    quat = Rotation.random(count, random_state=2).as_quat().astype(np.float32)
    q, qd = torch.randn(count, 9) * .3, torch.randn(count, 9) * .1
    ids = [2, 0, 1, 3, 4, 6, 5]
    sent = []
    control = EEControl.__new__(EEControl)
    control.robot = SimpleNamespace(data=SimpleNamespace(joint_pos=SimpleNamespace(torch=q),
                                                         joint_vel=SimpleNamespace(torch=qd)))
    control.arm_joint_ids, control.mode, control.device, control.height_offset = ids, mode, "cpu", .023
    control.worker = SimpleNamespace(solve=lambda *a: sent.append(a) or np.full((count, 7), .01))
    commands = rng.normal(0, .5, (count, 6))
    original = commands.copy()
    targets, faults = control.joint_targets(commands, position, quat)
    assert not faults.any()
    velocity = []
    for i, command in enumerate(commands):      # the replaced per-env loop, verbatim
        command = np.asarray(command, float).copy()
        if mode == "ee_absolute":
            command[2] += control.height_offset
        delta = _scalar_pose_delta(command, position[i], quat[i], mode)
        velocity.append(delta / np.array([.075]*3 + [.15]*3))
    np.testing.assert_array_equal(sent[0][0], q[:, ids].numpy())
    np.testing.assert_array_equal(sent[0][1], qd[:, ids].numpy())
    np.testing.assert_array_equal(sent[0][2], np.asarray(velocity))
    np.testing.assert_array_equal(targets.numpy(), (q[:, ids].numpy() + np.full((count, 7), .01)).astype(np.float32))
    np.testing.assert_array_equal(commands, original)   # the caller's commands are not modified


def test_joint_mode_effort_matches_the_per_env_reference_controller(monkeypatch):
    """The device Coriolis and device indices leave apply()'s effort equal to the per-env MuJoCo controller within
    float32 rounding (the Coriolis terms differ by at most 1.3e-7 N m: tests/test_droid_coriolis.py)."""
    pytest.importorskip("mujoco")
    import mujoco

    from realm.robots.droid_control import DroidController, EFFORT_LIMIT, KQ, KQD, KX, KXD, impedance_effort
    from tests.droid_dynamics_reference import DroidDynamics

    for name in ("isaaclab", "isaaclab.utils", "isaaclab.utils.math"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    matrix_from_quat = lambda q: torch.tensor(Rotation.from_quat(q.numpy()).as_matrix(), dtype=q.dtype)  # noqa: E731
    sys.modules["isaaclab.utils.math"].matrix_from_quat = matrix_from_quat
    torch.manual_seed(3)
    count, ids = 33, [2, 0, 1, 3, 4, 6, 5]
    writes = []
    data = SimpleNamespace(joint_pos=SimpleNamespace(torch=torch.zeros(count, 9)), joint_vel=SimpleNamespace(torch=None),
                           body_link_jacobian_w=SimpleNamespace(torch=None), root_pose_w=SimpleNamespace(torch=None))
    robot = SimpleNamespace(data=data, is_fixed_base=True, num_base_dofs=0,
                            set_joint_effort_target_index=lambda **kw: writes.append(kw["target"]))
    controller = DroidController(robot, ids, 7, compensate=True)
    model = DroidDynamics().model
    reference_data = mujoco.MjData(model)

    def reference_effort(target):        # the replaced apply(), per-env MuJoCo, verbatim math
        q, qd = data.joint_pos.torch[:, ids], data.joint_vel.torch[:, ids]
        jac = data.body_link_jacobian_w.torch[:, 6][:, :, ids]
        rotation = matrix_from_quat(data.root_pose_w.torch[:, 3:7]).transpose(1, 2)
        jac = torch.cat((rotation @ jac[:, :3], rotation @ jac[:, 3:]), dim=1)
        rows = []
        for state in zip(*torch.stack((q, qd)).cpu().numpy()):
            reference_data.qpos[:], reference_data.qvel[:] = state
            mujoco.mj_fwdPosition(model, reference_data)
            mujoco.mj_fwdVelocity(model, reference_data)
            bias = reference_data.qfrc_bias.copy()
            reference_data.qvel[:] = 0
            mujoco.mj_fwdVelocity(model, reference_data)
            rows.append(bias - reference_data.qfrc_bias)
        compensation = torch.as_tensor(np.asarray(rows), dtype=q.dtype, device=q.device)
        gains = [torch.tensor(v) for v in (KQ, KQD, KX, KXD, EFFORT_LIMIT)]
        return impedance_effort(q, qd, target, jac, *gains, compensation)

    limits = torch.tensor(model.jnt_range, dtype=torch.float32)
    for _ in range(5):
        q = torch.rand(count, 9)
        q[:, ids] = limits[:, 0] + (limits[:, 1] - limits[:, 0]) * q[:, ids]
        data.joint_pos.torch, data.joint_vel.torch = q, torch.randn(count, 9) * 2
        data.body_link_jacobian_w.torch = torch.randn(count, 9, 6, 9) * .3
        quat = torch.tensor(Rotation.random(count, random_state=4).as_quat(), dtype=torch.float32)
        data.root_pose_w.torch = torch.cat((torch.zeros(count, 3), quat), dim=1)
        target = torch.randn(count, 7) * .5
        controller.apply(target)
        torch.testing.assert_close(writes[-1], reference_effort(target), rtol=1e-6, atol=2e-5)


def test_one_nan_env_leaves_the_others_coriolis_and_the_next_call_bit_for_bit():
    """Joint mode: DroidDynamics solves every env in one MuJoCo model (one tree per env, one shared MjData); a NaN
    q / qd in one env reaches neither the other envs nor the next call."""
    pytest.importorskip("mujoco")
    from tests.droid_dynamics_reference import DroidDynamics

    q, qd = np.random.default_rng(4).normal(0, .3, (2, 4, 7))
    dynamics = DroidDynamics()
    clean = dynamics.coriolis(q, qd)
    bad_q, bad_qd = q.copy(), qd.copy()
    bad_q[2, 3] = bad_qd[2, 1] = np.nan
    np.testing.assert_array_equal(np.delete(dynamics.coriolis(bad_q, bad_qd), 2, axis=0), np.delete(clean, 2, axis=0))
    np.testing.assert_array_equal(dynamics.coriolis(q, qd), clean)


def test_one_nan_env_leaves_the_others_device_coriolis_bit_for_bit():
    """Joint mode on the device: every env's recursion is its own row; a NaN q / qd stays in its env."""
    from realm.robots.droid_control import TorchCoriolis

    q, qd = torch.as_tensor(np.random.default_rng(4).normal(0, .3, (2, 4, 7)), dtype=torch.float32)
    coriolis = TorchCoriolis(torch, "cpu")
    clean = coriolis(q, qd)
    assert clean.dtype == torch.float32 and torch.isfinite(clean).all()
    bad_q, bad_qd = q.clone(), qd.clone()
    bad_q[2, 3] = bad_qd[2, 1] = float("nan")
    dirty = coriolis(bad_q, bad_qd)
    assert torch.equal(dirty[[0, 1, 3]], clean[[0, 1, 3]]) and not torch.isfinite(dirty[2]).any()
    assert torch.equal(coriolis(q, qd), clean)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay needs a GPU")
def test_device_coriolis_graph_replays_the_eager_recursion_bit_for_bit():
    from realm.robots.droid_control import TorchCoriolis

    graphed, eager = TorchCoriolis(torch, "cuda"), TorchCoriolis(torch, "cuda", graphs=False)
    generator = torch.Generator().manual_seed(8)
    for count in (16, 16, 3, 16):        # a new batch shape captures its own graph; the old one is reused
        q, qd = (torch.randn(count, 7, generator=generator).cuda() for _ in range(2))
        assert torch.equal(graphed(q, qd), eager(q, qd))
    assert len(graphed._captured) == 2
