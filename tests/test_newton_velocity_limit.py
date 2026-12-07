"""The Newton joint velocity clamp (realm.sim.newton_velocity_limit): the kernel on CPU, then SolverMuJoCo
on CPU with and without it. PhysX holds a DOF at its maxJointVelocity; within the limit nothing changes."""
from __future__ import annotations

import numpy as np
import pytest


def _chain(newton, wp, steps=120, h=1.0 / 240.0):
    """Unactuated revolute A on the world (z), link A, revolute B (cap 1 rad/s) at its end, link B; a
    joint torque on B only. A is cyclic and unactuated: its generalized momentum (M qvel)_A stays 0."""
    import mujoco

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    a = builder.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, 1.0), wp.quat_identity()), label="a")
    builder.add_shape_box(a, hx=0.2, hy=0.03, hz=0.03)
    b = builder.add_link(xform=wp.transform(wp.vec3(0.6, 0.0, 1.0), wp.quat_identity()), label="b")
    builder.add_shape_box(b, hx=0.2, hy=0.03, hz=0.03)
    ja = builder.add_joint_revolute(parent=-1, child=a, axis=(0.0, 0.0, 1.0),
                                    parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
                                    child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()))
    jb = builder.add_joint_revolute(parent=a, child=b, axis=(0.0, 0.0, 1.0), velocity_limit=1.0,
                                    parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
                                    child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()))
    builder.add_articulation([ja, jb])
    model = builder.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(model, integrator="implicitfast", use_mujoco_contacts=True)
    state, other, control = model.state(), model.state(), model.control()
    control.joint_f.assign(np.array([0.0, 0.5], np.float32))
    native = mujoco.MjData(solver.mj_model)
    out = []
    for _ in range(steps):
        solver.step(state, other, control, None, h)
        state, other = other, state
        qpos, qvel = solver.mjw_data.qpos.numpy()[0], solver.mjw_data.qvel.numpy()[0]
        native.qpos[:], native.qvel[:] = qpos, qvel
        mujoco.mj_forward(solver.mj_model, native)
        momentum = np.zeros(solver.mj_model.nv)
        mujoco.mj_mulM(solver.mj_model, native, momentum, qvel.astype(np.float64))
        out.append((qvel[0], qvel[1], float(momentum[0])))
    return np.array(out)


def test_cap_is_a_joint_space_impulse_the_parent_reacts_to(monkeypatch):
    wp = pytest.importorskip("warp")
    newton = pytest.importorskip("newton")
    pytest.importorskip("mujoco")
    from newton.solvers import SolverMuJoCo

    from realm.sim.newton_velocity_limit import install_newton_velocity_limits

    free = _chain(newton, wp)
    assert np.abs(free[:, 1]).max() > 2.0 and np.abs(free[:, 2]).max() < 0.02      # A's momentum ~conserved
    monkeypatch.setattr(SolverMuJoCo, "_mujoco_warp_step", SolverMuJoCo._mujoco_warp_step)
    monkeypatch.setattr(SolverMuJoCo, "__init__", SolverMuJoCo.__init__)
    install_newton_velocity_limits()
    capped = _chain(newton, wp)
    assert np.abs(capped[:, 1]).max() <= 1.0 + 1e-5 and np.abs(capped[-30:, 1]).min() > 1.0 - 1e-5
    # the cap's impulse acts on the parent too: A's generalized momentum stays ~0 (measured 4.6e-5; a
    # bare clamp of B leaves 1.67, the drive's reaction on A uncancelled)
    assert np.abs(capped[:, 2]).max() < 1e-3, capped[-5:]


def _run(newton, wp, steps=60, h=1.0 / 240.0):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for i, (kind, limit) in enumerate((("revolute", 2.0), ("prismatic", None), ("revolute", 2.0))):
        body = builder.add_link(xform=wp.transform(wp.vec3(0.5 * i, 0.0, 1.0), wp.quat_identity()), label=f"b{i}")
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        add = builder.add_joint_revolute if kind == "revolute" else builder.add_joint_prismatic
        kwargs = {} if limit is None else dict(velocity_limit=limit)
        joints.append(add(parent=-1, child=body, axis=(0.0, 0.0, 1.0) if kind == "revolute" else (1.0, 0.0, 0.0),
                          parent_xform=wp.transform(wp.vec3(0.5 * i, 0.0, 1.0), wp.quat_identity()), **kwargs))
        builder.add_articulation([joints[-1]])
    model = builder.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(model, integrator="implicitfast", use_mujoco_contacts=True)
    state, other, control = model.state(), model.state(), model.control()
    # torque well past the cap / force on the unlimited slider / torque that stays below the cap
    control.joint_f.assign(np.array([0.05, 1.0, 0.001], np.float32))
    q, qd = [], []
    for _ in range(steps):
        solver.step(state, other, control, None, h)
        state, other = other, state
        q.append(state.joint_q.numpy().copy())
        qd.append(state.joint_qd.numpy().copy())
    return model, np.array(q), np.array(qd)


def test_solver_holds_a_capped_joint_at_its_limit_and_leaves_the_others_bit_identical(monkeypatch):
    wp = pytest.importorskip("warp")
    newton = pytest.importorskip("newton")
    from newton.solvers import SolverMuJoCo

    from realm.sim.newton_velocity_limit import enforced, install_newton_velocity_limits

    model, q0, qd0 = _run(newton, wp)
    assert qd0[-1, 0] > 4.0                                  # SolverMuJoCo alone runs through the cap
    monkeypatch.setattr(SolverMuJoCo, "_mujoco_warp_step", SolverMuJoCo._mujoco_warp_step)
    monkeypatch.setattr(SolverMuJoCo, "__init__", SolverMuJoCo.__init__)
    install_newton_velocity_limits()
    install_newton_velocity_limits()                         # idempotent: one wrapper
    assert not getattr(SolverMuJoCo._mujoco_warp_step.__wrapped__, "_realm_velocity_limit", False)
    _, q1, qd1 = _run(newton, wp)
    h = np.float32(1.0 / 240.0)
    assert np.isclose(model.joint_velocity_limit.numpy()[0], 2.0)
    held = np.flatnonzero(qd1[:, 0] == np.float32(2.0))
    assert len(held) > 30 and held[-1] == len(qd1) - 1 and np.abs(qd1[:, 0]).max() == np.float32(2.0)
    np.testing.assert_allclose(np.diff(q1[held, 0]), 2.0 * h, rtol=1e-4)    # position advances at the cap
    np.testing.assert_array_equal(qd1[:held[0], 0], qd0[:held[0], 0])        # identical until it binds
    np.testing.assert_array_equal(q1[:, 1:], q0[:, 1:])                      # unlimited / below-cap joints
    np.testing.assert_array_equal(qd1[:, 1:], qd0[:, 1:])
    solver = newton.solvers.SolverMuJoCo(model, integrator="implicitfast", use_mujoco_contacts=True)
    assert enforced(solver)


def _run_mimic(newton, wp, steps=80, h=1.0 / 240.0, follower_limit=0.8):
    """Leader revolute (cap 2 rad/s) driven by a torque, follower revolute coupled by a mimic
    (follower = -0.5 * leader), follower cap ``follower_limit``; an independent revolute alongside."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joints = []
    for i, (name, limit) in enumerate((("leader", 2.0), ("follower", follower_limit), ("free", None))):
        body = builder.add_link(xform=wp.transform(wp.vec3(0.5 * i, 0.0, 1.0), wp.quat_identity()), label=f"b{i}")
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        kwargs = {} if limit is None else dict(velocity_limit=limit)
        joints.append(builder.add_joint_revolute(parent=-1, child=body, axis=(0.0, 0.0, 1.0), label=name,
                                                 parent_xform=wp.transform(wp.vec3(0.5 * i, 0.0, 1.0),
                                                                           wp.quat_identity()), **kwargs))
        builder.add_articulation([joints[-1]])
    builder.add_constraint_mimic(joints[1], joints[0], coef0=0.0, coef1=-0.5)
    model = builder.finalize(device="cpu")
    solver = newton.solvers.SolverMuJoCo(model, integrator="implicitfast", use_mujoco_contacts=True)
    state, other, control = model.state(), model.state(), model.control()
    control.joint_f.assign(np.array([0.05, 0.0, 0.01], np.float32))
    qd = []
    for _ in range(steps):
        solver.step(state, other, control, None, h)
        state, other = other, state
        qd.append(state.joint_qd.numpy().copy())
    return solver, np.array(qd)


def _mimic_rows(solver):
    """The active joint-equality rows of ``solver``'s MuJoCo model as (follower, leader, gear) by Newton joint label:
    the rows the cap's kernels read. Newton 1.9 also writes an inactive weld per body (three rows here), which
    the kernels skip, so the row count is not the group (4 on MuJoCo-Warp 3.17, 1 on 3.12)."""
    from mujoco_warp._src.types import EqType

    model, mjw = solver.model, solver.mjw_model
    labels, starts = [str(v) for v in model.joint_label], model.joint_qd_start.numpy()
    to_newton, dofadr = solver.mjc_dof_to_newton_dof.numpy()[0], mjw.jnt_dofadr.numpy()

    def name(jnt):
        return labels[int(np.searchsorted(starts, int(to_newton[dofadr[jnt]]), side="right")) - 1]

    kinds, first, second = mjw.eq_type.numpy(), mjw.eq_obj1id.numpy(), mjw.eq_obj2id.numpy()
    raw = mjw.eq_data.numpy()
    active, data = solver.mjw_data.eq_active.numpy()[0], raw.reshape(-1, len(kinds), raw.shape[-1])[0]
    return [(name(a), name(b), round(float(data[e, 1]), 6)) for e, (k, a, b) in enumerate(zip(kinds, first, second))
            if k == int(EqType.JOINT) and active[e]]


def test_mimic_group_is_capped_as_one_through_its_leader(monkeypatch):
    wp = pytest.importorskip("warp")
    newton = pytest.importorskip("newton")
    from newton.solvers import SolverMuJoCo

    from realm.sim.newton_velocity_limit import covered, install_newton_velocity_limits

    solver0, free = _run_mimic(newton, wp)
    assert _mimic_rows(solver0) == [("follower", "leader", -0.5)]   # one group: the follower on the leader
    assert free[-1, 0] > 2.5                                   # uncapped: runs through both caps
    monkeypatch.setattr(SolverMuJoCo, "_mujoco_warp_step", SolverMuJoCo._mujoco_warp_step)
    monkeypatch.setattr(SolverMuJoCo, "__init__", SolverMuJoCo.__init__)
    install_newton_velocity_limits()
    # REALM_NEWTON_VLIMIT_MIMIC=exempt (A/B): the group runs as uncapped
    monkeypatch.setenv("REALM_NEWTON_VLIMIT_MIMIC", "exempt")
    exempt_solver, exempt = _run_mimic(newton, wp)
    np.testing.assert_array_equal(exempt, free)
    assert not covered(exempt_solver, 0) and not covered(exempt_solver, 1)
    monkeypatch.delenv("REALM_NEWTON_VLIMIT_MIMIC")
    solver, capped = _run_mimic(newton, wp)    # default: capped through the leader
    # follower cap 0.8 at gear -0.5 binds first: the leader is held at 1.6 so the follower runs at -0.8
    np.testing.assert_allclose(capped[-20:, 0], 1.6, rtol=1e-5)
    np.testing.assert_allclose(capped[-20:, 1], -0.8, rtol=1e-3)
    # the leader never exceeds its scaled target; the follower follows through the (soft) equality and
    # overshoots its own cap transiently when the leader is stopped (measured 0.915 against 0.8)
    assert np.abs(capped[:, 0]).max() <= 1.6 * (1 + 1e-5) and np.abs(capped[:, 1]).max() <= 0.8 * 1.2
    np.testing.assert_array_equal(capped[:, 2], free[:, 2])   # the independent joint is untouched
    assert covered(solver, 0) and covered(solver, 1)
    # a looser follower cap: the leader's own cap binds, the follower follows at its gearing
    _, loose = _run_mimic(newton, wp, follower_limit=5.0)
    np.testing.assert_allclose(loose[-20:, 0], 2.0, rtol=1e-5)
    np.testing.assert_allclose(loose[-20:, 1], -1.0, rtol=1e-3)
