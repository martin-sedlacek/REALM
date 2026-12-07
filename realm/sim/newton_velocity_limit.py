"""Enforce joint velocity limits on Newton as PhysX's ``maxJointVelocity`` does; bit-identical when no DOF is over its cap."""
from __future__ import annotations

import functools

import numpy as np
import warp as wp
from mujoco_warp._src import smooth
from mujoco_warp._src import types as mjw_types
from mujoco_warp._src.types import EqType
from newton.solvers import SolverMuJoCo

from realm.config.engine import MIMIC_MODE, MIMIC_MODES, EngineSettings, settings_or_env  # noqa: F401
from realm.sim import solver_overflow
from realm.sim.newton_dense_limit import index_range_refusal, require_dense_nv
from realm.sim.newton_math import MIMIC_EXEMPT, MIMIC_GROUP, MJ_HINGE, MJ_SLIDE, velocity_limit_covered

_EQ_JOINT = wp.constant(int(EqType.JOINT))
_MJ_SLIDE = wp.constant(MJ_SLIDE)
_MJ_HINGE = wp.constant(MJ_HINGE)
_MIMIC_EXEMPT = wp.constant(MIMIC_EXEMPT)
_MIMIC_GROUP = wp.constant(MIMIC_GROUP)
#: mujoco_warp's eq_data row type (mjNEQDATA): vec12 in MuJoCo-Warp 3.17, vec11 in 3.12; the gear reads its first five.
_EqRow = getattr(mjw_types, "vec12", None) or mjw_types.vec11
#: Jacobi passes after the first M^-1 solve; the residual on targeted DOFs is then set without reaction.
REFINE_PASSES = 1
#: Newton joint types the cap covers (newton.JointType PRISMATIC, REVOLUTE, D6) and the kinematic body flag.
_CAPPED_JOINT_TYPES = (0, 1, 6)
_KINEMATIC_BODY = 2


@wp.func
def _gear(c: _EqRow, dif: wp.float32) -> wp.float32:
    # a port of realm.sim.newton_math.equality_gear
    return c[1] + dif * (2.0 * c[2] + dif * (3.0 * c[3] + dif * 4.0 * c[4]))


@wp.kernel
def _targets(
    jnt_type: wp.array[wp.int32], jnt_qposadr: wp.array[wp.int32], jnt_dofadr: wp.array[wp.int32],
    eq_type: wp.array[wp.int32], eq_obj1id: wp.array[wp.int32], eq_obj2id: wp.array[wp.int32],
    eq_data: wp.array2d[_EqRow], eq_active: wp.array2d[bool], qpos0: wp.array2d[wp.float32],
    invweight0: wp.array2d[wp.float32], dof_to_newton: wp.array2d[wp.int32], limit: wp.array[wp.float32],
    qpos: wp.array2d[wp.float32], qvel: wp.array2d[wp.float32],
    target: wp.array2d[wp.float32], marked: wp.array2d[wp.int32], impulse: wp.array2d[wp.float32],
    any_marked: wp.array[wp.int32], clamps: wp.array[wp.int32], mode: int,
):
    """One thread per (world, MuJoCo joint): target a lone joint over its cap or a group's leader; port of velocity_targets."""
    world, jnt = wp.tid()
    kind = jnt_type[jnt]
    if kind != _MJ_SLIDE and kind != _MJ_HINGE:
        return
    leader = bool(False)
    for e in range(eq_type.shape[0]):
        if eq_type[e] == _EQ_JOINT and eq_active[world, e]:
            if eq_obj1id[e] == jnt:
                return
            if eq_obj2id[e] == jnt:
                leader = True
    if leader and mode == _MIMIC_EXEMPT:
        return
    d_l = jnt_dofadr[jnt]
    n_l = dof_to_newton[world, d_l]
    if n_l < 0:
        return
    w0 = world % invweight0.shape[0]
    v = qvel[world, d_l]
    cap = limit[n_l]
    over = bool(False)
    scale = float(1.0)
    if wp.abs(v) > cap:
        over = True
        scale = cap / wp.abs(v)
    dif = qpos[world, jnt_qposadr[jnt]] - qpos0[world % qpos0.shape[0], jnt_qposadr[jnt]]
    if leader:
        for e in range(eq_type.shape[0]):
            if eq_type[e] == _EQ_JOINT and eq_active[world, e] and eq_obj2id[e] == jnt:
                gear = _gear(eq_data[world % eq_data.shape[0], e], dif)
                n_f = dof_to_newton[world, jnt_dofadr[eq_obj1id[e]]]
                if n_f >= 0:
                    cap_f = limit[n_f]
                    coupled = wp.abs(gear * v)
                    if wp.abs(qvel[world, jnt_dofadr[eq_obj1id[e]]]) > cap_f or coupled > cap_f:
                        over = True
                    if coupled > cap_f:
                        scale = wp.min(scale, cap_f / coupled)
    if not over:
        return
    v_new = scale * v
    target[world, d_l] = v_new
    marked[world, d_l] = 1
    impulse[world, d_l] = (v_new - v) / invweight0[w0, d_l]
    any_marked[0] = 1
    if leader and mode == _MIMIC_GROUP:
        # every follower to its coupled speed at the leader's new speed, in the same impulse solve
        for e in range(eq_type.shape[0]):
            if eq_type[e] == _EQ_JOINT and eq_active[world, e] and eq_obj2id[e] == jnt:
                gear = _gear(eq_data[world % eq_data.shape[0], e], dif)
                d_f = jnt_dofadr[eq_obj1id[e]]
                target[world, d_f] = gear * v_new
                marked[world, d_f] = 1
                impulse[world, d_f] = (gear * v_new - qvel[world, d_f]) / invweight0[w0, d_f]
    if clamps:
        wp.atomic_add(clamps, n_l, 1)


@wp.kernel
def _apply(
    dof_jntid: wp.array[wp.int32], jnt_type: wp.array[wp.int32], jnt_qposadr: wp.array[wp.int32],
    jnt_dofadr: wp.array[wp.int32], timestep: wp.array[wp.float32], target: wp.array2d[wp.float32],
    marked: wp.array2d[wp.int32], dv: wp.array2d[wp.float32], qpos: wp.array2d[wp.float32],
    qvel: wp.array2d[wp.float32],
):
    """qvel += M^-1 f, then the targeted DOFs exactly at their targets; slide / hinge positions advanced."""
    world, dof = wp.tid()
    old = qvel[world, dof]
    new = old + dv[world, dof]
    if marked[world, dof] != 0:
        new = target[world, dof]
    if new == old:
        return
    qvel[world, dof] = new
    jnt = dof_jntid[dof]
    kind = jnt_type[jnt]
    if kind == _MJ_SLIDE or kind == _MJ_HINGE:
        q = jnt_qposadr[jnt] + dof - jnt_dofadr[jnt]
        qpos[world, q] = qpos[world, q] + timestep[world % timestep.shape[0]] * (new - old)


@wp.kernel
def _refine(
    target: wp.array2d[wp.float32], marked: wp.array2d[wp.int32], qvel: wp.array2d[wp.float32],
    dv: wp.array2d[wp.float32], impulse: wp.array2d[wp.float32],
):
    """One Jacobi pass on the targeted DOFs: residual over each DOF's effective inverse inertia from the last solve."""
    world, dof = wp.tid()
    if marked[world, dof] == 0:
        return
    f = impulse[world, dof]
    d = dv[world, dof]
    if f == 0.0 or d / f <= 0.0:
        return
    impulse[world, dof] = f + (target[world, dof] - qvel[world, dof] - d) * f / d


@wp.kernel
def _count_overflow(
    nefc: wp.array[wp.int32], nacon: wp.array[wp.int32], njmax: int, naconmax: int,
    nefc_peak: wp.array[wp.int32], nefc_over: wp.array[wp.int32], nacon_peak: wp.array[wp.int32],
    nacon_over: wp.array[wp.int32],
):
    """One thread per world, after a step: its nefc high-water and substeps over njmax; world 0 also the contacts
    (realm/sim/solver_overflow.py). Device only: read once per wave."""
    world = wp.tid()
    n = nefc[world]
    wp.atomic_max(nefc_peak, world, n)
    if n > njmax:
        wp.atomic_add(nefc_over, world, 1)
    if world == 0:
        c = nacon[0]
        wp.atomic_max(nacon_peak, 0, c)
        if c > naconmax:
            wp.atomic_add(nacon_over, 0, 1)


def count_overflow(solver) -> None:
    "Accumulate the step's constraint and contact counts (inside the step's graph; no host read)."
    if getattr(solver, "realm_nefc_peak", None) is None:
        _scratch(solver)        # solvers built before the install (tests); production allocates in __init__
    data = solver.mjw_data
    wp.launch(_count_overflow, dim=data.nworld,
              inputs=[data.nefc, data.nacon, int(data.njmax), int(data.naconmax), solver.realm_nefc_peak,
                      solver.realm_nefc_over, solver.realm_nacon_peak, solver.realm_nacon_over],
              device=solver.model.device)


def _register_overflow(solver) -> None:
    "This solver is the one solver_overflow reads (zeroed per wave, read at its end)."
    arrays = (solver.realm_nefc_peak, solver.realm_nefc_over, solver.realm_nacon_peak, solver.realm_nacon_over)

    def zero():
        for a in arrays:
            a.zero_()

    def counters():
        data = solver.mjw_data
        peak, over, cpeak, cover = (a.numpy() for a in arrays)
        return solver_overflow.Counters(peak, over, int(cpeak[0]), int(cover[0]), int(data.njmax),
                                        int(data.naconmax))

    solver_overflow.register(zero, counters)


def _scratch(solver):
    "Per-solver work arrays (nworld, nv), allocated with the solver (never inside a capture)."
    shape = (solver.mjw_data.nworld, solver.mjw_model.nv)
    device = solver.model.device
    solver.realm_vl_target = wp.zeros(shape, dtype=wp.float32, device=device)
    solver.realm_vl_marked = wp.zeros(shape, dtype=wp.int32, device=device)
    solver.realm_vl_impulse = wp.zeros(shape, dtype=wp.float32, device=device)
    solver.realm_vl_dv = wp.zeros(shape, dtype=wp.float32, device=device)
    solver.realm_vl_any = wp.zeros(1, dtype=wp.int32, device=device)
    solver.realm_nefc_peak = wp.zeros(solver.mjw_data.nworld, dtype=wp.int32, device=device)
    solver.realm_nefc_over = wp.zeros(solver.mjw_data.nworld, dtype=wp.int32, device=device)
    solver.realm_nacon_peak = wp.zeros(1, dtype=wp.int32, device=device)
    solver.realm_nacon_over = wp.zeros(1, dtype=wp.int32, device=device)
    _register_overflow(solver)


#: How a mimic group is capped (``REALM_NEWTON_VLIMIT_MIMIC``): ``leader`` (default; a Robotiq closes slightly lopsided),
#: ``exempt`` (not capped here; mirrored close) or ``group`` (followers targeted too; pushes the arm off its pose).


def mimic_mode(settings: EngineSettings | None = None) -> str:
    "The mimic-group mode in effect (``REALM_NEWTON_VLIMIT_MIMIC``, validated by :class:`EngineSettings`)."
    return settings_or_env(settings).newton_vlimit_mimic


def limit_joint_velocities(solver) -> None:
    """Targets, M^-1 impulse and apply over MuJoCo-Warp's post-integration state, all worlds."""
    if getattr(solver, "realm_vl_dv", None) is None:
        _scratch(solver)        # solvers built before the install (tests); production allocates in __init__
    model, data, mjw = solver.model, solver.mjw_data, solver.mjw_model
    solver.realm_vl_marked.zero_()
    solver.realm_vl_impulse.zero_()
    solver.realm_vl_any.zero_()
    wp.launch(
        _targets, dim=(data.nworld, mjw.njnt),
        inputs=[mjw.jnt_type, mjw.jnt_qposadr, mjw.jnt_dofadr, mjw.eq_type, mjw.eq_obj1id, mjw.eq_obj2id,
                mjw.eq_data, data.eq_active, mjw.qpos0, mjw.dof_invweight0, solver.mjc_dof_to_newton_dof,
                model.joint_velocity_limit, data.qpos, data.qvel, solver.realm_vl_target, solver.realm_vl_marked,
                solver.realm_vl_impulse, solver.realm_vl_any, getattr(solver, "realm_velocity_clamps", None),
                MIMIC_MODES.index(mimic_mode())],
        device=model.device,
    )

    def impulse_and_apply():
        smooth.solve_m(mjw, data, solver.realm_vl_dv, solver.realm_vl_impulse)
        for _ in range(REFINE_PASSES):
            wp.launch(_refine, dim=(data.nworld, mjw.nv),
                      inputs=[solver.realm_vl_target, solver.realm_vl_marked, data.qvel, solver.realm_vl_dv,
                              solver.realm_vl_impulse], device=model.device)
            smooth.solve_m(mjw, data, solver.realm_vl_dv, solver.realm_vl_impulse)
        wp.launch(
            _apply, dim=(data.nworld, mjw.nv),
            inputs=[mjw.dof_jntid, mjw.jnt_type, mjw.jnt_qposadr, mjw.jnt_dofadr, mjw.opt.timestep,
                    solver.realm_vl_target, solver.realm_vl_marked, solver.realm_vl_dv, data.qpos, data.qvel],
            device=model.device,
        )

    # a conditional graph node: the solves run only on ticks where some DOF is over its cap
    wp.capture_if(solver.realm_vl_any, on_true=impulse_and_apply)


def install_newton_velocity_limits() -> None:
    """Wrap ``SolverMuJoCo._mujoco_warp_step`` (solver_mujoco.py:4152) once per process; MuJoCo-Warp path only.
    Its ``__init__`` wrapper also checks the dense-Jacobian DOF limit before the model is converted, and the step
    names Warp's int32 overflow of the deterministic workspace (realm/sim/newton_dense_limit.py)."""
    original = SolverMuJoCo._mujoco_warp_step
    if getattr(original, "_realm_velocity_limit", False):
        return

    def _mujoco_warp_step(self):
        try:
            original(self)
        except ValueError as exc:   # under --deterministic: Warp's int32 overflow, named (newton_dense_limit.py)
            refusal = index_range_refusal(exc, getattr(self, "_realm_jacobian", None), self.mjw_model.nv,
                                          self.model.world_count)
            if refusal is None:
                raise
            raise refusal from None
        count_overflow(self)
        limit_joint_velocities(self)

    _mujoco_warp_step._realm_velocity_limit = True
    _mujoco_warp_step.__wrapped__ = original
    SolverMuJoCo._mujoco_warp_step = _mujoco_warp_step

    init = SolverMuJoCo.__init__

    @functools.wraps(init)        # Isaac Lab reads the solver cfg fields from this signature
    def __init__(self, *args, **kwargs):
        # The dense-Jacobian DOF limit first: a named refusal instead of put_model's (realm/sim/newton_dense_limit.py).
        require_dense_nv(args[0] if args else kwargs["model"], kwargs.get("jacobian"))
        self._realm_jacobian = kwargs.get("jacobian")
        init(self, *args, **kwargs)
        if not getattr(self, "use_mujoco_cpu", False):
            _scratch(self)

    SolverMuJoCo.__init__ = __init__


def enforced(solver) -> bool:
    "Whether ``solver``'s step clamps joint velocities (the patch above is installed and on its GPU path)."
    return (not getattr(solver, "use_mujoco_cpu", False)
            and getattr(type(solver)._mujoco_warp_step, "_realm_velocity_limit", False))


def covered(solver, joint: int) -> bool:
    """Whether the kernels cap Newton joint ``joint`` (host read, never inside capture): newton_math.velocity_limit_covered."""
    model, mjw = solver.model, solver.mjw_model
    local = joint % (model.joint_count // solver.mjw_data.nworld)
    if not (int(model.joint_type.numpy()[joint]) in _CAPPED_JOINT_TYPES and int(solver.mj_q_start.numpy()[local]) >= 0
            and not int(model.body_flags.numpy()[int(model.joint_child.numpy()[joint])]) & _KINEMATIC_BODY):
        return False
    dofs = int(solver.mj_qd_start.numpy()[local]) + np.arange(int(model.joint_dof_dim.numpy()[joint].sum()))
    kind, first, second = mjw.eq_type.numpy(), mjw.eq_obj1id.numpy(), mjw.eq_obj2id.numpy()
    rows = [(a, b) for k, a, b in zip(kind, first, second) if k == int(EqType.JOINT)]
    return velocity_limit_covered(True, dofs, rows, mjw.jnt_dofadr.numpy(), mimic_mode() == "exempt")
