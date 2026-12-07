"""Gravity compensation of robot articulations on Steel (track S; used by ``realm.sim.newton_steel``).

REALM spawns DROID, G1 and YAM with gravity-free links (``physxRigidBody:disableGravity`` on PhysX,
``mjc:gravcomp`` on MuJoCo-Warp). Steel honours neither (measured on Newton 1.8.0 and skild-ai/newton@baffc2abb2),
so the robot's own controller carries its weight, as on the real arms: every substep the generalised gravity force
``g(q)`` of the selected articulations, from Newton's own inverse dynamics (``newton.eval_inverse_dynamics_passive``,
``g(q) = dU/dq``, the joint force that holds the tree static), is added to the controller's joint force.

Effort limits: the motor limit is on the total torque, so ``controller + g(q)`` is clipped to
``Model.joint_effort_limit`` on the compensated DOFs (DROID's impedance law already clips after its compensation term,
``droid_control.impedance_effort``). A PD drive solved inside Steel (``drive_mode="rows"``) is clamped separately by
Steel; its limit is not reduced by ``|g(q)|`` here (see the effort-limit margins in the wiki).

Everything stays on the device and is CUDA-graph capturable: no host read inside :meth:`apply`.
"""
from __future__ import annotations

import newton
import numpy as np
import warp as wp


@wp.kernel
def _add_clipped(base: wp.array(dtype=wp.float32), g: wp.array(dtype=wp.float32),
                 compensated: wp.array(dtype=wp.int32), limit: wp.array(dtype=wp.float32),
                 clip: int, out: wp.array(dtype=wp.float32)):
    i = wp.tid()
    f = base[i]
    if compensated[i] != 0:
        f = f + g[i]
        if clip != 0:
            lim = limit[i]
            f = wp.clamp(f, -lim, lim)
    out[i] = f


class SteelGravityCompensation:
    """``g(q)`` of the robot articulations, added to ``joint_f`` every substep.

    ``articulations``: indices of the articulations to compensate (the robots); None: every articulation.
    Task objects stay out: a held object keeps its weight, as in reality and as under MuJoCo-Warp's gravcomp,
    which is authored on robot links only.
    """

    def __init__(self, model, articulations=None, clip_to_effort_limit: bool = True):
        self.model = model
        device = model.device
        count = int(model.articulation_count)
        mask = np.zeros(count, dtype=bool)
        mask[list(range(count)) if articulations is None else list(articulations)] = True
        self.mask = wp.array(mask, dtype=wp.bool, device=device)
        dofs = np.zeros(int(model.joint_dof_count), dtype=np.int32)
        start = model.articulation_start.numpy()
        qd_start = model.joint_qd_start.numpy()
        for a in np.flatnonzero(mask):
            j0, j1 = int(start[a]), int(start[a + 1])
            dofs[int(qd_start[j0]):int(qd_start[j1])] = 1
        self.compensated = wp.array(dofs, dtype=wp.int32, device=device)
        self.gravity_force = wp.zeros(int(model.joint_dof_count), dtype=wp.float32, device=device)
        self.clip = int(bool(clip_to_effort_limit))
        self.articulation_count = int(mask.sum())

    @classmethod
    def from_gravcomp(cls, model, clip_to_effort_limit: bool = True):
        """Compensation of every articulation with a gravity-compensated body (``mjc:gravcomp`` > 0, which REALM
        authors on its gravity-free robot links), or None when there is none (all bodies feel gravity)."""
        gravcomp = getattr(getattr(model, "mujoco", None), "gravcomp", None)
        if gravcomp is None or not int(model.articulation_count):
            return None
        comp = gravcomp.numpy() > 0
        if not comp.any():
            return None
        start, child = model.articulation_start.numpy(), model.joint_child.numpy()
        selected = [a for a in range(int(model.articulation_count))
                    if comp[child[int(start[a]):int(start[a + 1])]].any()]
        return cls(model, selected, clip_to_effort_limit) if selected else None

    def evaluate(self, state):
        """``g(q)`` of ``state`` into :attr:`gravity_force` (``state.body_q`` must match ``joint_q``; Steel's
        ``state_out`` does)."""
        newton.eval_inverse_dynamics_passive(self.model, state, gravity_force=self.gravity_force, mask=self.mask)
        return self.gravity_force

    def apply(self, state, base_joint_f, control):
        """``control.joint_f = clip(base_joint_f + g(q))`` on the compensated DOFs, ``base_joint_f`` elsewhere.

        Call before every ``solver.step`` (every substep), with ``base_joint_f`` the controller's force for the
        tick (zeros for a pure PD robot)."""
        self.evaluate(state)
        wp.launch(_add_clipped, dim=self.gravity_force.shape[0], device=self.model.device,
                  inputs=[base_joint_f, self.gravity_force, self.compensated, self.model.joint_effort_limit,
                          self.clip, control.joint_f])
