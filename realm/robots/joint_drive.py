"""The shared robots as the env drives them (a :class:`Manipulator`): canonical action vectors to joint position
targets through the robot's ``JointLayout`` after its ``ActionDelay``; on Newton every joint's target slewed at its
velocity limit per substep (MuJoCo-Warp has none). Moved from ``TaskEnv`` (d2 commit 5).
"""
from __future__ import annotations

from realm.robots.joints import finite_actions
from realm.robots.manipulator import Manipulator
from realm.sim.arrays import T, slew_step
from realm.sim.step_rules import slew_rate


class JointDrive(Manipulator):
    """Joint position targets of a shared-suite robot over the scene handles ``h`` (``joint_layout``, ``delay``);
    ``slews``: the preset slews targets (``Backend.slews_targets``); ``limits``: the (N, J) velocity limits, read once
    by the env. ``torch`` is the env's (this module stays host-importable)."""

    _slew_goal = None

    def __init__(self, h, slews: bool, physics_hz: float, limits, torch):
        self.art, self.layout, self.delay = h.robot, h.joint_layout, h.delay
        self.slews, self.physics_hz, self._limits, self._torch = slews, physics_hz, limits, torch

    def joint_targets(self, policy_vectors):
        "(N, J) targets: the default joint positions, the layout's joints from the delayed canonical vectors."
        torch = self._torch
        q = T(self.art.data.default_joint_pos).clone()
        q[:, self.layout.target_ids] = torch.as_tensor(
            self.layout.targets(self.delay.apply(policy_vectors)), device=q.device, dtype=q.dtype)
        return q

    def action_targets(self, actions):
        return self.joint_targets(finite_actions(actions))

    def reset(self, q):
        "A new episode at the targets ``q`` (written by the reset): the slew starts there."
        if self.slews:
            self._slew_cmd = q.clone()

    def park(self, targets, ids, q):
        "``targets`` with the parked envs ``ids`` at the joint positions ``q`` (and their slew there)."
        targets = targets.clone()
        targets[ids] = q
        if self._slew_goal is not None:
            self._slew_cmd[ids] = q
        return targets

    def command(self, targets):
        """Joint position targets; on Newton slewed at each joint's velocity limit per substep (MJWarp has none)."""
        if not self.slews:
            self.art.set_joint_position_target_index(target=targets)
            return
        self._slew_goal = targets
        if not hasattr(self, "_slew_rate"):
            limits = self._torch.as_tensor(self._limits, dtype=targets.dtype, device=targets.device)  # exact
            self._slew_rate = slew_rate(limits, self.physics_hz)

    hold = command

    def substep_control(self, i):
        "Substep control: every joint's target one slew step toward its goal (Newton)."
        if self._slew_goal is None:
            return
        self._slew_cmd = slew_step(self._slew_goal, self._slew_cmd, self._slew_rate)
        self.art.set_joint_position_target_index(target=self._slew_cmd)
