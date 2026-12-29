"""DROID's Franka as the env drives it: the action map, the impedance law every substep, the EE modes' IK, the
Newton gripper slew and the warm-up."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm.environments.env_logic import checked_read, ee_resolve_substeps, set_gripper_target
from realm.robots.droid_control import DroidController
from realm.robots.ee_control import EEControl
from realm.sim.arrays import slew_step


def finite_actions(actions) -> np.ndarray:
    """``actions`` as a float64 array; a NaN or infinite entry is refused (ValueError)."""
    actions = np.asarray(actions, dtype=np.float64)
    if not np.isfinite(actions).all():
        rows = sorted({int(r) for r in np.argwhere(~np.isfinite(actions))[:, 0]}) if actions.ndim > 1 else [0]
        raise ValueError(f"non-finite action (NaN or inf) in row(s) {rows}")
    return actions


class DroidFranka:
    """The Franka of a DROID wave over its scene ``handles``: joint (8 values) or EE (7) commands, gripper
    {1 open, -1 closed}. ``torch`` is the env's (this module stays host-importable).

    What the env drives: ``action_targets(actions)`` (this step's targets from the driver's (N, A) actions),
    ``park(targets, ids, q)``, ``command(targets)``, ``hold(q)`` (the reset's settle), ``reset(q)`` (a new episode
    at the joints the reset wrote), ``after_settle()``, ``warmup_actions(hold_q)``, ``substep_control(i)``,
    ``take_faults()`` and ``close()``."""

    #: Default episode at every entry point (realm.run.run_config.entry_defaults): control steps, actions per query.
    max_steps = 500
    horizon = 8
    # Newton gripper slew state (set by command, cleared by reset); class defaults so a partially built env steps.
    _gripper_goal = _gripper_cmd = None
    _gripper_rate = 0.0

    def __init__(self, handles, robot_spec, num_envs: int, timings, torch):
        self.handles, self.definition, self.num_envs = handles, handles.definition, num_envs
        self.timings, self._torch = timings, torch
        self.control = robot_spec.control
        self.ee_control = robot_spec.control != "joint"
        self.num_arm_joints = self.definition.num_arm_joints
        self.warmup_steps = self.definition.warmup_steps
        self._resolve = ee_resolve_substeps(handles.dt, handles.decimation)   # pure: the substeps an EE mode re-solves at
        self._uses_impedance = (self.num_arm_joints == 7 and self.definition.name == "DROID")
        self._controller = (DroidController(handles.robot, handles.arm_joint_ids, handles.ee_body_id,
                                            compensate=not self.ee_control, timings=timings)
                            if self._uses_impedance else None)
        self._arm_target = None
        self._ee_command = None
        self._ee = None
        #: (env ids, held arm joint positions) of the parked envs during a step; None when none is parked.
        self.parked_arm = None
        if self.ee_control:
            if not self._uses_impedance:
                raise NotImplementedError(f"{self.definition.name} supports --control joint only (got {robot_spec.control!r})")
            self._ee = EEControl(handles.robot, handles.arm_joint_ids, handles.ee_body_id, robot_spec.control, num_envs,
                                 handles.device, height_offset=robot_spec.ee_height_offset, ee_quat=self.definition.ee_quat)
            self._ee_faults = np.zeros(num_envs, bool)

    @property
    def action_dim(self) -> int:
        return 7 if self.ee_control else self.definition.num_arm_joints + 1

    def reset(self, q):
        "A new episode held at the joint positions ``q`` (N, J): the arm target, no EE command, no gripper slew."
        self.parked_arm = None
        self._arm_target = q[:, self.handles.arm_joint_ids].clone()
        self._ee_command = None
        self._gripper_goal, self._gripper_cmd = None, None

    def after_settle(self):
        "The reset's settle is over: the IK worker starts from the settled state."
        if self._ee is not None:
            self._ee.reset()

    def take_faults(self):
        "(N,) envs whose EE-mode read or IK input was not finite since the last call; None in joint mode."
        if self._ee is None:
            return None
        faults, self._ee_faults = self._ee_faults, np.zeros(self.num_envs, bool)
        return faults

    def action_targets(self, actions):
        "(arm targets (N, 7), gripper targets (N, 1)) of a step's ``actions``."
        handles = self.handles
        torch = self._torch
        actions = finite_actions(actions)
        width = self.action_dim
        if actions.shape != (self.num_envs, width):
            raise ValueError(f"actions must have shape ({self.num_envs}, {width}), got {actions.shape}")
        if self.ee_control:
            self._ee_command = actions[:, :6]
            arm_targets = self._ee_targets()
        else:
            arm_targets = torch.as_tensor(actions[:, :self.definition.num_arm_joints],
                                          dtype=torch.float32, device=handles.device)
        gripper = torch.tensor([[self.definition.gripper_target(a)] for a in actions[:, -1]],
                               dtype=torch.float32, device=handles.device)
        self.parked_arm = None
        return arm_targets, gripper

    def park(self, targets, ids, q):
        "The parked envs ``ids`` hold the joint positions ``q`` this step: their arm rows and gripper rows."
        self.parked_arm = (ids, q[:, self.handles.arm_joint_ids])
        targets[1][ids, 0] = q[:, self.handles.gripper_joint_id]
        return targets

    def hold(self, q):
        "Position targets = ``q`` for every joint (the settle's hold)."
        self.handles.robot.set_joint_position_target_index(target=q)

    def command(self, targets):
        "This step's targets: the arm's (parked rows held), the gripper's (slewed per substep on Newton)."
        handles = self.handles
        arm_targets, gripper = targets
        self._arm_target = self._held(arm_targets)
        if handles.preset.slews_targets:
            # Unslewed, the Robotiq snaps in one MuJoCo-Warp substep and kicks a held object away.
            self._gripper_goal = gripper
            if self._gripper_cmd is None:
                self._gripper_cmd = gripper.clone()
                limit = handles.robot.data.joint_vel_limits.torch[0, handles.gripper_joint_id]
                self._gripper_rate = float(limit) * handles.dt
            if self.parked_arm is not None:
                self._gripper_cmd[self.parked_arm[0]] = gripper[self.parked_arm[0]]
        else:
            set_gripper_target(handles, gripper)

    def substep_control(self, i):
        "Substep ``i``: EE modes re-solve on every 120 Hz tick after the first; the impedance law; the gripper slew."
        handles = self.handles
        if self._ee_command is not None and i in self._resolve:
            self._arm_target = self._held(self._ee_targets())
        if self._controller is not None:
            self._controller.apply(self._arm_target)
        else:
            handles.robot.set_joint_position_target_index(target=self._arm_target, joint_ids=handles.arm_joint_ids)
        if self._gripper_goal is not None:
            self._gripper_cmd = slew_step(self._gripper_goal, self._gripper_cmd, self._gripper_rate)
            set_gripper_target(handles, self._gripper_cmd)

    def warmup_actions(self, hold_q) -> list:
        """The warm-up's commands: per step the hold command (EE: the pose after the settle; joint: ``hold_q``'s arm),
        gripper closed, then open (the definition's ``warmup_gripper``, REALM: +1 open, -1 closed)."""
        base = self._warmup_ee_cmd() if self.ee_control else hold_q[:, self.handles.arm_joint_ids].cpu().numpy()
        return [np.concatenate([base, np.full((self.num_envs, 1), self.definition.warmup_gripper(t))], axis=1)
                for t in range(self.warmup_steps)]

    def close(self):
        if self._ee is not None:
            self._ee.close()
        if self._controller is not None:
            self._controller.close()
        self._ee = None
        self._controller = None
        self._arm_target = None
        self._ee_command = None

    def _warmup_ee_cmd(self):
        if self.control == "ee_delta":
            return np.zeros((self.num_envs, 6))
        pos, quat = self._ee_pose()
        rpy = Rotation.from_quat(quat).as_euler("xyz")
        cmd = np.concatenate([pos, rpy], axis=1)
        cmd[:, 2] -= self._ee.height_offset
        return cmd

    def _ee_targets(self):
        "The EE-mode arm targets for ``_ee_command``; an env whose joint state read was not finite joins ``_ee_faults``."
        targets, faults = self._ee.joint_targets(self._ee_command, *self._ee_pose())
        self._ee_faults |= faults
        return targets

    def _held(self, arm_targets):
        "``arm_targets`` with the parked envs' rows at their held joint positions."
        if self.parked_arm is None:
            return arm_targets
        ids, q = self.parked_arm
        arm_targets = arm_targets.clone()
        arm_targets[ids] = q
        return arm_targets

    def _ee_pose(self):
        """The EE frame pose in the root frame (EE modes), read through ``checked_read``; a faulted env joins
``pose_faults`` at the next state refresh."""
        position, quat = self._ee.ee_link_pose_in_root()
        read, faults = checked_read({"body_pos": position[:, None], "body_quat": quat[:, None]}, [0], ())
        self._ee_faults |= faults
        return read["body_pos"][:, 0], self.definition.ee_quat(read["body_quat"][:, 0])
