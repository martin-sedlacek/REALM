"""DROID Cartesian targets through the original dm_robotics constrained velocity effector."""

from __future__ import annotations

import numpy as np

from realm.robots.droid_control import MAX_LIN_DELTA, MAX_ROT_DELTA, pose_deltas

EE_MODES = ("ee_absolute", "ee_delta")


class EEControl:
    def __init__(self, robot, arm_joint_ids, ee_body_id, mode, num_envs, device, height_offset=0.0,
                 ee_quat=None):
        from realm.robots.ik_worker import IKWorker, default_shards

        if mode not in EE_MODES:
            raise ValueError(f"unsupported EE mode {mode!r}")
        self.robot, self.arm_joint_ids, self.ee_body_id = robot, list(arm_joint_ids), ee_body_id
        self.mode, self.device, self.height_offset = mode, device, height_offset
        self.ee_quat = ee_quat or (lambda quat: quat)
        self.worker = IKWorker(num_envs, shards=default_shards(num_envs))

    _targets = None    # the last targets (N, 7): what a faulted env holds

    def reset(self):
        self.worker.reset()
        self._targets = None

    def ee_link_pose_in_root(self):
        """Host (position, xyzw quaternion) of the EE link in the robot root frame, as read (no EE offset)."""
        from isaaclab.utils.math import subtract_frame_transforms

        # Isaac Lab 3.0.0: utils/math.py:859; base_articulation_data.py:883.
        root = self.robot.data.root_pose_w.torch
        ee = self.robot.data.body_link_pose_w.torch[:, self.ee_body_id]
        position, quat = subtract_frame_transforms(root[:, :3], root[:, 3:7], ee[:, :3], ee[:, 3:7])
        return position.cpu().numpy(), quat.cpu().numpy()

    def ee_pose_in_root(self):
        """Host (position, xyzw quaternion) of the EE frame in the robot root frame (the step reads
``DroidFranka._ee_pose``)."""
        position, quat = self.ee_link_pose_in_root()
        return position, self.ee_quat(quat)

    def joint_targets(self, commands, position, quat):
        """(arm joint targets, (N,) faults) for ``commands`` from the EE frame pose (``position``, xyzw ``quat``) in
the root frame. An env whose joint state is non-finite is a fault: the IK worker gets zeros for it (its solver is
its own), and it keeps its last targets, zeros before any; that env ends PHYSICS_NAN."""
        import torch

        q = self.robot.data.joint_pos.torch[:, self.arm_joint_ids].cpu().numpy()
        qd = self.robot.data.joint_vel.torch[:, self.arm_joint_ids].cpu().numpy()
        faults = ~(np.isfinite(q).all(axis=1) & np.isfinite(qd).all(axis=1))
        commands = np.array(commands, float)
        if self.mode == "ee_absolute":
            commands[:, 2] += self.height_offset
        velocity = pose_deltas(commands, position, quat, self.mode) / np.array([MAX_LIN_DELTA] * 3 + [MAX_ROT_DELTA] * 3)
        if faults.any():
            q, qd, velocity = (np.where(faults[:, None], 0.0, value) for value in (q, qd, velocity))
        targets = q + self.worker.solve(q, qd, velocity)
        if faults.any():
            held = np.zeros_like(targets) if self._targets is None else self._targets
            targets[faults] = held[faults]
        self._targets = targets
        # VERIFY-IN-CONTAINER: dm effector frame, link offset and command tracking on both backends.
        return torch.as_tensor(targets, dtype=torch.float32, device=self.device), faults

    def close(self):
        self.worker.close()
