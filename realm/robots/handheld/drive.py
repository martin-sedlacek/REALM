"""The handheld pair as the env drives it (a :class:`realm.robots.manipulator.Manipulator`), on both engines.

A canonical action is per side ``[x, y, z, yaw, pitch, roll, opening fraction]`` (the chain joint values of an
absolute REALM TCP target in the torso frame, and the jaw opening's fraction of the stroke); the policy client writes
it from the dataset's TCP pose and opening in metres. Each physics substep the hand's :class:`PoseReference` moves
towards the target within the spec's limits and the chain joints get its joint values as position targets and their
rate as velocity targets; the fingers get the jaw map's values of the commanded opening less the squeeze offset,
slewed at the jaw's opening-rate limit. The same substep control runs on PhysX and Newton (no engine branch): the
chain needs its own reference shaping on both, so the shared ``JointDrive``'s Newton-only slew is not used.

``torch`` is the env's (this module stays host-importable); ``tests/test_handheld_drive.py`` runs it on numpy
stand-ins of the articulation.
"""
from __future__ import annotations

import numpy as np

from realm.robots.handheld.controller import HandReferences
from realm.robots.handheld.frames import joints_tcp
from realm.robots.handheld.jaw import JawModel
from realm.robots.joints import finite_actions
from realm.robots.manipulator import Manipulator
from realm.sim.arrays import T


def _numpy(tensor) -> np.ndarray:
    "A host float64 copy of a torch tensor, an Isaac Lab ProxyArray or an array."
    tensor = T(tensor)
    return np.array(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor, dtype=float)


class HandheldDrive(Manipulator):
    """Chain and finger targets of a :class:`realm.robots.handheld.robot.HandheldRobot` over the scene handles ``h``
    (``robot`` the articulation, ``delay``, ``wave.robot``); the signature is ``JointDrive``'s (``slews`` and
    ``limits`` are not used: the reference is shaped here on both engines)."""

    def __init__(self, h, slews: bool, physics_hz: float, limits, torch):
        self.art, self.delay, self.torch = h.robot, h.delay, torch
        robot = self.robot = h.wave.robot
        names = list(self.art.joint_names)
        self.sides = robot.sides
        self.chain_ids = np.array([[names.index(j) for j in robot.arm_joints[s]] for s in self.sides])
        self.finger_ids = np.array([[names.index(j) for j in robot.finger_joints[s]] for s in self.sides])
        self.columns = np.array([[robot.gripper_indices[k] - 6 + c for c in range(6)] for k in range(len(self.sides))])
        self.jaw = JawModel(robot.spec)
        self.dt = 1.0 / float(physics_hz)
        num_envs = int(T(self.art.data.default_joint_pos).shape[0])
        self.references = HandReferences(robot.spec.controller, self.dt, num_envs, self.sides)
        self.opening = np.zeros((num_envs, len(self.sides)))   # the slewed finger opening target [m]
        self._goal = None

    # --- canonical vectors -> joint goals ---------------------------------------------------------------------------

    def joint_goals(self, vectors) -> np.ndarray:
        "(N, J) joint goals of (N, A) canonical vectors: default positions, chain values, the jaw's finger targets."
        vectors = np.asarray(vectors, float)
        goals = _numpy(self.art.data.default_joint_pos).copy()
        for k, side in enumerate(self.sides):
            goals[:, self.chain_ids[k]] = vectors[:, self.columns[k]]
            fingers = self.jaw.joint_targets(self.jaw.target_opening(
                self.jaw.from_fraction(vectors[:, self.robot.gripper_indices[k]])))
            goals[:, self.finger_ids[k, 0]] = fingers["left"]
            goals[:, self.finger_ids[k, 1]] = fingers["right"]
        return goals

    def joint_targets(self, vectors):
        """(N, J) joint positions of (N, A) canonical vectors (the reset writes the start with it): the chain values,
        the fingers exactly at the opening (no squeeze offset)."""
        vectors = self.delay.apply(np.asarray(_numpy(vectors), float))
        goals = _numpy(self.art.data.default_joint_pos)
        for k in range(len(self.sides)):
            goals[:, self.chain_ids[k]] = vectors[:, self.columns[k]]
            fingers = self.jaw.joint_targets(self.jaw.from_fraction(vectors[:, self.robot.gripper_indices[k]]))
            goals[:, self.finger_ids[k, 0]], goals[:, self.finger_ids[k, 1]] = fingers["left"], fingers["right"]
        return self._tensor(goals)

    def action_targets(self, actions):
        goals = self.joint_goals(self.delay.apply(finite_actions(actions)))
        return self._tensor(goals)

    def _tensor(self, values):
        like = T(self.art.data.default_joint_pos)
        if self.torch is None:
            return np.asarray(values, float)
        return self.torch.as_tensor(np.asarray(values), device=like.device, dtype=like.dtype)

    # --- the episode ------------------------------------------------------------------------------------------------

    def _restart(self, q, ids=None):
        "References of envs ``ids`` (None: all) at rest at the joint positions ``q`` (N or len(ids), J)."
        q = _numpy(q)
        ids = np.arange(q.shape[0]) if ids is None else np.asarray(ids)
        chain = np.stack([q[:, self.chain_ids[k]] for k in range(len(self.sides))], axis=1)
        poses = [{side: joints_tcp(chain[n, k]) for k, side in enumerate(self.sides)} for n in range(len(ids))]
        self.references.reset(ids, poses, chain)
        for k in range(len(self.sides)):
            self.opening[ids, k] = self.jaw.opening(q[:, self.finger_ids[k, 0]])

    def reset(self, q):
        "A new episode at the joint positions ``q`` the reset wrote: every reference at rest there."
        self._restart(q)
        self._goal = None

    def hold(self, q):
        "The reset's settle: the joints held at ``q`` exactly (no shaping), velocity targets zero."
        self._restart(q)
        self._goal = _numpy(q)
        self._write(self._goal, np.zeros_like(self._goal))

    def park(self, targets, ids, q):
        "``targets`` with the parked envs ``ids`` held at ``q`` (their references restarted there)."
        targets = targets.clone() if hasattr(targets, "clone") else np.array(targets, float)
        targets[ids] = q
        self._restart(_numpy(q), _numpy(ids).astype(int).reshape(-1))
        return targets

    def command(self, targets):
        "This control step's joint goals; the substeps move the references towards them."
        self._goal = _numpy(targets)

    def substep_control(self, i):
        "One substep: chain references one step towards the goal pose, the finger opening slewed, targets written."
        if self._goal is None:
            return
        goal = self._goal
        targets = [{side: joints_tcp(goal[n, self.chain_ids[k]]) for k, side in enumerate(self.sides)}
                   for n in range(goal.shape[0])]
        q, rate = self.references.step(targets)
        positions, velocities = goal.copy(), np.zeros_like(goal)
        step = self.jaw.jaw.max_speed_m_s * self.dt
        for k in range(len(self.sides)):
            positions[:, self.chain_ids[k]] = q[:, k]
            velocities[:, self.chain_ids[k]] = rate[:, k]
            wanted = self.jaw.opening(goal[:, self.finger_ids[k, 0]])
            self.opening[:, k] += np.clip(wanted - self.opening[:, k], -step, step)
            fingers = self.jaw.joint_targets(self.opening[:, k])
            positions[:, self.finger_ids[k, 0]], positions[:, self.finger_ids[k, 1]] = fingers["left"], fingers["right"]
        self._write(positions, velocities)

    def _write(self, positions, velocities):
        # Isaac Lab 3.0.0: assets/articulation/base_articulation.py:1641 (position), :1718 (velocity targets).
        # VERIFY-IN-CONTAINER: velocity targets reach the implicit drives on PhysX and on MuJoCo-Warp.
        self.art.set_joint_position_target_index(target=self._tensor(positions))
        self.art.set_joint_velocity_target_index(target=self._tensor(velocities))
