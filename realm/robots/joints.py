"""Canonical joint actions mapped by name, independent of articulation DOF order."""

from __future__ import annotations

from collections import deque

import numpy as np


def finite_actions(actions) -> np.ndarray:
    """``actions`` as a float64 array; a NaN or infinite entry is refused (ValueError) on every robot."""
    actions = np.asarray(actions, dtype=np.float64)
    if not np.isfinite(actions).all():
        rows = sorted({int(r) for r in np.argwhere(~np.isfinite(actions))[:, 0]}) if actions.ndim > 1 else [0]
        raise ValueError(f"non-finite action (NaN or inf) in row(s) {rows}")
    return actions


class ActionDelay:
    """Fractional control-frame delay for an identified command transport."""

    def __init__(self, frames, initial):
        if not np.isfinite(frames) or frames < 0:
            raise ValueError("command delay must be finite and nonnegative")
        self.frames = float(frames)
        self.reset(initial)

    def reset(self, initial):
        initial = np.asarray(initial, float)
        depth = int(np.ceil(self.frames)) + 2
        self.history = deque([initial.copy() for _ in range(depth)], maxlen=depth)

    def apply(self, action):
        if self.frames == 0:
            return action
        self.history.append(np.asarray(action, float).copy())
        whole = int(self.frames)
        fraction = self.frames - whole
        return (1 - fraction) * self.history[-whole - 1] + fraction * self.history[-whole - 2]


class JointLayout:
    "Canonical action columns -> joint targets, and joint positions -> the canonical state, by joint name."

    def __init__(self, robot, joint_names):
        self.columns, targets, states, fingers = [], [], [], []
        self.grippers = list(robot.gripper_indices)
        for side, column in zip(robot.sides, self.grippers):
            arms, pair = robot.arm_joints[side], robot.finger_joints[side]
            self.columns.extend(range(column - len(arms), column))
            fingers.extend(range(len(targets) + len(arms), len(targets) + len(arms) + len(pair)))
            self.columns.extend([column] * len(pair))
            targets.extend([*arms, *pair])
            states.extend([*arms, pair[0]])
        if robot.waist:
            self.columns.append(robot.action_dim - 1)
            targets.append(robot.waist_joint)
            states.append(robot.waist_joint)
        self.target_ids = [joint_names.index(j) for j in targets]
        self.state_ids = [joint_names.index(j) for j in states]
        self.fingers = fingers
        self.opened = np.concatenate([robot.finger_open_positions[s] for s in robot.sides])
        self.closed = np.concatenate([robot.finger_closed_positions[s] for s in robot.sides])
        self.overdrive = robot.finger_overdrive
        self.state_open = np.asarray([robot.finger_open_positions[s][0] for s in robot.sides])
        self.state_closed = np.asarray([robot.finger_closed_positions[s][0] for s in robot.sides])
        self.state_range = (self.state_open - self.state_closed).astype(np.float32)
        self.state_closed = self.state_closed.astype(np.float32)

    def targets(self, actions):
        values = finite_actions(actions)[:, self.columns].copy()
        opening = np.clip(values[:, self.fingers], 0, 1)
        values[:, self.fingers] = self.closed + opening * (self.opened - self.closed) - self.overdrive * (1 - opening)
        return values

    def state(self, positions):
        state = np.asarray(positions)[:, self.state_ids].astype(np.float32)
        state[:, self.grippers] = np.clip((state[:, self.grippers] - self.state_closed) / self.state_range, 0, 1)
        return state
