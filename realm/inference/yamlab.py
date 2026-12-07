"""YAMLab's LeRobot contract: six joints and a finger position in metres per arm."""

from __future__ import annotations

import numpy as np

from realm.inference.openpi_yam import GRIPPER_IDX, STATE_DIM, policy_actions_to_realm, policy_state
from realm.policy_conventions import SHARED_CONVENTIONS

STATE_KEY = "observation.state"
IMAGE_KEYS = SHARED_CONVENTIONS["yamlab"].image_keys
#: Finger joint position (m) of a fully open YAM gripper; 0 is closed.
FINGER_OPEN_QPOS = -0.0475


def open_fraction_from_finger_qpos(finger_qpos, open_qpos=FINGER_OPEN_QPOS, closed_qpos=0.0):
    return np.clip((np.asarray(finger_qpos, dtype=float) - closed_qpos) / (open_qpos - closed_qpos), 0, 1)


def yamlab_state(robot_state, gripper_state, open_qpos=FINGER_OPEN_QPOS):
    state = policy_state(robot_state, gripper_state)
    state[list(GRIPPER_IDX)] *= open_qpos
    return state


def yamlab_observation(instruction, top_im, left_wrist_im, right_wrist_im, robot_state, gripper_state,
                       open_qpos=FINGER_OPEN_QPOS):
    images = {key: np.asarray(image, dtype=np.uint8)
              for key, image in zip(IMAGE_KEYS, (top_im, left_wrist_im, right_wrist_im))}
    return dict(prompt=instruction, **{STATE_KEY: yamlab_state(robot_state, gripper_state, open_qpos)}, **images)


def yamlab_actions_to_realm(actions, open_qpos=FINGER_OPEN_QPOS):
    actions = np.atleast_2d(np.asarray(actions, dtype=float)).copy()
    if actions.shape[1] != STATE_DIM:
        raise ValueError(f"expected (N, 14) YAMLab actions, got {actions.shape}")
    actions[:, GRIPPER_IDX] = open_fraction_from_finger_qpos(actions[:, GRIPPER_IDX], open_qpos)
    return policy_actions_to_realm(actions)
