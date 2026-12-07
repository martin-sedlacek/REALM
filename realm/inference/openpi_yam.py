"""openpi yam_pi05: six joints and an opening per arm, top/left/right images."""

from __future__ import annotations

import numpy as np

from realm.inference.utils import bimanual_policy_state, clip_grippers
from realm.policy_conventions import OPENPI_IMAGE_SIZE, SHARED_CONVENTIONS

ARM_DOF = 6
STATE_DIM = 14
GRIPPER_IDX = (6, 13)
IMAGE_KEYS = SHARED_CONVENTIONS["openpi_yam"].image_keys


def crop_to_aspect(image, aspect=16 / 9):
    "The centred horizontal band of ``image`` with the given width / height ``aspect``."
    image = np.asarray(image)
    height = min(image.shape[0], round(image.shape[1] / aspect))
    top = (image.shape[0] - height) // 2
    return image[top : top + height]


def policy_state(robot_state, gripper_state):
    "(12,) arm joints [left 6, right 6] and (2,) gripper closures -> the policy's 14-dim state with openings."
    arms = np.asarray(robot_state, dtype=np.float32)
    closure = np.asarray(gripper_state, dtype=np.float32)
    if arms.shape != (2 * ARM_DOF,) or closure.shape != (2,):
        raise ValueError("YAM policy state requires 12 arm joints and two grippers")
    return bimanual_policy_state(arms, closure, ARM_DOF)


def policy_observation(instruction, top_im, left_wrist_im, right_wrist_im, robot_state, gripper_state, resize=None):
    images = {}
    for key, image in zip(IMAGE_KEYS, (top_im, left_wrist_im, right_wrist_im)):
        image = crop_to_aspect(image).astype(np.uint8, copy=False)
        images[key] = resize(image, OPENPI_IMAGE_SIZE, OPENPI_IMAGE_SIZE) if resize else image
    return dict(prompt=instruction, state=policy_state(robot_state, gripper_state), images=images)


def policy_actions_to_realm(actions):
    actions = np.atleast_2d(np.asarray(actions, dtype=float)).copy()
    if actions.ndim != 2 or actions.shape[1] != STATE_DIM:
        raise ValueError(f"expected (N, 14) YAM actions, got {actions.shape}")
    return clip_grippers(actions, GRIPPER_IDX)
