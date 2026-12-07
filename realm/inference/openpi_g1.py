"Observation / action conversion for openpi's Unitree G1 policies (`--model_type openpi_g1`)."

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from realm.inference.utils import bimanual_policy_state, clip_grippers
from realm.policy_conventions import OPENPI_IMAGE_SIZE

ACTION_DIM = 16
ARM_DOF = 7
GRIPPER_IDX = (ARM_DOF, 2 * ARM_DOF + 1)
IMAGE_SIZE = OPENPI_IMAGE_SIZE
#: The training images were JPEG-compressed at this quality; the policy sees the same artefacts.
TRAINING_JPEG_QUALITY = 95


def jpeg_round_trip(img, quality=TRAINING_JPEG_QUALITY):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def policy_state(robot_state, gripper_state):
    "(14,) arm joints [left 7, right 7] and (2,) closures (1 = closed) -> the 16-dim state with openings (1 = open)."
    robot_state = np.asarray(robot_state, dtype=np.float32).reshape(-1)
    closure = np.asarray(gripper_state, dtype=np.float32).reshape(-1)
    assert robot_state.shape == (2 * ARM_DOF,), robot_state.shape
    assert closure.shape == (2,), closure.shape
    return bimanual_policy_state(robot_state, closure, ARM_DOF)


def policy_observation(instruction, head_im, left_wrist_im, right_wrist_im, robot_state, gripper_state, resize,
                       jpeg=True):
    def prep(img):
        img = resize(np.asarray(img, dtype=np.uint8)[..., :3], IMAGE_SIZE, IMAGE_SIZE)
        return jpeg_round_trip(img) if jpeg else img

    return {
        "observation/state": policy_state(robot_state, gripper_state),
        "observation/image_high": prep(head_im),
        "observation/image_left_wrist": prep(left_wrist_im),
        "observation/image_right_wrist": prep(right_wrist_im),
        "prompt": instruction,
    }


def policy_actions_to_realm(actions, action_dim=ACTION_DIM):
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[None]
    if actions.shape[-1] < action_dim:
        raise ValueError(f"policy returned {actions.shape[-1]} action values; expected {action_dim}")
    return clip_grippers(actions[..., :action_dim].copy(), GRIPPER_IDX)
