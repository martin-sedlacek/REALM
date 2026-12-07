"""NumPy policy inputs from one environment's Observation slice."""
from __future__ import annotations

import numpy as np

FALLBACK_IMAGE_HW = (128, 128)
#: Arm joints of the DROID Franka; the gripper is a separate column.
DROID_ARM_DOF = 7


def _image(value, fallback_like=None):
    if value is None:
        if fallback_like is not None:
            return np.zeros_like(fallback_like)
        return np.zeros((*FALLBACK_IMAGE_HW, 3), dtype=np.uint8)
    arr = value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)
    if arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr.astype(np.uint8, copy=False))


def extract_from_obs(obs, robot_name: str = "DROID", enable_depth: bool = False):
    "``(base_im, None, base_im_second, None, wrist_im, robot_state, gripper_state)``; closure in [0, 1]."
    base_im = _image(obs.base_im)
    wrist_im = _image(obs.wrist_im, fallback_like=base_im)
    base_im_second = None if obs.base_im_second is None else _image(obs.base_im_second)
    robot_state = np.asarray(obs.joint_pos, dtype=np.float64).reshape(-1)[:DROID_ARM_DOF]
    gripper_state = float(np.clip(float(np.asarray(obs.gripper, dtype=np.float64).reshape(-1)[0]), 0.0, 1.0))
    return base_im, None, base_im_second, None, wrist_im, robot_state, gripper_state
