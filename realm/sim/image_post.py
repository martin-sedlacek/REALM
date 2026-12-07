"""What both engines do to a camera's frames after the host transfer, on numpy arrays (host)."""

from __future__ import annotations

import numpy as np

from realm.environments.perturbations.v_aug import augment_frames


def to_uint8(images: np.ndarray) -> np.ndarray:
    "A renderer's RGB batch as uint8: float frames in [0, 1] are scaled to [0, 255], others clipped."
    if images.dtype == np.uint8:
        return images
    return np.clip(images * (255.0 if images.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)


def post_process(frames: np.ndarray, outside=None, photometry=None, gain=None, augs=()) -> tuple:
    """One camera's (N, H, W, 3) frames -> (delivered uint8, raw before ``gain`` / ``augs``); ``frames`` never written."""
    if outside is not None:
        frames = np.where(outside[..., None], np.uint8(0), frames)
    if photometry is not None:
        frames = photometry(frames)
    raw = frames
    if gain is not None:
        frames = np.clip(frames.astype(np.float32) * np.asarray(gain, np.float32), 0, 255)
    frames = augment_frames(frames, list(augs))
    return frames.astype(np.uint8, copy=False), raw
