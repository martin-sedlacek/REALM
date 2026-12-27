"""V-AUG: blur (sigma > 0) or sharpen (< 0), then a log-uniform gain, on every rendered image; scene untouched."""
from __future__ import annotations

import numpy as np

from realm.common import plan_math as pm
from realm.config.shared import GAIN_RANGE, SIGMA_ABS_RANGE


def draw_image_aug(rng) -> dict:
    """The V-AUG draw both engines record: sigma, then alpha (two uniform draws in (-1, 1))."""
    sigma = signed_magnitude(rng.uniform(-1.0, 1.0), *SIGMA_ABS_RANGE)
    alpha = pm.exp(signed_magnitude(rng.uniform(-1.0, 1.0), *pm.log(GAIN_RANGE)))
    return {"sigma": sigma, "alpha": alpha}


def signed_magnitude(u: float, low: float, high: float) -> float:
    """``u`` in (-1, 1) -> sign(u) * (low + |u| (high - low)): the direction and a magnitude in [low, high]."""
    return float((1.0 if u >= 0 else -1.0) * (low + abs(u) * (high - low)))


def v_aug(spec, rng, ctx) -> None:
    spec.image_aug = draw_image_aug(rng)
    spec.notes.append(f"V-AUG: sigma={spec.image_aug['sigma']:.3f} alpha={spec.image_aug['alpha']:.3f}")


def blur_kernel_size(sigma: float) -> int:
    ksize = int(abs(sigma) * 4 + 1)
    if ksize % 2 == 0:
        ksize += 1
    return max(1, ksize)


def augment_image(image_uint8, sigma: float, alpha: float):
    """HxWx3 uint8 image blurred (``sigma`` > 0) or unsharp-masked (< 0), then scaled by ``alpha``."""
    import cv2

    img = np.asarray(image_uint8)[..., :3].astype(np.float32)
    ksize = blur_kernel_size(sigma)
    if ksize > 1:
        blurred = cv2.GaussianBlur(img, (ksize, ksize), abs(sigma))
        img = blurred if sigma > 0 else 2.0 * img - blurred
    return np.clip(img * alpha, 0, 255).astype(np.uint8)


def augment_frames(images, augs):
    """Frame ``i`` of one camera's batch gets ``augs[i]``; ``images`` is never modified (copy, or itself if none)."""
    if not any(augs):
        return images
    out = np.array(images, copy=True)
    for i, aug in enumerate(augs):
        if aug:
            out[i] = augment_image(out[i], float(aug["sigma"]), float(aug["alpha"]))
    return out
