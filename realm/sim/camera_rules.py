"""Camera decisions and frame processing on plain values (:mod:`realm.sim.cameras` builds the cfgs)."""
from __future__ import annotations

import numpy as np

from realm.config.engine import RES_2X
from realm.environments.ladder import BLANK_FRAMES_S
from realm.environments.perturbations.v_aug import augment_frames
from realm.environments.spec import CameraSpec

EXTERNAL_PRIM = "{{ENV_REGEX_NS}}/ExternalCam{index}"
WRIST_PRIM = "{{ENV_REGEX_NS}}/Robot/{mount_link}/WristCam"
DEPTH = "distance_to_image_plane"
SEGMENTATION = "semantic_segmentation"
ROBOT_LABEL = "robot"


# Fixed observation presets. Native dimensions and calibration remain in the robot configs.
OBSERVATION_SIZES = {
    (1280, 720): (320, 180),  # DROID external/wrist
}


def observation_size(width: int, height: int, full_res: bool | str) -> tuple[int, int]:
    """Fixed sensor resolution, twice it with ``full_res`` ``"2x"``, or the native one with True; unknown sizes kept
    (pixel sampling only)."""
    native = (int(width), int(height))
    if native not in OBSERVATION_SIZES or (full_res and full_res != RES_2X):
        return native
    small = OBSERVATION_SIZES[native]
    return (2 * small[0], 2 * small[1]) if full_res else small


def to_uint8(images: np.ndarray) -> np.ndarray:
    "A renderer's RGB batch as uint8: float frames in [0, 1] are scaled to [0, 255], others clipped."
    if images.dtype == np.uint8:
        return images
    return np.clip(images * (255.0 if images.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)


def post_process(frames: np.ndarray, augs=()) -> tuple:
    """One camera's (N, H, W, 3) frames -> (delivered uint8 with the V-AUG ``augs``, raw); ``frames`` never written."""
    raw = frames
    frames = augment_frames(frames, list(augs))
    return frames.astype(np.uint8, copy=False), raw


def data_types(depth=False, segmentation=False):
    return ["rgb"] + [DEPTH] * bool(depth) + [SEGMENTATION] * bool(segmentation)


def mask_labels(object_names):
    "REALM's label image encoding: 0 background (anything unlabelled), then the objects, then the robot."
    return ["background", *object_names, ROBOT_LABEL]


def _segment_key(key) -> int:
    """``idToLabels`` key -> its id-image value: an integer, or Kit RTX's ``(r, g, b, a)`` packed into a 32-bit word."""
    text = str(key).strip()
    if text.startswith("("):
        r, g, b, a = (int(v) for v in text.strip("()").split(","))
        return r | g << 8 | b << 16 | a << 24
    return int(text)


def object_masks(ids, id_to_labels, labels):
    """Semantic-id image(s) -> uint8 label image(s) indexed into ``labels`` (0 where unknown)."""
    ids = np.asarray(ids).astype(np.int64) & 0xFFFFFFFF   # int32 colour words -> their uint32 value
    names = {}
    for key, entry in id_to_labels.items():
        name = entry.get("class") if isinstance(entry, dict) else entry
        if name in labels:
            names[_segment_key(key)] = labels.index(name)
    values, inverse = np.unique(ids, return_inverse=True)
    lut = np.array([names.get(int(v), 0) for v in values], dtype=np.uint8)
    return lut[inverse].reshape(ids.shape)


def camera_prim_path(camera: CameraSpec, mount_path: str | None = None) -> str:
    if camera.is_wrist:
        return WRIST_PRIM.format(mount_link=mount_path or camera.mount_link)
    index = int(camera.name.rsplit("_", 1)[-1])
    return EXTERNAL_PRIM.format(index=index)


#: Pixel stride of the blank-frame check: a 1280x720 frame is judged on 160x90 samples.
BLANK_CHECK_STRIDE = 8


class BlankFrameError(RuntimeError):
    "A camera returned a frame with no image in it (the renderer failed without raising)."


def blank_envs(images, stride: int = BLANK_CHECK_STRIDE) -> np.ndarray:
    """Indices of the envs whose frame is one value on every sampled pixel (out-of-memory renders return zeros)."""
    a = np.asarray(images)[:, ::stride, ::stride]
    flat = a.reshape(a.shape[0], -1)
    return np.flatnonzero(flat.max(axis=1) == flat.min(axis=1))

#: An env ends BLANK_FRAMES once a view stays blank for BLANK_FRAMES_S of sim time and at least this many
#: consecutive captures, so one glitch frame never ends an env.
MIN_BLANK_CAPTURES = 2


def _raise_blank(camera, bad, total):
    envs = bad[:8].tolist() + (["..."] if len(bad) > 8 else [])
    raise BlankFrameError(
        f"camera {camera!r} returned a blank frame in {len(bad)} of {total} env(s) {envs}: the "
        f"renderer produced no image, typically out of device memory (look for ERROR_OUT_OF_DEVICE_MEMORY "
        f"or 'Hydra failed to produce results' in the log). Lower --num_envs or free the GPU.")


def check_views(views, renderer=None, stride: int = BLANK_CHECK_STRIDE, streaks=None, ended=None,
                t: float = 0.0) -> np.ndarray:
    "Blank-frame check over every camera of one capture at sim time ``t`` (s): ``views`` maps camera -> (envs, H, W, C)."
    return check_blank({camera: blank_envs(images, stride) for camera, images in views.items()},
                       renderer, len(next(iter(views.values()))) if views else 0, streaks, ended, t)


def check_blank(blank, renderer, num_envs: int, streaks=None, ended=None, t: float = 0.0) -> np.ndarray:
    """The (N,) envs whose views stayed blank too long: they end ``realm.run.wave.BLANK_FRAMES``, the wave goes on.

    ``blank`` maps camera -> :func:`blank_envs` of the capture at sim time ``t`` (s). ``streaks`` (owned by the caller,
    cleared at reset) records per env since when it has been blank and for how many captures; an env is returned once
    that reaches BLANK_FRAMES_S and MIN_BLANK_CAPTURES. Raises :class:`BlankFrameError` when every checked env's every
    view is blank in one capture (an out-of-memory renderer returns zeros). Envs in the (N,) ``ended`` mask are skipped.
    """
    skip = set() if ended is None else set(np.flatnonzero(ended).tolist())
    checked = set(range(num_envs)) - skip
    blank = {camera: set(np.asarray(envs).tolist()) - skip for camera, envs in blank.items()}
    everywhere = set.intersection(*blank.values()) if blank else set()
    if checked and everywhere == checked:
        _raise_blank(next(iter(blank)) if len(blank) == 1 else "every", np.asarray(sorted(everywhere)), num_envs)
    streaks = {} if streaks is None else streaks
    previous = streaks.get("t", t)            # the last capture's time: an env blank now was not blank since then
    streaks["t"] = t
    flat = dict.fromkeys(everywhere, "every view")
    for camera, envs in blank.items():
        for env in envs - everywhere:
            flat.setdefault(env, f"camera {camera!r}")
    for env in [k for k in streaks if k != "t" and k not in flat]:
        del streaks[env]
    out = np.zeros(num_envs, bool)
    for env, what in sorted(flat.items()):
        since, count = streaks.get(env, (previous, 0))
        streaks[env] = (since, count + 1)
        if count == 0:
            print(f"[realm.sim.cameras] {renderer}: {what} is one flat value in env {env}", flush=True)
        if count + 1 >= MIN_BLANK_CAPTURES and t - since >= BLANK_FRAMES_S - 1e-9:
            print(f"[realm.sim.cameras] {renderer}: env {env} ends BLANK_FRAMES (realm.run.wave): {what} flat for "
                  f"{t - since:.2f} s, {count + 1} captures", flush=True)
            out[env] = True
    return out
