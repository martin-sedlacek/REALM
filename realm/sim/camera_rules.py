"""Camera decisions and frame processing on plain values (:mod:`realm.sim.cameras` builds the cfgs)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from realm.config.engine import RenderSettings, render_settings_or_env
from realm.environments.ladder import BLANK_FRAMES_S
from realm.environments.spec import CameraSpec

EXTERNAL_PRIM = "{{ENV_REGEX_NS}}/ExternalCam{index}"
WRIST_PRIM = "{{ENV_REGEX_NS}}/Robot/{mount_link}/WristCam"
DEPTH = "distance_to_image_plane"
SEGMENTATION = "semantic_segmentation"
ROBOT_LABEL = "robot"
#: Rec. 709 luminance weights of linear RGB.
LUMA_709 = (0.2126, 0.7152, 0.0722)
ENCODE_LUT_SIZE = 4096
#: Fixed-point iterations of the auto-exposure and the range its gain is clipped to.
EXPOSURE_ITERATIONS = 4
EXPOSURE_GAIN_RANGE = (1.0 / 16.0, 16.0)
#: Every n-th pixel (each axis) of the image circle meters the exposure.
METER_STRIDE = 4


# Fixed observation presets. Native dimensions and calibration remain in the robot configs.
OBSERVATION_SIZES = {
    (1280, 720): (320, 180),  # DROID external/wrist; YAM head
    (960, 720): (320, 240),   # YAM wrists
    (640, 480): (320, 240),   # G1/G1D and Unitree cameras
}


def observation_size(width: int, height: int, full_res: bool) -> tuple[int, int]:
    """Fixed sensor resolution, or the native one with ``full_res``; unknown sizes kept (pixel sampling only)."""
    native = (int(width), int(height))
    return native if full_res else OBSERVATION_SIZES.get(native, native)


def _pixel_radius(width, height, cx, cy):
    "(height, width): each pixel centre's distance from the optical centre [px]."
    return np.hypot(np.arange(int(width)) + 0.5 - float(cx), (np.arange(int(height)) + 0.5 - float(cy))[:, None])


def fisheye_outside(width, height, cx, cy, ftheta, max_fov_rad):
    """(height, width) bool of an f-theta fisheye's pixels outside its image circle (Kit RTX fills them, OVRTX black)."""
    radius = _pixel_radius(width, height, cx, cy)
    grid = np.linspace(0.0, float(radius.max()) + 1.0, 4096)
    theta = np.polyval(list(ftheta)[::-1], grid)
    # the first radius where the polynomial reaches the field's edge (it may turn over beyond it)
    edge = np.flatnonzero((theta >= 0.5 * float(max_fov_rad)) | (np.diff(theta, append=np.inf) <= 0))
    return radius > (grid[edge[0]] if edge.size else grid[-1])


def srgb_to_linear(c):
    "sRGB values in [0, 1] -> linear light (IEC 61966-2-1)."
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    "Linear light in [0, 1] -> sRGB values."
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


class FisheyePhotometry:
    """A fisheye module's lens falloff and auto-exposure on rendered frames (spec: vignetting, exposure); stateless."""

    def __init__(self, width, height, cx, cy, ftheta, outside, spec):
        theta = np.degrees(np.polyval(list(ftheta)[::-1], _pixel_radius(width, height, cx, cy)))
        vignetting = spec.get("vignetting")
        gain = (np.interp(theta, vignetting["theta_deg"], vignetting["gain"]) if vignetting else np.ones_like(theta))
        self.inside = ~np.asarray(outside, bool) if outside is not None else np.ones(theta.shape, bool)
        self.gain = np.where(self.inside, gain, 0.0).astype(np.float32)
        exposure = spec.get("exposure", {})
        self.target = float(exposure.get("target_srgb_mean", 0.0))
        self.contrast = float(exposure.get("contrast", 1.0))
        self.flare = float(exposure.get("flare", 0.0))
        self.to_linear = srgb_to_linear(np.arange(256, dtype=np.float64) / 255.0).astype(np.float32)
        self.to_srgb = np.round(255.0 * linear_to_srgb(np.linspace(0.0, 1.0, ENCODE_LUT_SIZE))).astype(np.uint8)
        self.meter = np.zeros_like(self.inside)
        self.meter[::METER_STRIDE, ::METER_STRIDE] = self.inside[::METER_STRIDE, ::METER_STRIDE]
        self.shading = bool(vignetting) or self.target > 0  # anything to do in linear light
        self.jpeg = int(spec.get("compression", {}).get("jpeg_quality", 0))

    def _encode(self, linear):
        top = ENCODE_LUT_SIZE - 1
        return self.to_srgb[np.minimum((np.clip(linear, 0.0, 1.0) * float(top) + 0.5).astype(np.int32), top)]

    def exposure(self, linear):
        "The auto-exposure gain bringing one frame's (linear, vignetted) mean sRGB level to the target."
        if self.target <= 0:
            return 1.0
        sample = linear[self.meter]
        target = float(srgb_to_linear(self.target / 255.0))
        gain = target / max(float(sample.mean()), 1e-6)  # linear mean first, then the sRGB level
        for _ in range(EXPOSURE_ITERATIONS):
            level = float(self._encode(gain * sample).mean())
            gain *= target / max(float(srgb_to_linear(level / 255.0)), 1e-6)
            gain = float(np.clip(gain, *EXPOSURE_GAIN_RANGE))
        return gain

    def __call__(self, images):
        "uint8 RGB frames (..., H, W, 3) -> the same as the module would record them."
        images = np.asarray(images)
        flat = images.reshape((-1,) + images.shape[-3:])
        out = np.empty_like(flat)
        for i, frame in enumerate(flat):
            if not self.shading:
                out[i] = jpeg_roundtrip(frame, self.jpeg) if self.jpeg else frame
                continue
            linear = self.to_linear[frame] * self.gain[..., None]
            if self.contrast != 1.0:  # the module's tone curve on luminance, about the frame's mean (hue kept)
                luminance = linear @ np.float32(LUMA_709)
                relative = luminance / max(float(luminance[self.meter].mean()), 1e-6)
                linear = linear * np.power(np.maximum(relative, 1e-6), self.contrast - 1.0)[..., None]
            if self.flare:  # veiling glare: a share of the frame's mean light over the whole circle
                linear = linear + self.flare * float(linear[self.meter].mean()) * self.inside[..., None]
            out[i] = self._encode(self.exposure(linear) * linear)
            if self.jpeg:
                out[i] = jpeg_roundtrip(out[i], self.jpeg)
        return out.reshape(images.shape)


def jpeg_roundtrip(frame, quality):
    """One uint8 RGB frame through JPEG at ``quality`` (1-95): a compressed stream's block and ringing artefacts."""
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(frame)).save(buffer, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


def fisheye_photometry(width, height, cx, cy, ftheta, outside, spec, settings: RenderSettings | None = None):
    """A :class:`FisheyePhotometry` for a gripper camera, or None (``REALM_CAMERA_PHOTOMETRY``, ``REALM_CAMERA_JPEG``)."""
    render = render_settings_or_env(settings)
    spec = dict(spec or {}) if render.camera_photometry else {}
    if render.camera_jpeg is not None:
        spec["compression"] = {"jpeg_quality": render.camera_jpeg}
    if not spec:
        return None
    return FisheyePhotometry(width, height, cx, cy, ftheta, outside, spec)


def fisheye_post(width, height, cx, cy, ftheta, circle_fov_rad, photometry, settings: RenderSettings | None = None):
    """``(outside, photometry)`` of an f-theta fisheye frame: its image-circle mask and :func:`fisheye_photometry`."""
    outside = fisheye_outside(width, height, cx, cy, ftheta, circle_fov_rad)
    return outside, fisheye_photometry(width, height, cx, cy, ftheta, outside, photometry, settings)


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

#: An env whose views stay blank (every view, or one while its others render) for BLANK_FRAMES_S of sim time
#: (``realm.environments.ladder``, next to the holds) over at least this many consecutive captures ends
#: (``realm.wave.BLANK_FRAMES``): one glitch frame never ends an env.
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
    """The (N,) envs whose views stayed blank too long: they end ``realm.wave.BLANK_FRAMES``, the wave goes on.

    ``blank`` maps camera -> :func:`blank_envs` of the capture at sim time ``t`` (s). An env with a blank view (every
    view, or one while its others render: the same rule) is tracked in ``streaks`` (owned by the caller across
    captures, cleared at reset): blank since the last capture at which it was not, and how many captures in a row.
    It is returned once that is BLANK_FRAMES_S of sim time and at least MIN_BLANK_CAPTURES captures: 30 captures when
    every step renders at 15 Hz, the second blank capture under render on demand at 15 Hz with horizon 16. Raises
    :class:`BlankFrameError` only when every checked env's every view is blank in one capture: the renderer failed
    (RTX / OVRTX out of device memory hands back all-zero buffers). Envs in the (N,) ``ended`` mask (finished, held
    or blown) are not checked; ``renderer`` labels the log lines."""
    skip = set() if ended is None else set(np.flatnonzero(ended).tolist())
    checked = set(range(num_envs)) - skip
    blank = {camera: set(np.asarray(envs).tolist()) - skip for camera, envs in blank.items()}
    everywhere = set.intersection(*blank.values()) if blank else set()
    if checked and everywhere == checked:
        _raise_blank(next(iter(blank)) if len(blank) == 1 else "every", np.asarray(sorted(everywhere)), num_envs)
    streaks = {} if streaks is None else streaks
    previous = streaks.get("t", t)            # the last capture's time: an env blank now was not blank since then
    streaks["t"] = t
    flat = {env: "every view" for env in everywhere}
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
            print(f"[realm.sim.cameras] {renderer}: env {env} ends BLANK_FRAMES (realm.wave): {what} flat for "
                  f"{t - since:.2f} s, {count + 1} captures", flush=True)
            out[env] = True
    return out
