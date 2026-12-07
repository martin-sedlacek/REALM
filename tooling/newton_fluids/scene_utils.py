"""Shared helpers for the standalone Newton liquid / cloth prototypes (container only).

Revolved vessel meshes sized from the REALM asset registry, a headless OVRTX recorder built on
Newton's own ``ViewerRTX`` and a small step timer. Nothing here is used by the benchmark.
"""

from __future__ import annotations

import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

# Mirrors realm.sim.launcher.OVRTX_SHADER_CACHE_DIR (the launcher imports Isaac Lab).
OVRTX_SHADER_CACHE_DIR = "/isaac-sim/kit/cache/ovrtx_shadercache"
CONTACT_SHEET_FRAMES = 6


def revolve(profile, segments=48):
    """Closed triangle mesh from revolving a closed (r, z) polyline about +z.

    ``profile`` runs from a point on the axis, around the cross-section and back to another axis
    point; both ends must have r == 0. Returns (vertices [N, 3] float32, indices [M] int32) with
    outward-facing (counter-clockwise) triangles.
    """
    profile = [(float(r), float(z)) for r, z in profile]
    if profile[0][0] != 0.0 or profile[-1][0] != 0.0:
        raise ValueError("profile must start and end on the axis")
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    verts, rings = [], []
    for r, z in profile:
        if r == 0.0:
            rings.append([len(verts)])
            verts.append((0.0, 0.0, z))
        else:
            rings.append(list(range(len(verts), len(verts) + segments)))
            verts.extend((r * math.cos(a), r * math.sin(a), z) for a in angles)
    tris = []
    for a, b in zip(rings[:-1], rings[1:]):
        if len(a) == 1 and len(b) == 1:
            continue
        for k in range(segments):
            k1 = (k + 1) % segments
            if len(a) == 1:
                tris.append((a[0], b[k], b[k1]))
            elif len(b) == 1:
                tris.append((a[k], b[0], a[k1]))
            else:
                tris.append((a[k], b[k], b[k1]))
                tris.append((a[k], b[k1], a[k1]))
    v = np.asarray(verts, np.float32)
    t = np.asarray(tris, np.int32)
    if signed_volume(v, t) < 0.0:
        t = t[:, ::-1].copy()
    return v, t.reshape(-1)


def signed_volume(v, t):
    t = np.asarray(t).reshape(-1, 3)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def bottle_profile(height, r_out, r_in, r_mouth, floor, wall_top=None, shoulder=0.03):
    """Hollow bottle centred on its bounding box: body, shoulder, open mouth.

    ``floor`` is the inner floor height above the base; the lip is at the top of the box.
    """
    h = height / 2.0
    lip_wall = wall_top or (r_out - r_in)
    z_sh = h - shoulder
    return [
        (0.0, -h),
        (r_out, -h),
        (r_out, z_sh),
        (r_mouth + lip_wall, h - 0.25 * shoulder),
        (r_mouth + lip_wall, h),
        (r_mouth, h),
        (r_mouth, h - 0.25 * shoulder),
        (r_in, z_sh - lip_wall),
        (r_in, -h + floor),
        (0.0, -h + floor),
    ]


def bowl_profile(r_top, r_base, height, wall, n=10):
    """Open bowl standing on z = 0: curved wall from a flat base to the rim."""
    outer = []
    for i in range(n + 1):
        s = i / n
        outer.append((r_base + (r_top - r_base) * math.sin(0.5 * math.pi * s), height * s))
    inner = [(max(r - wall, 1e-3), max(z, wall)) for r, z in outer[::-1]]
    return [(0.0, 0.0), *outer, *inner, (0.0, wall)]


def prepare_ovrtx_env():
    """The two OVRTX environment fixes of ``realm.sim.launcher`` without importing Isaac Lab.

    NGX retries forever on a missing ``XDG_RUNTIME_DIR`` (batch steps inherit one that does not
    exist), and the driver shader cache otherwise lives in the read-only image.
    """
    cur = os.environ.get("XDG_RUNTIME_DIR")
    if not (cur and os.path.isdir(cur) and os.access(cur, os.W_OK | os.X_OK)):
        path = os.path.join(tempfile.gettempdir(), f"realm-xdg-{os.getuid()}")
        os.makedirs(path, mode=0o700, exist_ok=True)
        os.environ["XDG_RUNTIME_DIR"] = path
    if not os.environ.get("OVRTX_SHADER_CACHE_PATH") and os.access(os.path.dirname(OVRTX_SHADER_CACHE_DIR), os.W_OK):
        os.makedirs(OVRTX_SHADER_CACHE_DIR, exist_ok=True)
        os.environ["OVRTX_SHADER_CACHE_PATH"] = OVRTX_SHADER_CACHE_DIR


class Recorder:
    """Headless OVRTX frames through ``newton.viewer.ViewerRTX`` (the renderer REALM defaults to).

    Every ``render`` call logs the model state and optional point batches, renders synchronously and
    keeps the frame; ``finish`` writes an mp4, the requested PNG stills and a contact sheet.
    """

    def __init__(self, model, out_dir, width=640, height=480, fps=30, enabled=True):
        self.enabled = enabled
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.frames, self.fps = [], fps
        self.render_s = 0.0
        self.render_times = []
        if not enabled:
            return
        prepare_ovrtx_env()
        from newton.viewer import ViewerRTX

        self.viewer = ViewerRTX(width=width, height=height, headless=True, async_rendering=False,
                                environment="studio")
        self.viewer.set_model(model)
        self.viewer.show_particles = False

    def set_camera(self, pos, target):
        if not self.enabled:
            return
        import warp as wp

        d = np.asarray(target, float) - np.asarray(pos, float)
        yaw = math.degrees(math.atan2(d[1], d[0]))
        pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        self.viewer.set_camera(wp.vec3(*map(float, pos)), pitch, yaw)

    def render(self, t, state, points=None):
        """Render one frame; ``points`` maps a name to (positions, radius, color)."""
        if not self.enabled:
            return
        t0 = time.perf_counter()
        v = self.viewer
        v.begin_frame(t)
        v.log_state(state)
        for name, (q, radius, color) in (points or {}).items():
            v.log_points(name, q, radius, color)
        v.end_frame()
        self.frames.append(v._capture_screenshot_pixels()[..., :3].copy())
        self.render_times.append(time.perf_counter() - t0)
        self.render_s += self.render_times[-1]

    def timing(self):
        """Total render time and the first (shader compile) and median later frame times, as result keys."""
        times = self.render_times
        return dict(
            render_s=self.render_s,
            render_ms_first=1e3 * times[0] if times else None,
            render_ms_median=1e3 * float(np.median(times[1:])) if len(times) > 1 else None,
        )

    def finish(self, name, stills=()):
        if not self.enabled or not self.frames:
            return None
        import imageio.v2 as imageio

        path = self.out / f"{name}.mp4"
        imageio.mimwrite(path, self.frames, fps=self.fps, quality=8, macro_block_size=1)
        for idx in stills:
            idx = min(int(idx), len(self.frames) - 1)
            imageio.imwrite(self.out / f"{name}_f{idx:04d}.png", self.frames[idx])
        n = len(self.frames)
        last = CONTACT_SHEET_FRAMES - 1
        sheet = np.concatenate([self.frames[min(n - 1, int(i * (n - 1) / last))] for i in range(CONTACT_SHEET_FRAMES)],
                               axis=1)
        imageio.imwrite(self.out / f"{name}_sheet.png", sheet[::2, ::2])
        return str(path)


class Timer:
    """Wall time of each ``with`` block, synchronised with the GPU on entry and exit."""

    def __init__(self):
        self.samples = []

    def __enter__(self):
        import warp as wp

        wp.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        import warp as wp

        wp.synchronize()
        self.samples.append(time.perf_counter() - self.t0)

    def summary(self, skip=3):
        """Mean, median and p95 in ms, without the first ``skip`` (warm-up) samples when there are more."""
        s = np.asarray(self.samples[skip:] or self.samples, float) * 1e3
        return dict(mean_ms=float(s.mean()), median_ms=float(np.median(s)), p95_ms=float(np.percentile(s, 95)))
