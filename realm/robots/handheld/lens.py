"""Wrist-camera lenses: the calibrated models, the f-theta polynomial the renderers trace, and the exact remap.

Both renderers (Kit RTX and OVRTX) trace Isaac Lab's ``FisheyeCameraCfg`` ``fisheyePolynomial`` projection (the
off-axis angle as a degree-5 polynomial of the pixel radius about the optical centre, isotropic), which the
swappable grippers' fisheyes already run through beyond 180 degrees (wiki/Grippers.md). A device lens takes one of
two paths (:func:`render_plan`):

- **direct**: an ``opencv_fisheye`` (Kannala-Brandt) lens whose isotropic f-theta fit reproduces every ray of its
  calibrated field within :data:`FIT_GATE_PX` pixels (fit and ``fx != fy`` together) is rendered as that polynomial
  at the recorded size; the frame is the policy's raw fisheye.
- **remap** (the fallback, for any lens the polynomial cannot reproduce: a pinhole with tangential terms, an
  anisotropic or strongly curved fisheye): the renderer traces an equidistant proxy (``theta = r / f_p``, centred,
  square, ``f_p`` at least :data:`PROXY_OVERSAMPLE` x the target's densest pixel spacing over its field), and each
  frame is resampled on the host: target pixel centre -> the calibrated model's ray (:meth:`unproject`) -> the
  proxy's pixel (:meth:`Equidistant.project`) -> bilinear (RGB) or nearest (depth, labels). Pixels outside the
  calibrated field are black. The remap is exact up to the bilinear interpolation of an oversampled image.

Pixel coordinates are OpenCV's (the centre of the top-left pixel is (0, 0)); the renderer's optical centre is
``cx + RENDER_PIXEL_ORIGIN`` (its origin is the pixel corner: VERIFY-IN-CONTAINER with the staged wrist render).
Host-only numpy; lens fitting runs once per camera.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from realm import plan_math as pm

#: The renderer's optical centre is the OpenCV one plus this (pixel-corner origin). VERIFY-IN-CONTAINER.
RENDER_PIXEL_ORIGIN = 0.5
#: Largest pixel error of the direct f-theta path over the calibrated field.
FIT_GATE_PX = 0.25
#: The remap proxy's pixel density over the target's densest spacing.
PROXY_OVERSAMPLE = 1.25
#: Samples of the lens law the fit and the checks use.
SAMPLES = 2048
NEWTON_ITERATIONS = 20


def _unit(rays) -> np.ndarray:
    rays = np.asarray(rays, float)
    return rays / np.sqrt((rays * rays).sum(axis=-1, keepdims=True))


def _ray(theta, phi) -> np.ndarray:
    s = np.sin(theta)
    return np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(theta)], axis=-1)


class KannalaBrandt:
    "OpenCV fisheye: ``theta_d = t (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8)``, ``u = fx theta_d x/r + cx``."

    kind = "opencv_fisheye"

    def __init__(self, fx, fy, cx, cy, k, max_fov_rad):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.k = tuple(float(v) for v in k)
        self.max_theta = 0.5 * float(max_fov_rad)
        theta = np.linspace(0.0, self.max_theta, SAMPLES)
        if (np.diff(self.distort(theta)) <= 0).any():
            raise ValueError("the fisheye law folds back inside its field of view (k1..k4 invalid there)")

    def distort(self, theta):
        t2 = np.asarray(theta, float) ** 2
        k1, k2, k3, k4 = self.k
        return np.asarray(theta, float) * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _slope(self, theta):
        t2 = np.asarray(theta, float) ** 2
        k1, k2, k3, k4 = self.k
        return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))

    def undistort(self, theta_d):
        "``theta`` of ``theta_d`` by Newton's method from ``theta_d`` (the law is monotone on the field)."
        theta_d = np.asarray(theta_d, float)
        theta = theta_d.copy()
        for _ in range(NEWTON_ITERATIONS):
            theta = theta - (self.distort(theta) - theta_d) / self._slope(theta)
        return theta

    def project(self, rays):
        "(..., 3) rays -> ((..., 2) pixels, (...) inside the calibrated field)."
        rays = _unit(rays)
        r = np.hypot(rays[..., 0], rays[..., 1])
        theta = np.arctan2(r, rays[..., 2])
        theta_d = self.distort(theta)
        scale = np.divide(theta_d, r, out=np.ones_like(r), where=r > 1e-12)
        uv = np.stack([self.fx * scale * rays[..., 0] + self.cx, self.fy * scale * rays[..., 1] + self.cy], axis=-1)
        return uv, theta <= self.max_theta + 1e-12

    def unproject(self, pixels):
        "(..., 2) pixels -> ((..., 3) unit rays, (...) inside the calibrated field)."
        pixels = np.asarray(pixels, float)
        x, y = (pixels[..., 0] - self.cx) / self.fx, (pixels[..., 1] - self.cy) / self.fy
        theta_d = np.hypot(x, y)
        limit = float(self.distort(self.max_theta))
        theta = self.undistort(np.minimum(theta_d, limit))
        phi = np.arctan2(y, x)
        return _ray(theta, phi), theta_d <= limit + 1e-12

    def densest_spacing(self) -> float:
        """Largest pixels per radian over the field against an equidistant proxy: radially ``f theta_d'``, and
        tangentially ``f theta_d / theta`` (both lenses share the ``1 / sin(theta)`` of the azimuthal arc)."""
        theta = np.linspace(1e-6, self.max_theta, SAMPLES)
        return max(self.fx, self.fy) * float(max(self._slope(theta).max(), (self.distort(theta) / theta).max()))


class RadTanPinhole:
    "OpenCV pinhole with radial-tangential distortion ``k1, k2, p1, p2[, k3]`` (``cv2.projectPoints``)."

    kind = "opencv_pinhole"

    def __init__(self, fx, fy, cx, cy, k, max_fov_rad):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        k = list(k) + [0.0] * (5 - len(k))
        self.k1, self.k2, self.p1, self.p2, self.k3 = (float(v) for v in k)
        self.max_theta = 0.5 * float(max_fov_rad)

    def _distort(self, x, y):
        r2 = x * x + y * y
        radial = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        return (x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x),
                y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y)

    def project(self, rays):
        rays = _unit(rays)
        z = np.maximum(rays[..., 2], 1e-12)
        xd, yd = self._distort(rays[..., 0] / z, rays[..., 1] / z)
        theta = np.arccos(np.clip(rays[..., 2], -1.0, 1.0))
        uv = np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], axis=-1)
        return uv, (rays[..., 2] > 0) & (theta <= self.max_theta + 1e-12)

    def unproject(self, pixels):
        "Fixed-point undistortion (``cv2.undistortPoints``' iteration), then the normalised ray."
        pixels = np.asarray(pixels, float)
        xd, yd = (pixels[..., 0] - self.cx) / self.fx, (pixels[..., 1] - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(2 * NEWTON_ITERATIONS):
            r2 = x * x + y * y
            radial = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
            dx = 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
            dy = self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
            x, y = (xd - dx) / radial, (yd - dy) / radial
        rays = _unit(np.stack([x, y, np.ones_like(x)], axis=-1))
        back, inside = self.project(rays)
        consistent = np.hypot(*(back - pixels).transpose(-1, *range(back.ndim - 1))) < 1e-3
        return rays, inside & consistent

    def densest_spacing(self) -> float:
        theta = np.linspace(0.0, self.max_theta, SAMPLES)
        rays = _ray(theta, np.zeros_like(theta))
        uv, _ = self.project(rays)
        radial = np.abs(np.diff(uv[:, 0])) / np.diff(theta)
        diagonal = _ray(theta, np.full_like(theta, math.pi / 4))
        uv_d, _ = self.project(diagonal)
        diag = np.hypot(np.diff(uv_d[:, 0]), np.diff(uv_d[:, 1])) / np.diff(theta)
        return float(max(radial.max(), diag.max()) * max(1.0, self.fy / self.fx, self.fx / self.fy))


class Equidistant:
    "The remap proxy: ``theta = r / f``, square pixels, what the renderer traces with ``ftheta = [0, 1/f, 0, 0, 0, 0]``."

    kind = "equidistant"

    def __init__(self, f, cx, cy, max_theta):
        self.f, self.cx, self.cy, self.max_theta = float(f), float(cx), float(cy), float(max_theta)

    @property
    def ftheta(self) -> tuple:
        return (0.0, 1.0 / self.f, 0.0, 0.0, 0.0, 0.0)

    def project(self, rays):
        rays = _unit(rays)
        r = np.hypot(rays[..., 0], rays[..., 1])
        theta = np.arctan2(r, rays[..., 2])
        scale = np.divide(self.f * theta, r, out=np.full_like(r, self.f), where=r > 1e-12)
        uv = np.stack([scale * rays[..., 0] + self.cx, scale * rays[..., 1] + self.cy], axis=-1)
        return uv, theta <= self.max_theta + 1e-12

    def unproject(self, pixels):
        pixels = np.asarray(pixels, float)
        x, y = pixels[..., 0] - self.cx, pixels[..., 1] - self.cy
        theta = np.hypot(x, y) / self.f
        return _ray(theta, np.arctan2(y, x)), theta <= self.max_theta + 1e-12


class Pinhole:
    "A remap proxy for a pinhole lens: undistorted, square pixels, centred (the renderer's own pinhole camera)."

    kind = "pinhole"

    def __init__(self, f, cx, cy):
        self.f, self.cx, self.cy = float(f), float(cx), float(cy)

    def project(self, rays):
        rays = _unit(rays)
        z = np.maximum(rays[..., 2], 1e-12)
        uv = np.stack([self.f * rays[..., 0] / z + self.cx, self.f * rays[..., 1] / z + self.cy], axis=-1)
        return uv, rays[..., 2] > 0

    def unproject(self, pixels):
        pixels = np.asarray(pixels, float)
        x, y = (pixels[..., 0] - self.cx) / self.f, (pixels[..., 1] - self.cy) / self.f
        return _unit(np.stack([x, y, np.ones_like(x)], axis=-1)), np.ones(x.shape, bool)


def lens_model(lens):
    "The :class:`realm.robots.handheld.spec.Lens` as a projection model."
    cls = {"opencv_fisheye": KannalaBrandt, "opencv_pinhole": RadTanPinhole}[lens.model]
    return cls(lens.fx, lens.fy, lens.cx, lens.cy, lens.k, math.radians(lens.max_fov_deg))


# --- the direct f-theta path ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FThetaFit:
    """The isotropic f-theta polynomial of a Kannala-Brandt lens: ``theta = sum c_i r^i`` (``r`` [px] about the
    optical centre, ``c_0 = 0``), the field it covers [rad, full angle] and its largest pixel error over the field."""
    ftheta: tuple
    max_fov_rad: float
    error_px: float


def _poly_theta(coefficients, radius):
    out = np.zeros_like(np.asarray(radius, float))
    for c in reversed(coefficients):
        out = out * radius + c
    return out


def ftheta_fit(model: KannalaBrandt) -> FThetaFit:
    """Least squares of ``theta`` on the pixel radius ``f_iso theta_d(theta)`` (``f_iso`` the mean focal length) by
    normal equations through :func:`realm.plan_math.solve`, degree 5 without a constant; the error compares the
    polynomial's ray with the calibrated model's on a polar grid of the field (anisotropy included)."""
    f_iso = 0.5 * (model.fx + model.fy)
    theta = np.linspace(0.0, model.max_theta, SAMPLES)
    radius = f_iso * model.distort(theta)
    scale = float(radius[-1])
    basis = np.stack([(radius / scale) ** p for p in range(1, 6)], axis=1)
    gram = np.einsum("ni,nj->ij", basis, basis)
    rhs = np.einsum("ni,n->i", basis, theta)
    c = pm.solve(gram, rhs)
    ftheta = (0.0, *(float(c[p - 1] / scale ** p) for p in range(1, 6)))
    # the polynomial's ray at each calibrated pixel of a polar grid, against the calibrated ray, in pixels
    t, phi = np.meshgrid(np.linspace(0.0, model.max_theta, 256), np.linspace(-math.pi, math.pi, 73))
    uv, _ = model.project(_ray(t, phi))
    du, dv = uv[..., 0] - model.cx, uv[..., 1] - model.cy
    traced = _poly_theta(ftheta, np.hypot(du, dv))
    spacing = f_iso * model._slope(t)  # px per radian, radially
    error = np.abs(traced - t) * spacing
    # the polynomial is isotropic: an anisotropic lens's pixel lies off the traced ray's azimuth by |fx - fy|
    error = error + np.abs(model.fx - model.fy) * model.distort(t) * np.abs(np.sin(phi) * np.cos(phi))
    return FThetaFit(ftheta=ftheta, max_fov_rad=2 * model.max_theta, error_px=float(error.max()))


# --- the remap fallback --------------------------------------------------------------------------------------------

class Remap:
    """Target frames from proxy frames: for each target pixel, the proxy pixel that sees its ray (bilinear RGB,
    nearest otherwise); black outside the target's calibrated field. Host numpy (the frames reach the host anyway)."""

    def __init__(self, target, target_size, proxy, proxy_size):
        width, height = (int(v) for v in target_size)
        self.size, self.proxy_size = (width, height), tuple(int(v) for v in proxy_size)
        u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        rays, valid = target.unproject(np.stack([u, v], axis=-1))
        uv, seen = proxy.project(rays)
        pw, ph = self.proxy_size
        inside = valid & seen & (uv[..., 0] >= 0) & (uv[..., 0] <= pw - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= ph - 1)
        self.outside = ~inside
        x = np.clip(uv[..., 0], 0, pw - 1)
        y = np.clip(uv[..., 1], 0, ph - 1)
        x0 = np.clip(np.floor(x).astype(np.int64), 0, pw - 2)
        y0 = np.clip(np.floor(y).astype(np.int64), 0, ph - 2)
        self.x0, self.y0, self.wx, self.wy = x0, y0, x - x0, y - y0
        self.xn = np.clip(np.rint(x).astype(np.int64), 0, pw - 1)
        self.yn = np.clip(np.rint(y).astype(np.int64), 0, ph - 1)

    def __call__(self, frames) -> np.ndarray:
        "(..., Hp, Wp, C) proxy frames (numpy) -> (..., H, W, C); uint8 bilinear (rounded), anything else nearest."
        frames = np.asarray(frames)
        keep = (~self.outside)[..., None]
        if frames.dtype == np.uint8:
            f = frames.astype(np.float32)
            x0, y0, wx, wy = self.x0, self.y0, self.wx[..., None], self.wy[..., None]
            top = (1 - wx) * f[..., y0, x0, :] + wx * f[..., y0, x0 + 1, :]
            bottom = (1 - wx) * f[..., y0 + 1, x0, :] + wx * f[..., y0 + 1, x0 + 1, :]
            return np.where(keep, np.clip(np.rint((1 - wy) * top + wy * bottom), 0, 255), 0).astype(np.uint8)
        return np.where(keep, frames[..., self.yn, self.xn, :], 0).astype(frames.dtype)


@dataclass(frozen=True)
class RenderPlan:
    """How a wrist lens is rendered. ``kind``: ``direct`` (the lens's own f-theta polynomial at the recorded size) or
    ``remap`` (a ``proxy`` the renderer traces at ``render_size``, then :class:`Remap` to the recorded size);
    ``proxy``: ``ftheta`` (``ftheta`` coefficients, ``cx`` / ``cy`` the renderer's pixel-corner optical centre) or
    ``pinhole`` (``f``, ``cx`` / ``cy`` in OpenCV pixels)."""
    kind: str
    proxy: str
    size: tuple
    render_size: tuple
    cx: float
    cy: float
    f: Optional[float]
    ftheta: Optional[tuple]
    max_fov_rad: float
    circle_fov_rad: float
    fit_error_px: Optional[float] = None
    remap: Optional[Remap] = None


def _pinhole_proxy(model: RadTanPinhole, size):
    """The undistorted pinhole that covers every calibrated ray of ``model`` at ``size`` with
    :data:`PROXY_OVERSAMPLE` x its densest spacing (a distorted pixel never spans more than one proxy pixel)."""
    width, height = size
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    rays, valid = model.unproject(np.stack([u, v], axis=-1))
    x, y = rays[..., 0] / rays[..., 2], rays[..., 1] / rays[..., 2]
    # proxy pixels per target pixel: the largest step of the undistorted coordinates between neighbouring pixels
    step = max(float(np.abs(np.diff(x, axis=1)[valid[:, 1:]]).min()), 1e-9)
    step = min(step, max(float(np.abs(np.diff(y, axis=0)[valid[1:, :]]).min()), 1e-9))
    f = PROXY_OVERSAMPLE / step
    half_w = int(math.ceil(f * float(np.abs(x[valid]).max()))) + 1
    half_h = int(math.ceil(f * float(np.abs(y[valid]).max()))) + 1
    return Pinhole(f, half_w - 0.5, half_h - 0.5), (2 * half_w, 2 * half_h)


def render_plan(lens, size) -> RenderPlan:
    "The direct or remap path of a :class:`realm.robots.handheld.spec.Lens` at its recorded ``size`` (W, H)."
    model = lens_model(lens)
    circle = math.radians(lens.circle_fov_deg or lens.max_fov_deg)
    size = tuple(int(v) for v in size)
    if isinstance(model, RadTanPinhole):
        proxy, render_size = _pinhole_proxy(model, size)
        return RenderPlan("remap", "pinhole", size, render_size, proxy.cx, proxy.cy, proxy.f, None,
                          2 * model.max_theta, circle, None, Remap(model, size, proxy, render_size))
    fit = ftheta_fit(model)
    if fit.error_px <= FIT_GATE_PX:
        return RenderPlan("direct", "ftheta", size, size, model.cx + RENDER_PIXEL_ORIGIN,
                          model.cy + RENDER_PIXEL_ORIGIN, None, fit.ftheta, fit.max_fov_rad, circle, fit.error_px)
    f = PROXY_OVERSAMPLE * model.densest_spacing()
    half = int(math.ceil(f * model.max_theta)) + 1
    proxy = Equidistant(f, half - 0.5, half - 0.5, model.max_theta)
    return RenderPlan("remap", "ftheta", size, (2 * half, 2 * half), half, half, f, proxy.ftheta,
                      2 * model.max_theta, circle, fit.error_px, Remap(model, size, proxy, (2 * half, 2 * half)))
