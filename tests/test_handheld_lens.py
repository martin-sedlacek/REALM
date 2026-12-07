"""The handheld wrist lenses (realm/robots/handheld/lens.py): the OpenCV fisheye and pinhole models against their
closed forms, the direct f-theta path's gate, and the remap fallback against images traced through the target lens
itself (a smooth analytic scene, so the comparison measures the remap, not aliasing). Host only."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from realm.robots.handheld import lens as L
from realm.robots.handheld.spec import example_spec

LENS = example_spec().wrist_camera["left"].lens
SIZE = (640, 480)
#: The example lens at a quarter of its size: the remap checks trace every pixel of the proxy and of the target.
SMALL = dataclasses.replace(LENS, fx=LENS.fx / 4, fy=LENS.fy / 4, cx=(LENS.cx + 0.5) / 4 - 0.5,
                            cy=(LENS.cy + 0.5) / 4 - 0.5)
SMALL_SIZE = (160, 120)


def _grid(width, height):
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    return np.stack([u, v], axis=-1)


def _scene(rays):
    "A smooth colour pattern of the ray direction, (..., 3) uint8."
    d = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    channels = [np.sin(4.0 * d[..., 0]) * np.cos(3.0 * d[..., 1]), np.cos(5.0 * d[..., 1] + d[..., 2]),
                np.sin(2.0 * d[..., 0] + 3.0 * d[..., 2])]
    return np.clip(np.rint(127.5 + 120.0 * np.stack(channels, axis=-1)), 0, 255).astype(np.uint8)


def _trace(model, size):
    "What the renderer would give through ``model``: the scene at each pixel centre's ray, black outside its field."
    rays, valid = model.unproject(_grid(*size))
    return np.where(valid[..., None], _scene(rays), 0).astype(np.uint8), valid


def test_the_fisheye_model_is_the_opencv_law():
    model = L.lens_model(LENS)
    k1, k2, k3, k4 = LENS.k
    theta = 0.7
    ray = np.array([math.sin(theta) * math.cos(0.4), math.sin(theta) * math.sin(0.4), math.cos(theta)])
    theta_d = theta * (1 + k1 * theta ** 2 + k2 * theta ** 4 + k3 * theta ** 6 + k4 * theta ** 8)
    uv, inside = model.project(ray)
    np.testing.assert_allclose(uv, [LENS.fx * theta_d * math.cos(0.4) + LENS.cx,
                                    LENS.fy * theta_d * math.sin(0.4) + LENS.cy], atol=1e-9)
    assert inside


def test_fisheye_and_pinhole_models_round_trip_over_their_fields():
    pinhole = dataclasses.replace(SMALL, model="opencv_pinhole", k=(-0.12, 0.02, 0.001, -0.0008, 0.001),
                                  max_fov_deg=100.0)
    for lens in (SMALL, pinhole):
        model = L.lens_model(lens)
        rays, valid = model.unproject(_grid(*SMALL_SIZE))
        uv, inside = model.project(rays)
        assert valid.mean() > 0.5
        np.testing.assert_allclose(uv[valid], _grid(*SMALL_SIZE)[valid], atol=1e-6)
        assert inside[valid].all()


def test_a_folding_fisheye_law_is_refused():
    with pytest.raises(ValueError, match="folds back"):
        L.lens_model(dataclasses.replace(LENS, k=(-0.5, 0.0, 0.0, 0.0)))


def test_the_direct_path_traces_the_lens_within_its_gate():
    plan = L.render_plan(LENS, SIZE)
    assert plan.kind == "direct" and plan.size == plan.render_size == SIZE
    assert plan.fit_error_px <= L.FIT_GATE_PX and plan.remap is None
    assert (plan.cx, plan.cy) == (LENS.cx + L.RENDER_PIXEL_ORIGIN, LENS.cy + L.RENDER_PIXEL_ORIGIN)
    assert plan.max_fov_rad == pytest.approx(math.radians(LENS.max_fov_deg))
    # the polynomial's angle at each calibrated pixel radius is the lens's angle
    model = L.lens_model(LENS)
    theta = np.linspace(0, model.max_theta, 200)
    radius = 0.5 * (LENS.fx + LENS.fy) * model.distort(theta)
    traced = sum(c * radius ** i for i, c in enumerate(plan.ftheta))
    spacing = LENS.fx * model._slope(theta)
    assert (np.abs(traced - theta) * spacing).max() <= L.FIT_GATE_PX


def test_an_anisotropic_fisheye_falls_back_to_the_remap():
    lens = dataclasses.replace(SMALL, fy=SMALL.fx * 1.012)   # 1.2 % aspect: pixels off the isotropic polynomial
    plan = L.render_plan(lens, SMALL_SIZE)
    assert plan.kind == "remap" and plan.proxy == "ftheta" and plan.fit_error_px > L.FIT_GATE_PX
    assert plan.ftheta == (0.0, 1.0 / plan.f, 0.0, 0.0, 0.0, 0.0)   # the equidistant proxy the renderer traces
    w, h = plan.render_size
    assert w == h and (plan.cx, plan.cy) == (w / 2, h / 2)
    model = L.lens_model(lens)
    assert plan.f >= L.PROXY_OVERSAMPLE * max(lens.fx, lens.fy) * model._slope(np.linspace(0, model.max_theta, 50)).max() - 1e-9


@pytest.mark.parametrize("kind", ["anisotropic_fisheye", "pinhole"])
def test_the_remap_reproduces_the_lens(kind):
    """Trace the proxy, remap, and compare with tracing the target lens directly: the same pixels black, the rest
    within the bilinear error of an oversampled smooth image."""
    lens = dataclasses.replace(SMALL, fy=SMALL.fx * 1.012) if kind == "anisotropic_fisheye" else dataclasses.replace(
        SMALL, model="opencv_pinhole", k=(-0.12, 0.02, 0.001, -0.0008, 0.001), max_fov_deg=100.0)
    plan = L.render_plan(lens, SMALL_SIZE)
    assert plan.kind == "remap"
    if plan.proxy == "ftheta":
        proxy = L.Equidistant(plan.f, plan.cx - L.RENDER_PIXEL_ORIGIN, plan.cy - L.RENDER_PIXEL_ORIGIN,
                              math.radians(lens.max_fov_deg) / 2)
    else:
        proxy = L.Pinhole(plan.f, plan.cx, plan.cy)
    rendered, _ = _trace(proxy, plan.render_size)
    expected, valid = _trace(L.lens_model(lens), SMALL_SIZE)
    frames = np.stack([rendered, rendered[::-1, ::-1]])            # a leading env axis
    remapped = plan.remap(frames)
    assert remapped.shape == (2, SMALL_SIZE[1], SMALL_SIZE[0], 3) and remapped.dtype == np.uint8
    np.testing.assert_array_equal(plan.remap.outside, ~valid)
    assert (remapped[0][~valid] == 0).all()
    error = np.abs(remapped[0].astype(int) - expected.astype(int))[valid]
    assert error.mean() < 0.6 and np.percentile(error, 99.9) <= 4, (error.mean(), error.max())
    # depth / labels sample the nearest proxy pixel, never blend across an edge
    labels = np.arange(np.prod(plan.render_size)).reshape(plan.render_size[1], plan.render_size[0], 1).astype(np.int32)
    picked = plan.remap(labels)[..., 0][valid]
    assert set(np.unique(picked)) <= set(labels.ravel())


def test_the_remap_samples_each_target_pixel_at_its_own_ray():
    "Geometry alone: every target pixel's proxy coordinate projects back to the target pixel."
    lens = dataclasses.replace(LENS, fy=LENS.fx * 1.012)
    plan = L.render_plan(lens, SMALL_SIZE)
    proxy = L.Equidistant(plan.f, plan.cx - L.RENDER_PIXEL_ORIGIN, plan.cy - L.RENDER_PIXEL_ORIGIN,
                          math.radians(lens.max_fov_deg) / 2)
    remap = plan.remap
    xy = np.stack([remap.x0 + remap.wx, remap.y0 + remap.wy], axis=-1)
    rays, _ = proxy.unproject(xy)
    uv, _ = L.lens_model(lens).project(rays)
    inside = ~remap.outside
    np.testing.assert_allclose(uv[inside], _grid(*SMALL_SIZE)[inside], atol=1e-6)


def test_the_example_head_size_is_not_mistaken_for_a_wrist_proxy():
    "A remap proxy never takes an observation preset's size (the shared cameras would downscale it)."
    from realm.sim.camera_rules import OBSERVATION_SIZES

    lens = dataclasses.replace(SMALL, fy=SMALL.fx * 1.012)
    assert L.render_plan(lens, SMALL_SIZE).render_size not in OBSERVATION_SIZES
