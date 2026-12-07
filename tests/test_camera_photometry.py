"""The fisheye module's photometry (realm.sim.cameras.FisheyePhotometry): host-only, numpy."""

from __future__ import annotations

import numpy as np
import pytest

from realm.robots.grippers import GRIPPERS
from realm.sim.camera_rules import FisheyePhotometry, fisheye_outside, fisheye_photometry


def yubi(spec=None):
    gripper = GRIPPERS["yubi"]
    lens = gripper.lens
    outside = fisheye_outside(640, 480, lens["cx"], lens["cy"], lens["ftheta"], gripper.circle_fov)
    spec = spec if spec is not None else gripper.parameters["camera"]["photometry"]
    return FisheyePhotometry(640, 480, lens["cx"], lens["cy"], lens["ftheta"], outside, spec), outside, lens


def test_yubi_has_measured_photometry():
    spec = GRIPPERS["yubi"].parameters["camera"]["photometry"]
    v = spec["vignetting"]
    assert v["theta_deg"][0] == 0 and v["gain"][0] == 1.0 and np.all(np.diff(v["theta_deg"]) > 0)
    assert np.all(np.diff(v["gain"]) <= 0)  # falls off monotonically from the axis
    assert "photometry" not in GRIPPERS["specialist"].parameters["camera"]  # no real data yet


def test_exposure_holds_the_target_and_outside_stays_black():
    model, outside, _ = yubi()
    rng = np.random.default_rng(0)
    for level in (40, 128, 220):  # dark, mid and bright scenes all come out at the target mean
        frame = np.clip(rng.normal(level, 25, (480, 640, 3)), 0, 255).astype(np.uint8)
        frame[outside] = 0
        out = model(frame)
        assert out[~outside].mean() == pytest.approx(model.target, abs=3.0)
        assert (out[outside] == 0).all()
    batch = np.stack([frame, frame])
    np.testing.assert_array_equal(model(batch)[1], model(frame))  # per frame, no state


def test_falloff_follows_the_table():
    spec = dict(GRIPPERS["yubi"].parameters["camera"]["photometry"])
    spec["exposure"] = dict(target_srgb_mean=0.0)  # no exposure, tone curve or glare: the falloff alone
    model, outside, lens = yubi(spec)
    frame = np.full((480, 640, 3), 128, np.uint8)
    out = model(frame).astype(float)
    linear = lambda c: np.where(c / 255 <= 0.04045, c / 255 / 12.92, ((c / 255 + 0.055) / 1.055) ** 2.4)
    yy, xx = np.mgrid[0:480, 0:640]
    theta = np.degrees(np.polyval(list(lens["ftheta"])[::-1], np.hypot(xx + 0.5 - lens["cx"], yy + 0.5 - lens["cy"])))
    v = spec["vignetting"]
    for t in (0.0, 50.0, 80.0):
        ring = (~outside) & (np.abs(theta - t) < 1.0)
        assert linear(out[ring]).mean() / linear(128.0) == pytest.approx(np.interp(t, v["theta_deg"], v["gain"]), abs=0.02)


def test_switch_off(monkeypatch):
    spec = GRIPPERS["yubi"].parameters["camera"]["photometry"]
    lens = GRIPPERS["yubi"].lens
    assert fisheye_photometry(640, 480, lens["cx"], lens["cy"], lens["ftheta"], None, spec) is not None
    assert fisheye_photometry(640, 480, lens["cx"], lens["cy"], lens["ftheta"], None, None) is None
    monkeypatch.setenv("REALM_CAMERA_PHOTOMETRY", "0")
    assert fisheye_photometry(640, 480, lens["cx"], lens["cy"], lens["ftheta"], None, spec) is None


def test_jpeg_compression_opt_in(monkeypatch):
    spec = GRIPPERS["yubi"].parameters["camera"]["photometry"]
    lens = GRIPPERS["specialist"].lens
    # the Specialist has no photometry: nothing, unless compression is asked for
    assert fisheye_photometry(720, 720, lens["cx"], lens["cy"], lens["ftheta"], None, None) is None
    monkeypatch.setenv("REALM_CAMERA_JPEG", "40")
    model = fisheye_photometry(720, 720, lens["cx"], lens["cy"], lens["ftheta"], None, None)
    rng = np.random.default_rng(1)
    frame = (rng.random((720, 720, 3)) * 255).astype(np.uint8)
    out = model(frame)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert 2.0 < np.abs(out.astype(float) - frame).mean() < 120.0  # visibly altered, still the frame
    yubi_lens = GRIPPERS["yubi"].lens
    both = fisheye_photometry(640, 480, yubi_lens["cx"], yubi_lens["cy"], yubi_lens["ftheta"], None, spec)
    assert both.jpeg == 40 and both.shading


def test_stream_switch_off(monkeypatch):
    assert GRIPPERS["yubi"].stream and GRIPPERS["specialist"].stream
    monkeypatch.setenv("REALM_CAMERA_STREAM", "0")
    assert GRIPPERS["yubi"].stream is None and GRIPPERS["specialist"].camera_streams(["left", "right"]) == {}
