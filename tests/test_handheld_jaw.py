"""The handheld jaw (realm/robots/handheld/jaw.py): opening <-> finger joints through the spec's map (a rack and a
linkage), the squeeze offset that turns a recorded opening into a grasp, the force limit and the drive gains. Host
only."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from realm.robots.handheld.jaw import STABLE_OMEGA_DT, JawModel
from realm.robots.handheld.spec import example_spec

SPEC = example_spec()


def _with_jaw(**changes):
    return dataclasses.replace(SPEC, jaw=dataclasses.replace(SPEC.jaw, **changes))


def test_the_rack_maps_each_finger_to_half_the_opening():
    jaw = JawModel(SPEC)
    q = jaw.joint_targets([0.0, 0.03, 0.09, 0.2, -1.0])
    np.testing.assert_allclose(q["left"], [0.0, 0.015, 0.045, 0.045, 0.0])   # clipped to the map
    np.testing.assert_allclose(q["right"], q["left"])
    np.testing.assert_allclose(jaw.opening(q["left"][:3]), [0.0, 0.03, 0.09])
    assert jaw.fraction(0.045) == pytest.approx(0.5) and jaw.from_fraction(0.5) == pytest.approx(0.045)
    assert jaw.slope("left") == pytest.approx(0.5)


def test_a_linkage_map_interpolates_between_its_rows_and_inverts():
    "A revolute jaw: q = asin(opening / (2 L)) sampled at nine rows; the map is the model between them."
    lever = 0.06
    openings = np.linspace(0.0, 0.1, 9)
    angles = np.arcsin(openings / (2 * lever))
    spec = _with_jaw(type="revolute", map=tuple((o, a, a) for o, a in zip(openings, angles)))
    jaw = JawModel(spec)
    o = np.linspace(0.0, 0.1, 101)
    q = jaw.joint_targets(o)["left"]
    assert np.abs(q - np.arcsin(o / (2 * lever))).max() < 5e-3                # within the rows' chord error
    np.testing.assert_allclose(jaw.opening(q), o, atol=1e-12)                 # exact inverse of the interpolation
    # virtual work: tau = F * d(pad travel)/dq, pad travel = opening / 2 = L sin(q)
    mid = 0.05
    expected = SPEC.jaw.force_limit_n * lever * math.cos(math.asin(mid / (2 * lever)))
    assert jaw.drives()["left"].effort_limit == pytest.approx(expected, rel=0.02)


def test_the_drive_targets_the_squeeze_offset_inside_the_command():
    jaw = JawModel(SPEC)
    offset = SPEC.jaw.squeeze_offset_m
    assert jaw.target_opening(0.05) == pytest.approx(0.05 - offset)
    assert jaw.target_opening(0.001) == 0.0 and jaw.target_opening(1.0) == pytest.approx(jaw.stroke)


def test_a_recorded_grasp_at_the_object_width_squeezes_with_the_force_limit():
    "A handheld recording closes to the object's width; that command alone must hold the object."
    jaw = JawModel(SPEC)
    force = SPEC.jaw.force_limit_n
    width = 0.04
    assert jaw.squeeze_force(width, width) == pytest.approx(force)            # saturated exactly at the offset
    assert jaw.squeeze_force(width, 0.0) == pytest.approx(force)              # never more
    assert jaw.squeeze_force(width, width + SPEC.jaw.squeeze_offset_m) == pytest.approx(0.0)   # touching only
    half = width + 0.5 * SPEC.jaw.squeeze_offset_m
    assert jaw.squeeze_force(width, half) == pytest.approx(0.5 * force)       # linear below saturation
    assert jaw.squeeze_force(width, 0.08) == 0.0                              # open: no contact force


def test_finger_drives_are_critically_damped_and_saturate_at_the_force_limit():
    jaw = JawModel(SPEC)
    for side, drive in jaw.drives().items():
        mass = SPEC.links[SPEC.jaw.joints[side].child].mass_kg
        assert drive.damping ** 2 == pytest.approx(4 * drive.stiffness * mass)
        assert drive.effort_limit == pytest.approx(SPEC.jaw.force_limit_n)    # a rack: one newton per newton
        assert drive.stiffness * 0.5 * SPEC.jaw.squeeze_offset_m == pytest.approx(drive.effort_limit)
        assert drive.velocity_limit == pytest.approx(2.0 * SPEC.jaw.max_speed_m_s * 0.5)


def test_the_solver_step_caps_a_stiff_finger_and_the_force_limit_stays():
    jaw = JawModel(_with_jaw(squeeze_offset_m=0.0005))
    dt = 1.0 / 960
    capped = jaw.drives(dt)["left"]
    mass = SPEC.links["left_finger"].mass_kg
    assert math.sqrt(capped.stiffness / mass) * dt == pytest.approx(STABLE_OMEGA_DT)
    assert capped.effort_limit == pytest.approx(SPEC.jaw.force_limit_n)
    assert jaw.squeeze_force(0.04, 0.0, dt) == pytest.approx(SPEC.jaw.force_limit_n)   # reached deeper, still reached
    own = JawModel(_with_jaw(squeeze_offset_m=0.0005, stiffness=1e6)).drives(dt)["left"]
    assert own.stiffness == 1e6                                                # the spec's own gain is its owner's
