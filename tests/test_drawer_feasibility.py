"""H6a: the closed forms of tooling/physics/drawer_feasibility.py on declared data (host, no pxr, no simulator)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from tooling.physics import drawer_feasibility as F


def test_resistance_at_default_is_the_declared_damping_cap_and_weight():
    r = F.resistance({})
    assert r["c"] == 1000.0 and r["cap"] == pytest.approx(0.1)
    assert r["c"] * r["cap"] == pytest.approx(100.0)              # A-R9: 100 N at the cap
    assert r["friction_physx"] == pytest.approx(0.4595 * 0.7 * 9.81, rel=1e-3) and r["friction_newton"] == 0.0


def test_b_hobj_factors_scale_damping_cap_friction_and_mass():
    r = F.resistance(dict(damping_scale=2.0, max_velocity_scale=0.5, friction_scale=3.0, mass_scale=2.0))
    assert (r["c"], r["cap"]) == pytest.approx((2000.0, 0.05))
    assert r["friction_physx"] == pytest.approx(6 * 0.4595 * 0.7 * 9.81, rel=1e-3)


def test_steady_speed_is_the_viscous_balance_capped():
    r = F.resistance({})
    assert F.steady_speed(50.0, r) == pytest.approx((50.0 - r["friction_physx"]) / 1000.0)
    assert F.steady_speed(500.0, r) == pytest.approx(0.1)          # at the cap
    assert F.steady_speed(1.0, r) == 0.0                           # friction holds it
    assert F.steady_speed(1.0, r, "newton") == pytest.approx(0.001)


def test_strokes_and_steps():
    assert F.stroke_m("open_drawer", "FULL", 0.0) == pytest.approx(0.285)
    assert F.stroke_m("close_drawer", "FULL", 1.0) == pytest.approx(0.285)
    assert F.stroke_m("open_drawer", "SMALL", 0.0) == pytest.approx(0.0375)
    assert F.steps_for(0.3, 0.1) == pytest.approx(45.0) and F.steps_for(0.3, 0.0) == math.inf


def test_pad_force_below_and_at_the_drive_cap():
    torque, pads = F.pad_force(0.6)
    assert torque == pytest.approx(17.0 * (0.7853982 - 0.6)) and pads == pytest.approx((16 * torque, 17.5 * torque))
    assert F.pad_force(0.0)[0] == 4.0                              # far from the target: the 4 N m cap


def test_pinch_angle_inverts_a_monotone_aperture():
    aperture = lambda q: 0.085 * (1 - q / 0.8)                     # noqa: E731
    q = F.pinch_angle(0.02, aperture)
    assert aperture(q) == pytest.approx(0.02, abs=5e-4)
    assert F.pinch_angle(0.2, aperture) == 0.0 and F.pinch_angle(0.0, aperture) == F.GRIP_CLOSED


def test_arm_force_of_a_pure_cartesian_spring_is_kx_dx():
    jac = np.hstack([np.eye(6), np.zeros((6, 1))])                 # a 6-dof Cartesian arm, one idle joint
    f = F.arm_force(jac, [1.0, 0.0, 0.0], 0.05, kq=[0] * 7, kx=[400] * 3 + [15] * 3, limits=[87] * 7)
    assert f == pytest.approx(20.0, rel=1e-4)
    # the IK's per-joint bound and the effort limits clip it
    assert F.arm_force(jac, [1, 0, 0], 0.5, [0] * 7, [400] * 3 + [15] * 3, [87] * 7) == pytest.approx(80.0, rel=1e-4)
    assert F.arm_force(jac, [1, 0, 0], 0.05, [0] * 7, [400] * 3 + [15] * 3, [5] * 7) == pytest.approx(5.0, rel=1e-4)


def test_hobj_fractions_are_none_for_a_strong_pull_and_all_for_none():
    row = dict(task="open_drawer", c=1000.0, cap=0.1, factors={}, openness=0.0, other_steps=100, hold_steps=45,
               grip=1e6, arm=dict(controller=1e6, probe=0.0))
    share = F.hobj_fractions(row, 500, draws=2000)
    assert share["controller"] == 0.0 and share["probe"] == 1.0


def test_a_plan_cell_on_the_stand_ins_fits_the_horizon_at_default():
    rows = F.plan_rows(seeds=(1234,), rollouts=1, stand_in=True, settings=["Default"])
    assert {r["task"] for r in rows} == set(F.TASKS)
    for r in F.merged(rows):
        assert F.verdict(r, 500) == "fits", r["task"]
        assert r["reach_pos"] < 2e-3 and r["margin"]["margin"] > 0.0


def test_the_damping_table_spans_the_options_and_ends():
    row = dict(task="open_drawer", kind="Default", c=1000.0, cap=0.1, factors={}, openness=0.0, other_steps=150,
               hold_steps=45, grip=43.0, arm=dict(controller=66.0, probe=66.0))
    table = F.damping_table([row], 500)
    assert [(t["damping"], t["hobj"]) for t in table][:3] == [(1000.0, "min"), (1000.0, "Default"), (1000.0, "max")]
    assert len(table) == 3 * len(F.DAMPING_OPTIONS)
    d1000 = {t["hobj"]: t for t in table if t["damping"] == 1000.0}
    assert d1000["Default"]["pull_at_cap"] == pytest.approx(100.0 + 0.4595 * 0.7 * 9.81, rel=1e-3)
    assert d1000["max"]["feasible"] is False and d1000["Default"]["feasible"] is True
    low = {t["hobj"]: t for t in table if t["damping"] == 100.0}
    assert all(t["feasible"] for t in low.values()) and low["Default"]["share"] == 0.0
