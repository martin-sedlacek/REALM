"""R5.3 reference rollouts with the USDs (tooling/physics/reference_rollouts.py): the cabinet's handle bar and the
switch's revolute joint read with pxr, against the stand-ins the host tests use (tests/test_reference_rollouts.py);
the drawers' planned pull and the switch press on the measured geometry (pxr on the host or in the container)."""
from __future__ import annotations

import numpy as np
import pytest

from tests import test_reference_rollouts as host
from tooling.physics import drawer_probe as dp
from tooling.physics import reference_rollouts as rr

pytest.importorskip("pxr")


def _spec(task):
    return rr.plan_specs(task, "Default", 1234, 1)[0]


@pytest.mark.parametrize("task", ["open_drawer", "close_drawer"])
def test_the_handle_bar_is_on_the_driven_drawer_front(task):
    from tooling.physics.drawer_audit import drawer_geometry

    main = _spec(task).main_object()
    bar = dp.bar_in_file(main.usd_path, main.articulation["joint"])
    geo = drawer_geometry(main.usd_path, main.articulation["joint"])
    lo, hi = geo["box"]
    assert np.all(bar["bar"] >= lo - 1e-6) and np.all(bar["bar"] <= hi + 1e-6)     # on the drawer body
    assert bar["bar"][2] > hi[2] - 0.05                                              # at its front (+Z)
    assert bar["axis"][2] > 0.99                                                     # slides out along +Z
    handle = rr.planned_handle(main)
    stand_in = host.bar_stand_in(main.usd_path, main.articulation["joint"])
    assert abs(handle["out"][2]) < 0.02 and handle["range_m"] == pytest.approx(0.3)
    assert np.linalg.norm(np.asarray(stand_in["bar"]) - bar["bar"]) < 0.02           # the host tests' stand-in


def test_the_measured_drawer_scripts_pull_along_the_axis():
    spec = _spec("open_drawer")
    hand = rr.Hand.at_reset(spec)
    script = rr.drawer_script(spec, hand)
    f = script.facts
    pull = np.asarray(next(w for w in script.waypoints if w.tag == "pull").point) - np.asarray(
        next(w for w in script.waypoints if w.tag == "close").point)
    assert np.allclose(pull, np.asarray(f["out"]) * f["travel_m"])


def test_the_switch_joint_is_the_documented_rocker():
    spec = _spec("push_switch")
    main = spec.main_object()
    joint = rr.revolute_joint(main)
    stand_in = host.switch_stand_in(main)
    assert np.allclose(joint["pivot"], stand_in["pivot"], atol=1e-6)
    assert abs(joint["axis"] @ stand_in["axis"]) == pytest.approx(1.0)
    assert (joint["lower"], joint["upper"]) == pytest.approx((-host.SWITCH_LIMIT, host.SWITCH_LIMIT), abs=1e-4)
    script = rr.push_script(spec, rr.Hand.at_reset(spec), joint)
    assert script.facts["torque_sign"] > 0 and script.facts["press_point"][2] > main.position[2]
