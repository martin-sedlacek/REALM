"""Newton setup around ``sim.reset()`` (realm.sim.newton_setup), both builders: the pure tuning decisions and the
adapter's write order and ``newton:`` log lines, on stand-ins for the writers it calls and isaaclab_newton. The expected lines
are the ones the builders printed before the two sequences became one (main 37c5209, checked old against new on the
same stand-ins)."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.sim import newton_setup as ns


def test_timeconst_parses_the_off_spellings():
    for off in (None, "off", "OFF", "none", "None", ""):
        assert ns.timeconst(off) is None
    assert ns.timeconst("0.004") == 0.004 and ns.timeconst(0.01) == 0.01
    with pytest.raises(ValueError):
        ns.timeconst("soft")


def test_droid_tuning_reads_its_two_knobs():
    assert ns.droid_tuning({}) == ns.NewtonTuning(eq_timeconst=0.004, geom_timeconst=0.004, log=True)
    tuning = ns.droid_tuning({"REALM_NEWTON_EQ_SOLREF": "off", "REALM_NEWTON_GEOM_SOLREF": "0.01"})
    assert (tuning.eq_timeconst, tuning.geom_timeconst, tuning.gripper) == (None, 0.01, None)
    assert ns.droid_tuning({"REALM_NEWTON_GEOM_SOLREF": "none"}).geom_timeconst is None


def test_shared_tuning_follows_knobs_and_gripper():
    tuning = ns.shared_tuning(BimanualKnobs(), environ={})
    assert tuning == ns.NewtonTuning(eq_timeconst=0.004, geom_timeconst=ns.NEWTON_GEOM_SOLREF)
    assert not tuning.log                                   # the shared engine never printed these lines
    off = BimanualKnobs.from_env({"BIMAN_NEWTON_FINGER_MIMIC": "0"})
    assert ns.shared_tuning(off, environ={}).eq_timeconst is None
    assert ns.shared_tuning(BimanualKnobs.from_env({"BIMAN_NEWTON_EQ_SOLREF": "0.002"}), environ={}).eq_timeconst == 0.002
    plain = SimpleNamespace(name="yubi", parameters={})
    tuning = ns.shared_tuning(BimanualKnobs(), plain, {})
    assert (tuning.gripper, tuning.pad_solref, tuning.pad_friction) == ("yubi", None, None)
    own = SimpleNamespace(name="spec", parameters={"pad_solref": 0.003})
    assert ns.shared_tuning(BimanualKnobs(), own, {}).pad_solref == 0.003
    env = {"REALM_GRIPPER_PAD_SOLREF": "0.005", "REALM_GRIPPER_PAD_FRICTION": "1.5"}
    tuning = ns.shared_tuning(BimanualKnobs(), own, env)
    assert (tuning.pad_solref, tuning.pad_friction) == (0.005, 1.5)
    assert ns.shared_tuning(BimanualKnobs(), None, env).pad_solref is None      # no gripper: env ignored


def test_shared_tuning_geom_knob_keeps_authored_contacts():
    assert ns.shared_tuning(BimanualKnobs(), environ={"REALM_NEWTON_GEOM_SOLREF": "off"}).geom_timeconst is None
    assert ns.shared_tuning(BimanualKnobs(), environ={"REALM_NEWTON_GEOM_SOLREF": "0.01"}).geom_timeconst == 0.01


def test_equality_labels_name_bodies_for_connect_and_weld_joints_otherwise():
    bodies, joints = ["/w/a", "/w/Robot/left_pad", "/w/Robot/right_pad"], ["/w/Robot/finger_joint"]
    assert ns.equality_labels([0, 1, 2, 9], [1, 2, 0, 0], [2, 5, 7, 0], bodies, joints) == [
        "connect(left_pad-right_pad)", "weld(right_pad-5)", "joint(finger_joint-7)", "9(finger_joint-finger_joint)"]


def test_gripper_pad_column_tiles_one_world_mask():
    rows = np.zeros((2, 3, 2), np.float32)
    out = ns.gripper_pad_column(rows, np.array([False, True, True]), 0.003, 2)
    assert out is rows
    np.testing.assert_array_equal(rows[..., 0], np.float32([[0, 0.003, 0.003]] * 2))
    assert not rows[..., 1].any()


class _Arr:
    def __init__(self, data):
        self.data = np.array(data)
        self.size, self.ndim = self.data.size, self.data.ndim

    def numpy(self):
        return self.data.copy()

    def assign(self, values):
        self.data = np.array(values)


@pytest.fixture
def stand_ins(monkeypatch):
    """The writers newton_setup calls recorded, isaaclab_newton a stand-in model (3 worlds, 5 geoms, 2 equality rows)."""
    calls = []
    model = SimpleNamespace(eq_type=_Arr([[0, 2]] * 3), eq_obj1id=_Arr([[1, 0]] * 3), eq_obj2id=_Arr([[2, 7]] * 3),
                            geom_condim=_Arr([[3, 4, 4, 3, 6]] * 3), geom_solref=_Arr(np.zeros((3, 5, 2))),
                            geom_friction=_Arr(np.ones((3, 5, 3))))
    nm = SimpleNamespace(body_key=["/w/a", "/w/Robot/left_pad", "/w/Robot/right_pad"],
                         joint_key=["/w/Robot/finger_joint"])
    physics = types.ModuleType("isaaclab_newton.physics")
    physics.NewtonManager = SimpleNamespace(_solver=SimpleNamespace(mjw_model=model, model=nm))
    monkeypatch.setitem(sys.modules, "isaaclab_newton", types.ModuleType("isaaclab_newton"))
    monkeypatch.setitem(sys.modules, "isaaclab_newton.physics", physics)

    def rows(**values):
        calls.append(("set_mjwarp_model_rows", values))
        return {k: np.zeros((3, 2, 2)) for k in values}

    monkeypatch.setattr(ns, "set_mjwarp_model_rows", rows)
    monkeypatch.setattr(ns, "tune_newton_contacts", lambda *a: calls.append(("tune_newton_contacts", a)))
    monkeypatch.setattr(ns, "set_newton_contact_gap", lambda: calls.append("set_newton_contact_gap"))
    monkeypatch.setattr(ns, "set_pad_links", lambda links: calls.append(("set_pad_links", links)))
    return calls, model


def test_droid_sequence_and_lines(stand_ins, capsys):
    calls, _ = stand_ins
    ns.before_reset(("left_inner_finger", "right_inner_finger"))
    ns.after_reset(ns.droid_tuning({}))
    assert calls == [("set_pad_links", ("left_inner_finger", "right_inner_finger")),
                     ("set_mjwarp_model_rows", {"eq_solref": (0.004, 1.0)}),
                     ("tune_newton_contacts", (0.004,)), "set_newton_contact_gap"]
    assert capsys.readouterr().out.splitlines() == [
        "newton: 2 equality rows set to solref (0.004, 1): connect(left_pad-right_pad), joint(finger_joint-7)",
        "newton: geom contacts set to solref (0.004, 1), solimp (0.95, 0.99, 0.001, 0.5, 2.0)"]
    calls.clear()
    ns.after_reset(ns.droid_tuning({"REALM_NEWTON_EQ_SOLREF": "off", "REALM_NEWTON_GEOM_SOLREF": "off"}))
    assert calls == ["set_newton_contact_gap"] and capsys.readouterr().out == ""


def test_shared_sequence_and_lines(stand_ins, capsys):
    calls, model = stand_ins
    ns.after_reset(ns.shared_tuning(BimanualKnobs(), environ={}))
    assert calls == [("set_mjwarp_model_rows", {"eq_solref": (0.004, 1.0)}), ("tune_newton_contacts", (0.004,)),
                     "set_newton_contact_gap"]
    assert capsys.readouterr().out == ""                   # the shared engine's tuning prints nothing
    calls.clear()
    gripper = SimpleNamespace(name="spec", parameters={"pad_solref": 0.003})
    ns.after_reset(ns.shared_tuning(BimanualKnobs(), gripper, {"REALM_GRIPPER_PAD_FRICTION": "1.5"}))
    assert calls[-1] == "set_newton_contact_gap"           # the gripper's pads before the gap, after the contacts
    assert capsys.readouterr().out.splitlines() == ["newton: spec pad contacts at solref 0.003 s on 6 geoms",
                                                    "newton: spec pad friction 1.5 on 6 geoms"]
    np.testing.assert_allclose(model.geom_solref.data[..., 0], [[0, 0.003, 0.003, 0, 0]] * 3)
    np.testing.assert_allclose(model.geom_friction.data[..., 0], [[1, 1.5, 1.5, 1, 1]] * 3)


def test_constants_are_one_block(simulator):
    from realm.sim import scene_builder
    from realm.sim import shared_backend as backend
    from realm.sim.presets import NEWTON_GEOM_SOLIMP

    assert ns.NEWTON_GEOM_SOLIMP is NEWTON_GEOM_SOLIMP
    assert BimanualKnobs().newton_eq_solref == ns.NEWTON_EQ_SOLREF
    for name in ("NEWTON_GEOM_SOLREF", "NEWTON_EQ_SOLREF", "newton_contact_tuning", "newton_equality_tuning"):
        assert not hasattr(scene_builder, name) and not hasattr(backend, name)
