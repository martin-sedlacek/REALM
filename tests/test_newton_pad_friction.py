"""Finger pads on Newton (realm.sim.newton_pad_friction): which shapes are pads, and what is written on them.

Host only: a stand-in model with numpy-backed arrays, no Warp or Newton import."""
from __future__ import annotations

import numpy as np

from realm.sim import newton_pad_friction as pads


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values.copy()

    def assign(self, values):
        self.values = np.asarray(values)


class _Model:
    def __init__(self, labels, shape_body, condim):
        self.body_label = labels
        self.shape_body = _Array(shape_body)
        self.mujoco = type("Attrs", (), {})()
        self.mujoco.condim = _Array(condim)
        n = len(shape_body)
        self.shape_material_mu_torsional = _Array(np.full(n, 0.005, np.float32))
        self.shape_material_mu_rolling = _Array(np.zeros(n, np.float32))


LABELS = ["/World/envs/env_0/Robot/base/left_inner_finger", "/World/envs/env_0/Robot/base/right_inner_finger",
          "/World/envs/env_0/Robot/base/left_outer_finger", "/World/envs/env_0/left_inner_finger",
          "/World/envs/env_1/Robot/base/left_inner_finger"]
# shapes: two on each inner finger, one outer finger, one static (-1), one on a non-robot body of the same
# name, one on the second world's finger, one already condim 4
SHAPE_BODY = [0, 0, 1, 1, 2, -1, 3, 4]
CONDIM = [3, 3, 3, 4, 3, 3, 3, 3]


def test_pad_shapes_pick_robot_finger_links_only():
    picked = pads.pad_shapes(LABELS, SHAPE_BODY, ("left_inner_finger", "right_inner_finger"))
    assert picked == [0, 1, 2, 3, 7]


def test_apply_writes_condim_and_coefficients_on_pads_only():
    model = _Model(LABELS, SHAPE_BODY, CONDIM)
    count = pads.apply_pad_friction(model, ("left_inner_finger", "right_inner_finger"))
    assert count == 5
    condim = model.mujoco.condim.values
    assert condim.tolist() == [6, 6, 6, 6, 3, 3, 3, 6]
    rolling = model.shape_material_mu_rolling.values
    torsion = model.shape_material_mu_torsional.values
    for shape in (0, 1, 2, 3, 7):
        assert rolling[shape] == np.float32(pads.PAD_ROLLING_M)
        assert torsion[shape] == np.float32(pads.PAD_TORSION_M)
    for shape in (4, 5, 6):
        assert rolling[shape] == 0.0
        assert torsion[shape] == np.float32(0.005)


def test_no_links_or_no_attribute_is_a_no_op():
    model = _Model(LABELS, SHAPE_BODY, CONDIM)
    assert pads.apply_pad_friction(model, ()) == 0
    assert model.mujoco.condim.values.tolist() == CONDIM
    del model.mujoco.condim
    assert pads.apply_pad_friction(model, ("left_inner_finger",)) == 0


def test_pad_impedance_on_the_pad_geoms_only(monkeypatch):
    monkeypatch.setenv(pads.IMPEDANCE_ENV, "on")
    solver = type("Solver", (), {})()
    solver._realm_pad_shapes = [0, 1, 7]
    # geoms 2 and 3 carry pad shapes (0 in world 0, 7 = the same pad in world 1 on geom 3); 1 sits on geom 3 too
    solver.mjc_geom_to_newton_shape = _Array(np.array([[-1, 5, 0, 1, 4, 5, 6, 2, 3],
                                                        [-1, 5, 9, 7, 4, 5, 6, 2, 3]], np.int32))
    model = type("MjModel", (), {})()
    model.geom_solimp = _Array(np.tile(np.array([0.95, 0.99, 0.001, 0.5, 2.0], np.float32), (2, 9, 1)))
    model.geom_solmix = _Array(np.ones((2, 9), np.float32))
    solver.mjw_model = model
    assert pads.apply_pad_impedance(solver) == 2
    solimp, solmix = model.geom_solimp.values, model.geom_solmix.values
    for g in range(9):
        expected = pads.PAD_SOLIMP if g in (2, 3) else (0.95, 0.99, 0.001, 0.5, 2.0)
        np.testing.assert_allclose(solimp[:, g], np.tile(np.asarray(expected, np.float32), (2, 1)))
        assert np.all(solmix[:, g] == (pads.PAD_SOLMIX if g in (2, 3) else 1.0))
    monkeypatch.delenv(pads.IMPEDANCE_ENV)
    assert pads.apply_pad_impedance(solver) == 0          # off by default
