"""realm.sim.newton_depth_cap: the cap constant, the REALM_NEWTON_DEPTH_CAP knob, the kernel's geometry and the
once-per-process solver hook.

Host without Warp (``make check``): the constant and the knob (warp-free in realm.config.engine) and the NumPy
reference of the rule (realm.sim.newton_math.cap_contact_depth). With CPU Warp
(``uv run --with warp-lang python -m pytest -q tests/test_newton_depth_cap.py``, or the container): the real
module, the kernel launched on CPU against that reference, and the hook against a stand-in
``isaaclab_newton.physics.NewtonManager``. The in-graph callback on a live Newton scene stays GPU-only.
"""
from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest

from realm.config.engine import DEPTH_CAP, EngineSettings
from realm.sim.newton_math import cap_contact_depth as reference, transform_point, transform_point_inverse

ENV = "REALM_NEWTON_DEPTH_CAP"


def test_cap_is_two_millimetres():
    assert DEPTH_CAP == 0.002 == EngineSettings().newton_depth_cap


@pytest.mark.parametrize("raw,expected", [
    (None, 0.002), ("", 0.002), ("  ", 0.002),
    ("0.005", 0.005), (" 0.001 ", 0.001), ("1e-3", 0.001),
    ("off", None), ("OFF", None), ("none", None), ("0", None), (" Off ", None),
])
def test_knob(raw, expected):
    env = {} if raw is None else {ENV: raw}
    assert EngineSettings.from_env(env).newton_depth_cap == expected


def test_knob_rejects_garbage():
    with pytest.raises(ValueError):
        EngineSettings.from_env({ENV: "two millimetres"})


def test_module_reads_the_settings(manager, monkeypatch):
    m = manager[0]
    assert m.DEPTH_CAP == DEPTH_CAP
    for raw, expected in (("", 0.002), ("0.004", 0.004), ("off", None)):
        monkeypatch.setenv(ENV, raw)
        assert m.depth_cap() == expected
        assert m.depth_cap(EngineSettings()) == DEPTH_CAP


# ------------------------------------------------------------------------------------------------
# the rule (NumPy reference) and the kernel on CPU Warp
# ------------------------------------------------------------------------------------------------
def _quat_xyzw(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.r_[axis * np.sin(angle / 2), np.cos(angle / 2)]


_apply, _apply_inverse = transform_point, transform_point_inverse


def _case():
    rng = np.random.default_rng(7)
    n = 12
    shape_body = np.array([-1, 0, 1, 1], np.int32)        # a static shape and three shapes on two bodies
    body_q = np.array([np.r_[[0.1, -0.2, 0.3], _quat_xyzw([1, 2, 3], 0.7)],
                       np.r_[[0.4, 0.1, 0.0], _quat_xyzw([0, 0, 1], -1.1)]])
    shape_margin = np.array([0.0, 0.0005, 0.001, 0.0])
    shape0 = rng.integers(0, 4, n).astype(np.int32)
    shape1 = rng.integers(0, 4, n).astype(np.int32)
    shape0[3], shape1[5] = -1, -1                          # invalid pairs are skipped
    normal = rng.normal(size=(n, 3))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    point0 = rng.normal(scale=0.05, size=(n, 3))
    margin0 = shape_margin[np.maximum(shape0, 0)] + rng.uniform(0, 0.001, n)
    margin1 = shape_margin[np.maximum(shape1, 0)] + rng.uniform(0, 0.001, n)
    # separations from 12 mm deep to 3 mm apart: some capped, some at the cap, some resting / apart
    target = np.array([-0.012, -0.008, -0.0045, -0.003, -0.0021, -0.002, -0.0019, -0.001, 0.0, 0.001, 0.003, -0.02])
    point1 = np.zeros((n, 3))
    identity = np.array([0, 0, 0, 0, 0, 0, 1.0])
    for i in range(n):
        x0 = body_q[shape_body[shape0[i]]] if shape0[i] >= 0 and shape_body[shape0[i]] >= 0 else identity
        x1 = body_q[shape_body[shape1[i]]] if shape1[i] >= 0 and shape_body[shape1[i]] >= 0 else identity
        radii = (margin0[i] - shape_margin[max(shape0[i], 0)]) + (margin1[i] - shape_margin[max(shape1[i], 0)])
        w0 = _apply(x0, point0[i])
        tangent = np.cross(normal[i], [0.3, 0.5, 0.8])
        w1 = w0 + normal[i] * (target[i] + radii) + 0.01 * tangent
        point1[i] = _apply_inverse(x1, w1)
    return dict(count=n - 1, shape0=shape0, shape1=shape1, point0=point0, point1=point1, normal=normal,
                margin0=margin0, margin1=margin1, shape_margin=shape_margin, shape_body=shape_body, body_q=body_q)


def test_reference_moves_only_deep_valid_contacts_to_the_cap():
    c = _case()
    expected = reference(cap=DEPTH_CAP, **c)
    moved = np.linalg.norm(expected - c["point1"], axis=1) > 1e-9
    assert moved[[0, 1, 2]].all() and not moved[[3, 5, 6, 7, 8, 9, 10, 11]].any()
    for i in (0, 1, 2):                                   # the moved ones now sit exactly at the cap
        x0 = c["body_q"][c["shape_body"][c["shape0"][i]]] if c["shape_body"][c["shape0"][i]] >= 0 else [0] * 6 + [1]
        x1 = c["body_q"][c["shape_body"][c["shape1"][i]]] if c["shape_body"][c["shape1"][i]] >= 0 else [0] * 6 + [1]
        radii = (c["margin0"][i] - c["shape_margin"][c["shape0"][i]]) + (c["margin1"][i] - c["shape_margin"][c["shape1"][i]])
        separation = c["normal"][i] @ (_apply(x1, expected[i]) - _apply(x0, c["point0"][i])) - radii
        assert separation == pytest.approx(-DEPTH_CAP, abs=1e-12)


def test_kernel_matches_the_reference_on_cpu(manager):
    import warp as wp

    cap_contact_depth = manager[0].cap_contact_depth

    c = _case()
    expected = reference(cap=DEPTH_CAP, **c)
    n = len(c["shape0"])
    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    point1 = wp.array(f32(c["point1"]), dtype=wp.vec3, device="cpu")
    wp.launch(cap_contact_depth, dim=n, device="cpu", inputs=[
        wp.array([c["count"]], dtype=int, device="cpu"),
        wp.array(c["shape0"], dtype=int, device="cpu"), wp.array(c["shape1"], dtype=int, device="cpu"),
        wp.array(f32(c["point0"]), dtype=wp.vec3, device="cpu"), point1,
        wp.array(f32(c["normal"]), dtype=wp.vec3, device="cpu"),
        wp.array(f32(c["margin0"]), dtype=float, device="cpu"), wp.array(f32(c["margin1"]), dtype=float, device="cpu"),
        wp.array(f32(c["shape_margin"]), dtype=float, device="cpu"),
        wp.array(c["shape_body"], dtype=int, device="cpu"),
        wp.array(f32(c["body_q"]), dtype=wp.transform, device="cpu"), float(DEPTH_CAP)])
    got = point1.numpy()
    np.testing.assert_allclose(got, expected, atol=2e-6)
    moved = np.linalg.norm(expected - c["point1"], axis=1) > 1e-9
    # deep valid contacts within count moved; the invalid pairs, the shallow ones and the one past count did not
    assert moved[[0, 1, 2]].all() and not moved[[3, 5, 6, 7, 8, 9, 10, 11]].any()


# ------------------------------------------------------------------------------------------------
# the solver hook, against a stand-in NewtonManager
# ------------------------------------------------------------------------------------------------
@pytest.fixture
def manager(monkeypatch):
    """(realm.sim.newton_depth_cap imported against a stand-in NewtonManager, the manager, its calls)."""
    pytest.importorskip("warp")
    calls = []

    class NewtonManager:
        _state_force_callbacks = []
        _contacts = None

        @classmethod
        def initialize_solver(cls):
            calls.append("initialize")

        @classmethod
        def register_state_force_callback(cls, fn):
            cls._state_force_callbacks.append(fn)

        @classmethod
        def get_model(cls):
            return None

    physics = types.ModuleType("isaaclab_newton.physics")
    physics.NewtonManager = NewtonManager
    package = types.ModuleType("isaaclab_newton")
    package.physics = physics
    monkeypatch.setitem(sys.modules, "isaaclab_newton", package)
    monkeypatch.setitem(sys.modules, "isaaclab_newton.physics", physics)
    monkeypatch.delitem(sys.modules, "realm.sim.newton_depth_cap", raising=False)
    return importlib.import_module("realm.sim.newton_depth_cap"), NewtonManager, calls


def test_hook_installs_once_and_registers_one_callback_per_scene(manager, monkeypatch):
    module, NewtonManager, calls = manager
    install_newton_depth_cap = module.install_newton_depth_cap
    monkeypatch.delenv(ENV, raising=False)
    install_newton_depth_cap()
    wrapped = NewtonManager.initialize_solver.__func__
    install_newton_depth_cap()                                   # idempotent
    assert NewtonManager.initialize_solver.__func__ is wrapped
    NewtonManager.initialize_solver()
    NewtonManager.initialize_solver()                            # same scene: still one callback
    assert calls == ["initialize", "initialize"]
    assert len(NewtonManager._state_force_callbacks) == 1
    assert NewtonManager._state_force_callbacks[0]._realm_depth_cap
    NewtonManager._state_force_callbacks.clear()                 # a new scene clears the callbacks
    NewtonManager.initialize_solver()
    assert len(NewtonManager._state_force_callbacks) == 1
    NewtonManager._state_force_callbacks[0](types.SimpleNamespace(body_q=None))   # no contacts yet: a no-op


def test_hook_off_leaves_the_manager_alone(manager, monkeypatch):
    module, NewtonManager, calls = manager
    install_newton_depth_cap = module.install_newton_depth_cap
    original = NewtonManager.initialize_solver.__func__
    monkeypatch.setenv(ENV, "off")
    install_newton_depth_cap()
    assert NewtonManager.initialize_solver.__func__ is original
    NewtonManager.initialize_solver()
    assert NewtonManager._state_force_callbacks == [] and calls == ["initialize"]
