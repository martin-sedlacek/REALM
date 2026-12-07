"""Order pins for two step sequences that restructurings must keep: ``launcher.install_newton_patches`` (which
Newton runtime patches, in which order, on every call) and ``spawn_normalize.finish_spawn`` (what every spawned
object gets, in which order, per engine and option). Host only: every step is replaced by a recorder, the
simulator modules by stand-ins (tests/fakes/simulator.py); the steps themselves are tested in their own modules."""
from __future__ import annotations

import importlib
import sys
import types

import pytest

#: (module, function) of install_newton_patches, in call order.
NEWTON_PATCHES = [
    ("realm.sim.newton_compat", "install_newton_compat"),
    ("realm.sim.newton_depth_cap", "install_newton_depth_cap"),
    ("realm.sim.newton_velocity_limit", "install_newton_velocity_limits"),
    ("realm.sim.newton_pad_friction", "install_newton_pad_friction"),
]


def _stub_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def launcher(monkeypatch):
    "realm.sim.launcher (host-importable) with a stand-in ``isaaclab.app`` for its launch-time imports."
    _stub_module(monkeypatch, "isaaclab")
    _stub_module(monkeypatch, "isaaclab.app", add_launcher_args=lambda parser: None,
                 launch_simulation=lambda *a, **k: None)
    yield importlib.import_module("realm.sim.launcher")


def test_newton_patches_install_in_order_on_every_call(launcher, monkeypatch):
    calls = []
    for module, name in NEWTON_PATCHES:
        _stub_module(monkeypatch, module, **{name: (lambda n=name: calls.append(n))})
    launcher.install_newton_patches()
    assert calls == [name for _, name in NEWTON_PATCHES]
    # Both launchers call it; a second call goes through every installer again in the same order (each
    # installer is once-per-process itself: tests/test_newton_* pin that per patch).
    launcher.install_newton_patches()
    assert calls == [name for _, name in NEWTON_PATCHES] * 2


# ------------------------------------------------------------------------------------------------
# finish_spawn
# ------------------------------------------------------------------------------------------------
class Prim:
    def GetPath(self):
        return "/World/obj"


@pytest.fixture
def spawn(simulator, monkeypatch):
    """finish_spawn with every step recorded. Returns (finish_spawn, calls)."""
    from realm.sim import spawn_normalize as sn

    calls = []

    def record(name, result=None):
        def step(*args, **kwargs):
            calls.append((name, kwargs) if kwargs else name)
            return result
        return step

    def clone(fn):
        calls.append("clone")
        return fn

    monkeypatch.setattr(sn, "clone", clone)
    monkeypatch.setattr(sn, "newton_decomposition_filter", record("newton_decomposition_filter"))
    monkeypatch.setattr(sn, "is_static_spawn", lambda cfg: calls.append("is_static_spawn") or cfg == "static")
    monkeypatch.setattr(sn, "resolve_collision_api_prims", record("resolve_collision_api_prims", []))
    monkeypatch.setattr(sn, "apply_collider_rules", record("apply_collider_rules", {"rule": 1}))
    monkeypatch.setattr(sn, "select_simready_variants", record("select_simready_variants", ["p"]))
    monkeypatch.setattr(sn, "newton_lock_zero_range_joints", record("newton_lock_zero_range_joints", ["j"]))
    monkeypatch.setattr(sn, "newton_limit_solref", record("newton_limit_solref", ["l"]))
    monkeypatch.setattr(sn, "normalize_spawned", record("normalize_spawned", {}))
    monkeypatch.setattr(sn, "_report", record("_report"))

    def base(prim_path, spawn_cfg, *args, **kwargs):
        calls.append("base")
        return Prim()

    base.__wrapped__ = object()          # an already-cloned UsdFileCfg.func: finish_spawn does not clone again
    return sn.finish_spawn, base, calls


def _names(calls):
    return [c if isinstance(c, str) else c[0] for c in calls]


def test_droid_physx_order(spawn, capsys):
    finish_spawn, base, calls = spawn
    fn = finish_spawn(base, engine="physx", precise=True, grasped=True, hints=("mug",))
    assert calls == []                                   # nothing runs before a spawn on PhysX
    assert isinstance(fn("/World/obj", "dynamic").GetPath(), str)
    assert _names(calls) == ["base", "resolve_collision_api_prims", "is_static_spawn", "apply_collider_rules",
                             "normalize_spawned", "_report"]
    rules = next(c[1] for c in calls if c[0] == "apply_collider_rules")
    assert rules == dict(engine="physx", precise=True, static=False, grasped=True, hints=("mug",))
    assert next(c[1] for c in calls if c[0] == "normalize_spawned") == dict(engine="physx")
    assert "colliders: /World/obj {'rule': 1}" in capsys.readouterr().out


def test_shared_engine_newton_order(spawn, capsys):
    finish_spawn, base, calls = spawn
    fn = finish_spawn(base, engine="newton", variants="newton", lock_zero_range=True, limit_solref=True,
                      log_prefix="newton")
    assert calls == ["newton_decomposition_filter"]       # installed when the spawner is built, before any spawn
    fn("/World/obj", "static")
    assert _names(calls) == ["newton_decomposition_filter", "base", "select_simready_variants",
                             "resolve_collision_api_prims", "is_static_spawn",
                             "apply_collider_rules", "newton_lock_zero_range_joints", "newton_limit_solref", "normalize_spawned", "_report"]
    assert next(c[1] for c in calls if c[0] == "apply_collider_rules")["static"] is True
    out = capsys.readouterr().out
    assert out.index("zero-range joints fixed") < out.index("contact solref") < out.index("SimReady variants")


def test_shared_engine_physx_order_and_clone(spawn):
    finish_spawn, base, calls = spawn
    del base.__wrapped__
    finish_spawn(base, engine="physx", variants="physx", lock_zero_range=True, log_prefix="physx")("/World/obj", None)
    assert _names(calls) == ["clone", "base", "select_simready_variants", "resolve_collision_api_prims",
                             "is_static_spawn", "apply_collider_rules",
                             "newton_lock_zero_range_joints", "normalize_spawned", "_report"]
