"""realm.config.engine.EngineSettings and the pure engine-configuration decisions that consume it (host only).

Every probe knob of the simulator bindings is read by ``EngineSettings.from_env`` with the defaults the benchmark
runs; the split presets (realm/sim/{presets,newton_cfg,render_cfg}.py) build plain field dicts from it, and the
shared engine resolves its parts through ``presets.resolve_shared``."""
from __future__ import annotations

import ast
import dataclasses
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from realm.config.engine import (
    DEPTH_CAP,
    MIMIC_MODE,
    NEWTON_SUBSTEPS,
    EngineSettings,
    parse_overrides,
)
from realm.sim import newton_cfg, presets, render_cfg

ROOT = Path(__file__).resolve().parents[1]

#: (variable, raw, field, parsed): the semantics each consumer had when it read the variable itself.
CASES = [
    ("REALM_MJWARP_OVERRIDES", "tolerance=1e-8, cone=elliptic,impratio=3,x=true",
     "mjwarp_overrides", (("tolerance", 1e-8), ("cone", "elliptic"), ("impratio", 3), ("x", True))),
    ("REALM_MJWARP_OVERRIDES", "  ", "mjwarp_overrides", ()),
    ("REALM_NEWTON_COLLIDE_HZ", "480", "newton_collide_hz", 480.0),
    ("REALM_NEWTON_CONTACT_GAP", "authored", "newton_contact_gap", None),
    ("REALM_NEWTON_CONTACT_GAP", "OFF", "newton_contact_gap", None),
    ("REALM_NEWTON_CONTACT_GAP", "", "newton_contact_gap", None),
    ("REALM_NEWTON_CONTACT_GAP", "0.01", "newton_contact_gap", 0.01),
    ("REALM_NEWTON_SUBSTEPS", "8", "newton_substeps", 8),
    ("REALM_NEWTON_DEPTH_CAP", "", "newton_depth_cap", DEPTH_CAP),
    ("REALM_NEWTON_DEPTH_CAP", " Off ", "newton_depth_cap", None),
    ("REALM_NEWTON_DEPTH_CAP", "0.0", "newton_depth_cap", 0.0),          # only "0" itself means off
    ("REALM_NEWTON_PAD_FRICTION", "None", "newton_pad_friction", False),
    ("REALM_NEWTON_PAD_SOLIMP", "on", "newton_pad_solimp", True),
    ("REALM_NEWTON_PAD_SOLIMP", "0", "newton_pad_solimp", False),
    ("REALM_NEWTON_VLIMIT_MIMIC", " Exempt", "newton_vlimit_mimic", "exempt"),
    ("REALM_NEWTON_UNIFORM_WORLDS", "0", "newton_uniform_worlds", False),
    ("REALM_NEWTON_UNIFORM_WORLDS", "off", "newton_uniform_worlds", True),  # "0" only
    ("REALM_NEWTON_LIMIT_SOLREF", "off", "newton_limit_solref", None),
    ("REALM_NEWTON_LIMIT_SOLREF", "", "newton_limit_solref", None),
    ("REALM_NEWTON_LIMIT_SOLREF", "0.01", "newton_limit_solref", 0.01),
    ("REALM_PHYSX_SELF_COPY", "1", "physx_self_copy", True),
    ("REALM_PHYSX_SELF_COPY", "true", "physx_self_copy", False),          # "1" only
    ("REALM_SHIPPED_ASSETS", " OFF ", "shipped_assets", "off"),
    ("REALM_OVRTX_SETTINGS", "uint a:b=4", "ovrtx_settings", "uint a:b=4"),
    ("REALM_GRIPPER_PHYSX", "free", "gripper_physx", "free"),
    ("REALM_GRIPPER_SERVO", "", "gripper_servo", None),
    ("REALM_GRIPPER_SERVO", "fast", "gripper_servo", "fast"),
    ("REALM_GRIPPER_MOTOR", "implicit", "gripper_motor", "implicit"),
    ("REALM_GRIPPER_PAD_MARGIN", "", "gripper_pad_margin", None),
    ("REALM_GRIPPER_PAD_MARGIN", "0", "gripper_pad_margin", "0"),         # text: "0" was truthy before
    ("REALM_GRIPPER_MIMIC", "0", "gripper_mimic", False),
    ("REALM_GRIPPER_PHYSX_HZ", "240", "gripper_physx_hz", 240),
]


def test_unset_environment_is_the_defaults():
    settings = EngineSettings.from_env({"PATH": "/bin", "BIMAN_NEWTON_SUBSTEPS": "8"})
    assert settings == EngineSettings()
    assert settings.non_defaults() == {} and settings.record({}) == dict(non_default={}, other={})
    settings.require_defaults(diagnostic=False, env={})


def test_defaults_are_the_documented_constants():
    from realm.sim import newton_pad_friction

    s = EngineSettings()
    assert s.newton_collide_hz == newton_cfg.NEWTON_COLLIDE_HZ == 240
    assert s.newton_contact_gap == newton_cfg.NEWTON_CONTACT_GAP == 0.002
    assert s.newton_substeps == NEWTON_SUBSTEPS == 4
    assert s.newton_depth_cap == DEPTH_CAP == 0.002
    assert s.newton_vlimit_mimic == MIMIC_MODE == "leader"
    assert (s.newton_pad_friction, s.newton_pad_solimp) == (True, False)
    assert newton_pad_friction.PAD_IMPEDANCE_DEFAULT == "off"
    assert newton_cfg.NEWTON_LIMIT_SOLREF == (0.004, 1.0)
    assert (s.newton_uniform_worlds, s.physx_self_copy) == (True, False)
    assert (s.gripper_physx, s.gripper_motor, s.gripper_mimic) == ("split", "dc", True)
    # the default jaw mode is grippers.physx_jaw_mode's: tests/test_engine_knobs_grippers.py
    assert (s.ovrtx_settings, s.shipped_assets, s.mjwarp_overrides) == ("", "auto", ())


@pytest.mark.parametrize("env,raw,name,parsed", CASES)
def test_each_knob_parses_as_its_consumer_did(env, raw, name, parsed):
    settings = EngineSettings.from_env({env: raw})
    assert getattr(settings, name) == parsed
    changed = parsed != getattr(EngineSettings(), name)
    assert settings.non_defaults() == ({env: parsed} if changed else {})


@pytest.mark.parametrize("env,raw,match", [
    ("REALM_NEWTON_CONTACT_GAP", "-0.001", "contact gap must be >= 0"),
    ("REALM_NEWTON_VLIMIT_MIMIC", "both", "REALM_NEWTON_VLIMIT_MIMIC must be one of"),
    ("REALM_GRIPPER_PHYSX", "Split", "expected one of"),
    ("REALM_NEWTON_SUBSTEPS", "two", "invalid literal"),
    ("REALM_NEWTON_DEPTH_CAP", "2 mm", "could not convert"),
])
def test_invalid_values_are_refused(env, raw, match):
    with pytest.raises(ValueError, match=match):
        EngineSettings.from_env({env: raw})


def test_every_field_names_its_own_variable():
    names = [f.metadata["env"] for f in dataclasses.fields(EngineSettings)]
    assert len(names) == len(set(names))
    assert all(n.startswith("REALM_") for n in names)
    with pytest.raises(dataclasses.FrozenInstanceError):
        EngineSettings().newton_substeps = 3


def test_record_names_non_defaults_and_unowned_engine_variables():
    env = {"REALM_NEWTON_SUBSTEPS": "4", "REALM_NEWTON_DEPTH_CAP": "off", "REALM_COLLIDER_RULES": "legacy",
           "REALM_NEWTON_EQ_SOLREF": "0.01", "REALM_SEED": "3", "BIMAN_ASSET_SWAP": "x"}
    settings = EngineSettings.from_env(env)
    assert settings.record(env) == dict(non_default={"REALM_NEWTON_DEPTH_CAP": None, "REALM_NEWTON_EQ_SOLREF": "0.01"},
                                        other={"REALM_COLLIDER_RULES": "legacy"})
    with pytest.raises(ValueError, match="outside a diagnostic run"):
        settings.require_defaults(diagnostic=False, env=env)
    settings.require_defaults(diagnostic=True, env=env)
    with pytest.raises(ValueError):                         # an unowned knob alone also counts
        EngineSettings().require_defaults(diagnostic=False, env={"REALM_COLLIDER_RULES": "off"})


def test_parse_overrides():
    assert parse_overrides("") == {}
    assert parse_overrides("a=1,b=-2,c=0.5,d=False,e=pyramidal") == dict(a=1, b=-2, c=0.5, d=False, e="pyramidal")


def test_engine_modules_read_no_environment_themselves():
    """Every engine knob of workstream B's modules goes through EngineSettings (realm/sim/colliders.py: workstream A;
    the grippers' module: tests/test_engine_knobs_grippers.py)."""
    files = ["realm/sim/presets.py", "realm/sim/newton_cfg.py", "realm/sim/render_cfg.py", "realm/sim/articulation.py",
             "realm/sim/articulation_usd.py", "realm/sim/physx_worlds.py", "realm/robots/manipulator.py",
             *sorted(str(p.relative_to(ROOT)) for p in (ROOT / "realm/sim").glob("newton_*.py"))]
    for path in files:
        tree = ast.parse((ROOT / path).read_text())
        reads = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in ("environ", "getenv")]
        assert reads == [], (path, reads)


# ------------------------------------------------------------------------------------------------
# newton_cfg: plain dicts of cfg fields
# ------------------------------------------------------------------------------------------------
def test_solver_fields_and_overrides():
    fields = newton_cfg.mjwarp_solver_fields()
    assert fields == dict(njmax=4096, nconmax=2048, cone="elliptic", integrator="implicitfast", impratio=1000,
                          use_mujoco_contacts=False)
    assert newton_cfg.mjwarp_solver_fields(1200, 800, {"impratio": 10, "cone": "pyramidal"})["impratio"] == 10


def test_overrides_print_once_when_set(capsys):
    assert newton_cfg.mjwarp_overrides(EngineSettings()) == {}
    assert capsys.readouterr().out == ""
    settings = EngineSettings.from_env({"REALM_MJWARP_OVERRIDES": "impratio=10"})
    assert newton_cfg.mjwarp_overrides(settings) == {"impratio": 10}
    assert capsys.readouterr().out == "newton: REALM_MJWARP_OVERRIDES -> {'impratio': 10}\n"


def test_droid_newton_fields(capsys):
    dt = presets.DROID_PHYSICS_DT
    assert newton_cfg.droid_newton_fields(dt, 1, EngineSettings()) == dict(
        max_triangle_pairs=None, num_substeps=4, collision_decimation=2)
    assert newton_cfg.droid_newton_fields(dt, 128, EngineSettings())["max_triangle_pairs"] == 128 * 16_384
    probe = EngineSettings.from_env({"REALM_NEWTON_SUBSTEPS": "8", "REALM_NEWTON_COLLIDE_HZ": "480"})
    assert newton_cfg.droid_newton_fields(dt, 1, probe) == dict(max_triangle_pairs=None, num_substeps=8,
                                                                 collision_decimation=2)
    assert "newton: REALM_NEWTON_COLLIDE_HZ -> 480" in capsys.readouterr().out


def test_one_substep_count_for_both_engines():
    assert newton_cfg.newton_substeps() == NEWTON_SUBSTEPS == 4
    assert newton_cfg.newton_substeps(robot=8) == 8                     # a mounted gripper's own count
    assert newton_cfg.newton_substeps(robot=8, override="3") == 3
    assert newton_cfg.newton_substeps(override=1) == 1


def test_authored_contact_gap_writes_nothing():
    assert newton_cfg.set_newton_contact_gap(EngineSettings(newton_contact_gap=None)) is None


def test_build_physics_cfg_hands_the_snapshot_down(monkeypatch):
    seen = []
    monkeypatch.setattr(presets, "newton_mjwarp_cfg", lambda *a, **kw: seen.append((a, kw)) or kw)
    probe = EngineSettings(newton_substeps=8)
    presets.build_physics_cfg(presets.PRESETS["newton"], settings=probe)
    (args, kw), = seen
    assert args == (False,) and kw["num_substeps"] == 8 and kw["settings"] is probe


# ------------------------------------------------------------------------------------------------
# render_cfg
# ------------------------------------------------------------------------------------------------
def test_ovrtx_legacy_look_alias():
    "``legacy_look`` re-authors OVRTX 0.5's ambient term and eco-mode switch, the line the light draw scales first."
    lines = render_cfg.ovrtx_product_settings("legacy_look;token omni:rtx:post:dlss:execMode=rtxaa")
    assert lines == [render_cfg.OVRTX_AMBIENT_LINE, "bool omni:rtx:rt:ecoMode:enabled = false",
                     'token omni:rtx:post:dlss:execMode = "rtxaa"']


def test_ovrtx_product_settings_from_the_settings():
    settings = EngineSettings(ovrtx_settings="token omni:rtx:post:dlss:execMode=rtxaa; uint omni:rtx:x=4;")
    assert render_cfg.ovrtx_product_settings(settings=settings) == [
        'token omni:rtx:post:dlss:execMode = "rtxaa"', "uint omni:rtx:x = 4"]
    assert render_cfg.ovrtx_product_settings("", settings=settings) == []      # raw text wins
    with pytest.raises(ValueError, match="expected 'type name=value'"):
        render_cfg.ovrtx_product_settings("uint novalue")


def test_rtx_render_modes():
    assert render_cfg.rtx_render_mode_settings("rt") == dict(antialiasing_mode="DLAA")
    assert render_cfg.rtx_render_mode_settings("pt")["carb_settings"]["/rtx/rendermode"] == "PathTracing"
    r = render_cfg.rtx_render_mode_settings("r")
    assert r["enable_shadows"] is False and r["antialiasing_mode"] == "Off" and r["samples_per_pixel"] == 1
    mode = render_cfg.rtx_render_mode_settings("rt")
    mode["antialiasing_mode"] = "Off"                                             # a copy, not the table
    assert render_cfg.RTX_RENDER_MODES["rt"]["antialiasing_mode"] == "DLAA"


def test_presets_reexport_the_split_modules():
    for name in ("newton_mjwarp_cfg", "set_newton_contact_gap", "tune_newton_contacts", "set_mjwarp_model_rows",
                 "newton_collision_decimation", "newton_triangle_pairs", "NEWTON_GEOM_SOLIMP", "MJWARP_NJMAX"):
        assert getattr(presets, name) is getattr(newton_cfg, name), name
    for name in ("build_renderer_cfg", "ovrtx_ambient", "ovrtx_ambient_authored", "OVRTX_AMBIENT_LINE"):
        assert getattr(presets, name) is getattr(render_cfg, name), name


# ------------------------------------------------------------------------------------------------
# one preset resolver for both engines
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("args,parts", [
    ((None, None, None), ("isaacsim_physx", "isaacsim_rtx")),
    (("physx", None, None), ("isaacsim_physx", "isaacsim_rtx")),
    (("newton", None, None), ("newton_mjwarp", "ovrtx")),
    (("smoke", None, None), ("newton_mjwarp", "newton_warp")),
    ((None, "newton", None), ("newton_mjwarp", "ovrtx")),
    (("physx", "newton_mjwarp", None), ("newton_mjwarp", "ovrtx")),
    (("smoke", "newton", None), ("newton_mjwarp", "newton_warp")),
    (("newton", "physx", None), ("isaacsim_physx", "isaacsim_rtx")),
    (("newton", None, "isaacsim_rtx"), ("newton_mjwarp", "isaacsim_rtx")),
    ((None, "isaacsim_physx", "ovrtx"), ("isaacsim_physx", "ovrtx")),     # refused by Backend, not here
])
def test_shared_resolution(args, parts):
    assert presets.resolve_shared(*args) == parts


def test_shared_resolution_refusals_and_backend():
    from realm.sim import shared_backend as backend

    with pytest.raises(ValueError, match="unknown sim preset"):
        presets.resolve_shared("fast")
    with pytest.raises(ValueError, match="the shared engine supports --physics"):
        presets.resolve_shared(None, "ovphysx")
    assert backend.resolve("newton", deterministic=1) == backend.Backend("newton_mjwarp", "ovrtx", True)
    assert backend.DEFAULT == backend.Backend(*presets.resolve_shared())
    assert backend._PHYSICS_ALIASES is presets.SHARED_PHYSICS_ALIASES
    with pytest.raises(ValueError, match="OVRTX is kitless"):
        backend.resolve(None, "isaacsim_physx", "ovrtx")


# ------------------------------------------------------------------------------------------------
# grippers, articulation, PhysX worlds, launcher record
# ------------------------------------------------------------------------------------------------
def test_task_object_limit_solref():
    assert newton_cfg.newton_limit_solref_values(EngineSettings()) == (0.004, 1.0)
    assert newton_cfg.newton_limit_solref_values(EngineSettings(newton_limit_solref=0.01)) == (0.01, 1.0)
    assert newton_cfg.newton_limit_solref_values(EngineSettings(newton_limit_solref=None)) is None


def _stub(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.mark.parametrize("self_copy,expected", [(False, "split"), (True, "original")])
def test_physx_self_copy_switch(simulator, self_copy, expected):
    calls = []
    original = lambda stage, copies, env_ids, usd_only, exclude: calls.append((copies, usd_only))  # noqa: E731
    replicate = simulator("isaaclab_physx.cloner.replicate", _replicate_instances=original)
    from realm.sim.physx_worlds import physx_single_env_sources

    physx_single_env_sources(EngineSettings(physx_self_copy=self_copy))
    copies = [(("/World/envs/env_3/a", "/World/envs/env_{}/a"), [3]), (("/World/envs/env_0/r", "/World/envs/env_{}/r"), [0, 1, 2, 3])]
    replicate._replicate_instances(None, copies, [0, 1, 2, 3], False, True)
    if expected == "original":
        assert calls == [(copies, False)]
    else:
        assert calls == [([copies[1]], True)]


def test_launcher_records_the_engine_settings(monkeypatch, capsys):
    _stub(monkeypatch, "isaaclab")
    _stub(monkeypatch, "isaaclab.app", add_launcher_args=lambda parser: None, launch_simulation=lambda *a, **k: None)
    launcher = importlib.import_module("realm.sim.launcher")    # host-importable: isaaclab is imported at launch
    assert launcher.engine_settings_line(EngineSettings(), {}) == "[realm.sim] engine settings: defaults"
    line = launcher.engine_settings_line(EngineSettings(newton_substeps=8), {"REALM_COLLIDER_RULES": "off"})
    assert line == ("[realm.sim] engine settings: NON-DEFAULT {'REALM_NEWTON_SUBSTEPS': 8} "
                    "other {'REALM_COLLIDER_RULES': 'off'}")
    monkeypatch.setenv("REALM_NEWTON_DEPTH_CAP", "off")
    assert launcher.report_engine_settings().newton_depth_cap is None
    assert "NON-DEFAULT {'REALM_NEWTON_DEPTH_CAP': None}" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------
# Newton pads and worlds: the decisions on plain arrays
# ------------------------------------------------------------------------------------------------
def test_pad_rows_raise_only_the_pads():
    from realm.sim import newton_pad_friction as pads

    condim, torsion, rolling = np.array([3, 4, 3, 6]), np.full(4, 0.001, np.float32), np.array([0, 0, 0.01, 0], np.float32)
    c, t, r = pads.pad_rows(condim, torsion, rolling, [1, 2, 3])
    assert c.tolist() == [3, 6, 6, 6]
    assert t.dtype == np.float32 and np.allclose(t, [0.001, 0.005, 0.005, 0.005])
    assert np.allclose(r, [0, 0.005, 0.01, 0.005])
    assert condim.tolist() == [3, 4, 3, 6]                  # inputs untouched


def test_pad_geoms_across_worlds():
    from realm.sim.newton_pad_friction import pad_geoms

    assert pad_geoms(np.array([[-1, 5, 0, 1], [-1, 5, 9, 7]]), [0, 7]) == [2, 3]
    assert pad_geoms(np.array([[-1, 5]]), [0]) == []


def test_variant_plan():
    from realm.sim.newton_world_layout import variant_plan

    a, b = ("mesh", True, False), ("box", True, False)
    plan = variant_plan({"v0": [a, a, b], "v1": [b, a], "v2": [a, a, b]})
    assert plan == {"v1": ([a], [1, 2, 0])}                  # v0 / v2 already in the layout: untouched
    assert variant_plan({"v0": [a], "v1": [a]}) == {}
