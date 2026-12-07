"""V-LIGHT in place (NOTE 85.2): a kept scene takes the next wave's light draw by writing the light values its build
would author, instead of being rebuilt, on a preset whose ``SimPreset.light_in_place`` is True (Newton + OVRTX). On
PhysX + Kit RTX (False: in-place frames measured brighter than a fresh build's, maintainer decision D2) every
V-LIGHT wave builds fresh, as a refused rebind does.

- ``realm.sim.lights.light_writes``: the writes between two builds' light entities, refused for anything but a
  light's intensity, colour or turn.
- ``realm.sim.relight.write_ovrtx``: the same values and every product's ambient term go into OVRTX's own stage.
- DROID: ``DroidReader.rebind`` onto another V-LIGHT wave relights with the two plans' light entities.
- Builds per cell through the driver (the replay fakes): one per V-LIGHT cell on Newton, one per wave on PhysX.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from realm.sim import presets
from realm.sim.lights import LightRefused, LightWrite, light_rebinds, light_writes
from realm.sim.step_rules import key_light_quat_wxyz
from realm.robots import registry


def _cfg(name, **fields):
    return type(name, (SimpleNamespace,), {})(**fields)


def _light(kind, prim_path, intensity, color, rot=(0.0, 0.0, 0.0, 1.0), **extra):
    return SimpleNamespace(prim_path=prim_path, spawn=_cfg(kind, intensity=intensity, color=color, **extra),
                           init_state=_cfg("InitialStateCfg", pos=(0.0, 0.0, 0.0), rot=rot))


def test_light_rebinds_only_between_two_draws_or_the_same():
    a, b = dict(scale=1.2, color=[1, 0.9, 0.8]), dict(scale=0.5, color=[0.8, 0.9, 1])
    assert light_rebinds(None, None, True) and light_rebinds(a, a, True) and light_rebinds(a, b, True)
    assert not light_rebinds(None, a, True) and not light_rebinds(a, None, True)
    # a preset that does not take a draw in place keeps only the same draw
    assert light_rebinds(None, None, False) and light_rebinds(a, a, False)
    assert not light_rebinds(a, b, False) and not light_rebinds(None, a, False)


def test_light_in_place_is_preset_data_newton_ovrtx_only():
    """D2: in place on Newton + OVRTX (G2 pass), not on PhysX + Kit RTX (G1 fail) nor the unmeasured Warp renderer;
    an override takes the value of the pair it lands on."""
    # a solver preset of the registry was not measured in place
    measured = dict(newton=True, physx=False, smoke=False)
    assert {name: p.light_in_place for name, p in presets.PRESETS.items()} == {name: measured.get(name, False)
                                                                               for name in registry.presets()}
    assert set(measured) <= set(registry.presets())
    assert presets.DEFAULT_PRESET == "physx" and not presets.resolve_preset(None).light_in_place
    assert not presets.resolve_preset("newton", renderer="newton_warp").light_in_place
    assert not presets.resolve_preset("newton", renderer="isaacsim_rtx").light_in_place
    assert presets.resolve_preset("smoke", renderer="ovrtx").light_in_place
    assert presets.resolve_preset("newton", device="cuda:1").light_in_place


def test_light_writes_are_the_drawn_values_per_prim():
    built = {"light": _light("DomeLightCfg", "/World/DomeLight", 700.0, (1.0, 0.9, 0.8)),
             "key": _light("DistantLightCfg", "/World/KeyLight", 1500.0, (1.0, 0.9, 0.8), angle=12.0),
             "lamp": _light("DiskLightCfg", "{ENV_REGEX_NS}/Lamp", 10.0, (1.0, 1.0, 1.0), radius=0.5)}
    new = {"light": _light("DomeLightCfg", "/World/DomeLight", 350.0, (0.8, 0.9, 1.0)),
           "key": _light("DistantLightCfg", "/World/KeyLight", 750.0, (0.8, 0.9, 1.0), angle=12.0,
                         rot=(0.1, 0.0, 0.0, 0.995)),
           "lamp": _light("DiskLightCfg", "{ENV_REGEX_NS}/Lamp", 10.0, (1.0, 1.0, 1.0), radius=0.5)}
    writes = light_writes(built, new, num_envs=2)
    assert writes == [LightWrite("/World/KeyLight", 750.0, (0.8, 0.9, 1.0), (0.1, 0.0, 0.0, 0.995)),
                      LightWrite("/World/DomeLight", 350.0, (0.8, 0.9, 1.0))]
    new["lamp"].spawn.intensity = 5.0
    lamps = [w for w in light_writes(built, new, num_envs=2) if w.path.endswith("Lamp")]
    assert [w.path for w in lamps] == ["/World/envs/env_0/Lamp", "/World/envs/env_1/Lamp"]
    assert light_writes(built, built, num_envs=2) == []


@pytest.mark.parametrize("change", ["texture", "radius", "position", "kind", "added"])
def test_anything_but_intensity_colour_or_turn_needs_a_new_scene(change):
    built = {"light": _light("DomeLightCfg", "/World/DomeLight", 700.0, (1, 1, 1), texture_file="a.hdr", radius=1.0)}
    new = {"light": _light("DomeLightCfg", "/World/DomeLight", 300.0, (1, 0.9, 0.8), texture_file="a.hdr", radius=1.0)}
    if change == "texture":
        new["light"].spawn.texture_file = "b.hdr"
    elif change == "radius":
        new["light"].spawn.radius = 2.0
    elif change == "position":
        new["light"].init_state.pos = (0.0, 0.0, 1.0)
    elif change == "kind":
        new["light"].spawn = _cfg("SphereLightCfg", **vars(new["light"].spawn))
    else:
        new["work"] = _light("DiskLightCfg", "{ENV_REGEX_NS}/Work", 5.0, (1, 1, 1))
    with pytest.raises(LightRefused):
        light_writes(built, new, num_envs=1)


def test_write_ovrtx_writes_the_lights_and_every_product_s_ambient_term(simulator, monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "ovrtx", SimpleNamespace(PrimMode=SimpleNamespace(EXISTING_ONLY="existing"),
                                                              Semantic=SimpleNamespace(XFORM_MAT4x4="mat4")))
    from realm.sim import relight
    from realm.sim.render_cfg import ovrtx_ambient_value

    renderer = SimpleNamespace(write_attribute=lambda paths, name, values, **kw: calls.append(
        (list(paths), name, np.asarray(values, float).round(6).tolist(), kw.get("semantic"))))
    backend = SimpleNamespace(backend=SimpleNamespace(renderer=renderer), _render_product_paths=["/R0/P", "/R1/P"])
    light = dict(scale=0.5, color=[1.0, 0.8, 0.6], tilt=10.0, azimuth=0.3)
    rot = tuple(float(v) for v in np.roll(key_light_quat_wxyz(10.0, 0.3), -1))
    writes = [LightWrite("/World/DomeLight", 350.0, (1.0, 0.8, 0.6)),
              LightWrite("/World/KeyLight", 750.0, (1.0, 0.8, 0.6), rot)]
    assert relight.write_ovrtx(backend, writes, light) == 2
    names = [call[1] for call in calls]
    assert names == ["inputs:intensity", "inputs:color", "omni:xform", "omni:resetXformStack",
                     "omni:rtx:rt:ambientLight:intensity", "omni:rtx:rt:ambientLight:color"]
    assert calls[0][:3] == (["/World/DomeLight", "/World/KeyLight"], "inputs:intensity", [350.0, 750.0])
    assert calls[2][0] == ["/World/KeyLight"] and calls[2][3] == "mat4"
    matrix = np.asarray(calls[2][2][0])
    turned = relight.light_matrix(writes[1])
    np.testing.assert_allclose(matrix, turned.round(6))
    np.testing.assert_allclose(turned[:3, :3].T @ [0, 0, 1], turned[2, :3])   # rows: the rotation transposed
    intensity, color = ovrtx_ambient_value(light)
    assert calls[4][:3] == (["/R0/P", "/R1/P"], "omni:rtx:rt:ambientLight:intensity", [intensity, intensity])
    np.testing.assert_allclose(calls[5][2], [list(color)] * 2, atol=1e-6)


# ----- DROID -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("preset", ["newton", "physx"])
def test_a_droid_rebind_onto_another_light_draw_relights_with_both_plans_entities(preset, monkeypatch):
    "Newton + OVRTX writes the draw; PhysX + Kit RTX refuses it (``light_in_place`` False: the wave builds fresh)."
    from tests.fakes import droid_env as harness

    module, _ = harness.load(monkeypatch)
    calls = []
    built_plan = SimpleNamespace(num_envs=1, env_specs=[SimpleNamespace(extras=dict(light=dict(scale=1.5)))])
    plan = SimpleNamespace(num_envs=1, env_specs=[SimpleNamespace(extras=dict(light=dict(scale=0.5)))])
    entities = {id(built_plan): {"light": _light("DomeLightCfg", "/World/DomeLight", 1050.0, (1, 0.9, 0.8))},
                id(plan): {"light": _light("DomeLightCfg", "/World/DomeLight", 350.0, (0.8, 0.9, 1))}}
    reader = object.__new__(module.DroidReader)
    reader.h = SimpleNamespace(plan=built_plan, sim="sim", scene=SimpleNamespace(stage="stage"),
                               cameras={"wrist": "camera"})
    reader.definition, reader.preset = "DROID", presets.PRESETS[preset]
    renderer = reader.preset.renderer
    monkeypatch.setattr(module, "lit_entities", lambda p, definition, preset: entities[id(p)])
    monkeypatch.setattr(module, "relight", lambda *args, **kwargs: calls.append((args, kwargs)))
    if preset == "physx":
        with pytest.raises(LightRefused, match="light_in_place=False"):
            reader.relight(plan)
        assert calls == []
        return
    reader.relight(plan)
    (args, kwargs), = calls
    assert args == ("sim", "stage", {"wrist": "camera"}, renderer,
                    [LightWrite("/World/DomeLight", 350.0, (0.8, 0.9, 1.0))], dict(scale=0.5))
    assert kwargs["kit_ambient"].keywords == dict(renderer=renderer)    # apply_ambient_light, as at build


# ----- builds per cell through both drivers ----------------------------------------------------------------------

@pytest.mark.parametrize("engine, builds", [("newton", 1), ("physx", 4)])
def test_a_v_light_cell_builds_once_on_newton_and_per_wave_on_physx(engine, builds, monkeypatch, tmp_path):
    """Four rollouts, one env per wave (V-LIGHT is serial on both engines): on Newton one build and three rebinds, on
    PhysX a build per wave (the a50 count, tmp/code-quality/stage2/a50_count_builds.py; 4 builds before this change)."""
    import tests.test_driver_replay as replay

    kind = replay.droid_driver.SUPPORTED_PERTURBATIONS.index("V-LIGHT")
    options = dict(sim_preset=presets.resolve_preset(engine))
    run, fake = replay.droid_runner(monkeypatch), replay.FakeRealmEnv
    run(tmp_path, perturbation_id=kind, repeats=4, num_envs=4, no_record=True, **options)
    built = [call for call in fake.calls if call[0] == "build"]
    resets = [call for call in fake.calls if call[0] == "reset"]
    assert (len(built), len(resets)) == (builds, 4)
