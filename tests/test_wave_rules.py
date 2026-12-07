"""Wave rules: which cells run one env per wave in each engine (logged, realm.environments.waves) and
plans that do not depend on the wave size."""
from __future__ import annotations

import copy

import dataclasses
import json
import logging

import numpy as np
import pytest

from realm.assets.catalog import Catalog
from realm.environments.perturbations.structural import STRUCTURAL
from realm.environments.planner import build_plan
from tests._paths import droid_task_cfg  # noqa: E402
from realm.environments.waves import one_env_plans, plan_serial_required, serial_required, wave_plans, wave_size
from tests._sweeps import cases  # noqa: E402

DROID_KINDS = ("Default", "V-AUG", "V-VIEW", "V-SC", "V-LIGHT", "S-PROP", "B-HOBJ", "SB-NOUN", "SB-VRB",
               "VB-POSE", "VB-MOBJ", "VSB-NOBJ", "V-BG")


def test_serial_cells_per_engine():
    for kind in DROID_KINDS:
        # DROID V-LIGHT: the draw scales the (background's or stage's) dome and the renderer's ambient term,
        # both global, under every background; the stage's disk lights alone are per env
        for background in ("studio", "room", "hdri:twin__rotate_mug"):
            assert (serial_required(kind, "droid", background) is not None) == (kind in ("V-LIGHT", "V-BG"))
        assert (serial_required(kind, "shared") is not None) == (kind in STRUCTURAL or kind in ("V-LIGHT", "V-BG"))
        for engine in ("droid", "shared"):     # any Isaac Sim room lights every env of a wave
            assert serial_required(kind, engine, "room:office") is not None
        assert (serial_required(kind, "shared", "hdri:empty_workshop") is None) == (serial_required(kind, "shared") is None)
    with pytest.raises(ValueError):
        serial_required("Default", "bimanual")


def test_wave_size_override_is_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="realm"):
        assert wave_size("V-AUG", "droid", 8) == 8
        assert wave_size("V-SC", "droid", 8) == 8
        assert wave_size("V-LIGHT", "shared", 1) == 1
        assert wave_size("V-LIGHT", "droid", 1) == 1
        assert not caplog.records
        assert wave_size("V-LIGHT", "shared", 8) == 1
        assert wave_size("Default", "droid", 4, "room:simple_room") == 1
        assert wave_size("V-LIGHT", "droid", 8, "hdri:twin__rotate_mug") == 1
        assert wave_size("V-LIGHT", "droid", 8) == 1
        assert wave_size("V-AUG", "droid", 8, "hdri:twin__rotate_mug") == 8
    assert "[shared] V-LIGHT runs one env per wave, not --num_envs 8" in caplog.text
    assert "[droid] V-LIGHT runs one env per wave, not --num_envs 8: V-LIGHT rescales and tints the dome light" in caplog.text
    assert "Default runs one env per wave, not --num_envs 4" in caplog.text


def _droid_specs(task, kind, sizes, catalog, seed=7):
    rng, start, out = np.random.default_rng(seed), 0, []
    for n in sizes:
        plan = build_plan(droid_task_cfg(task), kind, n, rng, run_ids=list(range(start, start + n)),
                          catalog=catalog, robot="DROID", control="joint", seed=seed)
        out += [json.dumps(dataclasses.asdict(spec), sort_keys=True, default=str) for spec in plan.env_specs]
        start += n
    return out


@pytest.mark.parametrize("kind", ["V-BG", "V-LIGHT", "V-SC", "VB-MOBJ"])
@pytest.mark.sweep(*cases(kind=["V-BG", "VB-MOBJ"]))
def test_droid_plans_do_not_depend_on_the_wave_size(kind):
    catalog = Catalog.load()
    whole = _droid_specs("put_banana_into_box", kind, [6], catalog)
    assert whole == _droid_specs("put_banana_into_box", kind, [1] * 6, catalog)
    assert whole == _droid_specs("put_banana_into_box", kind, [4, 2], catalog)


def _twin_plan(task, kind, catalog, num_envs=8, seed=1234):
    return build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", kind, num_envs, np.random.default_rng(seed),
                      run_ids=list(range(num_envs)), catalog=catalog, robot="DROID", control="joint", seed=seed)


def _bodies(catalog):
    return lambda spec: catalog.get(spec.asset).bodies if spec.kind == "simready" else 1


def test_mixed_body_count_receivers_are_one_wave_on_both_engines():
    # The four twin SB-VRB cells PhysX refused (per-env receiver body counts) and rotate_mug VSB-NOBJ:
    # per-env variants are one body at their prim in both engines, so the plan builds as one wave.
    catalog = Catalog.load()
    for task, kind in (("pick_spoon", "SB-VRB"), ("pick_water_bottle", "SB-VRB"), ("rotate_marker", "SB-VRB"),
                       ("stack_cubes", "SB-VRB"), ("rotate_mug", "VSB-NOBJ")):
        plan = _twin_plan(task, kind, catalog)
        for physics in ("physx", "newton"):
            assert plan_serial_required(plan, physics, _bodies(catalog)) is None, (task, kind, physics)
            assert wave_plans(plan, physics, _bodies(catalog)) == [plan]


def test_envs_that_draw_different_lights_are_one_env_waves():
    # A dome is one global prim (the builder spawns env 0's) and the renderer's ambient term one setting.
    # A twin stage has a dome LightSpec, and the twins' own panorama background replaces it with a dome
    # that takes the plan's light draw: either way a V-LIGHT wave whose envs drew different lights is run
    # env by env, whatever asked for the wave.
    from realm.environments.planner import default_background
    from realm.sim.layout import check_global_lights, global_lights, reusable, scene_light_draw

    catalog = Catalog.load()
    cfg = "REALM_DROID10_TWIN/rotate_mug/default.yaml"
    for background in ("studio", default_background(cfg)):
        assert background == "studio" or background.startswith("hdri:")
        plan = _twin_plan("rotate_mug", "V-LIGHT", catalog)
        for spec in plan.env_specs:
            spec.extras["background"] = background
        draws = [spec.extras["light"] for spec in plan.env_specs]
        assert len({d["scale"] for d in draws}) == 8
        for physics in ("physx", "newton"):
            reason = plan_serial_required(plan, physics, _bodies(catalog))
            assert reason is not None and "the envs draw different lights" in reason
        with pytest.raises(NotImplementedError):
            check_global_lights(plan)
        waves = wave_plans(plan, "physx", _bodies(catalog))
        assert [w.env_specs[0] for w in waves] == plan.env_specs and all(w.num_envs == 1 for w in waves)
        assert all(plan_serial_required(w, "physx", _bodies(catalog)) is None for w in waves)
        # on a preset that takes a draw in place (SimPreset.light_in_place: Newton + OVRTX) a scene built for one
        # draw is reused for the next, written in place (realm.sim.relight); elsewhere (PhysX + Kit RTX) it is not:
        # its dome and backdrop were spawned for the draw. A scene built without a draw is never reused for one
        # (its lights keep their own colours, which a draw overwrites).
        assert reusable(waves[0], waves[1], light_in_place=True)
        assert not reusable(waves[0], waves[1], light_in_place=False)
        undrawn = copy.deepcopy(waves[1])
        del undrawn.env_specs[0].extras["light"]
        for in_place in (True, False):
            assert reusable(waves[0], waves[0], light_in_place=in_place)
            assert not reusable(waves[0], undrawn, light_in_place=in_place)
            assert not reusable(undrawn, waves[0], light_in_place=in_place)
        # the scene's draw goes to the dome and the ambient term; Default has none
        assert scene_light_draw(waves[3]) == draws[3]
        assert scene_light_draw(_twin_plan("rotate_mug", "Default", catalog)) is None
        assert global_lights(plan.env_specs[0])[1] == (round(draws[0]["scale"], 6), tuple(round(c, 6) for c in draws[0]["color"]))
        # every other kind keeps one wave: all envs ask for the Default dome and no draw
        for kind in ("Default", "V-AUG", "V-SC"):
            other = _twin_plan("rotate_mug", kind, catalog)
            for spec in other.env_specs:
                spec.extras["background"] = background
            assert "light" not in other.env_specs[0].extras
            assert len({global_lights(spec) for spec in other.env_specs}) == 1
            assert plan_serial_required(other, "physx", _bodies(catalog)) is None


def test_fixed_base_variants_fall_back_to_one_env_waves(caplog):
    # push_switch VB-POSE: each env its own pose of the fixed-base switch. Newton cannot hold per-env
    # articulated variants in a slot; PhysX builds the wave. The fallback keeps the plan: the same
    # specs and run ids, one scene each, and is logged like the room override.
    catalog = Catalog.load()
    plan = _twin_plan("push_switch", "VB-POSE", catalog)
    assert plan_serial_required(plan, "physx", _bodies(catalog)) is None
    reason = plan_serial_required(plan, "newton", _bodies(catalog))
    assert reason is not None and "num_envs 1 on Newton" in reason
    with caplog.at_level(logging.WARNING, logger="realm"):
        assert wave_plans(plan, "physx", _bodies(catalog)) == [plan]
        assert not caplog.records
        waves = wave_plans(plan, "newton", _bodies(catalog))
    assert "VB-POSE rollouts [0, 1, 2, 3, 4, 5, 6, 7] run one env per wave, not 8" in caplog.text
    assert waves == one_env_plans(plan)
    assert [w.num_envs for w in waves] == [1] * 8 and [w.run_ids for w in waves] == [[i] for i in range(8)]
    assert [w.env_specs[0] for w in waves] == plan.env_specs
    assert all((w.perturbation, w.seed, w.version, w.task) == (plan.perturbation, plan.seed, plan.version, plan.task)
               for w in waves)
    assert plan.num_envs == 8      # the wave's plan is untouched
    one = _twin_plan("push_switch", "VB-POSE", catalog, num_envs=1)
    assert plan_serial_required(one, "newton", _bodies(catalog)) is None


def test_body_counts_a_filter_cannot_name_fall_back():
    # The refusal left on PhysX: per-env variants of an articulated object with different link counts
    # (a stub count; no catalogue cell does this) become a wave-size decision, not a crash.
    catalog = Catalog.load()
    plan = _twin_plan("push_switch", "VB-MOBJ", catalog)
    counts = iter([1, 2] * 8)
    stub = lambda spec: 1 if not spec.is_articulated else next(counts)    # noqa: E731
    reason = plan_serial_required(plan, "physx", stub)
    assert reason is not None and "rigid-body count per env" in reason
