"""Scene reuse over real plans: which consecutive DROID waves ``layout.reusable`` rebinds, and that a rebind
never skips a spawn-time difference (plan-2 P3 step 3).

Every executable twin task x every perturbation x both engines, three waves of four as ``realm.eval`` plans
them (wave size, background, ``engine_plan``, ``wave_plans``), each wave compared with the plan its scene was
built for. An accepted pair may differ only in fields ``apply_initial_state`` / ``_bind`` write per wave.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from realm.assets.catalog import Catalog
from realm.assets.shipped import engine_plan
from realm.environments.env_logic import wave_main_names
from realm.environments.availability import require_droid_task_execution
from realm.environments.planner import PlanRequest, build_plan, default_background
from realm.environments.waves import wave_plans, wave_size
from realm.eval import DEFAULT_CONFIG_ROOT, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS, _resolve_task_cfg_path
from realm.sim.layout import reusable
from realm.sim.presets import PRESETS
from tests._paths import droid_task_cfg
from tests._sweeps import cases

NUM_ENVS, REPEATS, SEED = 4, 12, 1234
ENGINES = ("physx", "newton")

#: Fields a rebound wave rewrites: poses and joints (apply_initial_state), cameras' poses (place_external_cameras),
#: instruction / image augmentation / run id / notes (read per wave from the plan by _bind, observe and the writer).
RESET_TIME = {
    ".extras.run_id", ".notes[*]", ".instruction", ".image_aug", ".image_aug.alpha", ".image_aug.sigma",
    ".cameras[*].position[*]", ".cameras[*].orientation[*]", ".objects[*].position[*]", ".objects[*].orientation[*]",
    ".robot.reset_joint_pos[*]", ".init_joint_openness", ".objects[*].articulation.init_pos",
    ".objects[*].articulation.init_openness",
}
#: What a light draw sets (V-LIGHT): written into the kept scene on a preset with ``light_in_place`` (Newton + OVRTX:
#: DroidReader.relight, realm.sim.relight); spawn-time elsewhere.
LIGHT_DRAW = {".lights[*].intensity", ".lights[*].color[*]", ".extras.light.scale", ".extras.light.kelvin",
              ".extras.light.color[*]"}
#: Object roles move per wave only under SB-NOUN; ``reusable`` then requires the built contact sensors to filter
#: every main of the new wave and its target (realm.sim.contacts), so each env still reads its own main's force.
ROLE = ".objects[*].role"

#: Per perturbation: (rebinds accepted, pairs compared) over every task and both engines. Pinned so a filter or a
#: planner change that shrinks the sweep fails here (rule 8).
#: R1.7: the two drawer twins joined DROID's executable tasks (8 -> 10 tasks).
EXPECTED = {
    "Default": (40, 40), "V-AUG": (40, 40), "V-VIEW": (40, 40), "V-SC": (0, 40), "V-LIGHT": (110, 220),
    "S-PROP": (40, 40), "S-LANG": (40, 40), "S-MO": (40, 40), "S-AFF": (40, 40), "S-INT": (40, 40),
    "B-HOBJ": (0, 40), "SB-NOUN": (24, 54), "SB-VRB": (0, 28), "VB-POSE": (28, 67), "VB-MOBJ": (0, 41),
    "VSB-NOBJ": (0, 28), "V-BG": (58, 220),
}

#: The seven kinds plan-2 names, with the verdict this file pins and why it is safe.
VERDICTS = {
    "V-BG": "one env per wave; rebinds only between consecutive waves that drew the same room (background equal)",
    "V-LIGHT": "one env per wave; on Newton + OVRTX (SimPreset.light_in_place) rebinds and writes the wave's light draw "
               "into the kept scene (realm.sim.relight); on PhysX + Kit RTX rebuilds every wave (maintainer D2)",
    "VB-MOBJ": "rebuilds: the object set changes (sizes / variants)",
    "V-SC": "rebuilds: object scale is spawn-time",
    "VSB-NOBJ": "rebuilds: the distractor set changes",
    "SB-NOUN": "rebinds while the built sensors filter every new main and the same target; otherwise rebuilds",
    "B-HOBJ": "rebuilds: mass / friction / gain overrides are part of the signature",
}


@functools.lru_cache(maxsize=1)
def _catalog():
    return Catalog.load()


def _bodies(spec):
    return _catalog().get(spec.asset).bodies if spec.kind == "simready" else 1


def _executable_tasks():
    tasks = []
    for task in SUPPORTED_TASKS:
        try:
            require_droid_task_execution(task, robot="DROID")
        except NotImplementedError:
            continue
        tasks.append(task)
    return tasks


def _waves(task, kind, engine):
    """The scenes ``realm.eval`` would run for 12 rollouts, as (plan the scene was built for, wave plan) pairs."""
    cfg = _resolve_task_cfg_path(droid_task_cfg(task), DEFAULT_CONFIG_ROOT)
    background = default_background(cfg, DEFAULT_CONFIG_ROOT)
    size = wave_size(kind, "droid", NUM_ENVS, background)
    request = PlanRequest(cfg, kind, size, np.random.default_rng(SEED), catalog=_catalog(), robot="DROID", seed=SEED)
    out, built = [], None
    for start in range(0, REPEATS, size):
        run_ids = list(range(start, min(start + size, REPEATS)))
        plan = build_plan(replace(request, num_envs=len(run_ids), run_ids=run_ids))
        for spec in plan.env_specs:
            spec.extras.setdefault("background", background)
        for wave in wave_plans(engine_plan(plan, engine), engine, _bodies):
            wave = engine_plan(wave, engine)
            accepted = built is not None and reusable(built, wave, light_in_place=PRESETS[engine].light_in_place)
            out.append((built, wave, accepted))
            if not accepted:
                built = wave
    return out


def _leaves(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _leaves(item, f"{path}[{i}]")
    else:
        yield path, value


def _differing(a, b) -> set:
    """Leaf paths (list indices as ``[*]``) where two env specs differ."""
    la, lb = dict(_leaves(dataclasses.asdict(a))), dict(_leaves(dataclasses.asdict(b)))
    return {re.sub(r"\[\d+\]", "[*]", key) for key in set(la) | set(lb) if la.get(key, la) != lb.get(key, lb)}


def _contacts(plan):
    target = plan.env_specs[0].target_object()
    return {spec.main_object().name for spec in plan.env_specs}, None if target is None else target.name


@pytest.mark.sweep(*cases(kind=("SB-NOUN", "V-BG", "VB-POSE")))
@pytest.mark.parametrize("kind", SUPPORTED_PERTURBATIONS)
def test_rebinds_differ_from_the_built_plan_only_in_reset_time_fields(kind):
    accepted = compared = 0
    for task in _executable_tasks():
        for engine in ENGINES:
            try:
                waves = _waves(task, kind, engine)
            except NotImplementedError:            # the planner refuses this (task, perturbation): no run
                continue
            for built, wave, rebind in waves:
                # every env of a wave has env 0's target: the target sensor and ``reusable`` key on env 0's
                # (a 2916-wave sweep at 4 / 6 / 16 envs and three seeds found no wave that mixes targets)
                assert len({None if s.target_object() is None else s.target_object().name
                            for s in wave.env_specs}) == 1, (task, kind, engine, wave.run_ids)
                if built is None:
                    continue
                compared += 1
                if not rebind:
                    continue
                accepted += 1
                where = f"{task} {kind} {engine} rollouts {wave.run_ids}"
                for a, b in zip(built.env_specs, wave.env_specs):
                    extra = _differing(a, b) - RESET_TIME - (LIGHT_DRAW if PRESETS[engine].light_in_place else set())
                    assert extra <= {ROLE}, f"{where}: a rebind keeps spawn-time {sorted(extra)}"
                    fixed = [o.name for o, p in zip(a.objects, b.objects) if o.fixed_base
                             and (o.position != p.position or o.orientation != p.orientation)]
                    assert not fixed, f"{where}: fixed-base objects moved {fixed}"
                    if ROLE in extra:
                        assert kind == "SB-NOUN", where
                mains, target = _contacts(wave)
                built_mains, built_target = _contacts(built)
                assert mains <= built_mains and target == built_target, where
                if kind == "V-LIGHT":
                    assert wave.num_envs == 1
                if kind == "V-BG":
                    assert wave.num_envs == 1
                    assert wave.env_specs[0].extras["background"] == built.env_specs[0].extras["background"]
    assert (accepted, compared) == EXPECTED[kind], kind
    if kind in VERDICTS and VERDICTS[kind].startswith("rebuilds"):
        assert accepted == 0, kind


def test_sb_noun_rebinds_only_onto_sensors_that_filter_every_main():
    waves = _waves("put_green_block_into_bowl", "SB-NOUN", "physx")
    built = waves[0][1]
    mains, target = _contacts(built)
    assert reusable(built, built, light_in_place=False)
    outside = copy.deepcopy(built)
    spec = outside.env_specs[0]
    main, other = spec.main_object(), next(o for o in spec.objects if o.role == "distractor"
                                           and o.name not in mains)
    main.role, other.role = other.role, "main"
    assert not reusable(built, outside, light_in_place=False)
    narrower = copy.deepcopy(built)
    for spec in narrower.env_specs:               # every env takes env 0's main: a subset of the built filters
        names = {o.name: o for o in spec.objects}
        names[spec.main_object().name].role, names[built.env_specs[0].main_object().name].role = (
            names[built.env_specs[0].main_object().name].role, "main")
    assert _contacts(narrower)[0] <= mains and reusable(built, narrower, light_in_place=False)


def test_case_counts():
    assert len(_executable_tasks()) == 10      # R1.7: the drawers run on DROID
    assert set(EXPECTED) == set(SUPPORTED_PERTURBATIONS) and len(SUPPORTED_PERTURBATIONS) == 17
    assert set(VERDICTS) <= set(SUPPORTED_PERTURBATIONS)


def _rebound_pairs(task):
    "SB-NOUN (built, wave) pairs ``reusable`` accepts in which some env's main differs from the built plan's."
    def mains(plan):
        return [spec.main_object().name for spec in plan.env_specs]

    return [(built, wave) for built, wave, accepted in _waves(task, "SB-NOUN", "physx")
            if accepted and mains(wave) != mains(built)]


def test_contact_rule_reads_the_main_names_the_build_filters():
    for built, wave, _ in _waves("put_green_block_into_bowl", "SB-NOUN", "physx"):
        for plan in filter(None, (built, wave)):
            assert _contacts(plan)[0] == set(wave_main_names(plan.env_specs))   # ContactLayout.main_names


#: (SB-NOUN rebinds whose mains move between envs, of them onto sensors that filter more mains than the wave has).
REBOUND = {"rotate_marker": (1, 1), "rotate_mug": (1, 1), "pick_spoon": (1, 1)}


@pytest.mark.parametrize("task", sorted(REBOUND))
def test_a_rebound_sb_noun_wave_reads_each_env_s_forces_as_a_fresh_build(task, monkeypatch):
    """Rebinding re-runs ``_bind`` (DroidReader.rebind), which rebuilds each env's column mask over the BUILT sensors'
    columns; every env's finger / main / target forces then equal those of a scene built for the wave itself."""
    from tests.test_scoring_env import mirror, plan_env, reduce_forces, sensor_forces

    pairs = _rebound_pairs(task)
    assert pairs, task
    rng = np.random.default_rng(len(task))
    narrower = 0
    for built, wave in pairs:
        rebound, step, _ = plan_env(built, rng, monkeypatch)
        for env_id, handles in enumerate(rebound.h.env_objects):     # what DroidReader.rebind writes before _bind
            for name, handle in handles.items():
                handle.spec = wave.env_specs[env_id].object(name)
        rebound._bind(wave)
        fresh = plan_env(wave, rng, monkeypatch)[0]
        assert rebound._main_sensed.all() and rebound._own_columns is not None
        if set(wave_main_names(wave.env_specs)) < set(wave_main_names(built.env_specs)):
            narrower += 1                                           # the built sensors filter more objects
        n, every = wave.num_envs, sorted({o.name for spec in wave.env_specs for o in spec.objects})
        for _ in range(5):
            step(rng)
            mirror(fresh, rebound, list(range(n)))
            force = {(e, name): rng.uniform(.5, 3, 5) * (rng.random(5) < .6) for e in range(n) for name in every}
            unexplained = np.zeros((n, 3))
            got, want = (reduce_forces(env, *sensor_forces(env, list(range(n)), force, unexplained))
                         for env in (rebound, fresh))
            for a, b in zip(got, want):
                assert (a is None and b is None) or np.array_equal(a, b)
    assert (len(pairs), narrower) == REBOUND[task]


def test_droid_env_rebind_rebinds_the_scoring_half():
    "DroidReader (a simulator shell, not importable here) re-runs ``_bind`` on rebind, after the handles take the plan."
    rebind = _function("realm/environments/env.py", "DroidReader", "rebind")
    assert ast.unparse(rebind.body[-1]) == "self._bind(plan)"
    override = _function("realm/environments/env.py", "DroidReader", "_bind")
    assert "_own_columns_t" in ast.unparse(override)


def _function(path, cls, name):
    body = ast.parse((Path(__file__).resolve().parents[1] / path).read_text()).body
    scope = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body if cls else body
    return next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)


def _calls(node):
    return {ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}


def test_every_reset_writes_the_plan_s_object_poses_through_the_views():
    assert "apply_initial_state" in _calls(_function("realm/environments/env.py", "DroidReader", "initial_state"))
    assert "write_object_poses" in _calls(_function("realm/sim/scene_builder.py", None, "apply_initial_state"))
    assert {"asset.write_root_pose_to_sim_index", "asset.write_root_velocity_to_sim_index"} <= _calls(
        _function("realm/sim/scene_builder.py", None, "write_object_poses"))
