"""Nothing is planned on, or within toppling reach of, a body lighter than 1/50 of its mass
(realm.environments.legalize.pinch_pairs / separate_light_bodies). Mass only, no names."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from realm.environments.legalize import LIGHT_BODY_RATIO, pinch_pairs, separate_light_bodies
from realm.environments.planner import build_plan
from realm.environments.spec import ObjectSpec

TWINS = ("pick_spoon", "pick_water_bottle", "push_switch", "put_banana_into_box", "put_green_block_into_bowl",
         "rotate_marker", "rotate_mug", "stack_cubes")


def prop(name, pos, ext, mass, role="distractor"):
    return ObjectSpec(name=name, role=role, kind="primitive", position=list(pos), bounding_box=list(ext),
                      orientation=[0.0, 0.0, 0.0, 1.0], primitive={"shape": "cube"}, mass_kg=mass)


def base_spec():
    return build_plan("REALM_DROID10_TWIN/stack_cubes/default.yaml", "Default", 1, np.random.default_rng(0),
                      seed=0, run_ids=[0]).env_specs[0]


def test_a_light_body_beside_a_tall_heavy_one_is_a_pair_and_is_moved_out_of_reach():
    spec = base_spec()
    top = max(o.position[2] + o.extent[2] / 2 for o in spec.objects if o.role == "surface")
    tall = prop("tall", (0.62, 0.30, top + 0.12), (0.06, 0.06, 0.24), 0.70)
    packet = prop("packet", (0.62, 0.38, top + 0.003), (0.05, 0.04, 0.006), 0.001)
    spec.objects.extend([tall, packet])
    assert [(h.name, l.name) for h, l in pinch_pairs(spec)] == [("tall", "packet")]
    moved = separate_light_bodies(spec)
    assert moved == ["tall"]                         # equal rank: the heavy one moves
    assert not [p for p in pinch_pairs(spec) if "packet" in (p[0].name, p[1].name)]
    assert any("weighs under 1/50 of tall" in n for n in spec.notes)


def test_ratio_threshold_and_low_or_far_objects_are_not_pairs():
    spec = base_spec()
    top = max(o.position[2] + o.extent[2] / 2 for o in spec.objects if o.role == "surface")
    tall = prop("tall", (0.62, 0.30, top + 0.12), (0.06, 0.06, 0.24), 0.70)
    near = prop("near", (0.62, 0.38, top + 0.003), (0.05, 0.04, 0.006), 0.70 / LIGHT_BODY_RATIO * 1.01)
    flat = prop("flat", (0.62, 0.0, top + 0.01), (0.20, 0.20, 0.02), 0.70)          # cannot topple
    light = prop("light", (0.62, -0.13, top + 0.003), (0.05, 0.04, 0.006), 0.001)
    spec.objects.extend([tall, near, flat, light])
    names = {(h.name, l.name) for h, l in pinch_pairs(spec)}
    assert ("tall", "near") not in names and ("flat", "light") not in names


def test_twin_plans_hold_no_pinch_pair_and_draw_nothing():
    for task in TWINS:
        spec = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", "Default", 1, np.random.default_rng(0),
                          seed=0, run_ids=[0], robot="DROID").env_specs[0]
        kept = [n for n in spec.notes if "light body" in n and "kept" in n]
        left = {(h.name, l.name) for h, l in pinch_pairs(spec)}
        assert all(any(f"{h}/{l}" in n for n in kept) for h, l in left), (task, left)
        before = [list(o.position) for o in spec.objects]
        separate_light_bodies(spec)                   # a second pass moves nothing
        assert before == [list(o.position) for o in spec.objects], task


def test_equal_primitive_masses_are_not_pairs():
    spec = base_spec()
    spec.objects[:] = [dataclasses.replace(o, mass_kg=None) for o in spec.objects]
    assert pinch_pairs(spec) == []                    # primitives weighed by the rule: within 50x of each other


def test_plan_masses_follow_the_spawn_scale_and_the_mass_rule():
    from realm.environments.masses import entry_mass, load_masses, plan_mass
    glass = dict(bodies=[dict(groups={"glass": dict(closed_m3=7e-5, closed_area_m2=0.067, open_area_m2=0.0,
                                                    solid_m3=7e-5)}, hull_m3=1e-3, authored_kg=0.9)])
    # REALM's mass rule at the spawn scale (realm.assets.mass_rule): a wine glass's authored 0.9 kg against
    # 0.175 kg of glass is replaced at scale 1 and at half the volume alike; the estimate scales with the volume
    assert entry_mass(glass, ("wine glass",), 1.0) == pytest.approx(0.175)
    assert entry_mass(glass, ("wine glass",), 0.5) == pytest.approx(0.0875)
    glass["bodies"][0]["authored_kg"] = 0.2
    assert entry_mass(glass, ("wine glass",), 1.0) == pytest.approx(0.2)            # plausible: kept
    masses = load_masses()
    assert len(masses) >= 250 and sum(bool(entry_mass(e)) for e in masses.values()) >= 250
    spec = base_spec()
    assert all(plan_mass(o) for o in spec.objects if o.role != "surface" and not o.fixed_base)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.sweep(dict(seed=0))
def test_the_rule_does_not_consume_the_plan_rng(seed):
    a = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "V-SC", 2, np.random.default_rng(seed),
                   seed=seed, run_ids=[seed, seed + 1], robot="DROID")
    b = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "V-SC", 2, np.random.default_rng(seed),
                   seed=seed, run_ids=[seed, seed + 1], robot="DROID")
    assert [[o.name for o in s.objects] for s in a.env_specs] == [[o.name for o in s.objects] for s in b.env_specs]
