"""Scene-layout decisions the builder takes from a plan on the host: which objects are spawned as one
merged rigid body and the contact-filter form that follows from it. The spawn itself is owed on a
GPU (realm.sim.scene_builder.spawn_usd_as_one_body)."""

from __future__ import annotations

import numpy as np

from realm.assets.catalog import Catalog
from realm.environments.planner import build_plan
from realm.sim.layout import build_layout, contact_filter_exprs, merged_body
from tests._paths import droid_task_cfg


def _plan(task, perturbation, catalog, num_envs=2, seed=1234):
    return build_plan(droid_task_cfg(task), perturbation, num_envs,
                      np.random.default_rng(seed), run_ids=list(range(num_envs)), catalog=catalog,
                      robot="DROID", control="joint", seed=seed)


def _bodies(catalog):
    return lambda spec: catalog.get(spec.asset).bodies if spec.kind == "simready" else 1


def test_v_sc_multi_body_distractors_are_merged():
    # The e2e failure: a V-SC swap draws a multi-body model (a two-body light bulb then). On the twin,
    # seed 1234 draws a three-body threadlocker and a multi-body jam jar.
    catalog = Catalog.load()
    layout = build_layout(_plan("put_green_block_into_bowl", "V-SC", catalog, seed=1234))
    merged = {p.key: p.spec.asset for p in layout.objects if merged_body(p.spec, _bodies(catalog))}
    assert any(asset == "consumable_threadlocker_blue_small_a01" for asset in merged.values()), merged
    for proto in layout.objects:
        spec = proto.spec
        if spec.kind == "simready" and not spec.fixed_base and catalog.get(spec.asset).bodies > 1:
            assert proto.key in merged
        else:
            assert proto.key not in merged, proto.key


def test_fixed_multi_body_surfaces_keep_their_bodies():
    catalog = Catalog.load()
    for proto in build_layout(_plan("pick_water_bottle", "Default", catalog)).objects:
        if proto.spec.fixed_base:
            assert not merged_body(proto.spec, lambda spec: 3), proto.key


def test_contact_filters_name_the_merged_prim():
    catalog = Catalog.load()
    bottle = build_layout(_plan("pick_water_bottle", "Default", catalog))
    assert contact_filter_exprs(bottle, "bottle_of_water", lambda spec: [], _bodies(catalog)) == \
        ["{ENV_REGEX_NS}/bottle_of_water"]
    bowl = build_layout(_plan("put_green_block_into_bowl", "Default", catalog))
    assert contact_filter_exprs(bowl, "bowl", lambda spec: [], _bodies(catalog)) == ["{ENV_REGEX_NS}/bowl"]   # one-body usd
    assert contact_filter_exprs(bowl, "cube", lambda spec: [], _bodies(catalog)) == ["{ENV_REGEX_NS}/cube"]
    # V-SC seed 1234: every per-env variant (the one-body orange, the two-body bulb) is one body at its own
    # prim on PhysX too (c57dabe), so one pattern names it whatever its package's body count
    swapped = build_layout(_plan("put_green_block_into_bowl", "V-SC", catalog, seed=1234))
    for name in ("distractor_6", "distractor_7"):
        assert contact_filter_exprs(swapped, name, lambda spec: [], _bodies(catalog)) == \
            ["{ENV_REGEX_NS}/" + name + "__v[^/]*"]


def test_studio_look_replaces_only_the_stage_lights():
    import pytest

    from realm.sim.background_plan import STUDIO_LOOK, validate_background
    from realm.sim.layout import dome_light, per_env_lights

    catalog = Catalog.load()
    default = _plan("put_green_block_into_bowl", "Default", catalog)
    studio = _plan("put_green_block_into_bowl", "Default", catalog)
    for spec in studio.env_specs:
        spec.extras["background"] = STUDIO_LOOK
    assert dome_light(default.env_specs[0]) is not None and per_env_lights(default.env_specs[0]) == []
    assert dome_light(studio.env_specs[0]) is None and per_env_lights(studio.env_specs[0]) == []
    assert studio.env_specs[0].lights == default.env_specs[0].lights   # the plan itself is unchanged
    base, look = build_layout(default), build_layout(studio)
    assert look.lights == [] and [p.key for p in look.objects] == [p.key for p in base.objects]
    validate_background(STUDIO_LOOK, droid=True)
    with pytest.raises(ValueError):
        validate_background(STUDIO_LOOK)   # the shared engine's own default is already this look


def test_per_env_receivers_share_one_filter_form_on_physx():
    # Exercise mixed one-body / welded receivers even if today's semantic pool draws only
    # one-body assets. Each per-env variant is one body at its own prim,
    # so one filter pattern matches exactly one body in every env (PhysX refused this wave before).
    from realm.sim.layout import check_uniform_body_counts, variant_body_at_prim

    catalog = Catalog.load()
    plan = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "SB-VRB", 8, np.random.default_rng(1236),
                      run_ids=list(range(8)), catalog=catalog, robot="DROID", control="joint", seed=1236)
    layout = build_layout(plan)
    receivers = [p for p in layout.objects if p.name == "receiver"]
    assert len({p.spec.asset for p in receivers}) > 1
    catalog.get(receivers[0].spec.asset).bodies = 2
    assert len({_bodies(catalog)(p.spec) for p in receivers}) > 1
    assert all(variant_body_at_prim(layout, p) for p in receivers)
    assert check_uniform_body_counts(layout, "receiver", _bodies(catalog)) == 1
    assert contact_filter_exprs(layout, "receiver", lambda spec: [], _bodies(catalog)) == ["{ENV_REGEX_NS}/receiver__v[^/]*"]
    (spoon,) = [p for p in layout.objects if p.name == "teaspoon"]    # the same asset in every env: not a variant
    assert not variant_body_at_prim(layout, spoon)
