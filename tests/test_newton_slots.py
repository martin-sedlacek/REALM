"""Newton waves with per-env object variants: every world must hold the same bodies, so the variants
not present in every env share slot entities (realm.sim.layout.merge_view_variants, applied by
realm.sim.scene_plan for Newton). Host-side planning only; the spawn (realm.sim.scene_builder) and the
per-shape padding of the slot variants (realm.sim.newton_worlds, tests/test_newton_worlds*.py) are owed on a GPU."""

from __future__ import annotations

import re

import numpy as np
import pytest

from realm.assets.catalog import Catalog
from realm.environments.planner import build_plan
from realm.sim.layout import (build_layout, contact_filter_exprs, has_view, merge_view_variants,
                              world_compositions)
from tests._paths import droid_task_built, droid_task_cfg


def _plan(task, perturbation, num_envs=4, seed=0):
    return build_plan(droid_task_cfg(task), perturbation, num_envs,
                      np.random.default_rng(seed), run_ids=list(range(num_envs)), catalog=Catalog.load(),
                      robot="DROID", control="joint", seed=seed)


def _check_uniform_worlds(layout):
    """Every env holds every movable entity exactly once, choosing a variant that is its own."""
    n = layout.num_envs
    claimed, comps, env_layout = world_compositions(layout)
    view_entities = {layout.entity_key(p.key) for p in layout.objects if has_view(p.spec)}
    for e in range(n):
        comp = comps[env_layout[e]]
        assert view_entities <= set(comp), e
        for key, variant in comp.items():
            if key in layout.slots:
                proto = layout.slots[key][variant]
                assert e in proto.env_ids
                assert layout.env_object_keys[e][proto.name] == proto.key


@pytest.mark.parametrize("task,perturbation", [
    ("put_green_block_into_bowl", "SB-VRB"), ("put_green_block_into_bowl", "V-SC"),
    ("put_banana_into_box", "VB-MOBJ"), ("stack_cubes", "V-SC"), ("pick_water_bottle", "VSB-NOBJ")])
def test_variants_pack_into_slots_every_world_alike(task, perturbation):
    layout = merge_view_variants(build_layout(_plan(task, perturbation)))
    assert layout.slots
    _check_uniform_worlds(layout)


def test_task_object_variants_keep_their_contact_filters():
    layout = merge_view_variants(build_layout(_plan("put_banana_into_box", "VB-MOBJ")))
    (key,) = [k for k, v in layout.slots.items() if v[0].name == "banana"]
    assert key == "banana__vs"
    leaf = layout.leaf_expr("banana")
    assert re.fullmatch(leaf, key), (leaf, key)
    for expr in contact_filter_exprs(layout, "banana", lambda spec: [], body_count=lambda spec: 1):
        assert expr.startswith("{ENV_REGEX_NS}/" + leaf)


def test_slot_variants_are_one_body_at_the_slot_prim():
    # rotate_mug VSB-NOBJ: one mug replacement is a two-body light bulb; on Newton every variant is
    # welded onto the slot prim, so the contact filter is the prim and the body count is one per env.
    from realm.sim.layout import body_at_prim, check_uniform_body_counts

    layout = merge_view_variants(build_layout(_plan("rotate_mug", "VSB-NOBJ", num_envs=8, seed=1237)))
    (key,) = [k for k, v in layout.slots.items() if v[0].name == "mug"]
    variants = layout.slots[key]
    bodies = {"consumable_lightBulb_h7_a01": 2}
    count = lambda spec: bodies.get(spec.asset, 1)
    assert any(count(p.spec) == 2 for p in variants)
    assert all(body_at_prim(layout, p, count) for p in variants)
    assert check_uniform_body_counts(layout, "mug", count) == 1
    assert contact_filter_exprs(layout, "mug", lambda spec: [], count) == ["{ENV_REGEX_NS}/" + layout.leaf_expr("mug")]
    # PhysX: no slots, but every per-env variant is one body at its own prim (the same rule), so the
    # contact filter names the variants' prims and the body count is one per env there too.
    plain = build_layout(_plan("rotate_mug", "VSB-NOBJ", num_envs=8, seed=1237))
    assert check_uniform_body_counts(plain, "mug", count) == 1
    assert contact_filter_exprs(plain, "mug", lambda spec: [], count) == ["{ENV_REGEX_NS}/mug__v[^/]*"]


def test_homogeneous_and_physx_layouts_are_untouched():
    plain = build_layout(_plan("put_green_block_into_bowl", "Default"))
    assert merge_view_variants(plain).slots == {}
    het = build_layout(_plan("put_green_block_into_bowl", "SB-VRB"))
    keys = [p.key for p in het.objects]
    assert het.slots == {} and het.entity_key("bowl__v0") == "bowl__v0"   # PhysX never merges
    assert [p.key for p in merge_view_variants(het).objects] == keys        # prototypes unchanged


@pytest.mark.parametrize("task,perturbation", [("open_drawer", "VB-POSE"), ("push_switch", "VB-MOBJ")])
def test_fixed_base_articulation_variants_refuse_clearly(task, perturbation):
    if not droid_task_built(task):
        pytest.skip(f"{task}: twin not built yet (parked)")
    with pytest.raises(NotImplementedError, match="num_envs 1 on Newton"):
        merge_view_variants(build_layout(_plan(task, perturbation)))


def test_articulated_variants_with_different_body_counts_still_refuse():
    # The one body-count refusal left: per-env variants of a fixed-base / articulated object (not at
    # the prim) authoring different link counts. No catalogue cell does; a stub count stands in.
    from realm.sim.layout import check_uniform_body_counts

    layout = build_layout(_plan("push_switch", "VB-MOBJ"))
    variants = [p for p in layout.objects if p.name == "light_switch"]
    assert len(variants) > 1 and all(p.spec.is_articulated for p in variants)
    assert check_uniform_body_counts(layout, "light_switch", lambda spec: 3) == 3
    with pytest.raises(NotImplementedError, match="rigid-body count per env"):
        check_uniform_body_counts(layout, "light_switch", lambda spec: 2 + variants.index(
            next(p for p in variants if p.spec is spec)) % 2)


def test_newton_world_errors_become_a_clear_refusal():
    from types import SimpleNamespace

    from realm.sim.scene_plan import newton_world_error

    layout = build_layout(_plan("put_green_block_into_bowl", "SB-VRB"))
    newton, physx = SimpleNamespace(physics_family="newton"), SimpleNamespace(physics_family="physx")
    for message in ("Articulations are not identical",):   # the selection check that can fire first
        assert isinstance(newton_world_error(ValueError(message), layout, newton), NotImplementedError)
    exc = ValueError("Non-uniform strides between worlds are not supported")
    err = newton_world_error(exc, layout, newton)
    assert isinstance(err, NotImplementedError) and "--num_envs 1" in str(err)
    assert newton_world_error(exc, layout, physx) is exc
    other = ValueError("something else")
    assert newton_world_error(other, layout, newton) is other
