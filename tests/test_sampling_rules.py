"""Semantic sampling constraints on actual twin wrappers and measured catalogue assets."""
from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realm.assets import semantics  # noqa: E402
from realm.assets.catalog import Catalog  # noqa: E402
from realm.assets.nouns import head  # noqa: E402
from realm.config.io import load_yaml  # noqa: E402
from realm.environments.perturbations import receivers  # noqa: E402
from realm.environments.perturbations.sb_vrb import _sample_receiver  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from tests._paths import droid_task_cfg  # noqa: E402
from tests._sweeps import TYPE_TASKS, cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = load_yaml((ROOT / "realm/config/twins/semantic_variants.yaml").read_text())
CATALOG = Catalog.load()


@pytest.mark.parametrize("task", list(REVIEWED))
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_clutter_protects_shipped_categories_of_usd_wrappers(task):
    spec = build_plan(droid_task_cfg(task), "V-SC", 2, np.random.default_rng(1234), catalog=CATALOG)
    for env in spec.env_specs:
        protected = [o for o in env.objects if o.role in ("main", "target")]
        codes = set().union(*(semantics.package_codes(semantics.object_package(o)) for o in protected))
        nouns = {head(o.semantic_class or o.name) for o in protected}
        for obj in env.distractors():
            assert obj.kind == "simready"
            assert not semantics.package_codes(obj.asset) & codes
            assert head(obj.semantic_class) not in nouns


def test_bad_receivers_never_trigger_an_unrestricted_fallback():
    from types import SimpleNamespace

    entries = [CATALOG.get("food_produce_tomato_a01"), CATALOG.get("kitchenware_fork_a01")]
    ctx = SimpleNamespace(catalog=Catalog.from_entries(entries))
    for relation in ("inside", "on"):
        with pytest.raises(NotImplementedError, match="no unambiguous"):
            _sample_receiver(np.random.default_rng(0), ctx, relation)
    assert not receivers.allowed("box_cardboard_a01", "box", "inside", max_dim=.7)  # closed box


def test_containment_draws_have_measured_basins_and_stack_draws_have_support_categories():
    from types import SimpleNamespace

    ctx = SimpleNamespace(catalog=CATALOG)
    for relation in ("inside", "on"):
        for seed in range(20):
            entry = _sample_receiver(np.random.default_rng(seed), ctx, relation)
            assert receivers.allowed(entry.package, entry.category, relation, max_dim=max(entry.extent))
            if relation == "inside":
                assert entry.package in receivers.measured_containers()


def test_standing_cutting_boards_are_placed_flat_before_scene_construction():
    from realm.geometry import rotate_extent

    for entry in CATALOG.by_category("cutting_board"):
        assert entry.extent[0] == min(entry.extent)  # shipped on edge, not in usable stacking posture
        extent = rotate_extent(entry.extent, receivers.support_orientation(entry, "on"))
        assert extent[2] == pytest.approx(min(entry.extent))
        assert min(extent[:2]) > 5 * extent[2]
    # Exercise the real planner too, including the replacement-target path.
    for task in ("pick_spoon", "put_green_block_into_bowl"):
        plan = build_plan(droid_task_cfg(task), "SB-VRB", 8, np.random.default_rng(1234), catalog=CATALOG)
        for spec in plan.env_specs:
            obj = spec.target_object()
            if obj.asset and CATALOG.get(obj.asset).category == "cutting_board":
                extent = rotate_extent(obj.extent, obj.orientation)
                assert extent[2] == pytest.approx(min(obj.extent))


@pytest.mark.parametrize("task", list(REVIEWED))
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_reviewed_semantic_variants_survive_the_builder_and_change_only_language(task):
    cfg = load_yaml((ROOT / "realm/config/tasks/REALM_DROID10_TWIN" / task / "default.yaml").read_text())
    assert cfg["cached_semantic_perturbations"] == REVIEWED[task]
    assert "synonyms" not in cfg  # drawer synonym branch used to retain articles and the wrong verb
    assert set(REVIEWED[task]) == {"S-PROP", "S-LANG", "S-MO", "S-AFF", "S-INT"}
    for sentence in REVIEWED[task]["S-LANG"]:
        assert not re.search(r"\b(a|an|the)\b", sentence, re.I)
    baseline = build_plan(droid_task_cfg(task), "Default", 1, np.random.default_rng(1234), catalog=CATALOG)
    for kind in REVIEWED[task]:
        plan = build_plan(droid_task_cfg(task), kind, 1, np.random.default_rng(1234), catalog=CATALOG)
        spec = plan.env_specs[0]
        assert spec.instruction in REVIEWED[task][kind]
        assert spec.objects == baseline.env_specs[0].objects
        assert spec.task_type == baseline.env_specs[0].task_type
