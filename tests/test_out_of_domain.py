"""Shipped-category DROID domains, measured pools and explicit refusal of undersized pools."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import GRASPABLE_MAX_DIM, VSB_NOBJ_MIN_POOL  # noqa: E402
from realm.environments.perturbations import out_of_domain as ood  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from tests._paths import droid_task_built, droid_task_cfg, eval_const_list  # noqa: E402
from tests._sweeps import TYPE_TASKS, cases  # noqa: E402

TWINS = [t for t in eval_const_list("SUPPORTED_TASKS") if droid_task_built(t)]
REFUSED = {"push_switch", "open_drawer", "close_drawer"}


def test_every_catalogue_package_has_shipped_categories(catalog):
    from realm.assets import semantics

    records = ood.assignments()
    assert set(catalog.packages()) <= set(records)
    assert len(records) == 2677
    for package, rec in records.items():
        assert rec["qcodes"] and set(rec["qcodes"]) <= set(semantics.inventory()["categories"])
        assert rec["domain"] in (ood.IN_DOMAIN, ood.OUT_OF_DOMAIN, ood.UNLISTED)
    # A source label, not embedding proximity to 'ice cream', determines this spoon's domain.
    assert records["dishware_plastic_spoon_a01"]["domain"] == ood.IN_DOMAIN
    assert records["food_produce_onion_a01"]["domain"] == ood.IN_DOMAIN
    assert records["food_produce_tangerine_a01"]["domain"] == ood.IN_DOMAIN  # explicit citrus neighbour
    assert semantics.package_domain("not-a-shipped-package") == ood.UNLISTED
    assert not {"not-a-shipped-package"} & ood.out_of_domain_packages()


def test_pool_is_outside_expanded_droid_categories_and_graspable(catalog):
    from realm.assets import semantics

    records = ood.assignments()
    pool = ood.catalog_pool(catalog, max_dim=GRASPABLE_MAX_DIM)
    assert [e.package for e in pool] == sorted(e.package for e in pool)
    assert len(pool) == 15
    for entry in pool:
        assert records[entry.package]["domain"] == ood.OUT_OF_DOMAIN
        assert not semantics.package_codes(entry.package) & semantics.in_domain_codes()
        assert max(entry.extent) <= GRASPABLE_MAX_DIM
    names = {e.package for e in pool}
    assert "decor_candle_a01" in names
    assert "food_prepared_bagel_b01" not in names  # half_bagel is in the source training split
    assert not {"food_produce_apple_b01", "food_produce_onion_a01", "kitchenware_cup_c01"} & names
    few = {p: records[p] for p in sorted(names)[:3]}
    assert len(ood.catalog_pool(catalog, max_dim=GRASPABLE_MAX_DIM, records=few)) == 3


@pytest.mark.parametrize("task", [t for t in TWINS if t not in REFUSED])
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_twin_replacement_is_always_out_of_domain(catalog, task):
    allowed = ood.out_of_domain_packages()
    plan = build_plan(droid_task_cfg(task), "VSB-NOBJ", 8, np.random.default_rng(1234), catalog=catalog)
    for spec in plan.env_specs:
        main = spec.main_object()
        assert main.asset in allowed and max(main.extent) <= GRASPABLE_MAX_DIM + 1e-9
        assert catalog.get(main.asset).noun in spec.instruction


def test_small_pool_fails_loudly_and_is_not_widened(catalog, monkeypatch):
    three = frozenset(e.package for e in ood.catalog_pool(catalog, max_dim=GRASPABLE_MAX_DIM)[:3])
    monkeypatch.setattr(ood, "out_of_domain_packages", lambda records=None: three)
    with pytest.raises(ood.OutOfDomainPoolError, match="3 out-of-domain replacement candidate"):
        build_plan(droid_task_cfg("pick_water_bottle"), "VSB-NOBJ", 2, np.random.default_rng(0), catalog=catalog)
    monkeypatch.setattr(ood, "out_of_domain_packages", lambda records=None: frozenset())
    with pytest.raises(ood.OutOfDomainPoolError, match="0 out-of-domain"):   # 2.5.2 topped up from any category
        build_plan(droid_task_cfg("pick_water_bottle"), "VSB-NOBJ", 2, np.random.default_rng(0), catalog=catalog)
    assert VSB_NOBJ_MIN_POOL == 5
    assert ood.require_pool(list(range(5)), "x") == list(range(5))


# ------------------------------------------------------------------------------------------------
# the shared engine draws from the object list with the same rule
# ------------------------------------------------------------------------------------------------
def test_registry_pool_is_out_of_domain_rigid_and_drawn_graspable():
    from realm.environments.task_specs import registry

    entries = registry()
    pool = ood.registry_pool(entries)
    assert pool == sorted(pool) and len(pool) == 15
    for key in pool:
        assert entries[key]["domain"] == ood.OUT_OF_DOMAIN and not entries[key].get("joints")
        size = ood.registry_extent(entries[key], GRASPABLE_MAX_DIM)
        assert max(size) <= GRASPABLE_MAX_DIM + 1e-12
        assert size == pytest.approx([v * max(size) / max(entries[key]["native_extent"])
                                      for v in entries[key]["native_extent"]])      # its own proportions
    assert "palatial_d00535_muffin" in pool and "food_produce_banana_a01" not in pool
    assert "dishware_cup_paper_a01" not in pool  # the shipped cup's category is familiar
    assert not [k for k in ood.registry_pool(entries, exclude_category="muffin") if entries[k]["category"] == "muffin"]


def test_a_row_with_a_shipped_package_keeps_its_shipped_domain():
    """``domain`` is data on the row (copied from the 1.x split where no shipped category decides); a row wrapping
    a shipped package agrees with that package's shipped categories, so the two cannot drift apart."""
    from realm.assets import semantics
    from realm.environments.task_specs import registry

    packaged = {k: r for k, r in registry().items() if r.get("package") in semantics.inventory()["packages"]}
    assert len(packaged) > 30
    for key, row in packaged.items():
        assert row["domain"] == semantics.package_domain(row["package"]), key


def test_shared_engine_swaps_the_main_for_an_out_of_domain_model():
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.perturbations.structural import change_task
    from realm.environments.task_specs import prepare_spec, registry

    spec = prepare_spec("DROID10/pick_spoon")
    old = next(o for o in spec["objects"] if o["role"] == "main")
    for seed in range(6):
        new_spec = change_task(spec, "VSB-NOBJ", np.random.default_rng(seed))
        main = next(o for o in new_spec["objects"] if o["role"] == "main")
        key = main["asset"]["key"]
        assert main["name"] == old["name"] and main["asset"]["category"] != old["asset"]["category"]
        assert main["asset"] == dict(source="registry", key=key, category=registry()[key]["category"])
        assert key in ood.registry_pool(registry())
        assert main["bounding_box"] == ood.registry_extent(registry()[key], GRASPABLE_MAX_DIM)   # not the spoon's
        bottom = lambda o: o["centre_z_above_table"] - o["bounding_box"][2] / 2   # noqa: E731
        assert bottom(main) == pytest.approx(bottom(old))                        # stands where the spoon lay
        noun = main["asset"]["category"].replace("_", " ")
        assert noun in new_spec["prompt"] and new_spec["nouns"]["object"] == noun
        assert spec["nouns"]["object"] not in new_spec["prompt"]
    with pytest.raises(UnsupportedCell, match="specific mechanism"):
        change_task(prepare_spec("DROID10/push_switch"), "VSB-NOBJ", np.random.default_rng(0))


def test_shared_engine_small_pool_fails_loudly(monkeypatch):
    from realm.environments.perturbations import structural as perturbations
    from realm.environments.task_specs import prepare_spec

    monkeypatch.setattr(perturbations, "registry_pool", lambda *a, **k: ["palatial_d00535_muffin",
                                                                         "palatial_d00407_apricot"])
    with pytest.raises(ood.OutOfDomainPoolError, match="2 out-of-domain"):
        perturbations.change_task(prepare_spec("DROID10/pick_spoon"), "VSB-NOBJ", np.random.default_rng(0))
