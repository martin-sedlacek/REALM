"""Integrity of the SimReady catalogue (realm/config/objects/simready_catalog.yaml) and its API.

Host-only, no GPU, no pxr:  uv run python -m pytest -q tests/test_catalog.py

What is pinned here and why:
* the packages the removed desk suite pinned (PORT_CONTEXT "asset choices per task") are still present
  WITH their measured extent -- V-SC / SB-NOUN / VSB-NOBJ draw them for the twins, and a missing extent
  is a crash at plan time in the container, far from the laptop;
* `Catalog.sample` is deterministic for a given Generator and honours every filter -- the
  perturbation draw order is the specification of V-SC / SB-NOUN / VSB-NOBJ / SB-VRB;
* the tag semantics the planner relies on (distractor / receiver / surface) hold for every entry.
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.assets import catalog as cat_mod  # noqa: E402
from realm.assets.catalog import (  # noqa: E402
    DISTRACTOR_MAX_DIM,
    DISTRACTOR_NATIVE_CEILING,
    REALM_CATEGORIES,
    RECEIVER_TAG_CATEGORIES,
    RECEIVER_MAX_DIM,
    RECEIVER_NATIVE_CEILING,
    REPO_ID,
    SURFACE_CATEGORIES,
    TAGS,
    Catalog,
    CatalogEntry,
)

CATALOG_YAML = PROJECT_ROOT / "realm" / "config" / "objects" / "simready_catalog.yaml"

# PORT_CONTEXT.md "Asset choices per task" + the measured extents it quotes (metres).
PINNED = {
    "desk_a01": [0.802, 1.802, 0.759],
    "kitchenware_bowl_b01": [0.173, 0.173, 0.060],
    "kitchenware_fork_a01": [0.025, 0.200, 0.023],
    "dishware_glass_wine_a01": [0.082, 0.082, 0.227],
    "dishware_glass_8oz_a01": [0.066, 0.066, 0.100],
    "food_produce_banana_a01": [0.116, 0.162, 0.032],
    "box_cardboard_open_a01": [0.636, 0.512, 0.302],
    "food_produce_apple_b01": [0.070, 0.067, 0.068],
    "dishware_mug_a01": [0.114, 0.090, 0.080],
    "book_open_a01": [0.207, 0.320, 0.037],
    "dishware_bowl_a01": [0.163, 0.163, 0.055],
    "dishware_plastic_spoon_a01": [0.157, 0.035, 0.011],
    "food_beverage_bottledWater_b01": [0.068, 0.068, 0.245],
    "instrument_spoon_a01": [0.183, 0.029, 0.029],
}


def test_indexed_catalogue_views_preserve_order_and_own_their_lists(catalog):
    expected = sorted(catalog._entries.values(), key=lambda entry: entry.package)
    assert catalog.entries() == list(catalog) == expected
    for category in catalog.categories():
        assert catalog.by_category(category) == [entry for entry in expected if entry.category == category]
        catalog.by_category(category).clear()
    catalog.entries().clear()
    catalog.packages().clear()
    assert len(catalog.entries()) == len(expected)


@pytest.mark.parametrize("kind", ["V-SC", "VSB-NOBJ", "SB-VRB"])
def test_indexed_catalogue_preserves_full_seeded_plans(catalog, kind):
    from realm.environments.planner import build_plan

    class OriginalLookup(Catalog):
        candidates = None

        def entries(self):
            return [self._entries[key] for key in sorted(self._entries)]

        def by_category(self, category):
            return [entry for entry in self.entries() if entry.category == category]

        def categories(self):
            return sorted({entry.category for entry in self._entries.values()})

    original = OriginalLookup(catalog.entries(), custom=catalog.custom, meta=catalog.meta)
    kwargs = dict(task_cfg_path="REALM_DROID10_TWIN/pick_water_bottle/default.yaml", perturbation=kind,
                  num_envs=4, seed=141)
    old = build_plan(**kwargs, rng=np.random.default_rng(141), catalog=original)
    new = build_plan(**kwargs, rng=np.random.default_rng(141), catalog=catalog)
    assert new.to_json(sort_keys=True) == old.to_json(sort_keys=True)


@pytest.fixture(scope="module")
def raw() -> dict:
    with open(CATALOG_YAML) as f:
        return yaml.safe_load(f)


# -- the YAML ---------------------------------------------------------------------------------

def test_yaml_header(raw):
    assert raw["repo"] == REPO_ID == "nvidia/simready-assets"
    assert raw["license"] == "CC-BY-4.0"
    assert raw["schema_version"] == 1
    assert raw["generated"]
    assert isinstance(raw["entries"], dict) and len(raw["entries"]) >= 120


def test_default_path_is_the_repo_yaml(catalog):
    assert os.path.samefile(catalog.meta["path"], CATALOG_YAML)


def test_no_duplicate_packages_in_yaml_text():
    # yaml.safe_load silently keeps the last duplicate key; check the text itself.
    keys = [line[2:].rstrip(":") for line in CATALOG_YAML.read_text().splitlines()
            if line.startswith("  ") and not line.startswith("   ") and line.rstrip().endswith(":")]
    assert len(keys) == len(set(keys)), sorted({k for k in keys if keys.count(k) > 1})


def test_every_entry_is_well_formed(catalog):
    for e in catalog:
        assert e.category in REALM_CATEGORIES, (e.package, e.category)
        assert e.root_usd.startswith("simready_usd/") and e.root_usd.endswith((".usd", ".usda", ".usdc")), e.package
        assert e.extent is not None and len(e.extent) == 3 and all(v > 0 for v in e.extent), e.package
        assert e.origin_offset is not None and len(e.origin_offset) == 3, e.package
        assert e.bodies >= 1
        assert all(t in TAGS for t in e.tags), (e.package, e.tags)
        assert e.label, (e.package, "semantic label missing")


def test_categories_non_empty_and_declared(catalog):
    cats = catalog.categories()
    assert cats
    assert set(cats) <= set(REALM_CATEGORIES)
    for c in cats:
        assert catalog.by_category(c), c
    assert len(catalog.by_category("bowl")) >= 3
    assert len(catalog.by_category("mug")) >= 3
    # Catalogue category identifiers remain stable; receiver sampling also checks shipped semantics.
    assert catalog.get("dishware_glass_wine_a01").category == "wineglass"
    assert catalog.get("kitchenware_bowl_b01").category == "bowl"
    assert "wineglass" in cats and "bowl" in cats


# -- the pinned task packages -----------------------------------------------------------------

@pytest.mark.parametrize("package", sorted(PINNED))
def test_pinned_package_present_with_measured_extent(catalog, package):
    e = catalog.get(package)
    assert e.extent is not None
    assert "pinned" in e.tags
    assert np.allclose(e.extent, PINNED[package], atol=0.004), (package, e.extent, PINNED[package])


def test_bottled_water_is_two_bodies(catalog):
    e = catalog.get("food_beverage_bottledWater_b01")
    assert e.bodies == 2 and "multi_body" in e.tags


def test_desk_is_a_surface(catalog):
    e = catalog.get("desk_a01")
    assert e.category == "desk" and "surface" in e.tags and "distractor" not in e.tags
    assert abs(e.extent[2] - 0.759) < 0.002   # table top height (tooling/physics/newton_rest_probe.py relies on it)


# -- tags ---------------------------------------------------------------------------------------

def test_tag_constants_come_from_shared():
    from realm.config import shared

    assert DISTRACTOR_MAX_DIM == 0.12 and RECEIVER_MAX_DIM == 0.185
    assert shared.DISTRACTOR_MAX_DIM is DISTRACTOR_MAX_DIM and shared.RECEIVER_MAX_DIM is RECEIVER_MAX_DIM
    # Same-looking names with different meanings are kept apart: tag thresholds vs. planner caps.
    assert cat_mod.GRASPABLE_TAG_MAX_DIM == 0.30 and shared.GRASPABLE_MAX_DIM == 0.15
    assert not hasattr(cat_mod, "GRASPABLE_MAX_DIM") and not hasattr(cat_mod, "RECEIVER_CATEGORIES")
    assert len(RECEIVER_TAG_CATEGORIES) == 11
    assert not hasattr(shared, "RECEIVER_CATEGORIES")  # receiver permissions now depend on the new verb


def test_distractor_tagged_entries_respect_the_max_dim(catalog):
    distractors = catalog.with_tag("distractor")
    assert len(distractors) >= 100
    for e in distractors:
        assert e.max_dim <= DISTRACTOR_NATIVE_CEILING, (e.package, e.max_dim)
        assert "surface" not in e.tags and "large" not in e.tags, e.package
        # the planner's rescale to DISTRACTOR_MAX_DIM never shrinks below DISTRACTOR_MIN_SCALE
        assert DISTRACTOR_MAX_DIM / e.max_dim >= cat_mod.DISTRACTOR_MIN_SCALE - 1e-9
    for e in catalog.with_tag("small"):
        assert e.max_dim <= DISTRACTOR_MAX_DIM, (e.package, e.max_dim)
        assert "distractor" in e.tags


def test_receiver_tagged_entries(catalog):
    receivers = catalog.with_tag("receiver")
    assert len(receivers) >= 10
    for e in receivers:
        assert e.category in RECEIVER_TAG_CATEGORIES, (e.package, e.category)
        assert e.max_dim <= RECEIVER_NATIVE_CEILING, (e.package, e.max_dim)
    assert "kitchenware_bowl_b01" in {e.package for e in receivers}
    assert "box_cardboard_open_a01" in {e.package for e in receivers}


def test_surface_tagged_entries(catalog):
    surfaces = catalog.with_tag("surface")
    assert {e.package for e in surfaces} >= {"desk_a01", "furniture_workbench_standard_d01"}
    for e in surfaces:
        assert e.category in SURFACE_CATEGORIES


def test_tags_are_reproducible_from_the_measured_fields(catalog):
    for e in catalog:
        expect = cat_mod.derive_tags(e.category, e.extent, e.mass_kg, e.bodies, pinned="pinned" in e.tags)
        assert sorted(expect) == sorted(e.tags), (e.package, e.tags, expect)


# -- sample() ----------------------------------------------------------------------------------

def test_sample_is_deterministic(catalog):
    a = catalog.sample(np.random.default_rng(1234), n=5)
    b = catalog.sample(np.random.default_rng(1234), n=5)
    assert [e.package for e in a] == [e.package for e in b]
    assert len({e.package for e in a}) == 5
    c = catalog.sample(np.random.default_rng(1235), n=5)
    assert [e.package for e in a] != [e.package for e in c]


def test_sample_matches_the_documented_draw(catalog):
    # The contract: candidates sorted by package, one rng.choice(len, size=k, replace=False).
    rng = np.random.default_rng(7)
    cands = catalog.candidates(max_dim=0.12)
    expect = [cands[int(i)].package for i in np.random.default_rng(7).choice(len(cands), size=3, replace=False)]
    got = [e.package for e in catalog.sample(rng, n=3, max_dim=0.12)]
    assert got == expect


def test_sample_filters(catalog):
    rng = np.random.default_rng(0)
    for e in catalog.sample(rng, n=4, category="bowl"):
        assert e.category == "bowl"
    for e in catalog.sample(rng, n=20, exclude_categories=["bowl", "mug", "cup"]):
        assert e.category not in ("bowl", "mug", "cup")
    for e in catalog.sample(rng, n=20, max_dim=0.12):
        assert e.max_dim <= 0.12
    for e in catalog.sample(rng, n=20, exclude_packages=["dishware_mug_a01"]):
        assert e.package != "dishware_mug_a01"
    assert catalog.sample(rng, n=0) == []


def test_sample_returns_fewer_with_warning_never_raises(catalog):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        few = catalog.sample(np.random.default_rng(0), n=500, category="desk")
        none = catalog.sample(np.random.default_rng(0), n=1, category="no_such_category")
    assert 0 < len(few) < 500 and none == []
    assert len(w) == 2


def test_sample_skips_unknown_extent_when_max_dim_given():
    entries = [CatalogEntry("a_pkg", "bowl", root_usd="simready_usd/x.usd", extent=[0.1, 0.1, 0.1]),
               CatalogEntry("b_pkg", "bowl", root_usd="simready_usd/x.usd", extent=None)]
    c = Catalog.from_entries(entries)
    assert [e.package for e in c.candidates(max_dim=0.5)] == ["a_pkg"]
    assert [e.package for e in c.candidates()] == ["a_pkg", "b_pkg"]


# -- paths ---------------------------------------------------------------------------------------

def test_resolve_usd_path_shape(catalog, monkeypatch):
    monkeypatch.setenv("REALM_ASSET_ROOT", "/data/realm_assets")
    e = catalog.get("dishware_mug_a01")
    assert catalog.resolve_usd("dishware_mug_a01") == f"/data/realm_assets/simready/dishware_mug_a01/{e.root_usd}"
    assert catalog.package_dir("dishware_mug_a01") == "/data/realm_assets/simready/dishware_mug_a01"
    monkeypatch.setenv("REALM_ASSET_ROOT", "/elsewhere")
    assert catalog.resolve_usd("dishware_mug_a01").startswith("/elsewhere/simready/dishware_mug_a01/")
    monkeypatch.delenv("REALM_ASSET_ROOT")
    assert catalog.resolve_usd("dishware_mug_a01").startswith("/data/realm_assets/")
    with pytest.raises(KeyError):
        catalog.resolve_usd("not_a_package")


def test_from_entries_rejects_duplicates():
    e = CatalogEntry("p", "bowl", root_usd="simready_usd/x.usd")
    with pytest.raises(ValueError):
        Catalog.from_entries([e, e])


def test_custom_section(catalog, monkeypatch):
    assert set(catalog.custom) >= {"realm_switch", "impact_drawer"}
    monkeypatch.setenv("REALM_REPO", "/app")
    assert catalog.resolve_custom_path("realm_switch") == "/app/custom_assets/realm_switch/switch.usda"
    assert catalog.resolve_custom_path("impact_drawer") == "/app/custom_assets/impact_drawer/usd/cabinet.usd"
    monkeypatch.delenv("REALM_REPO")
    assert os.path.exists(catalog.resolve_custom_path("realm_switch"))
    assert os.path.exists(catalog.resolve_custom_path("impact_drawer"))


def test_no_omnigibson_in_asset_layer():
    for path in [*(PROJECT_ROOT / "realm" / "assets").glob("*.py"), CATALOG_YAML]:
        assert "omnigibson" not in path.read_text().lower(), path


def test_labels_are_usable_nouns(catalog):
    # wikidata labels are provenance; the egregious ones are overridden in usd_inspect.LABEL_OVERRIDES
    for e in catalog:
        assert len(e.label) <= 25 and " the " not in e.label, (e.package, e.label)
    assert catalog.get("dishware_mug_a01").label == "mug"
    assert catalog.get("instrument_spoon_a01").label == "spoon"
    assert catalog.get("food_produce_lime_a01").label == "lime"


def test_noun_is_a_function_of_category(catalog):
    assert catalog.get("food_beverage_bottledWater_b01").noun == "water bottle"
    assert catalog.get("food_processed_chips_a01").noun == "bag of chips"
    assert catalog.get("kitchenware_bowl_b01").noun == "bowl"
    for e in catalog:
        assert e.noun == cat_mod.category_noun(e.category) and "_" not in e.noun
