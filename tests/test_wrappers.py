"""Object-list wrappers are built from their row (``realm.assets.wrappers``), never shipped as files.

Host: one list, neutral keys, data-only rows, the logical path <-> key mapping, the axes rule, the input hash and
the refusal when a source is missing. Container / any host with ``pxr`` and the asset root: every built row
rebuilds to the measured fields it records (the guard against a list that drifted from its wrappers).
"""
from __future__ import annotations

import os
from pathlib import Path
import re

import pytest

from realm.assets import wrappers as w
from realm.assets.registry import registry
from realm.paths import host_asset_root

ROOT = Path(__file__).resolve().parents[1]
SOURCES = Path(os.environ.get("REALM_BIMANUAL_ROOT", host_asset_root(os.environ) / "bimanual"))
#: Every field a row may carry: inputs, labels and measured fields (realm/assets/wrappers.py).
ROW_FIELDS = set(w.INPUTS) | set(w.MEASURED) | {
    "category", "noun", "package", "domain", "vessel", "license", "note", "usd", "sha256"}
NEUTRAL_KEY = re.compile(r"^(palatial_d\d{5}_[a-z0-9_]+|forgecad_[a-z0-9_]+|realm_[a-z0-9_]+|[A-Za-z0-9]+(_[A-Za-z0-9]+)+)$")


def test_no_wrapper_files_ship_in_the_repo():
    assert not (ROOT / "custom_assets/bimanual/assets/objects").exists()
    assert w.REGISTRY_FILE == ROOT / "realm/config/objects/objects.yaml"


def test_one_row_per_source_mesh_under_a_neutral_key():
    reg = registry()
    sources = [(r["source"], r.get("procedural", {}).get("parts") and k) for k, r in reg.items()]
    assert len(sources) == len(set(map(str, sources)))
    for key, row in reg.items():
        assert NEUTRAL_KEY.match(key), key
        assert set(row) <= ROW_FIELDS, (key, set(row) - ROW_FIELDS)
        assert row["domain"] in ("in_domain", "out_of_domain", "unlisted"), key
        assert row["category"], key


def test_no_object_is_named_in_the_loader():
    reg = registry()
    for path in ("realm/assets/wrappers.py", "realm/sim/wrapper_usd.py"):
        text = (ROOT / path).read_text()
        named = [k for k in reg if k in text]
        assert not named, (path, named)


def test_every_row_is_built_or_names_its_own_file():
    for key, row in registry().items():
        if w.is_built(row):
            assert row.get("procedural") or row.get("source"), key
            assert w.key_of(w.logical_path(key), registry()) == key
        else:
            assert row["usd"].startswith("${REALM_REPO}/"), key


def test_logical_paths_map_to_keys_under_any_root():
    reg = registry()
    for prefix in ("", "/data/realm_assets/bimanual/", "${REALM_ASSET_ROOT}/bimanual/"):
        assert w.key_of(prefix + "assets/objects/kitchenware_mug_c01/model.usda", reg) == "kitchenware_mug_c01"
        assert w.key_of(prefix + "assets/objects/realm_ticket/model.usda", reg) == "realm_ticket"
    assert w.key_of("/data/realm_assets/simready/x/simready_usd/sm_x_01.usd", reg) is None
    assert w.key_of("assets/objects/no_such_row/model.usda", reg) is None


def test_the_axes_follow_the_size_by_one_rule():
    row = registry()["palatial_d00820_storage_container_tray"]          # one mesh, two task sizes
    assert w.axes(row) == w.IDENTITY_AXES
    assert w.axes(row, [0.1089, 0.1595, 0.0539]) == (0, 1, 2)
    assert w.axes(row, [0.235, 0.251, 0.057]) == (1, 0, 2)
    assert w.extent(row, [0.235, 0.251, 0.057]) == [row["native_extent"][1], row["native_extent"][0],
                                                     row["native_extent"][2]]
    switch = registry()["forgecad_light_switch_plate"]                  # articulated: its `turn`, never permuted
    assert w.axes(switch, [0.025, 0.06, 0.12]) == w.IDENTITY_AXES and switch["turn"]
    assert w.pool_extent(row, 0.12) == pytest.approx([v * 0.12 / max(row["native_extent"]) for v in row["native_extent"]])


def test_the_cache_follows_the_inputs_and_the_size():
    row = dict(registry()["kitchenware_mug_c01"])
    base = w.cache_path("kitchenware_mug_c01", w.build_inputs(row, [0.1, 0.1, 0.1]), "/r")
    assert w.cache_path("kitchenware_mug_c01", w.build_inputs({**row, "noun": "cup"}, [0.1, 0.1, 0.1]), "/r") == base
    assert w.cache_path("kitchenware_mug_c01", w.build_inputs({**row, "container": False}, [0.1, 0.1, 0.1]), "/r") != base
    assert w.cache_path("kitchenware_mug_c01", w.build_inputs(row, [0.1, 0.1, 0.1], {"rgb": [1, 0, 0]}), "/r") != base
    tray = registry()["palatial_d00820_storage_container_tray"]
    flat, turned = w.build_inputs(tray, [0.1089, 0.1595, 0.0539]), w.build_inputs(tray, [0.235, 0.251, 0.057])
    assert turned["axes"] == [1, 0, 2] and w.input_hash(turned) != w.input_hash(flat)
    assert base.relative_to("/r").parts[:2] == ("tmp", "wrappers")


def test_a_missing_source_is_refused_by_name(tmp_path):
    row = registry()["food_produce_orange_c01"]
    assert w.source_usd(row["source"], tmp_path) is None
    assert re.search(r"'food_produce_orange_c01'.*food_produce_orange_c01.*setup.sh --assets.*registry_fetch",
                     w.missing_source("food_produce_orange_c01", row, tmp_path))


def test_spawn_builds_the_wrapper_from_its_row_at_its_size():
    body = (ROOT / "realm/sim/assets.py").read_text()
    body = body[body.index("def spawn_cfg("):]
    assert body.index("wrapper_file(key, r, bbox, a)") < body.index("sim_utils.UsdFileCfg(")
    assert "resolve_wrapper(expand_path(spec.usd_path), spec.native_extent or spec.bounding_box)" in (
        ROOT / "realm/sim/object_usd.py").read_text()
    body = (ROOT / "realm/sim/wrapper_usd.py").read_text()
    body = body[body.index("def build("):]
    assert body.index("raise FileNotFoundError(missing_source(") < body.index("wrap(")


@pytest.mark.parametrize("key", sorted(k for k, row in registry().items() if w.is_built(row)))
def test_the_list_records_what_its_wrapper_measures(key, tmp_path):
    pytest.importorskip("pxr")
    from realm.sim.wrapper_usd import build, resolve

    row = registry()[key]
    assert resolve("/elsewhere/table.usd") == "/elsewhere/table.usd"
    if not row.get("procedural") and w.source_usd(row["source"], SOURCES) is None:
        pytest.skip(f"{key}: source not under {SOURCES} (set REALM_BIMANUAL_ROOT)")
    facts = build(key, row, tmp_path / "model.usda", root=SOURCES)
    for field, value in facts.items():
        if field == "native_extent":
            assert value == pytest.approx(row[field], abs=1e-4), field
        elif value is None:
            assert field not in row, field
        else:
            assert value == row.get(field), field
