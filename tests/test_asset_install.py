"""R7.4 / A-R55: the documented install (``setup.sh --assets`` = catalogue + registry fetch) and the asset check resolve
the same files. One registry-root rule (``realm.paths.bimanual_root``) and one SimReady lookup
(``realm.assets.wrappers.simready_package``) serve ``realm validate --assets`` and the scene build; with
``REALM_BIMANUAL_ROOT`` set nothing changes. Every source the fetch downloads has a licence row, none NC / SA."""
from pathlib import Path

from realm import paths as P
from realm.assets import registry_fetch as F
from realm.assets import wrappers as W

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co/datasets/nvidia/simready-assets/tree/main/"


def _package(base: Path, folder: str) -> Path:
    usd = base / folder / f"{folder}.usd"
    usd.parent.mkdir(parents=True)
    usd.write_text("#usda 1.0\n")
    return usd


def test_registry_root_rule(tmp_path):
    assets = tmp_path / "realm_assets"
    assert P.bimanual_root({}) == P.REPO_ROOT / "custom_assets/bimanual"
    assert P.bimanual_root({"REALM_ASSET_ROOT": str(assets)}) == P.REPO_ROOT / "custom_assets/bimanual"  # no assets/
    (assets / "bimanual/assets").mkdir(parents=True)
    assert P.bimanual_root({"REALM_ASSET_ROOT": str(assets)}) == assets / "bimanual"
    # set: exactly as before, whatever the asset root holds
    assert P.bimanual_root({"REALM_BIMANUAL_ROOT": "/x/y", "REALM_ASSET_ROOT": str(assets)}) == Path("/x/y")


def test_simready_beside_the_registry_root_is_unchanged_with_the_variable_set(tmp_path, monkeypatch):
    assets, other = tmp_path / "realm_assets", tmp_path / "elsewhere"
    _package(other / "simready", "food_produce_banana_a01")             # only under $REALM_ASSET_ROOT/simready
    monkeypatch.setenv("REALM_ASSET_ROOT", str(other))
    monkeypatch.setenv("REALM_BIMANUAL_ROOT", str(assets / "bimanual"))
    assert W.simready_package("food_produce_banana_a01", assets / "bimanual") is None
    assert W.source_usd(HF + "food_produce_banana_a01", assets / "bimanual") is None
    beside = _package(assets / "simready", "food_produce_banana_a01")   # beside the root: found, as before
    assert W.source_usd(HF + "food_produce_banana_a01", assets / "bimanual") == beside


def test_simready_under_the_asset_root_without_the_variable(tmp_path, monkeypatch):
    assets = tmp_path / "realm_assets"
    usd = _package(assets / "simready", "kitchenware_bowl_c01")
    monkeypatch.delenv("REALM_BIMANUAL_ROOT", raising=False)
    monkeypatch.setenv("REALM_ASSET_ROOT", str(assets))
    checkout_root = tmp_path / "checkout/custom_assets/bimanual"         # a root not beside the catalogue
    assert W.simready_package("kitchenware_bowl_c01", checkout_root) == assets / "simready/kitchenware_bowl_c01"
    assert W.source_usd(HF + "kitchenware_bowl_c01", checkout_root) == usd
    assert W.source_usd(HF + "not_installed_a01", checkout_root) is None


def test_the_check_and_the_scene_build_resolve_through_one_function():
    assert F.source_usd is W.source_usd
    scene_build = (ROOT / "realm/sim/wrapper_usd.py").read_text()     # imports pxr: read, not imported
    assert "from realm.assets.wrappers import" in scene_build and "src = source_usd(row[\"source\"], root)" in scene_build
    text = (ROOT / "realm/assets/wrappers.py").read_text()
    assert text.count("simready_package(") == 2                           # defined once, called by source_usd
    assert F.ROOT == P.DATA_ROOT


def test_pen_textures_are_fetched_and_checked_by_one_condition(tmp_path, monkeypatch):
    from realm.robots import registry as R

    monkeypatch.setattr(R, "has_shared_engine", lambda: False)
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "rows_in_scope", lambda: {})
    assert not F.pen_textures_apply()
    assert not [m for m in F.verify_offline_assets(check_rooms=False, check_hdri=False) if "pen_plastic" in m]
    (tmp_path / F.PEN_DIR).mkdir(parents=True)
    assert F.pen_textures_apply()
    assert len([m for m in F.verify_offline_assets(check_rooms=False, check_hdri=False) if "pen_plastic" in m]) == 4


def test_fetch_sources_lists_every_download():
    rows = {"a_row": dict(source=HF + "a_row"), "local": dict(source="assets/third_party/local/x.usd"),
            "prim": dict(procedural="box", source=HF + "p"), "own": dict(source=HF + "own", usd="custom_assets/x.usd")}
    out = F.fetch_sources(rows, pen=True)
    kinds = [s["kind"] for s in out]
    assert [s["name"] for s in out if s["kind"] == "object"] == ["a_row"]       # repo paths, procedural props and own files fetch nothing
    assert kinds.count("pen") == 1 and kinds.count("hdri") == len(F.DEFAULT_HDRIS)
    from realm.assets.isaac import DEFAULT_ASSETS

    assert [s["name"] for s in out if s["kind"] == "isaac"] == list(DEFAULT_ASSETS)
    scoped = F.fetch_sources(rows, pen=False, isaac=("Isaac/Environments/Office/office.usd",), nucleus={"Isaac/a.usd": "0"})
    assert [(s["kind"], s["name"]) for s in scoped if s["kind"] in ("isaac", "nucleus")] == [
        ("isaac", "Isaac/Environments/Office/office.usd"), ("nucleus", "Isaac/a.usd")]
    assert all(s["url"].startswith("https://") for s in out)
    assert "pen" not in [s["kind"] for s in F.fetch_sources(rows, pen=False)]


def test_setup_assets_runs_the_registry_fetch_after_the_catalogue():
    text = (ROOT / "setup.sh").read_text()
    body = text[text.index("fetch_assets() {"):]
    assert body.index("realm.assets.fetch --catalog") < body.index("realm.assets.registry_fetch")
    assert 'REALM_BIMANUAL_ROOT="$ASSET_ROOT/bimanual"' in body
    page = (ROOT / "wiki/Installation.md").read_text()
    assert "python -m realm.assets.registry_fetch" in page and "bimanual" not in page.split("## Assets")[1].split("## ")[0]


def test_main_fetches_the_isaac_defaults_and_a_release_tree_what_its_plans_draw(tmp_path, monkeypatch):
    from realm.assets.isaac import DEFAULT_ASSETS, KLT_BIN
    from realm.robots import registry as R

    monkeypatch.setattr(R, "has_shared_engine", lambda: True)                # a tree with the shared engine (the full tree)
    assert F.isaac_in_scope() == tuple(DEFAULT_ASSETS)                       # unchanged
    assert F.isaac_in_scope(rooms=False) == (KLT_BIN,)                        # --no-rooms, as before
    room = "Isaac/Environments/Office/office.usd"
    (tmp_path / "rows.json").write_text('{"rows": [], "isaac": ["%s"]}' % room)
    monkeypatch.setattr(F, "DRAWABLE_ROWS", tmp_path / "rows.json")
    monkeypatch.setattr(R, "has_shared_engine", lambda: False)
    assert F.isaac_in_scope() == (room,) and F.isaac_in_scope(rooms=False) == ()


def test_a_release_tree_checks_only_the_isaac_files_its_plans_draw(tmp_path, monkeypatch):
    import gzip
    import json

    from realm.robots import registry as R

    room = "Isaac/Environments/Office/office.usd"
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/isaac_env_manifest.json.gz").write_bytes(gzip.compress(json.dumps(
        {"Isaac/Props/KLT_Bin/small_KLT.usd": ["Isaac/Props/KLT_Bin/small_KLT.usd"], room: [room, "Isaac/x.mdl"]}).encode()))
    (tmp_path / "rows.json").write_text(json.dumps(dict(rows=[], isaac=[room])))
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "DRAWABLE_ROWS", tmp_path / "rows.json")
    monkeypatch.setattr(F, "rows_in_scope", lambda: {})
    monkeypatch.setattr(R, "has_shared_engine", lambda: False)
    isaac = [m for m in F.verify_offline_assets(check_rooms=True, check_hdri=False) if m.startswith("assets/third_party/isaac")]
    assert sorted(isaac) == ["assets/third_party/isaac/Isaac/Environments/Office/office.usd",
                             "assets/third_party/isaac/Isaac/x.mdl"]                # no KLT bin file


def test_the_nucleus_closure_is_committed_and_rewritten_from_a_mirror(tmp_path):
    import json

    from realm.assets import nucleus as N

    files = N.closure()
    assert N.TARGET in files and all(rel.startswith(("Isaac/", "NVIDIA/")) for rel in files)
    (tmp_path / "mirror").mkdir()
    (tmp_path / "mirror/manifest.json").write_text(json.dumps(dict(target=N.TARGET, files={N.TARGET: "ab", "Isaac/y": "cd"})))
    out = tmp_path / "closure.json"
    assert N.write_closure(tmp_path / "mirror", out) == {"Isaac/y": "cd", N.TARGET: "ab"}
    assert N.closure(out) == {"Isaac/y": "cd", N.TARGET: "ab"}
