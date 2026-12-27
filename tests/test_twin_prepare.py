"""The twin prepare step (tooling/twins/prepare.py) without network or pxr: pinned downloads, the recipe's
coverage of the stage configs, the panorama transform and the per-file comparison."""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from tooling.twins import prepare as P

REPO = Path(__file__).resolve().parents[1]
STAGES = sorted(glob.glob(str(REPO / "realm/config/stages/twin_*.yaml")))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Opener:
    "A stand-in for the network: url -> bytes, recording every request."
    def __init__(self, files: dict):
        self.files, self.calls = files, []

    def __call__(self, url):
        self.calls.append(url)
        return self.files[url]


# ---- downloads ----------------------------------------------------------------------------------
def test_a_download_is_kept_only_with_its_pinned_hash(tmp_path):
    dest, data = tmp_path / "a" / "b.jpg", b"panorama bytes"
    opener = Opener({"u": data})
    assert P.download("u", dest, sha(data), opener) == "downloaded" and dest.read_bytes() == data
    assert P.download("u", dest, sha(data), opener) == "present" and opener.calls == ["u"]
    other = tmp_path / "c.jpg"
    with pytest.raises(ValueError, match="not the pinned"):
        P.download("u", other, sha(b"something else"), opener)
    assert not other.exists() and not list(tmp_path.glob("*.part"))


def test_a_file_on_disk_with_another_hash_is_downloaded_again(tmp_path):
    dest, data = tmp_path / "b.png", b"tile"
    dest.write_bytes(b"stale")
    assert P.download("u", dest, sha(data), Opener({"u": data})) == "downloaded" and dest.read_bytes() == data


def test_a_tile_already_in_a_fetched_package_is_copied_not_downloaded(tmp_path):
    data = b"albedo"
    sources = {"simready": {"repo": "r", "revision": "v", "url": "https://hf/{package}/{file}"},
               "tiles": {"t_x": {"package": "pkg", "alb": {"file": "t_x_tile_alb.png", "sha256": sha(data)}}}}
    fetched = tmp_path / P.SIMREADY_TEXTURES.format(package="pkg", file="t_x_tile_alb.png")
    fetched.parent.mkdir(parents=True)
    fetched.write_bytes(data)
    opener = Opener({})
    tiles = P.fetch_tiles(tmp_path, sources, ["t_x"], opener)
    assert Path(tiles["t_x"]["alb"]).read_bytes() == data and opener.calls == []
    fetched.write_bytes(b"another version of the tile")                  # not the pinned one: downloaded
    Path(tiles["t_x"]["alb"]).unlink()
    assert P.download("https://hf/pkg/t_x_tile_alb.png", Path(tiles["t_x"]["alb"]), sha(data),
                      Opener({"https://hf/pkg/t_x_tile_alb.png": data}), local=fetched) == "downloaded"


def test_tiles_come_from_their_pinned_package_at_the_pinned_revision(tmp_path):
    alb, nor = b"albedo", b"normal"
    sources = {"simready": {"repo": "org/repo", "revision": "abc",
                            "url": "https://hf/{repo}/{revision}/{package}/{file}"},
               "tiles": {"t_x_a01": {"package": "pkg_a01", "alb": {"file": "t_x_a01_tile_alb.png", "sha256": sha(alb)},
                                     "nor": {"file": "t_x_a01_tile_nor.png", "sha256": sha(nor)}}}}
    opener = Opener({"https://hf/org/repo/abc/pkg_a01/t_x_a01_tile_alb.png": alb,
                     "https://hf/org/repo/abc/pkg_a01/t_x_a01_tile_nor.png": nor})
    tiles = P.fetch_tiles(tmp_path, sources, ["t_x_a01", "t_x_a01"], opener)
    assert set(tiles["t_x_a01"]) == {"alb", "nor"} and len(opener.calls) == 2
    assert Path(tiles["t_x_a01"]["alb"]) == tmp_path / "twins/sources/pkg_a01/t_x_a01_tile_alb.png"
    assert Path(tiles["t_x_a01"]["nor"]).read_bytes() == nor
    with pytest.raises(KeyError, match="not pinned"):
        P.fetch_tiles(tmp_path, sources, ["t_unpinned_a01"], opener)
    with pytest.raises(KeyError, match="not pinned"):
        P.fetch_panorama(tmp_path, {"panoramas": {}}, "lebombo", opener)


def test_prepare_fetches_each_source_once_then_builds_every_task(tmp_path, monkeypatch):
    pano, tile = b"pano", b"tile"
    sources = {"polyhaven": {"url": "https://ph/{name}.jpg"}, "panoramas": {"room": sha(pano)},
               "simready": {"repo": "r", "revision": "v", "url": "https://hf/{package}/{file}"},
               "tiles": {"t_a": {"package": "p", "alb": {"file": "t_a_tile_alb.png", "sha256": sha(tile)}}}}
    piece = {"name": "table", "builder": "slab", "size": [1.0, 1.0, 1.0], "materials": {"main": {"tile": "t_a"}}}
    recipe = {t: {"panorama": {"name": "room", "yaw_deg": 0.0}, "pieces": [piece]} for t in ("one", "two")}
    built = []
    monkeypatch.setattr(P, "build_task", lambda task, entry, root, tiles: built.append((task, sorted(tiles))))
    opener = Opener({"https://ph/room.jpg": pano, "https://hf/p/t_a_tile_alb.png": tile})
    assert P.prepare(tmp_path, None, recipe, sources, opener) == ["one", "two"]
    assert sorted(opener.calls) == ["https://hf/p/t_a_tile_alb.png", "https://ph/room.jpg"]
    assert built == [("one", ["t_a"]), ("two", ["t_a"])]
    assert (tmp_path / P.PANORAMA_SOURCES / "room.jpg").read_bytes() == pano
    with pytest.raises(KeyError, match="no recipe"):
        P.prepare(tmp_path, ["three"], recipe, sources, opener)


# ---- the committed recipe, sources and digests ------------------------------------------------------
def test_every_twin_stage_asset_is_in_the_recipe_and_nothing_else_is():
    recipe = P.load_recipe()
    assert len(STAGES) == 10 and len(recipe) == 10
    for path in STAGES:
        stage = yaml.safe_load(Path(path).read_text())
        task = stage["name"][len("twin_"):]
        entry = recipe[task]
        named = {o["usd_path"] for o in [stage["surface"], *stage.get("backdrop", [])]
                 if str(o.get("usd_path", "")).startswith(f"${{REALM_ASSET_ROOT}}/twins/{task}/")}
        assert named == {f"${{REALM_ASSET_ROOT}}/twins/{task}/{p['name']}.usda" for p in entry["pieces"]}, task
        assert stage["panorama"]["proxy"] == f"${{REALM_ASSET_ROOT}}/twins/{task}/room_proxy.usda"
        assert stage["panorama"]["background"] == f"hdri:twin__{task}"
        assert entry["room_proxy"]["texture"] == f"{P.PANORAMAS}/twin__{task}.jpg"


def test_every_recipe_source_is_pinned_and_every_output_has_a_digest():
    recipe, sources, digests = P.load_recipe(), P.load_sources(), P.load_file_digests()
    assert {e["panorama"]["name"] for e in recipe.values()} <= set(sources["panoramas"])
    assert set(P.recipe_tiles(recipe.values())) <= set(sources["tiles"])
    for task, entry in recipe.items():
        expected = {entry["room_proxy"]["texture"], f"twins/{task}/room_proxy.usda",
                    *(f"twins/{task}/{p['name']}.usda" for p in entry["pieces"])}
        assert expected <= set(digests), sorted(expected - set(digests))
        textured = any(m.get("tile") for p in entry["pieces"] for m in p["materials"].values())
        assert any(r.startswith(f"twins/{task}/textures/") for r in digests) == textured, task
    for pin in sources["tiles"].values():
        assert {"package", "alb"} <= set(pin) and all(len(pin[ch]["sha256"]) == 64 for ch in P.CHANNELS if ch in pin)


def test_the_recipe_materials_are_furniture_materials():
    for entry in P.load_recipe().values():
        for piece in entry["pieces"]:
            for material in P.materials_of(piece["materials"]).values():
                assert isinstance(material.rgb, tuple) and len(material.rgb) == 3


# ---- panorama and comparison --------------------------------------------------------------------
def test_the_panorama_is_resized_to_the_twin_size_and_turned_left_by_its_yaw(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PANORAMA_SIZE", (256, 128))      # small, and PNG (lossless) to see the turn exactly
    rng = np.random.default_rng(0)
    src = tmp_path / "src.png"
    Image.fromarray(rng.integers(0, 255, (64, 128, 3), dtype=np.uint8)).save(src)
    flat = np.asarray(Image.open(P.panorama(src, 0.0, tmp_path / "a" / "flat.png")))
    turned = np.asarray(Image.open(P.panorama(src, 90.0, tmp_path / "turned.png")))
    assert flat.shape == (128, 256, 3)
    np.testing.assert_array_equal(turned, np.roll(flat, -64, axis=1))


def _png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(pixels, np.uint8)).save(path)
    return path


def test_compare_reports_equal_within_bound_differs_and_missing(tmp_path):
    root, ref = tmp_path / "root", tmp_path / "ref"
    base = np.full((4, 4, 3), 100)
    recorded = sha(_png(ref / "t/a.png", base).read_bytes())
    _png(root / "t/a.png", base)
    assert P.compare(root, "t/a.png", recorded) == ("equal", "")
    assert P.compare(root, "t/a.png", None, ref) == ("equal", "")
    _png(root / "t/a.png", base + np.eye(4)[:, :, None] * 2)            # re-encoded: other bytes, 2 levels off
    assert P.compare(root, "t/a.png", None, ref) == ("within bound", "max abs diff 2")
    assert P.compare(root, "t/a.png", None, ref, bound=1) == ("differs", "max abs diff 2")
    assert P.compare(root, "t/a.png", recorded)[0] == "differs"          # no reference: bytes only
    assert P.compare(root, "t/a.png", None) == ("differs", "no recorded digest (realm/config/twins/derived_assets.json)")
    _png(root / "t/b.png", np.zeros((2, 2, 3)))
    _png(ref / "t/b.png", np.zeros((4, 4, 3)))
    assert P.compare(root, "t/b.png", None, ref) == ("differs", "image size or mode differs")
    (root / "t/c.usda").write_text("#usda 1.0\n")
    assert P.compare(root, "t/c.usda", sha(b"#usda 1.1\n")) == ("differs", "bytes differ")
    assert P.compare(root, "t/c.usda", None, ref) == ("differs", "not in the reference root")
    assert P.compare(root, "t/none.usda", "0" * 64) == ("missing", "")


def test_check_lists_every_referenced_texture_and_every_recorded_file(tmp_path, capsys):
    recipe = {"x": {"room_proxy": {"texture": f"{P.PANORAMAS}/twin__x.jpg"}, "pieces": [{"name": "table"}]}}
    piece = tmp_path / "twins/x/table.usda"
    piece.parent.mkdir(parents=True)
    piece.write_text('asset inputs:file = @textures/t_a_tile_alb.png@\nasset inputs:file = @textures/t_a_tile_nor.png@\n')
    (tmp_path / "twins/x/textures").mkdir()
    (tmp_path / "twins/x/textures/t_a_tile_alb.png").write_bytes(b"alb")
    assert P.outputs(tmp_path, recipe, ["x"]) == [f"{P.PANORAMAS}/twin__x.jpg", "twins/x/room_proxy.usda",
                                                   "twins/x/table.usda", "twins/x/textures/t_a_tile_alb.png",
                                                   "twins/x/textures/t_a_tile_nor.png"]
    digests = {"twins/x/table.usda": sha(piece.read_bytes()), "twins/x/textures/t_a_tile_alb.png": sha(b"alb"),
               "twins/x/old.usda": sha(b"gone"), "twins/y/table.usda": sha(b"another task")}
    rows = {rel: status for rel, status, _ in P.check(tmp_path, ["x"], recipe, digests)}
    assert rows == {f"{P.PANORAMAS}/twin__x.jpg": "missing", "twins/x/room_proxy.usda": "missing",
                    "twins/x/table.usda": "equal", "twins/x/textures/t_a_tile_alb.png": "equal",
                    "twins/x/textures/t_a_tile_nor.png": "missing", "twins/x/old.usda": "missing"}
    assert not P.report(P.check(tmp_path, ["x"], recipe, digests))
    assert "FAILED -- 4 problem(s): 2 equal, 4 missing of 6 file(s)" in capsys.readouterr().out
    assert P.report([("a", "equal", ""), ("b", "within bound", "max abs diff 1")])
    assert "PASSED -- 1 equal, 1 within bound of 2 file(s)" in capsys.readouterr().out


def test_record_writes_the_reference_digests_and_usd_content(tmp_path):
    recipe = {"x": {"pieces": [{"name": "table"}]}}
    (tmp_path / "twins/x").mkdir(parents=True)
    (tmp_path / "twins/x/table.usda").write_text("no textures\n")
    out = tmp_path / "derived_assets.json"
    P.record(tmp_path, ["x"], recipe, out, content_hash=lambda path: "content")
    assert json.loads(out.read_text()) == {"files": {"twins/x/table.usda": sha(b"no textures\n")},
                                           "content": {"twins/x/table.usda": "content"}}
    assert P.load_file_digests(out) == {"twins/x/table.usda": sha(b"no textures\n")}


def test_a_piece_whose_size_is_not_the_recipes_is_reported_with_both_sizes(tmp_path):
    recipe = {"x": {"pieces": [{"name": "table", "size": [1.0, 1.0, 0.6156]}]}}
    (tmp_path / "twins/x").mkdir(parents=True)
    usda = '#usda 1.0\ndef Xform "obj"\n{\n    custom float3 realm:native_extent = (1, 1, 0.75)\n}\n'
    (tmp_path / "twins/x/table.usda").write_text(usda)
    rows = P.check(tmp_path, ["x"], recipe, {"twins/x/table.usda": sha(usda.encode())}, content={})
    assert rows == [("twins/x/table.usda", "differs", "native_extent [1.0, 1.0, 0.75], configs [1.0, 1.0, 0.6156]")]
