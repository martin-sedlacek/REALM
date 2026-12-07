"""With pxr (the container, or usd-core): a twin rebuilt by the prepare step from its pinned public sources is the
validated one, file by file; and the twins prepared in ``$REALM_ASSET_ROOT`` are the validated ones.

Sources already in ``$REALM_ASSET_ROOT`` (a prepared root, or fetched SimReady packages) are copied after their hash
is checked; anything else is downloaded (network)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("pxr")
from realm.assets.catalog import asset_root  # noqa: E402
from tooling.twins import prepare as P  # noqa: E402

#: One textured twin (a composite counter in walnut and painted metal), with its panorama and room proxy.
TASK = "rotate_marker"


def _ok(rows) -> list:
    return [row for row in rows if row[1] not in ("equal", "within bound")]


def test_one_twin_rebuilds_from_its_public_sources_to_the_validated_files(tmp_path):
    root, recipe, sources = Path(asset_root()), P.load_recipe(), P.load_sources()
    entry = recipe[TASK]
    seeded = [P.panorama_source(root, entry["panorama"]["name"]).relative_to(root)]
    for tile in P.recipe_tiles([entry]):
        pin = sources["tiles"][tile]
        for ch in P.CHANNELS:
            if ch in pin:       # a prepared root's copy, or the file of a fetched SimReady package
                seeded += [Path(P.TILE_SOURCES) / pin["package"] / pin[ch]["file"],
                           Path(P.SIMREADY_TEXTURES.format(package=pin["package"], file=pin[ch]["file"]))]
    for rel in seeded:                       # download() checks each one's hash again
        if (root / rel).is_file():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, tmp_path / rel)
    P.prepare(tmp_path, [TASK], recipe, sources)
    reference = root if (root / "twins" / TASK).is_dir() else None
    rows = P.check(tmp_path, [TASK], recipe, reference=reference)
    assert rows and not _ok(rows), _ok(rows)


def test_the_twins_prepared_in_the_asset_root_are_the_validated_ones():
    root = Path(asset_root())
    if not (root / "twins").is_dir():
        pytest.skip(f"no twins prepared in {root} (python -m tooling.twins.prepare)")
    rows = P.check(root, list(P.load_recipe()))
    assert rows and not _ok(rows), _ok(rows)


def test_usd_files_written_in_another_order_have_the_same_content(tmp_path):
    a, b, c = tmp_path / "a.usda", tmp_path / "b.usda", tmp_path / "c.usda"
    a.write_text('#usda 1.0\n(\n    defaultPrim = "obj"\n)\n\ndef Xform "obj"\n{\n    def Scope "x" {}\n'
                 '    def Scope "y"\n    {\n        float v = 1\n    }\n}\n')
    b.write_text('#usda 1.0\n(\n    defaultPrim = "obj"\n)\n\ndef Xform "obj"\n{\n    def Scope "y"\n    {\n'
                 '        float v = 1\n    }\n    def Scope "x" {}\n}\n')
    c.write_text(b.read_text().replace("float v = 1", "float v = 2"))
    for root, name in ((tmp_path / "r1", "a.usda"), (tmp_path / "r2", "b.usda"), (tmp_path / "r3", "c.usda")):
        root.mkdir()
        (root / "p.usda").write_text((tmp_path / name).read_text())
    assert P.compare(tmp_path / "r1", "p.usda", None, tmp_path / "r2")[0] == "same content"
    assert P.compare(tmp_path / "r1", "p.usda", None, tmp_path / "r3") == ("differs", "1 prim(s) differ, first /obj/y")
