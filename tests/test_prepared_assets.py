"""CPU OpenUSD tests: complete portable asset mirrors."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom

from realm.assets.nucleus import mirror, verify


def test_nucleus_mirror_copies_dependencies_verifies_hashes_and_detects_missing_data(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    child = Usd.Stage.CreateNew(str(source/"body.usda"))
    prim = UsdGeom.Cube.Define(child, "/Body").GetPrim()
    child.SetDefaultPrim(prim)
    prim.CreateAttribute("test:texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("color.png"))
    child.GetRootLayer().Save()
    parent = Usd.Stage.CreateNew(str(source/"robot.usda"))
    root = parent.DefinePrim("/Robot", "Xform")
    parent.SetDefaultPrim(root)
    root.GetReferences().AddReference("body.usda")
    parent.DefinePrim("/Proto", "Xform")
    parent.DefinePrim("/Robot/Copy").GetReferences().AddInternalReference("/Proto")
    parent.GetRootLayer().Save()
    (source/"color.png").write_bytes(b"texture-content-for-dependency-test")
    result = mirror(source.as_uri(), target, target="robot.usda")
    assert set(result["files"]) == {"robot.usda", "body.usda", "color.png"}
    assert verify(target) == []
    (target/"color.png").write_bytes(b"changed")
    assert verify(target) == ["color.png"]
    saved = json.loads((target/"manifest.json").read_text())
    assert saved["base_url"] == source.as_uri()
