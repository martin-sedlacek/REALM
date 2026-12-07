"""CPU OpenUSD tests: procedural prop cavities and complete portable asset mirrors."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from realm.sim.wrapper_usd import wrapper_file  # noqa: E402
from realm.assets.nucleus import mirror, verify  # noqa: E402
from realm.environments.task_specs import registry  # noqa: E402


@pytest.mark.parametrize("key", ["realm_beaker", "realm_test_tube_rack"])
def test_authored_receivers_have_collision_free_space_inside_their_outer_bounds(key, tmp_path):
    entry = registry()[key]
    assert entry["procedural"]["parts"]
    stage = Usd.Stage.Open(wrapper_file(key, entry, root=tmp_path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    colliders = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) >= 12
    assert all(not cache.ComputeWorldBound(prim).ComputeAlignedRange().Contains(Gf.Vec3d(0,0,0))
               for prim in colliders)
    extent = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange().GetSize()
    np.testing.assert_allclose(extent, entry["native_extent"], atol=1e-4)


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
