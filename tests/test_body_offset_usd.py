"""CPU OpenUSD: ``object_usd.body_offset_of`` measures where a movable asset's rigid body sits in its
root frame, the offset the DROID engine composes into spawn / reset poses and inverts on read-out
(tests/test_body_offset.py). SimReady packages author the body at ``Geometry/<package>_obj_NN``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from realm.assets.catalog import Catalog  # noqa: E402
from realm.sim.object_usd import body_offset_of  # noqa: E402
from realm.sim.spawn_rules import SIMREADY_VARIANTS  # noqa: E402


def _stage(path, body_at=None, bodies=1, root_body=False):
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Root")
    root.AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))      # replaced by the spawn pose: excluded
    root.AddRotateZOp().Set(40.0)
    stage.SetDefaultPrim(root.GetPrim())
    geometry = UsdGeom.Xform.Define(stage, "/Root/Geometry")
    geometry.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.1, 0.0))
    if root_body:
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    for i in range(bodies):
        body = UsdGeom.Xform.Define(stage, f"/Root/Geometry/obj_{i:02d}")
        if body_at is not None:
            body.AddTranslateOp().Set(Gf.Vec3d(*body_at))
            body.AddRotateZOp().Set(90.0)
        else:
            body.AddTranslateOp().Set(Gf.Vec3d(0.0, -0.1, 0.0))   # cancels Geometry's: at the root frame
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdGeom.Cube.Define(stage, f"/Root/Geometry/obj_{i:02d}/mesh")
    stage.Save()
    return str(path)


def test_offset_is_the_body_in_the_default_prims_frame(tmp_path):
    t, q = body_offset_of(_stage(tmp_path / "a.usda", body_at=(0.0, 0.0, 0.2)))
    assert np.allclose(t, (0.0, 0.1, 0.2))
    assert np.allclose(np.abs(q), np.abs([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]))


def test_no_offset_when_the_body_is_the_root_at_its_frame_or_ambiguous(tmp_path):
    assert body_offset_of(_stage(tmp_path / "b.usda")) is None
    assert body_offset_of(_stage(tmp_path / "c.usda", body_at=(0.0, 0.0, 0.2), bodies=2)) is None
    assert body_offset_of(_stage(tmp_path / "d.usda", body_at=(0.0, 0.0, 0.2), root_body=True)) is None


def test_variant_selection_never_edits_the_shared_asset_layer(tmp_path):
    # The live scene references the same SdfLayer: an edit there recomposes it mid-build.
    path = _stage(tmp_path / "e.usda", body_at=(0.0, 0.0, 0.2))
    layer = Sdf.Layer.FindOrOpen(path)
    stage = Usd.Stage.Open(layer)
    root = stage.GetDefaultPrim()
    variant_set = root.GetVariantSets().AddVariantSet("Newton")
    for name in ("Enabled", "Disabled"):
        variant_set.AddVariant(name)
    variant_set.SetVariantSelection("Disabled")
    layer.Save()
    assert body_offset_of.__wrapped__(path, (("Newton", "Enabled"), ("PhysX", "Disabled"))) is not None
    assert not layer.dirty
    assert layer.GetPrimAtPath("/Root").variantSelections["Newton"] == "Disabled"


CATALOG = Catalog.load()


def _package(name):
    path = CATALOG.resolve_usd(name)
    if not os.path.isfile(path):
        pytest.skip(f"{name} not fetched (./setup.sh --assets)")
    return path


@pytest.mark.parametrize("family", ["physx", "newton"])
def test_simready_bodies_off_their_root(family):
    variants = tuple(SIMREADY_VARIANTS[family].items())
    t, q = body_offset_of(_package("dishware_mug_a01"), variants)
    assert np.allclose(t, (0.0, 0.0, 0.03704), atol=1e-4) and np.isclose(abs(q[3]), 1.0)
    t, _q = body_offset_of(_package("cleaning_towel_a01"), variants)
    assert np.isclose(t[2], 0.2437, atol=1e-3)
    t, q = body_offset_of(_package("food_egg_chicken_a01"), variants)
    assert np.isclose(abs(q[3]), np.cos(np.pi / 4), atol=1e-3)    # turned 90 deg
    assert body_offset_of(_package("food_produce_banana_a01"), variants) is None


def test_physx_and_newton_variants_put_the_body_alike():
    present = [p for p in CATALOG._packages if os.path.isfile(CATALOG.resolve_usd(p))]
    if not present:
        pytest.skip("SimReady catalogue not fetched (./setup.sh --assets)")
    physx, newton = (tuple(SIMREADY_VARIANTS[f].items()) for f in ("physx", "newton"))
    differ = [p for p in present
              if body_offset_of(CATALOG.resolve_usd(p), physx) != body_offset_of(CATALOG.resolve_usd(p), newton)]
    assert not differ, differ[:10]
