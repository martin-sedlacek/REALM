"""A-R9 carcass check with pxr: the USD physics parser reports no shape for a collision API on an Xform, and the
cabinet's carcass is that case while its drawers keep box colliders (asset tier: pxr on the host or the container)."""
from __future__ import annotations

import pytest

from tooling.physics import collider_authoring as C

pytest.importorskip("pxr")


def _stage():
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    body = UsdGeom.Xform.Define(stage, "/obj/carcass").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.CollisionAPI.Apply(body)
    UsdPhysics.MeshCollisionAPI.Apply(body).CreateApproximationAttr("convexDecomposition")
    UsdGeom.Mesh.Define(stage, "/obj/carcass/geo").CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    drawer = UsdGeom.Xform.Define(stage, "/obj/drawer").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(drawer)
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, "/obj/drawer/box").GetPrim())
    return stage


def test_the_parser_reports_no_shape_for_a_collision_api_on_an_xform():
    stage = _stage()
    rows, shapes = C.prim_rows(stage), C.parser_shapes(stage)
    assert [r["path"] for r in C.orphan_collision_prims(rows)] == ["/obj/carcass"]
    assert [(s["path"], s["body"]) for s in shapes] == [("/obj/drawer/box", "/obj/drawer")]


def test_the_cabinet_carcass_has_no_parser_shape_and_each_drawer_seven_enabled_boxes():
    from realm.paths import REPO_ROOT

    facts = C.inspect_usd(str(REPO_ROOT / "custom_assets/impact_drawer/usd/cabinet.usd"))
    assert [o["path"] for o in facts["orphans"]] == ["/cabinet/base_link"]
    assert facts["bodies"]["/cabinet/base_link"]["shapes"] == 0
    drawers = {b: v for b, v in facts["bodies"].items() if "drawer_blender_cut" in b}
    assert len(drawers) == 5 and all(v["enabled_shapes"] == 7 for v in drawers.values())
    # the handle bar meshes are render-purpose and collision-disabled: the bar collides through its guide box
    handles = [r for r in facts["rows"] if r["path"].endswith("/Cylinder_02")]
    assert handles and all(r["collision_enabled"] is False and r["purpose"] == "render" for r in handles)


def test_the_rule_moves_a_collision_api_on_an_xform_to_its_gprims_and_the_parser_then_builds_them():
    "A-R10: the build-time rule (both engines' spawns): the carcass pattern resolves, the parser reports its shape."
    from pxr import UsdPhysics

    from realm.sim.mass import collision_api_prims, resolve_collision_api_prims

    stage = _stage()
    root = stage.GetPrimAtPath("/obj")
    assert [p.GetPath().pathString for p, _ in collision_api_prims(root)] == ["/obj/carcass"]
    assert resolve_collision_api_prims(root, "newton") == ["/obj/carcass/geo"]
    geo = stage.GetPrimAtPath("/obj/carcass/geo")
    assert geo.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(geo).GetApproximationAttr().Get() == "convexDecomposition"
    holder = stage.GetPrimAtPath("/obj/carcass")      # moved, as omni.physx applies it: one collider per mesh
    assert not holder.HasAPI(UsdPhysics.CollisionAPI) and not holder.HasAPI(UsdPhysics.MeshCollisionAPI)
    shapes = C.parser_shapes(stage)
    assert sorted((s["path"], s["body"]) for s in shapes) == [("/obj/carcass/geo", "/obj/carcass"),
                                                              ("/obj/drawer/box", "/obj/drawer")]
    assert resolve_collision_api_prims(root, "newton") == []          # idempotent: nothing left to resolve


def test_the_rule_leaves_gprims_that_carry_their_own_collision_api_alone():
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.sim.mass import resolve_collision_api_prims

    stage = _stage()
    UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath("/obj/carcass/geo"))
    before = stage.GetRootLayer().ExportToString()
    assert resolve_collision_api_prims(stage.GetPrimAtPath("/obj"), "newton") == []
    assert stage.GetRootLayer().ExportToString() == before
    # a collision API on an Xform with no gprim under it has nothing to resolve to
    empty = Usd.Stage.CreateInMemory()
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Xform.Define(empty, "/x").GetPrim())
    assert resolve_collision_api_prims(empty.GetPrimAtPath("/x"), "newton") == []


def test_the_cabinet_carcass_is_the_only_twin_file_with_the_pattern():
    "The 88-file scan as a test: a second asset with the pattern shows up here (needs the asset root)."
    from realm.assets.catalog import asset_root
    from pathlib import Path

    if not (Path(asset_root()) / "bimanual").is_dir():
        pytest.skip("asset root not on this host")
    result = C.scan()
    files = result["files"]
    assert all(f["status"] == "ok" for f in files), [f for f in files if f["status"] != "ok"][:3]
    hits = [f["usd"] for f in files if f.get("orphans")]
    assert len(hits) == 1 and hits[0].endswith("custom_assets/impact_drawer/usd/cabinet.usd")


def test_on_physx_the_rule_leaves_the_stage_as_authored():
    "A-R10 / R1.2-after: omni.physx builds the gprims under the holder itself; moving the API changed its pieces."
    from realm.sim.mass import resolve_collision_api_prims

    stage = _stage()
    before = stage.GetRootLayer().ExportToString()
    assert resolve_collision_api_prims(stage.GetPrimAtPath("/obj"), "physx") == []
    assert stage.GetRootLayer().ExportToString() == before


def test_the_declared_material_reaches_the_gprims_under_a_collision_api_holder():
    "PhysX makes the carcass shapes from the mesh under the holder and reads the mesh's binding (mu 0.5 -> 0.4)."
    from pxr import UsdShade

    from realm.sim.materials import bind_material

    stage = _stage()
    n = bind_material(stage.GetPrimAtPath("/obj"), dict(static_friction=0.4, dynamic_friction=0.4, restitution=0.0))
    geo = stage.GetPrimAtPath("/obj/carcass/geo")
    bound, _ = UsdShade.MaterialBindingAPI(geo).ComputeBoundMaterial("physics")
    assert n == 2 and bound and bound.GetPrim().IsValid()
