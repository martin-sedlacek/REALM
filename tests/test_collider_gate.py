"""The collider gate file (realm/assets/collider_gate.py): merged per engine, failures listed with causes."""

import pytest

from realm.assets.collider_gate import failing_assets, load_gate, write_gate_entries


def test_gate_file_merges_and_lists_failures(tmp_path):
    path = tmp_path / "gate.json"
    assert load_gate(path) == {} and failing_assets("newton", path) == {}
    write_gate_entries(path, "newton", {"lime": dict(verdict="pass", causes=[], geometry="a")})
    write_gate_entries(path, "newton", {"cup": dict(verdict="fail", causes=["nan"], geometry="b")})
    write_gate_entries(path, "physx", {"cup": dict(verdict="pass", causes=[], geometry="b")})
    gate = load_gate(path)
    assert set(gate["newton"]) == {"lime", "cup"} and gate["physx"]["cup"]["verdict"] == "pass"
    assert failing_assets("newton", path) == {"cup": ["nan"]} and failing_assets("physx", path) == {}


def test_geometry_hash_follows_the_mesh(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from realm.sim.colliders import asset_geometry_hash

    def write(name, z):
        stage = Usd.Stage.CreateNew(str(tmp_path / name))
        mesh = UsdGeom.Mesh.Define(stage, "/m")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, z)])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        stage.Save()
        return str(tmp_path / name)

    a, b, c = write("a.usda", 0), write("b.usda", 0), write("c.usda", 1)
    assert asset_geometry_hash(a) == asset_geometry_hash(b) != asset_geometry_hash(c)


def test_physics_and_scale_changes_invalidate_identical_meshes(tmp_path):
    pytest.importorskip('pxr')
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.sim.colliders import asset_geometry_hash

    path = tmp_path/'body.usda'
    stage = Usd.Stage.CreateNew(str(path))
    body = UsdGeom.Xform.Define(stage,'/body')
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(1.)
    stage.Save()
    original = asset_geometry_hash(str(path))
    mass.GetMassAttr().Set(2.)
    stage.Save()
    changed_mass = asset_geometry_hash(str(path))
    assert original != changed_mass
    body.AddScaleOp().Set((2.,1.,1.))
    stage.Save()
    assert changed_mass != asset_geometry_hash(str(path))
