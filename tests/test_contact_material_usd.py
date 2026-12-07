"""CPU OpenUSD: ``realm.sim.materials.bind_material`` binds a spawn's REALM-declared material (an object's class,
``realm.assets.contact_material``, or a support's declared one) on every collider (``physics`` purpose,
``strongerThanDescendants``) over whatever the asset binds, in the runtime stage only: the referenced asset file
stays byte-identical. The authored attributes are what a shape spawner's ``RigidBodyMaterialCfg`` authors (A48
item 1, D10), and the same attributes on every engine (material-unify).
"""

from __future__ import annotations

import hashlib

import pytest

pytest.importorskip("pxr")
from pxr import Usd, UsdShade  # noqa: E402

from realm.assets.contact_material import material  # noqa: E402
from realm.sim.materials import (CONTACT_MATERIAL, DEFAULT_MATERIAL, bind_default_material, bind_material,  # noqa: E402
                                 usd_material_attributes)
from tooling.physics.delivery_compare import declared_materials  # noqa: E402

SURFACE = """#usda 1.0
(
    defaultPrim = "Surface"
)

def Xform "Surface"
{
    def Cube "top" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {
        rel material:binding:physics = </Surface/Looks/Wood> (
            bindMaterialAs = "strongerThanDescendants"
        )
    }

    def Cube "leg" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
    }

    def Cube "off" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        bool physics:collisionEnabled = 0
    }

    def Cube "visual"
    {
    }

    def Scope "Looks"
    {
        def Material "Wood" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {
            float physics:staticFriction = 0.5
            float physics:dynamicFriction = 0.5
        }
    }
}
"""


def test_material_attributes_are_the_shape_spawners():
    "A bound material authors what a RigidBodyMaterialCfg does: one coefficient, restitution 0, combine max."
    values, _ = declared_materials()["TABLE_MATERIAL_PAD_COMBINE"]
    assert usd_material_attributes(values) == {
        "physics:staticFriction": 0.7, "physics:dynamicFriction": 0.7, "physics:restitution": 0.0,
        "physxMaterial:frictionCombineMode": "max", "physxMaterial:restitutionCombineMode": "max"}
    assert usd_material_attributes(material("steel")) == {
        "physics:staticFriction": 0.4, "physics:dynamicFriction": 0.4, "physics:restitution": 0.0,
        "physxMaterial:frictionCombineMode": "max", "physxMaterial:restitutionCombineMode": "max"}
    # Isaac Lab's cfg defaults where a caller passes only frictions
    assert usd_material_attributes(dict(static_friction=1.0, dynamic_friction=0.8))[
        "physxMaterial:frictionCombineMode"] == "average"


def test_every_enabled_collider_steps_with_the_bound_material(tmp_path):
    asset = tmp_path / "surface.usda"
    asset.write_text(SURFACE)
    before = hashlib.sha256(asset.read_bytes()).hexdigest()
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/World/BimanTable")
    prim.GetReferences().AddReference(str(asset))
    values, _ = declared_materials()["TABLE_MATERIAL_PAD_COMBINE"]

    assert bind_material(prim, values) == 2     # top (over its own Wood) and leg; not the disabled cube
    material_path = prim.GetPath().AppendChild(CONTACT_MATERIAL)
    for name in ("top", "leg"):
        bound, _ = UsdShade.MaterialBindingAPI(prim.GetChild(name)).ComputeBoundMaterial("physics")
        assert bound.GetPath() == material_path, name
    for name in ("off", "visual"):
        assert not prim.GetChild(name).HasRelationship("material:binding:physics"), name
    mat = stage.GetPrimAtPath(material_path)
    for name, value in usd_material_attributes(values).items():   # authored as float32: approx for the numbers
        got = mat.GetAttribute(name).Get()
        assert (got == value) if isinstance(value, str) else (got == pytest.approx(value)), name
    # authored in the list op (usd-core without the PhysX schema plug-in drops unknown names from GetAppliedSchemas)
    assert "PhysxMaterialAPI" in mat.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
    assert hashlib.sha256(asset.read_bytes()).hexdigest() == before
    assert stage.GetRootLayer().anonymous             # nothing written to a file


ROBOT = """#usda 1.0
(
    defaultPrim = "Robot"
)

def Xform "Robot"
{
    def Cube "link" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
    }

    def Xform "holder" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        def Mesh "mesh"
        {
        }
    }

    def Cube "pad" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {
        rel material:binding:physics = </Robot/Looks/PadMaterial>
    }

    def Cube "off" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {
        bool physics:collisionEnabled = 0
    }

    def Cube "painted" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {
        rel material:binding = </Robot/Looks/Paint>
    }

    def Scope "Looks"
    {
        def Material "Paint"
        {
        }

        def Material "PadMaterial" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {
            float physics:staticFriction = 2.0
            float physics:dynamicFriction = 2.0
        }
    }
}
"""


def test_the_default_material_binds_only_where_none_is_declared(tmp_path):
    """A robot's unbound colliders (shapes, a collection's holder, a disabled one the engines still list) get the
    default; a declared pad keeps its own."""
    from realm.assets.contact_material import default_material

    asset = tmp_path / "robot.usda"
    asset.write_text(ROBOT)
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/World/Robot")
    prim.GetReferences().AddReference(str(asset))
    # link, holder, its mesh, the disabled cube and the painted cube (a render binding is no physics material); not
    # the pad
    assert bind_default_material(prim) == 5
    default = prim.GetPath().AppendChild(DEFAULT_MATERIAL)
    for name in ("link", "holder", "holder/mesh", "off", "painted"):
        part = prim.GetStage().GetPrimAtPath(prim.GetPath().AppendPath(name))
        assert UsdShade.MaterialBindingAPI(part).GetDirectBinding("physics").GetMaterialPath() == default, name
    pad, _ = UsdShade.MaterialBindingAPI(prim.GetChild("pad")).ComputeBoundMaterial("physics")
    assert pad.GetPath().name == "PadMaterial"
    mat = stage.GetPrimAtPath(default)
    for name, value in usd_material_attributes(default_material()).items():
        got = mat.GetAttribute(name).Get()
        assert (got == value) if isinstance(value, str) else (got == pytest.approx(value)), name
    assert bind_default_material(prim) == 0                 # idempotent
