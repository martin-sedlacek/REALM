"""R2.7 input (tooling/physics/authored_attributes.py): one rule table decides every authored physics attribute, the
wrapper's strip and an unapplied schema mark it not read; with pxr, a small stage is read as the census reads it
(host). Also the generated page keeps its notes (``keep_notes``)."""
from __future__ import annotations

import pytest

from tooling.physics import authored_attributes as A


def test_every_attribute_kind_has_its_rule():
    assert A.rule_of("physxRigidBody:maxDepenetrationVelocity", False).startswith("in effect on PhysX")
    assert "DEPTH_CAP" in A.rule_of("physxRigidBody:maxDepenetrationVelocity", False)
    assert A.rule_of("physics:mass", False).startswith("overridden: the mass rule")
    assert A.rule_of("physics:mass", True).startswith("in effect where authored: an articulated link keeps its authored mass")
    assert A.rule_of("material:binding:physics", False).startswith("overridden")
    assert A.rule_of("physxCollision:contactOffset", False).startswith("in effect on PhysX")
    assert A.rule_of("physxJoint:maxJointVelocity", True).startswith("in effect unless the task joint")
    assert A.rule_of("physics:gravityMagnitude", False).startswith("a physics scene inside the source")
    assert A.rule_of("custom:thing", False) == "listed, no rule"


def test_wrapper_strip_and_unapplied_schemas_are_not_read():
    body = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"]
    assert not A.stripped("physxRigidBody:maxDepenetrationVelocity", body, wrapper=False, articulated=False)
    assert A.stripped("physxRigidBody:maxDepenetrationVelocity", body, wrapper=True, articulated=False)
    assert not A.stripped("physxRigidBody:maxDepenetrationVelocity", body, wrapper=True, articulated=True)
    assert A.stripped("physxCollision:contactOffset", ["PhysicsCollisionAPI"], wrapper=False, articulated=False)
    # density is a mass or a material property; the wrapper strips only the mass one
    assert not A.stripped("physics:density", ["PhysicsMaterialAPI"], wrapper=True, articulated=False)
    assert A.stripped("physics:density", ["PhysicsMassAPI"], wrapper=True, articulated=False)
    assert not A.stripped("newton:contactGap", [], wrapper=True, articulated=False)


def test_a_small_stage_is_read_with_its_rules(tmp_path):
    pytest.importorskip("pxr")
    usd = tmp_path / "obj.usda"
    usd.write_text("""#usda 1.0
(defaultPrim = "obj")
def Xform "obj" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysxRigidBodyAPI"])
{
    float physics:mass = 0.2
    float physxRigidBody:maxDepenetrationVelocity = 3
    int physxRigidBody:solverPositionIterationCount = 32
    def Cube "c" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        float physxCollision:contactOffset = 0.002
    }
}
""")
    got = A.authored(str(usd), None, wrapper=False, articulated=False)
    assert got["physxRigidBody:maxDepenetrationVelocity"] == dict(values={"3.0": 1}, prims=1, not_read=0,
                                                                   on_material=0)
    assert got["physxCollision:contactOffset"]["not_read"] == 1          # PhysxCollisionAPI not applied
    wrapped = A.authored(str(usd), None, wrapper=True, articulated=False)
    assert wrapped["physxRigidBody:solverPositionIterationCount"]["not_read"] == 1


def test_generated_pages_keep_their_notes(tmp_path):
    page = tmp_path / "p.md"
    page.write_text(A.keep_notes(page, "# T\n\nold table\n"))
    assert page.read_text().endswith(A.NOTES_MARKER + "\n")
    page.write_text(page.read_text() + "hand-written verdict\n")
    page.write_text(A.keep_notes(page, "# T\n\nnew table\n"))
    text = page.read_text()
    assert "new table" in text and "old table" not in text and text.endswith(A.NOTES_MARKER + "\nhand-written verdict\n")
