"""Newton spawn-time authoring of task-object joint limits (pxr; skipped without it)."""
from __future__ import annotations

import pytest

pxr = pytest.importorskip("pxr")


def _stage():
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/obj").GetPrim()
    for name in ("base", "rocker", "nested"):
        body = UsdGeom.Xform.Define(stage, f"/obj/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        cube = UsdGeom.Cube.Define(stage, f"/obj/{name}/collider").GetPrim()
        UsdPhysics.CollisionAPI.Apply(cube)
    limited = UsdPhysics.RevoluteJoint.Define(stage, "/obj/rocker_joint")
    limited.CreateLowerLimitAttr(-14.3)
    limited.CreateUpperLimitAttr(14.3)
    free = UsdPhysics.RevoluteJoint.Define(stage, "/obj/free_joint")   # no limits authored
    assert free
    locked = UsdPhysics.PrismaticJoint.Define(stage, "/obj/locked_joint")
    locked.CreateLowerLimitAttr(0.0)
    locked.CreateUpperLimitAttr(0.0)
    return stage, root


def test_limit_solref_on_limited_joints_only(monkeypatch):
    from realm.sim.articulation_usd import newton_limit_solref
    from realm.sim.newton.cfg import NEWTON_LIMIT_SOLIMP, NEWTON_LIMIT_SOLREF

    monkeypatch.delenv("REALM_NEWTON_LIMIT_SOLREF", raising=False)
    stage, root = _stage()
    assert newton_limit_solref(root) == ["rocker_joint"]
    prim = stage.GetPrimAtPath("/obj/rocker_joint")
    assert list(prim.GetAttribute("mjc:solreflimit").Get()) == list(NEWTON_LIMIT_SOLREF)
    assert list(prim.GetAttribute("mjc:solimplimit").Get()) == pytest.approx(list(NEWTON_LIMIT_SOLIMP))
    assert str(prim.GetAttribute("mjc:solreflimit").GetTypeName()) == "double[]"
    assert not stage.GetPrimAtPath("/obj/free_joint").HasAttribute("mjc:solreflimit")
    assert not stage.GetPrimAtPath("/obj/locked_joint").HasAttribute("mjc:solreflimit")


def test_limit_solref_knob(monkeypatch):
    from realm.sim.articulation_usd import newton_limit_solref

    stage, root = _stage()
    monkeypatch.setenv("REALM_NEWTON_LIMIT_SOLREF", "off")
    assert newton_limit_solref(root) == []
    monkeypatch.setenv("REALM_NEWTON_LIMIT_SOLREF", "0.01")
    newton_limit_solref(root)
    assert list(stage.GetPrimAtPath("/obj/rocker_joint").GetAttribute("mjc:solreflimit").Get()) == [0.01, 1.0]
