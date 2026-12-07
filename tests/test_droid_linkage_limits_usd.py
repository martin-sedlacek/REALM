"""DROID Robotiq linkage limits authored on franka.usd (Nucleus), through container pxr; no GPU.

franka.usd leaves the Robotiq's inner finger / knuckle joints at +-180 deg; gripper_linkage_limits
(realm/sim/articulation_usd.py author_joint_limits) give them the finger joint's range at spawn. Pins that the
named joints exist and were unlimited, that the limits land in degrees on exactly those joints, and that the
finger joint itself keeps the asset's 0..47 deg.
"""

from __future__ import annotations

import math
import os

import pytest

from realm.robots.definition import load_definition
from realm.sim.articulation_usd import author_joint_limits

pytest.importorskip("pxr")
from pxr import Usd, UsdPhysics  # noqa: E402


@pytest.fixture(scope="module")
def robot():
    definition = load_definition("droid")
    path = definition.expanded_usd_path()
    if not os.path.isfile(path):
        pytest.skip(f"Nucleus asset not available: {path}")
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/Robot")
    prim.GetReferences().AddReference(path)
    prim.GetVariantSets().GetVariantSet("Gripper").SetVariantSelection("Robotiq_2F_85")
    return definition, prim, stage   # the stage must outlive the prim


def _limits(prim):
    return {p.GetName(): (UsdPhysics.RevoluteJoint(p).GetLowerLimitAttr().Get(),
                          UsdPhysics.RevoluteJoint(p).GetUpperLimitAttr().Get())
            for p in Usd.PrimRange(prim) if p.IsA(UsdPhysics.RevoluteJoint)}


def test_linkage_joints_are_unlimited_in_the_asset_and_limited_after(robot):
    definition, prim, _ = robot
    before = _limits(prim)
    for name in definition.gripper_linkage_limits:
        assert before[name] == (-180.0, 180.0), name
    author_joint_limits(prim, definition.gripper_linkage_limits, definition.usd_path)
    after = _limits(prim)
    for name, (lower, upper) in definition.gripper_linkage_limits.items():
        assert after[name] == pytest.approx((math.degrees(lower), math.degrees(upper)), abs=1e-4), name
    for name in set(after) - set(definition.gripper_linkage_limits):
        assert after[name] == before[name], name
    assert after[definition.gripper_joint] == pytest.approx((0.0, 47.0))


def test_a_missing_joint_is_refused(robot):
    _, prim, _ = robot
    with pytest.raises(ValueError, match="no revolute joint"):
        author_joint_limits(prim, {"no_such_joint": (0.0, 1.0)})

