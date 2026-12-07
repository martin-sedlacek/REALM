"""DROID flange coupler authored on the Nucleus franka.usd, through container pxr; no GPU.

franka.usd mounts the Robotiq straight on the hand; REALM re-mounts it 18.2 mm out (droid.yaml
joint_frame_overrides) and fills that gap with the 1.x adapter (``flange_coupler``, authored by
realm/sim/articulation_usd.py add_flange_coupler). Pins that the cylinder sits on panda_hand between the
flange and the gripper base, adds no body, joint or mass, and copies the asset's collider settings.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from realm.robots.definition import load_definition
from realm.sim.articulation_usd import add_flange_coupler

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

MOUNT = "Robotiq_2F_85_edit/Robotiq_2F_85/base_link/AssemblerFixedJoint"


@pytest.fixture(scope="module")
def stage():
    definition = load_definition("droid")
    path = definition.expanded_usd_path()
    if not os.path.isfile(path):
        pytest.skip(f"Nucleus asset not available: {path}")
    stage = Usd.Stage.CreateInMemory()
    robot = stage.DefinePrim("/Robot")
    robot.GetReferences().AddReference(path)
    robot.GetVariantSets().GetVariantSet("Gripper").SetVariantSelection("Robotiq_2F_85")
    bodies_before = {p.GetPath() for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints_before = sum(p.IsA(UsdPhysics.Joint) for p in Usd.PrimRange(robot))
    bodies = {p.GetName(): p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    coupler = definition.flange_coupler
    cyl = add_flange_coupler(robot, bodies[coupler["link"]], coupler)
    return dict(stage=stage, robot=robot, cyl=cyl, coupler=coupler, bodies=bodies,
                bodies_before=bodies_before, joints_before=joints_before)


def test_coupler_is_a_part_of_the_hand_body(stage):
    robot, cyl = stage["robot"], stage["cyl"]
    assert cyl.GetParent() == stage["bodies"]["panda_hand"]
    assert {p.GetPath() for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)} == stage["bodies_before"]
    assert sum(p.IsA(UsdPhysics.Joint) for p in Usd.PrimRange(robot)) == stage["joints_before"]
    assert cyl.HasAPI(UsdPhysics.CollisionAPI)
    assert not cyl.HasAPI(UsdPhysics.MassAPI), "the hand's authored mass/inertia must stay the arm's"


def test_coupler_spans_flange_to_gripper_base(stage):
    cyl, coupler = stage["cyl"], stage["coupler"]
    hand = stage["bodies"]["panda_hand"]
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"], useExtentsHint=False).ComputeRelativeBound(cyl, hand)
    lo, hi = np.array(box.ComputeAlignedRange().GetMin()), np.array(box.ComputeAlignedRange().GetMax())
    r, h = coupler["radius"], coupler["length"]
    assert np.allclose(lo, [-r, -r, 0.0], atol=1e-6) and np.allclose(hi, [r, r, h], atol=1e-6)
    mount = load_definition("droid").joint_frame_overrides[MOUNT]["pos"][2]
    assert 0.0 < mount - h < 0.001, "the coupler ends at the re-mounted gripper base"


def test_coupler_collider_matches_the_asset_colliders(stage):
    cyl, robot = stage["cyl"], stage["robot"]
    reference = next(p for p in Usd.PrimRange(robot, Usd.TraverseInstanceProxies())
                     if p.HasAPI(UsdPhysics.CollisionAPI) and p != cyl)
    for attr in reference.GetAttributes():
        if attr.GetName().startswith("physxCollision:") and attr.HasAuthoredValue():
            assert cyl.GetAttribute(attr.GetName()).Get() == attr.Get(), attr.GetName()
