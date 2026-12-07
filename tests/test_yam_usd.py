"""YAM asset provenance, joint limits and measured planning geometry; no GPU."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from realm.robots.yam import ASSETS, ROBOTS, config
from tooling.robots.inspect_yam import hand_positions, snapshot_inputs

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

SOURCE_HASHES = {
    "yam": "1e189852c53716869045165d3037173565bc9309ae710926c4ebe46b04c75bec",
    "yam_bimanual": "4f605eb13ece13cb89bf181700d164d4fcdef0cb7305cc0237a8d17257e936cf",
    "yam_crank": "ba0a8fa2567545e138c0263b56ae86a3245c934cd4b99f342733b3251a5539e3",
    "yam_crank_bimanual": "eee5e0093dd058491f1122755209d7d86f489009c256e6405617699853c843cd",
}


@pytest.mark.parametrize("model,digest", SOURCE_HASHES.items())
def test_source_usds_are_unchanged_and_self_contained(model, digest):
    path = ASSETS / f"{model}.usd"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    stage = Usd.Stage.Open(str(path))
    assert not stage.GetRootLayer().GetExternalReferences()
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert stage.GetDefaultPrim().HasAPI(UsdPhysics.ArticulationRootAPI)


@pytest.mark.parametrize("key", ROBOTS)
def test_finger_targets_obey_authored_limits(key):
    robot = ROBOTS[key]()
    stage = Usd.Stage.Open(robot.usd_path)
    joints = {
        p.GetName(): (UsdPhysics.RevoluteJoint(p), np.pi / 180) if p.IsA(UsdPhysics.RevoluteJoint)
        else (UsdPhysics.PrismaticJoint(p), 1.0)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.PrismaticJoint) or p.IsA(UsdPhysics.RevoluteJoint)
    }
    for opening in (0.0, 0.5, 1.0):
        action = robot.start_canonical()
        action[list(robot.gripper_indices)] = opening
        targets = robot.canonical_to_joint_targets(action)
        for side in robot.sides:
            for name in robot.finger_joints[side]:
                joint, unit = joints[name]
                assert joint.GetLowerLimitAttr().Get() * unit - 1e-6 <= targets[name]
                assert targets[name] <= joint.GetUpperLimitAttr().Get() * unit + 1e-6


@pytest.mark.parametrize("model", config()["variants"])
def test_planned_hands_are_measured_from_the_usd(model):
    snapshot = json.loads((ASSETS / "planning.json").read_text())[model]
    path, positions, links = snapshot_inputs(model)
    assert snapshot["sha256"] == hashlib.sha256(open(path, "rb").read()).hexdigest()
    np.testing.assert_allclose(
        hand_positions(path, positions, links), snapshot["hands"], atol=1e-9
    )


def test_bimanual_filters_within_each_arm_and_keeps_cross_arm_contacts():
    robot = ROBOTS["YAM_crank_bimanual_aligned_pd_control"]()
    source = Usd.Stage.Open(robot.usd_path)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().TransferContent(source.GetRootLayer())
    root = stage.GetDefaultPrim().GetPath()
    robot.configure_articulation(stage, [str(root)])
    prim = stage.GetPrimAtPath(root.AppendChild("left_link_1"))
    targets = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
    assert root.AppendChild("left_link_6") in targets
    assert all(p.name.startswith("left_") for p in targets)
