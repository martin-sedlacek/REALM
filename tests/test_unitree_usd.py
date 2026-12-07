"""CPU structural validation of the official G1 asset and its measured profile."""

from __future__ import annotations

import numpy as np
import pytest

from realm.robots.unitree_g1 import ROBOTS, config, measured
from tooling.robots.inspect_unitree_g1 import measure

pytest.importorskip("pxr")
from pxr import Usd, UsdPhysics  # noqa: E402


def _assert_close(actual, expected, path="profile"):
    # Pose composition differs in the last bit across platforms; everything else must be exact.
    if isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-12), path
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_close(a, e, f"{path}[{i}]")
    else:
        assert actual == expected, path


def test_profile_geometry_matches_the_authoritative_usd():
    _assert_close(measure(), measured())


def test_root_is_fixed_and_all_finger_segments_have_colliders():
    robot = ROBOTS["G1_unitree"]()
    stage = Usd.Stage.Open(robot.usd_path)
    root = stage.GetDefaultPrim()
    joint = stage.GetPrimAtPath(root.GetPath().AppendChild("root_joint"))
    assert joint.IsA(UsdPhysics.FixedJoint)
    assert joint.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not UsdPhysics.Joint(joint).GetBody0Rel().GetTargets()
    assert all(not ref for ref in stage.GetRootLayer().GetExternalReferences())
    for fingers in robot.grasp_fingers.values():
        for finger in fingers:
            for link in finger:
                prim = root.GetChild(link)
                assert any(
                    p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)
                )


def test_legacy_friction_coefficient_is_authored_without_altering_the_asset():
    robot = ROBOTS["G1_unitree"]()
    source = Usd.Stage.Open(robot.usd_path)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().TransferContent(source.GetRootLayer())
    root = stage.GetDefaultPrim()
    robot.configure_articulation(stage, [str(root.GetPath())])
    for side in robot.sides:
        for name in robot.finger_joints[side]:
            prim = stage.GetPrimAtPath(root.GetPath().AppendPath(f"joints/{name}"))
            assert (
                prim.GetAttribute("physxJoint:jointFriction").Get()
                == config()["hand_friction_coefficient"]
            )
            assert (
                not source.GetPrimAtPath(prim.GetPath())
                .GetAttribute("physxJoint:jointFriction")
                .HasAuthoredValue()
            )


def test_camera_mounts_and_joint_names_exist():
    robot = ROBOTS["G1_unitree"]()
    stage = Usd.Stage.Open(robot.usd_path)
    root = stage.GetDefaultPrim()
    names = {p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    assert set(measured()["joints"]) <= names
    for link, _, quat, *_ in robot.camera_specs().values():
        assert root.GetChild(link).IsValid()
        assert np.isclose(np.linalg.norm(quat), 1)
