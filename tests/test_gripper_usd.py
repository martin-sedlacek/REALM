"""Gripper modules and embodiment layers: provenance, bodies, hinges, colliders and mounts; no GPU."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from realm.assets.usd_kinematics import link_poses
from realm.robots.grippers import FINGERS, GRIPPERS, MODULES, config

pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

REPO = Path(__file__).parents[1]
LAYERS = [(arm, name) for arm in config()["embodiments"] for name in GRIPPERS]


def pose(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


@pytest.mark.parametrize("name", GRIPPERS)
def test_module_matches_its_measurements(name):
    gripper, path = GRIPPERS[name], MODULES / f"{name}.usd"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == gripper.measured["sha256"]
    stage = Usd.Stage.Open(str(path))
    assert not stage.GetRootLayer().GetExternalReferences()
    assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
    for link in ("base", *FINGERS):
        prim = stage.GetPrimAtPath(f"/{name}/{link}")
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(gripper.measured["mass"][link], abs=1e-5)
        assert min(UsdPhysics.MassAPI(prim).GetDiagonalInertiaAttr().Get()) > 0
        colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        assert colliders and UsdGeom.Imageable(colliders[0]).ComputeVisibility() == "invisible"
        for collider in colliders:  # every material lives inside its link, so it survives the reference
            material = UsdShade.MaterialBindingAPI(collider).GetDirectBinding("physics").GetMaterialPath()
            assert material.HasPrefix(prim.GetPath())
            if collider.IsA(UsdGeom.Mesh):
                assert len(UsdGeom.Mesh(collider).GetPointsAttr().Get()) <= 64
        for mesh in Usd.PrimRange(prim.GetChild("visuals")):
            if mesh.IsA(UsdGeom.Mesh):
                assert UsdShade.MaterialBindingAPI(mesh).GetDirectBinding().GetMaterialPath().HasPrefix(prim.GetPath())
    grips = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
             and UsdShade.MaterialBindingAPI(p).GetDirectBinding("physics").GetMaterialPath().name == "Grip"]
    assert grips and all(p.GetPath().HasPrefix(f"/{name}/left_finger") or p.GetPath().HasPrefix(f"/{name}/right_finger")
                         for p in grips)
    for finger, sign in zip(FINGERS, (1, -1)):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/{name}/joints/{finger}_joint"))
        limits = sorted(sign * np.radians([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]))
        np.testing.assert_allclose(limits, gripper.parameters["limits"], atol=1e-6)
        np.testing.assert_allclose(joint.GetLocalPos0Attr().Get(), gripper.measured["hinges"][finger], atol=1e-6)
        drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular")
        assert drive.GetMaxForceAttr().Get() == pytest.approx(0.5 * gripper.parameters["servo"]["effort"])


@pytest.mark.parametrize("name", GRIPPERS)
def test_opening_moves_the_jaws_apart(name):
    gripper, path = GRIPPERS[name], MODULES / f"{name}.usd"
    tcp = np.asarray(gripper.measured["tcp"])
    spread = []
    for opening in (gripper.parameters["closed"], gripper.parameters["open"]):
        poses = link_poses(path, dict(zip((f"{finger}_joint" for finger in FINGERS), (opening, -opening))))
        # the grasp point, carried once by each jaw
        left, right = (poses[finger] @ np.append(tcp - gripper.measured["hinges"][finger], 1.0) for finger in FINGERS)
        spread.append(left[1] - right[1])
    assert spread[1] - spread[0] > 0.04  # metres at the grasp point between shut and open


@pytest.mark.parametrize("arm,name", LAYERS)
def test_layer_swaps_the_gripper_on_the_arm(arm, name):
    gripper, embodiment = GRIPPERS[name], config()["embodiments"][arm]
    mount = config()["mounts"][embodiment["mount"]]
    path = Path(gripper.usd_path(REPO / embodiment["arm"]))
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    bodies = {p.GetName(): p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = [p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)]
    for joint in joints:
        api = UsdPhysics.Joint(joint)
        for target in [*api.GetBody0Rel().GetTargets(), *api.GetBody1Rel().GetTargets()]:
            assert stage.GetPrimAtPath(target).IsActive(), (joint.GetPath(), target)
    zero = link_poses(path, {})
    for prefix in embodiment["prefixes"]:
        side = prefix.rstrip("_")
        for removed in mount["remove_links"]:
            assert (removed.format(side=side) if "{side}" in removed else prefix + removed) not in bodies
        flange = mount["link"].format(side=side) if "{side}" in mount["link"] else prefix + mount["link"]
        expected = pose(bodies[flange]) @ gripper.mount(embodiment["mount"])
        np.testing.assert_allclose(pose(bodies[f"{prefix}grip_base"]), expected, atol=1e-5)
        mass = 0.0
        for link in gripper.links(prefix):
            # authored body poses agree with the joint frames at the zero configuration
            relative = np.linalg.inv(zero[flange]) @ zero[link]
            np.testing.assert_allclose(np.linalg.inv(pose(bodies[flange])) @ pose(bodies[link]), relative, atol=1e-5)
            mass += UsdPhysics.MassAPI(bodies[link]).GetMassAttr().Get()
            assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(bodies[link]))
        built = (gripper.measured.get("flanges") or {}).get(embodiment["mount"], gripper.measured)  # an arm's own flange
        assert mass == pytest.approx(built["mass"]["total"], abs=1e-4)
        names = {p.GetName() for p in joints}
        assert {*gripper.joints(prefix), f"{prefix}grip_mount_joint"} <= names
        if mount.get("eef"):
            eef = mount["eef"].format(side=side) if "{side}" in mount["eef"] else prefix + mount["eef"]
            np.testing.assert_allclose((np.linalg.inv(expected) @ pose(bodies[eef]))[:3, 3], gripper.measured["tcp"], atol=1e-5)
    stock = Usd.Stage.Open(str(REPO / embodiment["arm"]))
    kept = {p.GetName() for p in Usd.PrimRange(stock.GetDefaultPrim()) if p.HasAPI(UsdPhysics.RigidBodyAPI)} & set(bodies)
    for link in sorted(kept - {m for m in bodies if "eef" in m}):
        np.testing.assert_allclose(pose(bodies[link]), pose(stock.GetPrimAtPath(bodies[link].GetPath())), atol=1e-9)


@pytest.mark.parametrize("arm", config()["embodiments"])
def test_specialist_carries_the_sticker_set_of_its_hand(arm):
    "AprilTags 2000-2002 on a left-hand gripper, 2003-2005 on a right-hand or single one."
    embodiment = config()["embodiments"][arm]
    stage = Usd.Stage.Open(GRIPPERS["specialist"].usd_path(REPO / embodiment["arm"]))
    root = stage.GetDefaultPrim().GetPath()
    for prefix in embodiment["prefixes"]:
        shown = "left" if prefix == "left_" else "right"
        for link in GRIPPERS["specialist"].links(prefix):
            for hand in ("left", "right"):
                group = stage.GetPrimAtPath(f"{root}/{link}/visuals/tags_{hand}")
                assert group and group.IsActive() == (hand == shown), (link, hand)
            sticker = UsdGeom.Mesh(stage.GetPrimAtPath(f"{root}/{link}/visuals/tags_{shown}/sticker_white"))
            extent = np.ptp(np.asarray(sticker.GetPointsAttr().Get()), axis=0)
            np.testing.assert_allclose(sorted(extent)[1:], [0.020, 0.020], atol=1e-6)  # a 20 mm sticker
    assert not Usd.Stage.Open(str(MODULES / "yubi.usd")).GetPrimAtPath("/yubi/base/visuals/tags_left")


@pytest.mark.parametrize("name", GRIPPERS)
def test_flange_modules_match_their_build(name):
    "A module built with an arm's own flange (grippers.yaml <gripper>.flanges) is the file measured.json pins."
    gripper = GRIPPERS[name]
    for mount, built in (gripper.measured.get("flanges") or {}).items():
        path = MODULES / f"{name}_{mount}.usd"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == built["sha256"]
        stage = Usd.Stage.Open(str(path))
        for link in ("base", *FINGERS):
            prim = stage.GetPrimAtPath(f"/{name}_{mount}/{link}")
            assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(built["mass"][link], abs=1e-5)
        # the fingers are the stock ones; only the base changed
        for finger in FINGERS:
            assert built["mass"][finger] == pytest.approx(gripper.measured["mass"][finger], abs=1e-5)
