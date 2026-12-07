"""The handheld pair's USD (realm/sim/handheld_usd.py) authored from the fake example spec, read back with usd-core:
one Xform-rooted articulation, the bodies where the occupancy model puts them, every joint frame consistent with its
two bodies, the device's masses and shapes, the base / finger filters and the mimic. Needs pxr (usd-core)."""
from __future__ import annotations

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from realm.config.knobs import BimanualKnobs  # noqa: E402
from realm.robots import occupancy  # noqa: E402
from realm.robots.handheld import body  # noqa: E402
from realm.robots.handheld.robot import HandheldRobot  # noqa: E402


@pytest.fixture(scope="module")
def authored(tmp_path_factory):
    from realm.sim.handheld_usd import ROOT, author_pair

    robot = HandheldRobot(knobs=BimanualKnobs())
    path = author_pair(robot, tmp_path_factory.mktemp("usd") / "pair.usda")
    return robot, Usd.Stage.Open(path), ROOT


def _matrix(prim):
    m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
    return m.T   # USD row vectors -> column convention


def _frame(position, quat):
    q = np.array([quat.GetImaginary()[0], quat.GetImaginary()[1], quat.GetImaginary()[2], quat.GetReal()])
    return occupancy.pose_matrix(list(position), q)


def test_one_xform_rooted_articulation_with_every_body(authored):
    robot, stage, root = authored
    top = stage.GetPrimAtPath(root)
    assert stage.GetDefaultPrim() == top and top.HasAPI(UsdPhysics.ArticulationRootAPI)
    assert not top.HasAPI(UsdPhysics.RigidBodyAPI)
    bodies, joints = body.layout(robot.spec)
    rigid = {p.GetName() for p in top.GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert rigid == {b.name for b in bodies}
    children = {str(UsdPhysics.Joint(p).GetBody1Rel().GetTargets()[0]).split("/")[-1]
                for p in Usd.PrimRange(top) if p.IsA(UsdPhysics.Joint)}
    assert rigid - children == {body.ROOT_LINK}        # the one root link fixed_root_spawner fixes to the world
    for side in robot.sides:
        for name in [*robot.arm_joints[side], *robot.finger_joints[side]]:
            assert stage.GetPrimAtPath(f"{root}/joints/{name}").IsValid(), name


def test_bodies_sit_where_the_occupancy_model_puts_them_and_joint_frames_agree(authored):
    robot, stage, root = authored
    poses = occupancy.link_poses(body.occupancy_model(robot.spec), {})
    for name, pose in poses.items():
        np.testing.assert_allclose(_matrix(stage.GetPrimAtPath(f"{root}/{name}")), pose, atol=1e-6)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0 = _matrix(stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0]))
        body1 = _matrix(stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0]))
        in0 = body0 @ _frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        in1 = body1 @ _frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        np.testing.assert_allclose(in0, in1, atol=1e-6, err_msg=prim.GetName())   # at zero joint values


def test_device_masses_shapes_and_gravity_free_virtual_links(authored):
    robot, stage, root = authored
    spec = robot.spec
    for side in robot.sides:
        for name, link in spec.links.items():
            prim = stage.GetPrimAtPath(f"{root}/{side}_{name}")
            assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(link.mass_kg)
            colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
            assert len(colliders) == len(link.collision)
        for name in robot.arm_joints[side]:
            link = stage.GetPrimAtPath(f"{root}/{name}_link")
            assert not [p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI)]
    finger = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"{root}/joints/left_left_finger_joint"))
    assert (finger.GetLowerLimitAttr().Get(), finger.GetUpperLimitAttr().Get()) == pytest.approx((0.0, 0.045))
    yaw = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root}/joints/left_hand_yaw"))
    assert yaw.GetAxisAttr().Get() == "Z" and not yaw.GetLowerLimitAttr().HasAuthoredValue()


def test_the_base_does_not_touch_its_fingers_and_the_jaws_are_mimicked(authored):
    robot, stage, root = authored
    for side in robot.sides:
        base = stage.GetPrimAtPath(f"{root}/{side}_base_link")
        targets = {str(t).split("/")[-1] for t in UsdPhysics.FilteredPairsAPI(base).GetFilteredPairsRel().GetTargets()}
        assert targets == {f"{side}_left_finger", f"{side}_right_finger"}
        follower = stage.GetPrimAtPath(f"{root}/joints/{side}_right_finger_joint")
        assert "PhysxMimicJointAPI:rotX" in follower.GetMetadata("apiSchemas").GetAddedOrExplicitItems()
        assert follower.GetAttribute("physxMimicJoint:rotX:gearing").Get() == pytest.approx(-1.0)


def test_a_missing_mesh_names_the_variable(tmp_path, monkeypatch):
    import dataclasses

    from realm.robots.handheld.spec import MESH_ROOT_VARIABLE, Shape
    from realm.sim.handheld_usd import author_pair

    robot = HandheldRobot(knobs=BimanualKnobs())
    spec = robot.spec
    link = dataclasses.replace(spec.links["base_link"], visual=(Shape("mesh", mesh="base.usd", size=(0.1, 0.1, 0.1)),),
                               visual_fallback=None)
    robot.__dict__["spec"] = dataclasses.replace(spec, mesh_root="${REALM_HANDHELD_MESH_ROOT}/fake",
                                                 links={**spec.links, "base_link": link})
    monkeypatch.setenv(MESH_ROOT_VARIABLE, str(tmp_path))
    with pytest.raises(FileNotFoundError, match=MESH_ROOT_VARIABLE):
        author_pair(robot, tmp_path / "pair.usda")


def test_each_hand_takes_its_own_model_and_vendor_stl_meshes(tmp_path, monkeypatch):
    "Per-side links (XTac's two CAD models) and an STL visual under the device's own mesh variable, read inline."
    import struct

    from realm.robots.handheld.spec import Shape
    from realm.sim.handheld_usd import author_pair
    from tests.test_handheld_device_shapes import _parse, _robot, xtac_like

    root = tmp_path / "description"
    (root / "meshes").mkdir(parents=True)
    triangle = [0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.02, 0.0]
    (root / "meshes/left_shell.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 1) + struct.pack("<12fH", 0, 0, 1,
                                                                                                  *triangle, 0))
    monkeypatch.setenv("REALM_XTAC_DESCRIPTION", str(root))
    data = xtac_like()
    data["sides"]["left"]["links"]["base_link"]["visual"] = [dict(kind="mesh", mesh="meshes/left_shell.stl",
                                                                  size=[0.01, 0.02, 0.001])]
    robot = _robot(_parse(data))
    stage = Usd.Stage.Open(author_pair(robot, tmp_path / "pair.usda"))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Hands/left_base_link/visual_0"))
    assert mesh and len(mesh.GetPointsAttr().Get()) == 3 and list(mesh.GetFaceVertexIndicesAttr().Get()) == [0, 1, 2]
    assert not stage.GetPrimAtPath("/Hands/right_base_link/visual_0").IsValid()    # the right hand has no visual
    left = stage.GetPrimAtPath("/Hands/left_base_link/collision_0")
    right = stage.GetPrimAtPath("/Hands/right_base_link/collision_0")
    scale = lambda prim: tuple(UsdGeom.Xformable(prim).GetOrderedXformOps()[-1].Get())   # noqa: E731
    assert scale(left)[0] == pytest.approx(0.08) and scale(right)[0] == pytest.approx(0.10)
    assert isinstance(Shape, type)
