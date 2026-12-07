"""Embodiment transfers retain the current twin assets and the DROID VB-POSE draw."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from realm.environments.capabilities import UnsupportedCell
from realm.environments.shared_planner import KINDS, build_plan
from realm.environments.twin_transfer import shared_view, table_front
from realm.placement import support_top
from realm.robots.manipulators import ROBOTS
from tests._sweeps import FAMILY_PERTURBATIONS, TYPE_TASKS, cases  # noqa: E402

#: A DROID hand-workspace envelope in its own env frame: the planner keeps a VB-POSE draw inside it.
DROID_WORKSPACE = dict(robot="DROID", frame="source_env", x_min=0.30, x_max=0.70, y_min=-0.28, y_max=0.28)

TASKS = sorted(p for p in Path("realm/config/tasks/REALM_DROID10_TWIN").glob("*/default.yaml")
               if "drawer" not in str(p))


def _twin(name):
    "The TASKS entry of the twin ``name``, or None (the drawers)."
    return next((p for p in TASKS if p.parent.name == name), None)


@pytest.mark.parametrize("kind", ["Default", "VB-POSE"])
@pytest.mark.parametrize("robot_name", ["G1", "G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control"])
@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.parent.name)
@pytest.mark.sweep(*(dict(task=_twin(task), robot_name=robot, kind=kind) for task, robot, kind in (
    ("put_green_block_into_bowl", "G1", "Default"), ("rotate_mug", "G1D", "VB-POSE"), ("pick_spoon", "YAM", "VB-POSE"),
    ("stack_cubes", "YAM_crank_bimanual_aligned_pd_control", "Default"), ("push_switch", "YAM_crank_bimanual_aligned_pd_control", "VB-POSE"),
    ("push_switch", "G1", "Default"))))
def test_transfer_keeps_all_geometry_and_sampled_poses(task, robot_name, kind):
    try:
        source_plan = build_plan(str(task.resolve()), ROBOTS[robot_name](), np.random.default_rng(1234), [7], kind)
    except UnsupportedCell as refusal:
        # Measured, not listed: the G1 head camera looks down at the table and the wall switch is above
        # its frame for every horizontal placement (tests/test_view_rules.py).
        assert "no policy camera shows the main object" in str(refusal)
        assert (task.parent.name, robot_name[:2]) == ("push_switch", "G1")
        return
    assert (task.parent.name, robot_name[:2]) != ("push_switch", "G1")
    plan = shared_view(source_plan, ROBOTS[robot_name]())     # what the shared engine runs
    source = source_plan["env_specs"][0]
    spec = plan["task"]
    scene = spec["scene"]["droid_twin"]
    translated = {o["name"]: o for o in scene["scenery"]}
    translated.update({o["name"]: o["asset"]["object"] for o in spec["objects"]})
    assert len(translated) == len(source["objects"])
    for original in source["objects"]:
        moved = translated[original["name"]]
        for key in original.keys() - {"position"}:
            assert moved[key] == original[key]
        np.testing.assert_allclose(moved["position"], np.asarray(original["position"]) + scene["translation"])
        assert moved["position"][2] == original["position"][2]
    assert plan["episodes"][0]["poses"] == {}  # never sample VB-POSE a second time
    assert plan["episodes"][0]["run_id"] == 7
    assert source["extras"]["run_id"] == 7
    assert spec["scene"]["floor_z"] == 0
    assert plan["placeholders"] == []
    main = next(obj for obj in source["objects"] if obj["role"] == "main")
    if kind == "VB-POSE" and source["task_type"] != "push":
        from realm.environments.spec import ObjectSpec
        from realm.sim.scene_plan import planned_aabb

        low, high = planned_aabb(ObjectSpec(**main))
        workspace = source["extras"]["pose_workspace"]
        assert low[0] >= workspace["x_min"] - 1e-9 and high[0] <= workspace["x_max"] + 1e-9
        assert low[1] >= workspace["y_min"] - 1e-9 and high[1] <= workspace["y_max"] + 1e-9
    if robot_name in ("G1", "G1D"):
        from realm.robots.arm_ik import ArmIK

        robot = ROBOTS[robot_name]()
        for index, side in enumerate(robot.sides):
            ik = ArmIK(robot.model, side)
            q = plan["robot_start"][index * 8:index * 8 + 7]
            assert ik.posture_ok(q, spec["scene"]["table_z_in_torso"])
            assert ik.fk(q)[2, 3] > spec["scene"]["table_z_in_torso"] + 0.23


def test_table_front_respects_round_and_turned_geometry():
    disc = support_top([0.6, 0.1, 0.4], [0.75, 0.75, 0.8], disc=True)
    assert table_front(disc) == pytest.approx(0.225)
    table = support_top([0.8, -0.4, 0.4], [1.4, 0.6, 0.8], yaw=0.8)
    # The nearest AABB corner is outside the torso's strip and must not
    # unnecessarily move the robot back away from the work surface.
    assert table_front(table) > table[0]


def test_robot_placement_is_independent_of_sampled_object_pose():
    robot = ROBOTS["G1D"]()
    transfers = [build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", robot,
                            np.random.default_rng(seed), [0], "VB-POSE")["env_specs"][0]["transfer"]
                 for seed in (0, 1234)]
    assert transfers[0]["translation"] == transfers[1]["translation"]


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.parent.name)
@pytest.mark.parametrize("seed", [0, 1234])
@pytest.mark.sweep(*cases(task=[_twin(t) for t in TYPE_TASKS if _twin(t)], seed=[0]))
def test_droid_workspace_is_planned_and_reproducible(task, seed):
    from realm.environments.planner import build_plan as droid_plan
    from realm.sim.scene_plan import planned_aabb

    workspace = dict(DROID_WORKSPACE)
    first = droid_plan(str(task.resolve()), "VB-POSE", 1, np.random.default_rng(seed), pose_workspace=workspace)
    second = droid_plan(str(task.resolve()), "VB-POSE", 1, np.random.default_rng(seed), pose_workspace=workspace)
    assert first.to_dict() == second.to_dict()
    spec = first.env_specs[0]
    assert spec.extras["pose_workspace"] == workspace
    if spec.task_type != "push":
        low, high = planned_aabb(spec.main_object())
        assert low[0] >= workspace["x_min"] - 1e-9 and high[0] <= workspace["x_max"] + 1e-9
        assert low[1] >= workspace["y_min"] - 1e-9 and high[1] <= workspace["y_max"] + 1e-9


def test_transfer_refuses_drawers_unknown_kinds_and_multi_environment_waves():
    robot = ROBOTS["G1D"]()
    for task in ("open_drawer", "close_drawer"):
        with pytest.raises(NotImplementedError, match="parked"):
            build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", robot, np.random.default_rng(0), [0], "VB-POSE")
    with pytest.raises(ValueError, match="unknown perturbation"):
        build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", robot, np.random.default_rng(0), [0], "unknown")
    with pytest.raises(UnsupportedCell, match="one environment"):
        build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", robot, np.random.default_rng(0), [0, 1], "VB-POSE")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.sweep(*cases(kind=FAMILY_PERTURBATIONS))
def test_all_twin_perturbations_preserve_the_droid_draw_and_runtime_payload(kind):
    from realm.environments.planner import build_plan as droid_plan

    task = "REALM_DROID10_TWIN/pick_spoon/default.yaml"
    rng = np.random.default_rng(1234)
    reference_rng = np.random.default_rng(1234)
    robot = ROBOTS["G1D"]()
    scene_plan = build_plan(task, robot, rng, [7], kind, "hdri:twin__pick_spoon", seed=1234)
    plan = shared_view(scene_plan, robot)
    workspace = scene_plan["env_specs"][0]["extras"].get("pose_workspace")
    source = droid_plan(task, kind, 1, reference_rng, run_ids=[7], robot="DROID", seed=1234,  # the run seed, recorded
                        multi_view=False, control="ee_absolute", pose_workspace=workspace)
    src = source.env_specs[0]
    src.extras.setdefault("background", "hdri:twin__pick_spoon")
    assert scene_plan["env_specs"][0].pop("transfer")["robot"] == "G1D"
    assert scene_plan == source.to_dict()
    assert rng.bit_generator.state == reference_rng.bit_generator.state
    episode = plan["episodes"][0]
    assert episode["prompt"] == src.instruction
    if kind == "V-AUG":
        assert episode["image_aug"] == src.image_aug
    elif kind == "B-HOBJ":
        assert episode["physics"] == src.main_object().physics
    elif kind == "V-LIGHT":
        assert episode["light"] == src.extras["light"]
        assert "light" not in plan["task"]["scene"]["droid_twin"]   # one source: the episode's (P6s2c2)
    elif kind == "V-VIEW":
        cam = next(cam for cam in src.cameras if cam.name == "external_0")
        np.testing.assert_allclose(episode["camera"]["position"],
                                   np.asarray(cam.position)+plan["task"]["scene"]["droid_twin"]["translation"])
        assert episode["camera"]["orientation"] == cam.orientation
    elif kind == "V-BG":
        assert plan["background"] == src.extras["background"] == "room:"+episode["room"]


def test_transferred_view_preserves_stereo_geometry_and_anchor_orientation():
    from scipy.spatial.transform import Rotation
    from realm.sim.head_rig import relocate_camera_rig

    positions = np.array([[.1,.2,.8],[.1,.26,.8]])
    rotations = Rotation.from_euler("xyz", [[.2,.3,.4],[.21,.31,.41]])
    target = [1.,2.,3.]
    rotation = Rotation.from_euler("xyz", [.8,-.3,.9])
    p, q = relocate_camera_rig(positions, rotations.as_quat(), target, rotation.as_quat())
    np.testing.assert_allclose(p[0], target)
    np.testing.assert_allclose(Rotation.from_quat(q[0]).as_matrix(), rotation.as_matrix())
    np.testing.assert_allclose(Rotation.from_quat(q[0]).inv().apply(p[1]-p[0]),
                               rotations[0].inv().apply(positions[1]-positions[0]))
    np.testing.assert_allclose((Rotation.from_quat(q[0]).inv()*Rotation.from_quat(q[1])).as_matrix(),
                               (rotations[0].inv()*rotations[1]).as_matrix())
