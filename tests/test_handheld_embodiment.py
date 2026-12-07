"""The handheld pair as a shared robot (realm/robots/handheld/robot.py, drive.py) with the fake example spec standing
in for a device: the plugin contract, the canonical layout, planning (start, keep-out points, occupancy, twin plans
on every perturbation), the registration rule, the DROID cut's exclusion and the pose drive inside the shared env
on the simulator stand-ins (tests/fakes/task_env.py). Host only."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.robots import manipulators, occupancy
from realm.robots.handheld import robot as handheld
from realm.robots.handheld.frames import joints_tcp
from realm.robots.handheld.spec import EXAMPLE_DEVICE, SPEC_DIR, list_devices
from realm.robots.joints import JointLayout

ROOT = Path(__file__).resolve().parents[1]
KEY = "UMI_example_FAKE"
TWIN = "REALM_DROID10_TWIN/pick_spoon/default.yaml"


def _robot():
    return handheld.HandheldRobot(knobs=BimanualKnobs())


@pytest.fixture
def registered(monkeypatch):
    "The fake example registered as a shared profile for one test (the tree never registers it)."
    monkeypatch.setitem(manipulators.ROBOTS, KEY, lambda knobs=None: handheld.HandheldRobot(knobs=knobs))
    return KEY


def test_the_plugin_provides_the_shared_contract():
    from realm.robots.manipulator import REQUIRED_MEMBERS, REQUIRED_METHODS, SharedSuiteRobot

    robot = _robot()
    for name in REQUIRED_MEMBERS:
        assert getattr(robot, name) is not None, name
    for name in REQUIRED_METHODS:
        assert getattr(type(robot), name) is not getattr(SharedSuiteRobot, name), name
    assert robot.family == "handheld" and robot.key == KEY and robot.sides == ("left", "right")
    assert robot.action_dim == 14 and robot.gripper_indices == (6, 13)
    assert len(robot.start_canonical()) == robot.action_dim
    assert len(robot.canonical_joint_names()) == len(set(robot.canonical_joint_names())) == 16
    assert set(robot.camera_specs()) == {"left_wrist", "right_wrist", "head_left"}
    assert robot.physics_hz % robot.control_hz == 0
    json.dumps(robot.provenance)   # recorded in every plan


def test_knobs_are_passed_in_and_default_to_the_environment(monkeypatch):
    for name in [n for n in __import__("os").environ if n.startswith("BIMAN_")]:
        monkeypatch.delenv(name)
    assert _robot().knobs == BimanualKnobs()
    knobs = BimanualKnobs(cam_crop=True)
    assert handheld.HandheldRobot(knobs=knobs).knobs is knobs


def test_the_canonical_vector_is_the_start_pose_and_round_trips_through_the_layout():
    robot = _robot()
    start = robot.start_canonical()
    for k, side in enumerate(robot.sides):
        np.testing.assert_allclose(joints_tcp(start[k * 7:k * 7 + 6]), robot.start_pose(side), atol=1e-12)
        assert start[k * 7 + 6] == pytest.approx(robot.jaw.fraction(robot.spec.embodiment.start_opening_m))
    targets = robot.canonical_to_joint_targets(start)
    np.testing.assert_allclose(robot.joint_state_to_canonical(targets), start, atol=1e-6)
    names = list(targets)[::-1]                           # any simulator order
    layout = JointLayout(robot, names)
    np.testing.assert_allclose(layout.state(np.array([[targets[n] for n in names]]))[0], start, atol=1e-6)


def test_planning_members_follow_the_spec():
    robot = _robot()
    spec = robot.spec
    np.testing.assert_allclose(robot.torso_in_base()[:3, 3], spec.embodiment.torso_position)
    assert robot.table_z_in_torso() == pytest.approx(spec.embodiment.table_height_m - spec.embodiment.torso_position[2])
    points = np.asarray(robot.planning_hand_positions())
    assert points.shape == (6, 3)
    np.testing.assert_allclose(points[2], spec.embodiment.start["left"].position)   # each hand's TCP is a point
    np.testing.assert_allclose(points[5], spec.embodiment.start["right"].position)


def test_the_occupancy_model_puts_each_device_link_where_the_start_pose_says():
    "The planner's boxes (from the spec) and the chain agree: base_link = torso * start TCP * TCP^-1 at reset."
    from realm.environments import view_setup

    robot = _robot()
    poses, model = view_setup.shared_link_poses(robot)
    torso = robot.torso_in_base()
    for side in robot.sides:
        expected = torso @ robot.start_pose(side) @ np.linalg.inv(robot.spec.tcp.matrix())
        np.testing.assert_allclose(poses[f"{side}_base_link"], expected, atol=1e-9)
    boxes = occupancy.boxes(model, poses)
    assert {b["name"] for b in boxes} == {f"{s}_{n}" for s in robot.sides for n in robot.spec.links}
    for box in boxes:
        assert (box["lower"] < box["upper"]).all() and len(box["cells"])


@pytest.mark.parametrize("kind", ["Default", "VB-POSE", "V-VIEW", "V-LIGHT", "S-PROP"])
def test_twin_plans_build_reproducibly_with_the_pair(kind):
    from realm.environments.shared_planner import KINDS, build_plan

    assert kind in KINDS
    robot = _robot()
    first = build_plan(TWIN, robot, np.random.default_rng(5), [0], kind, "studio")
    again = build_plan(TWIN, _robot(), np.random.default_rng(5), [0], kind, "studio")
    assert json.dumps(first, sort_keys=True, default=str) == json.dumps(again, sort_keys=True, default=str)
    transfer = first["env_specs"][0]["transfer"]
    assert transfer["robot"] == KEY and transfer["provenance"] == robot.provenance


def test_every_twin_plans_with_the_pair_or_is_parked():
    from realm.environments.shared_planner import build_plan

    robot = _robot()
    built = 0
    for path in sorted((ROOT / "realm/config/tasks/REALM_DROID10_TWIN").glob("*/default.yaml")):
        try:
            build_plan(str(path), robot, np.random.default_rng(0), [0], "Default", "studio")
            built += 1
        except NotImplementedError as error:      # the parked drawer tasks
            assert "drawer" in str(error)
    assert built == 8


def test_profiles_register_each_device_spec_and_never_the_example(tmp_path):
    assert not [k for k in manipulators.ROBOTS if "FAKE" in k]
    assert set(handheld.ROBOTS) == {handheld.load_spec(d).profile for d in list_devices()}
    device = tmp_path / "xtac_umi_g1"
    shutil.copytree(SPEC_DIR / EXAMPLE_DEVICE, device)
    text = (device / "spec.yaml").read_text()
    text = re.sub(r"^device: .*$", "device: xtac_umi_g1", text, flags=re.M)
    text = re.sub(r"^profile: .*$", "profile: UMI_xtac_g1", text, flags=re.M)
    (device / "spec.yaml").write_text(re.sub(r"^example: true$", "example: false", text, flags=re.M))
    shutil.copytree(SPEC_DIR / EXAMPLE_DEVICE, tmp_path / EXAMPLE_DEVICE)
    profiles = handheld.profiles(tmp_path)
    assert list(profiles) == ["UMI_xtac_g1"]
    robot = handheld.HandheldRobot(knobs=BimanualKnobs(), device="xtac_umi_g1", spec_root=tmp_path)
    assert robot.key == "UMI_xtac_g1" and robot.model == "handheld_xtac_umi_g1"


def test_the_droid_cut_leaves_the_handheld_pairs_out():
    "Their data by rule; their modules are reached only through the shared engine's profiles (the closure stops)."
    from tooling.release import cut_droid

    rules = [re.compile(pattern) for pattern, _ in cut_droid.DROP_DATA]
    for path in ("realm/config/robots/handheld/_example/spec.yaml", "realm/config/robots/handheld/xtac_umi_g1/spec.yaml",
                 "realm/robots/handheld/README.md"):
        assert any(rule.search(path) for rule in rules), path
    source = (ROOT / "realm/robots/manipulators.py").read_text()
    assert "realm.robots.handheld.robot" in source          # registered with the shared profiles, nowhere else
    for module in ROOT.glob("realm/**/*.py"):
        text = module.read_text()
        if "handheld" in str(module.relative_to(ROOT)) or module.name in ("manipulators.py",):
            continue
        assert not re.search(r"^\s*(from|import) realm\.(robots\.handheld|sim\.handheld|inference\.handheld)", text,
                             re.M), module


def test_the_pose_drive_runs_inside_the_shared_env(monkeypatch, registered):
    """The real ``shared_env`` on the stand-ins (the dummy driver path): reset writes the start, the settle holds it,
    a step moves the chain targets towards the commanded pose within the controller's limits and writes velocity
    targets; parked envs hold."""
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    env, _ = harness.open_env(monkeypatch, module, journal, TWIN, robot=registered, family="physx")
    robot, drive = env.robot, env.drive
    assert type(drive).__name__ == "HandheldDrive"
    obs = env.reset()
    np.testing.assert_allclose(obs["state"].shape, (1, robot.action_dim))
    assert obs["images"]["left_wrist"].shape[1:3] == (480, 640)   # the raw fisheye at the recorded size
    art = env.scene["robot"]
    names = list(art.joint_names)
    chain = [names.index(j) for j in robot.arm_joints["left"]]
    action = robot.start_canonical()[None].copy()
    action[0, 0] += 0.10                                         # the left hand 10 cm forward
    journal.clear()
    env.step(action, render=False)
    writes = [(member, args, kwargs) for label, member, args, kwargs in journal.values if label == "robot"]
    positions = [np.asarray(kw["target"]) for m, _, kw in writes if m == "set_joint_position_target_index"]
    velocities = [np.asarray(kw["target"]) for m, _, kw in writes if m == "set_joint_velocity_target_index"]
    substeps = robot.physics_hz // robot.control_hz
    assert len(positions) == len(velocities) == substeps
    x = np.array([p[0, chain[0]] for p in positions])
    start_x = robot.start_canonical()[0]
    assert (np.diff(x) > 0).all() and start_x < x[-1] < start_x + 0.10   # moving, limited, not jumped
    a = robot.spec.controller.position.max_accel
    dt = 1.0 / robot.physics_hz
    assert x[-1] - start_x <= a * dt * dt * substeps * (substeps + 1) / 2 + 1e-9   # from rest, at most a_max per substep
    np.testing.assert_allclose(velocities[-1][0, chain[0]], (x[-1] - x[-2]) / dt, rtol=1e-6)
    right = [names.index(j) for j in robot.arm_joints["right"]]
    np.testing.assert_allclose(positions[-1][0, right], robot.start_canonical()[7:13], atol=1e-9)   # the other hand
