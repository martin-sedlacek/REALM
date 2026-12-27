"""DROID mounting height: definition, planner and separate support desk agree. Host-side.

RobotSpec.position is the reference floor point; the arm mount is base_height above it.
The mounting desk fits beneath that existing pose, including raised visual room floors.
"""
from pathlib import Path

import yaml

from realm.config.shared import DROID_BASE_HEIGHT
from realm.robots.definition import list_definitions, list_robot_settings, load_definition, load_robot_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_definitions_use_the_droid_column_height():
    for name in list_definitions():
        d = load_definition(name)
        assert abs(d.base_height - DROID_BASE_HEIGHT) < 1e-9, (name, d.base_height)
        sx, sy = d.column["size"]
        assert sx > 0 and sy > 0


def test_planner_reads_the_same_height():
    from realm.environments.planner import planner_robot_settings as planner_settings

    for name in list_robot_settings():
        settings = load_robot_settings(name)
        planner = planner_settings(name)
        assert planner["source"] != "fallback", name
        assert abs(planner["base_height"] - load_definition(settings.definition).base_height) < 1e-9, name
        assert planner["wrist_camera"]["mount_link"] == load_definition(settings.definition).wrist_camera.mount_link


def test_stage_robot_pose_is_the_column_foot():
    stages = PROJECT_ROOT / "realm/config/stages"
    for path in sorted(stages.glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        robot = cfg.get("robot", {})
        pos = robot.get("position", [0.0, 0.0, 0.0])
        assert abs(float(pos[2])) < 1e-9, f"{path.name}: robot.position.z is the reference floor point (0), got {pos}"
        if "base_height" in robot:
            assert abs(float(robot["base_height"]) - DROID_BASE_HEIGHT) < 1e-9, path.name


def test_settings_do_not_carry_asset_fields():
    for name in list_robot_settings():
        data = yaml.safe_load((PROJECT_ROOT / "realm/config/robots" / f"{name}.yaml").read_text())
        assert "usd_path" not in data and "base_height" not in data, (
            f"{name}: asset facts belong in the definition, not the settings file")


def test_mounting_desk_meets_mount_and_visible_floor():
    import numpy as np
    from scipy.spatial.transform import Rotation

    from realm.assets.catalog import Catalog
    from realm.environments.spec import RobotSpec
    from realm.robots.definition import load_definition
    from realm.sim.scene_plan import mounting_desk_spec

    package = load_definition("droid").support["package"]
    entry = Catalog.load().get(package)
    for floor in (0., .325):
        for yaw in (0., np.pi / 2):
            robot = RobotSpec('droid', position=[.4, -.2, 0.],
                              orientation=Rotation.from_euler('z', yaw).as_quat().tolist())
            desk = mounting_desk_spec(robot, DROID_BASE_HEIGHT, entry, package, floor)
            assert abs(desk.position[2] + desk.bounding_box[2] / 2 - DROID_BASE_HEIGHT) < 1e-9
            assert abs(desk.position[2] - desk.bounding_box[2] / 2 - floor) < 1e-9
            # Transform the native mounting foot into the rotated desk frame.
            corners = np.array([[x, y, DROID_BASE_HEIGHT] for x in (-.1541, .0716) for y in (-.095, .095)])
            world = Rotation.from_quat(robot.orientation).apply(corners) + robot.position
            local = Rotation.from_quat(desk.orientation).inv().apply(world - desk.position)
            assert np.all(np.abs(local[:, :2]) <= np.array(desk.bounding_box[:2]) / 2)
            relative = Rotation.from_quat(robot.orientation).inv() * Rotation.from_quat(desk.orientation)
            np.testing.assert_allclose(relative.as_matrix(), Rotation.from_euler('z', 90, degrees=True).as_matrix(), atol=1e-9)
            assert desk.fixed_base and desk.asset == 'desk_a01'
