"""The DROID RobotDefinition and the robot settings files agree. Host-side, no GPU.

``realm/robots/definitions/droid.yaml`` (the Isaac Sim Nucleus franka.usd, Robotiq_2F_85 variant) is the one DROID
definition. Its asset frames reproduce the 1.x REALM robot (droid.usd, no longer in the repository): the 1.x wrist
camera pose on the flange, the gripper mount and the flange adapter are pinned here as numbers read off that asset.

It also pins the settings files (``realm/config/robots/*.yaml``, what ``--robot`` accepts):
every one names an existing definition, a valid control mode and only actuator groups / keys the
definition declares, and the planner's expectations of the definition YAML (``base_height``,
``wrist_camera.mount_link/offset_pos/offset_rot``) hold.
"""
from pathlib import Path

import pytest
import yaml

from realm.config.shared import CONTROL_HZ, GRIPPER_CLOSED_QPOS, GRIPPER_OPEN_QPOS
from realm.robots.definition import (
    ACTUATOR_KEYS,
    CONTROL_MODES,
    DEFINITIONS_DIR,
    list_definitions,
    list_robot_settings,
    load_definition,
    resolve_robot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
#: The REALM 1.x wrist camera on panda_link8 (droid.usd /panda/gripper_link_camera/Camera, read with pxr),
#: USD-camera convention, quaternion xyzw.
WRIST_1X = dict(offset_pos=[-0.074, 0.031, 0.026496], offset_rot=[0.6984011233, -0.6984011233, -0.110615871, 0.110615871])


def raw(name):
    return yaml.safe_load((Path(DEFINITIONS_DIR) / f"{name}.yaml").read_text())


def test_definitions_load_and_validate():
    names = list_definitions()
    assert names == ["droid", "ur5"], names
    expected_arm_joints = {"droid": 7, "ur5": 6}
    for name in names:
        d = load_definition(name)
        assert d.num_arm_joints == expected_arm_joints[name]
        assert len(d.finger_links) == 2
        assert d.gripper_open == GRIPPER_OPEN_QPOS and d.gripper_closed == GRIPPER_CLOSED_QPOS
        assert d.wrist_camera is not None and d.wrist_camera.mount_link


def test_planner_facing_keys():
    for name in list_definitions():
        data = raw(name)
        assert isinstance(data["base_height"], float)
        wc = data["wrist_camera"]
        assert set(wc) >= {"mount_link", "offset_pos", "offset_rot"}
        assert len(wc["offset_pos"]) == 3 and len(wc["offset_rot"]) == 4
        assert abs(sum(v * v for v in wc["offset_rot"]) - 1.0) < 1e-6, "offset_rot must be a unit quaternion"


@pytest.mark.parametrize("name", list_robot_settings())
def test_settings_resolve(name):
    settings, definition = resolve_robot(name)
    assert settings.control in CONTROL_MODES
    for group, overrides in settings.actuator_overrides.items():
        assert group in definition.actuators, (name, group)
        assert set(overrides) <= set(ACTUATOR_KEYS[1:]), (name, group, overrides)


def test_actuator_groups_cover_every_joint_once():
    import re

    d = load_definition("droid")
    joints = list(d.arm_joints) + [d.gripper_joint]
    for joint in joints:
        matching = [g for g, a in d.actuators.items() if any(re.fullmatch(expr, joint) for expr in a.joints)]
        assert len(matching) == 1, f"{joint} matched by {matching}"


def test_control_rate_is_15hz():
    assert CONTROL_HZ == 15.0


def test_ee_offset_restores_the_flange_orientation():
    from scipy.spatial.transform import Rotation

    nucleus = load_definition("droid")
    # franka.usd: panda_hand = panda_link8 rotated -45 deg about z (pxr, Isaac Sim 6.2 asset).
    hand = Rotation.from_euler("xyz", [0.3, -0.2, 1.1]) * Rotation.from_euler("z", -45, degrees=True)
    link8 = Rotation.from_euler("xyz", [0.3, -0.2, 1.1]).as_quat()
    assert Rotation.from_quat(nucleus.ee_quat(hand.as_quat())).approx_equal(Rotation.from_quat(link8), atol=1e-9)


def test_wrist_camera_is_the_1x_flange_pose():
    "The DROID wrist camera sits where the 1.x camera did on the flange: panda_hand is panda_link8 at -45 deg about z."
    import numpy as np
    from scipy.spatial.transform import Rotation

    mounts = {"panda_hand": Rotation.from_euler("z", -45, degrees=True), "panda_link8": Rotation.identity()}
    camera = load_definition("droid").wrist_camera
    mount = mounts[camera.mount_link]
    assert np.allclose(mount.apply(camera.offset_pos), WRIST_1X["offset_pos"], atol=1e-5)
    assert (mount * Rotation.from_quat(camera.offset_rot)).approx_equal(Rotation.from_quat(WRIST_1X["offset_rot"]),
                                                                        atol=1e-6)


def test_nucleus_robotiq_mount_matches_the_1x_layout():
    "panda_hand (-45 deg) + the mount override = base_link 18.2 mm out, rotated 180 deg about link7 z."
    import numpy as np
    from scipy.spatial.transform import Rotation

    frame = load_definition("droid").joint_frame_overrides[
        "Robotiq_2F_85_edit/Robotiq_2F_85/base_link/AssemblerFixedJoint"]
    in_link7 = Rotation.from_euler("z", -45, degrees=True) * Rotation.from_quat(frame["rot"])
    assert in_link7.approx_equal(Rotation.from_euler("z", 180, degrees=True), atol=1e-9)
    assert np.allclose(frame["pos"], [0.0, 0.0, 0.0182])


def test_nucleus_flange_coupler_matches_the_1x_adapter():
    "franka.usd gets the 1.x droid.usd gripper_adapter: 75 mm x 18 mm from the flange, on the hand."
    import numpy as np

    coupler = load_definition("droid").flange_coupler
    assert coupler["link"] == "panda_hand"
    assert np.isclose(coupler["radius"], 0.0375) and np.isclose(coupler["length"], 0.018)
    # it spans the gap to the re-mounted gripper base (18.2 mm) without passing it
    mount = load_definition("droid").joint_frame_overrides[
        "Robotiq_2F_85_edit/Robotiq_2F_85/base_link/AssemblerFixedJoint"]["pos"][2]
    assert 0.0 < mount - coupler["length"] < 0.001


def test_the_franka_warm_up_is_definition_data():
    "The DROID definition warms up as the WARMUP_STEPS constant did: 30 steps, gripper closed then open."
    definition = load_definition("droid")
    assert definition.warmup_steps == 30
    assert [definition.warmup_gripper(t) for t in range(definition.warmup_steps)] == [-1.0] * 15 + [1.0] * 15


def test_droid_linkage_limits_cover_the_stroke():
    """gripper_linkage_limits name passive linkage joints only, and each range (one sign) holds the whole
    open-to-closed stroke: the limits stop a folded linkage, never the gripper."""
    import re

    d = load_definition("droid")
    stroke = abs(d.gripper_closed - d.gripper_open)
    assert d.gripper_linkage_limits
    for joint, (lower, upper) in d.gripper_linkage_limits.items():
        assert any(re.fullmatch(expr, joint) for expr in d.gripper_passive_joints), joint
        assert (lower == 0.0 and upper >= stroke - 1e-6) or (upper == 0.0 and -lower >= stroke - 1e-6), (joint, lower, upper)


def test_linkage_limits_must_be_ordered(tmp_path):
    from realm.robots.definition import _linkage_limits

    assert _linkage_limits({"j": [-0.5, 0.0]}, "x") == {"j": (-0.5, 0.0)}
    with pytest.raises(ValueError, match="lower < upper"):
        _linkage_limits({"j": [0.0, 0.0]}, "x")
