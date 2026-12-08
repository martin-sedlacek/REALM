"""What a DROID policy receives (tooling/policies/policy_inputs.py): a recording policy server per adapter
(debug, openpi, DreamZero) behind the driver's own request path, on twin plans; the cameras against their
configuration (host, no simulator)."""
from __future__ import annotations

import numpy as np
import pytest

from realm.config.shared import DRAWER_TASK_TYPES
from realm.common.policy_conventions import OPENPI_IMAGE_SIZE, policy_convention
from tooling.policies import policy_inputs as P

TASKS = ("put_green_block_into_bowl", "open_drawer")
VALUE = dict(P.VIEWS)


@pytest.fixture(scope="module")
def plans():
    return {(task, multi): P.plan(task, multi_view=multi) for task in TASKS for multi in (True, False)}


def _image(value, size):
    assert value.dtype == np.uint8 and value.shape == (*size[::-1], 3)
    return int(np.median(value))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("multi", [True, False])
def test_openpi_gets_one_exterior_view_the_wrist_and_the_droid_state(plans, task, multi):
    p = plans[task, multi]
    got = P.received("openpi", p)["payload"]
    assert set(got) == {"prompt", "observation/joint_position", "observation/gripper_position",
                        "observation/exterior_image_1_left", "observation/wrist_image_left"}
    assert got["prompt"] == p.env_specs[0].instruction
    # the drawers hand openpi the second exterior view when there is one (rollout.wants_base_im_second)
    exterior = "external_1" if multi and task in DRAWER_TASK_TYPES else "external_0"
    size = (OPENPI_IMAGE_SIZE, OPENPI_IMAGE_SIZE)
    assert _image(got["observation/exterior_image_1_left"], size) == VALUE[exterior]
    assert _image(got["observation/wrist_image_left"], size) == VALUE["wrist"]
    _state(p, got["observation/joint_position"], got["observation/gripper_position"])


def _state(p, joints, gripper, dtype=np.float64):
    from realm.robots.definition import load_definition

    obs = P.observation(p)
    assert joints.shape == (7,) and joints.dtype == dtype
    np.testing.assert_allclose(joints, obs.joint_pos[0], rtol=0, atol=1e-6)   # rad, the seven arm joints in order
    closure = load_definition("droid").gripper_fraction(0.2)
    assert gripper.shape == (1,) and gripper.dtype == dtype and 0 < closure < 1
    np.testing.assert_allclose(gripper, [closure], rtol=0, atol=1e-6)          # closure: 0 open, 1 closed
    assert policy_convention("openpi").state_gripper == "closure"


@pytest.mark.parametrize("task", TASKS)
def test_dreamzero_gets_both_exteriors_the_wrist_and_the_robot_frame_ee_pose(plans, task):
    p = plans[task, True]
    got = P.received("dreamzero", p)["payload"]
    assert set(got) == {"observation/exterior_image_0_left", "observation/exterior_image_1_left",
                        "observation/wrist_image_left", "observation/joint_position", "observation/cartesian_position",
                        "observation/gripper_position", "prompt", "session_id", "endpoint"}
    for key, view in (("exterior_image_0_left", "external_0"), ("exterior_image_1_left", "external_1"),
                      ("wrist_image_left", "wrist")):
        assert _image(got[f"observation/{key}"], (320, 180)) == VALUE[view]
    assert got["prompt"] == p.env_specs[0].instruction and got["endpoint"] == "infer"
    _state(p, got["observation/joint_position"], got["observation/gripper_position"], np.float32)
    # [x, y, z, roll, pitch, yaw] in the arm-base frame: the env-frame EE lowered by the base height
    cart = got["observation/cartesian_position"]
    assert cart.dtype == np.float32 and cart.shape == (6,)
    np.testing.assert_allclose(cart[:3], [0.45, -0.05, 1.2 - p.env_specs[0].robot.base_height], atol=1e-6)
    np.testing.assert_allclose(np.abs(cart[3:]), [np.pi, 0.0, 0.0], atol=1e-6)


def test_dreamzero_refuses_a_single_exterior_view(plans):
    with pytest.raises(AssertionError, match="multi-view"):
        P.received("dreamzero", plans[TASKS[0], False])


@pytest.mark.parametrize("multi", [True, False])
def test_debug_gets_the_driver_request_unchanged(plans, multi):
    p = plans["open_drawer", multi]
    got = P.received("debug", p)["payload"]
    assert got["instruction"] == p.env_specs[0].instruction
    assert _image(got["base_im"], (320, 180)) == VALUE["external_0"]
    assert _image(got["wrist_im"], (320, 180)) == VALUE["wrist"]
    assert (got["base_im_second"] is None) is not multi and got["use_base_im_second"] is multi
    assert got["ee_control"] is False and "control_mode" not in got   # InferenceClient keeps it (debug ee_delta)


def test_every_twin_and_semantic_setting_prompts_its_own_instruction():
    from realm.run.eval import SUPPORTED_TASKS

    for task in SUPPORTED_TASKS:
        default = P.plan(task).env_specs[0].instruction
        for kind in P.SEMANTIC[1:]:
            p = P.plan(task, kind)
            spec = p.env_specs[0]
            assert spec.instruction != default, (task, kind)
            assert P.received("openpi", p)["payload"]["prompt"] == spec.instruction
            assert P.received("dreamzero", p)["payload"]["prompt"] == spec.instruction
            assert P.camera_problems(task, p) == [], (task, kind)


def test_full_resolution_cameras_keep_their_configured_size():
    p = P.plan("rotate_mug", multi_view=True)
    assert [c.name for c in p.env_specs[0].cameras] == ["external_0", "external_1", "wrist"]
    assert P.camera_problems("rotate_mug", p) == []
    from realm.environments.planner import build_plan
    from tooling.common import twin_config

    full = build_plan(twin_config("rotate_mug"), "Default", 1, np.random.default_rng(P.SEED), seed=P.SEED,
                      run_ids=[0], multi_view=True, full_res=True)
    assert P.camera_problems("rotate_mug", full, full_res=True) == []
    assert {(c.width, c.height) for c in full.env_specs[0].cameras} == {(1280, 720)}


def test_the_renderer_is_configured_with_the_planned_cameras():
    p = P.plan("put_green_block_into_bowl", multi_view=True)
    cfgs = P.renderer_configs(p)
    for cam in p.env_specs[0].cameras:
        cfg = cfgs[cam.name]
        assert (cfg.width, cfg.height) == (cam.width, cam.height)
        assert (cfg.spawn.focal_length, cfg.spawn.horizontal_aperture) == (cam.focal_length, cam.horizontal_aperture)
        assert cfg.spawn.clipping_range == tuple(cam.clipping_range)
        assert cfg.offset.convention == "opengl" and cfg.update_latest_camera_pose is cam.is_wrist
        pose = (cam.offset_pos, cam.offset_rot) if cam.is_wrist else (cam.position, cam.orientation)
        np.testing.assert_array_equal(cfg.offset.pos, pose[0])
        np.testing.assert_array_equal(cfg.offset.rot, pose[1])
