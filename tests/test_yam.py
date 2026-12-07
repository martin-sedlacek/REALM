"""YAM action, calibration and policy contracts, runnable without a simulator."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments.shared_planner import KINDS, build_plan
from realm.inference import openpi_yam, yamlab
from realm.inference.yam_client import YamClient
from realm.robots.g1 import ROBOTS as G1_ROBOTS
from realm.robots import pad_materials
from realm.robots.joints import JointLayout
from realm.robots.manipulators import ROBOTS
from realm.robots.yam import ASSETS, config
from realm.robots.yam import ROBOTS as YAM_ROBOTS
from tests._sweeps import FAMILY_PERTURBATIONS


@pytest.mark.parametrize("key", YAM_ROBOTS)
def test_joint_layout_uses_names_and_mirrors_each_finger(key):
    robot = ROBOTS[key]()
    names = [
        j
        for side in robot.sides
        for j in robot.arm_joints[side] + robot.finger_joints[side]
    ][::-1]
    layout = JointLayout(robot, names)
    action = np.arange(robot.action_dim, dtype=float) / 20
    action[list(robot.gripper_indices)] = 0.4
    values = dict(
        zip((names[i] for i in layout.target_ids), layout.targets(action[None])[0])
    )
    for k, side in enumerate(robot.sides):
        for j in range(6):
            assert values[robot.arm_joints[side][j]] == action[k * 7 + j]
        for joint, opened, closed in zip(
            robot.finger_joints[side], robot.finger_open_positions[side], robot.finger_closed_positions[side]
        ):
            assert values[joint] == pytest.approx(closed + 0.4 * (opened - closed))
    positions = np.asarray([[values[n] for n in names]])
    np.testing.assert_allclose(layout.state(positions)[0], action, atol=1e-6)
    np.testing.assert_allclose(
        robot.joint_state_to_canonical(robot.canonical_to_joint_targets(action)),
        action,
        atol=1e-6,
    )
    assert Path(robot.usd_path).is_file()


@pytest.mark.parametrize("key", G1_ROBOTS)
def test_shared_layout_preserves_g1_commands_and_state(key):
    robot = G1_ROBOTS[key]()
    names = list(robot.canonical_to_joint_targets(robot.start_canonical()))[::-1]
    layout = JointLayout(robot, names)
    actions = np.random.default_rng(7).uniform(-1, 2, (10, robot.action_dim))
    actual = layout.targets(actions)
    for row, action in zip(actual, actions):
        expected = robot.canonical_to_joint_targets(action)
        np.testing.assert_array_equal(
            row, [expected[names[j]] for j in layout.target_ids]
        )
    positions = (
        np.random.default_rng(3)
        .uniform(-0.03, 0.03, (10, len(names)))
        .astype(np.float32)
    )
    state = positions[:, layout.state_ids].copy()
    state[:, [7, 15]] = np.clip(
        (state[:, [7, 15]] + 0.02) / (robot.finger_at_1 + 0.02), 0, 1
    )
    np.testing.assert_array_equal(layout.state(positions), state)


@pytest.mark.parametrize("key", YAM_ROBOTS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.sweep(*(dict(key=key, kind=FAMILY_PERTURBATIONS[i % len(FAMILY_PERTURBATIONS)])
                     for i, key in enumerate(YAM_ROBOTS)))
def test_yam_plans_replay_independently_of_wave_size(key, kind):
    robot = ROBOTS[key]()
    from realm.environments.perturbations.structural import STRUCTURAL

    if kind in STRUCTURAL:
        with pytest.raises(ValueError, match="one environment"):
            build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(19), [0, 1], kind)
        try:
            one = build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(19), [0], kind)
        except NotImplementedError:
            return
        assert one == build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(19), [0], kind)
        return
    whole = build_plan(
        "DROID10/put_banana_into_box", robot, np.random.default_rng(19), [0, 1], kind
    )
    rng = np.random.default_rng(19)
    singles = [
        build_plan("DROID10/put_banana_into_box", robot, rng, [i], kind)["episodes"][0]
        for i in range(2)
    ]
    assert whole["episodes"] == singles
    assert whole["robot"] == key
    assert json.loads(json.dumps(whole)) == whole
    assert len(robot.planning_hand_positions()) == 3 * len(robot.sides)


@pytest.mark.parametrize("key", YAM_ROBOTS)
def test_yam_calibration_and_gain_profiles_match_the_branch(key):
    robot = ROBOTS[key]()
    assert config()["control_hz"] == 30 and config()["physics_hz"] == 120
    in_crank_cell = "yam_crank" in (robot.model, robot.variant.get("cell"), robot.variant.get("arm"))  # ABC's cell
    mount = [0.3, 0, 0.7653] if in_crank_cell else [0.3, 0, 0.863891]  # ABC's cell: clamped to the table
    np.testing.assert_array_equal(robot.torso_in_base()[:3, 3], mount)
    assert robot.table_z_in_torso() == pytest.approx(0.759 - mount[2])
    cameras = robot.camera_specs()
    assert set(cameras) == {"head_left", *(f"{s}_wrist" for s in robot.sides)}
    for name, (_, _, quat, fx, fy, cx, cy, near, *_) in cameras.items():
        assert np.linalg.norm(quat) == pytest.approx(1)
        assert fx > 0 and fy > 0 and cx > 0 and cy > 0
        if robot.gripper and name.endswith("wrist"):
            assert robot.image_sizes[name] == list(robot.gripper.image_size)
            continue
        crank = in_crank_cell  # ABC's 640 x 480 sensors, its intrinsics unscaled (square pixels)
        assert robot.image_sizes[name][1] == (480 if crank else 720)
        if name.endswith("wrist"):
            assert near == 0.02  # a held apple sits inside a 0.1 m clip plane on both variants
            assert fx == pytest.approx(robot.cameras["wrist_intrinsics"][0] * (1.0 if crank else 1.5))
    w, x, y, z = cameras["head_left"][2]
    forward = Rotation.from_quat([x, y, z, w]).apply([0, 0, 1])
    np.testing.assert_allclose(forward, [0.5, 0, -np.sqrt(3) / 2], atol=2e-5)
    assert config()["finger_armature"] == 0.1      # the assets' authored value, delivered on PhysX too (A48 item 7)
    gains = config()["gains"][robot.profile["gains"]]
    if key.startswith(("YAM_crank_bimanual", "YAM_default_bimanual")):
        assert gains["kp"] == [160] * 6 and gains["kd"] == [20] * 6


def test_yam_policy_crop_preserves_the_training_frame():
    image = np.arange(720)[:, None, None] * np.ones((1, 960, 3), dtype=int)
    cropped = openpi_yam.crop_to_aspect(image)
    assert cropped.shape == (540, 960, 3)
    assert cropped[0, 0, 0] == 90
    assert cropped[-1, 0, 0] == 629


@pytest.mark.parametrize("open_qpos", [-0.0475, 0.0475])
def test_policy_units_and_continuous_grippers(open_qpos):
    arms, closed = np.arange(12), [0.25, 0.7]
    state = openpi_yam.policy_state(arms, closed)
    np.testing.assert_allclose(state[[6, 13]], [0.75, 0.3])
    raw = yamlab.yamlab_state(arms, closed, open_qpos)
    np.testing.assert_allclose(raw[[6, 13]], np.asarray([0.75, 0.3]) * open_qpos)
    np.testing.assert_allclose(
        yamlab.yamlab_actions_to_realm(raw, open_qpos)[0], state, atol=1e-6
    )
    for values in (np.zeros((2, 16)), np.zeros((3, 7))):
        with pytest.raises(ValueError):
            openpi_yam.policy_actions_to_realm(values)


@pytest.mark.parametrize("model_type", ["openpi_yam", "yamlab"])
def test_client_uses_the_correct_camera_and_state_schema(model_type):
    client = object.__new__(YamClient)
    client.yamlab, client.open_qpos, client.horizon = model_type == "yamlab", -0.0475, 2
    client.resize = lambda image, h, w: np.full((h, w, 3), image[0, 0, 0], np.uint8)
    state = np.arange(14, dtype=np.float32) / 20
    obs = dict(
        state=state[None],
        images={
            name: np.full((1, 720, 960, 3), n, np.uint8)
            for n, name in enumerate(("head_left", "left_wrist", "right_wrist"))
        },
    )
    request = client.request(0, obs, "place the bottle")
    if client.yamlab:
        np.testing.assert_allclose(
            request["observation.state"][[6, 13]], state[[6, 13]] * -0.0475
        )
        assert all(key in request for key in yamlab.IMAGE_KEYS)
    else:
        np.testing.assert_allclose(request["state"], state)
        assert set(request["images"]) == {"top", "left", "right"}
        assert request["images"]["right"].shape == (224, 224, 3)


def test_abc_client_sends_abc_cameras_and_passes_state_and_actions_through():
    "ABC-DiT reads REALM's YAM state as is and ABC's 640 x 480 views, recovered from REALM's stretched renders."
    from realm.inference.abc_client import AbcClient, abc_actions

    client = object.__new__(AbcClient)
    client.horizon = 15
    state = np.arange(14, dtype=np.float32) / 20
    sizes = {"head_left": (720, 1280), "left_wrist": (720, 960), "right_wrist": (720, 960)}
    obs = dict(state=state[None], images={
        name: np.full((1, *size, 3), n, np.uint8) for n, (name, size) in enumerate(sizes.items())})
    request = client.request(0, obs, "put the banana into the box")
    np.testing.assert_array_equal(request["state"], state)
    assert request["prompt"] == "put the banana into the box"
    for n, key in enumerate(("top", "left", "right")):
        assert request["images"][key].shape == (3, 480, 640) and request["images"][key].dtype == np.uint8
        assert (request["images"][key] == n).all()
    with pytest.raises(ValueError):
        abc_actions(np.zeros((30, 7)))
    client.prompt = "sim put the plastic bottles in the bin"  # a finetune's own prompt replaces the episode's
    assert client.request(0, obs, "put the banana into the box")["prompt"] == "sim put the plastic bottles in the bin"


def test_abc_client_dumps_its_first_query_once(tmp_path):
    "REALM_ABC_DUMP: env 0's first policy query (not the ramp) saved as rendered and as sent, once."
    from PIL import Image

    from realm.inference.abc_client import AbcClient

    client = object.__new__(AbcClient)
    client.dump, client.started = str(tmp_path / "q"), [False]
    sizes = {"head_left": (720, 1280), "left_wrist": (720, 960), "right_wrist": (720, 960)}
    obs = dict(state=np.zeros((1, 14), np.float32), images={
        name: np.full((1, *size, 3), n, np.uint8) for n, (name, size) in enumerate(sizes.items())})
    client.request(0, obs, "p")
    assert not (tmp_path / "q").exists()  # the ramp is not a query
    client.started = [True]
    client.request(0, obs, "p")
    assert np.asarray(Image.open(tmp_path / "q/left_rendered.png")).shape == (720, 960, 3)
    assert np.asarray(Image.open(tmp_path / "q/top_sent.png")).shape == (480, 640, 3)
    (tmp_path / "q/top_sent.png").unlink()
    client.request(0, obs, "p")
    assert not (tmp_path / "q/top_sent.png").exists()


def test_abc_client_follows_abc_rtc_timeline():
    "Each query lands 4 steps before 15 executed actions run out, conditioned on those 4 (abc RTCManager)."
    from realm.inference.abc_client import PREFIX, AbcClient

    class Server:
        def __init__(self):
            self.calls, self.requests = 0, []

        def infer(self, request):  # chunk k: row r holds 100 k + r, grippers out of range
            self.requests.append(request)
            chunk = 100.0 * self.calls + np.repeat(np.arange(30.0)[:, None], 14, axis=1)
            self.calls += 1
            return {"actions": chunk}

    client = object.__new__(AbcClient)
    client.horizon, client.rtc, client.clients, client.prefixes = 15, True, [Server()], [None]
    client.queues, client.start, client.started = [None], False, [True]
    first = client.chunk(client.infer_one(0, {}))
    assert len(first) == 15 - PREFIX and first[-1, 0] == 15 - PREFIX - 1
    second = client.chunk(client.infer_one(0, {}))
    request = client.clients[0].requests[1]
    assert request["prefix_length"] == PREFIX
    np.testing.assert_array_equal(request["action_prefix"][:, 0], np.arange(15 - PREFIX, 15))
    # the held-back prefix, then the answer after its PREFIX reproduced rows
    np.testing.assert_array_equal(second[:, 0], np.r_[np.arange(15 - PREFIX, 15), 100 + np.arange(PREFIX, 15)])
    assert len(second) == 15 and second[:, 6].max() == 1.0  # grippers clipped to [0, 1]
    client.reset()
    assert client.prefixes == [None]


def test_abc_client_first_moves_to_abc_start_pose():
    "Each env's first chunk ramps from REALM's start to ABC's init_q and settles, without a query."
    from realm.inference.abc_client import INIT_Q, RAMP_STEPS, SETTLE_STEPS, AbcClient

    class Server:
        def infer(self, request):
            raise AssertionError("the ramp is not a policy query")

    client = object.__new__(AbcClient)
    client.horizon, client.rtc, client.clients, client.prefixes = 15, True, [Server()], [None]
    client.queues, client.start, client.started = [None], True, [False]
    start = np.r_[0, 1.047, 1.047, 0, 0, 0, 1, 0, 1.047, 1.047, 0, 0, 0, 1]
    ramp = client.chunk(client.infer_one(0, {"state": start}))
    assert len(ramp) == RAMP_STEPS + SETTLE_STEPS and client.started == [True]
    np.testing.assert_allclose(ramp[-SETTLE_STEPS:], np.tile(INIT_Q, (SETTLE_STEPS, 1)))
    assert np.abs(np.diff(ramp, axis=0)).max() < 0.03  # rad per 30 Hz step
    client.reset()
    assert client.started == [False]


def test_the_crank_rig_and_its_pads_override_the_shared_values(monkeypatch):
    "ABC's cell: the crank YAM's bases 6 mm over the shared table, 5 cm short of its edge, and its pads; the knobs override the pads."
    from realm.robots.grippers import pad_friction
    from realm.robots import pad_materials
    from realm.sim.scene_constants import TABLE_FRONT_IN_TORSO

    crank, yamlab = ROBOTS["YAM_crank_bimanual_aligned_pd_control"](), ROBOTS["YAM"]()
    assert crank.table_z_in_torso() == pytest.approx(-0.0063) and yamlab.table_z_in_torso() == pytest.approx(-0.104891)
    assert crank.table_front_in_torso == 0.05 and yamlab.table_front_in_torso == TABLE_FRONT_IN_TORSO
    assert crank.setting("table_height") == yamlab.setting("table_height") == config()["table_height"]
    assert pad_friction(crank.variant, pad_materials.hand(crank)) == (2.0, "max") and pad_friction(yamlab.variant, pad_materials.hand(yamlab)) == (None, None)
    # ABC's cameras: fovy 58 deg (focal 433 px over 240 px half-height at the calibrated 640 x 480)
    assert crank.cameras["top_intrinsics"][1] == pytest.approx(240 / np.tan(np.radians(29)), abs=0.01)
    assert crank.cameras["top_size"] == crank.cameras["wrist_size"] == [640, 480]  # ABC's sensor: square pixels
    assert yamlab.cameras["top_size"] == config()["cameras"]["top_size"]
    assert yamlab.cameras == config()["cameras"]
    monkeypatch.setenv("REALM_GRIPPER_PAD_FRICTION", "1.1")
    monkeypatch.setenv("REALM_GRIPPER_FRICTION_COMBINE", "average")
    assert pad_friction(crank.variant, pad_materials.hand(crank)) == pad_friction(yamlab.variant, pad_materials.hand(yamlab)) == (1.1, "average")


def test_the_default_bimanual_differs_from_the_crank_only_in_its_fingers():
    "YAM_default_bimanual_aligned_pd_control: the aligned crank rig with YAM's default fingers; same cell, gains, home, bases."
    crank, default = ROBOTS["YAM_crank_bimanual_aligned_pd_control"](), ROBOTS["YAM_default_bimanual_aligned_pd_control"]()
    assert default.profile["gains"] == crank.profile["gains"] == "abc_aligned" and default.sides == crank.sides
    assert default.torso_in_base().tolist() == crank.torso_in_base().tolist() and default.reset_root_pose() == crank.reset_root_pose()
    assert default.table_z_in_torso() == crank.table_z_in_torso() and default.table_front_in_torso == crank.table_front_in_torso
    assert default.cameras == crank.cameras and default.image_sizes == crank.image_sizes
    assert default.variant["home"] == crank.variant["home"] and default.variant["arm_offset"] == crank.variant["arm_offset"]
    assert not default.gripper and not crank.gripper
    # the fingers: the default pair opens to -0.0475 m each (YAMLab), the crank's mirrored; pads per their hand
    assert default.finger_open_positions["left"] == (-0.0475, -0.0475) and crank.finger_open_positions["left"] == (0.0475, -0.0475)
    assert pad_materials.hand(default) == "yam" and pad_materials.hand(crank) == "yam_crank"
    assert Path(default.usd_path).name == "yam_default_bimanual.usda"
    text = Path(default.usd_path).read_text()
    assert "@./yam_bimanual.usd@" in text and text.count("(0, 0.31, 0)") == 2 and text.count("(0, -0.31, 0)") == 2


@pytest.mark.parametrize("gripper", ["yubi", "specialist"])
def test_the_crank_gripper_profiles_stand_in_the_aligned_crank_cell(gripper):
    "YAM_crank_bimanual_<gripper> is YAM_crank_bimanual_aligned_pd_control with its gripper swapped: same arm, gains, cell."
    base, robot = ROBOTS["YAM_crank_bimanual_aligned_pd_control"](), ROBOTS[f"YAM_crank_bimanual_{gripper}"]()
    assert robot.gripper.name == gripper and robot.variant["arm"] == base.model == "yam_crank"
    assert robot.profile["gains"] == base.profile["gains"] and robot.sides == base.sides
    assert robot.torso_in_base().tolist() == base.torso_in_base().tolist() and robot.reset_root_pose() == base.reset_root_pose()
    assert robot.table_z_in_torso() == base.table_z_in_torso() and robot.table_front_in_torso == base.table_front_in_torso
    assert robot.cameras == base.cameras and robot.image_sizes["head_left"] == base.image_sizes["head_left"]
    # the arm's own fingers are not taken: the pads and the opening are the mounted module's
    assert "friction_combine" not in robot.variant and "finger_open" not in robot.variant
    # the single-arm gripper profiles stand where YAMLab's arm does
    single = ROBOTS[f"YAM_{gripper}"]()
    assert single.torso_in_base().tolist() == ROBOTS["YAM"]().torso_in_base().tolist() and single.cameras == config()["cameras"]


def test_yam_modules_are_host_safe_python39():
    for path in [
        Path("realm/robots/yam.py"),
        Path("realm/robots/joints.py"),
        Path("realm/inference/openpi_yam.py"),
        Path("realm/inference/yamlab.py"),
    ]:
        tree = ast.parse(path.read_text(), feature_version=(3, 9))
        for node in tree.body:
            if isinstance(node, ast.Import):
                assert all(
                    n.name.split(".")[0] not in ("torch", "pxr", "isaaclab", "omni")
                    for n in node.names
                )


def test_planning_snapshot_tracks_the_source_home_pose():
    snapshot = json.loads((ASSETS / "planning.json").read_text())
    for model, variant in config()["variants"].items():
        assert snapshot[model]["home"] == variant["home"]


@pytest.mark.parametrize("key", ["YAM", "YAM_crank_bimanual_aligned_pd_control"])
def test_main_cli_dispatches_yam_task_and_perturbation(monkeypatch, tmp_path, key):
    import sys

    import realm.shared_eval as engine
    from realm.evaluation_cli import run_evaluation_cli
    from realm.sim import launcher

    calls = []
    monkeypatch.setattr(launcher, "start", lambda args, **kwargs: None)
    monkeypatch.setattr(launcher, "done", lambda: sys.exit(0))
    monkeypatch.setattr("realm.evaluation_cli.ffmpeg_executable", lambda: "ffmpeg")  # recording; host may have none
    monkeypatch.setattr(engine, "run", lambda config: calls.append((config.task, config)) or [{}])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "02_evaluate.py",
            "--robot",
            key,
            "--task_id",
            "1",
            "--perturbation",
            "V-BG",
            "--model_type",
            "debug",
            "--model_name",
            "debug",
            "--port",
            "0",
            "--experiment_name",
            "host",
            "--log_dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as result:
        run_evaluation_cli()
    assert result.value.code == 0
    assert calls[0][0] == "REALM_DROID10_TWIN/put_banana_into_box/default.yaml"   # the twin (d4c, D8)
    assert calls[0][1].robot == key
    assert calls[0][1].perturbation == "V-BG"


def test_task_paths_accept_the_common_config_root():
    from realm.environments.task_specs import load_spec

    assert load_spec("bimanual/DROID10/put_banana_into_box.yaml") == load_spec(
        "DROID10/put_banana_into_box"
    )
