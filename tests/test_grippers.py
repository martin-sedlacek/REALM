"""Swappable grippers: parameters, joint mapping and the robots that mount them; no simulator."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from realm.environments.shared_planner import build_plan
from realm.robots.g1 import GRIPPER_ROBOTS as G1_GRIPPER_ROBOTS
from realm.robots.g1 import ROBOTS as DEX1_ROBOTS
from realm.robots.grippers import GRIPPERS, config
from realm.robots.joints import JointLayout
from realm.robots.manipulators import ROBOTS
from realm.robots.yam import ROBOTS as YAM_ROBOTS

MOUNTED = sorted(name for name in ROBOTS if getattr(ROBOTS[name](), "gripper", None))


def test_every_arm_carries_both_grippers():
    assert set(MOUNTED) == {f"{arm}_{gripper}" for arm in ("YAM", "YAM_crank_bimanual", "G1D", "G1")
                            for gripper in GRIPPERS}
    assert set(G1_GRIPPER_ROBOTS).isdisjoint(DEX1_ROBOTS)


@pytest.mark.parametrize("name", GRIPPERS)
def test_mass_and_servo_follow_the_sources(name):
    gripper = GRIPPERS[name]
    mass = gripper.measured["mass"]
    assert mass["total"] == pytest.approx({"specialist": 0.4753, "yubi": 0.5291}[name], abs=1.5e-3)
    assert mass["total"] == pytest.approx(mass["base"] + mass["left_finger"] + mass["right_finger"], abs=1e-4)
    servo, full, half = gripper.parameters["servo"], gripper.servo_drive(), gripper.servo_drive(0.5)
    assert full["effort_limit"] == servo["effort"] and full["velocity_limit"] == servo["velocity"]
    assert full["damping"] == pytest.approx(servo["damping"] + servo["back_emf_damping"])
    for key in ("stiffness", "damping", "effort_limit", "armature", "friction"):
        assert 2 * half[key] == pytest.approx(full[key])
    assert half["velocity_limit"] == full["velocity_limit"]
    motor, half_motor = gripper.motor(), gripper.motor(0.5)  # Newton: a DC motor per jaw
    assert motor["stall"] == servo["stall_torque"] and motor["effort_limit"] == servo["effort"] < servo["stall_torque"]
    assert motor["damping"] == servo["damping"] + servo["back_emf_damping"] and motor["no_load_speed"] == servo["velocity"]
    for key in ("stiffness", "damping", "stall", "effort_limit", "armature", "friction"):
        assert 2 * half_motor[key] == pytest.approx(motor[key])
    # the back-EMF slope the PhysX drive damps with is the motor line's: stall torque over no-load speed
    assert servo["back_emf_damping"] == pytest.approx(servo["stall_torque"] / servo["velocity"], rel=0.05)
    speed = gripper.closing_speed()
    assert 0 < speed["corner"] < speed["no_load"]
    low, high = gripper.parameters["limits"]
    assert low <= gripper.parameters["closed"] < gripper.parameters["open"] <= high
    left, right = (np.asarray(gripper.measured["hinges"][finger]) for finger in ("left_finger", "right_finger"))
    assert left[1] > 0 > right[1] and gripper.measured["tcp"][2] > left[2]


@pytest.mark.parametrize("name", GRIPPERS)
def test_camera_looks_along_the_fingers(name):
    from scipy.spatial.transform import Rotation

    gripper = GRIPPERS[name]
    link, position, (w, x, y, z), fx, fy, cx, cy, near, fisheye = gripper.camera_spec("left_")
    assert link == "left_grip_base" and fx == fy > 0 and near > 0
    forward = Rotation.from_quat([x, y, z, w]).apply([0, 0, 1])
    assert forward[2] > 0.7  # D +z is the approach direction; both cameras are tilted towards the jaws
    width, height = gripper.image_size
    assert abs(cx - width / 2) < 0.02 * width and abs(cy - height / 2) < 0.02 * height
    assert len(fisheye["ftheta"]) == 6 and np.radians(180) < fisheye["max_fov"] < np.radians(215)
    if name == "yubi":
        return  # its frame is wider than tall: the image circle passes the top and bottom edges
    # the two forms of the lens law agree: the radius of an angle, and the angle of that radius
    theta = np.linspace(0, fisheye["max_fov"] / 2, 500)
    radius = fx * (theta + sum(k * theta ** (2 * i + 3) for i, k in enumerate(gripper.lens["k"])))
    assert radius.max() >= 0.49 * min(width, height) and (np.diff(radius) > 0).all()
    back = sum(c * radius**power for power, c in enumerate(fisheye["ftheta"]))
    assert np.degrees(np.abs(back - theta)[radius < 0.9 * radius.max()].max()) < 0.2
    assert np.degrees(np.abs(back - theta).max()) < 0.6
    assert gripper.measured["camera"]["fit_error_px"] < 1.0


def test_camera_models_follow_the_devices():
    specialist, yubi = GRIPPERS["specialist"], GRIPPERS["yubi"]
    # X3: the disc of specialist_sim's MEI lens (about 208 deg) fills the square frame
    assert specialist.image_size[0] == specialist.image_size[1]
    assert np.degrees(specialist.lens["max_fov"]) == pytest.approx(208, abs=4)
    assert specialist.image_size == (720, 720)  # the robot's frame
    assert specialist.measured["mass"]["total"] == pytest.approx(0.4753, abs=5e-4)  # with the 180 g camera
    # ELP wrist camera: yubi-real2sim's mean board calibration of 9 units (elp-mean-wrist-rgb)
    kb4 = yubi.parameters["camera"]["kb4"]
    assert (kb4["fx"], kb4["cx"], kb4["cy"]) == (270.47, 320.5, 242.5) and yubi.image_size == (640, 480)
    assert yubi.lens["fx"] == kb4["fx"] and yubi.lens["k"] == kb4["k"] == [-0.0426, -0.002615, -0.0013373, 0.00012556]
    assert np.degrees(yubi.lens["max_fov"]) == pytest.approx(200, abs=0.1)
    # valid to 100 degrees off the axis, which leaves the frame corners black
    theta = np.radians(100.0)
    rim = kb4["fx"] * theta * (1 + sum(k * theta ** (2 * i + 2) for i, k in enumerate(kb4["k"])))
    assert 320 < rim < np.hypot(320, 240)


@pytest.mark.parametrize("name", MOUNTED)
def test_mirrored_fingers_map_through_the_shared_layout(name):
    robot = ROBOTS[name]()
    gripper = robot.gripper
    names = list(robot.canonical_to_joint_targets(robot.start_canonical()))[::-1]
    layout = JointLayout(robot, names)
    for opening in (0.0, 0.3, 1.0):
        action = robot.start_canonical()
        action[list(robot.gripper_indices)] = opening
        targets = robot.canonical_to_joint_targets(action)
        angle = gripper.parameters["closed"] + opening * (gripper.parameters["open"] - gripper.parameters["closed"])
        for side in robot.sides:
            left, right = robot.finger_joints[side]
            assert targets[left] == pytest.approx(angle) and targets[right] == pytest.approx(-angle)
        state = layout.state(np.asarray([[targets[n] for n in names]]))[0]
        np.testing.assert_allclose(state[list(robot.gripper_indices)], opening, atol=1e-6)
    assert Path(robot.usd_path).is_file()
    assert len(robot.planning_hand_positions()) == 3 * len(robot.sides)
    assert robot.provenance["gripper"] == gripper.name and robot.provenance["identified"] is False
    for side in robot.sides:
        assert robot.camera_specs()[f"{side}_wrist"][0] == robot.hand_links[side][2]


@pytest.mark.parametrize("name", MOUNTED)
def test_plans_build_and_record_the_gripper(name):
    robot = ROBOTS[name]()
    plan = build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(19), [0, 1], "Default")
    assert plan == build_plan("DROID10/put_banana_into_box", ROBOTS[name](), np.random.default_rng(19), [0, 1], "Default")
    assert plan["robot"] == name and plan["robot_provenance"]["gripper"] == robot.gripper.name


@pytest.mark.parametrize("name", sorted({**DEX1_ROBOTS, **{k: v for k, v in YAM_ROBOTS.items() if k not in MOUNTED}}))
def test_stock_robots_keep_their_plans(name):
    robot = ROBOTS[name]()
    assert getattr(robot, "gripper", None) is None
    plan = build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(19), [0], "Default")
    assert ("robot_provenance" in plan) == (name in DEX1_ROBOTS)


def test_dex1_policies_refuse_mounted_grippers():
    from realm.inference.policy import PolicyOptions, make_policy

    for name in G1_GRIPPER_ROBOTS:
        for model_type in ("lbm", "unifolm"):
            with pytest.raises(ValueError, match="Dex1"):
                make_policy(model_type, ROBOTS[name](), PolicyOptions(host="localhost", port=0, horizon=8))


def test_mounts_cover_the_embodiment_layers():
    for arm, embodiment in config()["embodiments"].items():
        assert embodiment["mount"] in config()["mounts"]
        for gripper in GRIPPERS.values():
            assert Path(gripper.usd_path(Path(__file__).parents[1] / embodiment["arm"])).is_file(), arm
            assert np.linalg.det(gripper.mount(embodiment["mount"])[:3, :3]) == pytest.approx(1)


def test_gripper_module_is_host_safe_python39():
    tree = ast.parse(Path("realm/robots/grippers.py").read_text(), feature_version=(3, 9))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            assert module.split(".")[0] not in ("torch", "pxr", "isaaclab", "omni", "warp")


def test_specialist_policy_views_follow_the_makers_pipeline():
    gripper = GRIPPERS["specialist"]
    width, height = gripper.image_size
    frames = np.random.default_rng(3).integers(0, 256, (2, height, width, 3), dtype=np.uint8)
    wide = gripper.wide_view(frames)
    assert wide.shape == (2, 360, 360, 3) and wide.dtype == np.uint8
    # specialist_camera.image.to_image: the block mean rounds half up, the disc keeps pixel centres within 0.5 widths
    block = frames[0, 180:182, 180:182].astype(np.uint32).sum(axis=(0, 1))
    np.testing.assert_array_equal(wide[0, 90, 90], (block + 2) // 4)
    assert not wide[:, 0, 0].any() and not wide[:, 52, 52].any() and wide[0, 54, 54].any()
    assert wide[0, 0, 179].any() and wide[0, 179, 0].any()
    # zoom: a flat view along the lens axis; its centre is the lens centre, its corners lie inside the frame
    marked = np.zeros((height, width, 3), np.uint8)
    cy, cx = int(gripper.lens["cy"]), int(gripper.lens["cx"])
    marked[cy - 3:cy + 4, cx - 3:cx + 4] = 255
    zoom = gripper.zoom_view(marked)
    assert zoom.shape == (360, 360, 3)
    assert zoom[178:182, 178:182].min() > 200 and not zoom[:150].any() and not zoom[:, 220:].any()
    rows, columns = gripper._zoom_grid()
    assert 0 < rows.min() and rows.max() < height - 1 and 0 < columns.min() and columns.max() < width - 1
    # 82.5 degrees across: the edge of the view looks 41.25 degrees off the axis
    edge = np.hypot(rows[180, 0] + 0.5 - gripper.lens["cy"], columns[180, 0] + 0.5 - gripper.lens["cx"])
    theta = np.radians(41.25 * 359 / 360)
    expected = gripper.lens["fx"] * (theta + sum(k * theta ** (2 * i + 3) for i, k in enumerate(gripper.lens["k"])))
    assert edge == pytest.approx(expected, rel=5e-3)


def test_specialist_camera_streams_late_on_its_own_clock():
    from realm.sim.camera_stream import Stream, phase

    timing = GRIPPERS["specialist"].stream
    assert timing == dict(rate_hz=pytest.approx(30000 / 1001), latency=0.12)  # specialist_sim shutter.py, env.py
    # measured: OmakaseAI YUBI wrist video 3-4 frames behind the state at 30 Hz (grippers.yaml)
    assert GRIPPERS["yubi"].stream == dict(rate_hz=30.0, latency=0.10)
    assert set(ROBOTS["YAM_crank_bimanual_specialist"]().camera_streams) == {"left_wrist", "right_wrist"}
    assert set(ROBOTS["G1D_specialist"]().camera_streams) == {"left_wrist", "right_wrist"}
    assert set(ROBOTS["YAM_crank_bimanual_yubi"]().camera_streams) == {"left_wrist", "right_wrist"}
    for stock in ("G1", "G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control"):
        assert not ROBOTS[stock]().camera_streams

    # every control step rendered at 30 Hz: frame n shows the scene at step n
    phases = np.array([phase(run, "left_wrist") for run in range(64)])
    assert 0 <= phases.min() and phases.max() < 1 and np.ptp(phases) > 0.8
    np.testing.assert_array_equal(phases, [phase(run, "left_wrist") for run in range(64)])
    assert phase(0, "left_wrist") != phase(0, "right_wrist")
    stream, ages, seen = Stream(control_hz=30, phases=phases, **timing), [], []
    for step in range(120):
        late = stream.deliver(step, rgb=np.full((64, 1), step))["rgb"][:, 0]
        seen.append(late)
        ages.append(stream.age.copy())
        np.testing.assert_allclose(stream.age, (step - late) / 30)
    seen, ages = np.array(seen), np.array(ages)
    assert not seen[:3].any()  # the camera was already running on the opening view
    assert (np.diff(seen, axis=0) >= 0).all()  # frames never arrive out of order
    settled = ages[10:]
    # a frame is 0.12 s old on arrival and up to one frame period older in hand; the nearest
    # render is within half a control step of its shutter
    assert settled.min() >= 0.12 - 0.5 / 30 - 1e-9 and settled.max() <= 0.12 + 1001 / 30000 + 0.5 / 30 + 1e-9
    assert settled.mean() == pytest.approx(0.12 + 0.5 * 1001 / 30000, abs=0.004)
    assert len(np.unique(np.round(settled, 6))) > 1  # the phase decides which envs lag a step more

    # renders only now and then: the nearest one still held, never a blank, never the future
    sparse = Stream(control_hz=30, phases=phases[:2], **timing)
    assert (sparse.deliver(0, rgb=np.zeros((2, 1)))["rgb"] == 0).all()
    assert (sparse.deliver(90, rgb=np.full((2, 1), 90))["rgb"] == 90).all() and (sparse.age == 0).all()
    assert (sparse.deliver(91, rgb=np.full((2, 1), 91))["rgb"] == 90).all()
    assert (sparse.deliver(0, rgb=np.full((2, 1), 7))["rgb"] == 7).all()  # a new episode holds nothing over

    # no latency and a camera faster than the control loop: the live view
    live = Stream(rate_hz=1000, latency=0.0, control_hz=30, phases=np.zeros(1))
    for step in range(5):
        assert live.deliver(step, rgb=np.full((1, 1), step))["rgb"][0, 0] == step


def test_servo_variants_lay_over_the_default(monkeypatch):
    yubi, specialist = GRIPPERS["yubi"], GRIPPERS["specialist"]
    default = dict(yubi.servo)
    assert default["velocity"] == pytest.approx(4.82)  # the Toyota design's XM430-W350
    monkeypatch.setenv("REALM_GRIPPER_SERVO", "omakase_v5")
    fast = yubi.servo
    assert fast["velocity"] == pytest.approx(10.0) and fast["stiffness"] == pytest.approx(40.0)
    assert fast["effort"] == default["effort"] and fast["stall_torque"] == default["stall_torque"]
    # critically damped with the jaw inertia, so the faster stroke does not overshoot
    assert fast["damping"] + fast["back_emf_damping"] == pytest.approx(2 * np.sqrt(fast["stiffness"] * fast["armature"]), rel=0.01)
    assert yubi.servo_drive()["velocity_limit"] == pytest.approx(10.0)
    assert yubi.provenance["servo"] == fast and yubi.provenance["servo"] != default  # a plan records the servo it ran
    assert specialist.servo == specialist.parameters["servo"]  # no variants: unchanged
    monkeypatch.setenv("REALM_GRIPPER_SERVO", "nonsense")
    with pytest.raises(ValueError):
        yubi.servo


def test_physx_jaws_are_split_and_coupled_by_default(monkeypatch):
    "Both jaws driven with half the servo each and coupled by a mimic; `free` and `mimic` are A/B."
    from realm.robots.grippers import physx_jaw_mode, physx_split

    monkeypatch.delenv("REALM_GRIPPER_PHYSX", raising=False)
    assert physx_jaw_mode() == "split" and physx_split()
    monkeypatch.setenv("REALM_GRIPPER_PHYSX", "free")
    assert physx_split()
    monkeypatch.setenv("REALM_GRIPPER_PHYSX", "mimic")
    assert not physx_split()
    monkeypatch.setenv("REALM_GRIPPER_PHYSX", "split_mimic")
    with pytest.raises(ValueError):
        physx_jaw_mode()


def test_gripper_robots_step_physx_fast_enough_for_the_jaws(monkeypatch):
    "PhysX runs a robot carrying a mounted gripper at 480 Hz, where the jaws meet contact without recoil."
    monkeypatch.delenv("REALM_GRIPPER_PHYSX_HZ", raising=False)
    def rate(name, family="physx"):
        robot = ROBOTS[name]()
        return robot.gripper_physics_hz(robot.physics_hz, family)

    for name in ("YAM_crank_bimanual_specialist", "YAM_yubi", "G1D_specialist", "G1D_yubi"):
        assert rate(name) == 480 and rate(name) % ROBOTS[name]().control_hz == 0
        assert rate(name, "newton") == ROBOTS[name]().physics_hz == 120
    assert rate("YAM_crank_bimanual_aligned_pd_control") == 120 and rate("G1D") == 120
    monkeypatch.setenv("REALM_GRIPPER_PHYSX_HZ", "120")
    assert rate("YAM_crank_bimanual_specialist") == 120


def test_specialist_frictions_follow_the_source():
    "MuJoCo's default friction on every geom of the source MJCF, combined by the larger, as MuJoCo does."
    specialist = GRIPPERS["specialist"].parameters
    assert GRIPPERS["specialist"].pad_friction == specialist["body_friction"] == 1.0
    assert specialist["friction_combine"] == "max"


def test_flanged_mounts_put_the_arm_face_on_the_flange():
    "D sits where an arm's own flange puts it: the arm face point (in D) on the link's face, on its axis."
    from scipy.spatial.transform import Rotation

    from realm.robots.grippers import config

    for name, gripper in GRIPPERS.items():
        for mount, flange in (gripper.parameters.get("flanges") or {}).items():
            spec = config()["mounts"][mount]
            x, y, z = np.asarray(flange["arm_face_mm"], float) / 1000.0
            face_in_d = np.array([-y, x, z])  # CAD axes -> D (D x = -CAD y, D y = CAD x)
            w, qx, qy, qz = spec["quat_wxyz"]
            in_link = Rotation.from_quat([qx, qy, qz, w]).as_matrix() @ face_in_d + gripper.mount(mount)[:3, 3]
            np.testing.assert_allclose(in_link, spec["face"], atol=1e-6)
            # the arm's axis runs within 2 mm of the grasp point, across the jaws' opening direction
            assert abs(face_in_d[0] - gripper.measured["tcp"][0]) < 0.002 and abs(face_in_d[1]) < 1e-9


def test_grippers_run_on_both_engines():
    "No engine refuses a swappable gripper (unparked on Newton, 2026-11-22)."
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "realm"
    for path in ("environments/env.py", "sim/shared_scene.py", "environments/availability.py"):
        assert "require_gripper_engine" not in (root / path).read_text()


@pytest.mark.parametrize("family", ["physx", "newton"])
def test_shared_env_builds_a_gripper_robot_on_both_engines(monkeypatch, family):
    from realm.sim import launcher
    from tests.fakes import task_env as harness

    module, _ = harness.load(monkeypatch)
    monkeypatch.setattr(launcher, "_BACKEND", harness.backend_of(family))
    with pytest.raises(harness.Stop):                                      # both go on to start the simulation
        harness.construct(module, "G1/put_fruit_on_plate", robot="G1D_specialist", family=family)

