"""P6s2c2: the shared engine applies a wave's plan at one point of its reset, before the one settle (DROID's
``apply_initial_state``), and reads every draw from the plan of the wave it runs.

What is pinned here, on the host:
- the BIMANUAL planner records each moved object's resting pose in the torso frame, as task objects are given;
- the reset writes those poses as the moved objects' root poses (the spawn's frame chain), before the settle;
- V-VIEW moves the head rig to the same pose as before (the old reset-time formula, frozen below);
- V-LIGHT is authored with the build (intensity, colour, key-light turn), not edited at reset;
- B-HOBJ scales an articulated main object's task joint only (DROID's ``joint_ids``), and a reused scene applies
  the factors of the wave it runs.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.knobs import BimanualKnobs
from realm.environments import shared_planner as planner
from realm.environments.task_specs import load_spec
from realm.robots.manipulators import ROBOTS
from realm.sim import step_rules
from tests.fakes import task_env as harness
from tests.fakes.sim_data import FakeArticulation, FakeTensor

NATIVE = "G1/put_fruit_on_plate"
RESTING = {"xy_torso", "centre_z_above_table", "orientation_torso_xyzw"}


def _plan(kind, run_ids=(0, 1, 2), robot="G1D", task=NATIVE, seed=3):
    return planner.build_plan(load_spec(task), ROBOTS[robot](knobs=BimanualKnobs()), np.random.default_rng(seed),
                              list(run_ids), kind)


@pytest.mark.parametrize("robot", ["G1D", "YAM_crank_bimanual_aligned_pd_control"])
def test_vb_pose_plans_the_main_object_at_its_own_height_turned_about_the_torso_z(robot):
    plan = _plan("VB-POSE", robot=robot)
    main = next(o for o in plan["task"]["objects"] if o["role"] == "main")
    for episode in plan["episodes"]:
        assert list(episode["poses"]) == [main["name"]]
        pose = episode["poses"][main["name"]]
        assert set(pose) == RESTING
        assert pose["centre_z_above_table"] == main["centre_z_above_table"]
        turn = Rotation.from_quat(pose["orientation_torso_xyzw"]) * Rotation.from_quat(main["orientation_torso_xyzw"]).inv()
        assert np.allclose(turn.as_rotvec()[:2], 0.0, atol=1e-12)            # a turn about z only


def test_v_sc_parks_the_slot_on_the_floor_and_sets_its_model_on_the_table():
    plan = _plan("V-SC")
    robot = ROBOTS["G1D"](knobs=BimanualKnobs())
    heights = step_rules.table_heights(robot.torso_in_base(), None, {}, robot.table_z_in_torso(), robot.floor_z)
    objects = {o["name"]: o for o in plan["task"]["objects"] + plan["pool"]}
    slots = [o["name"] for o in plan["task"]["objects"] if o["role"] == "distractor"]
    for episode in plan["episodes"]:
        for name, pose in episode["poses"].items():
            assert set(pose) == RESTING
            box = objects[name]["bounding_box"][2]
            if name in slots and pose["xy_torso"][0] == planner.SLOT_PARK[0]:
                floor = heights.floor_z - heights.table_top_z + box / 2 + step_rules.FLOOR_CLEARANCE
                assert pose["centre_z_above_table"] == pytest.approx(floor, abs=1e-12) and floor < 0
                assert pose["orientation_torso_xyzw"] == objects[name]["orientation_torso_xyzw"]
            else:
                assert pose["centre_z_above_table"] == pytest.approx(box / 2 + step_rules.TABLE_CLEARANCE, abs=1e-12)


# test_the_moved_poses_carry_the_draws_of_before (c2: same rng calls as 3bb37ab's ``_place_moved``) is retired with
# A51: placement now redraws straddling and robot-cutting spots and drops pool models without a free spot, so the
# draws differ by design (485 of 5,168 native plans at seed 1234). tests/test_reset_geometry.py pins the new rules.


@pytest.fixture
def env_module(monkeypatch):
    return harness.load(monkeypatch)


def test_the_reset_writes_the_planned_poses_before_the_one_settle(monkeypatch, env_module):
    module, journal = env_module
    env, _ = harness.build(monkeypatch, module, journal, NATIVE, family="physx", run_ids=(0, 1), perturbation="VB-POSE")
    env.reset()
    apple = env.scene["obj_apple"]
    (name, _, kwargs), = [call for call in apple.calls if call[0] == "write_root_pose_to_sim_index"]
    written = np.asarray(kwargs["root_pose"])
    origins = np.asarray(env.scene.env_origins)
    for i, episode in enumerate(env.plan["episodes"]):
        expected = step_rules.placed_root_pose(episode["poses"]["apple"], env.T_base_torso, env.table_z_in_torso,
                                               env.objects["apple"].centre_offset, (1.0, 0.0, 0.0, 0.0))
        np.testing.assert_allclose(written[i], expected + np.r_[origins[i], [0.0] * 4])
    plate = env.scene["obj_plate"]
    (_, _, kwargs), = [call for call in plate.calls if call[0] == "write_root_pose_to_sim_index"]
    default = np.asarray(plate.data.default_root_pose.torch)
    np.testing.assert_array_equal(np.asarray(kwargs["root_pose"]), default + np.c_[origins, np.zeros((2, 4))])
    first_step = journal.index(("sim", "step", False))
    assert journal.index(("apple", "write_root_pose_to_sim_index")) < first_step
    assert journal.count(("sim", "step", False)) == 15 * 4                      # one 0.5 s settle, 4 substeps


def _old_native_view(left_p, left_q, right_p, right_q, camera):
    "Perturber._view at 3bb37ab for one env (world convention): the jittered left camera and the right one."
    pitch, yaw = camera["angles"]
    r0 = Rotation.from_quat(left_q)
    r = Rotation.from_euler("z", yaw) * r0 * Rotation.from_euler("y", pitch)
    p = left_p + np.asarray(camera["translation"])
    dr = r * r0.inv()
    return p, r.as_quat(), p + dr.apply(right_p - left_p), (dr * Rotation.from_quat(right_q)).as_quat()


def test_v_view_moves_the_head_rig_to_the_pose_it_had_before():
    from realm.sim.head_rig import HeadRig

    rng = np.random.default_rng(5)
    n = 3
    quats = [Rotation.random(n, random_state=k).as_quat() for k in (1, 2)]
    positions = [rng.normal(0, 0.5, (n, 3)) for _ in range(2)]
    written, sensors = {}, {}
    for key, p, q in zip(("cam_head_left", "cam_head_right"), positions, quats):
        data = SimpleNamespace(pos_w=p.view(FakeTensor), quat_w_world=q.view(FakeTensor))
        sensors[key] = SimpleNamespace(data=data, set_world_poses=lambda p, q, convention, key=key: written.update(
            {key: (np.asarray(p).copy(), np.asarray(q).copy(), convention)}))
    scene = type("Scene", (), {"__getitem__": lambda self, k: sensors[k], "keys": lambda self: sensors.keys()})()
    episodes = [SimpleNamespace(camera=dict(translation=rng.uniform(-.02, .02, 3).tolist(),
                                            angles=rng.uniform(-.08, .08, 2).tolist())) for _ in range(n)]
    faults = HeadRig().place(scene, rng.normal(0, 3, (n, 3)), episodes)
    assert not faults.any()
    for i, episode in enumerate(episodes):
        old = _old_native_view(positions[0][i], quats[0][i], positions[1][i], quats[1][i], episode.camera)
        new = [*written["cam_head_left"][:2], *written["cam_head_right"][:2]]
        for value, before in zip(new, old):
            row = value[i]
            if len(before) == 4 and np.dot(row, before) < 0:
                row = -row                                                     # the same rotation
            np.testing.assert_allclose(row, before, atol=1e-12)
    assert {convention for *_, convention in written.values()} == {"world"}


def test_v_light_is_authored_with_the_build(monkeypatch, env_module):
    module, _ = env_module
    scene_module = sys.modules["realm.sim.shared_scene"]
    lights = {}

    def studio(scale, real=False):
        lights.update(light=SimpleNamespace(spawn=SimpleNamespace(intensity=100.0 * scale, color=(1, 1, 1))),
                      key_light=SimpleNamespace(spawn=SimpleNamespace(intensity=10.0 * scale, color=(1, 1, 1)),
                                                init_state=SimpleNamespace(rot=(0.0, 0.0, 0.0, 1.0))))
        return dict(lights)

    monkeypatch.setattr(scene_module, "studio_lights", studio)
    light = dict(scale=0.5, color=[0.9, 0.8, 0.7], tilt=20.0, azimuth=1.0)
    provider = SimpleNamespace(backend=SimpleNamespace(family="physx"), light=light, room_names=[],
                               plan=dict(perturbation="V-LIGHT"), knobs=SimpleNamespace(look="studio"))
    stage = {}
    scene_module.SharedScene._add_background(provider, stage, "studio", np.eye(4), light)
    assert stage["light"].spawn.intensity == 50.0 and stage["key_light"].spawn.intensity == 5.0
    assert stage["light"].spawn.color == stage["key_light"].spawn.color == (0.9, 0.8, 0.7)
    w, x, y, z = step_rules.key_light_quat_wxyz(20.0, 1.0)
    assert stage["key_light"].init_state.rot == (x, y, z, w)


def _articulated(task_joint):
    from realm.sim.scene_object import SceneObject

    art = dict(joints={"lid_joint": dict(type="revolute"), "knob_joint": dict(type="revolute")},
               **({"openable": dict(joint=task_joint)} if task_joint else {}))
    return SceneObject("box", {"role": "main"}, "obj_box", False, "articulation", [0.05] * 3, (0, 0, 0),
                       articulated=art)


def _joint_asset(n):
    fields = dict(body_mass=np.full((n, 2), 0.3), body_inertia=np.ones((n, 2, 9)) * 1e-4)
    for attribute, *_ in step_rules_hidden().JOINT_FACTORS:
        fields[attribute] = np.full((n, 2), 2.0)
    return FakeArticulation(joint_names=["knob_joint", "lid_joint"], **fields)


def step_rules_hidden():
    from realm.sim import hidden_physics

    return hidden_physics


def _b_hobj(run_ids, seed=0):
    return SimpleNamespace(perturbation="B-HOBJ",
                           episodes=[SimpleNamespace(extra=dict(physics=dict(stiffness_scale=1.5 + i, mass_scale=2.0)))
                                     for i in run_ids])


@pytest.mark.parametrize("task_joint", ["lid_joint", None])
def test_b_hobj_scales_the_task_joint_of_an_articulated_main_object(env_module, task_joint):
    physics = sys.modules["realm.sim.shared_physics"]
    asset = _joint_asset(2)
    edits = physics.PhysicsEdits.__new__(physics.PhysicsEdits)
    edits.scene, edits.objects, edits.num_envs = {"obj_box": asset}, {"box": _articulated(task_joint)}, 2
    edits.spec = dict(objects=[dict(name="box", role="main")])
    edits.capture()
    edits.apply_plan(_b_hobj([0, 1]))
    (_, _, kwargs), = [c for c in asset.calls if c[0] == "write_joint_stiffness_to_sim_index"]
    if task_joint is None:     # no task joint named: every joint, as before
        assert "joint_ids" not in kwargs and np.asarray(kwargs["stiffness"]).shape == (2, 2)
    else:
        assert kwargs["joint_ids"] == [1] and np.asarray(kwargs["stiffness"]).ravel().tolist() == [3.0, 5.0]


def test_a_reused_scene_applies_the_factors_of_the_wave_it_runs(env_module):
    "Before P6s2c2 ``PhysicsEdits`` kept the first wave's plan, so a reused scene reapplied its B-HOBJ draws."
    physics = sys.modules["realm.sim.shared_physics"]
    asset = _joint_asset(2)
    edits = physics.PhysicsEdits.__new__(physics.PhysicsEdits)
    edits.scene, edits.objects, edits.num_envs = {"obj_box": asset}, {"box": _articulated("lid_joint")}, 2
    edits.spec = dict(objects=[dict(name="box", role="main")])
    edits.capture()
    for run_ids in ([0, 1], [2, 3]):
        asset.calls.clear()
        edits.apply_plan(_b_hobj(run_ids))
        (_, _, kwargs), = [c for c in asset.calls if c[0] == "write_joint_stiffness_to_sim_index"]
        assert np.asarray(kwargs["stiffness"]).ravel().tolist() == [2.0 * (1.5 + i) for i in run_ids]


def test_a_reused_scene_simulates_the_b_hobj_draws_its_journal_records(monkeypatch, env_module):
    """The reused-scene defect, end to end on the env: ``shared_eval`` keeps one scene for a cell's waves and only
    swaps the plan (``env.rebind(plan)``). Each wave's reset must write the mass its own journal line records; before
    P6s2c2 ``PhysicsEdits`` kept wave 1's plan, so wave 2 was simulated with wave 1's factors."""
    from realm.config.shared import MASS_CLIP_KG
    from realm.realm_logging import bimanual_plan_line
    from realm.sim.hidden_physics import scaled_mass_properties

    module, journal = env_module
    rng = np.random.default_rng(7)                       # one stream for the cell's waves, as shared_eval
    robot = ROBOTS["G1D"](knobs=BimanualKnobs())
    waves = [planner.build_plan(NATIVE, robot, rng, run_ids, "B-HOBJ", "studio") for run_ids in ([0, 1], [2, 3])]
    env, _ = harness.build(monkeypatch, module, journal, NATIVE, family="physx", run_ids=(0, 1),
                           perturbation="B-HOBJ")
    env.rebind(waves[0])
    apple = env.scene["obj_apple"]
    base_mass = np.asarray(apple.data.body_mass.torch).copy()
    base_inertia = np.asarray(apple.data.body_inertia.torch).copy()
    written = []
    for plan in waves:
        env.rebind(plan)                               # what shared_eval._run_waves does on reuse
        apple.calls.clear()
        env.reset()
        (_, _, kwargs), = [c for c in apple.calls if c[0] == "set_masses_index"]
        lines = [bimanual_plan_line(plan, i, 7, {}, NATIVE) for i in range(len(plan["episodes"]))]
        recorded = [line["plan"]["episodes"][0]["physics"]["mass_scale"] for line in lines]
        expected, _ = scaled_mass_properties(base_mass, base_inertia, recorded, [MASS_CLIP_KG] * len(recorded))
        np.testing.assert_allclose(np.asarray(kwargs["masses"]), expected)
        written.append(np.asarray(kwargs["masses"]).copy())
    assert not np.allclose(written[0], written[1])        # the two waves' draws differ, and so do the writes
