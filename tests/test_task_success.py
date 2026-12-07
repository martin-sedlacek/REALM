"""A task's own success test (``rubric.success``, realm/environments/ladder.py ``TaskSuccess``), host only.

1. The regions, tilt, rise and contact terms on synthetic poses against hand-computed values, both sides of each bound.
2. The ladder: the success scores the last stage at one instant, completes every stage, stays won (ever).
3. The ABC tasks: every layout declares abc_sim's evaluator over all its movers, and the shared rubric executes it.
4. ABC's own rollouts (amazon-far/abc realm_ref, beside this checkout; skipped without them): their recorded poses,
   moved into REALM's object frames through the tasks' spawn poses, score step for step as abc_sim's evaluator did.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from realm.config.io import load_yaml
from realm.environments.shared_reader import wave_facts
from realm.environments.shared_scoring import (LinkContactInputs, ObjectFacts, RobotFacts, SharedSnapshot, shared_scorer,
                                               success_sensors)
from realm.environments.ladder import Inputs, Scorer, TaskSuccess, stage_lists, task_rules
from realm.assets.registry import registry
from realm.environments.task_specs import asset_key, load_spec

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ABC_TASKS = PROJECT_ROOT / "realm/config/tasks/ABC"
#: ABC's saved rollouts (per-step body poses and success), in the ABC checkout beside this one.
ABC_EVALS = PROJECT_ROOT.parent / "abc/realm_ref/evals"


class Poses(Inputs):
    "Inputs of N rows: named poses (position, rotation matrix), target contact and finger contact per object."

    PROVIDES = frozenset({"named", "contact", "support"})

    def __init__(self, poses, touching=None, fingers=None):
        self.poses, self.touching_ = poses, touching or {}
        self.fingers = fingers or {}
        self.num_envs = len(next(iter(poses.values()))[0])

    def position(self, name):
        return self.poses[name][0]

    def rotation(self, name):
        return self.poses[name][1]

    def touches_target(self, name):
        return self.touching_.get(name, np.ones(self.num_envs, bool))

    def finger_touching(self, name):
        return self.fingers.get(name, np.zeros(self.num_envs, bool))


def _rot(n, quat_xyzw=(0, 0, 0, 1)):
    return np.repeat(Rotation.from_quat(quat_xyzw).as_matrix()[None], n, axis=0)


def _still(position, quat_xyzw=(0, 0, 0, 1)):
    "One unmoving pose per row: ``position`` (3,) or (N, 3)."
    p = np.atleast_2d(np.asarray(position, float))
    return p, _rot(len(p), quat_xyzw)


# ------------------------------------------------------------------------------------------------
# 1. The terms
# ------------------------------------------------------------------------------------------------
BIN = dict(axis=1, bottom=-0.1, top=0.2, radius=[0.1, 0.2], above_top=0.05)


def test_frustum_along_the_bins_own_axis():
    "abc_sim's bin: height along the target's y, radius from 0.1 at the bottom to 0.2 at the top, clamped beyond."
    success = TaskSuccess(dict(all=[dict(object="o", point=[0, 0, 0.5], inside=dict(target="bin", frustum=BIN))]))
    # the bin turned so its y points up (world z): bin coordinates (x, y, z) are world (x, -z, y)
    turned = Rotation.from_euler("x", 90, degrees=True).as_quat()
    bin_at = np.array([1.0, 2.0, 3.0])
    # object origins (the point sits 0.5 above each along world z, the object unrotated): bin (x, h, z)
    rows = [((0.0, 0.05, 0.0), True),             # the middle: radius 0.15 there
            ((0.149, 0.05, 0.0), True), ((0.151, 0.05, 0.0), False),
            ((0.0, -0.0999, 0.0999), True), ((0.0, -0.1001, 0.0), False),   # the floor
            ((0.0, 0.249, 0.199), True), ((0.0, 0.2501, 0.0), False),  # the rim plus above_top, radius clamped
            ((0.0, 0.24, 0.201), False)]
    world = np.array([bin_at + [x, -z, h] - [0, 0, 0.5] for (x, h, z), _ in rows])
    x = Poses(dict(o=_still(world), bin=_still(np.tile(bin_at, (len(rows), 1)), turned)))
    assert success.holds(x)[:, 0].tolist() == [ok for _, ok in rows]


def test_box_in_a_moved_frame_and_the_plate_terms():
    """abc_sim's rack: a box in a frame 0.1 below the target's origin and turned 90 deg about z; the plate's normal
    within 0.55 of horizontal, resting on the rack, no finger on it."""
    frame = dict(position=[0, 0, -0.1], orientation_xyzw=Rotation.from_euler("z", 90, degrees=True).as_quat().tolist())
    entry = dict(object="p", point=[0, 0, 0.01], inside=dict(target="rack", frame=frame, box=[[-0.2, -0.1, 0], [0.2, 0.1, 0.4]]),
                 tilt=dict(axis=[0, 0, 1], abs_max=0.55), target_contact=True, no_finger_contact=True)
    success = TaskSuccess(dict(all=[entry]))
    upright = Rotation.from_euler("x", 90, degrees=True).as_quat()   # the plate on its rim: normal horizontal
    # the frame's x is the rack's y: the box is 0.4 along the rack's y, 0.2 along its x
    point = np.array([[0.09, 0.19, 0.0], [0.11, 0.0, 0.0], [0.0, 0.21, 0.0], [0.0, 0.0, -0.101], [0.0, 0.0, 0.299]])
    origin = point - Rotation.from_quat(upright).apply([0, 0, 0.01])
    n = len(point)
    x = Poses(dict(p=_still(origin, upright), rack=_still(np.zeros((n, 3)))))
    assert success.holds(x)[:, 0].tolist() == [True, False, False, False, True]
    # the plate flat (normal up), off the rack, or touched by a finger
    flat = Poses(dict(p=_still(origin), rack=_still(np.zeros((n, 3)))))
    assert not success.holds(flat).any()
    off = np.zeros(n, bool)
    assert not success.holds(Poses(x.poses, touching=dict(p=off))).any()
    assert not success.holds(Poses(x.poses, fingers=dict(p=~off))).any()
    # tilted 56.6 deg from flat: |normal z| = cos(56.6 deg) = 0.5505 > 0.55; 56.7 deg passes
    for deg, ok in ((56.6, False), (56.7, True)):
        q = Rotation.from_euler("x", deg, degrees=True).as_quat()
        tilt = Poses(dict(p=_still(np.zeros(3), q), rack=_still([0, 0, -0.2])))
        assert success.holds(tilt)[0, 0] == ok


def test_vertical_cylinder_follows_the_targets_yaw_and_height():
    "abc_sim's mug tree: radius 0.1 about the trunk point (0.05, 0, 0) of the tree, z 0.0 to 0.3 above the tree."
    success = TaskSuccess(dict(all=[dict(object="m", inside=dict(
        target="tree", cylinder=dict(axis=[0.05, 0.0, 0.7], radius=0.1, z=[0.0, 0.3])))]))
    yaw = Rotation.from_euler("z", 90, degrees=True).as_quat()      # the trunk at tree + (0, 0.05)
    tree = np.array([1.0, 1.0, 0.5])
    mugs = np.array([[1.0, 1.05 + 0.099, 0.6], [1.0, 1.05 + 0.101, 0.6], [1.0, 1.05, 0.499], [1.0, 1.05, 0.8],
                     [1.0, 1.05, 0.801]])
    x = Poses(dict(m=_still(mugs), tree=_still(np.tile(tree, (len(mugs), 1)), yaw)))
    assert success.holds(x)[:, 0].tolist() == [True, False, False, True, False]


def test_upright_and_rest():
    "abc_sim's mug flip: the body z within acos(0.95) of up and no more than 0.03 above its height at reset."
    success = TaskSuccess(dict(all=[dict(object="m", point=[0, 0, 0.02], tilt=dict(axis=[0, 0, 1], min=0.95),
                                         rise=0.03)]))
    upside_down = Rotation.from_euler("x", 180, degrees=True).as_quat()
    success.reset(Poses(dict(m=_still([[0, 0, 0.1], [0, 0, 0.2]], upside_down))))
    # point heights at reset: 0.08 and 0.18
    assert np.allclose(success.rest_z["m"], [0.08, 0.18])
    for deg, z, ok in ((18.0, 0.08, True), (18.5, 0.08, False), (0.0, 0.08 + 0.0299 - 0.02, True),
                       (0.0, 0.08 + 0.0301 - 0.02, False)):
        q = Rotation.from_euler("y", deg, degrees=True).as_quat()
        x = Poses(dict(m=_still([[0, 0, z], [0, 0, z + 0.1]], q)))
        assert success.holds(x)[:, 0].tolist() == [ok, ok], (deg, z)
    assert not success.holds(Poses(dict(m=_still([[0, 0, 0.1], [0, 0, 0.2]], upside_down)))).any()


def test_every_entry_at_once():
    "Two objects: each entry alone does not succeed; the success is their conjunction."
    region = dict(target="t", box=[[-1, -1, -1], [1, 1, 1]])
    success = TaskSuccess(dict(all=[dict(object="a", inside=region), dict(object="b", inside=region)]))
    x = Poses(dict(a=_still([[0, 0, 0], [0, 0, 0], [2, 0, 0]]), b=_still([[0, 0, 0], [2, 0, 0], [0, 0, 0]]),
                   t=_still(np.zeros((3, 3)))))
    assert success.holds(x).tolist() == [[True, True], [True, False], [False, True]]
    assert success.names == ["a", "t", "b"] and success.inputs == frozenset({"named"})


# ------------------------------------------------------------------------------------------------
# 2. The ladder
# ------------------------------------------------------------------------------------------------
class LadderInputs(Poses):
    "Poses plus the stage checks' own inputs: nothing touched, nothing grasped."

    PROVIDES = frozenset({"named", "contact", "support", "main", "boxes", "fingers", "target"})

    def touching(self, name=None):
        return np.zeros(self.num_envs, bool)

    def grasped(self, name=None):
        return np.zeros(self.num_envs, bool)

    def finger_points(self):
        return np.full((self.num_envs, 2, 3), 9.0)

    def main_position(self):
        return self.position("a")


def test_success_completes_the_ladder_at_one_instant_and_stays():
    "put_all with a success: no REACH, no GRASP, no hold; once won, the env keeps every stage through later steps."
    stages = stage_lists()["put_all"]
    opts = dict(stage_hold_steps=dict(PLACE_ALL=15), success=dict(all=[dict(object="a", inside=dict(
        target="t", box=[[-1, -1, -1], [1, 1, 1]]))]))
    rules = task_rules("put_all", stages, opts, 30)
    assert rules.holds[stages[-1]] == 1
    assert task_rules("put_all", stages, dict(stage_hold_steps=dict(PLACE_ALL=15)), 30).holds["PLACE_ALL"] == 15
    scorer = Scorer(rules, None)
    scorer.ladder.reset(2)
    for a, won in (([[5, 0, 0], [5, 0, 0]], [False, False]), ([[0, 0, 0], [5, 0, 0]], [True, False]),
                   ([[5, 0, 0], [5, 0, 0]], [True, False])):
        scorer.bind(LadderInputs(dict(a=_still(a), t=_still(np.zeros((2, 3))))))
        done = scorer.advance()
        assert done[:, -1].tolist() == won and done.all(axis=1).tolist() == won
        assert scorer.ladder.progress().tolist() == [1.0 if w else 0.0 for w in won]


def test_tasks_without_a_success_keep_their_rules():
    "No task outside the ABC suite declares one; their rules are as before (the final hold, the stage checks)."
    declared = sorted(str(p.relative_to(PROJECT_ROOT / "realm/config/tasks"))
                      for p in (PROJECT_ROOT / "realm/config/tasks").rglob("*.yaml")
                      if "success" in ((load_yaml(p.read_text()) or {}).get("rubric") or {}))
    assert declared and all(path.startswith("ABC/") for path in declared)
    rules = task_rules("put_all", stage_lists()["put_all"], dict(placements=[]), 30)
    assert Scorer(rules, None).task_success is None and rules.holds["PLACE_ALL"] == 15


# ------------------------------------------------------------------------------------------------
# 3. The ABC tasks
# ------------------------------------------------------------------------------------------------
ABC_SPECS = sorted(ABC_TASKS.glob("*.yaml")) + sorted(ABC_TASKS.glob("seeds/*.yaml"))
EVALUATORS = {"put_plastic_bottles_in_bin": "put_bottles_in_bin", "load_plates_into_dish_rack": "dishrack_plates_in_rack",
              "turn_mug_right_side_up": "mug_flip_upright", "hang_mug_on_mug_rack": "mug_on_rack"}


class Robot:
    control_hz, rubric_trace = 30, 0
    grasp_fingers = {"left": [["lf"], ["rf"]]}


@pytest.mark.parametrize("path", ABC_SPECS, ids=lambda p: p.stem)
def test_abc_layouts_score_with_abcs_evaluator(path):
    "Every layout: abc_sim's evaluator over all its movers, no final hold, and the shared rubric executes it."
    spec = load_spec(str(path))
    task = spec["name"].split("_s")[0] if path.parent.name == "seeds" else spec["name"]
    success = spec["rubric"]["success"]
    assert success["source"] == f"abc_sim task_eval {EVALUATORS[task]}"
    movers = {o["name"] for o in spec["objects"] if not o.get("fixed_base") and o["role"] != "target"}
    assert {e["object"] for e in success["all"]} == movers
    assert "stage_hold_steps" not in spec["rubric"]
    n = 2
    contact_cols = {o["name"]: [k] for k, o in enumerate(spec["objects"])}
    rows = registry()   # the env's box frames: each object's row centre offset, no articulated root turn
    frames = {o["name"]: (tuple(rows[asset_key(o["asset"])].get("centre_offset", (0.0, 0.0, 0.0))), (1.0, 0.0, 0.0, 0.0))
              for o in spec["objects"]}
    wave = wave_facts(spec, RobotFacts(30, Robot.grasp_fingers),
                      ObjectFacts(n, contact_cols=contact_cols, box_frames=frames))
    scorer = shared_scorer(spec, wave)       # refuses a rubric it cannot execute
    assert scorer.one.rules.holds[scorer.stages[-1]] == 1
    assert set(TaskSuccess(success).names) <= {wave.main, wave.target, *wave.extra_poses}
    assert wave.success_sensors == success_sensors(spec)
    sensors = success_sensors(spec)
    if task == "load_plates_into_dish_rack":   # each plate on the rack: the main one through contact_main
        assert set(sensors) == movers - {wave.main} and set(sensors.values()) == {wave.target}
    else:
        assert sensors == {}
    # the reset: every object where the layout put it; the success reads the snapshot's poses
    pose = {o["name"]: (np.tile([*o["xy_torso"], o["centre_z_above_table"]], (n, 1)),
                        np.tile(np.asarray(o["orientation_torso_xyzw"])[[3, 0, 1, 2]], (n, 1))) for o in spec["objects"]}
    snapshot = SharedSnapshot(main_pose=pose[wave.main], target_pose=pose.get(wave.target),
                              poses=pose, supports={k: np.zeros(n, bool) for k in sensors},
                              main_contact=np.zeros((n, 1), bool),
                              contact={"lf": np.zeros((n, len(contact_cols)), bool),
                                       "rf": np.zeros((n, len(contact_cols)), bool)})
    scorer.reset(snapshot)
    values = scorer.one.task_success.holds(LinkContactInputs(snapshot, wave))
    assert values.shape == (n, len(movers))
    if task == "hang_mug_on_mug_rack" or task.startswith("put_") or task.startswith("load_"):
        assert not values.any()     # nothing starts in the bin, in the rack or on the tree


# ------------------------------------------------------------------------------------------------
# 4. ABC's own rollouts
# ------------------------------------------------------------------------------------------------
def _build_constants():
    "scripts/build_abc_scene.py's frame constants (ABC world <-> REALM torso and table)."
    spec = importlib.util.spec_from_file_location("build_abc_scene", PROJECT_ROOT / "scripts/build_abc_scene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return np.asarray(module.TORSO, float), float(module.TABLE_TOP)


def _rollouts(evals):
    root = ABC_EVALS / evals / "traj"
    if not root.is_dir():
        pytest.skip(f"no ABC rollouts at {root}")
    return sorted(root.glob("seed*.npz"), key=lambda p: int(p.stem[4:]))


def _replay(path, task):
    """(REALM's per-step verdict with contacts as ABC's success needs them, ABC's recorded per-step success).

    Each REALM object's pose is its ABC joint body's recorded pose composed with the fixed offset of the object's
    body in it, which the layout's spawn pose (REALM's frame of that body) gives at step 0."""
    torso, table_top = _build_constants()
    d = np.load(path)
    seed = int(d["seed"])
    spec = load_spec(str(ABC_TASKS / (f"seeds/{task}_s{seed}.yaml" if seed else f"{task}.yaml")))
    success = TaskSuccess(spec["rubric"]["success"])
    joints = sorted(k for k in d.files if k.startswith("pose__"))
    objects = {o["name"]: o for o in spec["objects"]}
    spawn = {name: (np.array([*objects[name]["xy_torso"], objects[name]["centre_z_above_table"] + table_top - torso[2]])
                    + torso, Rotation.from_quat(objects[name]["orientation_torso_xyzw"])) for name in success.names}
    # the ABC joint body each object hangs under: the assignment nearest the spawn poses at step 0
    rows, cols = linear_sum_assignment([[np.linalg.norm(d[j][0, :3] - spawn[name][0]) for j in joints]
                                        for name in success.names])
    poses = {}
    for row, col in zip(rows, cols):
        name, traj = success.names[row], d[joints[col]]
        spawn_p, spawn_r = spawn[name]
        joint_r0 = Rotation.from_quat(traj[0, [4, 5, 6, 3]])
        offset_r = joint_r0.inv() * spawn_r
        offset_t = joint_r0.inv().apply(spawn_p - traj[0, :3])
        rot = Rotation.from_quat(traj[:, [4, 5, 6, 3]])
        poses[name] = (traj[:, :3] + rot.apply(offset_t), (rot * offset_r).as_matrix())
    return success.holds(Poses(poses)).all(axis=1), d["success"].astype(bool)


def test_bottles_score_as_abc_scored_them():
    "Per step over ABC-DiT's 10 put-bottles rollouts: REALM's verdict is abc_sim's (float32 there: a 1e-5 m band)."
    mismatches, total, won = [], 0, 0
    for path in _rollouts("dit_ft_bottles_20k_paired_seeds0-9_traj"):
        realm, abc = _replay(path, "put_plastic_bottles_in_bin")
        total += len(abc)
        won += int(abc.any())
        mismatches += [(path.stem, int(k)) for k in np.flatnonzero(realm != abc)]
        assert realm.any() == abc.any(), path.stem
    assert won == 8 and total > 0
    assert len(mismatches) <= 2, mismatches


def test_plates_score_as_abc_scored_them_up_to_contacts():
    """ABC's rollouts carry no contacts: with every plate on the rack and no finger on it REALM's verdict is the
    geometric half of abc_sim's, which every recorded success passes."""
    for path in _rollouts("dit_ft_plates_20k_paired_seeds0-9_traj"):
        realm, abc = _replay(path, "load_plates_into_dish_rack")
        assert not (abc & ~realm).any(), (path.stem, np.flatnonzero(abc & ~realm)[:10])
