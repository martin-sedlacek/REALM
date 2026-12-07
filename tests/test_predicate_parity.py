"""Both engines score the stages they share through the one ladder (realm/environments/ladder.py).

The DROID ladder (TaskProgression on an EnvState, through DroidInputs) and the shared G1/YAM scorer (WaveScorer on a
SharedSnapshot of whole-wave arrays, through LinkContactInputs) are fed the same random scenes; every common stage
must agree, GRASP's closure term included (the scoring package, Simulation-Truth S3 / S8: both engines read box
centres, finger closure and one contact threshold). The scenes' targets are their own (unmeasured) boxes.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from realm.config.knobs import BimanualKnobs
from realm.config.shared import GRIPPER_CLOSED_QPOS
from realm.environments import predicates as P
from realm.environments.interior import box_interior
from realm.environments.shared_scoring import SharedSnapshot
from realm.environments.ladder import Reference, stage_lists
from realm.environments.spec import EnvState, ObjectState
from realm.environments.env_logic import task_progressions
from tests.fakes.droid_progression import TaskProgression
from tests.fakes.shared_rubric import reference_of, rubric_of

ROOT = Path(__file__).resolve().parents[1]
N = 400
STAGES = stage_lists()


def _rubric(task_type, n, opts=None, hinge=None, toggle=None, interiors=None):
    robot = SimpleNamespace(knobs=BimanualKnobs(), control_hz=30, grasp_fingers={"right": [["r1"], ["r2"]]},
                            finger_open_positions={"right": (0.0, 0.0)}, finger_closed_positions={"right": (1.0, 1.0)})
    art = {}
    if hinge:
        art["openable"] = hinge
    if toggle:
        art["toggle"] = toggle
    env = SimpleNamespace(num_envs=n, robot=robot, vectorized_scoring=False,
                          hand_links={"right": ["r1", "r2"]}, contact_cols={"main": [0]},
                          main_contact_n_target=1, fluid=None,
                          spec=dict(name="parity", task_type=task_type, rubric=dict(opts or {}, articulated="main"),
                                    objects=[dict(name="main", role="main"), dict(name="target", role="target")]),
                          objects={"main": dict(articulated=art)} if art else {},
                          box_frames={name: ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) for name in ("main", "target")},
                          target_interiors=interiors,
                          joint_pos=lambda *_: np.zeros(n),
                          object_pose=lambda _: (np.zeros((n, 3)), np.tile([1.0, 0, 0, 0], (n, 1))))
    rubric = rubric_of(env)
    rubric.reset(reference_of(rubric, env))
    return rubric


def _scenes(rng, n):
    """Random scenes: main near the target, boxes around both, fingers near the main object."""
    t = rng.uniform(-0.1, 0.1, (n, 3))
    text = rng.uniform(0.04, 0.2, (n, 3))
    m = t + rng.normal(0, 0.06, (n, 3))
    mext = rng.uniform(0.02, 0.08, (n, 3))
    q = Rotation.random(n, random_state=int(rng.integers(1 << 30))).as_quat()   # xyzw
    yaw = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi, (n, 1))).as_quat()
    flat = rng.random(n) < 0.5
    q[flat] = yaw[flat]
    q0 = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi, (n, 1))).as_quat()
    return dict(t=t, tlo=t - text / 2, thi=t + text / 2, m=m, mlo=m - mext / 2, mhi=m + mext / 2, q=q, q0=q0,
                m0=m - rng.normal(0, 0.06, (n, 3)), fingers=m[:, None] + rng.normal(0, 0.08, (n, 2, 3)),
                finger_contact=rng.random((n, 2)) < 0.6, openness=rng.uniform(0, 1, n),
                openness0=rng.uniform(0, 1, n), toggle=rng.uniform(0, 1, n))


def _droid_state(s, i, gripper):
    def obj(name, c, lo, hi, quat, joint=None):
        return ObjectState(name=name, position=c, orientation=quat, aabb_min=lo, aabb_max=hi,
                           joint_pos=joint, joint_limits=(0.0, 1.0) if joint is not None else None)
    mc = (s["mlo"][i] + s["mhi"][i]) / 2   # DROID positions are AABB centres
    fc = s["finger_contact"][i]
    return EnvState(objects={"m": obj("m", mc, s["mlo"][i], s["mhi"][i], s["q"][i], s["openness"][i]),
                             "t": obj("t", s["t"][i], s["tlo"][i], s["thi"][i], np.array([0, 0, 0, 1.0]))},
                    finger_positions=s["fingers"][i], gripper_joint_pos=gripper,
                    ee_position=np.zeros(3), ee_orientation=np.array([0, 0, 0, 1.0]), joint_pos=np.zeros(7),
                    finger_contact_force={"m": tuple(np.where(fc, 1.0, 0.0))},
                    robot_contact_force={"m": 1.0 if fc.any() else 0.0},
                    robot_env_contact=False, robot_self_contact=False)


def _interiors(s):
    "Each scene's target as its own box (the shared and DROID scorers' interior of an unmeasured target)."
    return tuple(box_interior(hi - lo) for lo, hi in zip(s["tlo"], s["thi"]))


def _bottom0(s):
    "The main object's box bottom at the reference pose ``m0``."
    return s["m0"][:, 2] - (s["mhi"] - s["mlo"])[:, 2] / 2


def _frame(rubric, s, openness0=None, closure=1.0):
    """The scene as the shared engine reads it (world frame, wxyz; box-centred bodies), the hand at ``closure``, and
    the reference as its reset keeps it."""
    centre = (s["mlo"] + s["mhi"]) / 2
    fc = s["finger_contact"]
    n = len(centre)
    rubric.one.reference = Reference(pos0=s["m0"], quat0=s["q0"], openness0=openness0, captured=np.ones(n, bool),
                                     was_lifted=np.zeros(n, bool), nan_openness_read=True, bottom0=_bottom0(s))
    rubric.observe(SharedSnapshot(
        main_pose=(centre, s["q"][:, [3, 0, 1, 2]]), target_pose=(s["t"], np.tile([1.0, 0, 0, 0], (n, 1))),
        finger_q={"right": np.full((n, 2), float(closure))},
        main_box=np.stack((s["mlo"], s["mhi"]), axis=1), target_box=np.stack((s["tlo"], s["thi"]), axis=1),
        contact={"r1": fc[:, :1], "r2": fc[:, 1:]}, fingers={"right": [s["fingers"][:, 0], s["fingers"][:, 1]]},
        hinge_q=s["openness"], toggle_q=s["toggle"]))


def _droid(task_type, s, i, gripper=GRIPPER_CLOSED_QPOS, init_openness=None):
    tp = TaskProgression(task_type, "m", "t", init_joint_openness=init_openness,
                         target_interior=box_interior(s["thi"][i] - s["tlo"][i]))
    tp.mo_pos_orig = s["m0"][i]
    tp.mo_rot_orig = s["q0"][i]
    tp.mo_bottom_orig = _bottom0(s)[i]
    return tp, _droid_state(s, i, gripper)


@pytest.mark.parametrize("task_type", ["pick", "put", "rotate", "stack"])
def test_common_stages_agree_between_engines(task_type):
    rng = np.random.default_rng(len(task_type))
    s = _scenes(rng, N)
    rubric = _rubric(task_type, N, interiors=_interiors(s))
    for stage in STAGES[task_type]:
        placing = stage.startswith("PLACE")      # a placement needs the hand open, a grasp closed
        _frame(rubric, s, closure=0.0 if placing else 1.0)
        batch = rubric.one.value(stage)
        droid = []
        for i in range(N):
            tp, state = _droid(task_type, s, i, gripper=0.0 if placing else GRIPPER_CLOSED_QPOS)
            droid.append(bool(tp.success_conditions[stage](state)))
        np.testing.assert_array_equal(batch, droid, err_msg=f"{task_type}: {stage}")
        assert 0 < batch.sum() < N, f"{task_type}: {stage} never varies in the fixture"


@pytest.mark.parametrize("task_type", ["open_drawer", "close_drawer"])
def test_drawer_stages_agree_between_engines(task_type):
    rng = np.random.default_rng(7)
    s = _scenes(rng, N)
    rubric = _rubric(task_type, N, hinge=dict(joint="drawer", closed=0.0, open=1.0))
    _frame(rubric, s, s["openness0"])
    for stage in STAGES[task_type]:
        batch = rubric.one.value(stage)
        droid = []
        for i in range(N):
            tp, state = _droid(task_type, s, i, init_openness=s["openness0"][i])
            droid.append(bool(tp.success_conditions[stage](state)))
        np.testing.assert_array_equal(batch, droid, err_msg=f"{task_type}: {stage}")


def test_toggled_on_agrees_when_the_threshold_is_mid_range():
    rng = np.random.default_rng(3)
    s = _scenes(rng, N)
    rubric = _rubric("push", N, toggle=dict(joint="switch", on_above=0.5))   # joint range 0..1
    _frame(rubric, s)
    s["openness"] = s["toggle"]
    droid = [bool(_droid("push", s, i)[0].check_toggled_on(_droid("push", s, i)[1])) for i in range(N)]
    np.testing.assert_array_equal(rubric.one.value("TOGGLED_ON"), droid)


def test_grasp_needs_the_closure_on_both_engines():
    "An open hand with both fingers touching grasps on neither engine; closed, both agree with the contacts."
    rng = np.random.default_rng(11)
    s = _scenes(rng, N)
    for closure, gripper in ((0.0, 0.0), (1.0, GRIPPER_CLOSED_QPOS)):
        rubric = _rubric("pick", N)
        _frame(rubric, s, closure=closure)
        shared = rubric.one.value("GRASP")
        droid = [bool(_droid("pick", s, i, gripper=gripper)[0].check_grasp(_droid("pick", s, i, gripper=gripper)[1]))
                 for i in range(N)]
        np.testing.assert_array_equal(shared, droid)
        np.testing.assert_array_equal(shared, s["finger_contact"].all(axis=1) & bool(closure))


def test_rotated_is_the_heading_change_on_both_engines():
    """A roll about the long axis is not a turn; a turn with a half roll is (heading_delta)."""
    q0 = Rotation.identity().as_quat()
    roll = Rotation.from_euler("x", 1.3).as_quat()
    turn_and_roll = (Rotation.from_euler("z", np.pi / 2) * Rotation.from_euler("x", np.pi)).as_quat()
    rubric = _rubric("rotate", 2)
    rubric.reset(SharedSnapshot(main_pose=(np.zeros((2, 3)), np.tile(q0[[3, 0, 1, 2]], (2, 1)))))
    rubric.observe(SharedSnapshot(main_pose=(np.zeros((2, 3)), np.array([roll, turn_and_roll])[:, [3, 0, 1, 2]])))
    assert rubric.one.value("ROTATED").tolist() == [False, True]
    assert P.rotated(roll, q0) is False and P.rotated(turn_and_roll, q0) is True


def test_shared_ladders_match_the_droid_ladders():
    """The one stage table's DROID task types are the ladders the DROID scorer gets."""
    shared = yaml.safe_load((ROOT / "realm/config/tasks/task_progressions.yaml").read_text())
    for task_type, stages in task_progressions().items():
        assert list(shared[task_type]) == list(stages), task_type
