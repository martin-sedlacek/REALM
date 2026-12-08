"""The pure-numpy predicates and the TaskProgression ladder on hand-built EnvState snapshots."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import (  # noqa: E402
    CONTACT_FORCE_EPS,
    MOVE_CLOSE_DISTANCE,
    ON_TOP_Z_TOL,
    REACH_DISTANCE,
    SWITCH_TOGGLE_FRACTION,
)
from realm.environments import predicates as P  # noqa: E402
from realm.environments.spec import EnvState, ObjectState  # noqa: E402
from tests.fakes.droid_progression import TaskProgression  # noqa: E402
from tests.test_scoring_equivalence import droid_checks_only  # noqa: E402


@pytest.fixture(autouse=True)
def _droid_checks_only(monkeypatch):
    """Re-pin (P6s2b (iii)-(iv)): these pins walk the 1.x ladder stage by stage with no holds and no LIFT gate;
    DROID's holds and gate are pinned both ways in test_one_ladder."""
    droid_checks_only(monkeypatch)


def box(name, centre, extent, quat=(0, 0, 0, 1), joint_pos=None, joint_limits=None):
    c, e = np.asarray(centre, float), np.asarray(extent, float)
    return ObjectState(name=name, position=c, orientation=np.asarray(quat, float),
                       aabb_min=c - e / 2, aabb_max=c + e / 2,
                       joint_pos=joint_pos, joint_limits=joint_limits)


def state(objects, *, fingers=((1, 1, 1), (1, 1, 1)), gripper=0.5, finger_force=None, robot_force=None,
          env_contact=False, self_contact=False):
    return EnvState(objects={o.name: o for o in objects},
                    finger_positions=np.asarray(fingers, float), gripper_joint_pos=gripper,
                    ee_position=np.zeros(3), ee_orientation=np.array([0, 0, 0, 1.0]),
                    joint_pos=np.zeros(7),
                    finger_contact_force=finger_force or {}, robot_contact_force=robot_force or {},
                    robot_env_contact=env_contact, robot_self_contact=self_contact)


CUBE = [0.03] * 3
BOWL = [0.2, 0.2, 0.07]


# ------------------------------------------------------------------------------------------------
# contact
# ------------------------------------------------------------------------------------------------
def test_touching_uses_contact_force_eps():
    s = state([box("m", [0, 0, 0], CUBE)], robot_force={"m": CONTACT_FORCE_EPS * 2})
    assert P.is_touching(s, "m")
    s = state([box("m", [0, 0, 0], CUBE)], robot_force={"m": CONTACT_FORCE_EPS / 2})
    assert not P.is_touching(s, "m")
    assert not P.is_touching(s, "absent")


def test_grasping_needs_both_fingers_and_touch_and_closing():
    m = box("m", [0, 0, 0], CUBE)
    assert P.is_grasping(state([m], finger_force={"m": (1.0, 1.0)}, robot_force={"m": 2.0}), "m")
    assert not P.is_grasping(state([m], finger_force={"m": (1.0, 1.0)}, robot_force={"m": 2.0}, gripper=0.0), "m")
    assert not P.is_grasping(state([m], finger_force={"m": (1.0, 1.0)}, robot_force={"m": 2.0}, gripper=0.19), "m")
    assert not P.is_grasping(state([m], finger_force={"m": (1.0, 0.0)}, robot_force={"m": 1.0}), "m")
    assert not P.is_grasping(state([m], finger_force={"m": (1.0, 1.0)}, robot_force={}), "m")


@pytest.mark.parametrize("opened,closed", [(0.0, 0.8), (0.0245, -0.02)])
def test_closure_is_measured_in_the_closing_direction(opened, closed):
    obj = box("m", [0, 0, 0], CUBE)
    for fraction, expected in [(0.0, False), (0.24, False), (0.26, True), (1.0, True)]:
        q = opened + fraction * (closed - opened)
        s = state([obj], finger_force={"m": (1, 1)}, robot_force={"m": 2}, gripper=q)
        assert P.is_grasping(s, "m", gripper_open=opened, gripper_closed=closed) is expected


# ------------------------------------------------------------------------------------------------
# reach / motion
# ------------------------------------------------------------------------------------------------
def test_reach_by_finger_distance_or_touch_and_drawer_rule():
    m = box("m", [0.5, 0, 0], CUBE)
    near = state([m], fingers=((0.5 + REACH_DISTANCE * 0.5, 0, 0), (1, 1, 1)))
    far = state([m], fingers=((1, 1, 1), (1, 1, 1)))
    assert P.reached(near, "m", "pick")
    assert not P.reached(far, "m", "pick")
    assert P.reached(state([m], robot_force={"m": 1.0}), "m", "pick")
    # drawers: distance never counts, only touch
    assert not P.reached(near, "m", "open_drawer")
    assert P.reached(state([m], fingers=((1, 1, 1),) * 2, robot_force={"m": 1.0}), "m", "close_drawer")


def test_lift_and_distance_and_rotated():
    ref = np.array([0.5, 0.0, 0.8])
    assert P.lift_and_distance(ref + [0.06, 0, 0.02], ref, 0.05, 0.01)
    assert not P.lift_and_distance(ref + [0.06, 0, 0.0], ref, 0.05, 0.01)       # not lifted
    assert not P.lift_and_distance(ref + [0.0, 0, 0.02], ref, 0.05, 0.01)       # not moved
    q0 = [0, 0, 0, 1]
    q_yaw = Rotation.from_euler("z", 1.3).as_quat()
    q_roll = Rotation.from_euler("x", 1.3).as_quat()
    assert P.rotated(q_yaw, q0)
    assert not P.rotated(q_roll, q0)              # a roll is not a turn
    assert P.yaw_delta(q0, q_yaw) == pytest.approx(1.3)
    assert P.heading_delta(q0, q_yaw) == pytest.approx(1.3)


@pytest.mark.parametrize("roll", [0.0, np.pi / 2, np.pi, -2.0])
@pytest.mark.parametrize("start_yaw", [0.0, 0.7, -2.5])
def test_heading_ignores_roll_about_the_long_axis(roll, start_yaw):
    # A marker lying along body x: turned 90 deg on the table while rolling about its own axis.
    q0 = Rotation.from_euler("z", start_yaw)
    q1 = Rotation.from_euler("z", start_yaw + np.pi / 2) * Rotation.from_euler("x", roll)
    assert P.heading_delta(q0.as_quat(), q1.as_quat()) == pytest.approx(np.pi / 2)
    assert P.rotated(q1.as_quat(), q0.as_quat())


def test_1x_yaw_misses_a_turn_with_a_half_roll():
    q1 = (Rotation.from_euler("z", np.pi / 2) * Rotation.from_euler("x", np.pi)).as_quat()
    assert abs(P.yaw_delta([0, 0, 0, 1], q1)) == pytest.approx(0.0, abs=1e-9)
    assert P.heading_delta([0, 0, 0, 1], q1) == pytest.approx(np.pi / 2)


def test_heading_of_an_upright_object_and_a_tipped_one():
    up = Rotation.from_euler("z", 0.3)
    turned = Rotation.from_euler("z", 0.3 + 1.2)
    assert P.heading_delta(up.as_quat(), turned.as_quat()) == pytest.approx(1.2)
    assert not P.rotated(Rotation.from_euler("z", 0.3 + 0.5).as_quat(), up.as_quat())
    tilted = Rotation.from_euler("z", 1.2) * Rotation.from_euler("y", 0.4)    # tipped 23 deg, turned 69
    assert P.heading_delta([0, 0, 0, 1], tilted.as_quat()) == pytest.approx(1.2)
    wrapped = Rotation.from_euler("z", 3.0)
    assert P.heading_delta(Rotation.from_euler("z", -3.0).as_quat(), wrapped.as_quat()) == pytest.approx(6.0 - 2 * np.pi)


def test_move_close():
    s = state([box("m", [0, 0, 0], CUBE), box("t", [MOVE_CLOSE_DISTANCE * 0.9, 0, 0], BOWL)])
    assert P.move_close(s, "m", "t")
    s = state([box("m", [0, 0, 0], CUBE), box("t", [MOVE_CLOSE_DISTANCE * 1.1, 0, 0], BOWL)])
    assert not P.move_close(s, "m", "t")


# ------------------------------------------------------------------------------------------------
# spatial relations
# ------------------------------------------------------------------------------------------------
def test_on_top_tolerance_and_footprint():
    t = box("t", [0, 0, 0.5], [0.2, 0.2, 0.1])            # top at 0.55
    assert P.on_top(box("m", [0, 0, 0.55 + 0.015], CUBE), t)
    assert P.on_top(box("m", [0.09, -0.09, 0.55 + 0.015 + ON_TOP_Z_TOL * 0.9], CUBE), t)
    assert not P.on_top(box("m", [0, 0, 0.55 + 0.015 + ON_TOP_Z_TOL * 1.5], CUBE), t)   # hovering
    assert not P.on_top(box("m", [0.15, 0, 0.55 + 0.015], CUBE), t)                     # off the footprint


def test_inside_shrinks_footprint_and_checks_height():
    t = box("t", [0, 0, 0.5], BOWL)                       # z 0.465..0.535
    assert P.inside(box("m", [0, 0, 0.50], CUBE), t)
    assert P.inside(box("m", [0.085, 0, 0.50], CUBE), t)                  # within the 10 % shrink
    assert not P.inside(box("m", [0.095, 0, 0.50], CUBE), t)              # inside the AABB but in the rim band
    assert not P.inside(box("m", [0, 0, 0.60], CUBE), t)                  # above the rim
    assert not P.inside(box("m", [0, 0, 0.40], CUBE), t)                  # below the bottom


def test_joint_openness_and_toggled_on():
    sw = box("s", [0, 0, 1], [0.03, 0.06, 0.12], joint_pos=0.2, joint_limits=(-0.3, 0.3))
    assert P.joint_openness(sw) == pytest.approx(5 / 6)
    assert P.toggled_on(sw)
    sw.joint_pos = -0.3 + SWITCH_TOGGLE_FRACTION * 0.6 * 0.9
    assert not P.toggled_on(sw)
    with pytest.raises(ValueError):
        P.joint_openness(box("x", [0, 0, 0], CUBE))


# ------------------------------------------------------------------------------------------------
# the ladder
# ------------------------------------------------------------------------------------------------
def test_put_ladder_advances_in_order_and_stops_at_first_incomplete():
    bowl_c = np.array([0.5, 0.2, 0.8])
    cube_c = np.array([0.5, -0.2, 0.774])
    bowl = box("bowl", bowl_c, BOWL)
    tp = TaskProgression("put", "cube", "bowl")
    assert list(tp.stages) == ["REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE", "PLACE_INTO"]

    s0 = state([box("cube", cube_c, CUBE), bowl])
    assert tp.update(s0) == 0.0 and tp.first_incomplete_stage() == "REACH"
    assert tp.reference_captured and np.allclose(tp.mo_pos_orig, cube_c)

    grasp = dict(finger_force={"cube": (1, 1)}, robot_force={"cube": 1})
    s1 = state([box("cube", cube_c, CUBE), bowl], fingers=((cube_c + [0.02, 0, 0]), (1, 1, 1)), **grasp)
    assert tp.update(s1) == pytest.approx(0.4)          # REACH + GRASP in one step
    s2 = state([box("cube", cube_c + [0.06, 0, 0.03], CUBE), bowl], **grasp)
    assert tp.update(s2) == pytest.approx(0.6)          # LIFT_SLIGHT
    # a placed cube that was never moved close first: ladder stops at MOVE_CLOSE, PLACE_INTO not scored
    s3 = state([box("cube", bowl_c + [0, 0, 0.05], CUBE), bowl])
    assert tp.update(s3) == pytest.approx(1.0)          # MOVE_CLOSE and PLACE_INTO (inside, not grasped)
    assert tp.first_incomplete_stage() is None
    # flags are sticky
    assert tp.update(s0) == pytest.approx(1.0)
    tp.reset()
    assert tp.fraction == 0.0 and not tp.reference_captured


def test_place_into_requires_release():
    bowl_c = np.array([0.5, 0.2, 0.8])
    bowl = box("bowl", bowl_c, BOWL)
    tp = TaskProgression("put", "cube", "bowl")
    tp.reset(state([box("cube", [0.5, -0.2, 0.774], CUBE), bowl]))
    for stage in ("REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE"):
        tp.stages[stage] = True
    held = state([box("cube", bowl_c, CUBE), bowl], finger_force={"cube": (1, 1)}, robot_force={"cube": 1})
    assert tp.update(held) == pytest.approx(0.8)
    assert tp.update(state([box("cube", bowl_c, CUBE), bowl])) == pytest.approx(1.0)


def test_stack_place_onto():
    t_c = np.array([0.5, 0.2, 0.774])
    tp = TaskProgression("stack", "cube", "cube2")
    tp.reset(state([box("cube", [0.5, 0, 0.774], CUBE), box("cube2", t_c, CUBE)]))
    for stage in ("REACH", "GRASP", "LIFT_SLIGHT", "MOVE_CLOSE"):
        tp.stages[stage] = True
    on = state([box("cube", t_c + [0, 0, 0.03], CUBE), box("cube2", t_c, CUBE)])
    assert tp.update(on) == pytest.approx(1.0)


def test_push_remembers_lift():
    sw_c = np.array([0.7, 0, 1.2])
    tp = TaskProgression("push", "s", None)
    lim = (0.0, 0.3)
    s0 = state([box("s", sw_c, [0.03, 0.06, 0.12], joint_pos=0.0, joint_limits=lim)])
    tp.reset(s0)
    assert tp.update(s0) == 0.0
    touched = state([box("s", sw_c, [0.03, 0.06, 0.12], joint_pos=0.0, joint_limits=lim)], robot_force={"s": 1})
    assert tp.update(touched) == pytest.approx(2 / 3)
    toggled = state([box("s", sw_c, [0.03, 0.06, 0.12], joint_pos=0.25, joint_limits=lim)], robot_force={"s": 1})
    assert tp.update(toggled) == pytest.approx(1.0)
    # PUSH stage (not in the push rubric, but the checker is exercised): lifting poisons it
    tp2 = TaskProgression("push", "s", None)
    tp2.reset(s0)
    lifted = state([box("s", sw_c + [0, 0, 0.06], [0.03, 0.06, 0.12], joint_pos=0.0, joint_limits=lim)])
    assert not tp2.check_push(lifted) and tp2.was_lifted
    pushed = state([box("s", sw_c + [0.2, 0, 0], [0.03, 0.06, 0.12], joint_pos=0.0, joint_limits=lim)],
                   robot_force={"s": 1})
    assert not tp2.check_push(pushed)


def test_open_drawer_ladder_uses_measured_initial_openness():
    lim = (0.0, 0.3)
    ext = [0.62, 0.43, 0.55]
    c = np.array([0.66, 0, 1.03])
    tp = TaskProgression("open_drawer", "drawer", None, init_joint_openness=0.0)
    closed = state([box("drawer", c, ext, joint_pos=0.0, joint_limits=lim)])
    tp.reset(closed)
    assert tp.init_openness_fraction == 0.0
    touch = {"drawer": 1.0}
    # touch alone earns REACH only: TOUCH_AND_MOVE_JOINT needs the drawer opened while touched (since 1.5.0)
    assert tp.update(state([box("drawer", c, ext, joint_pos=0.0, joint_limits=lim)], robot_force=touch)) == pytest.approx(0.2)
    assert tp.update(state([box("drawer", c, ext, joint_pos=0.06, joint_limits=lim)], robot_force=touch)) == pytest.approx(0.6)
    assert tp.update(state([box("drawer", c, ext, joint_pos=0.29, joint_limits=lim)])) == pytest.approx(1.0)
    # REACH on drawers is touch-only: fingers next to the cabinet centre do not count
    tp2 = TaskProgression("open_drawer", "drawer", None)
    tp2.reset(closed)
    assert tp2.update(state([box("drawer", c, ext, joint_pos=0.0, joint_limits=lim)], fingers=(c, c))) == 0.0


def test_close_drawer_ladder():
    lim = (0.0, 0.3)
    ext = [0.62, 0.43, 0.55]
    c = np.array([0.66, 0, 1.03])
    tp = TaskProgression("close_drawer", "drawer", None, init_joint_openness=1.0)
    tp.reset(state([box("drawer", c, ext, joint_pos=0.3, joint_limits=lim)]))
    assert tp.init_openness_fraction == pytest.approx(1.0)
    assert tp.update(state([box("drawer", c, ext, joint_pos=0.3, joint_limits=lim)], robot_force={"drawer": 1})) == pytest.approx(0.2)
    assert tp.update(state([box("drawer", c, ext, joint_pos=0.25, joint_limits=lim)], robot_force={"drawer": 1})) == pytest.approx(0.6)
    assert tp.update(state([box("drawer", c, ext, joint_pos=0.01, joint_limits=lim)])) == pytest.approx(1.0)


def test_every_rubric_stage_has_a_checker():
    from realm.environments.env_logic import task_progressions
    tp = TaskProgression("put", "m", "t")
    for task_type, stages in task_progressions().items():
        for stage in stages:
            assert stage in tp.success_conditions, f"{task_type}: {stage}"


def test_unknown_task_type_raises():
    with pytest.raises(KeyError):
        TaskProgression("juggle", "m")


# ------------------------------------------------------------------------------------------------
# array form (the same primitives on whole waves)
# ------------------------------------------------------------------------------------------------
def test_primitives_broadcast_over_envs_and_match_the_scalar_calls():
    rng = np.random.default_rng(5)
    n = 64
    q0 = Rotation.random(n, random_state=1).as_quat()
    q1 = Rotation.random(n, random_state=2).as_quat()
    q1[::2] = (Rotation.from_euler("z", rng.uniform(-3, 3, (n // 2, 1)))
               * Rotation.from_quat(q0[::2])).as_quat()
    batch = P.heading_delta(q0, q1)
    assert batch.shape == (n,)
    np.testing.assert_array_equal(batch, [P.heading_delta(a, b) for a, b in zip(q0, q1)])
    np.testing.assert_array_equal(P.rotated(q1, q0), [P.rotated(b, a) for a, b in zip(q0, q1)])
    t_lo, t_hi = rng.uniform(-.1, 0, (n, 3)), rng.uniform(0, .1, (n, 3))
    centre = rng.uniform(-.12, .12, (n, 3))
    m_lo = centre - .01
    for fn in (P.on_top_aabb, P.inside_aabb, P.sunk_into, P.seated_in):
        np.testing.assert_array_equal(fn(m_lo, centre, t_lo, t_hi),
                                      [fn(*row) for row in zip(m_lo, centre, t_lo, t_hi)])
    fingers = rng.uniform(-.2, .2, (n, 2, 3))
    touch = rng.random(n) < .3
    np.testing.assert_array_equal(P.reach(fingers, centre, touch),
                                  [P.reach(f, c, t) for f, c, t in zip(fingers, centre, touch)])
    contacts = rng.random((n, 2)) < .6
    np.testing.assert_array_equal(P.grasping(contacts), contacts.all(axis=1))


def test_scalar_calls_return_python_scalars():
    q = Rotation.from_euler("z", 1.3).as_quat()
    assert type(P.rotated(q, [0, 0, 0, 1])) is bool
    assert type(P.heading_delta([0, 0, 0, 1], q)) is float
    assert type(P.lift_and_distance([0, 0, .1], [0, 0, 0], .05, .01)) is bool
    assert type(P.grasping([True, True], True, 0.5)) is bool
    assert type(P.within([0, 0, 0], [0, 0, .1], .2)) is bool


def test_grasp_closure_gate_is_optional():
    assert P.grasping([True, True])                                  # shared hands: contact only
    assert not P.grasping([True, False])
    assert not P.grasping([True, True], True, closure=0.2)           # DROID: closure above 0.25
    assert P.grasping([True, True], True, closure=0.3)
    assert not P.grasping([True, True], False, closure=0.3)


def test_container_variants_are_stricter_than_inside():
    t_lo, t_hi = np.array([-.1, -.1, 0.]), np.array([.1, .1, .1])
    deep = np.array([0., 0, .03])                                   # centre low in the container
    high = np.array([0., 0, .09])                                   # centre 1 cm under the rim
    for centre, sunk in ((deep, True), (high, False)):
        m_lo = centre - [.01, .01, .02]
        assert P.inside_aabb(m_lo, centre, t_lo, t_hi)
        assert P.sunk_into(m_lo, centre, t_lo, t_hi) is sunk
    # seated_strict: the bottom between the floor and the rim; rim 0 relaxes it to the top
    assert P.seated_in(np.array([0, 0, .07]), high, t_lo, t_hi)
    assert not P.seated_in(np.array([0, 0, .085]), high, t_lo, t_hi)
    assert P.seated_in(np.array([0, 0, .085]), high, t_lo, t_hi, rim=0.0)
    # 1 cm from the wall: inside the AABB, outside the wall margin
    edge = np.array([.095, 0, .03])
    assert not P.sunk_into(edge - .01, edge, t_lo, t_hi)


def test_touch_and_moved_joint_keeps_the_1x_asymmetry():
    # open_drawer: touching and not closed further by JOINT_MOVE_THRESHOLD (no motion required)
    assert P.touched_and_moved_joint(True, 0.05, 0.0, "open_drawer")
    assert not P.touched_and_moved_joint(True, 0.0, 0.0, "open_drawer")     # touch alone: not since 1.5.0
    assert not P.touched_and_moved_joint(True, 0.0, 0.05, "open_drawer")
    assert not P.touched_and_moved_joint(False, 0.5, 0.0, "open_drawer")
    # close_drawer: touching and closed by more than JOINT_MOVE_THRESHOLD
    assert not P.touched_and_moved_joint(True, 1.0, 1.0, "close_drawer")
    assert P.touched_and_moved_joint(True, 0.95, 1.0, "close_drawer")
    with pytest.raises(NotImplementedError):
        P.touched_and_moved_joint(True, 0.5, 0.0, "turn_faucet")


def test_upright_and_toggled():
    assert P.upright([0, 0, 0, 1]) and P.upright(Rotation.from_euler("x", 0.3).as_quat())
    assert not P.upright(Rotation.from_euler("x", 0.4).as_quat())     # 23 deg > 20 deg
    assert P.toggled(0.6, 0.5) and not P.toggled(0.6, 0.5, below=True)
    np.testing.assert_array_equal(P.toggled([0.4, 0.6], 0.5), [False, True])


def test_heading_delta_hands_scipy_writable_arrays(monkeypatch):
    """The container's scipy rejects read-only quaternion buffers (broadcast views); ROTATED crashed
    the DROID and shared-engine rotate experts on both engines (GPU runs, 2026-11-10)."""
    real = Rotation.from_quat

    def strict(quat, *args, **kwargs):
        if not np.asarray(quat).flags.writeable:
            raise ValueError("buffer source array is read-only")
        return real(quat, *args, **kwargs)

    monkeypatch.setattr(P.Rotation, "from_quat", strict)
    turned = Rotation.from_euler("z", 1.3).as_quat()
    assert P.heading_delta([0, 0, 0, 1.0], turned) == pytest.approx(1.3)
    assert P.rotated(np.tile(turned, (3, 1)), [0, 0, 0, 1.0]).tolist() == [True] * 3


def test_kept_upright_allows_a_turn_about_vertical_not_a_tip():
    "Upstream issue #54: a mug turned on the table stays upright; one knocked onto its side does not."
    start = Rotation.from_euler("z", 0.3).as_quat()
    turned = Rotation.from_euler("z", 0.3 + 1.5).as_quat()
    tipped = (Rotation.from_euler("x", 90, degrees=True) * Rotation.from_euler("z", 1.8)).as_quat()
    assert P.kept_upright(start, turned) and not P.kept_upright(start, tipped)
    assert P.rotated(tipped, start)          # the heading alone would have scored the knocked-over mug


def test_lift_large_scores_an_object_held_three_cm_up():
    "Upstream issue #50: the pick tasks' final stage asks for the object off the table, not a carrying height."
    from realm.config.shared import LIFT_LARGE_THRESHOLDS
    distance, height = LIFT_LARGE_THRESHOLDS
    pos0 = np.zeros(3)
    assert P.lifted_off(0.035, 0.0, [0.12, 0, 0.035], pos0, distance, height)
    assert not P.lifted_off(0.02, 0.0, [0.12, 0, 0.02], pos0, distance, height)
