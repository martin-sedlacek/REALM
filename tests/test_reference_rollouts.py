"""R5.3 reference rollouts' host logic (tooling/physics/reference_rollouts.py, reference_summary.py), no simulator.

For the ten twins at Default, seeds 1234 and 2026: every script fits the episode horizon; every command is reachable
by the Panda inside its joint limits (Franka's published DH table, tests/fakes/franka.py, solved by damped least
squares from the plan's reset posture); the grasps approach from above at a height inside the object and above its
support; put / stack release above the target; the drawers pull / push along the drawer axis; the switch press turns
its joint toward the upper limit. A kinematic dummy world (the hand tracks every command exactly, a pinched object
follows the pinch, a released one rests on what is under it, the switch and the drawers move with the tips) feeds
DROID's own scorer (``scoring.droid_scorer``): each script walks its ladder in order, holds its final stage the
required steps and succeeds inside the horizon. The cabinet's handle bar and the switch joint are pxr reads in the
container (their USD test: tests/test_reference_rollouts_usd.py); here they are stand-ins from the plan's box and the
switch's documented joint. Then the record schema and the R5.3 table.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.shared import GRIPPER_CLOSED_QPOS
from tests.fakes.franka import FRANKA_Q_MAX, FRANKA_Q_MIN, dh_frames, solve_ik
from tooling.common import TWIN_TASKS
from tooling.physics import drawer_probe as dp
from tooling.physics import reference_rollouts as rr
from tooling.physics import reference_summary as rs

SEEDS = (1234, 2026)
MAX_STEPS = 500
#: The switch's revolute joint as custom_assets/realm_switch/switch.usda documents it (file frame).
SWITCH_PIVOT, SWITCH_AXIS, SWITCH_LIMIT = (-0.013, 0.0, 0.0), (0.0, 1.0, 0.0), 0.25


def bar_stand_in(usd_path, joint):
    """The top drawer's bar in the cabinet file's frame: the file is Y-up, the drawers slide out along +Z, the bar is
    the front of the cabinet's box (3.7 cm deep), 7 cm under its top, centred across its width (the measured bar to
    2 cm: tests/test_reference_rollouts_usd.py)."""
    obj = _drawer_main()
    offset, half = np.asarray(obj.native_origin_offset, float), np.asarray(obj.native_extent, float) / 2
    hi = offset + half
    return dict(body="drawer", bar=np.array([offset[0], hi[1] - 0.07, hi[2] - 0.019]),
                bar_size=[0.15, 0.015, 0.037], axis=np.array([0.0, 0.0, 1.0]), lower_m=0.0, upper_m=0.3)


def switch_stand_in(obj):
    return dict(pivot=rr.file_to_env(obj, SWITCH_PIVOT), axis=rr.dir_to_env(obj, SWITCH_AXIS), lower=-SWITCH_LIMIT,
                upper=SWITCH_LIMIT)


@lru_cache(maxsize=None)
def _drawer_main():
    return rr.plan_specs("open_drawer", "Default", 1234, 1)[0].main_object()


@lru_cache(maxsize=None)
def _cell(task, seed):
    "(spec, hand, script, commands) of the cell's first env, with the pxr reads stood in."
    spec = rr.plan_specs(task, "Default", seed, 1)[0]
    hand = rr.Hand.at_reset(spec)
    main = spec.main_object()
    handle = joint = None
    if spec.task_type in rr.DRAWER_TYPES:
        original, dp.bar_in_file = dp.bar_in_file, bar_stand_in
        try:
            handle = rr.planned_handle(main)
        finally:
            dp.bar_in_file = original
    if spec.task_type == "push":
        joint = switch_stand_in(main)
    script = rr.script_for(spec, hand, handle=handle, joint=joint)
    return spec, hand, script, rr.expand(script, hand)


CELLS = [(task, seed) for task in TWIN_TASKS for seed in SEEDS]


def _wp(script, tag):
    return next(w for w in script.waypoints if w.tag == tag)


# ------------------------------------------------------------------------------------------------
# the scripts
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("task, seed", CELLS)
def test_every_script_fits_the_horizon_at_the_policy_rate(task, seed):
    spec, hand, script, commands = _cell(task, seed)
    assert spec.task_type in rr.TASK_TYPES and script.live == (spec.task_type in rr.DRAWER_TYPES)
    assert len(commands) <= MAX_STEPS
    assert {c.grip for c in commands} <= {rr.OPEN, rr.CLOSED}
    ee = np.array([hand.ee] + [c.ee for c in commands])
    quat = np.array([hand.quat] + [c.quat for c in commands])
    # bounded per control step (15 Hz): the grasp point moves at most STEP_M and turns at most TURN_RAD; the EE of a
    # turn swings with its lever arm
    turn = (Rotation.from_quat(quat[1:]) * Rotation.from_quat(quat[:-1]).inv()).magnitude()
    assert turn.max() <= rr.TURN_RAD + 1e-9
    assert np.linalg.norm(np.diff(ee, axis=0), axis=1).max() <= rr.STEP_M + rr.TURN_RAD * 0.2 + 1e-9
    assert commands[-1].tag == "final" and sum(c.tag == "final" for c in commands) == rr.FINAL_HOLD_STEPS


_dh_frames = dh_frames      # the DH model lives in tests/fakes/franka.py (tooling.physics.drawer_feasibility reuses it)


def test_the_ik_model_is_the_droid_ee_frame():
    "The host hand (occupancy model) at reset is the DH flange: the EE the controller commands."
    spec, hand, _, _ = _cell("put_green_block_into_bowl", 1234)
    q = spec.robot.reset_joint_pos
    _, _, flange = _dh_frames(q)
    base = np.r_[spec.robot.position[:2], spec.robot.position[2] + spec.robot.base_height]
    assert np.allclose(flange[:3, 3] + base, hand.ee, atol=1e-4)
    assert (Rotation.from_matrix(flange[:3, :3]).inv() * Rotation.from_quat(hand.quat)).magnitude() < 1e-3


@pytest.mark.parametrize("task, seed", CELLS)
def test_every_command_is_reachable_inside_the_panda_limits(task, seed):
    spec, hand, script, commands = _cell(task, seed)
    assert spec.robot.orientation == [0.0, 0.0, 0.0, 1.0] or np.allclose(spec.robot.orientation, [0, 0, 0, 1])
    base = np.r_[spec.robot.position[:2], spec.robot.position[2] + spec.robot.base_height]
    q = np.asarray(spec.robot.reset_joint_pos, float)
    worst = (0.0, 0.0, np.inf)
    for k, c in enumerate(commands):
        if k % 2 and k != len(commands) - 1:
            continue
        q, pos_err, ang_err = solve_ik(c.ee - base, Rotation.from_quat(c.quat).as_matrix(), q)
        margin = float(np.min(np.minimum(q - FRANKA_Q_MIN, np.subtract(FRANKA_Q_MAX, q))))
        worst = (max(worst[0], pos_err), max(worst[1], ang_err), min(worst[2], margin))
        assert pos_err < 2e-3 and ang_err < math.radians(1.0), (task, k, c.tag, pos_err, math.degrees(ang_err))
    assert worst[2] > 0.0, (task, worst)


GRASPED = [(t, s) for t, s in CELLS if t not in ("push_switch", "open_drawer", "close_drawer")]


@pytest.mark.parametrize("task, seed", GRASPED)
def test_grasps_approach_from_above_inside_the_object(task, seed):
    spec, hand, script, _ = _cell(task, seed)
    main = spec.main_object()
    lo, hi = rr.world_box(main)
    grasp = np.asarray(_wp(script, "descend").point)
    above = [w for w in script.waypoints if w.tag in ("high", "above")][-1]
    assert np.allclose(np.asarray(above.point)[:2], grasp[:2]) and above.point[2] >= grasp[2] + rr.APPROACH_ABOVE - 1e-9
    assert _wp(script, "descend").grip == rr.OPEN and _wp(script, "close").grip == rr.CLOSED
    assert np.allclose(_wp(script, "close").point, grasp)
    r = Rotation.from_quat(_wp(script, "descend").quat)
    assert np.allclose(r.apply(hand.pointing_local), [0.0, 0.0, -1.0], atol=1e-6)        # fingers straight down
    closing = r.apply(hand.closing_local)
    narrow = rr.horizontal_axes(main)[0][0]
    assert abs(closing @ narrow) > 1 - 1e-6                                              # across the narrow axis
    assert np.all(grasp[:2] >= lo[:2]) and np.all(grasp[:2] <= hi[:2])
    tips = grasp[2] - (rr.TIP_BEYOND_POINTS - rr.GRASP_BEYOND_POINTS)
    assert tips >= lo[2] + rr.TIP_CLEARANCE - 1e-9                                       # above the support
    pads = (tips, grasp[2] + rr.GRASP_BEYOND_POINTS)                                     # finger points to tips
    overlap = min(hi[2], pads[1]) - max(lo[2], pads[0])
    assert overlap >= min(hi[2] - lo[2] - rr.TIP_CLEARANCE, rr.OVERLAP_BELOW_TOP) - 1e-9   # the pads in the object
    assert overlap == pytest.approx(script.facts["pinch_overlap_m"])
    assert script.facts["pinch_width_m"] <= rr.MAX_PINCH_M


@pytest.mark.parametrize("task, seed", [(t, s) for t, s in CELLS if t in ("put_green_block_into_bowl",
                                                                          "put_banana_into_box", "stack_cubes")])
def test_place_releases_above_the_target(task, seed):
    spec, hand, script, _ = _cell(task, seed)
    main, target = spec.main_object(), spec.target_object()
    t_lo, t_hi = rr.world_box(target)
    m_lo, _ = rr.world_box(main)
    grasp = np.asarray(_wp(script, "descend").point)
    release = np.asarray(_wp(script, "release").point)
    assert _wp(script, "release").grip == rr.OPEN and _wp(script, "lower").grip == rr.CLOSED
    bottom = release[2] - (grasp[2] - m_lo[2])
    gap = rr.RELEASE_GAP_ONTO if spec.task_type == "stack" else rr.RELEASE_GAP_INTO
    assert bottom == pytest.approx(t_hi[2] + gap)
    centre_xy = release[:2] - (grasp[:2] - np.asarray(main.position)[:2])
    assert np.allclose(centre_xy, (t_lo[:2] + t_hi[:2]) / 2)
    assert _wp(script, "over").point[2] > t_hi[2] + (grasp[2] - m_lo[2])                 # carried above the target


@pytest.mark.parametrize("seed", SEEDS)
def test_open_drawer_pulls_the_bar_along_the_axis(seed):
    spec, hand, script, _ = _cell("open_drawer", seed)
    f = script.facts
    out, along, bar = (np.asarray(f[k]) for k in ("out", "along", "bar"))
    assert np.linalg.norm(out) == pytest.approx(1.0) and abs(out @ along) < 1e-9 and abs(out[2]) < 1e-3
    grip = np.asarray(_wp(script, "close").point)
    assert np.allclose(grip, dp.grip_point(bar, along))
    pull = np.asarray(_wp(script, "pull").point) - grip
    assert np.allclose(pull, out * f["travel_m"]) and f["travel_m"] == pytest.approx(0.3 * dp.OPEN_DONE)
    assert _wp(script, "pull").grip == rr.CLOSED and _wp(script, "release").grip == rr.OPEN
    r = Rotation.from_quat(_wp(script, "pull").quat)
    assert np.allclose(r.apply(hand.pointing_local), -out, atol=1e-6)                   # fingers into the drawer
    assert abs(r.apply(hand.closing_local)[2]) > 1 - 1e-6                                 # pads close vertically
    # the drawer slides out of the cabinet toward the robot's side of it
    assert out @ (np.r_[spec.robot.position[:2], 0.0] - np.r_[spec.main_object().position[:2], 0.0]) > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_close_drawer_pushes_the_face_along_the_axis(seed):
    spec, hand, script, _ = _cell("close_drawer", seed)
    f = script.facts
    out = np.asarray(f["out"])
    assert f["openness"] == 1.0 and f["travel_m"] == pytest.approx(0.3 * (1 - dp.CLOSE_DONE))
    push = np.asarray(_wp(script, "push").point) - np.asarray(_wp(script, "front").point)
    assert np.allclose(push / np.linalg.norm(push), -out)
    assert np.linalg.norm(push) == pytest.approx(f["travel_m"] + dp.CLOSE_FRONT_OUT)
    assert all(w.grip == rr.CLOSED for w in script.waypoints)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_switch_press_turns_its_joint_up(seed):
    spec, hand, script, _ = _cell("push_switch", seed)
    main = spec.main_object()
    f = script.facts
    assert f["torque_sign"] > 0
    assert f["press_point"][2] > main.position[2]                  # the documented upper half (switch.usda)
    n = np.asarray(f["normal"])
    assert n[0] < -0.99                                            # the face toward the robot (-x)
    r = Rotation.from_quat(_wp(script, "press").quat)
    pointing = r.apply(hand.pointing_local)
    assert np.allclose(pointing, -n * math.cos(rr.PRESS_PITCH) + [0.0, 0.0, -math.sin(rr.PRESS_PITCH)], atol=1e-6)
    assert abs(r.apply(hand.closing_local) @ f["joint_axis"]) > 1 - 1e-6        # the tips side by side along it
    tips = np.asarray(_wp(script, "press").point) + pointing * (rr.TIP_BEYOND_POINTS - rr.GRASP_BEYOND_POINTS)
    assert (np.asarray(f["press_point"]) - tips) @ n == pytest.approx(rr.PRESS_DEPTH)
    assert all(w.grip == rr.CLOSED for w in script.waypoints)


def test_a_wide_object_is_pinched_at_the_wall_with_material():
    "Wider than MAX_PINCH_M: the wall whose geometry column stands highest; without geometry the nearer wall."
    from realm.environments.spec import ObjectSpec

    obj = ObjectSpec(name="arc", role="main", position=[0.5, 0.2, 0.8], orientation=[0.0, 0.0, 0.0, 1.0],
                     bounding_box=[0.15, 0.107, 0.03], kind="primitive", primitive={"shape": "cube"})
    g = rr.grasp_for(obj, np.zeros(2))
    assert g["how"] == "wall" and g["point"][1] == pytest.approx(0.2 - (0.107 / 2 - rr.WALL_INSET))   # nearer
    far_side = np.array([[0.5 + dx, 0.2 + 0.04, 0.81] for dx in np.linspace(-0.01, 0.01, 5)])
    g = rr.grasp_for(obj, np.zeros(2), points=far_side)
    assert g["point"][1] == pytest.approx(0.2 + (0.107 / 2 - rr.WALL_INSET))
    assert np.allclose(np.abs(g["closing"]), [0.0, 1.0, 0.0])
    narrow = ObjectSpec(name="block", role="main", position=[0.5, 0.0, 0.8], orientation=[0.0, 0.0, 0.0, 1.0],
                        bounding_box=[0.03, 0.03, 0.03], kind="primitive", primitive={"shape": "cube"})
    assert rr.grasp_for(narrow, np.zeros(2))["how"] == "whole"


# ------------------------------------------------------------------------------------------------
# the dummy world
# ------------------------------------------------------------------------------------------------
OPEN_WIDTH = 0.1144          # the finger points apart with the gripper open (droid.yaml finger_offsets)
STROKE = 0.085
ROCKER_TRAVEL = 0.015        # the switch rocker's edge travel over its range (0.03 m x 0.5 rad)


class World:
    """The hand tracks each command exactly. A rigid main object pinched (gripper closing with the grasp point inside
    its box) follows the pinch, turning with the hand; released, it rests on the highest surface under it (the
    target's measured interior, else where it started). The switch turns with the tips' depth into its ON half; the
    drawer follows the pinched bar out, or the pads pushing its face in."""

    def __init__(self, spec, hand, script):
        from realm.environments.interior import interior_of

        self.spec, self.hand, self.facts = spec, hand, script.facts
        self.kind = spec.task_type
        main, target = spec.main_object(), spec.target_object()
        self.main, self.target = main, target
        self.centre = np.asarray(main.position, float)
        self.quat = np.asarray(main.orientation, float)
        self.bottom0 = rr.world_box(main)[0][2]
        self.interior = None if target is None else interior_of(target)
        self.attached = None
        self.closed_before = False
        self.openness = float(self.facts.get("openness", 0.0)) if main.articulation else None
        self.grabbed = None

    # --- the hand
    def _hand(self, c):
        r = Rotation.from_quat(c.quat)
        pointing = r.apply(self.hand.pointing_local)
        pads = c.ee + pointing * self.hand.depth
        return r, pointing, pads, r.apply(self.hand.closing_local)

    def _box(self):
        from realm.sim.frames import aabb_bounds

        lo, hi = aabb_bounds(self.centre, self.main.extent, self.quat)
        return np.asarray(lo, float), np.asarray(hi, float)

    def _rest(self):
        "The released object's bottom on the highest surface under its footprint."
        from realm.environments import interior as I
        from realm.environments import predicates as P

        lo, hi = self._box()
        floor = self.bottom0
        if self.interior is not None:
            ext, heights, _ = I.stack([self.interior])
            _, high = P.surface_under(P.footprint(np.array([[lo, hi]])), np.array([self.target.position], float),
                                      np.array([self.target.orientation], float), ext, heights)
            if np.isfinite(high[0]):
                floor = float(high[0])
        self.centre = self.centre + [0.0, 0.0, floor - lo[2]]

    def step(self, c):
        closed = c.grip < 0
        r, pointing, pads, closing = self._hand(c)
        grasp = pads + pointing * rr.GRASP_BEYOND_POINTS
        tips = pads + pointing * rr.TIP_BEYOND_POINTS
        touch, pinched, width = False, False, 0.0
        if self.kind in ("pick", "put", "stack", "rotate"):
            lo, hi = self._box()
            span = pads + pointing * np.linspace(0.0, rr.TIP_BEYOND_POINTS, 8)[:, None]   # the pads, points to tips
            inside = bool(np.any(np.all((span >= lo - 0.002) & (span <= hi + 0.002), axis=1)))
            if closed and not self.closed_before and inside:
                self.attached = (self.centre - grasp, r, Rotation.from_quat(self.quat))
            if self.attached is not None and not closed:
                self.attached = None
                self._rest()
            if self.attached is not None:
                offset, r0, q0 = self.attached
                delta = r * r0.inv()
                self.centre = grasp + delta.apply(offset)
                self.quat = (delta * q0).as_quat()
                pinched, width = True, self.facts["pinch_width_m"]
            touch = pinched or inside
        elif self.kind == "push":
            n, press = np.asarray(self.facts["normal"]), np.asarray(self.facts["press_point"])
            depth = float((press - tips) @ n)
            lateral = np.linalg.norm((tips - press) - ((tips - press) @ n) * n)
            if lateral < 0.02 and depth > -0.002:
                touch = True
                self.openness = max(self.openness, float(np.clip(depth / ROCKER_TRAVEL, 0.0, 1.0)))
        else:
            out, along, span = (np.asarray(self.facts["out"]), np.asarray(self.facts["along"]),
                                self.facts["range_m"])
            o0 = self.facts["openness"]
            bar = np.asarray(self.facts["bar"]) + out * (self.openness - o0) * span
            if self.kind == "open_drawer":
                near = np.linalg.norm(pads - dp.grip_point(bar, along)) < 0.015
                if closed and not self.closed_before and near:
                    self.grabbed = (pads.copy(), self.openness)
                if self.grabbed is not None and not closed:
                    self.grabbed = None
                if self.grabbed is not None:
                    start, o_at = self.grabbed
                    self.openness = float(np.clip(o_at + (pads - start) @ out / span, 0.0, 1.0))
                    pinched, width = True, 0.015
                touch = near or pinched
            else:
                face = dp.push_face(bar, out, along)
                ahead = float((pads - face) @ out)
                lateral = np.linalg.norm((pads - face) - ahead * out)
                if lateral < 0.03 and ahead < 0.003:
                    touch = True
                    if ahead < 0:
                        self.openness = float(np.clip(self.openness + ahead / span, 0.0, 1.0))
        self.closed_before = closed
        return self.snapshot(pads, closing, closed, touch, pinched, width)

    def snapshot(self, pads, closing, closed, touch, pinched, width):
        from realm.environments.scoring import Body, Snapshot

        frac = (1 - width / STROKE) if pinched else (1.0 if closed else 0.0)
        apart = OPEN_WIDTH - (STROKE * frac)
        fingers = np.array([pads - closing * apart / 2, pads + closing * apart / 2])
        lo, hi = self._box()
        joint = limits = None
        if self.openness is not None:
            if self.kind == "push":
                joint = np.array([-SWITCH_LIMIT + self.openness * 2 * SWITCH_LIMIT])
                limits = np.array([[-SWITCH_LIMIT, SWITCH_LIMIT]])
            else:
                joint = np.array([self.openness * self.facts["range_m"]])
                limits = np.array([[0.0, self.facts["range_m"]]])
        main = Body(self.main.name, self.centre[None], self.quat[None], lo[None], hi[None], joint, limits)
        target = None
        if self.target is not None:
            from realm.sim.frames import aabb_bounds

            t_lo, t_hi = aabb_bounds(self.target.position, self.target.extent, self.target.orientation)
            target = Body(self.target.name, np.array([self.target.position], float),
                          np.array([self.target.orientation], float), np.array([t_lo]), np.array([t_hi]))
        return Snapshot(main=main, target=target, finger_points=fingers[None],
                        finger_force=np.array([[1.0, 1.0] if pinched else [0.0, 0.0]]),
                        main_force=np.array([1.0 if touch else 0.0]), target_force=None,
                        gripper_q=np.array([GRIPPER_CLOSED_QPOS * frac]), ee_position=np.zeros((1, 3)),
                        ee_orientation=np.array([[0.0, 0.0, 0.0, 1.0]]), joint_pos=np.zeros((1, 7)),
                        env_contact=np.zeros(1, bool), self_contact=np.zeros(1, bool))


def walk(task, seed):
    "The script of the cell through the dummy world and DROID's scorer: (stage names, env_result)."
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    spec, hand, script, commands = _cell(task, seed)
    world = World(spec, hand, script)
    start = rr.Command("start", hand.ee, hand.quat, rr.OPEN)
    scorer = droid_scorer([spec.task_type], stage_lists(), [world.target is not None],
                          planned_openness=[world.openness],
                          target_interiors=None if world.interior is None else [world.interior])
    scorer.reset(world.step(start))
    stages, success, hold = [], [], []
    for c in commands:
        scorer.update(world.step(c))
        stages.append(scorer.flags()[1][0])
        success.append(bool(scorer.success()[0]))
        hold.append(int(scorer.hold[0, -1]))
    names = list(scorer.flags()[0])
    required = rr.final_hold_required(scorer.one.rules)
    zeros = np.zeros(len(commands), bool)
    return names, rr.env_result(names, np.array(stages), np.array(success), np.array(hold), required, zeros, zeros,
                                MAX_STEPS), world


@pytest.mark.parametrize("task, seed", CELLS)
def test_a_dummy_state_sequence_walks_the_ladder(task, seed):
    names, result, world = walk(task, seed)
    assert result["all_stages_seen"], (task, result["credited"])
    steps = [result["credited"][s] for s in names]
    assert steps == sorted(steps)                                    # in ladder order
    assert result["success_any"] and result["success_end"] and result["within_horizon"]
    assert result["final_hold_longest"] >= result["final_hold_required"] > 1     # the hold rule, exercised
    assert not result["faulted"]


def test_the_hold_rule_needs_consecutive_steps():
    "A final stage interrupted before its hold completes restarts (env_result counts the restarts)."
    names = ["REACH", "LIFT_LARGE"]
    stages = np.zeros((12, 2), bool)
    stages[1:, 0] = True
    stages[11:, 1] = True
    success = stages[:, 1].copy()
    hold = np.array([0, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6])
    r = rr.env_result(names, stages, success, hold, 6, np.zeros(12), np.zeros(12), MAX_STEPS)
    assert r["final_hold_restarts"] == 1 and r["final_hold_longest"] == 6 and r["first_success"] == 11
    late = rr.env_result(names, stages, success, hold, 6, np.zeros(12), np.zeros(12), 11)
    assert late["success_any"] and not late["within_horizon"]


def test_a_wave_of_mixed_task_types_reads_every_envs_own_ladder():
    """SB-VRB waves mix task types (put_green_block_into_bowl s1234: stack, pick and rotate envs in one wave). The
    scorer then has one ladder per type and ``WaveScorer.hold`` covers the first group only: the GPU record of
    q26_split_ref16 (76c8efe9) ended in "IndexError: index 7 is out of bounds for axis 1 with size 7" and carried no
    per-env result. Each env's final hold, its required steps and its own stage list come from its group."""
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    types = ["stack", "pick", "stack", "rotate", "pick"]
    ladders = stage_lists()
    scorer = droid_scorer(types, ladders, [True] * len(types))
    assert len(scorer.groups) == 3 and np.asarray(scorer.hold).shape[0] == 2      # the first group's rows only
    for rows, _key, group in scorer.groups:          # a recognisable counter per env: 10 x its row
        group.ladder.hold[:, -1] = 10 * np.asarray(rows)
    np.testing.assert_array_equal(rr.final_holds(scorer, len(types)), [0, 10, 20, 30, 40])
    required, own = rr.env_ladders(scorer, len(types))
    for rows, _key, group in scorer.groups:
        for i in rows:
            assert own[i] == list(ladders[types[i]]) == list(group.rules.stages)
            assert required[i] == rr.final_hold_required(group.rules)
    # an env is judged against its own ladder: a pick env that saw every stage of the pick ladder saw all its stages
    names = list(scorer.flags()[0])
    stages = np.zeros((len(own[1]), len(names)), bool)
    for k, stage in enumerate(own[1]):
        stages[k:, names.index(stage)] = True
    steps = len(own[1])
    zeros = np.zeros(steps)
    pick = rr.env_result(names, stages, stages[:, names.index(own[1][-1])], np.arange(steps), 1, zeros, zeros,
                         MAX_STEPS, own[1])
    assert pick["all_stages_seen"] and pick["success_any"]
    stack = rr.env_result(names, stages, stages[:, 0], np.arange(steps), 1, zeros, zeros, MAX_STEPS, own[0])
    assert not stack["all_stages_seen"]


# ------------------------------------------------------------------------------------------------
# the record and the R5.3 table
# ------------------------------------------------------------------------------------------------
def _record(task, preset, envs, names, seed=1234):
    record = rr.new_record(task, "Default", seed, len(envs), preset, MAX_STEPS)
    record["runs"]["reference"] = dict(stage_names=names, envs=envs)
    return record


def test_the_record_schema(tmp_path):
    import json

    names, result, _ = walk("pick_spoon", 1234)
    assert tuple(result) == rr.ENV_FIELDS
    record = _record("pick_spoon", "physx", [result], names)
    assert tuple(record) == rr.RECORD_FIELDS
    path = tmp_path / f"{rr.stem('pick_spoon', 'Default', 'physx', 1234, 1)}.json"
    path.write_text(json.dumps(record, default=rr._json))
    loaded = rs.load(tmp_path)
    assert len(loaded) == 1 and loaded[0]["runs"]["reference"]["envs"][0]["credited"] == result["credited"]


def test_the_r53_table_names_blockers_and_limitations(tmp_path):
    names = ["REACH", "GRASP", "LIFT_LARGE"]
    good = dict(credited={"REACH": 3, "GRASP": 40, "LIFT_LARGE": 60}, within_horizon=True, faulted=False,
                final_hold_longest=8, final_hold_required=8)
    half = dict(good, credited={"REACH": 3}, within_horizon=False)
    records = [_record("pick_spoon", "physx", [good, half], names), _record("pick_spoon", "newton", [half], names),
               _record("rotate_mug", "physx", [half], ["REACH", "GRASP", "ROTATED"])]
    head, body = rs.rows(records)
    assert head[0] == "task" and head[-1] == "blocker on PhysX / limitation on Newton"
    row = {r[0]: r for r in body}
    spoon, mug = row["pick_spoon"], row["rotate_mug"]
    assert spoon[1:5] == ["3/3", "1/2", "1/2", 0]
    assert spoon[-1] == "limitation on Newton: never seen: GRASP, LIFT_LARGE; no success inside the horizon"
    assert mug[1].startswith("1/3 (missing GRASP, ROTATED)") and mug[-1].startswith("BLOCKER on PhysX: never seen")
    assert row["open_drawer"][-1] == "PhysX not run; Newton not run"
    assert [r[0] for r in body] == list(TWIN_TASKS)


# ------------------------------------------------------------------------------------------------
# the open hand's envelope (R5.3, A-R62.3 / A-R65): tooling/physics/hand_envelope.py, synthetic colliders
# ------------------------------------------------------------------------------------------------
def _box_points(lo, hi):
    from tooling.physics import hand_envelope as he

    return he._sample_triangles(he._box_triangles(np.asarray(lo, float), np.asarray(hi, float)))


def _banana_scene():
    "put_banana_into_box Default s1234: its plan, an arc of banana points (apex toward the box), the box's box."
    from tooling.physics import hand_envelope as he

    spec = rr.plan_specs("put_banana_into_box", "Default", 1234, 1)[0]
    x = np.linspace(0.375, 0.525, 61)
    arc = np.array([[xi, 0.046 - 12.8 * (xi - 0.45) ** 2 + dy, z] for xi in x for dy in (-0.0175, 0.0, 0.0175)
                    for z in (0.7802, 0.795, 0.8094)])
    lo, hi = rr.world_box(spec.target_object())
    surfaces = [dict(name="banana", role="main", points=arc, rest_offset=0.0),
                dict(name="box", role="target", points=_box_points(lo, hi), rest_offset=0.001)]
    return spec, rr.Hand.at_reset(spec), surfaces, he


def test_the_envelope_blocks_a_hand_on_a_neighbour_and_exempts_the_pad_gap():
    """The open hand over the banana's +y wall (P1's pinch) has its outer finger in the box's collider; the same hand
    with the box moved 0.3 m away is clear; banana points between the pads never block; a rest offset counts."""
    spec, hand, surfaces, he = _banana_scene()
    boxes = he.hand_boxes(spec.robot)
    point = np.array([0.45, 0.0487, 0.8042])
    quat = hand.aim([0.0, 0.0, -1.0], [0.0, 1.0, 0.0])
    ee = hand.ee_for(point, quat)
    blocked = he.clearance(ee, quat, boxes, surfaces)
    assert not blocked["clear"] and blocked["blocking"][1] == "box"
    far = [dict(s, points=s["points"] + [0.0, 0.3, 0.0]) if s["name"] == "box" else s for s in surfaces]
    ok = he.clearance(ee, quat, boxes, far)
    assert ok["pairs"][min((k for k in ok["pairs"] if k[1] == "box"), key=lambda k: ok["pairs"][k])] > he.MARGIN_M
    gap_pose, lo, hi = he.pad_gap(boxes, he.ee_matrix(ee, quat))
    centre = (gap_pose @ np.r_[(lo + hi) / 2, 1.0])[:3]
    only_gap = [dict(name="banana", role="main", points=centre[None], rest_offset=0.0)]
    assert he.clearance(ee, quat, boxes, only_gap)["pairs"] == {}
    wall = [dict(s, rest_offset=1.0) for s in far if s["name"] == "box"]
    assert he.clearance(ee, quat, boxes, wall)["clearance_m"] < 0.0


def test_the_envelope_pinch_takes_the_clear_candidate_nearest_the_centre_of_mass():
    """Alone, the banana's pinch is the clear candidate nearest its centre of mass, and every candidate it tried that
    is nearer is not clear; with the box beside it (the open hand is 154 mm across) a chosen pinch is never one whose
    hand reaches into the box; with everything blocked it reports no clear pinch and keeps today's."""
    spec, hand, surfaces, he = _banana_scene()
    banana = surfaces[0]["points"]
    best = he.envelope_pinch(spec, hand, [surfaces[0]], points=banana)
    assert best["clear"] and best["clearance_m"] >= he.MARGIN_M and best["clear_candidates"] >= 1
    g = he.envelope_pinch(spec, hand, surfaces, points=banana)
    if g["clear"]:
        q = hand.aim([0.0, 0.0, -1.0], g["closing"])
        assert he.clearance(hand.ee_for(g["point"], q), q, he.hand_boxes(spec.robot), surfaces)["clear"]
        assert g["com_distance_m"] >= best["com_distance_m"] - 1e-9
    fence = np.array([[x, y, z] for x in np.linspace(0.3, 0.6, 31) for y in (-0.12, 0.14) for z in (0.79, 0.85, 0.95)]
                     + [[x, y, z] for x in (0.30, 0.60) for y in np.linspace(-0.12, 0.14, 27) for z in (0.79, 0.85, 0.95)])
    walled = surfaces + [dict(name="fence", role="distractor", points=fence, rest_offset=0.0),
                         dict(name="lid", role="distractor", points=np.array(
                             [[x, y, 0.86] for x in np.linspace(0.3, 0.6, 61) for y in np.linspace(-0.12, 0.14, 53)]),
                              rest_offset=0.0)]
    none = he.envelope_pinch(spec, hand, walled, points=banana)
    today = rr.grasp_for(spec.main_object(), rr._robot_xy(spec), banana)
    assert not none["clear"] and np.allclose(none["point"], today["point"]) and none["moved_m"] == 0.0


def test_the_stopped_search_chooses_what_the_full_sweep_chooses_and_the_prepared_pinch_round_trips(tmp_path):
    """A-R68: the search evaluates today's pinch, then candidates in the order of the choice (nearest the centre of
    mass, deepest first) up to SEARCH_COM_M, and stops at the first clear one: the same pinch as the full sweep
    (``keep=True``), with fewer evaluations. A prepared pinch is keyed on the env spec and the rule's constants and
    reads back as the same grasp."""
    import json

    spec, hand, surfaces, he = _banana_scene()
    banana = surfaces[0]["points"]
    alone = [surfaces[0]]
    full = he.envelope_pinch(spec, hand, alone, points=banana, keep=True)
    fast = he.envelope_pinch(spec, hand, alone, points=banana)
    np.testing.assert_allclose(fast["point"], full["point"])
    assert fast["clear"] == full["clear"] and fast["evaluated"] <= full["evaluated"]
    key = he.spec_key(spec)
    assert key == he.spec_key(spec) and key != he.spec_key(rr.plan_specs("put_banana_into_box", "Default", 1234, 2)[1])
    (tmp_path / f"{key}.json").write_text(json.dumps(he._jsonable(fast), default=str))
    back = he.cached_pinch(spec, tmp_path)
    np.testing.assert_allclose(back["point"], fast["point"])
    assert rr._pinch(spec, hand, None, back) is back
    assert he.cached_pinch(rr.plan_specs("put_banana_into_box", "Default", 1234, 2)[1], tmp_path) is None
