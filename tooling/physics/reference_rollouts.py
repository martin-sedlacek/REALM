"""R5.3 scripted reference rollouts (GPU, measurement only): one fixed end-effector waypoint script per task type.

    ./scripts/run_apptainer.sh python -u -m tooling.physics.reference_rollouts --task put_green_block_into_bowl \
        --sim_preset physx --num_envs 16 --seed 1234 --out /logs/r15/refs
    uv run python -m tooling.physics.reference_rollouts --plan_only --out tmp/r15/refs_plan     # host: the scripts
    uv run python -m tooling.physics.reference_summary <out root>                 # host: the R5.3 table

A reference is not a policy and not ``realm/expert``: it is a probe (R1.4's pattern, ``tooling.physics.drawer_probe``)
that shows every stage of a task's ladder can be earned through physics. The plan is the planner's (``--kind``,
``--seed``, rollouts 0..N-1 of one generator), its robot switched to ``ee_absolute`` (the shipped EE controller,
commands in the robot frame through ``env.to_robot_frame``), one command per control step at the 15 Hz policy rate,
the gripper in the shipped convention (1 open, -1 closed). Nothing shipped changes; the drawers run through the
probe override of their gate (``tooling.physics.drawer_gate``: ``--allow-gated``, required for a parked task).

The waypoints are general rules over plan data, never per object (the module's host tests check them on the ten
twins):

* the hand: the EE frame, the pad point (the finger points' midpoint, ``RobotDefinition.finger_points``) and the
  closing direction at the start of the episode; a grasp point lies ``GRASP_BEYOND_POINTS`` beyond the pad point along
  the fingers;
* ``pick`` / ``put`` / ``stack`` / ``rotate``: fingers straight down, closing across the main object's narrower
  horizontal box axis; an object narrower than ``MAX_PINCH_M`` is pinched at its box centre, a wider one at the wall
  of that axis (on the GPU the wall whose geometry column stands highest, ``grasp_for(points=)``; on the host the one
  nearer the robot); the grasp height keeps the fingertips ``TIP_CLEARANCE`` above the object's bottom and the pads
  ``OVERLAP_BELOW_TOP`` into it. Then: ``pick`` lifts ``LIFT_PICK``; ``put`` / ``stack`` carry above every planned
  object in the corridor and release the object ``RELEASE_GAP_INTO`` / ``RELEASE_GAP_ONTO`` above the target's top,
  its centre over the target's box centre; ``rotate`` lifts ``LIFT_ROTATE``, turns the hand ``ROTATE_RAD`` about the
  grasp point (toward the start yaw), sets it down and releases;
* ``push`` (the switch): the hand closed, the fingers pointing into the main object's face toward the robot and
  ``PRESS_PITCH`` down, the tips pressed ``PRESS_DEPTH`` into the half of the face whose push turns the joint toward its upper limit (the
  revolute joint's axis and pivot from the main object's USD, :func:`revolute_joint`);
* ``open_drawer`` / ``close_drawer``: the R1.4 arm probe itself (``drawer_probe.arm_open`` / ``arm_close``: the bar
  and the axis read live from the cabinet USD and the engine). Its planned path (:func:`drawer_script`, the same
  target functions with the planned bar of :func:`planned_handle`) is what the host checks. The pull / push speed
  reads the cell's own data (A-R23.5): per env ``drawer_probe.cap_matched_speed`` of the driven joint's velocity
  cap as the engine delivers it after reset (:func:`delivered_caps`, B-HOBJ applied; the value the scene journal
  records), at most 0.8 of it, with the time budget from the slowest env. B-HOBJ cells run ``--rev 2 --approach
  fast`` and report FULL against the 20 % horizon margin (step 400 of 500, NOTE 109.2).

Per rollout record (``reference__<task>__<kind>__<preset>__s<seed>__n<envs>.json``): the plan's main object, the
script's facts, and per env the first step each stage was credited, success (at any step, at the end, the first
step), whether that step is inside the episode horizon (``max_steps``), the final stage's hold (steps required, the
longest run before it completed, its restarts), and faults (``Env.divergence``, non-finite reads), with the probe's
forces, finger range, contacts and arm joint margin.

VERIFY-IN-CONTAINER: ``env.reader._snapshot`` (the scorer's snapshot, as drawer_probe reads it), the main object's
geometry points (``DroidReader._scored_geometry``, prim frame at spawn scale) carried by the engine's root pose
(``root_pos_w`` / ``root_quat_w``, xyzw as drawer_probe reads body poses), ``env.reader.scorer.hold`` (the ladder's
hold counters), and :func:`revolute_joint`'s USD read (pxr).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tooling.common import TWIN_TASKS, add_preset_args, twin_config, write_json  # noqa: E402
from tooling.physics import drawer_probe as dp  # noqa: E402
from tooling.physics.drawer_gate import add_allow_gated, allow_gated  # noqa: E402

CONTROL_HZ = dp.CONTROL_HZ
OPEN, CLOSED = 1.0, -1.0
#: The task types of the ten twins, each with its script.
TASK_TYPES = ("put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer")
DRAWER_TYPES = ("open_drawer", "close_drawer")
#: Hand geometry (m). The Robotiq 2F-85 opens 85 mm; a box at most MAX_PINCH_M wide is pinched whole. The grasp point
#: and the fingertips beyond the pad point (the finger points' midpoint) along the fingers. VERIFY-IN-CONTAINER: the
#: pads' centre and the tips against franka.usd's Robotiq geometry.
MAX_PINCH_M = 0.075
GRASP_BEYOND_POINTS = 0.015
TIP_BEYOND_POINTS = 0.035
#: Grasp height: tips this far above the object's bottom, pads at least this far below its top; a wall pinch this far
#: inside the box's wall. The pads span from the finger points to the tips; an object lower than the grasp point is
#: pinched by the pads' lower part (``pinch_overlap_m``: the span inside the object's height).
TIP_CLEARANCE = 0.004
OVERLAP_BELOW_TOP = 0.015
WALL_INSET = 0.015
#: A geometry column (GPU grasp rule): points within this radius (table plane) of a candidate.
COLUMN_RADIUS = 0.01
#: Motion (m, rad, control steps): free-space and slow grasp-point steps, the hand's turn per step, settles.
STEP_M = dp.STEP_M
SLOW_STEP_M = 0.004
TURN_RAD = 0.06
SETTLE_STEPS = 5
GRIP_STEPS = dp.GRIP_STEPS
FINAL_HOLD_STEPS = int(dp.FINAL_HOLD_S * CONTROL_HZ)
#: Task motions (m, rad).
APPROACH_ABOVE = 0.10
CARRY_MARGIN = 0.05
CORRIDOR_MARGIN = 0.03
LIFT_PICK = 0.15
LIFT_ROTATE = 0.03
ROTATE_RAD = math.pi / 2
RELEASE_GAP_INTO = 0.02
RELEASE_GAP_ONTO = 0.006
PRESS_STANDOFF = 0.05
PRESS_DEPTH = 0.02
#: The press's fingers below the horizontal (rad): pointing straight into a wall at the switch's height takes the
#: Panda's wrist (joint 6) to its limit from the start posture (host IK, tests/test_reference_rollouts.py); 45 deg
#: keeps every joint 0.4 rad inside its range.
PRESS_PITCH = math.radians(45.0)


# ------------------------------------------------------------------------------------------------
# geometry from the plan
# ------------------------------------------------------------------------------------------------
def _rotation(quat_xyzw):
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(quat_xyzw, float))


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def world_box(obj) -> tuple:
    "(lo, hi) the planned object's world AABB (its extent turned by its orientation, ``frames.aabb_bounds``)."
    from realm.sim.frames import aabb_bounds

    lo, hi = aabb_bounds(obj.position, obj.extent, obj.orientation)
    return np.asarray(lo, float), np.asarray(hi, float)


def horizontal_axes(obj) -> list:
    """[(world unit vector in the table plane, box width along it)] of the object's two most horizontal box axes,
    narrower first."""
    r = _rotation(obj.orientation).as_matrix()
    order = np.argsort(np.abs(r[2, :]), kind="stable")[:2]
    axes = []
    for k in order:
        u = np.array([r[0, k], r[1, k], 0.0])
        axes.append((u / np.linalg.norm(u), float(obj.extent[k])))
    return sorted(axes, key=lambda a: a[1])


def file_to_env(obj, point) -> np.ndarray:
    "A point in the object's USD file frame (where ``native_origin_offset`` is its AABB centre) in the env frame."
    offset = np.asarray(obj.native_origin_offset or (0.0, 0.0, 0.0), float)
    return np.asarray(obj.position, float) + _rotation(obj.orientation).apply(
        np.asarray(obj.scale, float) * (np.asarray(point, float) - offset))


def dir_to_env(obj, direction) -> np.ndarray:
    "A direction of the object's USD file frame in the env frame (unit)."
    return _unit(_rotation(obj.orientation).apply(np.asarray(obj.scale, float) * np.asarray(direction, float)))


def planned_handle(obj) -> dict:
    """The driven drawer's handle bar (centre) and travel axis in the env frame at the planned openness, from the
    cabinet USD (``drawer_probe.bar_in_file``, pxr) and the plan's pose: what the arm probe reads live at reset."""
    geo = dp.bar_in_file(obj.usd_path, obj.articulation["joint"])
    span = geo["upper_m"] - geo["lower_m"]
    openness = float(obj.articulation.get("init_openness", 0.0))
    bar_file = np.asarray(geo["bar"], float) + np.asarray(geo["axis"], float) * (geo["lower_m"] + openness * span)
    return dict(bar=file_to_env(obj, bar_file), out=dir_to_env(obj, geo["axis"]), range_m=span, openness=openness,
                bar_size=list(geo["bar_size"]))


def revolute_joint(obj) -> dict:
    """The main object's revolute joint (``articulation.joint``) from its USD (pxr): pivot and axis in the env frame,
    limits (rad). VERIFY-IN-CONTAINER (pxr): body0's world transform carries the joint's local frame."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from tooling.physics.drawer_audit import _usd

    stage = Usd.Stage.Open(_usd(obj.usd_path))
    name = obj.articulation["joint"]
    prim = next(p for p in stage.Traverse() if p.GetName() == name and p.IsA(UsdPhysics.RevoluteJoint))
    joint = UsdPhysics.RevoluteJoint(prim)
    body0 = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
    world = UsdGeom.XformCache().GetLocalToWorldTransform(body0)
    local_rot = Gf.Rotation(joint.GetLocalRot0Attr().Get() or Gf.Quatf(1.0))
    axis_local = Gf.Vec3d(*[1.0 if a == joint.GetAxisAttr().Get() else 0.0 for a in "XYZ"])
    pivot = np.asarray(world.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0.0))), float)
    axis = np.asarray(world.TransformDir(local_rot.TransformDir(axis_local)), float)
    lower, upper = (math.radians(float(a.Get())) for a in (joint.GetLowerLimitAttr(), joint.GetUpperLimitAttr()))
    return dict(pivot=file_to_env(obj, pivot), axis=dir_to_env(obj, axis), lower=lower, upper=upper)


def _robot_xy(spec) -> np.ndarray:
    return np.asarray(spec.robot.position, float)[:2]


def _tops_in_corridor(spec, start, end, radius, skip=()) -> float:
    "Highest top of the planned objects (no support, none of ``skip``) whose box comes within ``radius`` of the segment."
    best = -np.inf
    samples = np.linspace(np.asarray(start, float)[:2], np.asarray(end, float)[:2], 25)
    for obj in spec.objects:
        if obj.role == "surface" or obj.name in skip or obj.extent is None:
            continue
        lo, hi = world_box(obj)
        gap = np.maximum(np.maximum(lo[:2] - samples, samples - hi[:2]), 0.0)
        if (np.linalg.norm(gap, axis=1) < radius).any():
            best = max(best, float(hi[2]))
    return best


# ------------------------------------------------------------------------------------------------
# the hand
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hand:
    """The hand at the start of the episode, env frame: the EE position and orientation (xyzw, the EE frame the
    controller commands), the pad point (the finger points' midpoint) and the closing direction (finger 0 to 1)."""

    ee: np.ndarray
    quat: np.ndarray
    pads: np.ndarray
    closing: np.ndarray

    @property
    def depth(self) -> float:
        return float(np.linalg.norm(self.pads - self.ee))

    @property
    def pointing_local(self) -> np.ndarray:
        "EE to the pads, in the EE frame (unit)."
        return _rotation(self.quat).inv().apply(_unit(self.pads - self.ee))

    @property
    def closing_local(self) -> np.ndarray:
        return _rotation(self.quat).inv().apply(_unit(self.closing))

    def ee_for(self, point, quat, beyond=GRASP_BEYOND_POINTS) -> np.ndarray:
        "The EE position that puts the point ``beyond`` past the pads at ``point`` with the hand at ``quat``."
        return np.asarray(point, float) - _rotation(quat).apply(self.pointing_local) * (self.depth + beyond)

    def point_of(self, ee, quat, beyond=GRASP_BEYOND_POINTS) -> np.ndarray:
        "Inverse of :meth:`ee_for`."
        return np.asarray(ee, float) + _rotation(quat).apply(self.pointing_local) * (self.depth + beyond)

    def aim(self, pointing, closing) -> np.ndarray:
        """The EE orientation (xyzw) with the fingers along ``pointing`` and closing along +-``closing`` (the sign
        nearer the start orientation: a two-finger pinch is symmetric)."""
        from scipy.spatial.transform import Rotation

        start = _rotation(self.quat)
        best = None
        for sign in (1.0, -1.0):
            r = Rotation.from_matrix(dp.aligned_rotation(self.pointing_local, self.closing_local, pointing,
                                                         sign * np.asarray(closing, float)))
            angle = (r * start.inv()).magnitude()
            if best is None or angle < best[0] - 1e-9:
                best = (angle, r)
        return best[1].as_quat()

    @classmethod
    def at_reset(cls, spec) -> "Hand":
        """The planned robot's hand at its reset posture (host: the occupancy model's link poses,
        ``view_setup.droid_link_poses``; the gripper open)."""
        from scipy.spatial.transform import Rotation

        from realm.environments import view_setup

        poses, _, definition = view_setup.droid_link_poses(spec.robot)
        ee = poses[definition.ee_link]
        quat = definition.ee_quat(Rotation.from_matrix(ee[:3, :3]).as_quat())
        pos = np.array([poses[link][:3, 3] for link in definition.finger_links])
        rot = np.array([Rotation.from_matrix(poses[link][:3, :3]).as_quat() for link in definition.finger_links])
        fingers = definition.finger_points(pos, rot)
        return cls(ee[:3, 3].copy(), np.asarray(quat, float), fingers.mean(axis=0), _unit(fingers[1] - fingers[0]))


# ------------------------------------------------------------------------------------------------
# waypoints and their control steps
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Waypoint:
    """A target of the script: ``point`` (env frame, ``beyond`` past the pad point along the fingers) with the hand at
    ``quat`` (xyzw) and the gripper at ``grip``, reached in steps of ``step_m`` and held ``settle`` steps."""

    tag: str
    point: tuple
    quat: tuple
    grip: float
    step_m: float = STEP_M
    settle: int = 0
    beyond: float = GRASP_BEYOND_POINTS


@dataclass
class Script:
    "A task type's waypoints for one env and what they were derived from (``facts``: JSON-ready)."

    task_type: str
    waypoints: list
    facts: dict = field(default_factory=dict)
    #: The drawers: executed live by drawer_probe's arm; the waypoints are its planned path.
    live: bool = False


@dataclass(frozen=True)
class Command:
    "One control step's command: the EE position and orientation (env frame, xyzw) and the gripper."

    tag: str
    ee: np.ndarray
    quat: np.ndarray
    grip: float


def expand(script: Script, hand: Hand) -> list:
    """The script's control steps from the start pose (gripper open, as the warm-up ends): a gripper change first
    holds ``GRIP_STEPS`` at the current pose; a move interpolates the waypoint's point linearly and the orientation by
    slerp (so a turn turns about the point), at most ``step_m`` and ``TURN_RAD`` per step; then ``settle`` holds."""
    from scipy.spatial.transform import Slerp

    ee, quat, grip = np.asarray(hand.ee, float), np.asarray(hand.quat, float), OPEN
    out = []
    for wp in script.waypoints:
        if wp.grip != grip:
            grip = wp.grip
            out += [Command(f"{wp.tag}:grip", ee, quat, grip)] * GRIP_STEPS
        start = hand.point_of(ee, quat, wp.beyond)
        target_q = np.asarray(wp.quat, float)
        r0, r1 = _rotation(quat), _rotation(target_q)
        angle = (r1 * r0.inv()).magnitude()
        dist = float(np.linalg.norm(np.asarray(wp.point, float) - start))
        n = max(1, math.ceil(round(dist / wp.step_m, 9)), math.ceil(round(angle / TURN_RAD, 9)))
        if dist < 1e-9 and angle < 1e-9:
            n = 0
        if n:
            slerp = Slerp([0.0, 1.0], _rotation(np.stack([quat, target_q])))
            for k in range(1, n + 1):
                f = k / n
                q = slerp(f).as_quat()
                point = start + f * (np.asarray(wp.point, float) - start)
                out.append(Command(wp.tag, hand.ee_for(point, q, wp.beyond), q, grip))
            ee, quat = out[-1].ee, out[-1].quat
        out += [Command(f"{wp.tag}:settle", ee, quat, grip)] * wp.settle
    out += [Command("final", ee, quat, grip)] * FINAL_HOLD_STEPS
    return out


# ------------------------------------------------------------------------------------------------
# the scripts
# ------------------------------------------------------------------------------------------------
def grasp_for(obj, robot_xy, points=None) -> dict:
    """Where the hand pinches ``obj`` (fingers down): the grasp point, the closing direction, the width across and
    how (``whole``: an object at most ``MAX_PINCH_M`` across its narrower horizontal axis, at its box centre; ``wall``:
    a wider one, at that axis' wall, ``WALL_INSET`` inside). ``points``: the object's geometry (env frame, (P, 3)):
    of the walls the one whose column stands highest; without them, the one nearer ``robot_xy``. The height keeps
    the tips ``TIP_CLEARANCE`` above the bottom and the pads ``OVERLAP_BELOW_TOP`` below the column's top."""
    (narrow, width), (wide, length) = horizontal_axes(obj)
    lo, hi = world_box(obj)
    centre = np.asarray(obj.position, float)
    if width <= MAX_PINCH_M:
        how, candidates = "whole", [centre]
    else:
        how = "wall"
        candidates = [centre + s * narrow * (width / 2 - WALL_INSET) for s in (1.0, -1.0)]
        candidates.sort(key=lambda c: float(np.linalg.norm(c[:2] - robot_xy)))
    tops = [float(hi[2])] * len(candidates)
    if points is not None and len(points):
        pts = np.asarray(points, float)
        tops = []
        for c in candidates:
            near = np.linalg.norm(pts[:, :2] - c[:2], axis=1) <= COLUMN_RADIUS
            tops.append(float(pts[near, 2].max()) if near.any() else -np.inf)
    k = int(np.argmax(tops))   # first maximum: the nearer wall on a tie
    top = tops[k] if np.isfinite(tops[k]) else float(hi[2])
    low = float(lo[2]) + TIP_CLEARANCE + (TIP_BEYOND_POINTS - GRASP_BEYOND_POINTS)
    z = max(low, min(float(centre[2]), top - OVERLAP_BELOW_TOP))
    point = np.array([candidates[k][0], candidates[k][1], z])
    overlap = min(top, z + GRASP_BEYOND_POINTS) - max(float(lo[2]), z - (TIP_BEYOND_POINTS - GRASP_BEYOND_POINTS))
    return dict(point=point, closing=narrow, width=width if how == "whole" else 2 * WALL_INSET, how=how,
                box_width=width, top=top, bottom=float(lo[2]), overlap=overlap)


def _grasp_waypoints(spec, hand, grasp, quat) -> list:
    "Above the grasp (high enough to clear the corridor from the start), down slowly, close."
    start = hand.pads
    clear = _tops_in_corridor(spec, start, grasp["point"], CORRIDOR_MARGIN, skip=(spec.main_object().name,))
    above = grasp["point"] + [0.0, 0.0, APPROACH_ABOVE]
    high = above.copy()
    high[2] = max(above[2], clear + CARRY_MARGIN + (grasp["point"][2] - grasp["bottom"]))
    out = [Waypoint("high", tuple(high), tuple(quat), OPEN)]
    if high[2] > above[2] + 1e-9:
        out.append(Waypoint("above", tuple(above), tuple(quat), OPEN))
    out += [Waypoint("descend", tuple(grasp["point"]), tuple(quat), OPEN, step_m=SLOW_STEP_M, settle=SETTLE_STEPS),
            Waypoint("close", tuple(grasp["point"]), tuple(quat), CLOSED, settle=SETTLE_STEPS)]
    return out


def _facts(grasp, quat, **more) -> dict:
    envelope = {k: grasp[k] for k in ("clear", "clearance_m", "blocking", "com_distance_m", "moved_m", "candidates",
                                      "clear_candidates", "source", "best_blocked") if k in grasp}
    return dict(grasp_point=grasp["point"].tolist(), closing=grasp["closing"].tolist(), pinch=grasp["how"],
                pinch_width_m=grasp["width"], box_width_m=grasp["box_width"], pinch_overlap_m=grasp["overlap"],
                quat=list(map(float, quat)), **({"envelope": envelope} if envelope else {}), **more)


def _pinch(spec, hand, points=None, surfaces=None) -> dict:
    """The main object's pinch: ``grasp_for`` as shipped, or with the scene's delivered colliders (``surfaces``,
    ``hand_envelope.object_surfaces``) the open hand's envelope rule (``hand_envelope.envelope_pinch``)."""
    if surfaces is None:
        return grasp_for(spec.main_object(), _robot_xy(spec), points)
    if isinstance(surfaces, dict) and "point" in surfaces:      # a prepared pinch (hand_envelope.cached_pinch)
        return surfaces
    from tooling.physics import hand_envelope as he

    return he.envelope_pinch(spec, hand, surfaces, points=points)


def pick_script(spec, hand, points=None, surfaces=None) -> Script:
    grasp = _pinch(spec, hand, points, surfaces)
    quat = hand.aim([0.0, 0.0, -1.0], grasp["closing"])
    lift = grasp["point"] + [0.0, 0.0, LIFT_PICK]
    wps = _grasp_waypoints(spec, hand, grasp, quat) + [Waypoint("lift", tuple(lift), tuple(quat), CLOSED,
                                                                settle=SETTLE_STEPS)]
    return Script(spec.task_type, wps, _facts(grasp, quat, lift_m=LIFT_PICK))


def place_script(spec, hand, points=None, surfaces=None) -> Script:
    "put / stack: grasp, carry above the corridor, release above the target's top, the main's centre over its centre."
    main, target = spec.main_object(), spec.target_object()
    if target is None:
        raise ValueError(f"{spec.task_type}: the reference needs a target")
    grasp = _pinch(spec, hand, points, surfaces)
    quat = hand.aim([0.0, 0.0, -1.0], grasp["closing"])
    t_lo, t_hi = world_box(target)
    m_lo, m_hi = world_box(main)
    below = grasp["point"][2] - m_lo[2]                        # grasp point above the main's bottom
    offset = grasp["point"][:2] - np.asarray(main.position, float)[:2]
    drop_xy = (t_lo[:2] + t_hi[:2]) / 2 + offset
    gap = RELEASE_GAP_ONTO if spec.task_type == "stack" else RELEASE_GAP_INTO
    release = np.r_[drop_xy, t_hi[2] + gap + below]
    clear = _tops_in_corridor(spec, grasp["point"], release, CORRIDOR_MARGIN + float(np.linalg.norm(m_hi - m_lo)) / 2,
                              skip=(main.name,))
    carry_z = max(clear, float(t_hi[2]), float(m_hi[2])) + CARRY_MARGIN + below
    carry = np.r_[grasp["point"][:2], carry_z]
    over = np.r_[drop_xy, carry_z]
    wps = _grasp_waypoints(spec, hand, grasp, quat) + [
        Waypoint("lift", tuple(carry), tuple(quat), CLOSED),
        Waypoint("over", tuple(over), tuple(quat), CLOSED, settle=SETTLE_STEPS),
        Waypoint("lower", tuple(release), tuple(quat), CLOSED, step_m=SLOW_STEP_M, settle=SETTLE_STEPS),
        Waypoint("release", tuple(release), tuple(quat), OPEN, settle=SETTLE_STEPS),
        Waypoint("retreat", tuple(release + [0.0, 0.0, APPROACH_ABOVE]), tuple(quat), OPEN)]
    return Script(spec.task_type, wps, _facts(grasp, quat, release_point=release.tolist(), carry_z=float(carry_z),
                                              target_top=float(t_hi[2]), release_gap_m=gap))


def rotate_script(spec, hand, points=None, surfaces=None) -> Script:
    """rotate: grasp, lift, turn the hand ``ROTATE_RAD`` about the grasp point (the direction back toward the start
    yaw), set down, release, retreat."""
    from scipy.spatial.transform import Rotation

    grasp = _pinch(spec, hand, points, surfaces)
    quat = hand.aim([0.0, 0.0, -1.0], grasp["closing"])
    yaw_start = math.atan2(hand.closing[1], hand.closing[0])
    closing = _rotation(quat).apply(hand.closing_local)
    delta = (math.atan2(closing[1], closing[0]) - yaw_start + math.pi) % (2 * math.pi) - math.pi
    sign = -1.0 if delta > 0 else 1.0
    turned = (Rotation.from_rotvec([0.0, 0.0, sign * ROTATE_RAD]) * _rotation(quat)).as_quat()
    up = grasp["point"] + [0.0, 0.0, LIFT_ROTATE]
    down = grasp["point"] + [0.0, 0.0, 0.003]
    wps = _grasp_waypoints(spec, hand, grasp, quat) + [
        Waypoint("lift", tuple(up), tuple(quat), CLOSED),
        Waypoint("turn", tuple(up), tuple(turned), CLOSED, settle=SETTLE_STEPS),
        Waypoint("set_down", tuple(down), tuple(turned), CLOSED, step_m=SLOW_STEP_M, settle=SETTLE_STEPS),
        Waypoint("release", tuple(down), tuple(turned), OPEN, settle=SETTLE_STEPS),
        Waypoint("retreat", tuple(down + [0.0, 0.0, APPROACH_ABOVE]), tuple(turned), OPEN)]
    return Script(spec.task_type, wps, _facts(grasp, quat, turn_rad=sign * ROTATE_RAD))


def press_target(obj, joint, robot_xy) -> dict:
    """The switch press: the main box's face toward the robot (outward normal ``normal``) and the point on it, an
    eighth of the face across the joint axis off its centre (inside the half a rocker spans), on the side whose push (along -``normal``) turns the
    revolute ``joint`` (pivot, axis: :func:`revolute_joint`) toward its upper limit."""
    r = _rotation(obj.orientation).as_matrix()
    centre = np.asarray(obj.position, float)
    toward = np.r_[_unit(np.r_[robot_xy - centre[:2]]), 0.0]
    k = int(np.argmax(np.abs(toward @ r)))
    normal = r[:, k] * np.sign(toward @ r[:, k])
    face = centre + normal * float(obj.extent[k]) / 2
    across = np.cross(np.asarray(joint["axis"], float), normal)
    across = _unit(across)
    span = float(np.abs(across @ r) @ np.asarray(obj.extent, float))
    best = None
    for s in (1.0, -1.0):
        p = face + s * across * span / 8
        torque = float(np.cross(p - np.asarray(joint["pivot"], float), -normal) @ np.asarray(joint["axis"], float))
        if best is None or torque > best[0]:
            best = (torque, p)
    return dict(point=best[1], normal=normal, torque_sign=float(np.sign(best[0])), axis=list(map(float, joint["axis"])))


def push_script(spec, hand, joint=None) -> Script:
    """push (the switch): close the hand, fingers into the face (``PRESS_PITCH`` down), the tips pressed ``PRESS_DEPTH``
    into the ON half along the face's normal, back out."""
    main = spec.main_object()
    if not main.articulation:
        raise ValueError("push: the reference presses a jointed main object (articulation.joint)")
    joint = revolute_joint(main) if joint is None else joint
    press = press_target(main, joint, _robot_xy(spec))
    n = press["normal"]
    pointing = -n * math.cos(PRESS_PITCH) + np.array([0.0, 0.0, -1.0]) * math.sin(PRESS_PITCH)
    quat = hand.aim(pointing, np.asarray(joint["axis"], float))
    tip = pointing * (TIP_BEYOND_POINTS - GRASP_BEYOND_POINTS)       # the tips from the grasp point
    front = press["point"] - tip + n * PRESS_STANDOFF
    pressed = press["point"] - tip - n * PRESS_DEPTH
    wps = [Waypoint("close_hand", tuple(hand.point_of(hand.ee, hand.quat)), tuple(hand.quat), CLOSED),
           Waypoint("front", tuple(front), tuple(quat), CLOSED, settle=SETTLE_STEPS),
           Waypoint("press", tuple(pressed), tuple(quat), CLOSED, step_m=SLOW_STEP_M / 2, settle=2 * SETTLE_STEPS),
           Waypoint("retreat", tuple(front), tuple(quat), CLOSED)]
    return Script(spec.task_type, wps, dict(press_point=press["point"].tolist(), normal=n.tolist(),
                                            pointing=pointing.tolist(),
                                            torque_sign=press["torque_sign"], quat=list(map(float, quat)),
                                            joint_axis=press["axis"]))


def drawer_script(spec, hand, handle=None) -> Script:
    """The drawers' planned path: drawer_probe's arm (``arm_open`` / ``arm_close``) on the planned bar
    (:func:`planned_handle`), through the same target functions, the pull / push the planned travel. At run time the
    probe follows the live bar instead (force-limited lead, regrasps)."""
    main = spec.main_object()
    handle = planned_handle(main) if handle is None else handle
    bar, out = np.asarray(handle["bar"], float), _unit(handle["out"])
    along = dp.bar_axis(out, bar)
    up = np.array([0.0, 0.0, 1.0])
    start = tuple(hand.quat)
    if spec.task_type == "open_drawer":
        pinch = hand.aim(-out, up)
        grip = dp.grip_point(bar, along)
        travel = handle["range_m"] * max(0.0, dp.OPEN_DONE - handle["openness"])
        above_ee = grip + out * dp.OPEN_ABOVE_OUT + up * dp.OPEN_ABOVE_UP
        wps = [Waypoint("above", tuple(hand.point_of(above_ee, start, 0.0)), start, OPEN, beyond=0.0),
               Waypoint("turn", tuple(hand.point_of(above_ee, pinch, 0.0)), tuple(pinch), OPEN, beyond=0.0),
               Waypoint("front_high", tuple(grip + out * dp.OPEN_FRONT_OUT + up * dp.OPEN_FRONT_UP), tuple(pinch),
                        OPEN, beyond=0.0),
               Waypoint("front", tuple(grip + out * dp.OPEN_FRONT_OUT), tuple(pinch), OPEN, step_m=0.006,
                        beyond=0.0),
               Waypoint("approach", tuple(grip), tuple(pinch), OPEN, step_m=dp.APPROACH_STEP, beyond=0.0),
               Waypoint("close", tuple(grip), tuple(pinch), CLOSED, beyond=0.0),
               Waypoint("pull", tuple(grip + out * travel), tuple(pinch), CLOSED, step_m=dp.PULL_STEP * 4,
                        beyond=0.0),
               Waypoint("release", tuple(grip + out * travel), tuple(pinch), OPEN, beyond=0.0),
               Waypoint("retreat", tuple(grip + out * (travel + dp.OPEN_RETREAT_OUT) + up * dp.RETREAT_UP),
                        tuple(pinch), OPEN, beyond=0.0)]
        facts = dict(bar=bar.tolist(), out=out.tolist(), along=along.tolist(), travel_m=travel, quat=list(pinch))
    else:
        face = dp.push_face(bar, out, along)
        travel = handle["range_m"] * max(0.0, handle["openness"] - dp.CLOSE_DONE)
        wps = [Waypoint("close_hand", tuple(hand.pads), start, CLOSED, beyond=0.0),
               Waypoint("above", tuple(face + out * dp.CLOSE_FRONT_OUT + up * dp.CLOSE_FRONT_UP), start, CLOSED,
                        beyond=0.0),
               Waypoint("front", tuple(face + out * dp.CLOSE_FRONT_OUT), start, CLOSED, step_m=0.006, beyond=0.0),
               Waypoint("push", tuple(face - out * travel), start, CLOSED, step_m=dp.PUSH_STEP * 3, beyond=0.0),
               Waypoint("retreat", tuple(face - out * travel + out * dp.CLOSE_RETREAT_OUT + up * dp.RETREAT_UP),
                        start, CLOSED, beyond=0.0)]
        facts = dict(bar=bar.tolist(), out=out.tolist(), along=along.tolist(), face=face.tolist(), travel_m=travel,
                     quat=list(start))
    facts.update(range_m=handle["range_m"], openness=handle["openness"])
    return Script(spec.task_type, wps, facts, live=True)


def delivered_caps(drawer) -> list:
    """Per env, after reset: the driven joint's velocity cap as the engine delivers it (B-HOBJ applied), m/s. The
    reference pulls / pushes at :func:`drawer_probe.cap_matched_speed` of it, its budget from the slowest env."""
    return [float(dp._np(hd.asset.data.joint_vel_limits)[hd.inst, j])
            for hd, j in zip(drawer.handles, drawer.joint_ids)]


def script_for(spec, hand, *, points=None, handle=None, joint=None, surfaces=None) -> Script:
    """The reference script of ``spec``'s task type (``points`` / ``handle`` / ``joint``: what the GPU reads instead;
    ``surfaces``: the scene's delivered colliders, which choose the pinch by the open hand's envelope)."""
    kind = spec.task_type
    if kind == "pick":
        return pick_script(spec, hand, points, surfaces)
    if kind in ("put", "stack"):
        return place_script(spec, hand, points, surfaces)
    if kind == "rotate":
        return rotate_script(spec, hand, points, surfaces)
    if kind == "push":
        return push_script(spec, hand, joint)
    if kind in DRAWER_TYPES:
        return drawer_script(spec, hand, handle)
    raise NotImplementedError(f"no reference script for task type {kind!r}")


# ------------------------------------------------------------------------------------------------
# the record
# ------------------------------------------------------------------------------------------------
#: Per-env fields every reference record carries (``tests/test_reference_rollouts.py`` pins the schema).
ENV_FIELDS = ("credited", "stages_seen", "all_stages_seen", "success_any", "success_end", "first_success",
              "within_horizon", "final_hold_required", "final_hold_longest", "final_hold_restarts", "diverged",
              "nonfinite", "steps", "faulted")
RECORD_FIELDS = ("mode", "task", "task_type", "kind", "seed", "num_envs", "preset", "commit", "max_steps",
                 "plan_main", "scripts", "runs")


def env_result(stage_names, stages, success, final_hold, holds_required, diverged, nonfinite, max_steps,
               ladder=None) -> dict:
    """One env's reference result from its per-step rows: ``stages`` (S, K) credited, ``success`` (S,), the final
    stage's hold counter ``final_hold`` (S,), the divergence codes (S,) and non-finite reads (S,). ``stage_names`` are
    the wave's columns; ``ladder`` the env's own stages (default: all of them; a wave with several task types, as
    SB-VRB's, gives each env the ladder of its own type)."""
    stages, success = np.asarray(stages, bool), np.asarray(success, bool)
    first = int(np.flatnonzero(success)[0]) if success.any() else None
    hold = np.asarray(final_hold, int)
    before = hold if first is None else hold[:first + 1]
    restarts = int(np.sum((before[1:] == 0) & (before[:-1] > 0))) if len(before) > 1 else 0
    credited = dp.credited(stages, stage_names)
    own = list(stage_names if ladder is None else ladder)
    out = dict(credited=credited, stages_seen=len(credited), all_stages_seen=set(own) <= set(credited),
               success_any=bool(success.any()), success_end=bool(success[-1]) if len(success) else False,
               first_success=first, within_horizon=first is not None and first < max_steps,
               final_hold_required=int(holds_required), final_hold_longest=int(before.max()) if len(before) else 0,
               final_hold_restarts=restarts, diverged=bool(np.asarray(diverged).any()),
               nonfinite=bool(np.asarray(nonfinite).any()), steps=int(len(success)))
    out["faulted"] = out["diverged"] or out["nonfinite"]
    return out


def new_record(task, kind, seed, num_envs, preset, max_steps) -> dict:
    "A reference record before its run (:data:`RECORD_FIELDS`; the run adds ``build_s`` and ``wall_s``)."
    return dict(mode="reference", task=task, task_type=None, kind=kind, seed=seed, num_envs=num_envs, preset=preset,
                commit=os.environ.get("R15_COMMIT"), max_steps=max_steps, plan_main=None, scripts=[], runs={})


def plan_main(spec_dict) -> dict:
    main = next(o for o in spec_dict["objects"] if o["role"] == "main")
    return dict(name=main["name"], position=main["position"], orientation=main["orientation"],
                extent=main.get("extent"), articulation=main.get("articulation"))


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return str(value)


def stem(task, kind, preset, seed, num_envs) -> str:
    return f"reference__{task}__{kind}__{preset}__s{seed}__n{num_envs}"


# ------------------------------------------------------------------------------------------------
# host: the planned scripts
# ------------------------------------------------------------------------------------------------
def plan_specs(task, kind, seed, num_envs) -> list:
    "The planner's env specs of the cell (rollouts 0..N-1 of one generator), as the GPU run plans them."
    from realm.environments.planner import build_plan
    from realm.environments.spec import ScenePlan

    plan = build_plan(twin_config(task), kind, num_envs, np.random.default_rng(seed), seed=seed,
                      run_ids=list(range(num_envs)))
    return ScenePlan.from_dict(plan.to_dict()).env_specs


def planned(task, kind="Default", seed=1234, num_envs=1) -> list:
    "[(spec, hand, script, commands)] of the cell's envs on the host (box grasp rule; the drawers' bar needs pxr)."
    out = []
    for spec in plan_specs(task, kind, seed, num_envs):
        hand = Hand.at_reset(spec)
        script = script_for(spec, hand)
        out.append((spec, hand, script, expand(script, hand)))
    return out


def plan_only(out_dir, tasks=TWIN_TASKS, seeds=(1234, 2026), kind="Default") -> list:
    "Write each cell's planned script (waypoints, step count, facts) as JSON; returns the rows."
    from realm.run_config import robot_episode

    max_steps = robot_episode("DROID")["max_steps"]
    rows = []
    for task in tasks:
        for seed in seeds:
            row = dict(task=task, seed=seed, kind=kind)
            try:
                spec, hand, script, commands = planned(task, kind, seed)[0]
                row.update(task_type=spec.task_type, steps=len(commands), max_steps=max_steps,
                           within_horizon=len(commands) <= max_steps, facts=script.facts, live=script.live,
                           waypoints=[dict(tag=w.tag, point=list(map(float, w.point)), grip=w.grip)
                                      for w in script.waypoints])
            except Exception as exc:  # noqa: BLE001 - a script that cannot be planned is a result
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    write_json(Path(out_dir) / "planned_scripts.json", rows, default=_json)
    return rows


# ------------------------------------------------------------------------------------------------
# GPU: the run
# ------------------------------------------------------------------------------------------------
class MainBody:
    """The scorer's snapshot of a rigid (or switch) main object every step: drawer_probe's ``Run`` probe for the
    non-drawer references. VERIFY-IN-CONTAINER: ``env.reader._snapshot``."""

    ROW = ("position", "quat", "openness", "main_force", "finger_force", "gripper_q", "env_contact", "self_contact")

    def __init__(self, env):
        self.env = env

    def read(self) -> dict:
        snap = self.env.reader._snapshot
        main = snap.main
        n = len(snap.gripper_q)
        openness = np.asarray(main.openness(), float) if main.joint_pos is not None else np.full(n, np.nan)
        return dict(position=np.asarray(main.position, float), quat=np.asarray(main.orientation, float),
                    openness=openness, main_force=np.asarray(snap.main_force, float),
                    finger_force=np.asarray(snap.finger_force, float), gripper_q=np.asarray(snap.gripper_q, float),
                    env_contact=np.asarray(snap.env_contact, bool), self_contact=np.asarray(snap.self_contact, bool))

    @staticmethod
    def finite(state) -> np.ndarray:
        return np.isfinite(state["position"]).all(axis=1)


def run_hand(run, i) -> Hand:
    "Env ``i``'s hand at the episode start, as drawer_probe's pinch geometry reads it (snapshot finger points)."
    pads = np.asarray(run.env.reader._snapshot.finger_points, float)[i]
    return Hand(np.asarray(run.obs.ee_pos, float)[i].copy(), run.rot0[i].as_quat(), pads.mean(axis=0),
                _unit(pads[1] - pads[0]))


def main_points(env, i):
    """(P, 3) env ``i``'s main object geometry in the env frame: the reader's scored geometry (prim frame, spawn scale)
    carried by the engine's root pose; None for an articulated main. VERIFY-IN-CONTAINER."""
    spec = env.plan.env_specs[i]
    main = spec.main_object()
    pts = env.reader._scored_geometry(env.plan).get((i, main.name))
    if pts is None:
        return None
    hd = env.h.env_objects[i][main.name]
    pos = dp._np(hd.asset.data.root_pos_w)[hd.inst] - env._origins[i]
    quat = dp._np(hd.asset.data.root_quat_w)[hd.inst]
    return pos + _rotation(quat).apply(np.asarray(pts, float))


def run_scripted(run, commands) -> None:
    "Stream each env's commands, one per control step (a shorter list holds its last command)."
    from scipy.spatial.transform import Rotation

    steps = max(len(c) for c in commands)
    for k in range(steps):
        now = [c[min(k, len(c) - 1)] for c in commands]
        run.cmd = np.array([c.ee for c in now])
        run.cmd_rot = Rotation.from_quat(np.array([c.quat for c in now]))
        run.grip = np.array([c.grip for c in now])
        run.step(now[0].tag)


class ReferenceRun(dp.Run):
    "drawer_probe's Run that also keeps the final stage's hold counter after every step (the hold rule, exercised)."

    def __init__(self, env, probe):
        self.hold_rows = []
        super().__init__(env, probe)

    def step(self, tag):
        result = super().step(tag)
        self.hold_rows.append(final_holds(self.env.reader.scorer, self.n))
        return result


def final_hold_required(rules) -> int:
    "Control steps the last stage must hold (``ladder.task_rules``' hold table)."
    return int(rules.holds.get(rules.stages[-1], 1))


def _groups(scorer, n) -> list:
    """[(env rows, rules, ladder)] of a wave's scorer: one entry per ladder group (``ladder.WaveScorer.groups``; a
    wave of one task type has one group covering every env). ``WaveScorer.hold`` / ``.one`` read the first group
    only, so a wave mixing task types (SB-VRB) must be read group by group."""
    groups = getattr(scorer, "groups", None)
    if not groups:
        return [(np.arange(n), scorer.one.rules, scorer.one.ladder)]
    return [(np.asarray(rows, int), s.rules, s.ladder) for rows, _key, s in groups]


def final_holds(scorer, n) -> np.ndarray:
    "(N,) each env's hold counter of its own ladder's final stage, after the last update."
    out = np.zeros(n, int)
    for rows, _rules, ladder in _groups(scorer, n):
        out[rows] = np.asarray(ladder.hold, int)[:, -1]
    return out


def env_ladders(scorer, n) -> tuple:
    "((N,) required steps of each env's final stage, [N] each env's own stage list)."
    required, ladders = np.ones(n, int), [None] * n
    for rows, rules, _ladder in _groups(scorer, n):
        required[rows] = final_hold_required(rules)
        for i in rows:
            ladders[int(i)] = list(rules.stages)
    return required, ladders


def reference_result(run, max_steps) -> list:
    "Per env :func:`env_result` from a :class:`ReferenceRun`'s rows (each env scored against its own ladder)."
    names = list(run.env.stage_names)
    stages = np.stack(run.stage_rows)
    success = np.stack(run.success_rows)
    holds = np.stack(run.hold_rows)
    required, ladders = env_ladders(run.env.reader.scorer, run.n)
    div = np.array([r["divergence"] for r in run.rows])
    finite = np.array([r["finite"] for r in run.rows])
    return [env_result(names, stages[:, i], success[:, i], holds[:, i], required[i], div[:, i] != 0, ~finite[:, i],
                       max_steps, ladders[i]) for i in range(run.n)]


def main(argv=None):
    from realm.sim.launcher import add_realm_launcher_args, launch
    from realm.sim.presets import resolve_preset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan_only", action="store_true", help="host: write the planned scripts, no simulator")
    parser.add_argument("--task", choices=TWIN_TASKS, default=None)
    parser.add_argument("--kind", default="Default")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rev", type=int, choices=(1, 2), default=1,
                        help="open_drawer: drawer_probe.arm_open_v2 (per-env regrasps, re-centre before closing)")
    parser.add_argument("--approach", choices=("standard", "fast"), default="standard")
    parser.add_argument("--orientation_choice", action="store_true",
                        help="open_drawer --rev 2: per env, the approach yaw / flip with the largest IK joint margin")
    parser.add_argument("--envelope", action="store_true",
                        help="R5.3 (A-R62.3): choose the pinch by the open hand's envelope against the scene's "
                             "delivered colliders (tooling.physics.hand_envelope); without it the pinch as shipped")
    parser.add_argument("--envelope_cache", default=None,
                        help="--envelope: the directory of pinches prepared on the host (python -m "
                             "tooling.physics.hand_envelope --out DIR); an env not in it is computed in the cell")
    parser.add_argument("--probe_receiver_offset_rule", action="store_true",
                        help="probe-only (A-R43): the thin-floor contact-offset rule on the plan's receivers "
                             "(realm.sim.colliders.thin_floor through drop_probe.install_toggles); a probe of the shipped rule on a tree without it")
    pre, _ = parser.parse_known_args(argv)
    if pre.plan_only:
        rows = plan_only(pre.out, kind=pre.kind)
        for r in rows:
            print(f"R15REF plan {r['task']} s{r['seed']} " + (r["error"] if "error" in r else
                                                               f"{r['steps']} steps within_horizon={r['within_horizon']}"))
        return
    add_realm_launcher_args(parser)
    if "--sim_preset" not in parser._option_string_actions:
        add_preset_args(parser)
    add_allow_gated(parser)
    args = parser.parse_args(argv)
    if args.task is None:
        parser.error("--task is required on the GPU")
    from realm.run_config import robot_episode
    from tooling.common import twin_task_type

    allow_gated(args.allow_gated, twin_task_type(args.task), who="reference_rollouts")
    preset = resolve_preset(args.sim_preset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = stem(args.task, args.kind, args.sim_preset, args.seed, args.num_envs) + \
        ("__offset_rule" if args.probe_receiver_offset_rule else "")
    max_steps = robot_episode("DROID")["max_steps"]
    started = time.time()
    record = new_record(args.task, args.kind, args.seed, args.num_envs, args.sim_preset, max_steps)
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.environments.planner import build_plan, default_background
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup

        cfg = twin_config(args.task)
        plan = build_plan(cfg, args.kind, args.num_envs, np.random.default_rng(args.seed), seed=args.seed,
                          run_ids=list(range(args.num_envs))).to_dict()
        for spec in plan["env_specs"]:
            spec.setdefault("extras", {}).setdefault("background", default_background(cfg))
            spec["robot"]["control"] = "ee_absolute"
        record["plan_main"] = plan_main(plan["env_specs"][0])
        if args.probe_receiver_offset_rule:
            from tooling.physics import drop_probe as drop
            from realm.sim.colliders import thin_floor as tf

            receivers = drop.receivers(ScenePlan.from_dict(plan).env_specs[0])
            record["offset_rule"] = dict(receivers=receivers, events={})
            drop.install_toggles(dict(offset_rule=dict(v_ref=tf.V_REF_MPS, margin=tf.MARGIN_M, thin_x=tf.THIN_X_M)),
                                 receivers, [], record["offset_rule"]["events"], dt=preset.physics_dt)
        env = droid_env(ScenePlan.from_dict(plan), preset, CameraSetup(render=False, record=False), args.device)
        record["build_s"] = time.time() - started
        specs = env.plan.env_specs
        record["task_type"] = specs[0].task_type
        rec = {}
        try:
            drawer = specs[0].task_type in DRAWER_TYPES
            run = ReferenceRun(env, dp.Drawer(env) if drawer else MainBody(env))
            hands = [run_hand(run, i) for i in range(run.n)]
            scripts = []
            for i, spec in enumerate(specs):
                if drawer:
                    live = dict(bar=run.state["bar"][i], out=run.state["out"][i], openness=float(
                        run.state["openness"][i]), range_m=float(run.drawer.geo[i]["upper_m"]
                                                                 - run.drawer.geo[i]["lower_m"]))
                    s = drawer_script(spec, hands[i], live)
                    try:
                        s.facts["planned_bar_err_m"] = float(np.linalg.norm(
                            planned_handle(spec.main_object())["bar"] - live["bar"]))
                    except Exception as exc:  # noqa: BLE001
                        s.facts["planned_bar_err_m"] = f"error: {exc}"
                else:
                    try:
                        points, why = main_points(env, i), None
                    except Exception as exc:  # noqa: BLE001 - the box rule stands in, said so in the facts
                        points, why = None, f"{type(exc).__name__}: {exc}"
                    surfaces = None
                    if args.envelope:
                        from tooling.physics import hand_envelope as he

                        surfaces = (he.cached_pinch(spec, args.envelope_cache) if args.envelope_cache else None) or \
                            he.object_surfaces(spec, preset.physics_family)
                    s = script_for(spec, hands[i], points=points, surfaces=surfaces)
                    s.facts["geometry_points"] = why or (0 if points is None else len(points))
                scripts.append(s)
            record["scripts"] = [s.facts for s in scripts[:4]]
            if drawer:
                rec["cap_mps"] = delivered_caps(run.drawer)
                rec["pull_speed"] = dp.cap_matched_speed(rec["cap_mps"]).tolist()
                if args.rev == 2:
                    rec.update(rev=2, approach=args.approach, orientation_choice=bool(args.orientation_choice),
                               horizon_steps=max_steps)
                (dp.arm_open_v2 if specs[0].task_type == "open_drawer" and args.rev == 2 else
                 dp.arm_open if specs[0].task_type == "open_drawer" else dp.arm_close)(run, rec)
                run.finish(FINAL_HOLD_STEPS)
            else:
                run_scripted(run, [expand(s, h) for s, h in zip(scripts, hands)])
            rec.update(run.record())
            probe_numbers = dp.summarize(rec, run, specs[0].task_type != "close_drawer")
            rec["envs"] = [dict(e, **r) for e, r in zip(probe_numbers, reference_result(run, max_steps))]
        except Exception as exc:  # noqa: BLE001 - a failed run is a result
            traceback.print_exc()
            rec["error"] = f"{type(exc).__name__}: {exc}"
        record["runs"]["reference"] = rec
        record["wall_s"] = time.time() - started
        (out / f"{name}.json").write_text(json.dumps(record, default=_json))
        print(f"R15REF {name} {'error' if 'error' in rec else 'ok'}", flush=True)
        env.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
