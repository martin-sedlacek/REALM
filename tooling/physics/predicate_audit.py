"""P8.4.3 predicate audit (host): the cheapest state that satisfies each stage of the twin suite.

    uv run python -m tooling.physics.predicate_audit          # prints the tables (wiki/Simulation-Truth.md)

Every row of :data:`CASES` is a synthetic one-env snapshot built from a few numbers (object boxes, finger
points, contact forces, the gripper joint) and scored by the one ladder (``realm.environments.ladder``) through
an engine's real input adapter: DROID's ``scoring.DroidInputs`` (Franka + Robotiq) or the shared engine's
``bimanual.rubric.LinkContactInputs``. ``credited`` applies what the ladder adds to a stage check (the LIFT
grasp gate). ``tests/test_predicate_audit.py`` asserts every row's ``expect``, so a table row is a host test.

The questions (P8.4.3): is contact required, must the object be supported by the target rather than above
it, must the gripper be open at a placement, can it be met by tipping the target or the object. The placement
targets read their measured interiors (``realm.environments.interior``: the twin bowl's top map, the stack cube's
box) and the shared hands their finger joints, as the engines give them (the scoring package, S1-S4 and S8). Frames:
DROID env frame, z up, the table top at z = 0; quaternions xyzw. Only the stages the twin suite scores are
audited (``task_progressions.yaml``: put, pick, rotate, push, stack and, R5.2, the drawers' open_drawer and
close_drawer). :data:`THRESHOLDS` lists every threshold those stages read with its source (a 1.x literal, cited at
1.x ``realm/environments/env_base.py``, or "chosen": REALM's own); ``--release`` prints the R5.2 page
(``wiki/r15/predicates.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

IDENTITY = (0.0, 0.0, 0.0, 1.0)
#: Robotiq finger joint (rad): open, and the closure every closed case uses (fraction 1.0 of the stroke).
OPEN_Q, CLOSED_Q = 0.0, 0.7853982
FAR = ((0.0, -0.4, 0.5), (0.0, -0.4, 0.5))


def quat(axis, degrees):
    "xyzw quaternion of a rotation by ``degrees`` about ``axis``."
    from scipy.spatial.transform import Rotation

    axis = np.asarray(axis, float)
    return tuple(Rotation.from_rotvec(axis / np.linalg.norm(axis) * math.radians(degrees)).as_quat())


@dataclass(frozen=True)
class Box:
    "An object as DROID reads it: AABB centre, extent rotated by ``orientation`` (``frames.aabb_bounds``)."
    name: str
    centre: tuple
    extent: tuple
    orientation: tuple = IDENTITY

    def body(self):
        from realm.environments.scoring import Body
        from realm.sim.frames import aabb_bounds

        low, high = aabb_bounds(self.centre, self.extent, self.orientation)
        return Body(self.name, np.array([self.centre], float), np.array([self.orientation], float),
                    np.array([low]), np.array([high]))


def resting(name, xy, extent, orientation=IDENTITY, z=0.0):
    "A box whose AABB bottom is at ``z`` (default: on the table)."
    from realm.sim.frames import aabb_bounds

    low, high = aabb_bounds((0, 0, 0), extent, orientation)
    return Box(name, (xy[0], xy[1], z - low[2]), tuple(extent), tuple(orientation))


def droid_snapshot(main: Box, target: Box | None = None, *, fingers=FAR, finger_force=(0.0, 0.0),
                   main_force=0.0, gripper_q=OPEN_Q):
    "A one-env DROID ``scoring.Snapshot`` (forces in N, filtered normal-force magnitudes)."
    from realm.environments.scoring import Snapshot

    return Snapshot(main=main.body(), target=None if target is None else target.body(),
                    finger_points=np.array([fingers], float), finger_force=np.array([finger_force], float),
                    main_force=np.array([main_force], float), target_force=None,
                    gripper_q=np.array([gripper_q], float), ee_position=np.zeros((1, 3)),
                    ee_orientation=np.array([IDENTITY]), joint_pos=np.zeros((1, 7)),
                    env_contact=np.zeros(1, bool), self_contact=np.zeros(1, bool))


def droid_switch(openness, touching=False):
    "push_switch's main: a rocker whose joint sits at ``openness`` of its range [0, 1] rad."
    from dataclasses import replace

    snap = droid_snapshot(resting("light_switch", (0.6, 0.0), (0.025, 0.06, 0.12), z=0.3),
                          main_force=0.06 if touching else 0.0)
    body = replace(snap.main, joint_pos=np.array([openness]), joint_limits=np.array([[0.0, 1.0]]))
    return replace(snap, main=body)


def _target_spec(name, **kw):
    from realm.environments.spec import ObjectSpec

    return ObjectSpec(name=name, role="target", position=[0.0, 0.0, 0.0], **kw)


def bowl_interior():
    "put_green_block_into_bowl's bowl (REALM_DROID10_TWIN): its measured top map at the twin's size."
    from realm.environments.interior import interior_of

    return interior_of(_target_spec("bowl", kind="usd", usd_path="assets/objects/kitchenware_bowl_d01/model.usda",
                                    native_extent=[0.19474, 0.19474, 0.06966], bounding_box=list(BOWL)))


def cube_interior():
    "stack_cubes' target cube: its own box."
    from realm.environments.interior import interior_of

    return interior_of(_target_spec("cube", kind="primitive", primitive={"shape": "cube"}, bounding_box=list(CUBE)))


def bowl_floor(xy, extent=None) -> float:
    "The highest point of the bowl's measured surface under a block of ``extent`` at ``xy`` (the bowl on the table)."
    from realm.environments import predicates as P
    from realm.environments.interior import stack

    extent = BLOCK if extent is None else extent
    box = np.array([[[xy[0] - extent[0] / 2, xy[1] - extent[1] / 2, 0.0],
                     [xy[0] + extent[0] / 2, xy[1] + extent[1] / 2, extent[2]]]])
    ext, heights, _ = stack([bowl_interior()])
    return float(P.surface_under(P.footprint(box), np.array([[0.0, 0.0, BOWL[2] / 2]]), np.array([IDENTITY]),
                                 ext, heights)[1][0])


#: The cabinet as a box (m, env frame, rounded): the drawer twins' measured extent turned Z-up; its top drawer's
#: prismatic joint spans 0..0.3 m.
CABINET = (0.43, 0.62, 0.55)
DRAWER_RANGE_M = 0.3


def droid_drawer(openness, touching=False, fingers=FAR, xy=(0.6, 0.0)):
    "A drawer twin's main: the cabinet resting at ``xy``, its driven drawer at ``openness`` of the joint's range."
    from dataclasses import replace

    snap = droid_snapshot(resting("drawer", xy, CABINET), fingers=fingers, main_force=0.06 if touching else 0.0)
    body = replace(snap.main, joint_pos=np.array([openness * DRAWER_RANGE_M]),
                   joint_limits=np.array([[0.0, DRAWER_RANGE_M]]))
    return replace(snap, main=body)


def _drawer(task_type, stage, now):
    "``stage`` of ``task_type`` credited on ``now``, the drawer planned as the twin plans it (open 0, close 1)."
    start = 0.0 if task_type == "open_drawer" else 1.0
    return droid_credit(task_type, stage, droid_drawer(start), now)


def droid_credit(task_type, stage, start, now, interior=None) -> bool:
    """``stage`` credited on ``now`` with the reference captured on ``start`` (the episode start), DROID ladder;
    ``interior``: the target's ``interior.Interior`` (placements)."""
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    openness = None
    if start.main.joint_pos is not None:
        openness = [float(start.main.openness()[0])]
    scorer = droid_scorer([task_type], stage_lists(), [True], planned_openness=openness,
                          target_interiors=None if interior is None else [interior])
    scorer.reset(start)
    ok = bool(scorer.one.evaluate(stage, scorer.inputs_of(None, now))[0])
    if scorer.one.rules.lift_requires_grasp and stage.startswith("LIFT"):
        ok = ok and bool(scorer.inputs_of(None, now).grasped()[0])
    return ok


def shared_credit(stage, finger_contacts, main_box: Box, target_box: Box | None = None, closure=0.0) -> bool:
    """``stage`` on the shared engine's ``LinkContactInputs``: one hand of two tracked fingers (``finger_contacts``:
    which touch the main object) whose two finger joints are ``closure`` of the way from open (0) to closed (1);
    the bodies' box centres are their root origins."""
    from dataclasses import replace

    from realm.environments.shared_scoring import LinkContactInputs, ObjectFacts, RobotFacts, SharedSnapshot, WaveFacts
    from realm.environments.ladder import Reference, Rules, STAGE_CHECKS

    links = ("finger_1", "finger_2")
    contact = {link: np.array([[bool(c)]]) for link, c in zip(links, finger_contacts)}

    def pose(box):
        return None if box is None else (np.array([box.centre]), np.array([[1.0, 0.0, 0.0, 0.0]]))

    def aabb(box):
        b = box.body()
        return np.stack((b.aabb_min, b.aabb_max), axis=-2)

    snap = SharedSnapshot(contact=contact, fingers={"right": [np.zeros((1, 3)), np.zeros((1, 3))]},
                          main_pose=pose(main_box), main_box=aabb(main_box), target_pose=pose(target_box),
                          target_box=None if target_box is None else aabb(target_box))
    snap = replace(snap, finger_q={"right": np.full((1, 2), float(closure))})
    frames = {name: ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)) for name in ("main", "target")}
    wave = WaveFacts(robot=RobotFacts(30.0, {"right": [[links[0]], [links[1]]]}, 0, {"right": (0.0, 0.0)},
                                      {"right": (1.0, 1.0)}),
                     objects=ObjectFacts(num_envs=1, contact_cols={"main": [0]}, box_frames=frames), main="main",
                     target=None if target_box is None else "target", reads_main_box=True,
                     reads_target_box=target_box is not None)
    inputs = LinkContactInputs(snap, wave)
    reference = Reference.blank(np.array([np.nan]))
    reference.pos0[:], reference.quat0[:] = main_box.centre, IDENTITY
    reference.captured[:] = True
    return bool(STAGE_CHECKS[stage](inputs, reference, Rules("put", ("REACH", stage)), np.ones(1, bool))[0])


@dataclass(frozen=True)
class Case:
    stage: str
    question: str
    state: str
    expect: bool
    run: Callable[[], bool]
    engine: str = "DROID"


# --------------------------------------------------------------------------------------------------------------
# the objects of the cases (metres): the twin suite's sizes, rounded
# --------------------------------------------------------------------------------------------------------------
BLOCK = (0.03, 0.03, 0.03)            # put_green_block_into_bowl's cube
BOWL = (0.2, 0.2, 0.0715)             # its bowl: a round container read as a square box
CUBE = (0.03, 0.03, 0.03)             # stack_cubes (both cubes)
SPOON = (0.19, 0.0348, 0.0135)        # pick_spoon's teaspoon, long axis x
BOTTLE = (0.0603, 0.0603, 0.17)       # pick_water_bottle, standing
MUG = (0.0939, 0.14, 0.1181)          # rotate_mug
CORNER = (0.0895, 0.0895)           # a block in the corner of the bowl's square box, outside the bowl
PINCH = ((0.0, -0.015, 0.015), (0.0, 0.015, 0.015))


def _block(xy, z=0.0, orientation=IDENTITY):
    return resting("main", xy, BLOCK, orientation, z)


def _bowl(orientation=IDENTITY):
    return resting("target", (0.0, 0.0), BOWL, orientation)


def _put(stage, now, start=None):
    return droid_credit("put", stage, start or droid_snapshot(_block((0.3, 0.0)), _bowl()), now, bowl_interior())


def _stack(now, **kw):
    target = resting("target", (0.0, 0.0), CUBE)
    return droid_credit("stack", "PLACE_ONTO", droid_snapshot(resting("main", (0.3, 0.0), CUBE), target),
                        droid_snapshot(now, target, **kw), cube_interior())


#: SB-VRB's cutting board as the plan lays it (A-R56.i): authored standing, 6.6 x 99 x 185 mm in its own axes, turned a
#: quarter about a horizontal axis so its 185 mm runs along x and its 6.6 mm is its height.
BOARD = (0.00661375, 0.09920625, 0.185)
LAID = (0.7071067811865476, 0.0, -0.7071067811865476, 0.0)


def board_interior():
    "The laid board: read in its rest frame (``interior.rest_rotation``), a solid unmeasured top."
    from realm.environments.interior import interior_of

    return interior_of(_target_spec("board", kind="primitive", primitive={"shape": "cube"}, bounding_box=list(BOARD),
                                    orientation=list(LAID)))


def _onto_board(now_main, **kw):
    target = resting("target", (0.0, 0.0), BOARD, LAID)
    return droid_credit("stack", "PLACE_ONTO", droid_snapshot(resting("main", (0.3, 0.0), CUBE), target),
                        droid_snapshot(now_main, target, **kw), board_interior())


def _in_bowl(xy=(0.0, 0.0), **kw):
    "The block resting on the bowl's floor at ``xy``."
    return _put("PLACE_INTO", droid_snapshot(_block(xy, bowl_floor(xy)), _bowl(), **kw))


def _lift(stage, task_type, start: Box, now: Box, grasped=True):
    force = dict(finger_force=(1.0, 1.0), main_force=2.0, gripper_q=0.5) if grasped else {}
    return droid_credit(task_type, stage, droid_snapshot(start), droid_snapshot(now, **force))


def _rotated(now_orientation, extent=MUG, grasped=False):
    start = resting("main", (0.5, 0.0), extent)
    now = resting("main", (0.5, 0.0), extent, now_orientation)
    force = dict(finger_force=(1.0, 1.0), main_force=2.0, gripper_q=0.5) if grasped else {}
    return droid_credit("rotate", "ROTATED", droid_snapshot(start), droid_snapshot(now, **force))


_REACH_START = droid_snapshot(_block((0.3, 0.0)))
_SPOON_UP = resting("main", (0.5 - 0.0875, 0.0), SPOON, quat((0, 1, 0), 90))   # stood on its end where it lay

CASES = (
    # REACH
    Case("REACH", "contact required?", "a finger point 9 cm from the main object's centre, nothing touching", True,
         lambda: droid_credit("put", "REACH", _REACH_START,
                              droid_snapshot(_block((0.3, 0.0)), fingers=((0.3, 0.0, 0.105), (0.3, 0.0, 0.2))))),
    Case("REACH", "contact required?", "a finger point 11 cm from the centre, nothing touching", False,
         lambda: droid_credit("put", "REACH", _REACH_START,
                              droid_snapshot(_block((0.3, 0.0)), fingers=((0.3, 0.0, 0.125), (0.3, 0.0, 0.2))))),
    Case("REACH", "contact required?", "no finger near, any robot link touching (60 mN)", True,
         lambda: droid_credit("put", "REACH", _REACH_START, droid_snapshot(_block((0.3, 0.0)), main_force=0.06))),
    Case("REACH", "contact required?", "no finger near, a robot link at 1.1 mN (under CONTACT_FORCE_EPS 0.05 N, "
         "the one threshold of both engines)", False,
         lambda: droid_credit("put", "REACH", _REACH_START, droid_snapshot(_block((0.3, 0.0)), main_force=0.0011))),
    # REACH, the drawers: by touch only (REACH_BY_TOUCH_TASK_TYPES)
    Case("REACH", "contact required? (drawers)", "a finger point 5 cm from the cabinet's centre, nothing touching",
         False, lambda: _drawer("open_drawer", "REACH", droid_drawer(0.0, fingers=((0.6, 0.0, 0.325),) * 2))),
    Case("REACH", "contact required? (drawers)", "any robot link touching the cabinet (60 mN), the drawer closed",
         True, lambda: _drawer("open_drawer", "REACH", droid_drawer(0.0, touching=True))),
    # TOUCH_AND_MOVE_JOINT, the drawers (by direction; the reference is the planned openness)
    Case("TOUCH_AND_MOVE_JOINT", "motion required? (open_drawer)", "touching the cabinet, the drawer not moved "
         "(closed by less than JOINT_MOVE_THRESHOLD 0.025: the 1.x rule)", True,
         lambda: _drawer("open_drawer", "TOUCH_AND_MOVE_JOINT", droid_drawer(0.0, touching=True))),
    Case("TOUCH_AND_MOVE_JOINT", "contact required? (open_drawer)", "drawer pulled 30 % open, nothing touching",
         False, lambda: _drawer("open_drawer", "TOUCH_AND_MOVE_JOINT", droid_drawer(0.3))),
    Case("TOUCH_AND_MOVE_JOINT", "how much motion? (close_drawer)", "touching, the drawer pushed in 3 % of its "
         "range (9 mm) from fully open", True,
         lambda: _drawer("close_drawer", "TOUCH_AND_MOVE_JOINT", droid_drawer(0.97, touching=True))),
    Case("TOUCH_AND_MOVE_JOINT", "how much motion? (close_drawer)", "touching, pushed in 2 % (6 mm)", False,
         lambda: _drawer("close_drawer", "TOUCH_AND_MOVE_JOINT", droid_drawer(0.98, touching=True))),
    Case("TOUCH_AND_MOVE_JOINT", "contact required? (close_drawer)", "pushed in 50 %, nothing touching now", False,
         lambda: _drawer("close_drawer", "TOUCH_AND_MOVE_JOINT", droid_drawer(0.5))),
    # OPEN_JOINT_* / CLOSE_JOINT_*: absolute openness of the driven joint
    Case("OPEN_JOINT_SMALL", "contact required?", "drawer 13 % open, nothing touching", True,
         lambda: _drawer("open_drawer", "OPEN_JOINT_SMALL", droid_drawer(0.13))),
    Case("OPEN_JOINT_SMALL", "how much opening?", "drawer 12 % open (36 mm)", False,
         lambda: _drawer("open_drawer", "OPEN_JOINT_SMALL", droid_drawer(0.12))),
    Case("OPEN_JOINT_SMALL", "met by moving the cabinet?", "cabinet body shoved 10 cm, its drawer closed", False,
         lambda: _drawer("open_drawer", "OPEN_JOINT_SMALL", droid_drawer(0.0, touching=True, xy=(0.7, 0.0)))),
    Case("OPEN_JOINT_LARGE", "how much opening?", "drawer 66 % open, nothing touching", True,
         lambda: _drawer("open_drawer", "OPEN_JOINT_LARGE", droid_drawer(0.66))),
    Case("OPEN_JOINT_LARGE", "how much opening?", "drawer 64 % open", False,
         lambda: _drawer("open_drawer", "OPEN_JOINT_LARGE", droid_drawer(0.64))),
    Case("OPEN_JOINT_FULL", "how much opening?", "drawer 96 % open (288 mm), nothing touching", True,
         lambda: _drawer("open_drawer", "OPEN_JOINT_FULL", droid_drawer(0.96))),
    Case("OPEN_JOINT_FULL", "how much opening?", "drawer 94 % open", False,
         lambda: _drawer("open_drawer", "OPEN_JOINT_FULL", droid_drawer(0.94))),
    Case("CLOSE_JOINT_SMALL", "contact required?", "drawer pushed from fully open to 87 %, nothing touching", True,
         lambda: _drawer("close_drawer", "CLOSE_JOINT_SMALL", droid_drawer(0.87))),
    Case("CLOSE_JOINT_SMALL", "how much closing?", "drawer at 88 % (pushed in 36 mm)", False,
         lambda: _drawer("close_drawer", "CLOSE_JOINT_SMALL", droid_drawer(0.88))),
    Case("CLOSE_JOINT_SMALL", "met by moving the cabinet?", "cabinet body shoved 10 cm, its drawer still fully out",
         False, lambda: _drawer("close_drawer", "CLOSE_JOINT_SMALL", droid_drawer(1.0, touching=True, xy=(0.7, 0.0)))),
    Case("CLOSE_JOINT_LARGE", "how much closing?", "drawer at 34 %, nothing touching", True,
         lambda: _drawer("close_drawer", "CLOSE_JOINT_LARGE", droid_drawer(0.34))),
    Case("CLOSE_JOINT_LARGE", "how much closing?", "drawer at 36 %", False,
         lambda: _drawer("close_drawer", "CLOSE_JOINT_LARGE", droid_drawer(0.36))),
    Case("CLOSE_JOINT_FULL", "how much closing?", "drawer at 4 % (12 mm out), nothing touching", True,
         lambda: _drawer("close_drawer", "CLOSE_JOINT_FULL", droid_drawer(0.04))),
    Case("CLOSE_JOINT_FULL", "how much closing?", "drawer at 6 % (18 mm out)", False,
         lambda: _drawer("close_drawer", "CLOSE_JOINT_FULL", droid_drawer(0.06))),
    # TOUCH
    Case("TOUCH", "contact required?", "any robot link at 60 mN on the main object (CONTACT_FORCE_EPS 0.05 N)", True,
         lambda: droid_credit("push", "TOUCH", droid_switch(0.0), droid_switch(0.0, touching=True))),
    Case("TOUCH", "contact required?", "nothing touching", False,
         lambda: droid_credit("push", "TOUCH", droid_switch(0.0), droid_switch(0.0))),
    # GRASP
    Case("GRASP", "gripper must close?", "both pads touching, gripper open (closure 0)", False,
         lambda: _put("GRASP", droid_snapshot(_block((0.3, 0.0)), fingers=PINCH, finger_force=(1, 1), main_force=2))),
    Case("GRASP", "object must be held?", "gripper closed past 25 %, both pads pressing on the object from above, "
         "object still on the table", True,
         lambda: _put("GRASP", droid_snapshot(_block((0.3, 0.0)), fingers=PINCH, finger_force=(0.5, 0.5),
                                              main_force=1.0, gripper_q=0.2))),
    Case("GRASP", "both fingers?", "gripper closed, one pad touching", False,
         lambda: _put("GRASP", droid_snapshot(_block((0.3, 0.0)), finger_force=(1, 0), main_force=1,
                                              gripper_q=CLOSED_Q))),
    Case("GRASP", "gripper must close?", "shared engine: both finger links touching, hand open (closure 0)",
         False, lambda: shared_credit("GRASP", (True, True), _block((0.3, 0.0))), "shared"),
    Case("GRASP", "gripper must close?", "shared engine: both finger links touching, hand closed past 25 % (0.5)",
         True, lambda: shared_credit("GRASP", (True, True), _block((0.3, 0.0)), closure=0.5), "shared"),
    # LIFT
    Case("LIFT_SLIGHT", "how little lift?", "grasped, raised 1.1 cm and dragged 4.9 cm (displacement > 5 cm, dz > 1 cm)", True,
         lambda: _lift("LIFT_SLIGHT", "put", _block((0.3, 0.0)), _block((0.3 + 0.049, 0.0), 0.011))),
    Case("LIFT_SLIGHT", "grasp required?", "not grasped, raised 3 cm and moved 6 cm (resting on the robot)", False,
         lambda: _lift("LIFT_SLIGHT", "put", _block((0.3, 0.0)), _block((0.355, 0.0), 0.03), grasped=False)),
    Case("LIFT_LARGE", "met by tipping the object?", "grasped teaspoon stood on its end where it lay: AABB centre "
         "up 8.8 cm and over 8.8 cm, its bottom still on the table", False,
         lambda: _lift("LIFT_LARGE", "pick", resting("main", (0.5, 0.0), SPOON), _SPOON_UP)),
    Case("LIFT_LARGE", "how much lift?", "grasped teaspoon carried 11 cm up and 5 cm over (bottom off the table)", True,
         lambda: _lift("LIFT_LARGE", "pick", resting("main", (0.5, 0.0), SPOON),
                       resting("main", (0.55, 0.0), SPOON, z=0.11))),
    Case("LIFT_LARGE", "met by tipping the object?", "grasped standing bottle laid down (centre drops)", False,
         lambda: _lift("LIFT_LARGE", "pick", resting("main", (0.5, 0.0), BOTTLE),
                       resting("main", (0.5 + 0.085, 0.0), BOTTLE, quat((0, 1, 0), 90)))),
    # ROTATED
    Case("ROTATED", "grasp required at the time?", "not touched now: yawed 64 deg (pushed round)", True,
         lambda: _rotated(quat((0, 0, 1), 64))),
    Case("ROTATED", "met by tipping the object?", "mug tipped 90 deg about its x axis, no yaw", False,
         lambda: _rotated(quat((1, 0, 0), 90))),
    Case("ROTATED", "met by tipping the object?", "mug tipped 90 deg about the horizontal diagonal (1, 1, 0)", False,
         lambda: _rotated(quat((1, 1, 0), 90))),
    # MOVE_CLOSE
    Case("MOVE_CLOSE", "contact or lift required?", "main pushed along the table to 12 cm from the target's centre, "
         "nothing touching", True,
         lambda: _put("MOVE_CLOSE", droid_snapshot(_block((0.12, 0.0)), _bowl()))),
    Case("MOVE_CLOSE", "into the target required?", "main held 12 cm straight above the bowl's centre", True,
         lambda: _put("MOVE_CLOSE", droid_snapshot(_block((0.0, 0.0), 0.12 + 0.0357 - 0.015), _bowl()))),
    # PLACE_INTO (put: no place_check; the bowl's measured cavity in its own frame, supported, released)
    Case("PLACE_INTO", "inside the container required?", "block on the table outside the round bowl, diagonally "
         "next to it (its nearest edge 10.5 cm from the bowl axis, rim radius 10 cm): inside the bowl's square box",
         False, lambda: _put("PLACE_INTO", droid_snapshot(_block(CORNER), _bowl()))),
    Case("PLACE_INTO", "inside the container required?", "bowl yawed 45 deg (its box grows to 28 cm), block on the "
         "table 12 cm from the bowl axis", False,
         lambda: _put("PLACE_INTO", droid_snapshot(_block((0.12, 0.0)), _bowl(quat((0, 0, 1), 45))))),
    Case("PLACE_INTO", "inside the container required?", "block resting on the bowl's floor, centred, released", True,
         lambda: _in_bowl()),
    Case("PLACE_INTO", "inside the container required?", "bowl yawed 45 deg, block on its floor 5 cm off its axis",
         True, lambda: _put("PLACE_INTO", droid_snapshot(_block((0.05, 0.0), bowl_floor((0.05, 0.0))),
                                                         _bowl(quat((0, 0, 1), 45))))),
    Case("PLACE_INTO", "supported by the target?", "block hovering 1.5 cm above the bowl's rim height, centred, "
         "not grasped", False,
         lambda: _put("PLACE_INTO", droid_snapshot(_block((0.0, 0.0), 0.0715 + 0.015), _bowl()))),
    Case("PLACE_INTO", "supported by the target?", "block hovering 1.5 cm above the bowl's floor, centred", False,
         lambda: _put("PLACE_INTO", droid_snapshot(_block((0.0, 0.0), bowl_floor((0.0, 0.0)) + 0.015), _bowl()))),
    Case("PLACE_INTO", "released required?", "block on the bowl's floor pinned by a closed finger (one pad touching)",
         False, lambda: _in_bowl(finger_force=(1, 0), main_force=1, gripper_q=CLOSED_Q)),
    Case("PLACE_INTO", "released required?", "block on the bowl's floor resting against the hand (a robot link at "
         "1 N, no pad), gripper open", False, lambda: _in_bowl(main_force=1.0)),
    Case("PLACE_INTO", "released required?", "block squeezed against the bowl's wall by one pad, gripper open",
         False, lambda: _put("PLACE_INTO", droid_snapshot(_block((0.06, 0.0), bowl_floor((0.06, 0.0))), _bowl(),
                                                          finger_force=(1, 0), main_force=1))),
    Case("PLACE_INTO", "gripper open at placement?", "block on the bowl's floor, nothing touching it, gripper still "
         "closed (slipped out of a closed hand)", True, lambda: _in_bowl(gripper_q=CLOSED_Q)),
    Case("PLACE_INTO", "released required?", "block on the bowl's floor, held by both pads, closed", False,
         lambda: _in_bowl(finger_force=(1, 1), main_force=2, gripper_q=CLOSED_Q)),
    Case("PLACE_INTO", "met by tipping the target?", "bowl turned upside down over the block on the table", False,
         lambda: _put("PLACE_INTO", droid_snapshot(_block((0.0, 0.0)), _bowl(quat((1, 0, 0), 180))))),
    Case("PLACE_INTO", "inside the container required?", "block on the table beside the bowl, outside its box", False,
         lambda: _put("PLACE_INTO", droid_snapshot(_block((0.13, 0.0)), _bowl()))),
    # PLACE_ONTO (stack)
    Case("PLACE_ONTO", "supported by the target?", "3 cm cube hovering 1.9 cm above the 3 cm target cube, not "
         "grasped (within ON_TOP_Z_TOL 2 cm, outside the support tolerance 6 mm)", False,
         lambda: _stack(resting("main", (0.0, 0.0), CUBE, z=0.03 + 0.019))),
    Case("PLACE_ONTO", "supported by the target?", "cube resting on the target, released", True,
         lambda: _stack(resting("main", (0.0, 0.0), CUBE, z=0.03))),
    Case("PLACE_ONTO", "centred required?", "cube on the target with its centre 1.4 cm off (overhanging by 47 %)",
         True, lambda: _stack(resting("main", (0.014, 0.0), CUBE, z=0.03))),
    Case("PLACE_ONTO", "supported by the target?", "cube 2.1 cm above the target", False,
         lambda: _stack(resting("main", (0.0, 0.0), CUBE, z=0.03 + 0.021))),
    Case("PLACE_ONTO", "released required?", "cube resting on the target, a robot link touching it (1 N)",
         False, lambda: _stack(resting("main", (0.0, 0.0), CUBE, z=0.03), main_force=1.0)),
    Case("PLACE_ONTO", "gripper open at placement?", "cube resting on the target, nothing touching it, gripper closed",
         True, lambda: _stack(resting("main", (0.0, 0.0), CUBE, z=0.03), gripper_q=CLOSED_Q)),
    Case("PLACE_ONTO", "a target laid on its side?", "cube resting on a cutting board the plan lays flat (authored "
         "standing), released", True, lambda: _onto_board(resting("main", (0.0, 0.0), CUBE, z=BOARD[0]))),
    Case("PLACE_ONTO", "a target laid on its side?", "cube on the table 5 cm beyond the laid board's edge", False,
         lambda: _onto_board(resting("main", (BOARD[2] / 2 + 0.05, 0.0), CUBE))),
    # TOGGLED_ON
    Case("TOGGLED_ON", "contact required?", "rocker at 51 % of its range, nothing touching", True,
         lambda: droid_credit("push", "TOGGLED_ON", droid_switch(0.0), droid_switch(0.51))),
    Case("TOGGLED_ON", "contact required?", "rocker at 49 %, touching", False,
         lambda: droid_credit("push", "TOGGLED_ON", droid_switch(0.0), droid_switch(0.49, touching=True))),
)


@dataclass(frozen=True)
class Threshold:
    "One threshold a twin stage reads: its constant (looked up at run time), unit, stages and source."
    name: str
    unit: str
    stages: str
    source: str
    module: str = "realm.config.shared"

    def value(self):
        import importlib

        return getattr(importlib.import_module(self.module), self.name)


ENV_BASE = "1.x `realm/environments/env_base.py`"
#: Every threshold the ten twins' stages read, with its source: a 1.x literal (file:line of the 1.x tree) or
#: "chosen" (REALM's own, with why), as the release notes state them.
THRESHOLDS = (
    Threshold("REACH_DISTANCE", "m", "REACH", f"1.x literal: either finger within 0.1 m of the main object's "
              f"position ({ENV_BASE}:246-247)"),
    Threshold("REACH_BY_TOUCH_TASK_TYPES", "task types", "REACH (drawers)", f"1.x rule: the drawer ladder's REACH is "
              f"touch only ({ENV_BASE}:234-235, `open_close_drawer`); the lid types are the shared engine's"),
    Threshold("CONTACT_FORCE_EPS", "N", "REACH, TOUCH, GRASP, TOUCH_AND_MOVE_JOINT, the placements' release",
              "chosen (P8 S8): 1.x read OmniGibson's `Touching` state (env_base.py:196-198), no force; 0.05 N is the "
              "one threshold of both engines, well below a resting 40 g block's 0.4 N, above the shared sensors' "
              "noise"),
    Threshold("FINGER_CLOSURE_FACTOR", "fraction of the stroke", "GRASP", "chosen: 1.x needed either finger joint "
              "1e-3 off its open position, both fingers and the robot touching (env_base.py:185-193); REALM asks the "
              "Robotiq drive joint closed past a quarter of its stroke"),
    Threshold("LIFT_SLIGHT_THRESHOLDS", "(distance m, rise m)", "LIFT_SLIGHT", f"1.x literal ({ENV_BASE}:342-351)"),
    Threshold("LIFT_LARGE_THRESHOLDS", "(distance m, rise m)", "LIFT_LARGE", f"1.x literal ({ENV_BASE}:353-354)"),
    Threshold("lift grasp gate", "", "LIFT_*", "chosen: LIFT also needs the grasp (`ladder.task_rules`, "
              "`rubric.lift_requires_grasp` default on); 1.x had no gate (env_base.py:342-348)", module=""),
    Threshold("ROTATED_THRESHOLD", "rad", "ROTATED", f"1.x literal ({ENV_BASE}:334-340); the measure is REALM's: "
              "the table-plane heading change (`predicates.heading_delta`), 1.x took the rotation vector's z"),
    Threshold("MOVE_CLOSE_DISTANCE", "m", "MOVE_CLOSE", f"1.x literal ({ENV_BASE}:375, centre distance in 3D)"),
    Threshold("ON_TOP_Z_TOL", "m", "PLACE_INTO, PLACE_ONTO", "chosen: an AABB stand-in for OmniGibson's `OnTop` "
              "state, which 1.x read (env_base.py:377-386)"),
    Threshold("INSIDE_XY_SHRINK", "fraction", "PLACE_INTO", "chosen: an AABB stand-in for OmniGibson's `Inside` "
              "(env_base.py:380); the twin bowl and box are read through their measured interiors"),
    Threshold("SUPPORT_TOL_FRACTION", "of the object's height", "PLACE_INTO, PLACE_ONTO", "chosen (P8 S2): supported "
              "by the target's surface, not hovering"),
    Threshold("SUPPORT_TOL_MIN", "m", "PLACE_INTO, PLACE_ONTO", "chosen (P8 S2): contact offsets and extent error"),
    Threshold("SUPPORT_TOL_MAX", "m", "PLACE_INTO, PLACE_ONTO", "chosen (P8 S2): never more than ON_TOP_Z_TOL"),
    Threshold("REST_SPEED_MPS", "m/s", "PLACE_INTO, PLACE_ONTO", "chosen: REALM's own, signed off by the maintainer "
              "2026-11-22 (at rest on the target, 3.3 mm per 15 Hz step)"),
    Threshold("SWITCH_TOGGLE_FRACTION", "of the joint range", "TOGGLED_ON", "chosen: 1.x read OmniGibson's "
              "`ToggledOn` state (env_base.py:388-390); REALM reads the rocker joint past half its range"),
    Threshold("JOINT_MOVE_THRESHOLD", "of the joint range", "TOUCH_AND_MOVE_JOINT", f"1.x literal and rule "
              f"({ENV_BASE}:285-290): open_drawer needs `init - openness < 0.025` (met with no motion), "
              f"close_drawer `> 0.025`"),
    Threshold("OPEN_JOINT_SMALL", "of the joint range", "OPEN_JOINT_SMALL", f"1.x literal ({ENV_BASE}:306-307)"),
    Threshold("OPEN_JOINT_LARGE", "of the joint range", "OPEN_JOINT_LARGE", f"1.x literal ({ENV_BASE}:309-310)"),
    Threshold("OPEN_JOINT_FULL", "of the joint range", "OPEN_JOINT_FULL", f"1.x literal ({ENV_BASE}:312-313)"),
    Threshold("CLOSE_JOINT_SMALL", "of the joint range", "CLOSE_JOINT_SMALL", f"1.x literal ({ENV_BASE}:315-316)"),
    Threshold("CLOSE_JOINT_LARGE", "of the joint range", "CLOSE_JOINT_LARGE", f"1.x literal ({ENV_BASE}:318-319)"),
    Threshold("CLOSE_JOINT_FULL", "of the joint range", "CLOSE_JOINT_FULL", f"1.x literal ({ENV_BASE}:321-322); "
              "openness is the fraction over the joint limits, as 1.x (env_base.py:276-278)"),
    Threshold("FINAL_HOLD_S", "s", "the last stage of every ladder", "chosen: the success hold, 8 control steps at "
              "15 Hz (`ladder.hold_steps`); 1.x credited on the first true step (env_base.py:207-215)",
              module="realm.environments.ladder"),
)


def threshold_rows() -> list:
    "Every :data:`THRESHOLDS` row with its value as the code holds it."
    return [dict(name=t.name, value=t.value() if t.module else "on", unit=t.unit, stages=t.stages, source=t.source)
            for t in THRESHOLDS]


def results() -> list:
    "Every case with its computed outcome."
    return [dict(stage=c.stage, engine=c.engine, question=c.question, state=c.state, expect=c.expect,
                 credited=c.run()) for c in CASES]


def markdown(rows=None) -> str:
    "One table per stage kind, in CASES order."
    rows = results() if rows is None else rows
    out, stage = [], None
    for row in rows:
        if row["stage"] != stage:
            stage = row["stage"]
            out += ["", f"#### {stage}", "", "| question | engine | state | credited |", "|---|---|---|---|"]
        out.append(f"| {row['question']} | {row['engine']} | {row['state']} | {'yes' if row['credited'] else 'no'} |")
    return "\n".join(out).lstrip() + "\n"


#: Ladder of each twin task type (task_progressions.yaml), for the page's stage-kind index.
TWIN_TYPES = ("put", "pick", "rotate", "push", "stack", "open_drawer", "close_drawer")


def cheapest(rows) -> dict:
    "Per stage: the credited row the audit lists first, its cheapest satisfying state."
    out = {}
    for row in rows:
        if row["credited"] and row["stage"] not in out:
            out[row["stage"]] = row["state"]
    return out


def release_page() -> str:
    "The R5.2 page: per stage kind its cheapest satisfying state, the thresholds and their sources, the tables."
    from realm.environments.ladder import stage_lists

    rows = results()
    ladders = stage_lists()
    used = {s: [t for t in TWIN_TYPES if s in ladders[t]] for t in TWIN_TYPES for s in ladders[t]}
    first = cheapest(rows)
    lines = ["| stage | task types | cheapest satisfying state (the earlier stages done) |", "|---|---|---|"]
    lines += [f"| {s} | {', '.join(types)} | {first.get(s, 'not audited')} |" for s, types in used.items()]
    lines += ["", "## Thresholds and their sources", "", "| constant | value | unit | stages | source |",
              "|---|---|---|---|---|"]
    lines += [f"| `{t['name']}` | {t['value']} | {t['unit']} | {t['stages']} | {t['source']} |"
              for t in threshold_rows()]
    lines += ["", "## Every case", "", markdown(rows)]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    print(release_page() if "--release" in sys.argv[1:] else markdown())
