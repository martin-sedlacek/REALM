"""The scoring package (wiki/Simulation-Truth.md S1-S4, S8) on plain inputs: one rule per test, a cheat it refuses and
an honest state it keeps (host; the per-stage tables are tests/test_predicate_audit.py)."""
from __future__ import annotations

import numpy as np
import pytest

from realm.config.shared import CONTACT_FORCE_EPS, FINGER_CLOSURE_FACTOR, SUPPORT_TOL_MIN  # noqa: F401
from realm.environments import interior as I
from realm.environments import predicates as P
from tests._registered import needs_shared, profiles
from tooling.physics import predicate_audit as A

UP = np.array([[0.0, 0.0, 0.0, 1.0]])


def _one(*arrays):
    return [np.asarray(a, float)[None] for a in arrays]


# ------------------------------------------------------------------------------------------------------------------
# S1: PLACE_INTO tests the target's own interior, in its own frame, upright
# ------------------------------------------------------------------------------------------------------------------
def test_cavity_of_the_measured_bowl_not_its_box():
    bowl = A.bowl_interior()
    ext, heights, measured = I.stack([bowl])
    centre = np.array([[0.0, 0.0, A.BOWL[2] / 2]])
    inside = np.array([[0.0, 0.0, 0.03]])                       # on the axis, below the rim
    corner = np.array([[A.CORNER[0], A.CORNER[1], 0.015]])      # inside the square box, outside the rim circle
    assert P.in_cavity(inside, centre, UP, ext, heights, measured).tolist() == [True]
    assert P.in_cavity(corner, centre, UP, ext, heights, measured).tolist() == [False]
    above = np.array([[0.0, 0.0, A.BOWL[2] + 0.01]])
    assert P.in_cavity(above, centre, UP, ext, heights, measured).tolist() == [False]


def test_cavity_turns_with_the_target_and_needs_it_upright():
    bowl = A.bowl_interior()
    ext, heights, measured = I.stack([bowl, bowl, bowl])
    centre = np.tile([0.0, 0.0, A.BOWL[2] / 2], (3, 1))
    quats = np.array([A.quat((0, 0, 1), 45), A.quat((0, 0, 1), 45), A.quat((1, 0, 0), 180)])
    points = np.array([[0.03, 0.0, 0.045], [0.12, 0.0, 0.03], [0.0, 0.0, 0.03]])
    assert P.in_cavity(points, centre, quats, ext, heights, measured).tolist() == [True, False, False]


def test_an_unmeasured_target_is_its_own_box_round_or_square():
    square, disc = I.box_interior((0.1, 0.1, 0.05)), I.box_interior((0.1, 0.1, 0.05), round_=True)
    assert not square.measured and np.all(square.heights == 1.0)
    assert disc.heights[0, 0] == 0.0 and disc.heights[12, 12] == 1.0
    ext, heights, measured = I.stack([square, disc])
    centre = np.tile([0.0, 0.0, 0.025], (2, 1))
    corner = np.tile([0.042, 0.042, 0.02], (2, 1))
    assert P.in_cavity(corner, centre, np.tile(UP, (2, 1)), ext, heights, measured).tolist() == [True, False]
    assert P.in_cavity(np.tile([0.0, 0.0, 0.02], (2, 1)), centre, np.tile(UP, (2, 1)), ext, heights,
                       measured).tolist() == [True, True]


def test_interiors_of_different_grids_do_not_stack():
    with pytest.raises(ValueError, match="different grids"):
        I.stack([I.box_interior((0.1, 0.1, 0.1)), I.box_interior((0.1, 0.1, 0.1), n=12)])


# ------------------------------------------------------------------------------------------------------------------
# S2: placements need support by the target and a release (no pad, hand open)
# ------------------------------------------------------------------------------------------------------------------
def test_support_tolerance_scales_with_the_object_and_is_clipped():
    surface = (np.array([0.10]), np.array([0.10]))
    assert P.resting_on(np.array([0.10 + 0.004]), surface, 0.03).tolist() == [True]       # tol max(6 mm, 5 mm)
    assert P.resting_on(np.array([0.10 + 0.007]), surface, 0.03).tolist() == [False]
    assert P.resting_on(np.array([0.10 + SUPPORT_TOL_MIN * 0.9]), surface, 0.001).tolist() == [True]
    assert P.resting_on(np.array([0.10 + 0.019]), surface, 1.0).tolist() == [True]        # clipped at 2 cm
    assert P.resting_on(np.array([0.10 + 0.021]), surface, 1.0).tolist() == [False]
    assert P.resting_on(np.array([0.10]), (np.array([np.nan]), np.array([np.nan])), 0.03).tolist() == [False]


def test_an_unmeasured_open_target_supports_on_its_floor_and_top():
    "PLACE_INTO into an unmeasured target (its own box): resting on its floor or its top, not hovering inside."
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    tray = (0.2, 0.2, 0.06)
    target = A.resting("target", (0.0, 0.0), tray)
    start = A.droid_snapshot(A._block((0.3, 0.0)), target)

    def credited(z):
        scorer = droid_scorer(["put"], stage_lists(), [True], target_interiors=[I.box_interior(tray)])
        scorer.reset(start)
        now = A.droid_snapshot(A._block((0.0, 0.0), z), target)
        return bool(scorer.one.evaluate("PLACE_INTO", scorer.inputs_of(None, now))[0])

    assert [credited(z) for z in (0.0, 0.02, 0.06)] == [True, False, True]


def test_released_is_no_robot_link_in_contact_whatever_the_hand_shape():
    assert P.released(np.array([False, True])).tolist() == [True, False]


@pytest.mark.parametrize("kw, credited", [
    (dict(finger_force=(1, 0), main_force=1.0, gripper_q=A.CLOSED_Q), False),   # pinned by a closed finger
    (dict(main_force=1.0), False),                                              # resting on the hand, no pad
    (dict(main_force=0.04, gripper_q=A.CLOSED_Q), True),                        # under the threshold, hand closed
    (dict(gripper_q=A.CLOSED_Q), True),                                         # slipped out of a closed hand
])
def test_placement_needs_the_object_free_of_the_robot(kw, credited):
    "Placement credit requires the object to be free of the robot and supported by the target."
    assert A._in_bowl(**kw) is credited


def test_squeezed_against_the_wall_by_one_pad_is_not_placed():
    snap = A.droid_snapshot(A._block((0.04, 0.0), A.bowl_floor((0.04, 0.0))), A._bowl(), finger_force=(1, 0),
                            main_force=1.0)
    assert A._put("PLACE_INTO", snap) is False
    free = A.droid_snapshot(A._block((0.04, 0.0), A.bowl_floor((0.04, 0.0))), A._bowl())
    assert A._put("PLACE_INTO", free) is True


def test_the_final_hold_counts_from_the_release():
    "The PLACE_INTO hold (0.5 s) restarts while a robot link touches the object and completes 0.5 s after release."
    from realm.environments.ladder import hold_steps, stage_lists
    from realm.config.shared import CONTROL_HZ
    from realm.environments.scoring import droid_scorer

    scorer = droid_scorer(["put"], stage_lists(), [True], target_interiors=[A.bowl_interior()])
    scorer.reset(A.droid_snapshot(A._block((0.3, 0.0)), A._bowl()))
    scorer.one.ladder.done[:, :4] = True                      # REACH .. MOVE_CLOSE done
    floor = A.bowl_floor((0.0, 0.0))
    touched = A.droid_snapshot(A._block((0.0, 0.0), floor), A._bowl(), main_force=1.0)
    free = A.droid_snapshot(A._block((0.0, 0.0), floor), A._bowl())
    need = hold_steps(0.5, CONTROL_HZ)
    for _ in range(need + 3):
        scorer.update(touched)
    assert not scorer.success()[0]
    steps = 0
    while not scorer.success()[0]:
        scorer.update(free)
        steps += 1
    assert steps == need


def test_surface_under_a_footprint_follows_the_target_pose():
    cube = A.cube_interior()
    ext, heights, _ = I.stack([cube, cube])
    centre = np.array([[0.0, 0.0, 0.015], [1.0, 0.0, 0.015]])
    box = np.array([[[-0.01, -0.01, 0.03], [0.01, 0.01, 0.06]], [[-0.01, -0.01, 0.03], [0.01, 0.01, 0.06]]])
    low, high = P.surface_under(P.footprint(box), centre, np.tile(UP, (2, 1)), ext, heights)
    assert low[0] == pytest.approx(0.03) and high[0] == pytest.approx(0.03) and np.isnan(low[1])


# ------------------------------------------------------------------------------------------------------------------
# S3: the shared hands' GRASP needs closure, as DROID's
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("closure, held", [(0.0, False), (FINGER_CLOSURE_FACTOR, False), (0.5, True)])
def test_shared_grasp_needs_both_fingers_and_closure(closure, held):
    assert A.shared_credit("GRASP", (True, True), A._block((0.3, 0.0)), closure=closure) is held
    assert A.shared_credit("GRASP", (True, False), A._block((0.3, 0.0)), closure=1.0) is False


@needs_shared
def test_every_shared_robot_gives_its_hands_closure_term():
    "Every shared robot plugin: two finger joints per hand, open != closed, and RobotFacts carries them."
    from realm.environments.shared_scoring import RobotFacts

    for name, make in profiles().items():
        robot = make()
        facts = RobotFacts.of(robot)
        for side in robot.sides:
            opened, closed = np.asarray(facts.finger_open[side]), np.asarray(facts.finger_closed[side])
            assert len(robot.finger_joints[side]) == len(opened) == len(closed), name
            assert np.all(opened != closed), name


def test_a_stand_in_robot_without_finger_joints_scores_no_grasp():
    from realm.environments.shared_scoring import LinkContactInputs, ObjectFacts, RobotFacts, SharedSnapshot, WaveFacts

    wave = WaveFacts(RobotFacts(30.0, {"right": [["a"], ["b"]]}), ObjectFacts(1, contact_cols={"main": [0]}), "main")
    inputs = LinkContactInputs(SharedSnapshot(contact={"a": np.ones((1, 1), bool), "b": np.ones((1, 1), bool)}), wave)
    with pytest.raises(NotImplementedError, match="finger joint positions"):
        inputs.grasped()


# ------------------------------------------------------------------------------------------------------------------
# S4: LIFT_* measures the object's bottom, not its box centre
# ------------------------------------------------------------------------------------------------------------------
def test_lifted_off_reads_the_bottom():
    start = np.zeros((2, 3))
    on_end = np.array([[0.088, 0.0, 0.088], [0.05, 0.0, 0.11]])
    bottom0, bottom = np.zeros(2), np.array([0.0, 0.11])
    assert P.lifted_off(bottom, bottom0, on_end, start, 0.1, 0.05).tolist() == [False, True]
    assert P.lift_and_distance(on_end, start, 0.1, 0.05).tolist() == [True, True]   # what the centre said


def test_droid_reference_keeps_the_box_bottom():
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    start = A.droid_snapshot(A.resting("main", (0.5, 0.0), A.SPOON, z=0.02))
    scorer = droid_scorer(["pick"], stage_lists(), [False])
    scorer.reset(start)
    assert scorer.one.reference.bottom0.tolist() == pytest.approx([0.02])


# ------------------------------------------------------------------------------------------------------------------
# S8: one geometry read (box centres) and one contact threshold for both scorers
# ------------------------------------------------------------------------------------------------------------------
def test_one_contact_threshold():
    import inspect

    assert inspect.signature(P.contact).parameters["eps"].default == CONTACT_FORCE_EPS == 0.05
    touch = A.droid_snapshot(A._block((0.3, 0.0)), main_force=0.04)
    assert not A.droid_credit("put", "REACH", A._REACH_START, touch)
    assert A.droid_credit("put", "REACH", A._REACH_START, A.droid_snapshot(A._block((0.3, 0.0)), main_force=0.06))


def _shared_inputs(main_pose, frames):
    from realm.environments.shared_scoring import LinkContactInputs, ObjectFacts, RobotFacts, SharedSnapshot, WaveFacts

    wave = WaveFacts(RobotFacts(30.0, {}), ObjectFacts(len(main_pose[0]), box_frames=frames), "main", "target")
    return LinkContactInputs(SharedSnapshot(main_pose=main_pose, target_pose=main_pose), wave)


def test_shared_positions_are_box_centres():
    "The root pose carries the box centre offset (turned with the body), as DROID's centres are read."
    yaw90 = np.array([[np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]])      # wxyz, 90 deg about z
    pose = (np.array([[1.0, 0.0, 0.0]]), yaw90)
    x = _shared_inputs(pose, {"main": ((0.1, 0.0, 0.05), (1.0, 0.0, 0.0, 0.0)),
                              "target": ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))})
    np.testing.assert_allclose(x.main_position(), [[1.0, 0.1, 0.05]], atol=1e-12)
    np.testing.assert_allclose(x.target_position(), [[1.0, 0.0, 0.0]], atol=1e-12)


def test_an_articulated_targets_box_frame_undoes_its_root_rotation():
    "Root link turned in its box frame (``root_quat``): the target's frame is the box's, not the root link's."
    root = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])          # 90 deg about x, wxyz
    pose = (np.zeros((1, 3)), root[None])
    x = _shared_inputs(pose, {"main": ((0.0, 0.0, 0.0), tuple(root)), "target": ((0.0, 0.0, 0.0), tuple(root))})
    _, quat = x.target_frame()
    assert P.upright(quat).tolist() == [True]


def test_shared_inputs_without_box_frames_refuse_positions():
    x = _shared_inputs((np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]])), {})
    with pytest.raises(NotImplementedError, match="box frame"):
        x.main_position()


# ------------------------------------------------------------------------------------------------------------------
# the wave: each env's own target interior
# ------------------------------------------------------------------------------------------------------------------
def test_droid_wave_reads_each_groups_own_interiors():
    "Two groups (put into the bowl, stack on the cube) in one wave: each reads its own envs' interiors."
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    bowl, cube = A.bowl_interior(), A.cube_interior()
    scorer = droid_scorer(["put", "stack", "put"], stage_lists(), [True] * 3, target_interiors=[bowl, cube, bowl])
    one = A.droid_snapshot(A._block((0.0, 0.0)), A._bowl())
    measured = {}
    for rows, key, _ in scorer.groups:
        x = scorer.inputs_of(key, one.take(np.zeros(len(rows), int)))
        measured[key[0]] = (rows.tolist(), x.target_interior()[2].tolist())
    assert measured == {"put": ([0, 2], [True, True]), "stack": ([1], [False])}


def test_a_placement_without_interiors_is_refused_by_name():
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    scorer = droid_scorer(["put"], stage_lists(), [True])
    snap = A.droid_snapshot(A._block((0.0, 0.0)), A._bowl())
    scorer.reset(snap)
    with pytest.raises(NotImplementedError, match="target interiors"):
        scorer.one.evaluate("PLACE_INTO", scorer.inputs_of(None, snap))


def test_placed_for_the_drop_count_is_where_and_support_not_the_release():
    "At the step a grasp ends one pad may still touch: the drop count's placed() does not need the release."
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    scorer = droid_scorer(["put"], stage_lists(), [True], target_interiors=[A.bowl_interior()])
    scorer.reset(A.droid_snapshot(A._block((0.3, 0.0)), A._bowl()))
    closing = A.droid_snapshot(A._block((0.0, 0.0), A.bowl_floor((0.0, 0.0))), A._bowl(), finger_force=(1, 0),
                               main_force=1.0, gripper_q=A.CLOSED_Q / 2)
    scorer.observe(closing)
    assert scorer.placed().tolist() == [True]
    assert scorer.one.value("PLACE_INTO").tolist() == [False]


def test_a_placement_needs_the_object_at_rest():
    "Free of the robot and over the bowl's floor but still moving (shoved with its container): no credit until it rests."
    from realm.config.shared import CONTROL_HZ, REST_SPEED_MPS
    from realm.environments.ladder import hold_steps, stage_lists
    from realm.environments.scoring import droid_scorer

    scorer = droid_scorer(["put"], stage_lists(), [True], target_interiors=[A.bowl_interior()])
    scorer.reset(A.droid_snapshot(A._block((0.3, 0.0)), A._bowl()))
    scorer.one.ladder.done[:, :4] = True
    floor = A.bowl_floor((0.0, 0.0))
    step = 2 * REST_SPEED_MPS / CONTROL_HZ          # twice the rest speed, along y
    for k in range(3 * hold_steps(0.5, CONTROL_HZ)):
        scorer.update(A.droid_snapshot(A._block((0.0, step * k - 0.03), floor),
                                       A._bowl()))
    assert not scorer.success()[0]
    for _ in range(hold_steps(0.5, CONTROL_HZ) + 1):       # a new snapshot per control step, as the env reads
        scorer.update(A.droid_snapshot(A._block((0.0, 0.0), floor), A._bowl()))
    assert scorer.success()[0]


def _moving_put(target_xy, block_xy, steps):
    "A put scorer stepped through ``steps`` snapshots: the tray at ``target_xy(k)``, the block on its floor at ``block_xy(k)``."
    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    tray = (0.2, 0.2, 0.06)
    scorer = droid_scorer(["put"], stage_lists(), [True], target_interiors=[I.box_interior(tray)])
    scorer.reset(A.droid_snapshot(A._block((0.6, 0.0)), A.resting("target", (0.0, 0.0), tray)))
    scorer.one.ladder.done[:, :4] = True
    for k in range(steps):
        scorer.update(A.droid_snapshot(A._block(block_xy(k)), A.resting("target", target_xy(k), tray)))
    return bool(scorer.success()[0])


def test_at_rest_is_relative_to_the_moving_target():
    "A tray on a belt at 0.1 m/s carrying the block: credited; the block sliding 0.1 m/s inside the moving tray: not."
    from realm.config.shared import CONTROL_HZ
    from realm.environments.ladder import hold_steps

    v = 0.1 / CONTROL_HZ
    n = hold_steps(0.5, CONTROL_HZ) + 1
    assert _moving_put(lambda k: (v * k, 0.0), lambda k: (v * k, 0.0), n)                 # riding the belt
    assert not _moving_put(lambda k: (v * k, 0.0), lambda k: (v * k, -0.06 + v * k), 3 * n)   # sliding inside


def test_hanging_over_the_rim_and_sunk_into_the_target_are_refused():
    "A block straddling the bowl's rim (half outside it); a block sunk 2 cm into the bowl's floor or the stack cube."
    for x in (0.085, 0.095):
        assert A._put("PLACE_INTO", A.droid_snapshot(A._block((x, 0.0), A.BOWL[2]), A._bowl())) is False
    floor = A.bowl_floor((0.0, 0.0))
    assert A._put("PLACE_INTO", A.droid_snapshot(A._block((0.0, 0.0), floor - 0.02), A._bowl())) is False
    assert A._stack(A.resting("main", (0.0, 0.0), A.CUBE, z=0.03 - 0.025)) is False


# ------------------------------------------------------------------------------------------------------------------
# One geometry for both engines: the scorers' boxes are the world boxes of the object's own points
# ------------------------------------------------------------------------------------------------------------------
def _banana(radius=0.12, span_deg=45.0, tube=0.017, n=25, ring=12):
    "A crescent (a tube along an arc), its points centred on their box: ((P, 3) points, (3,) extent)."
    arc = np.radians(np.linspace(-span_deg, span_deg, n))
    turn = np.linspace(0.0, 2 * np.pi, ring, endpoint=False)
    points = np.array([[radius * np.sin(t), 0.0, radius * (1 - np.cos(t))]
                       + tube * (np.cos(b) * np.array([-np.sin(t), 0.0, np.cos(t)]) + np.sin(b) * np.array([0, 1, 0]))
                       for t in arc for b in turn])
    low, high = points.min(axis=0), points.max(axis=0)
    return points - (low + high) / 2, high - low


def _reader(objects, geometry=None):
    "A one-env ``ObjectStateReader`` of movable objects {name: (extent, centre, xyzw)}: (main Body, target Body)."
    from types import SimpleNamespace

    from realm.environments.object_snapshot import ObjectStateReader
    from realm.environments.spec import ObjectSpec

    handles = [{name: SimpleNamespace(
        spec=ObjectSpec(name=name, role="main" if k == 0 else "target", kind="primitive", position=[0.0, 0.0, 0.0],
                        bounding_box=list(extent), primitive={"shape": "cube"}),
        key=name, inst=0, has_view=True, articulated=False, joint_id=None, joint_limits=None, origin_offset=None,
        root_link_offset=None) for k, (name, (extent, _, _)) in enumerate(objects.items())}]
    reader = ObjectStateReader(handles, geometry)
    poses = {name: (np.array([centre], float), np.array([quat], float))
             for name, (_, centre, quat) in objects.items()}
    rows = reader.read_arrays(poses, {}, np.zeros((1, 3)))
    return tuple(reader.body(rows, [name]) for name in objects)


def test_a_tilted_banana_on_end_in_an_upright_box_is_supported_without_an_allowance():
    """A banana leaning 45 degrees on its tip on an upright box's floor, free and at rest: credited from its own
    points (its real lowest point on the floor). The planned box turned with it reads 2.8 cm under the floor, past
    the 2 cm tolerance: the proxy the half-height allowance hid is refused, and sunk or hovering it is refused."""
    from dataclasses import replace

    from scipy.spatial.transform import Rotation

    from realm.environments.ladder import stage_lists
    from realm.environments.scoring import droid_scorer

    points, extent = _banana()
    tray = (0.25, 0.25, 0.15)
    tilt = A.quat((0, 1, 0), 45)
    lowest = float(Rotation.from_quat(tilt).apply(points)[:, 2].min())

    def credited(floor_gap, geometry=True):
        objects = {"banana": (extent, (0.0, 0.0, floor_gap - lowest), tilt),
                   "tray": (tray, (0.0, 0.0, tray[2] / 2), A.IDENTITY)}
        main, target = _reader(objects, {(0, "banana"): points} if geometry else None)
        start = A.droid_snapshot(A._block((0.3, 0.0)), A.resting("tray", (0.0, 0.0), tray))
        now = replace(start, main=main, target=target)
        scorer = droid_scorer(["put"], stage_lists(), [True], target_interiors=[I.box_interior(tray)])
        scorer.reset(start)
        return bool(scorer.one.evaluate("PLACE_INTO", scorer.inputs_of(None, now))[0]), float(main.aabb_min[0, 2])

    ok, bottom = credited(0.0)
    assert ok and bottom == pytest.approx(0.0, abs=1e-9)
    proxy_ok, proxy_bottom = credited(0.0, geometry=False)
    assert proxy_bottom < -0.02 and not proxy_ok
    assert not credited(-0.03)[0]          # sunk 3 cm into the floor
    assert not credited(0.03)[0]           # hovering 3 cm above it


def test_droid_geometry_boxes_are_the_shared_engines_object_boxes():
    "DROID's geometry box of an object is the shared engine's ``object_aabb`` formula on the same points and pose."
    from scipy.spatial.transform import Rotation

    from realm.geometry import transformed_bounds

    points, extent = _banana()
    rng = np.random.default_rng(5)
    for _ in range(5):
        quat, centre = Rotation.random(random_state=rng).as_quat(), rng.normal(size=3)
        main, _ = _reader({"banana": (extent, centre, quat), "tray": ((0.2, 0.2, 0.1), (1.0, 0.0, 0.0), A.IDENTITY)},
                          {(0, "banana"): points})
        shared = transformed_bounds(points, centre[None], np.r_[quat[3], quat[:3]][None])[0]
        np.testing.assert_allclose(np.stack([main.aabb_min[0], main.aabb_max[0]]), shared, atol=1e-12)


# ------------------------------------------------------------------------------------------------------------------
# PLACE_ONTO on a target the plan lays on its side, or on a measured dish (R5.3 A-R56.i): its rest frame and surface
# ------------------------------------------------------------------------------------------------------------------
def _target(asset, position, orientation, bounding_box, native_extent, offset):
    from realm.environments.spec import ObjectSpec

    return ObjectSpec(name="bowl", role="target", kind="simready", position=list(position),
                      orientation=list(orientation), asset=asset, bounding_box=bounding_box,
                      native_extent=native_extent, native_origin_offset=offset)


#: put_green_block_into_bowl SB-VRB s1234 (plan at 76c8efe9 = main): the three stack receivers of the 16-env wave.
LAID = (0.7071067811865476, 0.0, -0.7071067811865476, 0.0)
TRAY = _target("dishware_plastic_tray_a01", (0.5584, -0.1532, 0.8045472222222222), (0.0, 0.0, -1.0, 0.0),
               [0.17520185185185183, 0.185, 0.014594444444444443], [0.2557, 0.27, 0.0213], [0.0, 0.0, 0.011])
BOARD = _target("kitchenware_cuttingBoard_a01", (0.5584, -0.1532, 0.8005568750000001), LAID,
                [0.00661375, 0.09920625, 0.185], [0.0143, 0.2145, 0.4], [0.0, 0.0, 0.2])
PLATE = _target("dishware_plastic_smallPlate_a01", (0.5584, -0.1532, 0.82), (0.0, 0.0, -1.0, 0.0), None,
                [0.0992, 0.0992, 0.0455], [0.0, 0.0, 0.023])
CUBE_HALF = 0.015
#: The cube's centre at the end of the GPU reference (q26_split_ref16, PhysX, 76c8efe9), env by receiver.
ENDS = {0: (TRAY, (0.5579, -0.1487, 0.8138)), 2: (TRAY, (0.5573, -0.1495, 0.8138)), 11: (TRAY, (0.5585, -0.1497, 0.8138)),
        3: (BOARD, (0.5582, -0.1533, 0.8189)), 5: (BOARD, (0.5582, -0.1533, 0.8189)),
        15: (BOARD, (0.5582, -0.1533, 0.8189)), 13: (PLATE, (0.5509, -0.1546, 0.8174))}


class _Placed:
    """Ladder inputs of one env per row: a cube (box centre +- CUBE_HALF, or an explicit box) on a planned target at
    its planned pose (or ``quats``), its interior from ``interior_of``."""

    PROVIDES = frozenset({"boxes", "frame", "contact"})

    def __init__(self, rows, touching=False, quats=None, boxes=None):
        from realm.sim.frames import aabb_bounds

        self.targets = [t for t, _ in rows]
        self.num_envs = len(rows)
        centres = np.array([c for _, c in rows], float)
        self.boxes = (np.stack([centres - CUBE_HALF, centres + CUBE_HALF], axis=1) if boxes is None
                      else np.asarray(boxes, float))
        self.quats = np.array([t.orientation for t in self.targets] if quats is None else quats, float)
        self.tboxes = np.array([np.stack(aabb_bounds(t.position, t.extent, t.orientation)) for t in self.targets])
        self.interiors = [I.interior_of(t) for t in self.targets]
        self.touch = np.full(self.num_envs, touching)

    def main_box(self):
        return self.boxes

    def main_centre(self):
        return self.boxes.mean(axis=1)

    def target_box(self):
        return self.tboxes

    def target_frame(self):
        return np.array([t.position for t in self.targets], float), self.quats

    def target_interior(self):
        return I.stack(self.interiors)

    def target_rest(self):
        return I.rests(self.interiors)

    def touching(self, name=None):
        return self.touch


def _place_onto(x, check=False):
    from realm.environments import ladder as L

    class R:
        opts: dict = {}

    if check:
        return np.asarray(L._placement("PLACE_ONTO")(x, None, R, None), bool)
    return np.asarray(L.PLACEMENT_GEOMETRY["PLACE_ONTO"](x, R), bool)


def test_a_laid_target_is_read_in_its_rest_frame():
    """The board is authored standing (0.4 m along its z) and laid flat by the plan: its rest frame's z is the body
    axis the plan points up, its extent the box in that frame (6.6 mm thick), a solid unmeasured top. An upright
    target keeps the identity and its own extent."""
    board, tray = I.interior_of(BOARD), I.interior_of(TRAY)
    assert not board.measured and board.rest != I.IDENTITY_XYZW
    np.testing.assert_allclose(board.extent, [0.09920625, 0.185, 0.00661375])
    assert tray.rest == I.IDENTITY_XYZW and I.rest_rotation(TRAY.orientation) is None
    np.testing.assert_allclose(tray.extent, TRAY.extent)


def test_the_recorded_stack_end_states_are_placed():
    """The GPU reference's end states: the tray envs as before (3/3), the laid board 3/3 and the measured small plate
    1/1 (the cube on its floor, 40 mm under its box top), each released and at rest on the receiver."""
    envs = sorted(ENDS)
    x = _Placed([ENDS[i] for i in envs])
    assert _place_onto(x).all() and _place_onto(x, check=True).all(), dict(zip(envs, _place_onto(x)))


def test_the_tray_reads_as_it_did_before_rest_frames():
    "An upright unmeasured target: PLACE_ONTO's where is the box-top rule (identity rest frame, same values)."
    from realm.environments import ladder as L

    x = _Placed([ENDS[0], ENDS[2], ENDS[11]])
    tbox, mbox = x.target_box(), x.main_box()
    box_top = P.on_top_aabb(mbox[..., 0, :], x.main_centre(), tbox[..., 0, :], tbox[..., 1, :])

    class R:
        opts: dict = {}

    np.testing.assert_array_equal(L._placement_where("PLACE_ONTO", x, R), box_top)
    centre, quat = L._rest_frame(x)
    assert quat is x.quats


def _board_rows(*centres):
    return [(BOARD, c) for c in centres]


def test_a_cube_beside_the_board_is_not_on_it():
    "On the table 5 cm beyond the board's edge (its bottom on the table, 6.6 mm under the board's top)."
    lo, hi = _Placed(_board_rows((0, 0, 0))).tboxes[0]
    x = _Placed(_board_rows((hi[0] + 0.05, -0.1532, lo[2] + CUBE_HALF)))
    assert not _place_onto(x).any() and not _place_onto(x, check=True).any()


def test_a_cube_leaning_on_the_board_edge_is_not_on_it():
    "Turned 45 deg about y, one edge on the table, leaning on the board's edge: half its footprint off the board."
    lo, hi = _Placed(_board_rows((0, 0, 0))).tboxes[0]
    half = CUBE_HALF * np.sqrt(2.0)
    centre = np.array([hi[0], -0.1532, lo[2] + half])
    box = np.stack([centre - [half, CUBE_HALF, half], centre + [half, CUBE_HALF, half]])
    x = _Placed(_board_rows(tuple(centre)), boxes=box[None])
    assert not _place_onto(x).any() and not _place_onto(x, check=True).any()


def test_a_cube_held_5_mm_above_the_board_is_not_placed():
    "In the closed hand 5 mm over the board: geometry may agree, the stage needs the release."
    top = _Placed(_board_rows((0, 0, 0))).tboxes[0][1][2]
    x = _Placed(_board_rows((0.5582, -0.1533, top + 0.005 + CUBE_HALF)), touching=True)
    assert not _place_onto(x, check=True).any()


def test_a_cube_on_a_tilted_board_is_not_on_it():
    """The board tilted 30 deg off the table (about the world x axis) with the cube resting on its centre: the rest
    frame is no longer upright, so neither the where nor the support test passes."""
    from scipy.spatial.transform import Rotation

    tilted = (Rotation.from_euler("x", 30, degrees=True) * Rotation.from_quat(LAID)).as_quat()
    x = _Placed(_board_rows((0.5582, -0.1533, 0.8189)), quats=[tilted])
    assert not _place_onto(x).any() and not _place_onto(x, check=True).any()


def test_measured_is_the_top_profiles_table_and_nothing_else(tmp_path):
    """Which targets read their surface (PLACE_ONTO's on-surface clause) is data: a ``containers`` row of
    top_profiles.yaml at a scale the collider ladder leaves open. The same planned plate is measured with its row and
    a box without it; the shipped table decides the SB-VRB receivers (small plate measured, the tray scaled below its
    row's open scale is not, the laid board never)."""
    import yaml

    from realm.environments.resting import CONTAINER_SCALE_MARGIN, PROFILES_PATH, load_profiles, profile_key

    shipped = load_profiles()
    assert I.interior_of(PLATE, shipped).measured and profile_key(PLATE) in shipped["containers"]
    tray_row = shipped["containers"].get(profile_key(TRAY))
    assert not I.interior_of(TRAY, shipped).measured
    assert tray_row is None or min(TRAY.scale) < tray_row[1] * CONTAINER_SCALE_MARGIN
    assert not I.interior_of(BOARD, shipped).measured
    data = yaml.safe_load(PROFILES_PATH.read_text())
    data["containers"].pop(profile_key(PLATE))
    without = tmp_path / "top_profiles.yaml"
    without.write_text(yaml.safe_dump(data))
    assert not I.interior_of(PLATE, load_profiles(without)).measured
