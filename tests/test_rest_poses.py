"""Free objects are planned on a stable rest of their collision shape (realm.environments.rest_poses). Host only.

Why: across the Newton twin matrix 438 of 8,998 movable objects ended more than 2 cm from their planned
centre, almost all ovoid produce on one convex hull planned upright, which is not a rest of the hull: after the
reset drop they turned 110-170 deg and rolled 3-12 cm, on PhysX as on Newton.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments import rest_poses as rp
from realm.environments.planner import build_plan
from realm.environments.resting import container_top
from realm.environments.spec import EnvSpec, ObjectSpec, RobotSpec
from tests._sweeps import TYPE_TASKS, cases

TWINS = ("pick_spoon", "pick_water_bottle", "push_switch", "put_banana_into_box", "put_green_block_into_bowl",
         "rotate_marker", "rotate_mug", "stack_cubes")
BOX = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])


def _ellipsoid(a, b, c, n=2000):
    "Points on an ellipsoid with semi-axes a, b, c (a fixed lattice: deterministic)."
    k = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    return np.c_[a * np.sin(phi) * np.cos(theta), b * np.sin(phi) * np.sin(theta), c * np.cos(phi)]


def _data(**assets):
    "In-memory rest_poses data: {key: (extent, hull points about the box centre, centres of mass)}."
    out = {}
    for key, (points, coms) in assets.items():
        points = np.asarray(points, float)
        out[key] = (points.max(0) - points.min(0), points, np.asarray(coms, float).reshape(-1, 3))
    return out


def _obj(asset="thing", extent=None, quat=(0.0, 0.0, 0.0, 1.0), position=(0.5, 0.0, 0.85), role="distractor", data=None):
    native = list(data[asset][0]) if data is not None else None
    return ObjectSpec(name=asset, role=role, kind="simready", asset=asset, position=list(position),
                      orientation=list(quat), native_extent=native, bounding_box=extent)


def _spec(*objects):
    table = ObjectSpec(name="table", role="surface", kind="primitive", primitive={"shape": "cube"},
                       position=[0.5, 0.0, 0.4], bounding_box=[1.0, 1.0, 0.8], fixed_base=True)
    main = ObjectSpec(name="main", role="main", kind="primitive", primitive={"shape": "cube"},
                      position=[0.3, 0.3, 0.82], bounding_box=[0.04, 0.04, 0.04])
    return EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, main, *objects], cameras=[], lights=[],
                   spawn_bbox=dict(x_min=0.2, x_max=0.8, y_min=-0.4, y_max=0.4, z=0.8))


def _dome():
    "A bun: an ellipsoid cut flat 1 cm below its centre, centre of mass just above the cut's centre."
    points = _ellipsoid(0.03, 0.03, 0.025)
    return points[points[:, 2] > -0.01], [0.0, 0.0, -0.001]


def test_every_side_of_a_cube_is_a_stable_rest_with_a_sixth_of_the_orientations():
    faces = rp.hull_rests(BOX * 0.1, [np.zeros(3)])
    assert len(faces) == 6
    for face in faces:
        assert face.stable and face.tip_deg == pytest.approx(45.0) and face.basin == pytest.approx(1 / 6)
        assert math.isinf(face.barrier_m)              # no rest is lower: nothing to tumble into


def test_a_slab_on_its_narrow_end_is_not_a_stable_rest_and_lying_flat_is():
    faces = {tuple(np.round(f.down, 3)): f for f in rp.hull_rests(BOX * [0.008, 0.04, 0.06], [np.zeros(3)])}
    end = faces[(0.0, 0.0, -1.0)]
    assert end.rest and end.tip_deg < rp.MIN_TIP_DEG and not end.stable      # balances, barely
    assert faces[(1.0, 0.0, 0.0)].stable and faces[(-1.0, 0.0, 0.0)].stable
    # outside the height window the reset drop does not knock a body over: a lying card, a tall bottle
    assert all(f.stable for f in rp.hull_rests(BOX * [0.002, 0.04, 0.06], [np.zeros(3)]) if f.rest and abs(f.down[0]) > 0.99)
    tall = {tuple(np.round(f.down, 3)): f for f in rp.hull_rests(BOX * [0.03, 0.06, 0.2], [np.zeros(3)])}
    assert tall[(0.0, 0.0, -1.0)].stable


def test_a_bun_on_its_round_side_turns_onto_its_flat_keeping_its_yaw():
    data = _data(bun=_dome())
    yaw = Rotation.from_euler("z", 0.7)
    side = yaw * Rotation.from_euler("x", np.pi / 2)
    obj = _obj("bun", quat=side.as_quat(), data=data)
    assert rp.at_rest(obj, data) is False
    quat = rp.rest_orientation(obj, data)
    assert rp.at_rest(_obj("bun", quat=quat, data=data), data) is True
    tilt = Rotation.from_quat(quat) * side.inv()     # applied in the env frame, about a horizontal axis
    assert abs(tilt.as_rotvec()[2]) < 1e-9
    assert np.degrees(np.linalg.norm(tilt.as_rotvec())) == pytest.approx(90.0, abs=10.0)
    assert rp.at_rest(_obj("bun", quat=yaw.as_quat(), data=data), data) is True     # standing on its flat


def test_without_a_stable_rest_an_object_is_left_as_planned():
    "No face holds the body (every rest swapped for a weak one): nothing to turn it onto, the plan is kept."
    data = _data(bun=_dome())
    obj = _obj("bun", quat=Rotation.from_euler("x", np.pi / 2).as_quat(), data=data)
    weak = tuple(rp.Rest(**{**r.__dict__, "firm": False, "target": False}) for r in rp.object_rests(obj, data))
    original = rp.object_rests
    rp.object_rests = lambda o, d=None: weak
    try:
        assert rp.at_rest(obj, data) is False and rp.rest_orientation(obj, data) is None
    finally:
        rp.object_rests = original


def test_an_object_at_a_stable_rest_is_left_exactly_as_planned():
    data = _data(block=(BOX * [0.06, 0.04, 0.02], [0.0, 0.0, 0.0]))
    obj = _obj("block", quat=Rotation.from_euler("z", 1.1).as_quat(), data=data)
    spec = _spec(obj)
    before = spec.object("block").orientation, spec.object("block").position
    assert rp.at_rest(obj, data) is True and rp.settle_rests(spec, data) == []
    assert (spec.object("block").orientation, spec.object("block").position) == before


def test_unknown_assets_and_balls_are_left_as_planned():
    data = _data()
    assert rp.at_rest(_obj("nothing_measured"), data) is None
    ball = ObjectSpec(name="ball", role="distractor", kind="primitive", primitive={"shape": "sphere"},
                      position=[0.5, 0.0, 0.85], bounding_box=[0.05, 0.05, 0.05])
    assert rp.at_rest(ball, data) is None and rp.rest_orientation(ball, data) is None


def test_every_centre_of_mass_must_rest_on_the_face_union_rule():
    points = BOX * [0.1, 0.1, 0.02]
    inside = [0.0, 0.0, 0.0]
    assert next(f for f in rp.hull_rests(points, [inside, [0.049, 0.0, 0.0]]) if f.down[2] < -0.99).rest
    tall = BOX * [0.02, 0.02, 0.2]
    stands = next(f for f in rp.hull_rests(tall, [inside]) if f.down[2] < -0.99)
    leans = next(f for f in rp.hull_rests(tall, [inside, [0.0099, 0.0, -0.05]]) if f.down[2] < -0.99)
    assert stands.rest and leans.rest and leans.tip_deg < stands.tip_deg
    assert not next(f for f in rp.hull_rests(tall, [inside, [0.011, 0.0, -0.05]]) if f.down[2] < -0.99).rest


def test_the_rescale_decides_a_block_squeezed_into_a_slab_lies_down():
    data = _data(block=(BOX * [0.04, 0.04, 0.06], [0.0, 0.0, 0.0]))
    assert rp.at_rest(_obj("block", data=data), data) is True
    slab = _obj("block", extent=[0.008, 0.04, 0.06], data=data)            # VB-MOBJ: the size it is planned at
    assert rp.at_rest(slab, data) is False
    quat = rp.rest_orientation(slab, data)
    assert rp.at_rest(_obj("block", extent=[0.008, 0.04, 0.06], quat=quat, data=data), data) is True


def test_settling_keeps_the_object_on_its_support_and_draws_nothing():
    data = _data(bun=_dome())
    side = Rotation.from_euler("x", np.pi / 2).as_quat()
    spec = _spec(_obj("bun", data=data, quat=side, position=[0.5, 0.0, 0.84]))
    bottom = spec.object("bun").bottom
    state = np.random.default_rng(3).bit_generator.state
    assert rp.settle_rests(spec, data) == ["bun"]
    bun = spec.object("bun")
    assert bun.bottom == pytest.approx(bottom) and rp.at_rest(bun, data) is True
    assert any(n.startswith("rest pose: bun") for n in spec.notes)
    assert rp.settle_rests(spec, data) == []                           # idempotent
    assert np.random.default_rng(3).bit_generator.state == state


@pytest.mark.slow
def test_the_measured_data_carries_its_provenance_and_agrees_with_the_planner():
    import yaml

    raw = yaml.safe_load(rp.REST_POSES_PATH.read_text())
    assert raw["method_version"] == rp.METHOD_VERSION
    assert raw["merge_m"] == rp.MERGE_M and raw["min_barrier_m"] == rp.MIN_BARRIER_M
    assert raw["collider_rules"] == "auto" and raw["collider_rules_version"]
    data = rp.load_rest_poses()
    assert len(data) >= 250
    for key, entry in raw["assets"].items():
        assert entry["hash"] and set(entry["com"]) == {"newton", "physx"}
        obj = _obj(key, data=data)
        assert rp.at_rest(obj, data) is entry["upright"]["stable"], key


@pytest.mark.parametrize("task", TWINS)
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_every_free_object_of_a_twin_plan_stands_on_a_stable_rest(task):
    for kind in ("Default", "V-SC", "VB-MOBJ", "VSB-NOBJ"):
        try:
            plan = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", kind, 2, np.random.default_rng(0),
                              seed=0, run_ids=[0, 1])
        except NotImplementedError:
            continue
        for spec in plan.env_specs:
            held = {r.name for u in spec.objects if container_top(u) is not None for r in spec.riders(u.name)}
            for obj in spec.objects:
                if (obj.role in ("main", "target", "distractor") and not obj.fixed_base and not obj.is_articulated
                        and obj.name not in held):               # an open container's walls hold what is in it
                    faces = rp.object_rests(obj)
                    if faces and any(f.target for f in faces):        # something to turn it onto
                        assert rp.at_rest(obj) is True, (task, kind, obj.name)
