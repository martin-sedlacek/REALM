"""A-R40.1: every planned box is the bound of the delivered collider under the planned rotation (host, dummy hulls).

R2.3 (PhysX SB-VRB s2026 put_banana_into_box, env 9): an orange turned 166 deg onto its rest was planned with its
rotated extent box on the tray's top, so its collider (a rounded hull far inside the turned box's corners) started
20 mm above the tray; on main 99 of the 340 R4.3 twin cells planned objects this way (up to 51 mm in the air) or with a
proud hull 1.2 mm into the counter. ``realm.environments.collider_hull.planned_z`` is the one rule, read by
``ObjectSpec.height`` / ``bottom`` / ``rest_bottom_at`` and ``tooling.physics.reset_geometry``; ``rest_authored``
rests the twin's authored layout on it.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments import collider_hull as ch
from realm.environments import rest_poses as rp
from realm.environments.layout_rules import AUTHORED, legalize
from realm.environments.spec import EnvSpec, ObjectSpec, RobotSpec
from tooling.physics import reset_geometry as G

TOP = 0.8


def _ball(r=0.05, n=400):
    "Points on a sphere of radius ``r`` (a fixed lattice): its box is the cube of side 2r."
    k = np.arange(n) + 0.5
    phi, theta = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    pts = np.c_[r * np.sin(phi) * np.cos(theta), r * np.sin(phi) * np.sin(theta), r * np.cos(phi)]
    return np.vstack([pts, [[0, 0, r], [0, 0, -r], [r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0]]])


def _cube(half, proud=0.0):
    "A box hull of half sides ``half``; ``proud`` (m) of it stands outside the extent box in z (an inflated collider)."
    unit = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return unit * np.asarray(half, float) + np.array([[0, 0, proud * np.sign(z)] for z in unit[:, 2]])


@pytest.fixture
def hulls(monkeypatch):
    "Dummy measured hulls in place of rest_poses.yaml: {key: (extent, hull, coms)}; the planned-box cache cleared."
    data = {"ball": (np.full(3, 0.1), _ball(), np.zeros((1, 3))),
            "near": (np.full(3, 0.1), _cube([0.05, 0.05, 0.0495]), np.zeros((1, 3))),    # 0.5 mm inside: the box
            "proud": (np.array([0.1, 0.1, 0.02]), _cube([0.05, 0.05, 0.01], proud=0.002), np.zeros((1, 3)))}
    for module in (ch, rp):   # rest_poses binds it too (object_rests, settle_rests)
        monkeypatch.setattr(module, "load_rest_poses", lambda path=None: data)
    monkeypatch.setattr(ch, "_PLANNED_Z", {})
    return data


EXTENTS = {"proud": [0.1, 0.1, 0.02]}


def _obj(asset, quat=(0, 0, 0, 1), position=(0.5, 0.0, 0.85), name=None, role="distractor"):
    return ObjectSpec(name=name or asset, role=role, kind="simready", asset=asset, position=list(position),
                      orientation=list(quat), bounding_box=EXTENTS.get(asset, [0.1, 0.1, 0.1]))


def _tilt(deg, axis="x"):
    return [float(v) for v in Rotation.from_euler(axis, deg, degrees=True).as_quat()]


def _box_height(o):
    return float(np.abs(Rotation.from_quat(o.orientation).as_matrix()[2]) @ np.asarray(o.extent, float))


def test_a_turned_round_collider_is_planned_by_its_own_bound(hulls):
    """Turned 45 deg, the ball's extent box is 14.1 cm tall but its collider 10 cm: the planned box is the collider's,
    and resting it puts the collider (not the box) on the support."""
    o = _obj("ball", _tilt(45))
    assert _box_height(o) == pytest.approx(0.1 * math.sqrt(2))
    assert o.height == pytest.approx(0.1, abs=1e-3)           # the lattice sphere: inscribed
    o.rest_bottom_at(TOP)
    assert o.bottom == pytest.approx(TOP)
    assert o.position[2] + rp.delivered_z(o)[0] == pytest.approx(TOP)          # the collider touches, 0 clearance
    assert o.position[2] == pytest.approx(TOP + 0.05, abs=1e-3)


def test_upright_and_near_box_colliders_keep_the_box_bit_for_bit(hulls):
    """A collider within COLLIDER_BOUND_TOL_M of its box (upright, or a hull 0.5 mm inside it) keeps the old box:
    ``planned_z`` is None and height / bottom / rest_bottom_at are the extent formulas exactly."""
    for o in (_obj("ball"), _obj("ball", _tilt(30, "z")), _obj("near"), _obj("unknown", _tilt(40))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # "unknown": the counted fallback (tested below)
            assert o.planned_z() is None
        h = sum(abs(r) * e for r, e in zip(Rotation.from_quat(o.orientation).as_matrix()[2], o.extent))
        assert o.height == pytest.approx(h, abs=1e-15)
        assert o.bottom == o.position[2] - o.height / 2
        o.rest_bottom_at(TOP)
        assert o.position[2] == TOP + o.height / 2


def test_a_proud_collider_is_raised_off_its_support(hulls):
    "A hull 2 mm outside its 2 cm extent box: the planned box is the hull's, so the collider rests on the top."
    o = _obj("proud")
    assert o.planned_z() == pytest.approx((-0.012, 0.012))
    o.rest_bottom_at(TOP)
    assert o.position[2] == pytest.approx(TOP + 0.012)


def _spec(*objects):
    table = ObjectSpec(name="table", role="surface", kind="primitive", primitive={"shape": "cube"},
                       position=[0.6, 0.0, TOP / 2], bounding_box=[0.8, 1.2, TOP], fixed_base=True)
    main = ObjectSpec(name="main", role="main", kind="primitive", primitive={"shape": "cube"},
                      position=[0.9, 0.5, TOP + 0.01], bounding_box=[0.02, 0.02, 0.02])
    return EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, main, *objects], cameras=[], lights=[],
                   spawn_bbox={"x_min": 0.3, "x_max": 0.9, "y_min": -0.4, "y_max": 0.4, "z": TOP})


def _authored(o, bottom):
    "Author ``o`` as the twins do: its extent box's bottom at ``bottom``."
    o.position[2] = bottom + _box_height(o) / 2
    return o


def test_rest_authored_rests_riders_on_the_receivers_planned_top(hulls):
    """The R2.3 layout on dummies: a tray on the table, a turned ball authored with its box on the tray, a cube on
    the ball and a proud slab on the table. ``rest_authored`` (the AUTHORED stage's first rule) drops the ball
    onto the tray by its collider, the cube follows its holder, the slab rises; the tray and the main stay bit for
    bit; a second pass moves nothing."""
    tray = ObjectSpec(name="tray", role="target", kind="primitive", primitive={"shape": "cube"},
                      position=[0.5, 0.0, TOP + 0.0075], bounding_box=[0.3, 0.3, 0.015])
    tray_top = TOP + 0.015
    ball = _authored(_obj("ball", _tilt(166, "x"), (0.5, 0.0, 0.0)), tray_top)
    gap = ball.position[2] + rp.delivered_z(ball)[0] - tray_top       # the collider hangs over its rest (main)
    assert gap == pytest.approx(0.05 * (abs(math.cos(math.radians(166))) + math.sin(math.radians(166))) - 0.05,
                                abs=1e-3)
    cube = ObjectSpec(name="cube", role="distractor", kind="primitive", primitive={"shape": "cube"},
                      position=[0.5, 0.0, 0.0], bounding_box=[0.02, 0.02, 0.02])
    _authored(cube, ball.position[2] + _box_height(ball) / 2)
    slab = _authored(_obj("proud", position=(0.3, -0.3, 0.0), name="slab"), TOP)
    spec = _spec(tray, ball, cube, slab)
    before = {o.name: list(o.position) for o in spec.objects}
    out = legalize(spec, AUTHORED)
    assert out["collider_rest"] == ["slab", "ball", "cube"]
    assert ball.bottom == pytest.approx(tray_top) and ball.position[2] + rp.delivered_z(ball)[0] == pytest.approx(tray_top)
    assert cube.bottom == pytest.approx(ball.bottom + ball.height)
    assert slab.position[2] + rp.delivered_z(slab)[0] == pytest.approx(TOP)
    for name in ("table", "main", "tray"):
        assert spec.object(name).position == before[name]
    assert [o.name for o in spec.riders("tray")] == ["ball"] and [o.name for o in spec.riders("ball")] == ["cube"]
    again = [list(o.position) for o in spec.objects]
    rp.rest_authored(spec)
    assert [list(o.position) for o in spec.objects] == again


def test_turning_a_rider_keeps_its_collider_on_the_receiver(hulls):
    "``replace_object`` (the rest-pose turn) keeps the planned bottom: the turned ball's collider stays on the tray."
    tray = ObjectSpec(name="tray", role="target", kind="primitive", primitive={"shape": "cube"},
                      position=[0.5, 0.0, TOP + 0.0075], bounding_box=[0.3, 0.3, 0.015])
    ball = _obj("ball", position=(0.5, 0.0, TOP + 0.015 + 0.05))
    spec = _spec(tray, ball)
    turned = _obj("ball", _tilt(166, "x"), tuple(ball.position))
    spec.replace_object("ball", turned)
    assert turned.position[2] + rp.delivered_z(turned)[0] == pytest.approx(TOP + 0.015)


# ------------------------------------------------------------------------------------------------
# reset_geometry: planned and delivered boxes
# ------------------------------------------------------------------------------------------------
def test_bound_rows_flag_a_floating_and_a_sinking_collider(hulls, monkeypatch):
    """``reset_geometry.bound_rows``: the turned ball planned by its box floats (main's plan), the proud slab sinks
    1.2 mm; rested by the rule, neither is flagged."""
    ball = _obj("ball", _tilt(45))
    slab = _obj("proud", position=(0.3, -0.3, 0.0), name="slab")
    spec = _spec(_authored(ball, TOP), _authored(slab, TOP))
    monkeypatch.setattr(G, "_env_spec", lambda env_spec: env_spec)
    monkeypatch.setattr(ObjectSpec, "planned_z", lambda self: None)        # main: the box is the planned box
    rows = {r["a"]: r for r in G.bound_rows(spec)}
    assert rows["ball"]["side"] == "float" and rows["ball"]["depth"] == pytest.approx(0.05 * math.sqrt(2) - 0.05, abs=1e-3)
    assert rows["slab"]["side"] == "sink" and rows["slab"]["depth"] == pytest.approx(0.002, abs=1e-6)
    monkeypatch.undo()
    for module in (ch, rp):
        monkeypatch.setattr(module, "load_rest_poses", lambda path=None: hulls)
    monkeypatch.setattr(ch, "_PLANNED_Z", {})
    monkeypatch.setattr(G, "_env_spec", lambda env_spec: env_spec)
    rp.rest_authored(spec)
    assert G.bound_rows(spec) == []


def test_delivered_boxes_judge_the_collider_not_the_box(hulls):
    """A turned ball 2 cm over a block: its rotated extent box reaches into the block, its delivered collider does
    not; a proud slab's delivered collider reaches 2 mm into the table slab its box only touches."""
    block = ObjectSpec(name="block", role="distractor", kind="primitive", primitive={"shape": "cube"},
                       position=[0.5, 0.0, TOP + 0.01], bounding_box=[0.3, 0.3, 0.02])
    ball = _obj("ball", _tilt(45), (0.5, 0.0, TOP + 0.02 + 0.06))
    planned = [G.body(o.name, "dynamic", [(np.asarray(o.position, float), Rotation.from_quat(o.orientation).as_matrix(),
                                           np.asarray(o.extent, float) / 2)]) for o in (block, ball)]
    assert G.pair_rows(planned)[0]["depth"] == pytest.approx(0.05 * math.sqrt(2) - 0.06, abs=1e-4)
    parts, aabb = G.delivered_parts(ball)
    delivered = [planned[0], G.body("ball", "dynamic", parts, aabb=aabb)]
    assert G.pair_rows(delivered) == []
    table = G.body("table", "static", [(np.array([0.5, 0.0, TOP / 2]), np.eye(3), np.array([0.5, 0.5, TOP / 2]))],
                   surface=True, exact=True)
    slab = _obj("proud", position=(0.5, 0.0, TOP + 0.01), name="slab")
    parts, aabb = G.delivered_parts(slab)
    rows = G.pair_rows([table, G.body("slab", "dynamic", parts, aabb=aabb)])
    assert len(rows) == 1 and rows[0]["depth"] == pytest.approx(0.002, abs=1e-6) and rows[0]["exception"] is None


def test_an_unmeasured_object_falls_back_to_its_box_with_a_counted_warning(hulls, monkeypatch):
    """A generated task's asset the rest-pose data does not measure: its planned box is the rotated extent box (no
    crash), and the one counter records it (one warning per asset); primitives and fixed scenery are not counted."""
    from collections import Counter

    monkeypatch.setattr(ch, "MISSING_HULLS", Counter())
    new = _obj("generated_asset", _tilt(40))
    with pytest.warns(UserWarning, match="no measured hull for generated_asset"):
        assert new.planned_z() is None
    assert new.height == pytest.approx(_box_height(new), abs=1e-15)
    new.rest_bottom_at(TOP)
    assert new.bottom == pytest.approx(TOP)
    other = _obj("generated_asset", _tilt(50))                 # a second evaluation of the same asset: counted
    assert other.planned_z() is None
    fixed = ObjectSpec(name="shelf", role="immutable", kind="usd", usd_path="/x/shelf.usda", position=[0.5, 0, 1.0],
                       bounding_box=[0.1, 0.1, 0.1], fixed_base=True)
    sphere = ObjectSpec(name="s", role="distractor", kind="primitive", primitive={"shape": "sphere"},
                        position=[0.5, 0, 1.0], bounding_box=[0.1, 0.1, 0.1])
    assert fixed.planned_z() is None and sphere.planned_z() is None
    assert ch.missing_hulls() == {"generated_asset": 2}


# ------------------------------------------------------------------------------------------------
# rest_poses.yaml is derived data (A-R41.1): generator output, never hand-edited
# ------------------------------------------------------------------------------------------------
# The generator reads the USDs (usd-core and the asset root, about 11 min on 48 cores), so the full equality is its
# own check, not a host test: ``uv run --with usd-core python tooling/placement/rest_poses.py --check-fields``
# compares every field the planner reads (PLANNER_FIELDS) row by row (2026-11-29: all 343 rows and the 3 skipped
# equal; ``--check`` byte-compares the whole file and differs only in one review-only rest order).
PLANNER_FIELDS = ("extent", "hash", "colliders", "hull_gap_m", "com", "hull")


def test_rest_poses_file_is_the_generators_serialisation_of_this_checkouts_rules():
    """Host, no simulator: the committed text is exactly what the generator's own writer
    (``collider_hull.dump_rest_poses``) produces for its content -- a reformatted or hand-spliced file fails -- and its
    provenance is this checkout's measurement rules (method, collider rules, thresholds, quantum)."""
    import yaml

    from realm.sim.colliders.ladder import COLLIDER_RULES_VERSION

    text = ch.REST_POSES_PATH.read_text()
    raw = yaml.safe_load(text)
    assert ch.dump_rest_poses(raw) == text
    assert raw["method_version"] == rp.METHOD_VERSION and raw["collider_rules"] == "auto"
    assert raw["collider_rules_version"] == COLLIDER_RULES_VERSION
    assert (raw["merge_m"], raw["min_tip_deg"], raw["min_barrier_m"], raw["lower_rest_m"], raw["max_travel_m"],
            raw["min_target_basin"], raw["min_target_tip_deg"], raw["min_target_basin_wide"], raw["quantum_m"]) == (
        rp.MERGE_M, rp.MIN_TIP_DEG, rp.MIN_BARRIER_M, rp.LOWER_REST_M, rp.MAX_TRAVEL_M, rp.MIN_TARGET_BASIN,
        rp.MIN_TARGET_TIP_DEG, rp.MIN_TARGET_BASIN_WIDE, ch.QUANTUM_M)
    assert list(raw["assets"]) == sorted(raw["assets"]) and len(raw["assets"]) >= 340
    for key, row in raw["assets"].items():
        assert set(PLANNER_FIELDS) <= set(row), key


def test_every_movable_object_of_the_twin_defaults_is_measured():
    "No shipped twin object falls back to its extent box (the 340-cell audit: tooling.physics.reset_geometry)."
    from realm.eval import SUPPORTED_TASKS
    from tooling.physics.layout_diversity import eval_stream
    from tooling.physics.reset_geometry import fallback_objects

    for task in SUPPORTED_TASKS:
        for env_spec in eval_stream("DROID", task, "Default", 1, 1234):
            assert not fallback_objects(env_spec), task
