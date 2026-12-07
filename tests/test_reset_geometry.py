"""A51: planned reset geometry (host). The V-SC / VB-POSE placement rules and the reset-geometry audit's gate sample.

The full audit (every robot x task x kind at the census seed, both suites) is a tier-2 row:
``uv run python -m tooling.physics.reset_geometry --out tmp/p8/reset_geometry --jobs 32`` (wiki/Verification-Protocol.md).
"""
from __future__ import annotations

import numpy as np
import pytest

from realm.environments import shared_planner as sp
from realm.environments.capabilities import UnsupportedCell
from realm.environments.shared_reader import stage_named
from realm.environments.task_specs import load_spec
from tests._registered import needs_shared, profiles, runs
from tooling.physics import reset_geometry as G


def _plan(task, kind="V-SC", robot="G1D", rollouts=25, seed=1234):
    return sp.build_plan(load_spec(task), profiles()[robot](), np.random.default_rng(seed), list(range(rollouts)), kind)


def test_sat_depth_of_boxes():
    eye = np.eye(3)
    a = (np.zeros(3), eye, np.full(3, 0.5))
    assert G.sat_depth(a, (np.array([0.9, 0.0, 0.0]), eye, np.full(3, 0.5))) == pytest.approx(0.1)
    assert G.sat_depth(a, (np.array([1.2, 0.0, 0.0]), eye, np.full(3, 0.5))) == pytest.approx(-0.2)
    turned = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4), 0], [np.sin(np.pi / 4), np.cos(np.pi / 4), 0], [0, 0, 1]])
    # a diamond's corner 0.5 * sqrt(2) from its centre reaches 0.5 * sqrt(2) - 0.6 + 0.5 into the box
    assert G.sat_depth(a, (np.array([1.2, 0.0, 0.0]), turned, np.full(3, 0.5))) == pytest.approx(np.sqrt(0.5) - 0.7)


def test_a_slab_inside_an_open_box_is_contained_not_a_violation():
    crate = G.body("crate", "dynamic", [(np.zeros(3), np.eye(3), np.array([0.1, 0.15, 0.07]))], container=True)
    part = G.body("part", "dynamic", [(np.array([0.0, 0.0, -0.04]), np.eye(3), np.full(3, 0.02))])
    rows = G.pair_rows([crate, part])
    assert len(rows) == 1 and rows[0]["exception"] == "contained"


def _box(name, kind, centre, half, **flags):
    return G.body(name, kind, [(np.asarray(centre, float), np.eye(3), np.full(3, half))], **flags)


def test_fixed_scenery_is_judged_against_the_robot_and_the_table_slab():
    """A robot link at its start pose inside a fixed object, or a fixed object authored into the table slab, is a
    violation; the floor under the robot, links welded to the root and scenery among scenery bounds are not."""
    link = _box("robot:elbow", "robot", (0, 0, 0), 0.05)
    rooted = dict(_box("robot:frame", "robot", (0, 0, 0), 0.05), rooted=True)
    stand = _box("stand", "static", (0.08, 0, 0), 0.05)
    table = _box("table", "static", (0, 0, -0.1), 0.06, surface=True, exact=True)
    floor = _box("floor", "static", (0, 0, 0), 0.05, ground=True)
    chair = _box("chair", "static", (0, 0, -0.08), 0.05)
    rows = {(r["a"], r["b"]): r for r in G.pair_rows([link, stand, table, floor, chair])}
    assert rows[("robot:elbow", "stand")]["pair"] == "robot-static" and rows[("robot:elbow", "stand")]["exception"] is None
    assert rows[("table", "chair")]["pair"] == "static-static" and rows[("table", "chair")]["exception"] is None
    assert ("robot:elbow", "floor") not in rows and ("stand", "chair") not in rows
    assert not G.pair_rows([rooted, stand])
    bound = dict(stand, bound=True)   # twin scenery: its box bounds a built model
    assert G.pair_rows([link, bound])[0]["exception"] == "scenery-bound"


def test_a_robot_link_is_refined_by_its_surface_cubes():
    "A frame's box bounds mostly empty space: only its surface cubes count."
    frame = _box("robot:frame", "robot", (0, 0, 0), 0.5)
    frame.update(cells=np.array([[-0.49, 0.0, 0.0]]), cell_m=0.02)   # one post at the far side
    stand = _box("stand", "static", (0.3, 0, 0), 0.1)
    assert G.depth(frame, stand) <= 0.0 and not G.pair_rows([frame, stand])
    frame["cells"] = np.array([[0.25, 0.0, 0.0]])
    assert G.depth(frame, stand) == pytest.approx(0.06)


@needs_shared
def test_stage_named_objects_are_never_v_sc_slots():
    spec = load_spec("G1D_DATA/conveyor_klt")
    named = stage_named(spec)
    assert {"crate", "red_container", "part_1", "part_2", "part_3", "yellow_bin"} <= named
    pools, _ = sp.pool_specs(spec)
    assert set(pools) == {"red_stand"}


@needs_shared
def test_moving_supports_are_occupied_and_heights_come_from_the_oriented_box():
    spec = load_spec("G1D_DATA/conveyor_klt")
    (belt,) = sp.scene_supports(spec)
    assert belt["moving"]
    plan = _plan("G1D_DATA/conveyor_klt")
    objects = {o["name"]: o for o in plan["task"]["objects"] + plan["pool"]}
    for episode in plan["episodes"]:
        for name, pose in episode["poses"].items():
            if pose["centre_z_above_table"] < -0.3:
                continue   # parked on the floor
            x, y = pose["xy_torso"]
            radius = float(np.hypot(*objects[name]["bounding_box"][:2]) / 2)
            if name in sp.stage_named(spec) or pose["xy_torso"] == objects[name]["xy_torso"]:
                continue   # the authored layout (a fallback keeps it whole)
            clear = sp._rect_distance_sq((x, y), (belt["centre"], belt["half"], sp.AXES)) ** 0.5
            assert clear >= radius + sp.FREE_SPOT_GAP - 1e-12, (episode["run_id"], name)
    tape = next(o for o in load_spec("G1_B/stand_mug_upright")["objects"] if o["name"] == "tape")
    assert sp.vertical_half(tape) == pytest.approx(0.031, abs=1e-6)   # lying on its side: 62 mm tall, not 22


@needs_shared
def test_a_slot_without_a_free_spot_keeps_its_authored_pose_whole():
    plan = _plan("G1D_DATA/conveyor_klt")
    stand = next(o for o in plan["task"]["objects"] if o["name"] == "red_stand")
    kept = [e["poses"]["red_stand"] for e in plan["episodes"] if e["poses"]["red_stand"]["xy_torso"] == stand["xy_torso"]]
    assert kept, "red_stand (0.30 x 0.38 m) finds no spot in the V-SC zone"
    for pose in kept:
        assert pose["centre_z_above_table"] == stand["centre_z_above_table"]
        assert pose["orientation_torso_xyzw"] == [float(v) for v in stand["orientation_torso_xyzw"]]


@needs_shared
def test_clutter_counts_and_the_empty_stream_refusal():
    plan = _plan("G1D_DATA/conveyor_klt")
    counts = [e["clutter"] for e in plan["episodes"]]
    assert all(set(c) == {"substituted", "relocated", "dropped"} for c in counts)
    assert sum(c["substituted"] for c in counts) > 0
    sp.refuse_empty_clutter([plan])
    empty = dict(plan, episodes=[dict(e, clutter=dict(substituted=0, relocated=1, dropped=2)) for e in plan["episodes"]])
    with pytest.raises(UnsupportedCell):
        sp.refuse_empty_clutter([empty])


#: The make-check sample of the audit (~10 s): the defect's cells (A50.3), the fallback / tilted / container cases,
#: and a twin cell on DROID and a shared robot. The full run is the tier-2 row.
SAMPLE = [cell for cell in [
    ("native", "G1D", "G1D_DATA/conveyor_klt", "V-SC"),
    ("native", "YAM_crank_bimanual_aligned_pd_control", "G1D_DATA/conveyor_klt", "V-SC"),
    ("native", "G1D", "G1_B/stand_mug_upright", "V-SC"),
    ("native", "G1D", "DROID10/pour_from_bottle__g1_garden", "V-SC"),
    ("native", "YAM_crank_bimanual_aligned_pd_control", "G1_ST/flower_in_vase", "V-SC"),
    ("native", "G1D", "SPECIALIST/sort_lego", "VB-POSE"),
    ("twin", "DROID", "put_green_block_into_bowl", "V-SC"),
    ("twin", "G1D", "rotate_mug", "VB-POSE"),
    # the five task files re-authored so nothing starts inside anything (maintainer decision 2026-11-21)
    ("native", "G1D", "BIMANUAL/store_coins", "Default"),
    ("native", "G1D", "G1D_DATA/sort_cubes_cylinders", "Default"),
    ("native", "G1D", "UNIFOLM/prepare_fruit", "Default"),
    ("native", "YAM", "DROID10/put_green_block_into_bowl", "Default"),
    ("native", "YAM_crank_bimanual_aligned_pd_control", "DROID10/rotate_mug", "Default"),
    # fixed scenery against the robot and the table slab (overlaps2): the robot started inside red_container
    ("native", "G1D", "G1D_DATA/conveyor_klt", "Default"),
    ("native", "YAM_crank_bimanual_aligned_pd_control", "G1D_DATA/conveyor_klt", "Default"),
    ("native", "G1D", "DROID10/close_drawer", "Default"),
    ("native", "G1D", "G1_B/close_toolbox", "Default"),
    ("twin", "G1D", "pick_water_bottle", "Default"),
] if runs(cell[1])]


@pytest.mark.parametrize("cell", SAMPLE, ids=["/".join(c[1:]) for c in SAMPLE])
def test_reset_geometry_sample_has_no_violation(cell):
    suite, robot, task, kind = cell
    row = G.audit_cell((suite, robot, task, kind, 1234, 25 if suite == "native" else 4))
    assert row["status"] in ("ok", "refused"), row.get("reason")
    if row["status"] == "ok":
        assert row["violations"] == 0, row["worst"]
