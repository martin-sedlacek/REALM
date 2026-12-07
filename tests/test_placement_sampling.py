"""Placement optimization preserves candidates, contact boundaries and RNG state."""

from __future__ import annotations

import numpy as np
import pytest

from realm import plan_math as pm
from realm.environments.shared_planner import _free_spot


def scalar_free_spot(rng, occupied, radius, zone):
    """The scalar placement loop. Its distance is plan_math's BLAS-free 2-norm, the planner's contract:
    ``np.linalg.norm`` goes through BLAS and rounds the exact boundary an ulp apart across builds (the Newton 1.9
    image's at angle -5 pi / 8), which would make the reference, not the plan, image-dependent."""
    bounds = [(lo + radius, hi - radius) if hi - lo > 2 * radius else ((lo + hi) / 2,) * 2
              for lo, hi in (zone[:2], zone[2:])]
    for _ in range(4000):
        xy = np.array([rng.uniform(*bound) for bound in bounds])
        if all(pm.norm(xy - pos) >= radius + other + .035 for pos, other in occupied):
            return xy.tolist()
    return None


@pytest.mark.parametrize("crowded", [False, True])
def test_placement_matches_scalar_candidates_and_rng(crowded):
    occupied = [(np.array([x, y]), .04) for x in (.22, .33, .44) for y in (-.2, 0, .2)]
    zone = (.24, .44, -.22, .22) if crowded else (.1, .7, -.5, .5)
    for seed in range(24):
        reference, actual = np.random.default_rng(seed), np.random.default_rng(seed)
        assert scalar_free_spot(reference, occupied, .08, zone) == _free_spot(actual, occupied, .08, zone)
        assert reference.bit_generator.state == actual.bit_generator.state


@pytest.mark.parametrize("angle", np.linspace(-np.pi, np.pi, 17))
def test_contact_boundary_uses_original_norm(angle):
    radius, other = .05, .04
    limit = radius + other + .035
    for distance in (np.nextafter(limit, 0), limit, np.nextafter(limit, np.inf)):
        point = distance * np.array([np.cos(angle), np.sin(angle)])

        class FixedRNG:
            def __init__(self):
                self.calls = 0

            def uniform(self, *bound):
                result = point[self.calls % 2]
                self.calls += 1
                return float(result)

        reference, actual = FixedRNG(), FixedRNG()
        occupied = [(np.zeros(2), other)]
        assert scalar_free_spot(reference, occupied, radius, (-1, 1, -1, 1)) == _free_spot(
            actual, occupied, radius, (-1, 1, -1, 1))
        assert reference.calls == actual.calls


@pytest.mark.parametrize("occupied", [[], [(np.zeros(2), -.2)], [(np.array([np.nan, 0]), .1)]])
def test_degenerate_occupancy_keeps_scalar_semantics(occupied):
    reference, actual = np.random.default_rng(1), np.random.default_rng(1)
    assert scalar_free_spot(reference, occupied, .1, (-.1, .1, -.1, .1)) == _free_spot(
        actual, occupied, .1, (-.1, .1, -.1, .1))
    assert reference.bit_generator.state == actual.bit_generator.state


# ------------------------------------------------------------------------------------------------
# DROID planner placement: objects stand on their support after every perturbation
# ------------------------------------------------------------------------------------------------
import itertools  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import DEFAULT_RESET_JOINTPOS, SUPPORT_EDGE_MARGIN  # noqa: E402
from realm.environments.resting import rest_height  # noqa: E402
from realm.environments.spec import EnvSpec, ObjectSpec, RobotSpec  # noqa: E402
from realm.placement import PlacementError, get_non_colliding_positions_for_objects, place_within, support_region  # noqa: E402

CUBE = dict(kind="primitive", primitive={"shape": "cube"})


def test_height_bottom_and_rest_follow_the_rotated_extent():
    o = ObjectSpec(name="a", role="distractor", position=[0.5, 0.0, 0.80], bounding_box=[0.2, 0.04, 0.06], **CUBE)
    assert o.height == pytest.approx(0.06) and o.bottom == pytest.approx(0.77)
    o.orientation = [np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)]     # 90 deg about x: y extent is up
    assert o.height == pytest.approx(0.04)
    o.rest_bottom_at(0.759)
    assert o.bottom == pytest.approx(0.759) and o.position[:2] == [0.5, 0.0]


def test_resize_and_replace_keep_the_aabb_bottom():
    a = ObjectSpec(name="a", role="main", position=[0.5, 0.0, 0.774], bounding_box=[0.03] * 3, **CUBE)
    a.resize([0.03, 0.03, 0.09])
    assert a.bottom == pytest.approx(0.759) and a.position[2] == pytest.approx(0.804)
    spec = EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[a, ObjectSpec(name="b", role="distractor", position=[0.4, 0.1, 0.789],
                                          bounding_box=[0.06] * 3, **CUBE)],
                   cameras=[], lights=[], spawn_bbox={"x_min": 0, "x_max": 1, "y_min": -1, "y_max": 1, "z": 0.759})
    # a taller model swapped in at the old centre would sink 3 cm into the desk
    spec.replace_object("b", ObjectSpec(name="b", role="distractor", position=[0.4, 0.1, 0.789],
                                        bounding_box=[0.05, 0.05, 0.12], **CUBE))
    assert spec.object("b").bottom == pytest.approx(0.759) and spec.object("b").position[:2] == [0.4, 0.1]


def _crowded(n=6):
    keep = {"name": "box", "position": [0.5, 0.0, 0.8], "bounding_box": [0.36, 0.5, 0.1]}
    return [keep] + [{"name": f"d{i}", "position": [0.5, 0.0, 0.8], "bounding_box": [0.11, 0.11, 0.08]}
                     for i in range(n)]


def _overlaps(cfgs):
    boxes = [(np.asarray(c["position"][:2]), np.asarray(c["bounding_box"][:2]) / 2) for c in cfgs]
    return [(i, j) for (i, (pa, ha)), (j, (pb, hb)) in itertools.combinations(enumerate(boxes), 2)
            if np.all(np.abs(pa - pb) < ha + hb - 1e-9)]


def test_exhausted_placement_overflows_onto_the_support_instead_of_dropping():
    rect = (0.33, 0.73, -0.3, 0.3)
    cfgs = get_non_colliding_positions_for_objects(*rect, 0.759, _crowded(), np.random.default_rng(0),
                                                   main_object_names=["box"], max_attempts_per_object=500,
                                                   support=(0.3, 1.0, -0.85, 0.85))
    assert not any(c.get("dropped") for c in cfgs)
    assert any(c.get("overflow") for c in cfgs)
    assert _overlaps(cfgs) == []
    for c in cfgs[1:]:
        assert c["position"][2] == pytest.approx(0.759 + 0.04)
        inside = rect[0] <= c["position"][0] <= rect[1] and rect[2] <= c["position"][1] <= rect[3]
        assert inside != bool(c.get("overflow"))


def test_an_exhausted_placement_fails_naming_the_object_instead_of_dropping_it():
    with pytest.raises(PlacementError, match=r"no free spot for 'd\d+'.*200 draws"):
        get_non_colliding_positions_for_objects(0.33, 0.73, -0.3, 0.3, 0.759, _crowded(12),
                                                np.random.default_rng(0), main_object_names=["box"],
                                                max_attempts_per_object=200)


def test_a_crowded_support_is_tried_at_the_fallback_gap_before_failing():
    cfgs = get_non_colliding_positions_for_objects(0.33, 0.73, -0.3, 0.3, 0.759, _crowded(12),
                                                   np.random.default_rng(0), main_object_names=["box"],
                                                   max_attempts_per_object=200, support=(0.3, 1.0, -0.85, 0.85))
    assert _overlaps(cfgs) == [] and all(c["position"][2] == pytest.approx(0.799) for c in cfgs[1:])


# Twin stages: realm/config/stages/twin_pick_spoon.yaml and twin_push_switch.yaml
SPOON_SPAWN = {"x_min": 0.3, "x_max": 0.7, "y_min": -0.25, "y_max": 0.25, "z": 0.7987}
SPOON_TABLE = ((1.0666, 0.0587, 0.4047), (1.5163, 0.9173, 0.7879))          # x 0.308..1.825, top 0.7987
SWITCH_SPAWN = {"x_min": 0.3575, "x_max": 0.9575, "y_min": -0.2, "y_max": 0.2, "z": 1.2}
SWITCH_CABINET = ((0.4841, -0.4046, 0.4496), (0.4086, 0.7694, 0.8896))      # env extent (yaw 90), top 0.8944


def test_support_region_clips_a_spawn_bbox_that_overhangs_the_support():
    region, support = support_region(SPOON_SPAWN, *SPOON_TABLE)
    assert region["x_min"] == pytest.approx(0.308 + SUPPORT_EDGE_MARGIN, abs=1e-3)   # 0.3 would overhang
    assert (region["x_max"], region["y_min"], region["y_max"], region["z"]) == (0.7, -0.25, 0.25, 0.7987)
    assert support == pytest.approx((0.308 + 0.05, 1.825 - 0.05, -0.400 + 0.05, 0.517 - 0.05), abs=1e-3)
    _, grown = support_region(SPOON_SPAWN, *SPOON_TABLE, grow=0.1)
    assert grown == pytest.approx((0.358, 0.8, -0.35, 0.35), abs=1e-3)


def test_support_region_puts_a_spawn_bbox_off_the_top_onto_the_support():
    region, support = support_region(SWITCH_SPAWN, *SWITCH_CABINET)
    assert region["z"] == pytest.approx(0.8944) and support == pytest.approx(
        (region["x_min"], region["x_max"], region["y_min"], region["y_max"]))
    assert region["x_max"] == pytest.approx(0.6884 - 0.05, abs=1e-3)      # the wall starts at x 0.645
    assert support_region(SWITCH_SPAWN, (0.5, 0.0, 0.4), (0.08, 0.5, 0.8)) == (None, None)


def test_a_plan_with_room_is_unchanged_by_the_fallback():
    def place(**kw):
        rng = np.random.default_rng(3)
        cfgs = get_non_colliding_positions_for_objects(0.0, 2.0, -1.0, 1.0, 0.759, _crowded(3), rng,
                                                       main_object_names=["box"], **kw)
        return [c["position"] for c in cfgs], rng.bit_generator.state
    assert place() == place(support=(-1.0, 3.0, -2.0, 2.0))


REAL_CATALOG = PROJECT_ROOT / "realm/config/objects/simready_catalog.yaml"
TWIN_SUITE = PROJECT_ROOT / "realm/config/tasks/REALM_DROID10_TWIN"
TWIN_TASKS = sorted(p.name for p in TWIN_SUITE.iterdir() if p.is_dir()) if TWIN_SUITE.exists() else []


def _free_objects(spec):
    """Every object that can fall: the free main / target / distractors and the immutable props that are not
    fixed to the stage (the rotate_marker twin's plate)."""
    return [o for o in spec.objects if o.role != "surface" and not o.fixed_base and o.extent is not None]


def _aabb(o):
    from realm.environments.footprints import env_extent
    c, e = np.asarray(o.position, float), np.asarray(env_extent(o), float)
    return c - e / 2, c + e / 2


def _reset_fingertip_z(spec):
    """Env-frame height of the DROID finger pads at the task's reset joints (host FK over the Panda URDF;
    the pads hang about 0.16 m along the flange axis)."""
    from realm.robots.g1_spec import UrdfKinematics
    kin = UrdfKinematics(str(PROJECT_ROOT / "realm/robots/panda_robotiq/panda_arm.urdf"))
    reset = spec.robot.reset_joint_pos or list(DEFAULT_RESET_JOINTPOS)
    T = kin.link_pose("panda_link8", {f"panda_joint{i + 1}": q for i, q in enumerate(reset)})
    return spec.robot.position[2] + spec.robot.base_height + T[2, 3] + 0.16 * T[2, 2]


def _twin_problems(task, perturbation, seed, catalog, num_envs=8):
    """Every object the sampler placed stands entirely on the usable support top, on it (not above or
    in it), clear of the backdrop (walls, chairs) and of the other objects, and below the reset gripper;
    every object the sampler left at its authored xy keeps its authored height and stays on the support."""
    from realm.environments.planner import build_plan

    cfg = f"REALM_DROID10_TWIN/{task}/default.yaml"
    base = build_plan(cfg, "Default", 1, np.random.default_rng(0), catalog=catalog)[0]
    authored = {o.name: (np.asarray(o.position[:2]), o.bottom) for o in _free_objects(base)}
    authored_pairs = {frozenset(p) for p in _interpenetrating(base)}
    # an object authored on another one (the orange in the tray, the bottle in the pan) follows it: the
    # planner's own definition of standing on (EnvSpec.riders / realm.environments.resting.rest_height)
    stands_on = {o.name: under.name for under in _free_objects(base) for o in base.riders(under.name)}
    try:
        plan = build_plan(cfg, perturbation, num_envs, np.random.default_rng(seed), catalog=catalog)
    except NotImplementedError:
        return []
    from realm.environments.footprints import surface_top

    problems = []
    for i, spec in enumerate(plan.env_specs):
        where = f"{task} {perturbation} seed {seed} env {i}"
        surface = next(o for o in spec.objects if o.role == "surface")
        lo, hi = _aabb(surface)
        tops = {m: surface_top(spec, m) for m in (0.0, SUPPORT_EDGE_MARGIN)}   # the shared definition: a disc when round
        tip_z = _reset_fingertip_z(spec)
        backdrop = [(o.name, *_aabb(o)) for o in spec.objects if o.role == "immutable" and o.fixed_base]
        for o in _free_objects(spec):
            amin, amax = _aabb(o)
            sampled = o.name not in authored or not np.allclose(amin[:2] + (amax[:2] - amin[:2]) / 2,
                                                                 authored[o.name][0], atol=1e-6)
            margin = SUPPORT_EDGE_MARGIN if sampled else 0.0
            half = (amax[:2] - amin[:2]) / 2
            on_top = tops[margin].holds(o.position[0], o.position[1], half[0], half[1], tol=1e-6)
            if not on_top and not sampled:
                # authored past the edge and kept: only with its centre on the top, and the plan says so
                # (the banana twin's turned tray on the round table; ``keep_on_support(authored=True)``)
                on_top = tops[0.0].holds(o.position[0], o.position[1]) and any(
                    n.startswith(f"placement: {o.name} reaches past the support's edge") and "kept" in n for n in spec.notes)
            if not on_top:
                problems.append(f"{where}: {o.name} ({o.asset}) footprint {amin[:2].round(3)}..{amax[:2].round(3)} "
                                f"leaves the top of {surface.name} ({tops[margin]}, margin {margin})")
            # still on what it was authored on: at its spot, or moved along with it (a swapped receiver that
            # left the round top takes the orange with it)
            under = stands_on.get(o.name)
            riding = under is not None and np.allclose(
                np.asarray(o.position[:2]) - spec.object(under).position[:2], authored[o.name][0] - authored[under][0], atol=1e-6)
            rest = hi[2] if sampled else authored[o.name][1]
            if riding:    # on the surface under its footprint: the box top, a container's floor or its rim
                rest = spec.object(under).bottom + rest_height(spec.object(under), o)
            elif under is not None and not spec.object(under).covers(o.position):
                rest = spec.object(under).bottom   # swapped for one that does not reach under it: beside it
            if abs(o.bottom - rest) > 1e-3:    # the stage YAML rounds the spawn z to 0.1 mm
                problems.append(f"{where}: {o.name} ({o.asset}) bottom {o.bottom - hi[2]:+.4f} m from the support top")
            if amax[2] > tip_z - 0.05:
                problems.append(f"{where}: {o.name} top {amax[2]:.3f} reaches the reset gripper ({tip_z:.3f})")
            for name, blo, bhi in backdrop if sampled else []:   # 1.x layouts sit over chairs pushed under the table
                if (np.minimum(amax, bhi) - np.maximum(amin, blo) > 1e-6).all():
                    problems.append(f"{where}: {o.name} intersects the backdrop {name}")
        # No exemptions (2.5.2): a swapped / rescaled main or target moves to the nearest free spot when it
        # grows into a neighbour, and the VB-POSE main is placed with its turned footprint.
        problems += [f"{where}: {a} and {b} interpenetrate" for a, b in _interpenetrating(spec)
                     if frozenset((a, b)) not in authored_pairs]
    return problems


@pytest.mark.skipif(not REAL_CATALOG.exists() or not TWIN_TASKS, reason="catalogue or twin suite not present")
@pytest.mark.slow
@pytest.mark.parametrize("seed", [1234, 0, 7])
def test_every_twin_placement_stands_entirely_on_its_support(seed):
    from realm.assets.catalog import Catalog
    from tests._paths import eval_const_list

    catalog = Catalog.load()
    problems = []
    for task in TWIN_TASKS:
        for perturbation in eval_const_list("SUPPORTED_PERTURBATIONS"):
            problems += _twin_problems(task, perturbation, seed, catalog)
    assert problems == [], "\n".join(problems[:40])


@pytest.mark.skipif(not REAL_CATALOG.exists() or not TWIN_TASKS, reason="catalogue or twin suite not present")
def test_twin_pick_spoon_v_sc_keeps_every_distractor_on_the_table():
    """Regression: seed 1234 env 6 planned cleaning_sponge_e01 with its AABB at x 0.308, the table's edge
    (the spawn bbox starts at 0.300, 8 mm past it); dropped from 5 cm it landed on the edge and went NaN."""
    from realm.assets.catalog import Catalog
    from realm.environments.planner import build_plan

    plan = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "V-SC", 8, np.random.default_rng(1234),
                      catalog=Catalog.load())
    for spec in plan.env_specs:
        for o in spec.distractors():
            amin, amax = _aabb(o)
            assert amin[0] >= 0.308 + SUPPORT_EDGE_MARGIN - 1e-6 and amax[0] <= 1.825 - SUPPORT_EDGE_MARGIN + 1e-6
            assert amin[1] >= -0.400 + SUPPORT_EDGE_MARGIN - 1e-6 and amax[1] <= 0.517 - SUPPORT_EDGE_MARGIN + 1e-6
            assert o.bottom == pytest.approx(0.7987, abs=1e-6)


@pytest.mark.skipif(not REAL_CATALOG.exists() or not TWIN_TASKS, reason="catalogue or twin suite not present")
def test_twin_push_switch_v_sc_puts_the_distractors_on_the_cabinet_top():
    """Regression: seed 1234 planned the V-SC distractors at the spawn bbox's z 1.2 (the wall switch), in
    mid-air 34 cm above the cabinet, one at the gripper's reset position and others behind the wall."""
    from realm.assets.catalog import Catalog
    from realm.environments.planner import build_plan

    plan = build_plan("REALM_DROID10_TWIN/push_switch/default.yaml", "V-SC", 8, np.random.default_rng(1234),
                      catalog=Catalog.load())
    for spec in plan.env_specs:
        assert any("not on the top of bottom_cabinet_no_top_vdedzt_0" in n for n in spec.notes)
        assert len(spec.distractors()) == 3
        for o in spec.distractors():
            amin, amax = _aabb(o)
            assert o.bottom == pytest.approx(0.8944, abs=1e-6)
            # the wall starts at 0.645; the cabinet top's near edge is 0.2798 (a turned-to-rest object moved back
            # inside the margin stands on it, rest_poses.settle_rests)
            assert amax[0] < 0.645 and amin[0] >= 0.2798 + SUPPORT_EDGE_MARGIN - 1e-6
            assert amin[1] >= -0.789 + SUPPORT_EDGE_MARGIN - 1e-6 and amax[1] <= -0.020 - SUPPORT_EDGE_MARGIN + 1e-6
            assert amax[2] < 1.1 and np.linalg.norm(np.asarray(o.position) - [0.413, -0.09, 1.247]) > 0.2


def _interpenetrating(spec, tol=1e-3):
    from realm.environments.footprints import env_extent

    boxes = {}
    for o in _free_objects(spec):
        c, e = np.asarray(o.position, float), np.asarray(env_extent(o), float)
        boxes[o.name] = (c - e / 2, c + e / 2)
    return [(a, b) for (a, (alo, ahi)), (b, (blo, bhi)) in itertools.combinations(boxes.items(), 2)
            if np.all(np.minimum(ahi, bhi) - np.maximum(alo, blo) > tol)]


# ------------------------------------------------------------------------------------------------
# 2.5.2: the nearest free spot (swapped / rescaled mains, authored overhang) and the turned VB-POSE main
# ------------------------------------------------------------------------------------------------
from realm.placement import nearest_free_position, nearest_spot  # noqa: E402


def _brute_force_nearest(placed, hw, hd, rect, gap, at, step=0.0025):
    best = None
    for x in np.arange(rect[0] + hw, rect[1] - hw + 1e-9, step):
        for y in np.arange(rect[2] + hd, rect[3] - hd + 1e-9, step):
            if any(abs(x - px) < hw + phw + gap and abs(y - py) < hd + phd + gap for px, py, phw, phd in placed):
                continue
            d = (x - at[0]) ** 2 + (y - at[1]) ** 2
            if best is None or d < best[0]:
                best = (d, x, y)
    return best


@pytest.mark.parametrize("seed", range(12))
def test_nearest_free_position_is_exact(seed):
    """Against a 2.5 mm grid search: the exact spot is free and at least as close as the best grid point
    (the grid cannot be closer than the optimum; it may be farther by up to a grid step)."""
    rng = np.random.default_rng(seed)
    rect = (0.0, 0.6, -0.4, 0.4)
    placed = [(rng.uniform(0, 0.6), rng.uniform(-0.4, 0.4), rng.uniform(0.02, 0.08), rng.uniform(0.02, 0.08))
              for _ in range(rng.integers(1, 7))]
    hw, hd, gap = rng.uniform(0.02, 0.1), rng.uniform(0.02, 0.1), 0.01
    at = (rng.uniform(0, 0.6), rng.uniform(-0.4, 0.4))
    exact = nearest_free_position(placed, hw, hd, *rect, gap, at)
    grid = _brute_force_nearest(placed, hw, hd, rect, gap, at)
    if grid is None:   # a grid can miss a sliver that the exact search finds
        return
    assert exact is not None
    x, y = exact
    assert rect[0] + hw - 1e-9 <= x <= rect[1] - hw + 1e-9 and rect[2] + hd - 1e-9 <= y <= rect[3] - hd + 1e-9
    assert not any(abs(x - px) < hw + phw + gap - 1e-9 and abs(y - py) < hd + phd + gap - 1e-9
                   for px, py, phw, phd in placed)
    assert (x - at[0]) ** 2 + (y - at[1]) ** 2 <= grid[0] + 1e-9


def test_nearest_spot_keeps_a_free_object_where_it_is_and_raises_when_full():
    placed = [(0.3, 0.0, 0.05, 0.05)]
    assert nearest_spot((0.5, 0.0), placed, 0.05, 0.05, (0.0, 1.0, -0.5, 0.5)) == (0.5, 0.0)
    # four spots 0.11 away (the footprints plus the 1 cm gap); the tie goes to the smaller (x, y)
    assert nearest_spot((0.3, 0.0), placed, 0.05, 0.05, (0.0, 1.0, -0.5, 0.5)) == pytest.approx((0.19, 0.0), abs=1e-6)
    with pytest.raises(PlacementError, match="no free spot"):   # a 0.9 m footprint: the obstacle blocks the whole top
        nearest_spot((0.3, 0.0), placed, 0.45, 0.45, (0.0, 1.0, -0.5, 0.5))


def _stage(objects, spawn=None):
    table = ObjectSpec(name="table", role="surface", position=[0.6, 0.0, 0.4], bounding_box=[0.8, 1.2, 0.8], **CUBE)
    return EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table] + objects, cameras=[], lights=[],
                   spawn_bbox=spawn or {"x_min": 0.3, "x_max": 0.9, "y_min": -0.4, "y_max": 0.4, "z": 0.8})


def test_a_swapped_main_that_grows_into_a_neighbour_moves_to_the_nearest_free_spot_with_its_rider():
    from realm.environments.footprints import crossing
    from realm.environments.legalize import keep_on_support

    cube = ObjectSpec(name="cube", role="main", position=[0.5, 0.0, 0.815], bounding_box=[0.03] * 3, **CUBE)
    knife = ObjectSpec(name="knife", role="distractor", position=[0.5, 0.06, 0.805], bounding_box=[0.2, 0.02, 0.01], **CUBE)
    dice = ObjectSpec(name="dice", role="distractor", position=[0.505, 0.0, 0.84], bounding_box=[0.02] * 3, **CUBE)
    spec = _stage([cube, knife, dice])
    assert spec.riders("cube") == [dice] and crossing(spec, cube) == set()
    big = ObjectSpec(name="cube", role="main", position=[0.5, 0.0, 0.815], bounding_box=[0.15, 0.15, 0.1], **CUBE)
    spec.replace_object("cube", big)
    assert crossing(spec, big) == {"knife"}
    assert keep_on_support(spec, big, crossing(spec, cube))
    assert big.position[:2] == pytest.approx([0.5, 0.06 - 0.01 - 0.075 - 0.01], abs=1e-6)   # just below the knife
    assert big.bottom == pytest.approx(0.8) and dice.position[:2] == pytest.approx([0.505, big.position[1]])
    assert dice.bottom == pytest.approx(0.9) and crossing(spec, big) == set()
    assert any("cube crosses knife" in n for n in spec.notes)
    assert not keep_on_support(spec, big, ())   # settled: a second pass is a no-op


def test_the_layouts_own_overlaps_stay_and_an_overhang_moves_in():
    from realm.environments.footprints import crossing, leaves_support
    from realm.environments.legalize import keep_on_support

    bowl = ObjectSpec(name="bowl", role="main", position=[0.6, 0.0, 0.85], bounding_box=[0.2, 0.2, 0.1], **CUBE)
    knife = ObjectSpec(name="knife", role="distractor", position=[0.68, 0.0, 0.805], bounding_box=[0.2, 0.02, 0.01], **CUBE)
    plate = ObjectSpec(name="plate", role="immutable", position=[0.23, -0.3, 0.81], bounding_box=[0.15, 0.15, 0.02], **CUBE)
    spec = _stage([bowl, knife, plate])
    assert crossing(spec, bowl) == {"knife"} and not leaves_support(spec, bowl) and leaves_support(spec, plate)
    assert not keep_on_support(spec, bowl, crossing(spec, bowl))    # the 1.x knife across the bowl stays
    assert keep_on_support(spec, plate, crossing(spec, plate))
    assert plate.position[:2] == pytest.approx([0.2 + SUPPORT_EDGE_MARGIN + 0.075, -0.3], abs=1e-6)
    assert any("plate leaves the support" in n for n in spec.notes)


@pytest.mark.skipif(not REAL_CATALOG.exists() or not TWIN_TASKS, reason="catalogue or twin suite not present")
def test_twin_rotate_marker_plate_stands_on_the_counter_in_the_default_plan():
    """Regression: the plate (0.15 m) was authored 2.6 cm over the counter's near edge (x 0.351) at its 1.x pose
    (x 0.4); the planner moves it to the nearest spot on the usable top (x 0.476), the only Default that changed."""
    from realm.assets.catalog import Catalog
    from realm.environments.planner import build_plan

    spec = build_plan("REALM_DROID10_TWIN/rotate_marker/default.yaml", "Default", 1, np.random.default_rng(0),
                      catalog=Catalog.load())[0]
    plate = spec.object("plate")
    assert plate.position[:2] == pytest.approx([0.3512 + SUPPORT_EDGE_MARGIN + 0.075, 0.05], abs=1e-3)
    assert plate.bottom == pytest.approx(0.8994, abs=1e-4)
    assert any("plate leaves the support" in n for n in spec.notes)
    assert _interpenetrating(spec) == []


@pytest.mark.skipif(not REAL_CATALOG.exists() or not TWIN_TASKS, reason="catalogue or twin suite not present")
@pytest.mark.parametrize("task,perturbation,seed,pair", [
    ("put_green_block_into_bowl", "VSB-NOBJ", 1234, ("cube", "table_knife")),   # a 15 cm replacement over the knife
    ("put_banana_into_box", "VB-MOBJ", 7, ("banana", "lemon")),                 # a 1.5x banana into the lemon
    ("pick_spoon", "VB-POSE", 1234, ("teaspoon", "beaker")),                    # the turned spoon over the beaker
    ("rotate_marker", "VB-POSE", 1234, ("marker", "ticket")),
])
def test_twin_regressions_a_swapped_rescaled_or_turned_main_overlaps_nothing(task, perturbation, seed, pair):
    """Seed-pinned pairs that interpenetrated at 2.5.1 (the swapped / rescaled main grew into its 1.x neighbour
    at the authored spot; the VB-POSE main was turned after being placed)."""
    from realm.assets.catalog import Catalog
    from realm.environments.planner import build_plan

    catalog = Catalog.load()
    base = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", "Default", 1, np.random.default_rng(0),
                      catalog=catalog)[0]
    authored_pairs = {frozenset(p) for p in _interpenetrating(base)}   # the 1.x knife across the bowl stays
    plan = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", perturbation, 8, np.random.default_rng(seed),
                      catalog=catalog)
    for spec in plan.env_specs:
        assert [p for p in _interpenetrating(spec) if frozenset(p) not in authored_pairs] == [], spec.notes
        main = spec.main_object()
        assert main.bottom == pytest.approx(spec.spawn_bbox["z"], abs=1e-3)
    if perturbation == "VB-POSE":   # the yaw is drawn before the position: every env's main is turned
        assert all(not np.allclose(s.main_object().orientation, base.main_object().orientation, atol=1e-3)
                   for s in plan.env_specs)
    else:
        assert any("moved to the nearest free spot" in n for s in plan.env_specs for n in s.notes)


# ------------------------------------------------------------------------------------------------
# 2.5.3: a round top's usable region is the inscribed disc, not its bounding square
# ------------------------------------------------------------------------------------------------
from realm.placement import Top, support_top  # noqa: E402

COFFEE = ((0.6156, 0.1007, 0.5574), (0.7461, 0.7461, 0.4456))   # the banana twin's round table: centre, extent
BANANA_SPAWN = {"x_min": 0.25, "x_max": 0.85, "y_min": -0.14, "y_max": 0.36, "z": 0.7802}
DIE_251 = (0.2975, -0.1076)   # toy_dice2 in 2.5.1 / 2.5.2: on the bounding square, off the disc, on the floor in every env


def test_a_round_top_is_the_inscribed_disc():
    top = support_top(*COFFEE, disc=True)
    assert top.round and top.radius == pytest.approx(0.37305)
    assert tuple(top) == pytest.approx((0.6156 - 0.37305, 0.6156 + 0.37305, 0.1007 - 0.37305, 0.1007 + 0.37305))
    assert top.holds(0.6156, 0.1007, 0.2, 0.2)
    assert top.holds(0.45, -0.14, 0.025, 0.025)                 # toy_dice1's authored spot
    assert top.holds(*DIE_251) is False and not top.holds(*DIE_251, 0.025, 0.025)   # not even its centre
    assert top.holds(0.6156 + 0.37, 0.1007) and not top.holds(0.6156 + 0.37, 0.1007, 0.01, 0.01)
    corner = 0.37305 / np.sqrt(2)                               # a footprint needs all four corners on the disc
    assert top.holds(0.6156 + corner - 0.03, 0.1007 + corner - 0.03, 0.025, 0.025)
    assert not top.holds(0.6156 + corner, 0.1007 + corner, 0.025, 0.025)
    inset = support_top(*COFFEE, margin=SUPPORT_EDGE_MARGIN, disc=True)   # the inset comes off the radius
    assert inset.radius == pytest.approx(0.37305 - SUPPORT_EDGE_MARGIN) and inset.centre == top.centre
    held = top.holds(np.array([0.6156, DIE_251[0]]), np.array([0.1007, DIE_251[1]]), 0.025, 0.025)
    assert held.tolist() == [True, False]                        # vectorised, as the nearest-spot search uses it


def test_a_rectangular_top_is_its_bounds_as_before():
    top = support_top((1.0, 0.0, 0.4), (1.5, 0.9, 0.8), margin=0.05)
    assert not top.round and tuple(top) == pytest.approx((0.3, 1.7, -0.4, 0.4))
    assert top.holds(0.35, -0.35, 0.05, 0.05) and not top.holds(0.35, -0.35, 0.06, 0.05)   # corners are table
    assert top.holds(0.35, -0.35, 0.06, 0.05, tol=0.011)
    region, support = support_region(SPOON_SPAWN, *SPOON_TABLE)
    assert isinstance(support, Top) and not support.round


def test_support_region_on_a_round_top_samples_only_on_the_disc():
    region, support = support_region(BANANA_SPAWN, *COFFEE, disc=True)
    assert support.round and support.radius == pytest.approx(0.37305 - SUPPORT_EDGE_MARGIN)
    assert region["x_min"] == pytest.approx(0.6156 - support.radius) and region["x_max"] == pytest.approx(0.85)
    assert set(region) == {"x_min", "x_max", "y_min", "y_max", "z"}          # the spawn-bbox form, unchanged
    _, grown = support_region(BANANA_SPAWN, *COFFEE, grow=0.05, disc=True)   # reach limit: bounds cut, same disc
    assert grown.radius == support.radius and grown[3] == pytest.approx(0.36 + 0.05)
    assert support_region(BANANA_SPAWN, (0.6, 0.1, 0.55), (0.09, 0.09, 0.44), disc=True) == (None, None)
    tray = {"name": "box", "position": [0.425, 0.31, 0.808], "bounding_box": [0.395, 0.395, 0.056]}
    in_square = 0
    for seed in range(20):
        cfgs = [dict(tray)] + [{"name": f"d{i}", "position": [0.0, 0.0, 0.0], "bounding_box": [0.06, 0.05, 0.05]}
                               for i in range(5)]
        place_within(region, cfgs, np.random.default_rng(seed), main_object_names=["box"], support=support)
        for c in cfgs[1:]:
            assert support.holds(c["position"][0], c["position"][1], 0.03, 0.025), (seed, c)
        # the same draws on the bounding square (the 2.5.1 rule) leave the disc
        cfgs = [dict(tray)] + [{"name": f"d{i}", "position": [0.0, 0.0, 0.0], "bounding_box": [0.06, 0.05, 0.05]}
                               for i in range(5)]
        place_within(region, cfgs, np.random.default_rng(seed), main_object_names=["box"], support=tuple(support))
        in_square += sum(not support.holds(c["position"][0], c["position"][1], 0.03, 0.025) for c in cfgs[1:])
    assert in_square > 0


def test_a_draw_in_the_region_is_held_to_the_disc_not_to_the_supports_reach_limit():
    off_top = dict(BANANA_SPAWN, x_max=0.6, z=1.1)                 # a spawn bbox off the top: the region is the whole top
    region, support = support_region(off_top, *COFFEE, grow=0.02, disc=True)
    assert region["x_max"] == pytest.approx(0.6156 + support.radius) and support[1] == pytest.approx(0.62)
    beyond = 0
    for seed in range(20):
        cfgs = [{"name": "d", "position": [0.0, 0.0, 0.0], "bounding_box": [0.05, 0.05, 0.05]}]
        place_within(region, cfgs, np.random.default_rng(seed), main_object_names=[], support=support)
        x, y = cfgs[0]["position"][:2]
        assert support.whole().holds(x, y, 0.025, 0.025)
        beyond += x + 0.025 > support[1]
    assert beyond > 0                                              # as on a rectangular top: the region is not re-clipped


def _on_disc_brute_force(placed, hw, hd, top, gap, at, step=0.001):
    xs = np.arange(top[0] + hw, top[1] - hw + step / 2, step)
    ys = np.arange(top[2] + hd, top[3] - hd + step / 2, step)
    X, Y = (g.ravel() for g in np.meshgrid(xs, ys, indexing="ij"))
    ok = top.holds(X, Y, hw, hd)
    for px, py, phw, phd in placed:
        ok &= ~((np.abs(X - px) < hw + phw + gap) & (np.abs(Y - py) < hd + phd + gap))
    return None if not ok.any() else float(np.sqrt(((X[ok] - at[0]) ** 2 + (Y[ok] - at[1]) ** 2).min()))


@pytest.mark.parametrize("seed", range(12))
def test_nearest_spot_on_a_round_top_is_on_the_disc_free_and_nearest(seed):
    rng = np.random.default_rng(seed)
    top = support_top(*COFFEE, margin=SUPPORT_EDGE_MARGIN, disc=True)
    placed = [(rng.uniform(0.35, 0.85), rng.uniform(-0.15, 0.35), rng.uniform(0.02, 0.1), rng.uniform(0.02, 0.1))
              for _ in range(int(rng.integers(0, 5)))]
    hw, hd = rng.uniform(0.02, 0.08), rng.uniform(0.02, 0.08)
    at = (rng.uniform(0.2, 1.0), rng.uniform(-0.3, 0.5))
    x, y = nearest_spot(at, placed, hw, hd, top)
    assert top.holds(x, y, hw, hd)
    assert all(abs(x - px) >= hw + phw + 0.01 - 1e-9 or abs(y - py) >= hd + phd + 0.01 - 1e-9 for px, py, phw, phd in placed)
    best = _on_disc_brute_force(placed, hw, hd, top, 0.01, at)
    assert np.hypot(x - at[0], y - at[1]) <= best + 1e-9          # never farther than a 1 mm brute-force grid
    assert nearest_spot(at, placed, hw, hd, top) == (x, y)        # deterministic


def test_nearest_spot_on_a_round_top_moves_straight_in_and_refuses_what_cannot_fit():
    top = support_top(*COFFEE, margin=SUPPORT_EDGE_MARGIN, disc=True)
    x, y = nearest_spot(DIE_251, [], 0.025, 0.025, top)
    far = np.hypot(abs(x - 0.6156) + 0.025, abs(y - 0.1007) + 0.025)
    assert far == pytest.approx(top.radius, abs=1e-6)             # exactly on the rim of the usable disc
    assert nearest_spot((0.6, 0.1), [], 0.025, 0.025, top) == (0.6, 0.1)   # a spot on the disc is kept
    with pytest.raises(PlacementError):
        nearest_spot((0.6, 0.1), [], 0.25, 0.25, top)             # a 50 cm square has no place on a 65 cm disc


def _round_table_spec(*objects):
    table = ObjectSpec(name="table", role="surface", position=list(COFFEE[0]), bounding_box=list(COFFEE[1]),
                       orientation=[0, 0, 0.274211, 0.96167], fixed_base=True, **CUBE)
    spec = EnvSpec(task="t", task_type="put", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, *objects], cameras=[], lights=[], spawn_bbox=dict(BANANA_SPAWN))
    spec.extras["surface_top"] = "disc"
    return spec


def test_the_helpers_share_the_disc_an_object_off_it_moves_in_and_a_standing_one_is_kept():
    from realm.environments.footprints import leaves_support, placement_region, surface_top
    from realm.environments.legalize import keep_on_support

    die = ObjectSpec(name="die", role="distractor", position=[*DIE_251, 0.8052], bounding_box=[0.05] * 3, **CUBE)
    banana = ObjectSpec(name="banana", role="main", position=[0.45, 0.01, 0.795], bounding_box=[0.15, 0.107, 0.029], **CUBE)
    tray = ObjectSpec(name="tray", role="target", position=[0.425, 0.31, 0.808], bounding_box=[0.395, 0.395, 0.056], **CUBE)
    spec = _round_table_spec(banana, tray, die)
    top = surface_top(spec)
    assert top.round and top.radius == pytest.approx(0.37305)    # the table's own extent, not its turned box (1.03 m)
    region, support = placement_region(spec)
    assert support.round and support.radius == pytest.approx(top.radius - SUPPORT_EDGE_MARGIN)
    assert leaves_support(spec, die) and not leaves_support(spec, banana) and leaves_support(spec, tray)
    assert keep_on_support(spec, die, authored=True)             # centre off the disc: always moved
    assert support.holds(die.position[0], die.position[1], 0.025, 0.025)
    assert np.hypot(die.position[0] - DIE_251[0], die.position[1] - DIE_251[1]) < 0.12
    assert not keep_on_support(spec, tray, authored=True)        # stands, fits nowhere whole: kept, and noted
    assert tray.position[:2] == [0.425, 0.31] and any("tray reaches past" in n and "kept" in n for n in spec.notes)
    with pytest.raises(PlacementError):
        keep_on_support(spec, tray)                              # a swapped / rescaled object gets no such pass
    del spec.extras["surface_top"]                               # the same table declared rectangular: 2.5.2
    die.position = [*DIE_251, 0.8052]
    assert not leaves_support(spec, die)


@pytest.mark.skipif(not REAL_CATALOG.exists(), reason="realm/config/objects/simready_catalog.yaml not present")
@pytest.mark.slow
def test_the_banana_twin_plans_every_object_on_the_round_table():
    """Regression: toy_dice2 was planned at (0.2975, -0.1076), a corner of the round coffee table's bounding
    square, and landed on the floor in every env of every cell."""
    from realm.assets.catalog import Catalog
    from realm.environments.footprints import surface_top
    from realm.environments.planner import build_plan

    catalog = Catalog.load()
    for perturbation in ("Default", "V-SC", "VB-POSE", "SB-VRB", "VSB-NOBJ", "VB-MOBJ"):
        plan = build_plan("REALM_DROID10_TWIN/put_banana_into_box/default.yaml", perturbation, 8,
                          np.random.default_rng(1234), catalog=catalog)
        for spec in plan.env_specs:
            top = surface_top(spec)
            assert top.round, "the stage entry declares top_shape: disc"
            for o in _free_objects(spec):
                assert top.holds(o.position[0], o.position[1]), (perturbation, o.name, o.position)
            die = spec.object("toy_dice2")
            assert top.holds(die.position[0], die.position[1], *(v / 2 for v in die.extent[:2])), die.position


# ------------------------------------------------------------------------------------------------
# A rectangular top turned off the env axes is the table's own rectangle, not its env-frame bounding box
# ------------------------------------------------------------------------------------------------
from realm.placement import off_axes  # noqa: E402

BOTTLE_TABLE = ((1.1593, -0.3118, 0.3787), (1.8639, 1.115, 0.7147))   # pick_water_bottle's table: centre, OWN extent
BOTTLE_YAW_DEG = 133.68
BOTTLE_YAW = float(np.radians(BOTTLE_YAW_DEG))
BOTTLE_QUAT = [0.0, 0.0, 0.91941, 0.3933]
BOTTLE_SPAWN = {"x_min": 0.3536, "x_max": 1.1314, "y_min": -0.4243, "y_max": 0.3536, "z": 0.736}
IN_THE_AIR = (2.0641, 0.4384)   # V-SC seed 1234 env 7 planned a box here: inside the bounding box, 0.7 m past the edge


def _corners_on_table(x, y, hw, hd, margin=0.0):
    "Independent of Top: the four corners of the footprint, turned into the table's frame, against its half sides."
    from scipy.spatial.transform import Rotation
    pts = np.array([[x + sx * hw - BOTTLE_TABLE[0][0], y + sy * hd - BOTTLE_TABLE[0][1], 0.0] for sx in (-1, 1) for sy in (-1, 1)])
    local = Rotation.from_euler("z", BOTTLE_YAW_DEG, degrees=True).inv().apply(pts)[:, :2]
    return bool((np.abs(local) <= np.asarray(BOTTLE_TABLE[1][:2]) / 2 - margin + 1e-12).all())


def test_a_turned_top_is_the_tables_own_rectangle():
    top = support_top(*BOTTLE_TABLE, yaw=BOTTLE_YAW)
    assert top.turned and not top.round and top.shaped and top.half == pytest.approx((0.93195, 0.5575))
    box = (2.0936, 2.1180)                                       # the turned table's env-frame bounding box
    assert tuple(top) == pytest.approx((1.1593 - box[0] / 2, 1.1593 + box[0] / 2, -0.3118 - box[1] / 2, -0.3118 + box[1] / 2), abs=1e-4)
    assert box[0] * box[1] / (1.8639 * 1.115) == pytest.approx(2.134, abs=1e-3)    # 2.13 times the table
    assert top.holds(1.1593, -0.3118, 0.2, 0.2) and top.holds(0.672, 0.0744)       # the centre; the bottle
    assert top.holds(*IN_THE_AIR) is False                       # inside the bounds, not on the table
    on, past = top.env(0.92, 0.55), top.env(0.94, 0.55)          # either side of a short edge
    assert top.holds(*on) and not top.holds(*past) and not top.holds(*on, 0.03, 0.03)   # all four corners count
    assert top.holds(*on, 0.03, 0.03, tol=0.06)
    assert top.own(*top.env(0.3, -0.2)) == pytest.approx((0.3, -0.2))
    inset = support_top(*BOTTLE_TABLE, margin=SUPPORT_EDGE_MARGIN, yaw=BOTTLE_YAW)   # the inset comes off its own sides
    assert inset.half == pytest.approx((0.93195 - 0.05, 0.5575 - 0.05)) and inset.centre == top.centre
    assert inset[0] > top[0] and inset[1] < top[1]
    rng = np.random.default_rng(0)
    X, Y = rng.uniform(top[0], top[1], 4000), rng.uniform(top[2], top[3], 4000)
    held = top.holds(X, Y, 0.04, 0.07)                           # vectorised, as the nearest-spot search uses it
    assert held.tolist() == [_corners_on_table(x, y, 0.04, 0.07) for x, y in zip(X, Y)]
    assert 0.3 < held.mean() < 0.5                               # under half of the bounding box is table
    clipped = top.clipped(0.3, 1.2, -0.5, 0.4)
    assert clipped.turned and tuple(clipped) == (0.3, 1.2, -0.5, 0.4) and tuple(clipped.whole()) == pytest.approx(tuple(top))
    assert support_top(BOTTLE_TABLE[0], (0.09, 1.0, 0.7), margin=0.05, yaw=BOTTLE_YAW).empty


def test_a_top_along_the_env_axes_keeps_its_arithmetic_exactly():
    c, e, m = (1.0666, 0.0587, 0.4047), (1.5163, 0.9173, 0.7879), SUPPORT_EDGE_MARGIN
    top = support_top(c, e, margin=m)
    assert not top.turned and not top.shaped
    assert tuple(top) == (c[0] - e[0] / 2 + m, c[0] + e[0] / 2 - m, c[1] - e[1] / 2 + m, c[1] + e[1] / 2 - m)   # ==, not approx
    assert [off_axes(d) for d in (0.0, 90.0, 180.0, -90.0, 270.0, 0.9, 89.2, -179.5)] == [False] * 8
    assert [off_axes(d) for d in (BOTTLE_YAW_DEG, 31.83, 1.1, 45.0, -46.0)] == [True] * 5


def test_support_region_on_a_turned_top_samples_only_on_the_table():
    region, support = support_region(BOTTLE_SPAWN, *BOTTLE_TABLE, yaw=BOTTLE_YAW)
    assert support.turned and support.half == pytest.approx((0.93195 - 0.05, 0.5575 - 0.05))
    assert set(region) == {"x_min", "x_max", "y_min", "y_max", "z"} and region["z"] == 0.736
    assert (region["x_min"], region["x_max"], region["y_min"], region["y_max"]) == (0.3536, 1.1314, -0.4243, 0.3536)
    _, grown = support_region(BOTTLE_SPAWN, *BOTTLE_TABLE, grow=0.05, yaw=BOTTLE_YAW)   # reach limit: bounds cut, same table
    assert grown.half == support.half and grown[1] == pytest.approx(1.1314 + 0.05)
    assert support_region(BOTTLE_SPAWN, BOTTLE_TABLE[0], (0.09, 1.0, 0.7), yaw=BOTTLE_YAW) == (None, None)
    whole, _ = support_region(dict(BOTTLE_SPAWN, z=1.1), *BOTTLE_TABLE, yaw=BOTTLE_YAW)   # a spawn bbox off the top: the whole top
    off_the_table = 0
    for seed in range(20):
        def cfgs():
            return [{"name": f"d{i}", "position": [0.0, 0.0, 0.0], "bounding_box": [0.08, 0.06, 0.05]} for i in range(6)]
        placed = place_within(whole, cfgs(), np.random.default_rng(seed), main_object_names=[], support=support)
        for cfg in placed:
            x, y = cfg["position"][:2]
            assert _corners_on_table(x, y, 0.04, 0.03, margin=SUPPORT_EDGE_MARGIN - 1e-9), (seed, cfg)
        # the same draws on the bounding box (the rule until 2026-11-11) leave the table
        boxed = place_within(whole, cfgs(), np.random.default_rng(seed), main_object_names=[], support=tuple(support))
        off_the_table += sum(not _corners_on_table(*cfg["position"][:2], 0.04, 0.03) for cfg in boxed)
    assert off_the_table > 20


def _on_turned_brute_force(placed, hw, hd, top, gap, at, step=0.002):
    xs = np.arange(top[0] + hw, top[1] - hw + step / 2, step)
    ys = np.arange(top[2] + hd, top[3] - hd + step / 2, step)
    X, Y = (g.ravel() for g in np.meshgrid(xs, ys, indexing="ij"))
    ok = top.holds(X, Y, hw, hd)
    for px, py, phw, phd in placed:
        ok &= ~((np.abs(X - px) < hw + phw + gap) & (np.abs(Y - py) < hd + phd + gap))
    return None if not ok.any() else float(np.sqrt(((X[ok] - at[0]) ** 2 + (Y[ok] - at[1]) ** 2).min()))


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.sweep(dict(seed=0))
def test_nearest_spot_on_a_turned_top_is_on_the_table_free_and_nearest(seed):
    rng = np.random.default_rng(seed)
    top = support_top(*BOTTLE_TABLE, margin=SUPPORT_EDGE_MARGIN, yaw=BOTTLE_YAW)
    if seed % 2:                                                 # half of the cases under a reach limit
        top = top.clipped(0.3, 1.3, -0.6, 0.5)
    placed = [(rng.uniform(0.4, 1.4), rng.uniform(-0.8, 0.4), rng.uniform(0.02, 0.15), rng.uniform(0.02, 0.15))
              for _ in range(int(rng.integers(0, 7)))]
    hw, hd = rng.uniform(0.02, 0.1), rng.uniform(0.02, 0.1)
    at = (rng.uniform(0.0, 2.3), rng.uniform(-1.5, 0.9))
    x, y = nearest_spot(at, placed, hw, hd, top)
    assert top.holds(x, y, hw, hd) and _corners_on_table(x, y, hw, hd, margin=SUPPORT_EDGE_MARGIN - 1e-9)
    assert all(abs(x - px) >= hw + phw + 0.01 - 1e-9 or abs(y - py) >= hd + phd + 0.01 - 1e-9 for px, py, phw, phd in placed)
    best = _on_turned_brute_force(placed, hw, hd, top, 0.01, at)
    assert np.hypot(x - at[0], y - at[1]) <= best + 1e-9         # exact: never farther than a 2 mm brute-force grid
    assert nearest_spot(at, placed, hw, hd, top) == (x, y)       # deterministic


def test_nearest_spot_on_a_turned_top_moves_straight_in_and_refuses_what_cannot_fit():
    top = support_top(*BOTTLE_TABLE, margin=SUPPORT_EDGE_MARGIN, yaw=BOTTLE_YAW)
    au, av = top.centre_half(0.03, 0.03)
    at = top.env(0.4, av + 0.12)                                 # past a long edge
    x, y = nearest_spot(at, [], 0.03, 0.03, top)
    assert (x, y) == pytest.approx(top.env(0.4, av), abs=1e-6)   # perpendicular to that edge, onto it
    assert np.hypot(x - at[0], y - at[1]) == pytest.approx(0.12, abs=1e-6)
    u, v = top.own(*IN_THE_AIR)                                  # 0.66 m past the other long edge
    x, y = nearest_spot(IN_THE_AIR, [], 0.03, 0.03, top)
    assert top.holds(x, y, 0.03, 0.03) and top.own(x, y) == pytest.approx((u, -av), abs=1e-6) and v < -av - 0.6
    x, y = nearest_spot(top.env(au + 0.1, av + 0.1), [], 0.03, 0.03, top)   # past a corner: to the corner
    assert top.holds(x, y, 0.03, 0.03) and top.own(x, y) == pytest.approx((au, av), abs=1e-6)
    assert nearest_spot((0.672, 0.0744), [], 0.03, 0.03, top) == (0.672, 0.0744)   # a spot on the table is kept
    with pytest.raises(PlacementError):
        nearest_spot((1.1, -0.3), [], 0.4, 0.4, top)             # an 80 cm square has no place on a table 1.0 m wide turned 45 deg


def _turned_table_spec(*objects):
    table = ObjectSpec(name="table", role="surface", position=list(BOTTLE_TABLE[0]), bounding_box=list(BOTTLE_TABLE[1]),
                       orientation=list(BOTTLE_QUAT), fixed_base=True, **CUBE)
    spec = EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, *objects], cameras=[], lights=[], spawn_bbox=dict(BOTTLE_SPAWN))
    spec.extras["surface_top"] = {"shape": "rectangle", "extent": [1.8639, 1.115], "yaw_deg": BOTTLE_YAW_DEG}
    return spec


def test_the_helpers_share_the_turned_rectangle_and_the_undeclared_table_is_its_box_as_before():
    from realm.environments.footprints import env_extent, leaves_support, placement_region, surface_top, turned_top
    from realm.environments.legalize import keep_on_support

    bottle = ObjectSpec(name="bottle", role="main", position=[0.672, 0.0744, 0.77], bounding_box=[0.06, 0.06, 0.17], **CUBE)
    jar = ObjectSpec(name="jar", role="distractor", position=[*IN_THE_AIR, 0.77], bounding_box=[0.06, 0.06, 0.07], **CUBE)
    spec = _turned_table_spec(bottle, jar)
    top = surface_top(spec)
    assert top.turned and top.half == pytest.approx((0.93195, 0.5575))
    region, support = placement_region(spec)
    assert support.turned and support.half == pytest.approx((0.88195, 0.5075)) and region["z"] == 0.736
    assert leaves_support(spec, jar) and not leaves_support(spec, bottle)
    assert keep_on_support(spec, jar, authored=True)             # centre off the table: always moved
    assert support.holds(jar.position[0], jar.position[1], 0.03, 0.03) and not leaves_support(spec, jar)
    assert any("jar leaves the support" in n and "moved to the nearest free spot" in n for n in spec.notes)
    del spec.extras["surface_top"]                               # the same table without the declaration: its bounding box
    jar.position = [*IN_THE_AIR, 0.77]
    assert turned_top(spec) is None and not leaves_support(spec, jar)
    table = spec.objects[0]
    ext = env_extent(table)
    assert tuple(surface_top(spec)) == (table.position[0] - ext[0] / 2, table.position[0] + ext[0] / 2,
                                        table.position[1] - ext[1] / 2, table.position[1] + ext[1] / 2)


def test_the_planner_reads_top_rectangle_from_the_stage_and_checks_it_against_the_surface():
    from realm.environments.planner import _turned_top

    main = ObjectSpec(name="bottle", role="main", position=[0.672, 0.0744, 0.77], bounding_box=[0.06, 0.06, 0.17], **CUBE)
    table = _turned_table_spec(main).objects[0]

    def stage(**top):
        return {"name": "s", "surface": {"top_rectangle": top}}
    assert _turned_top(stage(extent=[1.8639, 1.115], yaw_deg=133.68), table, "box") == {
        "shape": "rectangle", "extent": [1.8639, 1.115], "yaw_deg": 133.68}
    assert _turned_top(stage(extent=[1.8, 1.1], yaw_deg=-46.32), table, "box")["yaw_deg"] == -46.32   # the same rectangle
    for bad, why in ((dict(extent=[1.8639, 1.115], yaw_deg=120.0), "is not the surface's"),
                     (dict(extent=[1.9, 1.115], yaw_deg=133.68), "not a rectangle within"),
                     (dict(extent=[1.8639], yaw_deg=133.68), "not a rectangle within"),
                     (dict(yaw_deg=133.68), "needs extent")):
        with pytest.raises(ValueError, match=why):
            _turned_top(stage(**bad), table, "box")
    with pytest.raises(ValueError, match="both top_shape: disc and top_rectangle"):
        _turned_top(stage(extent=[1.8639, 1.115], yaw_deg=133.68), table, "disc")


@pytest.mark.skipif(not REAL_CATALOG.exists(), reason="realm/config/objects/simready_catalog.yaml not present")
@pytest.mark.slow
def test_the_water_bottle_twin_plans_every_object_on_its_turned_table():
    """Regression: the table of pick_water_bottle is turned 133.7 deg and its bounding box is 2.13 times the
    table. V-SC planned distractors on the box's corners, up to 0.7 m past the table's edge (seed 1234 env 6
    and 7, seed 1235 env 1)."""
    from realm.assets.catalog import Catalog
    from realm.environments.footprints import env_extent, surface_top
    from realm.environments.planner import build_plan

    catalog = Catalog.load()
    kept = set()
    for perturbation, seed in itertools.product(("Default", "V-SC", "VB-POSE", "SB-VRB", "VSB-NOBJ", "VB-MOBJ"), (1234, 1235, 1236)):
        plan = build_plan("REALM_DROID10_TWIN/pick_water_bottle/default.yaml", perturbation, 8,
                          np.random.default_rng(seed), catalog=catalog)
        for spec in plan.env_specs:
            top = surface_top(spec)
            assert top.turned, "the stage entry declares top_rectangle"
            assert spec.extras["surface_top"] == {"shape": "rectangle", "extent": [1.8639, 1.115], "yaw_deg": 133.68}
            for o in _free_objects(spec):
                where = (perturbation, seed, o.name, o.position)
                assert top.holds(o.position[0], o.position[1]), where
                half = [v / 2 for v in env_extent(o)[:2]]
                if not top.holds(o.position[0], o.position[1], *half, tol=1e-6):
                    # the 1.x layout's own objects whose env-frame footprint crosses the edge: kept, and noted
                    assert any(n.startswith(f"placement: {o.name} reaches past the support's edge") and "kept" in n
                               for n in spec.notes), where
                    kept.add(o.name)
    assert kept == {"lid", "frying_pan"}
