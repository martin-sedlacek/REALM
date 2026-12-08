"""No plan writes one solid inside another (realm.environments.resting.solid_overlap, legalize.separate_solids).

Regression: the rotate_mug twin's tea bag block was authored 10 mm inside the bag of cookies. Both engines
wrote it 9.95 mm inside the cooked collider; it left at 0.86 m/s and came to rest 11.9 cm from its planned
centre, upside down, in every matrix cell that the verifier passed."""
from __future__ import annotations

import numpy as np
import pytest

from realm.environments.legalize import separate_solids
from realm.environments.planner import build_plan
from realm.environments.resting import SOLID_OVERLAP_TOL, solid_overlap
from realm.environments.spec import ObjectSpec

TWINS = ("pick_spoon", "pick_water_bottle", "push_switch", "put_banana_into_box", "put_green_block_into_bowl",
         "rotate_marker", "rotate_mug", "stack_cubes")


def prop(name, pos, ext, shape="cube", yaw=0.0, role="distractor"):
    return ObjectSpec(name=name, role=role, kind="primitive", position=list(pos), bounding_box=list(ext),
                      orientation=[0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))], primitive={"shape": shape})


def test_depth_of_two_blocks_planned_inside_one_another():
    a = prop("a", (0.50, 0.0, 0.82), (0.10, 0.10, 0.04))
    assert solid_overlap(a, prop("b", (0.595, 0.0, 0.82), (0.10, 0.10, 0.04))) == pytest.approx(0.005, abs=1e-3)
    assert solid_overlap(a, prop("b", (0.59, 0.0, 0.82), (0.10, 0.10, 0.04))) == pytest.approx(0.010, abs=1e-3)
    assert solid_overlap(a, prop("b", (0.60, 0.0, 0.82), (0.10, 0.10, 0.04))) == 0.0          # side by side
    assert solid_overlap(a, prop("b", (0.5995, 0.0, 0.82), (0.10, 0.10, 0.04))) == 0.0        # under the tolerance
    assert SOLID_OVERLAP_TOL >= 0.001
    assert solid_overlap(a, prop("b", (0.55, 0.0, 0.86), (0.10, 0.10, 0.04))) == 0.0          # one above the other
    # a block turned 45 deg: its corner, not its box, decides
    turned = prop("b", (0.615, 0.0, 0.82), (0.10, 0.10, 0.04), yaw=np.pi / 4)
    assert solid_overlap(a, turned) > 0.0
    assert solid_overlap(a, prop("b", (0.63, 0.0, 0.82), (0.10, 0.10, 0.04), yaw=np.pi / 4)) == 0.0


def test_boxes_that_overlap_only_at_a_round_objects_corner_are_not_solids_in_contact():
    disc = prop("can", (0.50, 0.0, 0.85), (0.10, 0.10, 0.10), shape="cylinder")
    corner = prop("b", (0.58, 0.08, 0.82), (0.08, 0.08, 0.04))           # boxes overlap 10 x 10 mm at the corner
    assert solid_overlap(disc, corner) == 0.0
    assert solid_overlap(disc, prop("b", (0.58, 0.0, 0.82), (0.08, 0.08, 0.04))) > 0.0       # into the disc itself


@pytest.mark.parametrize("task", TWINS)
def test_no_twin_default_plan_has_a_solid_inside_another(task):
    spec = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", "Default", 1, np.random.default_rng(0),
                      seed=0, run_ids=[0]).env_specs[0]
    free = [o for o in spec.objects if o.role != "surface" and not o.fixed_base and o.extent is not None]
    for i, a in enumerate(free):
        for b in free[i + 1:]:
            if b in spec.riders(a.name) or a in spec.riders(b.name):
                continue
            assert solid_overlap(a, b) == 0.0, (task, a.name, b.name)
    before = [list(o.position) for o in spec.objects]
    assert separate_solids(spec) == []                                   # nothing left to move, no second pass
    assert before == [list(o.position) for o in spec.objects]


def test_the_authored_overlap_moves_the_later_distractor_to_the_nearest_free_spot_without_a_draw():
    spec = build_plan("REALM_DROID10_TWIN/rotate_mug/default.yaml", "Default", 1, np.random.default_rng(0),
                      seed=0, run_ids=[0]).env_specs[0]
    tea, cookies = spec.object("tea_bag"), spec.object("bag_of_cookies")
    assert tea.position[:2] == [0.65, 0.15]                              # the earlier one stays where authored
    assert cookies.position[:2] == pytest.approx([0.53, 0.2])            # 10 mm out of the block + the 1 cm layout gap
    assert any("bag_of_cookies was planned inside tea_bag" in note for note in spec.notes)


def test_a_swapped_receiver_does_not_keep_a_box_crossing_that_is_solid_for_its_own_footprint():
    """put_green_block_into_bowl's knife lies across the BOX of the round bowl. SB-VRB swaps the bowl for a
    rectangular tray on some seeds: the crossing it inherits was 2.9 mm of tray inside knife (seeds 11, 17)."""
    for seed in (11, 17):
        spec = build_plan("REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml", "SB-VRB", 1,
                          np.random.default_rng(seed), seed=seed, run_ids=[seed], robot="DROID").env_specs[0]
        free = [o for o in spec.objects if o.role != "surface" and not o.fixed_base and o.extent is not None]
        for i, a in enumerate(free):
            for b in free[i + 1:]:
                if b in spec.riders(a.name) or a in spec.riders(b.name):
                    continue
                assert solid_overlap(a, b) == 0.0, (seed, a.name, b.name)
        assert spec.target_object().position[:2] == pytest.approx([0.5584, -0.1532], abs=1e-3)   # the target stays
        assert any("table_knife was planned inside bowl" in note for note in spec.notes)


def _robot_points(boxes):
    from realm.environments.legalize import _robot_points as points
    return {box["name"]: points(box) for box in boxes}


def test_no_object_is_written_into_a_box_of_the_robot_and_the_reset_drop_counts():
    """A measured link 6 mm above a can: clear at rest, but the reset writes the can SPAWN_DROP_M higher."""
    from realm.config.shared import SPAWN_DROP_M
    from realm.environments.legalize import robot_overlap
    from realm.environments.view_rules import aligned_box

    can = prop("can", (0.50, 0.0, 0.85), (0.08, 0.08, 0.10), shape="cylinder")           # top at 0.90
    finger = _robot_points([aligned_box("finger", (0.49, -0.01, 0.906), (0.51, 0.01, 0.93))])
    assert SPAWN_DROP_M > 0.006 and robot_overlap(can, finger) == ["finger"]
    above = _robot_points([aligned_box("finger", (0.49, -0.01, 0.90 + SPAWN_DROP_M + 0.005), (0.51, 0.01, 1.0))])
    assert robot_overlap(can, above) == []
    beside = _robot_points([aligned_box("finger", (0.56, -0.01, 0.85), (0.58, 0.01, 0.93))])
    assert robot_overlap(can, beside) == []
    corner = _robot_points([aligned_box("finger", (0.532, 0.032, 0.85), (0.538, 0.038, 0.93))])
    assert robot_overlap(can, corner) == []                # in the can's box, outside the can


@pytest.mark.parametrize("task", TWINS)
def test_no_twin_default_plan_moves_for_droids_own_arm(task):
    from realm.environments.legalize import clear_robot
    from realm.environments.view_setup import droid_robot_boxes

    spec = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", "Default", 1, np.random.default_rng(0),
                      seed=0, run_ids=[0]).env_specs[0]
    assert not any("inside the robot" in note for note in spec.notes)
    assert clear_robot(spec, droid_robot_boxes(spec.robot)) == []
