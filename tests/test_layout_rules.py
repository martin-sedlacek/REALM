"""The plan's layout rules on tiny hand-made specs (realm.environments.layout_rules, legalize):
dummy objects in, expected moves and notes out, no catalogue, no sim. Pins the order of ``LAYOUT_RULES``."""
from __future__ import annotations

import numpy as np
import pytest

from realm.config.shared import PLACEMENT_FALLBACK_SEPARATION, SUPPORT_EDGE_MARGIN
from realm.environments import layout_rules
from realm.environments.layout_rules import AUTHORED, LAYOUT_RULES, PERTURBED, legalize
from realm.environments.footprints import crossing, footprints
from realm.environments.legalize import (
    authored_detour,
    clear_robot,
    keep_authored_on_support,
    move_to_nearest_free,
    pinch_pairs,
    replace_on_support,
    robot_footprints,
    robot_overlap,
    separate_light_bodies,
    separate_solids,
)
from realm.environments.spec import EnvSpec, ObjectSpec, RobotSpec
from realm.environments.view_rules import aligned_box
from realm.placement import PlacementError

TOP = 0.8          # the table's top; its usable support is x 0.25..0.95, y -0.55..0.55 (5 cm edge margin)


def block(name, xy, ext, role="distractor", shape="cube", mass=None, bottom=TOP, fixed=False, material=None):
    "A primitive; its mass is the rule's (A42.3): ``mass`` is kept only within the band of ``material``'s estimate."
    primitive = {"shape": shape, **({"material": material} if material else {})}
    return ObjectSpec(name=name, role=role, kind="primitive", primitive=primitive, fixed_base=fixed,
                      position=[xy[0], xy[1], bottom + ext[2] / 2], bounding_box=list(ext), mass_kg=mass)


def stage(*objects, z=TOP):
    table = ObjectSpec(name="table", role="surface", kind="primitive", primitive={"shape": "cube"},
                       position=[0.6, 0.0, 0.4], bounding_box=[0.8, 1.2, 0.8])
    if not any(o.role == "main" for o in objects):     # an EnvSpec needs one: a flat 1 kg tile in a far corner
        objects = (*objects, block("tile", (0.9, 0.5), (0.02, 0.02, 0.02), role="main", mass=1.0))
    return EnvSpec(task="t", task_type="pick", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, *objects], cameras=[], lights=[],
                   spawn_bbox={"x_min": 0.3, "x_max": 0.9, "y_min": -0.4, "y_max": 0.4, "z": z})


# ------------------------------------------------------------------------------------------------
# move_to_nearest_free and its parts
# ------------------------------------------------------------------------------------------------
def test_footprints_are_half_extents_grown_by_name():
    a = block("a", (0.5, 0.1), (0.1, 0.2, 0.04))
    assert footprints([a]) == [pytest.approx((0.5, 0.1, 0.05, 0.1))]
    assert footprints([a], grow={"a": 0.02}) == [pytest.approx((0.5, 0.1, 0.07, 0.12))]
    assert footprints([a], grow={"other": 0.02}) == footprints([a])


def test_move_to_nearest_free_moves_with_riders_and_notes_why():
    a = block("a", (0.5, 0.0), (0.1, 0.1, 0.04))
    b = block("b", (0.55, 0.0), (0.1, 0.1, 0.04))
    rider = block("r", (0.5, 0.0), (0.02, 0.02, 0.02), bottom=TOP + 0.04)
    spec = stage(a, b, rider)
    assert spec.riders("a") == [rider]
    was, to = move_to_nearest_free(spec, a, "crosses b")
    assert was == [0.5, 0.0] and to == pytest.approx([0.55 - 0.1 - PLACEMENT_FALLBACK_SEPARATION, 0.0])
    assert a.position[:2] == pytest.approx(to) and rider.position[:2] == pytest.approx(to)
    assert spec.notes == [f"placement: a crosses b at [0.5, 0.0]; moved to the nearest free spot {to}"]
    assert crossing(spec, a) == set()


def test_move_to_nearest_free_without_why_writes_no_note():
    a = block("a", (0.2, 0.0), (0.1, 0.1, 0.04))                      # centre on the table's edge
    spec = stage(a)
    was, to = move_to_nearest_free(spec, a, None)
    assert to == pytest.approx([0.25 + 0.05, 0.0]) and spec.notes == []


def test_move_to_nearest_free_with_no_spot_raises_or_keeps_with_a_note():
    big = block("big", (0.6, 0.0), (0.9, 0.2, 0.04))                  # wider than the 70 cm usable top
    spec = stage(big)
    with pytest.raises(PlacementError):
        move_to_nearest_free(spec, big, "leaves the support")
    assert move_to_nearest_free(spec, big, "leaves the support", kept="big is too big") is None
    assert spec.notes == ["placement: big is too big at [0.6, 0.0]; no free spot, kept"]
    assert big.position[:2] == [0.6, 0.0]


def test_move_to_nearest_free_reads_the_support_once():
    """placement_region notes a spawn bbox off the top; the move must not repeat that note."""
    a = block("a", (0.2, 0.0), (0.1, 0.1, 0.04))
    spec = stage(a, z=TOP + 0.1)
    move_to_nearest_free(spec, a, "leaves the support")
    assert [n.split(":")[0] for n in spec.notes] == ["placement", "placement"]
    assert "is not on the top" in spec.notes[0] and "moved to the nearest free spot" in spec.notes[1]


def test_authored_detour_is_the_extra_distance_the_neighbours_force():
    support = (0.25, 0.95, -0.55, 0.55)
    assert authored_detour((0.5, 0.0), [], 0.05, 0.05, support) == pytest.approx(0.0)
    blocker = [(0.55, 0.0, 0.05, 0.05)]
    assert authored_detour((0.5, 0.0), blocker, 0.05, 0.05, support) == pytest.approx(0.06)
    assert authored_detour((0.5, 0.0), [], 1.0, 0.05, support) is None


# ------------------------------------------------------------------------------------------------
# the rules
# ------------------------------------------------------------------------------------------------
def test_keep_authored_on_support_brings_an_overhang_in_and_never_moves_fixed_bases():
    plate = block("plate", (0.23, -0.3), (0.15, 0.15, 0.02), role="immutable")
    panel = block("panel", (0.21, 0.3), (0.1, 0.1, 0.1), role="immutable", fixed=True)
    spec = stage(plate, panel)
    assert keep_authored_on_support(spec) == ["plate"]
    assert plate.position[:2] == pytest.approx([0.2 + SUPPORT_EDGE_MARGIN + 0.075, -0.3])
    assert panel.position[:2] == [0.21, 0.3]
    assert spec.notes == ["placement: plate leaves the support at [0.23, -0.3]; moved to the nearest free spot "
                          "[0.325, -0.3]"]
    assert keep_authored_on_support(spec) == []                        # settled


def test_keep_authored_on_support_keeps_a_standing_object_its_neighbours_would_detour():
    tray = block("tray", (0.22, 0.0), (0.1, 0.1, 0.02))                 # centre on the top, footprint over the edge
    wall = block("wall", (0.31, 0.0), (0.04, 0.6, 0.02), role="immutable")
    spec = stage(tray, wall)
    assert keep_authored_on_support(spec) == []
    assert tray.position[:2] == [0.22, 0.0]
    assert spec.notes == [n for n in spec.notes if "kept, its centre is on the top" in n] and len(spec.notes) == 1


def test_replace_on_support_keeps_the_old_crossings_and_moves_out_of_new_ones():
    bowl = block("bowl", (0.6, 0.0), (0.2, 0.2, 0.1), role="main")
    knife = block("knife", (0.68, 0.0), (0.2, 0.02, 0.01))              # across the bowl's box: the layout's own
    cup = block("cup", (0.6, 0.17), (0.1, 0.1, 0.1))
    spec = stage(bowl, knife, cup)
    assert not replace_on_support(spec, block("bowl", (0.6, 0.0), (0.2, 0.2, 0.1), role="main"))
    assert spec.notes == [] and spec.object("bowl").position[:2] == [0.6, 0.0]
    wide = block("bowl", (0.6, 0.0), (0.2, 0.4, 0.1), role="main")     # grows into the cup
    assert replace_on_support(spec, wide)
    assert spec.object("bowl") is wide and "cup" not in crossing(spec, wide)
    assert len(spec.notes) == 1 and spec.notes[0].startswith("placement: bowl crosses cup at [0.6, 0.0]; moved to")


def test_separate_solids_moves_the_lower_ranked_one_and_keeps_what_has_no_room():
    main = block("main", (0.5, 0.0), (0.1, 0.1, 0.04), role="main")
    d = block("d", (0.59, 0.0), (0.1, 0.1, 0.04))
    spec = stage(main, d)
    assert separate_solids(spec) == ["d"]
    assert main.position[:2] == [0.5, 0.0] and d.position[:2] == pytest.approx([0.61, 0.0])
    assert spec.notes == ["placement: d was planned inside main at [0.59, 0.0]; moved to the nearest free spot "
                          "[0.61, 0.0]"]
    assert separate_solids(spec) == []

    huge = block("huge", (0.6, 0.0), (0.9, 0.1, 0.04))
    spec = stage(block("main", (0.5, 0.0), (0.1, 0.1, 0.04), role="main"), huge)
    assert separate_solids(spec) == []
    assert spec.notes == ["placement: huge is planned inside main at [0.6, 0.0]; no free spot, kept"]


def test_separate_light_bodies_moves_the_heavy_one_out_of_toppling_reach():
    tall = block("tall", (0.62, 0.30), (0.06, 0.06, 0.24), mass=0.7)
    packet = block("packet", (0.62, 0.38), (0.05, 0.04, 0.006), mass=0.001)
    spec = stage(tall, packet)
    assert [(h.name, l.name) for h, l in pinch_pairs(spec)] == [("tall", "packet")]
    assert separate_light_bodies(spec) == ["tall"]                     # equal rank: the heavy one moves
    gap = 0.38 - 0.02 - 0.24 - 0.03 - PLACEMENT_FALLBACK_SEPARATION      # packet grown by tall's height
    assert tall.position[:2] == pytest.approx([0.62, gap]) and packet.position[:2] == [0.62, 0.38]
    assert pinch_pairs(spec) == []
    assert spec.notes == [f"placement: tall moved from [0.62, 0.3] to [0.62, {round(gap, 3)}]: "
                          "packet weighs under 1/50 of tall"]


def test_separate_light_bodies_notes_a_pair_with_no_room_once():
    # reach 60 cm: nowhere on a 1.1 m top; materials whose estimates keep these masses (fabric 0.65 kg, inflated 1 g)
    tall = block("tall", (0.6, 0.0), (0.06, 0.06, 0.60), mass=0.7, material="fabric")
    packet = block("packet", (0.6, 0.0), (0.05, 0.04, 0.006), mass=0.001, bottom=TOP, material="inflated")
    tall.position[2] = TOP + 0.006 + 0.30                              # standing on the packet
    spec = stage(tall, packet)
    assert separate_light_bodies(spec) == []
    assert spec.notes == ["placement: light body tall/packet at [0.6, 0.0]; no free spot, kept"]


def test_robot_footprints_at_a_height():
    points = {"f": np.array([[0.0, 0.0, 0.5], [0.2, 0.1, 0.5], [5.0, 5.0, 5.0]]),
              "high": np.array([[0.0, 0.0, 3.0]])}
    assert robot_footprints(points, 0.0, 1.0, cell=0.02) == [pytest.approx((0.1, 0.05, 0.11, 0.06))]
    assert robot_footprints(points, 2.0, 2.5) == []


def test_clear_robot_moves_an_object_out_from_under_a_finger():
    can = block("can", (0.5, 0.0), (0.08, 0.08, 0.10), shape="cylinder")
    finger = aligned_box("finger", (0.49, -0.01, 0.906), (0.51, 0.01, 0.93))
    spec = stage(can)
    assert clear_robot(spec, []) == [] and spec.notes == []
    assert clear_robot(spec, [finger]) == ["can"]
    assert len(spec.notes) == 1 and spec.notes[0].startswith(
        "placement: can was planned inside the robot (finger) at [0.5, 0.0]; moved to the nearest free spot ")
    from realm.environments.legalize import _robot_points
    assert robot_overlap(can, {"finger": _robot_points(finger)}) == []
    assert np.hypot(can.position[0] - 0.5, can.position[1]) == pytest.approx(0.06, abs=1e-6)


# ------------------------------------------------------------------------------------------------
# the pipeline
# ------------------------------------------------------------------------------------------------
def test_layout_rules_order_is_pinned():
    """The order is part of every plan (tests/test_plan_golden.py): change it only as a reviewed plan change."""
    assert [(r.name, r.stages) for r in LAYOUT_RULES] == [
        ("collider_rest", (AUTHORED,)),
        ("support", (AUTHORED,)),
        ("rest_poses", (PERTURBED,)),
        ("solids", (AUTHORED, PERTURBED)),
        ("light_bodies", (AUTHORED, PERTURBED)),
        ("robot", (PERTURBED,)),
    ]


@pytest.fixture
def recorded(monkeypatch):
    calls = []
    for name in ("rest_authored", "keep_authored_on_support", "settle_rests", "separate_solids", "separate_light_bodies"):
        monkeypatch.setattr(layout_rules, name, lambda spec, _n=name: calls.append(_n) or [])
    monkeypatch.setattr(layout_rules, "clear_robot", lambda spec, boxes: calls.append(("clear_robot", boxes)) or [])
    return calls


def test_legalize_runs_each_stage_in_order(recorded, monkeypatch):
    spec = stage()
    assert legalize(spec, AUTHORED) == {"collider_rest": [], "support": [], "solids": [], "light_bodies": []}
    assert recorded == ["rest_authored", "keep_authored_on_support", "separate_solids", "separate_light_bodies"]
    recorded.clear()
    legalize(spec, PERTURBED, robot_boxes=[])
    assert recorded == ["settle_rests", "separate_solids", "separate_light_bodies", ("clear_robot", [])]
    recorded.clear()
    import realm.environments.view_setup as view_setup
    monkeypatch.setattr(view_setup, "droid_robot_boxes", lambda robot: ["droid"])
    legalize(spec, PERTURBED)                                          # None: the plan's own DROID arm
    assert recorded[-1] == ("clear_robot", ["droid"])
    with pytest.raises(ValueError):
        legalize(spec, "final")


def test_legalize_on_a_tiny_spec():
    spec = stage(block("main", (0.5, 0.0), (0.1, 0.1, 0.04), role="main"), block("d", (0.59, 0.0), (0.1, 0.1, 0.04)),
                 block("plate", (0.23, -0.3), (0.15, 0.15, 0.02), role="immutable"))
    assert legalize(spec, AUTHORED) == {"collider_rest": [], "support": ["plate"], "solids": ["d"], "light_bodies": []}
    assert legalize(spec, AUTHORED) == {"collider_rest": [], "support": [], "solids": [], "light_bodies": []}
