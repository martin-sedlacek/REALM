"""R4.3 layout diversity per (task, setting) (tooling/physics/release_layouts.py): what an object layout is, the
verdict rules, and real streams of a pose, a visual and a semantic setting (host)."""
from __future__ import annotations

import copy

import pytest

from tooling.physics import release_layouts as R


def _spec(x=0.5, joint=None, instruction="put it", light=1.0):
    main = dict(name="cube", role="main", asset="a", position=[x, 0.0, 0.8], orientation=[0, 0, 0, 1.0],
                bounding_box=[0.03, 0.03, 0.03])
    if joint:
        main["articulation"] = dict(joint=joint)
    return dict(objects=[main, dict(name="bowl", role="target", asset="b", position=[0.6, 0.1, 0.8],
                                    orientation=[0, 0, 0, -1.0], native_extent=[0.2, 0.2, 0.07])],
                instruction=instruction, lights=[dict(intensity=light)], cameras=[])


def test_an_object_layout_is_objects_only_and_signs_out_the_quaternion():
    base = R.object_layout(_spec())
    assert R.object_layout(_spec(instruction="pick it", light=2.0)) == base
    flipped = _spec()
    flipped["objects"][1]["orientation"] = [0, 0, 0, 1.0]
    assert R.object_layout(flipped) == base
    assert R.object_layout(_spec(x=0.5001)) != base
    assert R.object_layout(_spec(joint="drawer_joint_01")) != R.object_layout(_spec(joint="drawer_joint_00"))


def test_layout_distance_is_the_largest_shared_displacement():
    assert R.layout_distance(R.object_layout(_spec()), R.object_layout(_spec(x=0.53))) == pytest.approx(0.03)
    other = copy.deepcopy(_spec())
    for o in other["objects"]:
        o["name"] += "_x"
    assert R.layout_distance(R.object_layout(_spec()), R.object_layout(other)) == float("inf")


def _row(kind, plans=25, layouts=25, keeps=False, seed=1234, status="ok"):
    return dict(kind=kind, seed=seed, status=status, plans=plans, layouts=layouts, keeps_default=keeps)


def test_verdicts():
    assert R.verdict([_row("Default", 1, 1, True)]) == ("one twin layout (by design)", False)
    assert R.verdict([_row("VB-POSE"), _row("VB-POSE", layouts=1, seed=2026)])[1]
    assert not R.verdict([_row("V-SC")])[1]
    assert R.verdict([_row("V-LIGHT", 25, 1, keeps=True)]) == ("Default's layout, plans vary", False)
    assert R.verdict([_row("V-LIGHT", 1, 1, keeps=True)])[0].startswith("DRAWS NOTHING")
    assert R.verdict([_row("S-LANG", 3, 2, keeps=False)])[0].startswith("MOVES")
    assert R.verdict([_row("VB-MOBJ", status="refused")]) == ("refused (declared)", False)


@pytest.mark.parametrize("task, kind, expect", [
    ("put_green_block_into_bowl", "VB-POSE", "layouts vary"),
    ("put_green_block_into_bowl", "V-LIGHT", "Default's layout, plans vary"),
    ("rotate_mug", "S-LANG", "Default's layout, plans vary"),
    ("open_drawer", "SB-NOUN", "layouts vary"),
    ("close_drawer", "VB-MOBJ", "refused (declared)"),
])
def test_real_streams(task, kind, expect):
    rows = [R.cell((task, kind, seed, 4)) for seed in R.SEEDS]
    assert R.verdict(rows)[0] == expect, rows
