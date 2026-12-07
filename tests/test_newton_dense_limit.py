"""MuJoCo-Warp's dense-Jacobian DOF limit on host data: the DOF count of the converted template world, the readable
refusal over the limit, nothing at or under it, and the check the SolverMuJoCo wrapper runs (no simulator)."""
from __future__ import annotations

import types

import numpy as np
import pytest

from realm.sim import newton_dense_limit as dl

#: The G1D cell of Q31 (DROID10/put_green_block_into_bowl): 19 robot DOF and seven free objects, two worlds.
ROBOT = "/World/envs/env_{}/Robot"
OBJECTS = ("obj_cube", "obj_bowl", "obj_corkscrew", "obj_table_knife", "obj_wineglass", "obj_water_glass",
           "obj_bottle_of_wine")


def scene(robot_joints=19, objects=OBJECTS, worlds=2, global_joints=()):
    """(joint_world, joint_dofs, joint_group) of ``worlds`` identical worlds: 1-DOF robot joints, one free joint per object."""
    world, dofs, group = [], [], []
    for w in range(worlds):
        for _ in range(robot_joints):
            world.append(w), dofs.append(1), group.append(ROBOT.format(w))
        world.append(w), dofs.append(0), group.append(ROBOT.format(w))         # a fixed joint counts nothing
        for name in objects:
            world.append(w), dofs.append(6), group.append(f"/World/envs/env_{w}/{name}")
    for name, n in global_joints:
        world.append(-1), dofs.append(n), group.append(name)
    return world, dofs, group


def test_counts_one_world_plus_the_global_joints():
    assert dl.template_joints([0, 0, 1, 1, -1]) == [0, 1, 4]
    assert dl.template_joints([3, 3, 4, -1]) == [0, 1, 3]          # the first world present is the template
    breakdown = dl.dof_breakdown(*scene())
    assert breakdown == {"Robot": 19, **dict.fromkeys(OBJECTS, 6)}
    assert sum(breakdown.values()) == 61                           # Q31's nv = 61, not 122: worlds do not add up
    assert sum(dl.dof_breakdown(*scene(worlds=16)).values()) == 61
    assert sum(dl.dof_breakdown(*scene(global_joints=[("/World/lever", 1)])).values()) == 62


def test_over_the_limit_names_the_cell_nv_and_the_limit():
    cell = dl.cell_label("G1D", "DROID10/put_green_block_into_bowl", "VB-POSE", 1234, [0, 1])
    assert cell == "G1D DROID10/put_green_block_into_bowl VB-POSE seed 1234 rollouts 0-1"
    with pytest.raises(dl.DenseDofLimitError) as info:
        dl.check_dense_nv(dl.dof_breakdown(*scene()), "dense", cell)
    message = str(info.value)
    assert message.startswith(f"cell {cell} has nv = 61 degrees of freedom per world (Robot 19, obj_cube 6, ")
    assert "limited to nv <= 60" in message and "not runnable on Newton with --deterministic" in message
    assert isinstance(info.value, ValueError)                      # callers that caught the solver's error still do
    assert dl.cell_label("DROID", "pick_spoon", "Default", 0, [3]) == "DROID pick_spoon Default seed 0 rollout 3"


def test_at_or_under_the_limit_or_not_dense_is_unchanged():
    assert dl.check_dense_nv(dl.dof_breakdown(*scene(robot_joints=18)), "dense", "cell") == 60
    assert dl.check_dense_nv(dl.dof_breakdown(*scene(objects=OBJECTS[:2])), "dense") == 31
    for jacobian in ("sparse", "auto", None):                      # the limit is the dense solver's alone
        assert dl.check_dense_nv(dl.dof_breakdown(*scene()), jacobian, "cell") == 61
    with pytest.raises(dl.DenseDofLimitError, match="^this scene has nv = 61"):
        dl.check_dense_nv(dl.dof_breakdown(*scene()), "DENSE")


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values


def fake_model(robot_joints=19, objects=OBJECTS, worlds=2):
    """A Newton ``Model`` stand-in: the robot is one articulation per world, each object its own unlabeled joint."""
    world, dofs, group = scene(robot_joints, objects, worlds)
    articulations = [ROBOT.format(w) for w in range(worlds)]
    joint_articulation = [articulations.index(g) if g in articulations else -1 for g in group]
    return types.SimpleNamespace(
        joint_world=_Array(world), joint_dof_dim=_Array([[0, d] for d in dofs]),
        joint_articulation=_Array(joint_articulation), joint_label=[g + "/root_joint" for g in group],
        articulation_label=articulations)


def test_model_breakdown_groups_joints_by_articulation():
    assert dl.model_breakdown(fake_model()) == {"Robot": 19, **{f"{o}/root_joint": 6 for o in OBJECTS}}


def test_require_dense_nv_refuses_a_model_over_the_limit_and_logs_the_rest(capsys):
    """What ``newton_velocity_limit``'s ``SolverMuJoCo.__init__`` wrapper calls before the original constructor."""
    assert dl.require_dense_nv(fake_model(robot_joints=18), "dense") == 60
    assert capsys.readouterr().out.startswith("newton: nv = 60 per world (Robot 18, obj_cube/root_joint 6, ")
    dl.set_cell("G1D DROID10/put_green_block_into_bowl VB-POSE seed 1234 rollouts 0-1")
    try:
        with pytest.raises(dl.DenseDofLimitError, match="^cell G1D DROID10/put_green_block_into_bowl VB-POSE "
                                                        "seed 1234 rollouts 0-1 has nv = 61"):
            dl.require_dense_nv(fake_model(), "dense")
        assert capsys.readouterr().out == ""                       # refused before anything else is printed
        assert dl.require_dense_nv(fake_model(), None) == 61       # without --deterministic: auto, no limit
    finally:
        dl.set_cell("")


OVERFLOW = ValueError("Array shapes must not exceed the maximum representable value of a signed 32-bit integer, "
                      "got 4076980735 in dimension 0.")


def test_warp_index_overflow_is_named_only_under_the_dense_jacobian():
    """What ``newton_velocity_limit``'s step wrapper re-raises: G1D put_banana_into_box, nv 55, 2 worlds (main 692525f)."""
    cell = "G1D DROID10/put_banana_into_box VB-POSE seed 1234 rollouts 0-1"
    refusal = dl.index_range_refusal(OVERFLOW, "dense", 55, 2, cell)
    assert isinstance(refusal, dl.IndexRangeError) and isinstance(refusal, dl.DenseDofLimitError)
    assert str(refusal).startswith(f"cell {cell} (nv = 55 per world, 2 env(s)): deterministic mode exceeds the solver's "
                                   "index range; run without --deterministic or with fewer envs. (Array shapes")
    assert dl.index_range_refusal(OVERFLOW, None, 55, 2, cell) is None          # auto Jacobian: Warp's error stands
    assert dl.index_range_refusal(ValueError("another"), "dense", 55, 2, cell) is None
    dl.set_cell(cell)
    try:
        assert str(dl.index_range_refusal(OVERFLOW, "dense", 55, 2)).startswith(f"cell {cell} (nv = 55")
    finally:
        dl.set_cell("")
    assert str(dl.index_range_refusal(OVERFLOW, "dense", 55, 2)).startswith("this scene (nv = 55")


def test_census_check_exits_non_zero_for_a_cell_over_the_limit(capsys):
    """``python -m tooling.physics.nv_census --check``, the tier 2 scripts' assertion before a --deterministic cell."""
    from tooling.physics import nv_census

    assert nv_census.check("G1D", "DROID10/put_green_block_into_bowl", "VB-POSE", 1234, 2, repeats=4) == 1
    assert "nv = 61 per world" in capsys.readouterr().out
    assert nv_census.check("G1D", "G1/put_fruit_on_plate", "VB-POSE", 1234, 2, repeats=4) == 0
    assert "nv = 43 per world" in capsys.readouterr().out
    assert nv_census.check("G1D", "NOPE/missing", "Default", 0, 1) == 2
