"""The host predictor of the envs a mixed PhysX wave exposed, against the 11 measured GPU cells.

Measured with tooling/physics/touch_probe on the 47.2 image (runs r2_x/q26_*): the envs whose robot still
collided. ``contact_exposed_envs`` must name exactly the others; a uniform wave exposes none.
"""
from __future__ import annotations

import numpy as np
import pytest

from realm.environments.planner import build_plan
from realm.environments.spec import ScenePlan
from realm.sim.layout import contact_exposed_envs, build_layout, physx_world_order

MEASURED = [  # (task, kind, seed, envs, envs that collided)
    ("put_green_block_into_bowl", "SB-VRB", 1234, 8, [0]),
    ("put_green_block_into_bowl", "VSB-NOBJ", 1234, 8, [0, 1, 2]),
    ("put_green_block_into_bowl", "VSB-NOBJ", 2026, 8, [0, 1]),
    ("put_green_block_into_bowl", "SB-VRB", 1234, 2, [0, 1]),
    ("put_green_block_into_bowl", "Default", 1234, 8, list(range(8))),
    ("pick_water_bottle", "VSB-NOBJ", 1234, 8, list(range(8))),
    ("pick_water_bottle", "SB-VRB", 1234, 8, [0, 1, 2, 3]),
    ("open_drawer", "SB-NOUN", 1234, 8, [0, 3, 4, 5]),
    ("close_drawer", "SB-NOUN", 1234, 8, [0, 4]),
]


def _layout(task, kind, seed, n):
    from tooling.common import twin_config

    plan = build_plan(twin_config(task), kind, n, np.random.default_rng(seed), seed=seed, run_ids=list(range(n)))
    return build_layout(ScenePlan.from_dict(plan.to_dict()))


@pytest.mark.parametrize("task,kind,seed,n,collided", MEASURED)
def test_the_predictor_names_exactly_the_envs_that_lost_robot_contact(task, kind, seed, n, collided):
    layout = _layout(task, kind, seed, n)
    assert contact_exposed_envs(layout) == [e for e in range(n) if e not in collided]
    assert sorted(physx_world_order(layout)) == list(range(n))


def test_a_uniform_wave_is_in_identity_order():
    layout = _layout("put_green_block_into_bowl", "Default", 1234, 16)
    assert physx_world_order(layout) == list(range(16)) and contact_exposed_envs(layout) == []


def _split(task, kind, seed, n):
    from tooling.common import twin_config

    plan = build_plan(twin_config(task), kind, n, np.random.default_rng(seed), seed=seed, run_ids=list(range(n)))
    plan = ScenePlan.from_dict(plan.to_dict())
    return build_layout(plan), build_layout(plan, split_varying=True), plan


@pytest.mark.parametrize("task,kind,seed,n", [m[:4] for m in MEASURED] + [
    ("put_green_block_into_bowl", "SB-VRB", 1234, 16), ("rotate_mug", "VSB-NOBJ", 2026, 50),
    ("pick_spoon", "VB-MOBJ", 1234, 50), ("stack_cubes", "SB-VRB", 2026, 16)])
def test_the_split_rule_exposes_no_env_and_keeps_what_the_wave_does_not_vary_shared(task, kind, seed, n):
    """The mixed-wave rule (PhysX): a name the wave varies gets one prototype per env; a name it does not vary (the SB-VRB
    cube, the robot's scene, distractors, the support) keeps one shared prototype. Then every env is the first env
    of its own combination, the world order is the identity, and no env is exposed (measured: r2_x/q26_split_*)."""
    old, new, plan = _split(task, kind, seed, n)
    assert contact_exposed_envs(new) == []
    by_name = {}
    for proto in new.objects:
        by_name.setdefault(proto.name, []).append(proto)
    for name, protos in by_name.items():
        varies = len({p.key for p in old.objects if p.name == name}) > 1
        if varies:
            assert sorted(len(p.env_ids) for p in protos) == [1] * n, name
        else:
            assert len(protos) == 1 and protos[0].env_ids == list(range(n)), name
    for e in range(n):    # every env still spawns the same spec per name
        assert set(new.env_object_keys[e]) == set(old.env_object_keys[e])


def test_a_uniform_wave_layout_is_unchanged_by_the_split():
    old, new, _ = _split("put_green_block_into_bowl", "Default", 1234, 16)
    assert [(p.key, p.env_ids) for p in new.objects] == [(p.key, p.env_ids) for p in old.objects]
    assert new.combinations == old.combinations and new.env_layout == old.env_layout


def test_the_structural_assertion_flags_the_b1_layout_and_passes_the_split_one():
    from realm.sim.layout import multi_env_variants

    old, new, _ = _split("put_green_block_into_bowl", "SB-VRB", 1234, 8)
    assert multi_env_variants(old) == ["bowl__v0", "bowl__v1"] and multi_env_variants(new) == []
    uniform, _, _ = _split("put_green_block_into_bowl", "Default", 1234, 8)
    assert multi_env_variants(uniform) == []


def test_the_clone_plan_read_back_names_assets_in_several_but_not_all_worlds():
    from realm.sim.layout import clone_plan_multi_env_variants

    # shared world [9]; world 0 = robot 0 + bowl A 1; world 1 = robot 0 + bowl B 2; envs 0, 0, 1, 1 (the old layout)
    members, starts = [9, 0, 1, 0, 2], [0, 1, 3, 5]
    assert clone_plan_multi_env_variants(members, starts, [0, 0, 1, 1]) == [1, 2]
    # one world per env, each variant in one world: nothing flagged (the robot is in every world)
    members, starts = [9, 0, 1, 0, 2, 0, 3, 0, 4], [0, 1, 3, 5, 7, 9]
    assert clone_plan_multi_env_variants(members, starts, [0, 1, 2, 3]) == []


def test_the_touch_check_calls_a_stopped_or_loaded_press_a_collision():
    from tooling.physics import touch_probe as tp

    assert tp.verdict([0.002, 0.03, 0.029, 0.03], [5.0, 0.0, 0.0, 2.0]) == \
        ["collides", "passes through", "passes through", "collides"]


def test_the_replication_read_back_refuses_a_variant_copied_to_some_envs():
    from realm.sim.scene_plan import partial_variant_copies

    env_ids = list(range(8))
    robot = (("/World/envs/env_0/Robot", "/World/envs/env_{}/Robot"), [1, 2, 3, 4, 5, 6, 7])
    bowl_v0 = (("/World/envs/env_0/bowl__v0", "/World/envs/env_{}/bowl__v0"), [1, 2])     # the old layout
    bowl_v4 = (("/World/envs/env_4/bowl__v4", "/World/envs/env_{}/bowl__v4"), [4])        # split: its own env
    assert partial_variant_copies([robot, bowl_v0], env_ids) == ["/World/envs/env_0/bowl__v0"]
    assert partial_variant_copies([robot, bowl_v4], env_ids) == []


@pytest.mark.parametrize("record,require,line", [
    ({"table": {"verdict": ["collides"] * 2}, "main": {"verdict": ["collides"] * 2}}, True, "PASS"),
    ({"table": {"verdict": ["collides", "passes through"]}, "main": {"verdict": ["collides"] * 2}}, True, "FAIL"),
    ({"table": {"skipped": "wall switch"}, "main": {"verdict": ["collides"] * 2},
      "target": {"verdict": ["passes through"] * 2}}, True, "PASS"),      # the target (a container) is not gated
    ({"error": "boom"}, True, "FAIL"),
])
def test_the_touch_verdict_lines_parse_as_the_suite_reads_them(record, require, line):
    import re

    from tests.run_suite import SCRIPT_VERDICT
    from tooling.physics import touch_probe as tp

    text = "\n".join(tp.verdict_lines("touch__x", tp.touch_status(record, require)))
    status = next(v for pattern, v in SCRIPT_VERDICT if re.search(pattern, text, re.M))
    assert status == line


def _touch_cells():
    from tests.run_suite import MIXED_WAVE_TOUCH_CELLS, MIXED_WAVE_TOUCH_WIDE_CELLS

    return [(f"test_mixed_wave_touch_{t}", t, k, 8) for t, k in MIXED_WAVE_TOUCH_CELLS] + list(MIXED_WAVE_TOUCH_WIDE_CELLS)


def test_the_scenes_level_runs_every_b1_touch_cell_with_its_env_count():
    "The scenes level pins one touch cell per exposed twin and setting, VB-MOBJ included, at seed 1234."
    from tests.run_suite import LEVELS, SUITE

    cells = _touch_cells()
    assert LEVELS["scenes"] == ["test_droid_scene_hold", *(name for name, *_ in cells)]
    assert ("test_mixed_wave_touch_pick_spoon_vb_mobj", "pick_spoon", "VB-MOBJ", 20) in cells
    for name, task, kind, envs in cells:
        argv = SUITE[name]["argv"]
        assert argv[argv.index("--task") + 1] == task and argv[argv.index("--kind") + 1] == kind, name
        assert argv[argv.index("--num_envs") + 1] == str(envs) and argv[argv.index("--seed") + 1] == "1234", name


@pytest.mark.parametrize("name,task,kind,n", [c for c in _touch_cells() if c[3] > 8])
def test_a_wide_touch_cell_is_the_smallest_wave_the_old_layout_exposed(name, task, kind, n):
    "The wide cell's env count is the first the old layout exposes (so the fix is measured there), and the split none."
    old, new, _ = _split(task, kind, 1234, n)
    assert contact_exposed_envs(old) and contact_exposed_envs(new) == []
    assert all(not contact_exposed_envs(_split(task, kind, 1234, m)[0]) for m in range(2, n))
