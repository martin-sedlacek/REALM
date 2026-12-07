"""DROID reset drop (realm/sim/scene_builder.py spawn_lifts): every movable object starts SPAWN_DROP_M above
where the plan rests it; stacked and contained objects take their support's lift and fall with it."""

import pytest

from realm.config.shared import SPAWN_DROP_M, SPAWN_DROP_MIN_M
from realm.environments.spec import ObjectSpec


def obj(name, pos, ext, fixed=False, role="distractor"):
    return ObjectSpec(name=name, role=role, kind="primitive", position=list(pos), bounding_box=list(ext),
                      primitive={"shape": "cube"}, fixed_base=fixed)


def test_lifts_follow_the_support_chain():
    from realm.sim.scene_plan import spawn_lifts

    table = obj("table", (0.5, 0, 0.4), (0.8, 1.6, 0.8), fixed=True, role="surface")
    cube2 = obj("cube2", (0.5, 0, 0.825), (0.05, 0.05, 0.05))
    cube = obj("cube", (0.5, 0.01, 0.875), (0.05, 0.05, 0.05))           # stacked on cube2
    pan = obj("pan", (0.3, 0.3, 0.82), (0.25, 0.25, 0.04))
    bottle = obj("bottle", (0.3, 0.3, 0.902), (0.06, 0.06, 0.2))          # stands on the pan's floor
    side = obj("side", (0.7, 0.3, 0.825), (0.05, 0.05, 0.05))             # alone on the table
    lifts = spawn_lifts([table, cube2, cube, pan, bottle, side], 0.05)
    assert "table" not in lifts
    assert lifts["cube2"] == lifts["side"] == lifts["pan"] == pytest.approx(0.05)
    assert lifts["cube"] == lifts["bottle"] == pytest.approx(0.05)     # the same lift: planned gap kept


def test_drop_constant():
    assert SPAWN_DROP_M >= SPAWN_DROP_MIN_M >= 0.02


def test_one_drop_per_physics_family_for_both_engines():
    # 2026-11-14: after the 5 cm drop (1 m/s) Newton left pick_water_bottle's upright bottle lying 10 cm
    # away in 118 matrix cells on all five profiles; after 2 cm it stands within 2.3 mm on DROID and G1D.
    from pathlib import Path

    from realm.config.shared import NEWTON_SPAWN_DROP_M, spawn_drop_m

    assert spawn_drop_m("newton") == NEWTON_SPAWN_DROP_M == SPAWN_DROP_MIN_M
    assert spawn_drop_m("physx") == SPAWN_DROP_M                    # the value the PhysX twins were accepted with
    root = Path(__file__).resolve().parents[1]
    assert "spawn_drop_m(h.preset.physics_family)" in (root / "realm/sim/scene_builder.py").read_text()
    assert "spawn_drop_m(preset.physics_family)" in (root / "realm/eval.py").read_text()


@pytest.mark.parametrize("family", ["physx", "newton"])
def test_shared_twins_drop_by_their_physics_family(monkeypatch, family):
    "A DROID twin in the shared engine starts at its planned pose raised by its physics family's drop."
    from realm.config.shared import spawn_drop_m
    from realm.sim.scene_plan import spawn_lifts
    from tests.fakes import task_env as harness

    module, journal = harness.load(monkeypatch)
    env, scene = harness.build(monkeypatch, module, journal, "REALM_DROID10_TWIN/pick_spoon/default.yaml", family=family)
    env.reset()
    raised = {}
    for name, obj in env.objects.items():
        _, _, written = next(call for call in scene[obj.key].calls if call[0] == "write_root_pose_to_sim_index")
        raised[name] = float(written["root_pose"][0, 2] - env.origins[0, 2] - obj.twin.initial_pose[2])
    assert raised == pytest.approx(spawn_lifts([obj.twin.spec for obj in env.objects.values()], spawn_drop_m(family)))
    assert raised["teaspoon"] == pytest.approx(spawn_drop_m(family))     # alone on the table: the family's drop
