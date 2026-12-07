"""SB-NOUN on the drawer tasks: every env's scored joint is the joint its plan names, never drawer_joint_00.

SB-NOUN re-points the main drawer's ``articulation.joint`` per env ("top" / "middle",
``realm/environments/perturbations/sb_noun.py``). The build spawns one prototype per joint (the joint is part of
``object_signature``) and resolves each handle's ``joint_id`` from its prototype's spec
(``scene_builder._object_handles``); the snapshot reads ``joint_pos[inst, joint_id]``
(``object_snapshot.ObjectStateReader``) and the stage predicates read the main's openness from it. Host only: the
plan, the layout and the reader, with a fake articulation whose two drawer joints hold different positions.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from realm.environments.object_snapshot import ObjectStateReader
from realm.environments.planner import build_plan
from realm.environments.spec import ScenePlan
from realm.sim.layout import build_layout
from tests.fakes.sim_data import FakeArticulation

SEED, NUM_ENVS = 1234, 8
JOINTS = ("drawer_joint_00", "drawer_joint_01", "drawer_joint_02")


def _plan(task):
    from tooling.common import twin_config

    plan = build_plan(twin_config(task), "SB-NOUN", NUM_ENVS, np.random.default_rng(SEED), seed=SEED,
                      run_ids=list(range(NUM_ENVS)))
    return ScenePlan.from_dict(plan.to_dict())


@pytest.mark.parametrize("task", ["open_drawer", "close_drawer"])
def test_sb_noun_scores_the_plans_drawer_in_every_env(task):
    plan = _plan(task)
    mains = [spec.main_object() for spec in plan.env_specs]
    joints = [m.articulation["joint"] for m in mains]
    # the draw at this seed re-points some envs to the middle drawer: the test needs both
    assert {"drawer_joint_00", "drawer_joint_01"} <= set(joints), joints
    for spec, main in zip(plan.env_specs, mains):
        adjective = next(a for a, j in main.articulation["joints_by_location"].items() if j == main.articulation["joint"])
        assert adjective in spec.instruction, (spec.instruction, main.articulation["joint"])

    # the build's joint source: the prototype each env spawns from carries that env's plan joint
    layout = build_layout(plan)
    protos = {p.key: p for p in layout.objects}
    for env_id, main in enumerate(mains):
        proto = protos[layout.env_object_keys[env_id][main.name]]
        assert env_id in proto.env_ids
        assert proto.spec.articulation["joint"] == main.articulation["joint"], env_id

    # the reader and the predicates' openness: each drawer joint holds a different position
    q = {"drawer_joint_00": 0.03, "drawer_joint_01": 0.27, "drawer_joint_02": 0.15}
    handles, poses, positions = [{} for _ in mains], {}, {}
    for proto in layout.objects:
        if proto.name != mains[0].name:
            continue
        asset = FakeArticulation(joint_names=JOINTS, joint_pos=np.tile([q[j] for j in JOINTS], (len(proto.env_ids), 1)))
        joint_id = asset.find_joints([str(proto.spec.articulation["joint"])])[0][0]   # as _object_handles does
        positions[proto.key] = asset.data.joint_pos.torch
        poses[proto.key] = (np.zeros((len(proto.env_ids), 3)), np.tile([0.0, 0.0, 0.0, 1.0], (len(proto.env_ids), 1)))
        for inst, env_id in enumerate(proto.env_ids):
            handles[env_id][proto.name] = SimpleNamespace(
                spec=plan.env_specs[env_id].object(proto.name), key=proto.key, inst=inst, has_view=True,
                articulated=True, joint_id=joint_id, joint_limits=(0.0, 0.3), origin_offset=None,
                root_link_offset=None)
    reader = ObjectStateReader(handles)
    rows = reader.read_arrays(poses, positions, np.zeros((len(mains), 3)))
    body = reader.body(rows, [m.name for m in mains])
    np.testing.assert_allclose(body.joint_pos, [q[j] for j in joints])
    np.testing.assert_allclose(body.openness(), [q[j] / 0.3 for j in joints])
