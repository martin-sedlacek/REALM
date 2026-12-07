"""A-R15.1: REALM's mass rule is evaluated twice for every twin object: at plan time on the stored facts
(``realm.environments.masses.plan_mass``, the declared side and the plan journal) and at spawn on the file each
preset spawns (``realm.sim.mass.plan_mass_rule`` on the spawned prim; PhysX: the shipped SimReady package, which
PhysX then delivers exactly). They must agree within 0.2 % (:data:`TOLERANCE`); a failure prints both
numbers. Asset tier: pxr and the asset root (the packages are read, nothing is written).
A package with several bodies (the water bottle and its cap, welded at spawn: ``merged_body``) is skipped."""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pxr")

TOLERANCE = 2e-3


def _spawn_mass(usd: str, scale, hints):
    "The spawn's mass-rule total (movable bodies) of ``usd`` referenced at ``scale``, as finish_spawn decides it."
    from pxr import Usd, UsdGeom

    from realm.sim.mass import plan_mass_rule

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/obj")
    source = Usd.Stage.Open(usd)
    root.GetPrim().GetReferences().AddReference(usd, source.GetDefaultPrim().GetPath())
    root.AddScaleOp().Set(tuple(float(s) for s in scale))
    rows = plan_mass_rule(root.GetPrim(), hints)
    return (sum(float(d["mass_kg"]) for _, d, _ in rows) if rows else None), len(rows)


def _cases():
    from realm.assets.catalog import asset_root

    if not (Path(asset_root()) / "realm").is_dir():
        return []
    import numpy as np

    from realm.environments.planner import build_plan
    from tooling.common import TWIN_TASKS, twin_config

    out = []
    for task in TWIN_TASKS:
        plan = build_plan(twin_config(task), "Default", 1, np.random.default_rng(1234), seed=1234, run_ids=[0])
        for o in plan.env_specs[0].objects:
            if o.kind != "primitive" and o.usd_path and not o.fixed_base and not o.is_articulated:
                out.append((task, o))
    return out


@pytest.mark.parametrize("task, obj", _cases(), ids=lambda v: getattr(v, "name", v))
def test_the_plan_and_the_physx_spawn_weigh_a_twin_object_alike(task, obj):
    from realm.assets.catalog import expand_path
    from realm.assets.mass_rule import object_hint
    from realm.assets.shipped import shipped_object
    from realm.environments.masses import plan_mass

    shipped = shipped_object(obj)
    if shipped is obj:
        pytest.skip("not a registry stand-in: PhysX spawns the file the plan weighs")
    plan = plan_mass(obj)
    spawn, bodies = _spawn_mass(expand_path(shipped.usd_path), shipped.scale, object_hint(obj))
    if bodies > 1:
        pytest.skip("the spawn welds several bodies into one (merged_body): not reproduced on the host")
    assert plan and spawn, (task, obj.name, plan, spawn)
    assert abs(spawn - plan) <= TOLERANCE * plan, \
        f"{task}/{obj.name}: plan {plan:.7g} kg, PhysX spawn {spawn:.7g} kg (ratio {spawn / plan:.6f})"
