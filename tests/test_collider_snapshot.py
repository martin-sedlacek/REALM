"""Mass snapshot of the DROID twin objects (host, no pxr): the mass rule's stored decisions and the plan masses.

``realm/config/objects/plan_masses.yaml`` stores, per asset, the facts the mass rule weighs and the rule's decision at
scale 1 (``decision``). The deciding half (``mass_rule.decide_body``, through ``tests.support.review``) is re-run on
the stored facts of every asset and must reproduce every stored decision; ``realm.environments.masses.plan_mass`` is
pinned for every twin object as the planner calls it (its own hint, its per-axis spawn scale) against
``tests/golden/collider_snapshot.json``.

    uv run python -m pytest -q tests/test_collider_snapshot.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = PROJECT_ROOT / "tests" / "golden" / "collider_snapshot.json"
#: Significant digits of the pinned plan masses.
DIGITS = 4


def _round(value, digits=DIGITS):
    if isinstance(value, float):
        # nan / inf as text: JSON has no such numbers and nan != nan would fail every comparison.
        return float(f"{value:.{digits}g}") if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    return value


def twin_objects() -> list:
    """[(task, ObjectSpec)] of every object of every active twin task's Default plan (seed 0, run 0, DROID):
    the configs' objects at their planned spawn scale, plus the twin scene furniture."""
    import numpy as np

    from realm.environments.planner import build_plan
    from tests.support import tasks

    out = []
    for task in tasks()[0]:
        plan = build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", "Default", 1, np.random.default_rng(0),
                          seed=0, run_ids=[0])
        out += [(task, obj) for obj in plan.env_specs[0].objects]
    return out


# ------------------------------------------------------------------------------------------------
# host half
# ------------------------------------------------------------------------------------------------
def plan_masses() -> dict:
    from realm.environments.masses import MASSES_PATH

    return yaml.safe_load(MASSES_PATH.read_text())


def test_stored_mass_decisions_follow_the_rule():
    """Every ``decision`` block of plan_masses.yaml is what the rule decides on the stored facts today."""
    from tests.support import review

    data = plan_masses()
    wrong = []
    for key, entry in sorted(data["masses"].items()):
        decided = review(entry["bodies"], entry["decision"]["hint"])
        if decided != entry["decision"]:
            wrong.append(key)
    assert not wrong, f"{len(wrong)} plan_masses.yaml decisions differ from the rule: {wrong[:20]}"


def plan_mass_rows() -> dict:
    """{task/object name: kg or None} -- ``realm.environments.masses.plan_mass`` for every object of every twin
    Default plan, as the light-body plan rule calls it (the object's hint, its per-axis spawn scale)."""
    from realm.environments.masses import plan_mass

    out = {}
    for task, obj in twin_objects():
        kg = plan_mass(obj)
        out[f"{task}/{obj.name}"] = None if kg is None else _round(float(kg), 6)
    return out


def test_twin_plan_masses_match_snapshot():
    snapshot = json.loads(SNAPSHOT.read_text())
    assert plan_mass_rows() == snapshot["plan_masses"]
