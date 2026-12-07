"""One plan format for the twins (P6s2c1, A18): a shared robot's twin plan is the DROID planner's ``ScenePlan`` with
``EnvSpec.transfer``, and it carries exactly the draws of the twin dict it replaced (``tests/frozen_twin_plan.py``).

For every twin-matrix cell of a shared robot (``tooling.physics.twin_matrix``: task x kind x seed), both planners run
from the same seed and must agree on the status (ready, or the same refusal), and for a ready cell:

* the resolved draws decoded from each plan are equal exactly: every object's fields with its position in the robot's
  frame (pose, size, asset, articulation, B-HOBJ physics scales), every camera's pose, the lights, the V-LIGHT light,
  the V-AUG image augmentation, the instruction and the background;
* the shared engine's wave dict read from the new plan (``twin_transfer.shared_view``) is the old dict key for key
  without ``droid_source``: the simulator receives the same input, so PhysX runs stay bit-identical;
* the new plan without ``transfer`` is the old ``droid_source`` plus the background it now records.

    uv run python -m pytest -q tests/test_twin_plan_format.py                                  # seed 0 (make check)
    REALM_TWIN_FORMAT_SEEDS=all uv run python -m pytest -q tests/test_twin_plan_format.py      # seeds 0, 1234, 2026
    uv run python tests/test_twin_plan_format.py                                               # every seed; counts
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from realm.environments.spec import ScenePlan  # noqa: E402
from tests._registered import needs_shared, profiles  # noqa: E402

SEEDS_ENV = "REALM_TWIN_FORMAT_SEEDS"


def _cells(seeds):
    from tooling.common import executes
    from tooling.gallery.cells import kinds, tasks
    from tooling.physics.twin_matrix import ROBOTS

    # the twins each shared robot executes (realm/config/robot_tasks.yaml): not the drawers, which run on DROID only
    return [(r, t, k, s) for r in ROBOTS if r != "DROID" for t in tasks()[0] if executes(r, t) for k in kinds()
            for s in seeds]


def draws(scene_plan: dict, translation, background) -> dict:
    "What a twin plan resolved: objects, cameras and lights in the robot's frame, physics scales, image aug, text."
    spec = scene_plan["env_specs"][0]
    shift = np.asarray(translation, float)

    def moved(record):   # a mounted (wrist) camera has no position of its own
        return record if record["position"] is None else dict(record, position=(np.asarray(record["position"]) + shift).tolist())

    return dict(objects=[moved(o) for o in spec["objects"]], cameras=[moved(c) for c in spec["cameras"]],
                lights=spec["lights"], light=spec["extras"].get("light"), image_aug=spec["image_aug"],
                physics={o["name"]: o["physics"] for o in spec["objects"]}, instruction=spec["instruction"],
                background=background)


def compare(cell) -> tuple:
    """(cell key, the golden's status, list of differences) for one (robot, task, kind, seed). The new plan is the
    golden's (``twin_matrix.plan_cell``); a cell it declares refused or not applicable is never planned."""
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.twin_transfer import shared_view
    from tests import frozen_twin_plan
    from tooling.common import twin_background, twin_config
    from tooling.physics.twin_matrix import plan_cell

    robot, task, kind, seed = cell
    row = plan_cell(*cell)
    if row["status"] != "ready" and row["reason"].startswith("declared"):
        return row["key"], row["status"], []
    try:
        old = frozen_twin_plan.build_plan(twin_config(task), profiles()[robot](), np.random.default_rng(seed), [0], kind,
                                          twin_background(task))
    except UnsupportedCell as exc:
        same = row["status"] == "refused" and row["reason"] == str(exc)
        return row["key"], row["status"], [] if same else [f"old refused ({exc}), new {row['status']}"]
    if row["status"] != "ready":
        return row["key"], row["status"], [f"old ready, new {row['status']}: {row['reason']}"]
    new = row["plan"]
    problems = []
    transfer = new["env_specs"][0]["transfer"]
    if draws(new, transfer["translation"], new["env_specs"][0]["extras"]["background"]) != \
            draws(old["droid_source"], old["task"]["scene"]["droid_twin"]["translation"], old["background"]):
        problems.append("resolved draws differ")
    if shared_view(new, profiles()[robot]()) != _without_twin_light({k: v for k, v in old.items() if k != "droid_source"}):
        problems.append("the shared engine's wave dict differs")
    source = copy.deepcopy(old["droid_source"])
    source["env_specs"][0]["extras"].setdefault("background", old["background"])
    source["seed"] = seed   # the frozen planner took PlanRequest's default (0 then); the twin planner records the run's
                            # seed (provenance only: no draw reads it)
    del new["env_specs"][0]["transfer"]
    if new != source:
        problems.append("the ScenePlan without its transfer is not the old droid_source")
    if ScenePlan.from_dict(source).to_dict() != source:
        problems.append("the DROID plan does not round-trip")
    return row["key"], row["status"], problems


def _without_twin_light(plan: dict) -> dict:
    "Since P6s2c2 the wave's light has one source, its episode's (``step_rules.wave_light``): no copy in the scene."
    plan = copy.deepcopy(plan)
    plan["task"]["scene"]["droid_twin"].pop("light", None)
    return plan


def sweep(seeds, jobs=None) -> list:
    jobs = jobs or max(1, min(32, os.cpu_count() or 1))
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(compare, _cells(seeds), chunksize=2))


def _seeds():
    from tooling.physics.twin_matrix import SEEDS

    raw = os.environ.get(SEEDS_ENV, "").strip().lower()
    return list(SEEDS) if raw == "all" else [int(s) for s in raw.split(",")] if raw else [0]


def test_droid_plans_serialise_without_a_transfer():
    from realm.environments.planner import build_plan

    plan = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", "Default", 1, np.random.default_rng(0))
    assert "transfer" not in plan.to_dict()["env_specs"][0]
    assert ScenePlan.from_dict(plan.to_dict()).env_specs[0].transfer is None


@needs_shared
def test_a_twin_plan_round_trips_with_its_typed_transfer():
    from realm.environments.shared_planner import build_plan
    from realm.environments.spec import RobotTransfer

    plan = build_plan("REALM_DROID10_TWIN/pick_spoon/default.yaml", profiles()["G1D"](), np.random.default_rng(0), [0],
                      "Default", "hdri:twin__pick_spoon")
    typed = ScenePlan.from_dict(plan)
    assert isinstance(typed.env_specs[0].transfer, RobotTransfer) and typed.env_specs[0].transfer.robot == "G1D"
    assert typed.to_dict() == plan


def test_twin_plans_from_before_c1_do_not_load():
    from realm.environments.twin_transfer import shared_view

    with pytest.raises(ValueError, match="before P6s2c1"):
        shared_view({"droid_source": {}}, None)


@pytest.mark.slow
@needs_shared
def test_every_shared_twin_cell_keeps_its_draws():
    rows = sweep(_seeds())
    bad = [(key, problems) for key, _, problems in rows if problems]
    assert not bad, f"{len(bad)} cell(s) differ: {bad[:20]}"
    assert Counter(status for _, status, _ in rows)["ready"] > 0


if __name__ == "__main__":
    from tooling.physics.twin_matrix import SEEDS

    rows = sweep(list(SEEDS))
    counts = Counter((key.split("/")[0], status, not problems) for key, status, problems in rows)
    for (robot, status, equal), n in sorted(counts.items()):
        print(f"{robot:20s} {status:8s} {'equal' if equal else 'DIFFERENT'} {n}")
    print([key for key, _, problems in rows if problems][:20])
