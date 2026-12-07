"""A46.2: the drivers plan a cell's whole evaluation stream before building a scene
(``realm.environments.stream_preflight``). The run then uses exactly the plans it used before (the preflight draws
from a copy of the generator, or is the driver's own up-front plan), a rollout that cannot be laid out makes the
cell ``UnplannableCell`` (not ``UnsupportedCell``), and a resumed run plans the full stream again. Host."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from realm.environments.capabilities import UnsupportedCell
from realm.environments.stream_preflight import UnplannableCell, plan_stream, waves
from realm.placement import PlacementError
from tests._registered import needs_shared, profiles, shared_driver

ROOT = Path(__file__).resolve().parents[1]
TASK = "REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml"


def _digest(plan):
    from tooling.physics.twin_matrix import digest

    return digest(plan if isinstance(plan, dict) else plan.to_dict())


def test_waves_are_the_drivers_partition():
    assert waves(5, 2) == [[0, 1], [2, 3], [4]] and waves(3, 8) == [[0, 1, 2]]


def test_a_placement_error_is_its_own_outcome():
    def plan(ids):
        if 9 in ids:
            raise PlacementError("no free spot for 'banana' among 5 placed footprints")
        return ids

    with pytest.raises(UnplannableCell) as err:
        plan_stream(plan, waves(25, 1), cell="G1D/put_banana_into_box/VB-POSE", seed=1234, repeats=25)
    assert not isinstance(err.value, (UnsupportedCell, NotImplementedError))
    assert str(err.value).startswith("G1D/put_banana_into_box/VB-POSE: cannot plan 25 rollouts at seed 1234: "
                                     "rollout 9 raises PlacementError: no free spot for 'banana'")
    assert plan_stream(lambda ids: ids, waves(4, 2), cell="c", seed=0, repeats=4) == [[0, 1], [2, 3]]


@pytest.mark.parametrize("kind", ["Default", "VB-POSE"])
def test_droid_preflight_leaves_the_runs_plans_unchanged(kind):
    "realm.eval: the preflight plans on a deep copy; the run's waves are the plans it planned without one."
    from realm.environments.planner import PlanRequest, build_plan

    def run_waves(rng, num_envs=4, repeats=8):
        request = PlanRequest(TASK, kind, num_envs, rng, robot="DROID", seed=1234)
        return [build_plan(replace(request, num_envs=len(ids), run_ids=ids)) for ids in waves(repeats, num_envs)]

    reference = [_digest(p) for p in run_waves(np.random.default_rng(1234))]
    rng = np.random.default_rng(1234)
    preflight = replace(PlanRequest(TASK, kind, 4, rng, robot="DROID", seed=1234), rng=copy.deepcopy(rng))
    checked = plan_stream(lambda ids: build_plan(replace(preflight, num_envs=len(ids), run_ids=ids)), waves(8, 4),
                          cell="DROID", seed=1234, repeats=8)
    assert [_digest(p) for p in checked] == reference                 # the preflight saw the run's plans
    assert [_digest(p) for p in run_waves(rng)] == reference          # and consumed none of the run's draws


@needs_shared
def test_shared_preflight_is_the_drivers_up_front_plan():
    "realm.shared_eval: plan_stream over the run's generator equals the former list of waves."
    from realm.environments.shared_planner import build_plan
    from realm.environments.task_specs import load_spec

    spec, profile = load_spec("BIMANUAL/cap_the_pen"), profiles()["YAM_crank_bimanual_aligned_pd_control"]()
    old = np.random.default_rng(7)
    before = [build_plan(spec, profile, old, range(w, min(w + 2, 5)), "VB-POSE", "studio") for w in range(0, 5, 2)]
    rng = np.random.default_rng(7)
    after = plan_stream(lambda ids: build_plan(spec, profile, rng, ids, "VB-POSE", "studio"), waves(5, 2),
                        cell="c", seed=7, repeats=5)
    assert [_digest(p) for p in after] == [_digest(p) for p in before]


@needs_shared
def test_the_known_cell_is_unplannable_at_the_default_seed():
    "G1D/put_banana_into_box/VB-POSE: rollout 9 of the evaluation stream at DEFAULT_SEED (A41.5 census)."
    from realm.config.shared import DEFAULT_SEED
    from tooling.physics.stream_census import twin_cell

    row = twin_cell("G1D", "put_banana_into_box", "VB-POSE", repeats=10, seed=DEFAULT_SEED)
    assert (row["status"], row["rollout"]) == ("unplannable", 9)
    assert "cannot plan 10 rollouts at seed 1234" in row["reason"]


def test_both_drivers_plan_the_full_stream_before_any_scene():
    eval_src = (ROOT / "realm/eval.py").read_text()
    droid = eval_src[eval_src.index("def _evaluate_droid("):]
    assert droid.index("plan_stream(") < droid.index("prepare_cell(") < droid.index("_replay_completed_waves(")
    assert "rng=copy.deepcopy(rng)" in droid and "wave_partition(config.repeats, config.num_envs)" in droid
    driver = shared_driver()            # the shared engine's driver, when this tree carries it
    if driver is not None:
        shared = Path(driver.__file__).read_text()
        body = shared[shared.index("def _evaluate("):]
        assert body.index("plan_stream(") < body.index("prepare_cell(")
        assert "wave_partition(config.repeats, config.num_envs)" in body
