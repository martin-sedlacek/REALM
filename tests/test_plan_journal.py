"""One plan record per rollout for both engines (realm_logging), with a read path for the shared engine's
older one-line-per-wave journals (realm_logging.plan_records, run_state.prepare_cell, artifacts.check_run)."""
from __future__ import annotations

import copy
import json

import numpy as np

from realm import realm_logging
from realm.artifacts import check_run
from realm.environments.shared_planner import build_plan
from realm.realm_logging import bimanual_plan_line, plan_records, read_plan_lines
from realm.robots.manipulators import ROBOTS
from realm.run_state import prepare_cell


def _wave(run_ids, kind="V-AUG"):
    return build_plan("G1/put_fruit_on_plate", ROBOTS["G1D"](), np.random.default_rng(3), run_ids, kind)


def test_shared_record_is_one_episode_and_leaves_the_wave_plan_alone():
    plan = _wave([4, 5, 6])
    before = copy.deepcopy(plan)
    records = [bimanual_plan_line(plan, i, 9, dict(physics="newton"), "put_fruit_on_plate") for i in range(3)]
    assert plan == before
    for i, record in enumerate(records):
        assert record["run_id"] == 4 + i and record["wave_index"] == i and record["num_envs"] == 3
        assert record["task"] == "put_fruit_on_plate" and record["perturbation"] == "V-AUG" and record["seed"] == 9
        assert record["plan"]["episodes"] == [plan["episodes"][i]]
        assert {k: v for k, v in record["plan"].items() if k != "episodes"} == \
            {k: v for k, v in plan.items() if k != "episodes"}
        assert {"git_commit", "source_sha256", "registry_sha256", "physics"} <= set(record["simulation"])


def _legacy_wave_line(plan, seed=9):
    "What record_bimanual_plan wrote before 2.5: the whole wave, provenance merged in."
    return dict(plan, seed=seed, version="2.5.0", git_commit="abc", source_sha256="s", registry_sha256=None,
                simulation=dict(physics="newton"))


def test_legacy_wave_lines_read_as_per_rollout_records(tmp_path):
    lines = [_legacy_wave_line(_wave([0, 1])), _legacy_wave_line(_wave([2]))]
    records = plan_records(lines)
    assert [r["run_id"] for r in records] == [0, 1, 2]
    assert [r["wave_index"] for r in records] == [0, 1, 0] and [r["num_envs"] for r in records] == [2, 2, 1]
    assert records[1]["plan"]["episodes"] == [lines[0]["episodes"][1]]
    assert records[0]["simulation"] == dict(physics="newton", git_commit="abc", source_sha256="s", registry_sha256=None)
    droid = {"run_id": 3, "env_spec": {}}
    assert plan_records([droid]) == [droid]
    path = tmp_path / "plans/t_V-AUG.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert [r["run_id"] for r in read_plan_lines(path)] == [0, 1, 2]


def _complete_cell(root, ids):
    rows = [dict(run_id=i, binary_SR=0., task_progression=0., steps=3) for i in ids]
    realm_logging.save_results(rows, str(root / "reports"), "t", "V-AUG")
    for i in ids:
        realm_logging.append_trajectory(str(root), "t", "V-AUG", i, np.zeros((3, 7)), np.zeros((3, 7)))
    realm_logging.close_parquets()


def test_artifact_gate_reads_both_journal_shapes(tmp_path):
    _complete_cell(tmp_path, range(3))
    path = tmp_path / "plans/t_V-AUG.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(_legacy_wave_line(_wave(ids))) + "\n" for ids in ([0, 1], [2])))
    check_run(tmp_path, 3, task="t", perturbation="V-AUG")
    plan = _wave([0, 1, 2])
    path.write_text("".join(json.dumps(bimanual_plan_line(plan, i, 9, {})) + "\n" for i in range(3)))
    check_run(tmp_path, 3, task="t", perturbation="V-AUG")


def test_resume_keeps_the_committed_records_of_a_wave_journal(tmp_path):
    identity = dict(seed=9)
    prepare_cell(tmp_path, "t", "V-AUG", identity)
    _complete_cell(tmp_path, range(3))
    path = tmp_path / "plans/t_V-AUG.jsonl"
    path.write_text("".join(json.dumps(_legacy_wave_line(_wave(ids))) + "\n" for ids in ([0, 1], [2, 3]))
                    + '{"interrupted":')
    assert len(prepare_cell(tmp_path, "t", "V-AUG", identity, resume=True)) == 3
    kept = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["run_id"] for r in kept] == [0, 1, 2] and all("plan" in r for r in kept)
