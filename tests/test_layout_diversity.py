"""P8.4.4 layout diversity (tooling/physics/layout_diversity.py): what counts as a layout, the closest pair, and
that planning one env per call reproduces an evaluation wave (host)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from tooling.physics import layout_diversity as L

TASK = "put_green_block_into_bowl"


def _spec(position, run_id=0, quat=(0.0, 0.0, 0.0, 1.0)):
    return dict(objects=[dict(name="cube", role="main", position=list(position), orientation=list(quat))],
                notes=[f"run {run_id}"], extras=dict(run_id=run_id))


def test_run_id_and_notes_are_not_layout():
    assert L.layout_digest(_spec((0.5, 0, 0.8), 0)) == L.layout_digest(_spec((0.5, 0, 0.8), 7))
    assert L.layout_digest(_spec((0.5, 0, 0.8))) != L.layout_digest(_spec((0.5, 0.001, 0.8)))


def test_diversity_counts_and_closest_pair():
    specs = [_spec((0.5, 0, 0.8)), _spec((0.5, 0, 0.8), 1), _spec((0.6, 0, 0.8), 2, (0, 0, np.sin(0.5), np.cos(0.5)))]
    d = L.diversity(specs)
    assert (d["episodes"], d["layouts"], d["main_poses"]) == (3, 2, 2)
    assert d["min_translation_m"] == 0.0 and d["closest_pair"] == [0, 1]
    assert L.rotation_deg(np.array([0, 0, 0, 1.0]), np.array([0, 0, np.sin(0.5), np.cos(0.5)])) == pytest.approx(
        np.degrees(1.0))
    assert len(L.flags([dict(robot="DROID", task=TASK, kind="Default", status="ok", eval=d)])) == 1


@pytest.mark.parametrize("kind", ["Default", "VB-POSE"])
def test_one_env_per_call_equals_a_wave(kind):
    "Every env draws its own task stream from the evaluation generator, so wave width does not change a plan."
    from realm.environments.planner import build_plan, default_background
    from tooling.common import twin_config

    cfg = twin_config(TASK)
    wave = build_plan(cfg, kind, 4, np.random.default_rng(1234), seed=1234, run_ids=[0, 1, 2, 3])
    for spec in wave.env_specs:
        spec.extras.setdefault("background", default_background(cfg))
    stream = L.eval_stream("DROID", TASK, kind, 4, 1234)
    assert [L.layout_digest(s) for s in wave.to_dict()["env_specs"]] == [L.layout_digest(s) for s in stream]


def test_default_twin_is_one_layout_and_pose_perturbation_is_not():
    default = L.diversity(L.eval_stream("DROID", TASK, "Default", 4, 1234))
    pose = L.diversity(L.eval_stream("DROID", TASK, "VB-POSE", 4, 1234))
    assert default["layouts"] == 1 and default["main_poses"] == 1
    assert pose["main_poses"] == 4 and pose["min_translation_m"] > 0


def test_matrix_specs_are_the_golden_plans():
    from tooling.physics.twin_matrix import SEEDS

    specs = L.matrix_specs("DROID", TASK, "Default")
    assert len(specs) == len(SEEDS)
    assert len({L.layout_digest(copy.deepcopy(s)) for s in specs}) == 1
