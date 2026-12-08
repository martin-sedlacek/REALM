"""How often the driver reads the environment per control step, pinned to main ``91ca724`` (before the one wave
loop): the DROID env views, counted through the scripted environments of ``tests/test_driver_replay.py``, per step
(the env's step count when the read happens).

``REFERENCE`` was measured by running this file's ``__main__`` against main ``91ca724``'s drivers:

    uv run python tests/test_driver_reads.py      # prints the counts of the drivers in this checkout
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_driver_replay import FakeObservation, FakeRealmEnv, droid_runner  # noqa: E402

#: The DROID env's per-env reads (``env_logic.DroidWaveLogic``) under the names main's EnvView gave them, which
#: ``REFERENCE`` keeps (d2's commit 6 removed the view; the reads and their counts are the same).
VIEW_READS = {"get_ee_pose": "ee_pose", "check_collisions": "contact_pair", "check_grasp_condition": "grasping",
              "is_placed_on_target": "placed_on_target", "object_poses": "poses_of", "world2robot": "to_robot_frame",
              "task_progression": "stage_done"}
DROID_SCENARIOS = {"droid_record": dict(repeats=2, num_envs=2, no_record=False),
                   "droid_blind": dict(repeats=2, num_envs=2, no_record=True)}


def droid_reads(monkeypatch, tmp_path, scenario):
    "Per step, the reads of the DROID driver: ``{step: {read: count}}``."
    counts, envs = {}, []

    def log(name):
        step = envs[-1].tick
        counts.setdefault(step, Counter())[name] += 1

    def counted(name, function):
        def wrapper(*args, **kwargs):
            log(name)
            return function(*args, **kwargs)
        return wrapper

    run = droid_runner(monkeypatch)
    init = FakeRealmEnv.__init__
    monkeypatch.setattr(FakeRealmEnv, "__init__", lambda self, *a, **k: (envs.append(self), init(self, *a, **k))[1])
    for label, name in VIEW_READS.items():
        monkeypatch.setattr(FakeRealmEnv, name, counted(label, getattr(FakeRealmEnv, name)))
    monkeypatch.setattr(FakeObservation, "member", counted("Observation.member", FakeObservation.member))
    if hasattr(FakeRealmEnv, "stage_flags"):
        monkeypatch.setattr(FakeRealmEnv, "stage_flags", counted("stage_flags", FakeRealmEnv.stage_flags))
    run(tmp_path, **DROID_SCENARIOS[scenario])
    return {step: dict(c) for step, c in sorted(counts.items())}


def _all(monkeypatch_factory, tmp_factory):
    out = {}
    for scenario in DROID_SCENARIOS:
        with monkeypatch_factory() as mp:
            out[scenario] = droid_reads(mp, tmp_factory(scenario), scenario)
    return out


def _views_only(counts, drop=("Observation.member", "stage_flags")):
    return {step: {k: v for k, v in c.items() if k not in drop} for step, c in counts.items()}


#: Main 91ca724's reads (see the module docstring). DROID's ``Observation.member`` counts are main's; the one wave
#: loop slices only the envs that query or film, never more than main. Since P6s2b (i) ``droid_row`` reads an env's
#: ``task_progression`` once, not twice. Since d3 (A36) DROID reads status (``check_collisions``,
#: ``check_grasp_condition``, ``get_ee_pose``) after the step, as the shared engine does: each of main's reads one
#: tick later (none at the reset state, one at each env's last step), the same count per env.
#: Since 1.5.0 (upstream issue #52) a grasp ends after GRASP_RELEASE_STEPS misses in a row, so the placement read at a
#: grasp's end comes two steps later (steps 8 and 9, not 6 and 7), the same count.
REFERENCE = {
    'droid_blind': {
        0: {"Observation.member": 2, "object_poses": 2, "world2robot": 2},   # d3: no status read of the reset state
        1: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        2: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        3: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        4: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2},
        5: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        6: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        7: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        8: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2, "is_placed_on_target": 1},
        9: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "is_placed_on_target": 1},
        10: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        11: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        12: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2},
        13: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        14: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        15: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        16: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2},
        17: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        18: {"Observation.member": 1, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "object_poses": 1},   # d3: run 0's last step is read; run 1 goes on
        19: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        20: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1, "world2robot": 1},
        21: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        22: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        23: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        24: {"check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1, "object_poses": 1, "task_progression": 2},   # d3: the last step's state is read; P6s2b (i): the flags once
    },
    'droid_record': {
        0: {"Observation.member": 2, "object_poses": 2, "world2robot": 2},   # d3: no status read of the reset state
        1: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        2: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        3: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        4: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2},
        5: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        6: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        7: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        8: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2, "is_placed_on_target": 1},
        9: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "is_placed_on_target": 1},
        10: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        11: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        12: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2},
        13: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        14: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        15: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        16: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "world2robot": 2},
        17: {"Observation.member": 2, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2},
        18: {"Observation.member": 1, "check_collisions": 2, "check_grasp_condition": 2, "get_ee_pose": 2, "object_poses": 1},   # d3: run 0's last step is read; run 1 goes on
        19: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        20: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1, "world2robot": 1},
        21: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        22: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        23: {"Observation.member": 1, "check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1},
        24: {"check_collisions": 1, "check_grasp_condition": 1, "get_ee_pose": 1, "object_poses": 1, "task_progression": 2},   # d3: the last step's state is read; P6s2b (i): the flags once
    },
    'shared_blind': {
        0: {"object_pose": 4, "policy_state": 1},
        1: {"rubric.fingers": 1, "collisions.flags": 1, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1},
        2: {"rubric.fingers": 1, "collisions.flags": 1, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1},
        3: {"rubric.fingers": 1, "collisions.flags": 1, "object_pose": 4, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1, "rubric.placed_fraction": 1},
        4: {"rubric.fingers": 1, "collisions.flags": 1, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1},
        5: {"rubric.fingers": 1, "collisions.flags": 1, "object_pose": 4, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1, "rubric.placed_fraction": 1},
    },
    'shared_record': {
        0: {"object_pose": 4, "policy_state": 1},
        1: {"rubric.fingers": 1, "collisions.flags": 1, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1},
        2: {"rubric.fingers": 1, "collisions.flags": 1, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1},
        3: {"rubric.fingers": 1, "collisions.flags": 1, "object_pose": 4, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1, "rubric.placed_fraction": 1},
        4: {"rubric.fingers": 1, "collisions.flags": 1, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1},
        5: {"rubric.fingers": 1, "collisions.flags": 1, "object_pose": 4, "policy_state": 1, "rubric.grasped": 1, "rubric.placed": 1, "rubric.placed_fraction": 1},
    },
}


@pytest.mark.parametrize("scenario", sorted(DROID_SCENARIOS))
def test_droid_view_reads_per_step_equal_main(scenario, monkeypatch, tmp_path):
    counts = droid_reads(monkeypatch, tmp_path, scenario)
    expected = REFERENCE[scenario]
    assert _views_only(counts) == _views_only(expected)
    assert all(c.get("stage_flags", 0) == 1 for step, c in counts.items() if step)   # one array read per step
    assert all(c.get("Observation.member", 0) <= expected[step].get("Observation.member", 0)
               for step, c in counts.items())


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        result = _all(pytest.MonkeyPatch.context, lambda name: Path(tmp) / name)
    print(json.dumps(result, indent=1, sort_keys=True))
