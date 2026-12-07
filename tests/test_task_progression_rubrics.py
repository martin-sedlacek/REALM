"""Does every stage a task rubric names actually have a checker that can be called?

The one ladder (``realm.environments.ladder``) evaluates a stage through ``STAGE_CHECKS[stage](inputs, reference,
rules, pending)``. A stage name in `realm/config/tasks/task_progressions.yaml` that is not a key of ``STAGE_CHECKS``
is a KeyError thrown mid rollout (``Scorer.evaluate``), and a checker that does not take those four arguments is the
same crash one line later. The container tests run `--model_type debug`, which holds the arm still, so no rollout
ever advances far enough to evaluate a late stage.

Until d2's commit 6 this parsed the 1.x facade ``realm/environments/task_progression.py`` (its
``success_conditions``); the facade is gone, and the contract it checked is now ``STAGE_CHECKS``'s.
THIS TEST NEEDS NO CONTAINER, NO SIMULATOR AND NO GPU.

    python3 tests/test_task_progression_rubrics.py
"""
import inspect
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
from realm.environments.ladder import STAGE_CHECKS  # noqa: E402
from realm.environments.scoring import droid_ladders  # noqa: E402
RUBRICS = PROJECT_ROOT / "realm/config/tasks/task_progressions.yaml"

#: What the MOVE_JOINT_* stages are since P6s2a (2026-11-17): openness moved from its reset value by more than
#: MOVE_JOINT_THRESHOLDS, either way (realm/environments/ladder.py). PINNED: a change is a scoring change.
EXPECTED_MOVE_JOINT = ("MOVE_JOINT_SMALL", "MOVE_JOINT_LARGE", "MOVE_JOINT_FULL")


def main():
    rubrics = droid_ladders(yaml.safe_load(RUBRICS.read_text()))
    stages = {}
    for task_type, stage_list in rubrics.items():
        for stage in stage_list:
            stages.setdefault(stage, []).append(task_type)
    print(f"{len(rubrics)} task types, {len(stages)} distinct stages, {len(STAGE_CHECKS)} stage checks")
    failures = []
    for stage in sorted(s for s in stages if s not in STAGE_CHECKS):
        failures.append(f"[1] rubric stage {stage!r} (used by {', '.join(stages[stage])}) has no STAGE_CHECKS entry")
    for stage, fn in sorted(STAGE_CHECKS.items()):
        required = [p for p in inspect.signature(fn).parameters.values() if p.default is p.empty]
        if len(required) != 4:
            failures.append(f"[2] STAGE_CHECKS[{stage!r}] takes {len(required)} required arguments, not "
                            "(inputs, reference, rules, pending)")
    for stage in EXPECTED_MOVE_JOINT:
        if stage not in STAGE_CHECKS:
            failures.append(f"[3] {stage} has no check")
    print(f"[info] checks named by no DROID rubric: {sorted(set(STAGE_CHECKS) - set(stages))}")
    print("\n" + "=" * 78)
    if failures:
        print(f"FAILED -- {len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
    else:
        print("PASSED -- every rubric stage resolves to a check that takes (inputs, reference, rules, pending)")
    print("=" * 78)
    return 1 if failures else 0


def test_every_rubric_stage_has_a_check():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
