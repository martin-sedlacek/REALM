"""Pin SB-VRB's COMPATIBILITY_MATRIX against the task configs, on the host, with no GPU.

WHY THIS EXISTS. The matrix used to carry "open": ["close"] / "close": ["open"] while the task YAMLs
declare task_type "open_drawer" / "close_drawer". Neither half of that lined up:

  - the KEYS matched nothing, so `COMPATIBILITY_MATRIX.get(task_type, [])` fell through to `[]` and
    SB-VRB silently perturbed NOTHING on tasks 8 and 9. The cells stopped crashing, which is exactly
    what a fix looks like from the outside -- the 45-cell matrix would have reported them PASS.
  - the VALUES were not valid task_types either, so even a matching key would have raised KeyError
    on TASK_PROGRESSIONS[env.task_type] a few lines later.

The 2026-08-16 matrix verdict recommended a static test for precisely this and it never landed, so
the regression had nothing watching it. Every assertion below reads the SAME sources the
perturbation reads at runtime -- the task YAMLs and task_progressions.yaml -- so the test cannot
drift from them by holding its own copy of the answer.

A GPU cell run cannot replace this: a silent no-op passes a crash test.

RUNS ON THE HOST. The tables are read out of realm/config/shared.py with `ast` (see
module_level_dict) so the test cannot be fooled by an import-time rewrite, and the 1.x suites
archived under realm/config/tasks/_legacy_1x/ are skipped -- the planner refuses their schema.
"""

import ast
from pathlib import Path

import pytest
import yaml

from realm.environments.scoring import droid_ladders
from realm.environments.task_specs import SHARED_SUITES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_CONFIG_GLOB = "realm/config/tasks/**/*.yaml"
LEGACY_DIR = "_legacy_1x"
PROGRESSIONS = PROJECT_ROOT / "realm/config/tasks/task_progressions.yaml"
SHARED = PROJECT_ROOT / "realm/config/shared.py"


def module_level_dict(path, name):
    """Read a module-level literal dict out of `path` WITHOUT importing the module.

    Parsing is not a second copy of the answer -- it reads the SAME file the perturbations import
    from, so it cannot drift from what runs. ast.literal_eval, not eval: it accepts only literals,
    so a non-literal definition raises here rather than executing anything.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    raise AssertionError(f"no module-level `{name} = ...` literal in {path}")


def declared_task_types():

    declared = {}
    for path in sorted(PROJECT_ROOT.glob(TASK_CONFIG_GLOB)):
        if LEGACY_DIR in path.parts or path.relative_to(PROJECT_ROOT / "realm/config/tasks").parts[0] in SHARED_SUITES:
            continue
        try:
            cfg = yaml.safe_load(path.read_text())
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        task_type = cfg.get("task_type")
        if isinstance(task_type, str) and task_type:
            declared.setdefault(task_type, []).append(path.relative_to(PROJECT_ROOT).as_posix())
    return declared


def progression_task_types():
    return set(droid_ladders(yaml.safe_load(PROGRESSIONS.read_text())))


@pytest.fixture(scope="module")
def matrix():
    return module_level_dict(SHARED, "COMPATIBILITY_MATRIX")


@pytest.fixture(scope="module")
def verb_phrase():
    return module_level_dict(SHARED, "VERB_PHRASE")


def test_every_declared_task_type_is_a_matrix_key(matrix):

    declared = declared_task_types()
    missing = {t: files for t, files in declared.items() if t not in matrix}
    assert not missing, (
        "task_type(s) declared by task configs but absent from COMPATIBILITY_MATRIX -- SB-VRB would "
        "no-op on them, or raise, rather than perturbing: "
        + "; ".join(f"{t!r} (declared in {', '.join(files)})" for t, files in sorted(missing.items()))
    )


def test_every_matrix_value_is_a_real_task_type(matrix):

    valid = progression_task_types()
    bad = {key: [v for v in vals if v not in valid] for key, vals in matrix.items()}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, (
        "COMPATIBILITY_MATRIX value(s) are not keys of task_progressions.yaml, so drawing one would "
        f"KeyError in sb_vrb's TASK_PROGRESSIONS[env.task_type] lookup. Valid: {sorted(valid)}. "
        f"Offending: {bad}"
    )


def test_every_matrix_key_is_a_real_task_type(matrix):

    valid = progression_task_types()
    unknown = sorted(k for k in matrix if k not in valid)
    assert not unknown, (
        "COMPATIBILITY_MATRIX key(s) are not keys of task_progressions.yaml, so no task can ever "
        f"match them -- this is what 'open'/'close' looked like. Offending: {unknown}"
    )


def test_no_key_lists_itself(matrix):

    self_listed = sorted(k for k, vals in matrix.items() if k in vals)
    assert not self_listed, (
        "COMPATIBILITY_MATRIX key(s) list themselves, so SB-VRB can draw the task_type it already "
        f"had and 'task_type changed' stops being a sound assertion: {self_listed}"
    )


def test_opt_outs_are_deliberate_and_few(matrix):

    empty = sorted(k for k, vals in matrix.items() if not vals)
    assert empty == ["push"], (
        "The only deliberate SB-VRB opt-out is 'push' (commented out in the matrix rather than "
        f"deleted). Found: {empty}. If another task_type genuinely does not apply, say why in a "
        "comment there and update this test -- an empty list must never be arrived at by accident."
    )


def test_every_reachable_task_type_has_a_verb_phrase(matrix, verb_phrase):

    reachable = {v for vals in matrix.values() for v in vals}
    missing = sorted(reachable - set(verb_phrase))
    assert not missing, (
        "task_type(s) reachable from COMPATIBILITY_MATRIX have no VERB_PHRASE entry, so sb_vrb would "
        f"raise NotImplementedError when one is drawn: {missing}"
    )


def test_verb_phrases_are_not_task_types_verbatim(verb_phrase):

    leaked = sorted(k for k, phrase in verb_phrase.items() if "_" in phrase)
    assert not leaked, (
        "VERB_PHRASE value(s) still contain an underscore, so the instruction would read like "
        f"'open_drawer the top drawer' -- and sb_vrb's trailing .replace('_', ' ') would launder it "
        f"into the plausible 'open drawer the top drawer' instead of failing: {leaked}"
    )


# --------------------------------------------------------------------------------------------------
# The two 2026-08-19 fixes: SB-VRB's deliberate refusal of the drawer tasks, and the
# instruction_obj_to_replace field that has to be a substring of its own instruction.
# --------------------------------------------------------------------------------------------------


def module_level_set(path, name):

    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return set(ast.literal_eval(node.value))
    raise AssertionError(f"no module-level `{name} = ...` literal in {path}")


@pytest.fixture(scope="module")
def unsupported():
    return module_level_dict(SHARED, "UNSUPPORTED_BY_PERTURBATION")


def test_unsupported_task_types_are_explicit(unsupported):

    assert unsupported == {
        # push: no compatible skill for push, the cell would be Default under another name (A-R1 a).
        "SB-VRB": {"open_drawer", "close_drawer", "push"},
        "SB-NOUN": {"push"},
        "VB-MOBJ": {"open_drawer", "close_drawer"},
        # 2.0: no second articulated switch / cabinet asset exists to draw a replacement from.
        "VSB-NOBJ": {"push", "open_drawer", "close_drawer"},
    }, (
        "Unexpected unsupported task registry; update it deliberately with a reason. "
        f"Found: {unsupported}"
    )


def test_unsupported_task_types_stay_matrix_keys(matrix, unsupported):

    missing = sorted({t for types in unsupported.values() for t in types if t not in matrix})
    assert not missing, (
        "task_type(s) in UNSUPPORTED_BY_PERTURBATION are absent from COMPATIBILITY_MATRIX. sb_vrb would "
        "then raise KeyError (table and configs disagree) instead of the NotImplementedError that "
        f"says the refusal is deliberate: {missing}"
    )


def test_instruction_obj_to_replace_occurs_in_its_instruction():
    """sb_noun.py and vsb_nobj.py do instruction.replace(field, ...).

    A field that is not a substring of the instruction replaces nothing, so the perturbation reports
    PASS while not perturbing. close_drawer/default.yaml carried the VERB ("close drawer") instead of
    the object ("top drawer") and was the only one of the ten desk-suite tasks to do so; 9:VSB-NOBJ
    was a recorded matrix PASS earned that way.
    """
    offenders = []
    for path in sorted(PROJECT_ROOT.glob(TASK_CONFIG_GLOB)):
        if LEGACY_DIR in path.parts:
            continue
        try:
            cfg = yaml.safe_load(path.read_text())
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        instruction, field = cfg.get("instruction"), cfg.get("instruction_obj_to_replace")
        if not (isinstance(instruction, str) and isinstance(field, str) and field):
            continue
        if field not in instruction:
            offenders.append(f"{path.relative_to(PROJECT_ROOT).as_posix()}: {field!r} not in {instruction!r}")
    assert not offenders, (
        "instruction_obj_to_replace is not a substring of its own instruction, so SB-NOUN and "
        "VSB-NOBJ would silently fail to substitute and still report PASS:\n  "
        + "\n  ".join(offenders)
    )
