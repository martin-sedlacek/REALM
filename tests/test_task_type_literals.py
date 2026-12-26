"""Every string REALM compares a `task_type` against must be a `task_type` some config declares.

WHY THIS EXISTS
---------------
The task configs under `realm/config/tasks/` are the only producers of `task_type` (the planner reads nothing
else). A comparison against anything else is silently constant False -- Python does not warn, the branch simply
never runs, and nothing downstream can tell "this condition is never true" apart from "this condition happens not
to hold right now". (`"open_close_drawer"` was once compared against at two live sites -- the multi-view drawer
camera and the touch-only drawer REACH -- and no config had ever produced it.) Comparing a non-string attribute
such as the stage rubric `task_progression` against strings is the second, related failure; both are checked.

A comparison may name the literal directly or through a module-level constant (`DRAWER_TASK_TYPES`,
`MOVE_CLOSE_TO_BOX_TASK_TYPES`, ...): constants built from tuple/list/set literals, `frozenset(...)`/`tuple(...)`
of them, other such constants and `+`/`|` of those are resolved to their strings, wherever in the scanned trees
they are defined.

LADDER_ONLY names the task types the stage ladder (`task_progressions.yaml`) scores but no shipped config
declares: their branches are constant False in this tree by design, and each entry carries why it stays.

STATIC: no container, no simulator, no GPU.

WHAT IT DOES NOT SEE. Only `==`, `!=`, `in` and `not in` against a string constant, a list/tuple/set of them or
a resolvable constant, with the name reached as `x.task_type`, `task_type`, `d["task_type"]` or
`getattr(o, "task_type", ...)`. `.startswith(...)`, a match statement or a dict lookup keyed on task type is
invisible here: a clean run is evidence for the forms above, not a proof.

    python3 tests/test_task_type_literals.py
"""
import ast
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent.parent.absolute()
TASK_CFG_GLOB = "realm/config/tasks/**/*.yaml"
PROGRESSIONS = PROJECT_ROOT / "realm/config/tasks/task_progressions.yaml"
# Scanned trees. tests/ is excluded on purpose: a test is allowed to name a task type that no
# config declares, in order to assert what happens to it.
SCAN_ROOTS = ("realm", "examples", "tooling")

# Attribute/subscript names that hold a task type at runtime.
TASK_TYPE_NAMES = {"task_type", "original_task_type", "new_task_type"}
# Attributes that are NOT task types but have been compared against task-type strings anyway.
# self.task_progression is the rubric OrderedDict; see the module docstring.
NEVER_A_STRING = {"task_progression"}
#: task type -> why comparisons against it stay although no shipped config declares it.
LADDER_ONLY = {
    "pour": "a task_progressions.yaml ladder row the DROID scorer keeps (scoring.DROID_TASK_TYPES); no DROID10 "
            "twin pours",
    "turn_faucet": "a task_progressions.yaml ladder row the DROID scorer keeps (EITHER_WAY_JOINT_TASK_TYPES, "
                   "ladder._touch_and_moved_joint); no DROID10 twin turns a faucet",
}


def _declared_task_types():

    declared = {}
    for path in sorted(PROJECT_ROOT.glob(TASK_CFG_GLOB)):
        try:
            cfg = yaml.safe_load(path.read_text())
        except Exception:
            continue
        if isinstance(cfg, dict) and isinstance(cfg.get("task_type"), str):
            declared.setdefault(cfg["task_type"], []).append(
                str(path.relative_to(PROJECT_ROOT)))
    return declared


def _target_name(node):

    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return node.slice.value if isinstance(node.slice.value, str) else None
    # getattr(env, "task_type", None) == "..."
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "getattr" and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)):
        return node.args[1].value
    return None


def _strings(node, constants):
    """The strings ``node`` evaluates to, or None when it is not a resolvable string collection."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        out = []
        for e in node.elts:
            got = _strings(e, constants)
            if got is None:
                return None
            out += got
        return out
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
            "frozenset", "tuple", "set") and len(node.args) == 1 and not node.keywords:
        return _strings(node.args[0], constants)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.BitOr)):
        left, right = _strings(node.left, constants), _strings(node.right, constants)
        return None if left is None or right is None else left + right
    names = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None)
    if names is not None and names.isupper():
        return constants.get(names)
    return None


def _module_constants(files):
    """UPPER_CASE module-level name -> its strings, for every resolvable definition in ``files``."""
    raw = {}
    for path in files:
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in tree.body:
            value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
                node, ast.AnnAssign) else []
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper() and value is not None:
                    raw.setdefault(t.id, []).append(value)
    constants = {}
    for _ in range(len(raw) + 1):   # fixed point: constants built from constants
        before = dict(constants)
        for name, values in raw.items():
            got = [_strings(v, constants) for v in values]
            if all(g is not None for g in got):
                constants[name] = sorted({s for g in got for s in g})
        if constants == before:
            break
    return constants


def _comparisons(path, constants):

    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return []

    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        if not all(isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in node.ops):
            continue
        # Either side may hold the name; the other side holds the literals.
        for lhs, rhs in ((node.left, node.comparators[0]),
                         (node.comparators[0], node.left)):
            name = _target_name(lhs)
            literals = _strings(rhs, constants)
            if name and literals:
                found.append((node.lineno, name, literals))
                break
    return found


def main():
    declared = _declared_task_types()
    known = set(declared)
    ladder = set(yaml.safe_load(PROGRESSIONS.read_text()))

    files = sorted(p for root in SCAN_ROOTS
                   for p in (PROJECT_ROOT / root).rglob("*.py"))
    constants = _module_constants(files)

    print(f"{len(declared)} distinct task_type values declared by "
          f"{sum(len(v) for v in declared.values())} task configs:")
    for value in sorted(declared):
        print(f"  {value:<14} {len(declared[value])} config(s)")
    print(f"scanned {len(files)} python files under {', '.join(SCAN_ROOTS)}/ "
          f"({len(constants)} resolvable module-level string constants)\n")

    failures = []
    unknown_hits, confusion_hits, ladder_hits = [], [], []

    for path in files:
        rel = path.relative_to(PROJECT_ROOT)
        for lineno, name, literals in _comparisons(path, constants):
            if name in NEVER_A_STRING:
                confusion_hits.append((rel, lineno, name, literals))
                failures.append(
                    f"[2] {rel}:{lineno} compares self.{name} against string literal(s) "
                    f"{literals}. {name} is not a string -- the comparison is constant False "
                    f"regardless of which strings are on the right.")
                continue
            if name not in TASK_TYPE_NAMES:
                continue
            ladder_hits += [(str(rel), lineno, s) for s in literals if s in LADDER_ONLY]
            bad = [s for s in literals if s not in known and s not in LADDER_ONLY]
            if bad:
                unknown_hits.append((rel, lineno, bad))
                failures.append(
                    f"[1] {rel}:{lineno} compares {name} against {bad}, which no task config "
                    f"declares, so the branch is constant False. Declared: {sorted(known)}")

    for value in sorted(LADDER_ONLY):
        if value in known:
            failures.append(f"[3] LADDER_ONLY entry {value!r} is now declared by {declared[value]}: drop it")
        elif value not in ladder:
            failures.append(f"[3] LADDER_ONLY entry {value!r} is no task_progressions.yaml row any more: drop it")

    print(f"[1] task_type compared against a value no config declares: "
          f"{[(str(r), n, b) for r, n, b in unknown_hits] if unknown_hits else 'none'}")
    print(f"[2] non-string attributes compared against string literals: "
          f"{[(str(r), n, a) for r, n, a, _ in confusion_hits] if confusion_hits else 'none'}")
    print(f"[3] comparisons against LADDER_ONLY types (constant False here by design): {ladder_hits or 'none'}")

    print("\n" + "=" * 78)
    if failures:
        print(f"FAILED -- {len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
    else:
        print(f"PASSED -- every task_type literal in {', '.join(SCAN_ROOTS)}/ is a declared task_type")
    print("=" * 78)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
