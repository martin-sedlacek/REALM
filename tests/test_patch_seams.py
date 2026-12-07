"""A test that patches ``m.name`` reaches only the code that looks ``name`` up on ``m``. A module that binds it with
``from m import name`` at module scope keeps the original, so a hoisted import silently disconnects the patch
(tests/test_sim_snapshots.py patched ``arrays.N`` after ``bimanual/solids.py`` hoisted ``from realm.sim.arrays import N``).

For every ``monkeypatch.setattr`` / ``mock.patch`` / ``patch.object`` in tests/ and tests/fakes, this lists the modules
of realm/, tooling/ and scripts/ that bind the patched name from the patched module at module scope (re-exports
followed). Each must be in ``NOT_EXERCISED`` with the reason the test does not run through it; otherwise patch the
consumer's binding (``monkeypatch.setattr(consumer, "name", ...)``) and assert the call. AST only, no import of the
code. Host only."""
from __future__ import annotations

import ast
import importlib.util
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = sorted((ROOT / "tests").glob("*.py")) + sorted((ROOT / "tests/fakes").glob("*.py"))
#: Packages whose module-scope bindings a patch can miss (tests import tooling and scripts too).
CONSUMERS = ("realm", "tooling", "scripts")

_LAUNCHING_TOOLS = ("tooling.physics.env_smoke",)
#: (test file, patched "module.name") -> {module binding it at module scope: why the test never reads that binding}.
NOT_EXERCISED = {
    ("tests/test_shared_robot_backend.py", "realm.sim.shared_physics.fluid_vessel"): {
        "realm.sim.shared_scene": "the test calls physics.uses_liquid, which reads physics.fluid_vessel"},
    ("tests/test_camera_resolution.py", "realm.sim.launcher.active_backend"): {
        "realm.sim.shared_scene": "evaluate() is stubbed before a scene is built; both drivers import it in-function"},
    ("tests/test_evaluation_cli.py", "realm.sim.launcher.active_backend"): {
        "realm.sim.shared_scene": "the shared driver refuses (no ffmpeg) or stops at load_spec before any scene"},
    ("tests/test_driver_replay.py", "realm.sim.launcher.active_backend"): {
        "realm.sim.shared_scene": "the scripted TaskEnv replaces the scene; the driver imports it in-function"},
    **{(test, f"realm.sim.launcher.{name}"): {
        module: f"the CLI reads launcher.{name}; the tooling scripts are not run"
        for module in _LAUNCHING_TOOLS}
       for test in ("tests/test_evaluation_cli.py", "tests/test_yam.py")
       for name in ("start", "done")},
    ("tests/test_inference_contracts.py", "urllib.request.urlopen"): {
        "tooling.catalog.import_simready_semantics": "the policy clients read urllib.request.urlopen; the importer is not run"},
    ("tests/test_planning_layer.py", "realm.assets.catalog.DEFAULT_CATALOG_PATH"): {
        "realm.assets.usd_inspect": "planner.default_catalog reads catalog_module.DEFAULT_CATALOG_PATH"},
    ("tests/test_suite_protocol.py", "realm.version.source_sha256"): {
        module: "run_suite.suite_revision imports it in-function" for module in (
            "realm.shared_eval", "realm.eval", "realm.realm_logging")},
}


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@lru_cache(maxsize=None)
def is_module(name: str) -> bool:
    base = ROOT.joinpath(*name.split("."))
    if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
        return True
    if name.split(".")[0] in ("realm", "tests"):
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _source(path: Path, node: ast.ImportFrom) -> str:
    if not node.level:
        return node.module or ""
    package = _module_name(path).split(".")
    package = package[: len(package) - (path.name != "__init__.py") - (node.level - 1)]
    return ".".join(package + ([node.module] if node.module else []))


@lru_cache(maxsize=None)
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), str(path))


@lru_cache(maxsize=None)
def module_scope_binders() -> dict:
    "(module, name) -> {(consumer module, its local name)} for every module-scope ``from module import name`` in realm/."
    binders = defaultdict(set)
    for path in sorted(p for top in CONSUMERS for p in (ROOT / top).rglob("*.py")):
        for node in _tree(path).body:
            for stmt in [node, *(ast.walk(node) if isinstance(node, (ast.If, ast.Try)) else ())]:
                if isinstance(stmt, ast.ImportFrom):
                    source = _source(path, stmt)
                    for alias in stmt.names:
                        if alias.name != "*" and not is_module(f"{source}.{alias.name}"):
                            binders[(source, alias.name)].add((_module_name(path), alias.asname or alias.name))
    return binders


def stale_bindings(module: str, name: str) -> set:
    "realm modules that hold their own module-scope binding of ``module.name``, through any chain of re-exports."
    binders, seen, todo = module_scope_binders(), set(), [(module, name)]
    while todo:
        for held in binders.get(todo.pop(), ()):
            if held not in seen:
                seen.add(held)
                todo.append(held)
    return {consumer for consumer, _ in seen}


#: tests/_registered.py's handle on the shared engine's driver module: ``x = shared_driver()`` binds that module.
REGISTERED_DRIVER = ("tests._registered", "shared_driver")


@lru_cache(maxsize=1)
def _shared_driver_module():
    "The module name ``tests._registered.shared_driver()`` returns (``realm.shared_eval``); None without it."
    from realm.robots import registry

    return registry.shared_driver().__name__ if registry.has_shared_engine() else None


def _aliases(path: Path, nodes) -> dict:
    "Local name -> module, for the imports among ``nodes`` (and the shared driver bound through tests/_registered.py)."
    out, handles = {}, set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and _source(path, node) == REGISTERED_DRIVER[0]:
            handles.update(alias.asname or alias.name for alias in node.names if alias.name == REGISTERED_DRIVER[1])
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", None) in handles
                and _shared_driver_module()):
            out[node.targets[0].id] = _shared_driver_module()
        if isinstance(node, ast.Import):
            for alias in node.names:
                out[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            source = _source(path, node)
            for alias in node.names:
                if is_module(f"{source}.{alias.name}"):
                    out[alias.asname or alias.name] = f"{source}.{alias.name}"
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            call = node.value
            if isinstance(call, ast.Call) and getattr(call.func, "attr", getattr(call.func, "id", None)) in (
                    "import_module", "importorskip") and call.args and isinstance(call.args[0], ast.Constant):
                out[node.targets[0].id] = call.args[0].value
    return out


def _module_of(expr, aliases):
    "The module ``expr`` names (``alias`` or ``alias.sub``), or None."
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id)
    if isinstance(expr, ast.Attribute):
        base = _module_of(expr.value, aliases)
        if base and is_module(f"{base}.{expr.attr}"):
            return f"{base}.{expr.attr}"
    return None


def _loop_names(tree, call, expr):
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    for loop in ast.walk(tree):
        if (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and isinstance(expr, ast.Name)
                and loop.target.id == expr.id and loop.lineno <= call.lineno <= loop.end_lineno
                and isinstance(loop.iter, (ast.Tuple, ast.List))
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in loop.iter.elts)):
            return [e.value for e in loop.iter.elts]
    return []


def _dotted(text: str):
    parts = text.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        if is_module(".".join(parts[:cut])) and cut == len(parts) - 1:
            return ".".join(parts[:cut]), parts[-1]
    return None


def patched_names(path: Path, tree=None):
    "(line, module, name) for every patch of a module attribute in a test file (``tree``: its parsed source)."
    tree = tree or _tree(path)
    module_aliases = _aliases(path, tree.body)
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.args):
            continue
        method, owner = call.func.attr, getattr(call.func.value, "id", getattr(call.func.value, "attr", None))
        first = call.args[0]
        if method in ("setattr", "patch") or (method == "object" and owner == "patch"):
            if isinstance(first, ast.Constant) and isinstance(first.value, str) and (
                    method == "patch" or len(call.args) == 2):
                found = _dotted(first.value)
                if found:
                    yield (call.lineno, *found)
                continue
            if method == "patch" or len(call.args) < 2:
                continue
            aliases = dict(module_aliases)
            for function in functions:
                if function.lineno <= call.lineno <= function.end_lineno:
                    aliases.update(_aliases(path, ast.walk(function)))
            module = _module_of(first, aliases)
            if module:
                for name in _loop_names(tree, call, call.args[1]):
                    yield call.lineno, module, name


def disconnected():
    "Every (test file:line, module.name, consumer) not in NOT_EXERCISED, and every allowance no patch uses."
    found, used = [], set()
    for path in TESTS:
        test = str(path.relative_to(ROOT))
        for line, module, name in patched_names(path):
            key = (test, f"{module}.{name}")
            for consumer in sorted(stale_bindings(module, name) - {module}):
                if consumer in NOT_EXERCISED.get(key, {}):
                    used.add((key, consumer))
                else:
                    found.append(f"{test}:{line} patches {module}.{name}; {consumer} binds it at module scope")
    unused = [f"{key} {consumer}" for key, consumers in NOT_EXERCISED.items() for consumer in consumers
              if (key, consumer) not in used]
    return found, unused


def test_no_patch_misses_a_module_scope_binding():
    found, unused = disconnected()
    assert not found, "patch the consumer's binding, or add it to NOT_EXERCISED with why:\n" + "\n".join(found)
    assert not unused, "NOT_EXERCISED entries no patch needs any more:\n" + "\n".join(unused)


def test_the_check_sees_the_solids_case():
    "The Wave 2 break: a test patching arrays.N while bimanual/solids.py binds N at module scope."
    source = 'from realm.sim import arrays\ndef test_counts(monkeypatch):\n    monkeypatch.setattr(arrays, "N", f)\n'
    assert list(patched_names(ROOT / "tests/test_example.py", ast.parse(source))) == [(3, "realm.sim.arrays", "N")]
    assert "realm.sim.solids" in stale_bindings("realm.sim.arrays", "N")
