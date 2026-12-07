"""Quality ratchet over ``realm/``: per-file counts of the design-rule breaches (wiki/Code-Quality-Plan.md).

Counted per file, by an AST pass (no import of the code):

* ``deferred_imports``: import statements inside a function that rule 2 does not allow.
  ``deferred_imports_allowed`` (reported, not gated): the ones it does: an optional transport
  (``OPTIONAL_TRANSPORTS``), a launcher importing the simulator or ``realm.sim`` (Kit boot order),
  the drivers' post-launch import of their shell stack (``DRIVER_STACKS``), and the imports named in
  ``DEFERRED`` with the reason each must stay in its function.
* ``simulator_imports``: imports of a simulator package, at any depth, in a file not in ``SHELLS``.
* ``environ``: ``os.environ`` / ``os.getenv`` references outside ``realm/config/``, the launchers and
  ``robots/ik_worker.py``.
* ``long_functions``: functions of ``LONG_FUNCTION`` lines or more (``def`` line to last line).
* ``many_parameters``: functions with more than ``MANY_PARAMETERS`` parameters, not counting a method's
  ``self`` / ``cls`` or ``*args`` / ``**kwargs``.
* ``engine_conditionals`` (NOTE 63's common rule, wiki/Code-Quality-Plan-2.md): tests of ``if`` / ``elif``
  statements, ``a if c else b`` expressions and ``match`` statements that select an engine family, a preset, a
  physics or renderer backend, or the DROID / shared engine. A test counts once when any part of it is

  - a comparison of an ``ENGINE_IDENTIFIERS`` name (a variable, attribute or call, by its last name:
    ``preset.physics_family``, ``backend.family``, ``engine``) with a string literal in ``ENGINE_VALUES``, or a
    tuple / list / set literal holding one (``engine == "newton"``, ``physics in ("physx", "ovphysx")``);
  - ``... in ROBOTS`` / ``... not in ROBOTS`` (the robot picks the DROID or the shared engine);
  - the truth value of a variable, attribute or call whose last name has an ``ENGINE_TOKENS`` word between
    underscores (``newton``, ``is_newton``, ``knobs.newton_finger_mimic``, ``needs_kit(...)``, ``droid``);
  - for ``match``: an ``ENGINE_IDENTIFIERS`` subject with an ``ENGINE_VALUES`` case.

  - in a file of ``LOOP_CONFIGS`` (the one wave loop), any test that reads a field of its config
    (``config.query_inactive``): a ``WaveConfig`` flag is how an engine difference enters the shared loop
    (``read_before_step`` until d3), whatever its name.

  Comprehension filters and ``while`` tests are not counted; a robot family that is not an engine name
  (``robot.family == "g1"``) does not count.

The test fails when a gated count rises above its baseline; lower counts pass. The baselines are
``tests/golden/quality_baseline.json`` and, for ``engine_conditionals``, ``ENGINE_BASELINE``.
Only the integrator rewrites them, after each wave:

    uv run python tests/test_quality_ratchet.py            # totals and per-file table
    uv run python tests/test_quality_ratchet.py --write    # rewrite the baseline (integrator only)
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT_ROOT / "tests/golden/quality_baseline.json"
#: ``engine_conditionals`` per file, baselined 2026-11-17 on main e329e0f. Kept outside tests/golden so the commit
#: that added the count changed no golden; the integrator may fold it into BASELINE at the next rewrite.
ENGINE_BASELINE = PROJECT_ROOT / "tests/engine_conditionals_baseline.json"

LONG_FUNCTION = 80
MANY_PARAMETERS = 8

SIMULATOR_PACKAGES = frozenset({"isaaclab", "isaacsim", "omni", "carb", "pxr", "torch", "warp", "newton",
                                "mujoco_warp"})
OPTIONAL_TRANSPORTS = frozenset({"openpi_client", "realm_policy_clients", "casadi", "mujoco", "moviepy"})
LAUNCHERS = frozenset({"realm/sim/launcher.py"})
#: (file, function) -> modules it may import after launch; ``None``: any module.
DRIVER_STACKS = {
    ("realm/eval.py", "_import_stack"): None,
    ("realm/shared_eval.py", "run"): frozenset({"realm.environments.env"}),
}
#: Imports that stay inside their function, (file, outermost function, imported module) -> why. "pre-launch":
#: the module is imported before ``AppLauncher`` starts, so a module-scope simulator import there would load the
#: simulator earlier than the launcher allows; the chain names how it is reached, module by module (each link a
#: module-scope import), never by line number.
_PRE_LAUNCH = "pre-launch: imported before AppLauncher at module scope along "
_LAUNCHER_PRESETS = _PRE_LAUNCH + "realm.sim.launcher -> realm.sim.presets"
_LAUNCHER_NEWTON_CFG = _LAUNCHER_PRESETS + " -> realm.sim.newton_cfg"
_LAUNCHER_RENDER_CFG = _LAUNCHER_PRESETS + " -> realm.sim.render_cfg"
_COLLIDERS_HOST = ("host core: realm/sim/colliders/__init__.py imports author, and the package's cores (geometry, ladder, "
                   "mass_properties, newton_coacd) are imported on the host through it (tests/test_collider_ladder.py, "
                   "test_sim_settings.py, test_sim_mass.py, test_shared_robots.py; tooling/placement/top_profiles.py)")
_MASS_CYCLE = "import cycle: realm.sim.mass imports realm.sim.colliders.author at module scope"
_ENGINE = "engine-specific: the module runs on both engines; only the {} path imports this package"
DEFERRED = {
    **{("realm/sim/presets.py", function, module): _LAUNCHER_PRESETS for function, module in (
        ("physx_cfg", "isaaclab_physx.physics"), ("build_physics_cfg", "isaaclab_newton.physics"),
        ("build_physics_cfg", "isaaclab_ov.physics"), ("build_physics_cfg", "isaaclab.physics"),
        ("build_simulation_cfg", "isaaclab.sim"))},
    **{("realm/sim/newton_cfg.py", function, module): _LAUNCHER_NEWTON_CFG for function, module in (
        ("_deterministic_mjwarp_cfg_class", "isaaclab.utils"),
        ("_deterministic_mjwarp_cfg_class", "isaaclab_newton.physics"), ("newton_mjwarp_cfg", "isaaclab_newton.physics"))},
    ("realm/sim/newton_access.py", "manager", "isaaclab_newton.physics"):
        _LAUNCHER_NEWTON_CFG + " -> realm.sim.newton_access",
    **{("realm/sim/newton_pad_friction.py", function, module): _LAUNCHER_NEWTON_CFG + " -> realm.sim.newton_pad_friction"
       for function, module in (("install_newton_pad_friction", "newton.solvers"),)},
    **{("realm/sim/render_cfg.py", function, module): _LAUNCHER_RENDER_CFG for function, module in (
        ("install_ovrtx_product_settings", "isaaclab_ov.renderers"), ("build_renderer_cfg", "isaaclab_ov.renderers"),
        ("build_renderer_cfg", "isaaclab_newton.renderers"), ("build_renderer_cfg", "isaaclab_physx.renderers"),
        ("build_renderer_cfg", "isaaclab_physx.renderers.isaac_rtx_renderer_cfg"),
        ("render_preset", "isaaclab_physx.renderers"))},
    ("realm/sim/relight.py", "write_ovrtx", "ovrtx"):
        "OVRTX only: the ovrtx package exists under the OVRTX renderer alone (Kit RTX runs have none)",
    ("realm/sim/lights.py", "apply_ambient_light", "carb"):
        "Kit only: carb exists under Kit RTX alone (kitless OVRTX runs have none); also "
        + _LAUNCHER_RENDER_CFG + " -> realm.sim.lights",
    **{("realm/sim/arrays.py", function, "torch"):
       _PRE_LAUNCH + "realm.eval -> realm.sim.background_plan -> realm.sim.arrays"
       for function in ("snapshot_tensors", "slew_step")},
    ("realm/sim/render_schedule.py", "refresh_cameras", "isaaclab.sensors"):
        _PRE_LAUNCH + "realm.eval -> realm.sim.render_schedule (and realm.wave -> realm.sim.render_schedule)",
    **{("realm/sim/colliders/author.py", function, "pxr"): _COLLIDERS_HOST for function in (
        "mesh_world_geometry", "local_geometry", "rigid_body_of", "is_movable", "mesh_colliders",
        "precise_manipulated_colliders", "newton_full_hulls", "asset_geometry_hash", "auto_colliders", "_articulated")},
    **{("realm/sim/colliders/author.py", function, "realm.sim.mass"): _MASS_CYCLE
       for function in ("auto_colliders", "apply_collider_rules")},
    ("realm/sim/colliders/__init__.py", "__getattr__", "realm.sim"):
        _MASS_CYCLE + "; the package resolves the mass rule's names lazily (tooling/physics/collider_audit.py)",
    ("realm/sim/colliders/newton_coacd.py", "child_run", "realm.sim.colliders.coacd_run"):
        "engine-specific: coacd (Newton's decomposition) is in the simulator image only; newton_coacd is a host core "
        "(tests/test_collider_ladder.py)",
    ("realm/sim/spawn_normalize.py", "newton_decomposition_filter", "realm.sim.newton_coacd_import"):
        "engine-specific: the Newton importer patch imports newton; PhysX processes never load it",
    **{("realm/sim/scene_builder.py", function, module): _ENGINE.format(family)
       for function, module, family in (("snapshot_built_state", "isaaclab_physx.physics", "PhysX"),
                                        ("restore_built_state", "isaaclab_newton.physics", "Newton"),
                                        ("restore_built_state", "isaaclab_physx.physics", "PhysX"))},
    ("realm/sim/articulation_usd.py", "author_jaw_mimic", "pxr"):
        "Kit only: PhysxSchema imports under Kit alone; kitless Newton authors the attribute names instead",
}
ENVIRON_ALLOWED = ("realm/config/", "realm/sim/launcher.py",
                   "realm/robots/ik_worker.py")

#: Files that import a simulator package at module scope (rule 1).
SHELLS = frozenset({
    "realm/environments/env.py",
    "realm/sim/articulation.py",
    "realm/sim/articulation_usd.py",
    "realm/sim/background_usd.py",
    "realm/sim/backgrounds.py",
    "realm/sim/assets.py",
    "realm/sim/link_contacts.py",
    "realm/sim/fluid.py",
    "realm/sim/object_poses.py",
    "realm/sim/relight.py",
    "realm/sim/shared_physics.py",
    "realm/sim/shared_scene.py",
    "realm/sim/solids.py",
    "realm/sim/shared_twins.py",
    "realm/sim/cameras.py",
    "realm/sim/contacts.py",
    "realm/sim/droid_support.py",
    "realm/sim/g1_dynamics.py",
    "realm/sim/handheld_cfg.py",
    "realm/sim/handheld_usd.py",
    "realm/sim/launcher.py",
    "realm/sim/mass.py",
    "realm/sim/materials.py",
    "realm/sim/newton_coacd_import.py",
    "realm/sim/newton_compat.py",
    "realm/sim/steel_gravity.py",
    "realm/sim/steel_manager.py",
    "realm/sim/newton_depth_cap.py",
    "realm/sim/newton_monitor.py",
    "realm/sim/newton_velocity_limit.py",
    "realm/sim/newton_world_shapes.py",
    "realm/sim/newton_worlds.py",
    "realm/sim/object_usd.py",
    "realm/sim/objects.py",
    "realm/sim/physx_worlds.py",
    "realm/sim/scene_builder.py",
    "realm/sim/spawn_normalize.py",
    "realm/sim/wrapper_usd.py",
})

#: Files moved since the baseline was written: path today -> the path the baseline counts it under (a tuple: the
#: file also took in code counted under the others). The integrator empties this when it rewrites the baseline.
MOVED = {
    "realm/environments/env.py": ("realm/environments/env.py", "realm/sim/bimanual/env.py"),
    "realm/environments/capabilities.py": "realm/environments/bimanual/capabilities.py",
    "realm/environments/plan_coverage.py": "realm/environments/bimanual/coverage.py",
    "realm/environments/twin_transfer.py": "realm/environments/bimanual/twins.py",
    "realm/inference/airoa0_client.py": "realm/inference/bimanual/airoa0_client.py",
    "realm/paths.py": ("realm/paths.py", "realm/assets/bimanual_paths.py"),
    "realm/robots/arm_ik.py": "realm/expert/ik.py",
    "realm/sim/contact_topology.py": "realm/sim/bimanual/contacts.py",
    "realm/sim/fluid.py": "realm/sim/bimanual/fluid.py",
    "realm/sim/render_cfg.py": ("realm/sim/render_cfg.py", "realm/sim/bimanual/config.py"),
}

#: Last names that hold an engine family, a preset, a physics or renderer backend, or the driver engine.
ENGINE_IDENTIFIERS = frozenset({"engine", "family", "physics_family", "sim_preset", "preset", "physics", "renderer",
                                "backend"})
#: The values those hold (realm.sim.presets PRESETS, PHYSICS_BACKENDS, RENDERERS, FAMILY_TIMING; the two drivers).
ENGINE_VALUES = frozenset({"newton", "physx", "smoke", "newton_mjwarp", "newton_steel", "newton_vbd", "isaacsim_physx", "ovphysx",
                           "ovrtx", "isaacsim_rtx", "newton_warp", "droid", "shared"})
#: Words that make a flag's name engine-specific.
ENGINE_TOKENS = frozenset({"newton", "physx", "ovphysx", "mjwarp", "steel", "kit", "kitless", "ovrtx", "droid"})

#: Shared loops whose config flags count as engine conditionals: file -> the name its config is read under.
LOOP_CONFIGS = {"realm/wave.py": "config"}

GATED = ("deferred_imports", "simulator_imports", "environ", "long_functions", "many_parameters")
#: Gated against ENGINE_BASELINE, by today's path (it postdates every MOVED entry).
ENGINE_GATED = "engine_conditionals"
REPORTED = GATED + (ENGINE_GATED, "deferred_imports_allowed")


def _top(module: str) -> str:
    return module.split(".")[0]


def _is_simulator(module: str) -> bool:
    top = _top(module)
    return top in SIMULATOR_PACKAGES or top.startswith("isaaclab_")


def _imported_modules(node) -> list:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.level:
        return ["." * node.level + (node.module or "")]
    return [node.module or ""]


def _type_checking(node) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _last_name(node):
    "The last name of a variable, an attribute chain or a call of one; None for anything else."
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _engine_literal(node) -> bool:
    "A string literal in ENGINE_VALUES, or a tuple / list / set literal holding one."
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(map(_engine_literal, node.elts))
    return isinstance(node, ast.Constant) and node.value in ENGINE_VALUES


def _engine_flag(node) -> bool:
    name = _last_name(node)
    return name is not None and not ENGINE_TOKENS.isdisjoint(name.lower().split("_"))


def _engine_compare(node) -> bool:
    operands = [node.left] + node.comparators
    if any(_last_name(o) in ENGINE_IDENTIFIERS for o in operands) and any(map(_engine_literal, operands)):
        return True
    return any(isinstance(op, (ast.In, ast.NotIn)) and _last_name(c) == "ROBOTS"
               for op, c in zip(node.ops, node.comparators))


def _engine_test(test) -> bool:
    "Whether the condition ``test`` selects an engine path (module docstring, ``engine_conditionals``)."
    truth_tested = [test]          # operands whose truth value the condition takes
    for node in ast.walk(test):
        if isinstance(node, ast.BoolOp):
            truth_tested.extend(node.values)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            truth_tested.append(node.operand)
        elif isinstance(node, ast.Compare) and _engine_compare(node):
            return True
    return any(map(_engine_flag, truth_tested))


def _config_test(test, config) -> bool:
    "Whether ``test`` reads a field of the loop's config variable ``config`` (``LOOP_CONFIGS``)."
    return config is not None and any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                                      and n.value.id == config for n in ast.walk(test))


def _engine_match(node) -> bool:
    if _last_name(node.subject) not in ENGINE_IDENTIFIERS:
        return False
    return any(_engine_literal(n.value) for case in node.cases for n in ast.walk(case.pattern)
               if isinstance(n, ast.MatchValue))


def _deferred_allowed(path: str, function: str, modules: list) -> bool:
    if all(_top(m) in OPTIONAL_TRANSPORTS for m in modules):
        return True
    if path in LAUNCHERS and all(_is_simulator(m) or m.startswith("realm.sim") for m in modules):
        return True
    if all((path, function, m) in DEFERRED for m in modules):
        return True
    key = (path, function)
    if key in DRIVER_STACKS:
        allowed = DRIVER_STACKS[key]
        return allowed is None or all(m in allowed for m in modules)
    return False


def _parameters(node, is_method: bool) -> int:
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if is_method and names and names[0] in ("self", "cls"):
        names = names[1:]
    return len(names) + len(args.kwonlyargs)


class _Counter(ast.NodeVisitor):
    def __init__(self, path: str):
        self.path = path
        self.counts = dict.fromkeys(REPORTED, 0)
        self.functions = []
        self.in_class = [False]

    def _function(self, node):
        lines = node.end_lineno - node.lineno + 1
        if lines >= LONG_FUNCTION:
            self.counts["long_functions"] += 1
        if _parameters(node, self.in_class[-1]) > MANY_PARAMETERS:
            self.counts["many_parameters"] += 1
        self.functions.append(node.name)
        self.in_class.append(False)
        self.generic_visit(node)
        self.in_class.pop()
        self.functions.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_ClassDef(self, node):
        self.in_class.append(True)
        self.generic_visit(node)
        self.in_class.pop()

    def visit_If(self, node):
        if _type_checking(node):
            for child in node.orelse:
                self.visit(child)
            return
        self.counts["engine_conditionals"] += self._conditional(node.test)
        self.generic_visit(node)

    def visit_IfExp(self, node):
        self.counts["engine_conditionals"] += self._conditional(node.test)
        self.generic_visit(node)

    def _conditional(self, test) -> bool:
        return _engine_test(test) or _config_test(test, LOOP_CONFIGS.get(self.path))

    def visit_Match(self, node):
        self.counts["engine_conditionals"] += _engine_match(node)
        self.generic_visit(node)

    def _import(self, node):
        modules = _imported_modules(node)
        if self.path not in SHELLS and any(_is_simulator(m) for m in modules):
            self.counts["simulator_imports"] += 1
        if self.functions:
            outer = self.functions[0]
            key = "deferred_imports_allowed" if _deferred_allowed(self.path, outer, modules) else "deferred_imports"
            self.counts[key] += 1

    visit_Import = visit_ImportFrom = _import

    def visit_Attribute(self, node):
        if (not self.path.startswith(ENVIRON_ALLOWED) and isinstance(node.value, ast.Name)
                and node.value.id == "os" and node.attr in ("environ", "getenv")):
            self.counts["environ"] += 1
        self.generic_visit(node)


def measure(root: Path = PROJECT_ROOT) -> dict:
    """{relative path: {measure: count}} for every ``realm/**/*.py``, non-zero counts only."""
    result = {}
    for file in sorted((root / "realm").rglob("*.py")):
        path = file.relative_to(root).as_posix()
        counter = _Counter(path)
        counter.visit(ast.parse(file.read_text(), filename=path))
        counts = {key: value for key, value in counter.counts.items() if value}
        if counts:
            result[path] = counts
    return result


def module_scope_simulator_files(root: Path = PROJECT_ROOT) -> set:
    found = set()
    for file in (root / "realm").rglob("*.py"):
        tree = ast.parse(file.read_text())
        nodes = list(tree.body)
        while nodes:
            node = nodes.pop()
            if isinstance(node, ast.If) and _type_checking(node):
                nodes.extend(node.orelse)
            elif isinstance(node, (ast.If, ast.Try)):
                nodes.extend(node.body + node.orelse + getattr(node, "finalbody", [])
                             + [n for h in getattr(node, "handlers", []) for n in h.body])
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and any(map(_is_simulator, _imported_modules(node))):
                found.add(file.relative_to(root).as_posix())
    return found


def totals(counts: dict) -> dict:
    return {key: sum(c.get(key, 0) for c in counts.values()) for key in REPORTED}


def _carried(baseline: dict, paths: tuple) -> dict:
    return {key: sum(baseline.get(path, {}).get(key, 0) for path in paths) for key in GATED}


def regressions(current: dict, baseline: dict) -> list:
    problems = []
    for path, counts in sorted(current.items()):
        sources = MOVED.get(path, path)
        allowed = _carried(baseline, (sources,) if isinstance(sources, str) else sources)
        for key in GATED:
            if counts.get(key, 0) > allowed.get(key, 0):
                problems.append(f"{path}: {key} {counts.get(key, 0)} > baseline {allowed.get(key, 0)}")
    return problems


def engine_regressions(current: dict, baseline: dict) -> list:
    "Files whose ``engine_conditionals`` rose above ``baseline`` ({path: count})."
    return [f"{path}: {ENGINE_GATED} {counts[ENGINE_GATED]} > baseline {baseline.get(path, 0)}"
            for path, counts in sorted(current.items()) if counts.get(ENGINE_GATED, 0) > baseline.get(path, 0)]


def _engine_counts(counts: dict) -> dict:
    return {path: c[ENGINE_GATED] for path, c in counts.items() if c.get(ENGINE_GATED)}


def test_no_file_exceeds_its_baseline():
    current = measure()
    problems = regressions(current, json.loads(BASELINE.read_text())["files"])
    problems += engine_regressions(current, json.loads(ENGINE_BASELINE.read_text())["files"])
    assert not problems, "quality ratchet rose (see wiki/Code-Quality-Plan.md, Design rules):\n" + "\n".join(problems)


def test_engine_conditionals_on_a_snippet(tmp_path):
    source = '''
def f(preset, backend, robot, args, knobs, physics):
    if preset.physics_family == "newton":          # identifier vs engine literal
        pass
    elif physics in ("physx", "ovphysx"):          # elif: counted on its own
        pass
    if backend.family != "physx" and robot.family == "g1":
        pass
    if args.robot in ROBOTS:                       # DROID or shared engine
        pass
    if not knobs.newton_finger_mimic:              # engine-named flag
        pass
    if needs_kit(physics) or robot.family == "g1":
        pass
    x = 1 if newton else 2
    if robot.family == "g1" or robot.name == "newton" or name.split(":")[0] in ("physx", "mjc"):
        pass                                       # not counted: no engine identifier beside the literal
    if engine not in ENGINES:                      # not counted: validation, no engine literal
        pass
    while newton:                                  # not counted: while tests are out of scope
        break
    return [p for p in args if p == "newton"]      # not counted: comprehension filter
'''
    (tmp_path / "realm").mkdir()
    (tmp_path / "realm/m.py").write_text(source)
    assert measure(tmp_path) == {"realm/m.py": dict(engine_conditionals=7)}


def test_wave_loop_config_flags_count_as_engine_conditionals(tmp_path):
    source = '''
def run_wave(env, policy, config, sinks):
    if config.read_before_step:                    # a WaveConfig flag: counted in the wave loop
        pass
    x = 1 if config.query_inactive else 2          # counted
    if sinks.renders.film:                         # not counted: not the loop's config
        pass
    while config.max_steps:                        # not counted: while tests are out of scope
        break
'''
    (tmp_path / "realm").mkdir()
    (tmp_path / "realm/wave.py").write_text(source)
    (tmp_path / "realm/other.py").write_text(source)
    assert measure(tmp_path) == {"realm/wave.py": dict(engine_conditionals=2)}


def _deferred_imports(root: Path = PROJECT_ROOT) -> set:
    "{(file, outermost function, module)} of every import inside a function under ``realm/``."
    found = set()
    for file in (root / "realm").rglob("*.py"):
        path = file.relative_to(root).as_posix()

        def visit(node, function):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit(child, function or child.name)
                elif isinstance(child, (ast.Import, ast.ImportFrom)) and function:
                    found.update((path, function, m) for m in _imported_modules(child))
                else:
                    visit(child, function)
        visit(ast.parse(file.read_text()), None)
    return found


def test_every_moved_file_exists_and_was_counted():
    baseline = json.loads(BASELINE.read_text())["files"]
    gone = {new: [old] if isinstance(old, str) else [o for o in old if o != new] for new, old in MOVED.items()}
    assert not [new for new, olds in gone.items() if not (PROJECT_ROOT / new).is_file()
                or any((PROJECT_ROOT / old).exists() or old not in baseline for old in olds)]


def test_every_allowed_deferred_import_exists():
    assert not set(DEFERRED) - _deferred_imports()


def test_shell_list_names_existing_files():
    assert not [path for path in SHELLS if not (PROJECT_ROOT / path).is_file()]


def test_every_module_scope_simulator_import_is_in_a_shell():
    assert module_scope_simulator_files() <= SHELLS


def test_counter_rules_on_a_snippet(tmp_path):
    source = '''
import os
def short(a, b, c, d, e, f, g, h, i):
    import numpy
    import mujoco
    from torch import nn
    return os.environ.get("X")
class K:
    def method(self, a, b, c, d, e, f, g, h):
        if TYPE_CHECKING:
            import torch
        return os.getenv("Y")
'''
    (tmp_path / "realm").mkdir()
    (tmp_path / "realm/m.py").write_text(source)
    assert measure(tmp_path) == {"realm/m.py": dict(deferred_imports=2, deferred_imports_allowed=1,
                                                     simulator_imports=1, environ=2, many_parameters=1)}


def _table(counts: dict) -> str:
    keys = REPORTED
    width = max(map(len, counts), default=4)
    rows = [f"{'file':<{width}}  " + "  ".join(f"{k:>24}" for k in keys)]
    for path, c in sorted(counts.items()):
        rows.append(f"{path:<{width}}  " + "  ".join(f"{c.get(k, 0):>24}" for k in keys))
    t = totals(counts)
    rows.append(f"{'TOTAL':<{width}}  " + "  ".join(f"{t[k]:>24}" for k in keys))
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="rewrite the baseline from today's code")
    parser.add_argument("paths", nargs="*", help="only these files (prefix match)")
    args = parser.parse_args()
    counts = measure()
    if args.write:
        gated = {p: {k: v for k, v in c.items() if k != ENGINE_GATED} for p, c in counts.items()}
        BASELINE.write_text(json.dumps({"files": {p: c for p, c in gated.items() if c}}, indent=1, sort_keys=True)
                            + "\n")
        ENGINE_BASELINE.write_text(json.dumps({"files": _engine_counts(counts)}, indent=1, sort_keys=True) + "\n")
        print(f"wrote {BASELINE.relative_to(PROJECT_ROOT)} and {ENGINE_BASELINE.relative_to(PROJECT_ROOT)}")
    shown = {p: c for p, c in counts.items() if not args.paths or p.startswith(tuple(args.paths))}
    print(_table(shown))
    return 0


if __name__ == "__main__":
    sys.exit(main())
