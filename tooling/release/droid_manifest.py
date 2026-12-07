"""R7.1 dependency census of the DROID cut (host): what a DROID-only tree must keep, and why each shared module stays.

    uv run python -m tooling.release.droid_manifest [--out tooling/release/droid_manifest.yaml]

Method, in three parts; nothing runs but imports of host modules and host planning:

1. **Import closure (static).** From the DROID entry points (:data:`ENTRY_POINTS`: ``python -m realm`` validate /
   audit / check-run, the evaluation CLI and examples with ``--robot DROID``, the DROID driver, the DROID policy
   adapters and their ``packages/`` clients) and the DROID tests, every ``import`` / ``from ... import`` anywhere in
   a module (module scope and function scope, both followed; a function-scope edge is ``lazy``) and every
   ``importlib.import_module("<constant>")`` is parsed with :mod:`ast` and resolved to a file under the checkout's
   import roots (:data:`ROOTS`: the repo and the three ``packages/*/src``) as ``importlib.util.find_spec`` would
   resolve it there (namespace directories included), else next to the importing file (a script's own
   ``sys.path``), else the one ``tooling/**/<name>.py`` of that name (a test's ``sys.path`` entry), without
   importing anything; a shipped module's string constant naming a ``realm`` module (:data:`BY_NAME`, e.g.
   ``scene_plan.WORLD_PATCHES``) is a lazy edge too. ``from X import Y`` keeps ``X.Y`` when that is a module, and every
   package ``__init__`` on a kept module's path is kept. Names that resolve to no file are third-party or standard
   library: listed, not kept. Imports by file path (``spec_from_file_location``) are not followed (:data:`BY_PATH`).
   Each kept module says how it is reached (``reach``): ``runtime`` (module-scope imports from an entry point),
   ``runtime-lazy`` (only through a function-scope import of an entry point's closure: kept with a branch the cut
   may drop), or ``tests`` (only a DROID test imports it).
2. **Shared modules.** The same closure from the shared engine's entry points (:data:`SHARED_ENTRY_POINTS`:
   ``realm.shared_eval``, the shared-robot profiles) and the shared-robot tests. A kept module in both is shared;
   ``why`` is the shortest import chain from a DROID entry point (from a DROID test when only a test reaches it).
   ``seams``: where a DROID module imports a shared-robot module (:data:`SHARED_MODULE_WORDS`) at runtime, with
   the shared-robot modules reached through that import: the edges R7.2 has to cut or keep.
3. **Data closure (dynamic, host).** Every checkout file opened (``sys.addaudithook``, event ``open``) while
   importing the kept ``realm`` modules (``imported``) and while resolving the DROID robot settings and planning
   every DROID cell (``planned``: ten twins x 17 settings, seeds 1234 and 2026, rollouts 0..2, ``multi_view`` on);
   while running the execution gates an entry point applies before a simulator starts on each of those plans
   (``executed``: the robot's accepted task types, ``realm/config/robot_tasks.yaml``, and the engine registry,
   ``realm/config/engines.yaml``; read at execution time, never at planning time); the path literals of the kept tests that name an existing file (``test_literals``: goldens, fixtures); what the
   plans reference (repo assets by ``${REALM_REPO}`` path, fetched assets by ``${REALM_ASSET_ROOT}`` path, SimReady
   packages); and the catalogue rows V-SC, VSB-NOBJ and SB-VRB can draw (their candidate functions on the
   catalogue). ``engines``: the shared engine's modules the robot registry imports by name
   (``realm/config/engines.yaml``), which the static closure does not follow: the DROID cut writes ``shared: null``.
   Runtime reads in the container (USD layers, textures, the robot's Nucleus USD) are not traced:
   they are the asset lists.

DROID tests: every ``tests/run_suite.py`` entry, minus the shared-robot levels (:data:`SHARED_LEVELS`) and the
entries or files named by :data:`SHARED_TEST_WORDS`; the excluded ones are listed with the reason. An entry's
pytest node ids (``file::test``) count as their file.

``not_reached``: the shipped modules (committed ``.py`` under ``realm/``, ``examples/``, ``packages/``) the closure
does not reach and that are neither the shared engine's nor named by :data:`SHARED_MODULE_WORDS`, each with why
(:data:`NOT_REACHED`). ``tests/test_droid_manifest.py`` recomputes the static half (:func:`drift`): a registered test,
a reached module or a shipped module without a decision here fails it.

``third_party``: the top-level names the kept modules import that resolve to no checkout file and are not standard
library, minus :data:`OPTIONAL_IMPORTS` (a developer tool's function-scope import, in no dependency list).
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
import functools
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
ROOTS = (ROOT, ROOT / "packages/openpi-client/src", ROOT / "packages/realm-policy-clients/src",
         ROOT / "packages/openpi-batch-server/src")
#: DROID entry points: (path, why).
ENTRY_POINTS = (
    ("realm/__main__.py", "python -m realm validate / audit / check-run"),
    ("realm/evaluation_cli.py", "python -m realm.evaluation_cli --robot DROID (evaluate)"),
    ("examples/02_evaluate.py", "the documented evaluate entry"),
    ("examples/04_vector_evaluate.py", "the documented vector evaluate entry"),
    ("realm/eval.py", "the DROID driver"),
    ("realm/inference/client.py", "DROID policy adapters: debug, openpi, DreamZero"),
    ("packages/realm-policy-clients/src/realm_policy_clients/dreamzero.py", "DreamZero's session client"),
    ("packages/openpi-client/src/openpi_client/websocket_client_policy.py", "openpi's websocket client"),
    ("packages/openpi-batch-server/src/openpi_batch_server/serve_batched.py",
     "the batched openpi server (--batched_inference)"),
    ("realm/assets/fetch.py", "python -m realm.assets.fetch (setup.sh --assets, Installation)"),
)
SHARED_ENTRY_POINTS = ("realm/shared_eval.py", "realm/robots/manipulators.py")
#: Words of a run_suite entry or its test file that make it a shared-robot test.
SHARED_TEST_WORDS = ("yam", "g1", "unitree", "shared", "bimanual", "yubi", "gripper", "abc", "lbm", "airoa",
                     "unifolm", "steel", "campaign", "twin_embodiments", "manipulator", "handheld")
SHARED_LEVELS = ("yam", "unitree", "grippers", "shared_robots")
#: Path words of a module that belongs to the shared robots (or Steel), not to DROID: where the cut has a seam.
SHARED_MODULE_WORDS = ("yam", "g1", "unitree", "shared_", "bimanual", "yubi", "steel", "abc_", "lbm", "airoa",
                       "unifolm", "campaign", "grippers", "manipulators", "joint_drive", "handheld")
#: Non-REALM packages a kept module imports only inside a function, as an optional developer-tool dependency that is
#: in no dependency list and not in the cut's requirements: {package: (the only files allowed to import it, why)}.
OPTIONAL_IMPORTS = {
    "h5py": (("tooling/robots/arm_replay/alignment.py",),
             "alignment timing reads raw DROID trajectory.h5 files by path; it exits with a message without h5py"),
}
#: Shipped modules (committed ``.py`` under :data:`SHIPPED_ROOTS`) the static closure does not reach, each with why:
#: with the closure, the shared engine's closure and :data:`SHARED_MODULE_WORDS`, every shipped module has a manifest
#: decision (:func:`drift`). A new module that none of these decides fails ``tests/test_droid_manifest.py``.
NOT_REACHED = {
    "examples/01_pi0_eval.py": "the API example: an entry point of the cut (cut_droid.ENTRY_POINTS), not of the census",
    "realm/vector_eval.py": "an API alias of realm.eval.evaluate(num_envs=N) that no entry point, example or test imports",
    **{f"packages/openpi-client/src/openpi_client/{name}.py": "vendored openpi client file no DROID module imports"
       for name in ("action_chunk_broker", "image_tools_test", "msgpack_numpy_test", "runtime/agent",
                    "runtime/agents/policy_agent", "runtime/environment", "runtime/runtime", "runtime/subscriber")},
}
#: Where shipped modules live: every committed ``.py`` under these needs a manifest decision.
SHIPPED_ROOTS = ("realm/", "examples/", "packages/")
#: A string constant naming a ``realm`` module (``realm.sim.newton_worlds``): a by-name load (:func:`by_name`).
BY_NAME = re.compile(r"^realm(?:\.[a-z_][a-z0-9_]*)+$")
#: Files a kept file loads by path, not by import (``spec_from_file_location``).
BY_PATH = ("tooling/docs/check_links.py", "packages/openpi-client/src/openpi_client/image_tools.py")
DATA_SUFFIXES = (".yaml", ".yml", ".json", ".jsonl", ".txt", ".csv", ".usd", ".usda", ".usdc", ".npz", ".npy",
                 ".toml", ".png", ".jpg", ".exr", ".hdr", ".urdf", ".xml", ".obj", ".stl")


# ------------------------------------------------------------------------------------------------
# static import closure
# ------------------------------------------------------------------------------------------------
def module_file(name: str, near: Path | None = None):
    """The file the dotted module ``name`` resolves to under :data:`ROOTS` (a package's ``__init__.py``), else next to
    ``near`` (a script's own directory), else a directory of the checkout (a namespace package), else the one
    ``tooling/**/<name>.py`` a test puts on ``sys.path``; None: third-party or standard library."""
    parts = name.split(".")
    for root in ROOTS + ((near.parent,) if near is not None else ()):
        base = root.joinpath(*parts)
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
    base = ROOT.joinpath(*parts)
    if base.is_dir() and not parts[0].startswith("."):
        return base
    found = _tooling_modules().get(parts[0], ()) if len(parts) == 1 else ()
    return found[0] if len(found) == 1 else None


@functools.lru_cache(maxsize=None)
def _tooling_modules() -> dict:
    "{name: sorted paths of ``tooling/**/<name>.py``}: one walk of ``tooling/`` per process."
    out = {}
    for path in sorted(ROOT.glob("tooling/**/*.py")):
        out.setdefault(path.stem, []).append(path)
    return out


def module_name(path: Path) -> str:
    "The dotted name of a file under :data:`ROOTS` (the deepest root that holds it)."
    root = max((r for r in ROOTS if path.is_relative_to(r)), key=lambda r: len(r.parts))
    rel_path = path.relative_to(root)
    rel_path = rel_path.with_suffix("") if path.is_file() else rel_path
    parts = rel_path.parts[:-1] if rel_path.name == "__init__" else rel_path.parts
    return ".".join(parts)


def _package(path: Path) -> str:
    name = module_name(path)
    return name if path.name == "__init__.py" else name.rpartition(".")[0]


def imports(path: Path) -> list:
    """Every import of the file: ``(dotted name, lazy)``; ``lazy``: inside a function. ``from X import Y`` yields
    ``X`` and, when it is a module, ``X.Y``; relative imports resolve against the file's package."""
    if path.is_dir():
        return []
    tree = ast.parse(_source(path), str(path))
    out = []

    def visit(node, lazy):
        for child in ast.iter_child_nodes(node):
            inner = lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, ast.Import):
                out.extend((alias.name, lazy) for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = child.module or ""
                if child.level:
                    pkg = _package(path).split(".")
                    pkg = pkg[:len(pkg) - (child.level - 1)] if child.level > 1 else pkg
                    base = ".".join([*pkg, *([base] if base else [])])
                out.append((base, lazy))
                out.extend((f"{base}.{alias.name}", lazy) for alias in child.names
                           if module_file(f"{base}.{alias.name}") is not None)
            elif (isinstance(child, ast.Call) and getattr(child.func, "attr", getattr(child.func, "id", None))
                  == "import_module" and child.args and isinstance(child.args[0], ast.Constant)
                  and isinstance(child.args[0].value, str)):
                out.append((child.args[0].value, lazy))
            visit(child, inner)

    visit(tree, False)
    return out + [(value, True) for value, target in by_name(path, tree) if target is not None]


def _shipped_file(path: Path) -> bool:
    "A checkout file outside ``tests/``: where a by-name string is a load, not test data."
    resolved = Path(path).resolve()
    return resolved.is_relative_to(ROOT) and not rel(resolved).startswith("tests/")


def _source(path: Path) -> str:
    return Path(path).read_text()


def by_name(path: Path, tree=None) -> list:
    """``(module string, its file or None)`` of every by-name load a shipped (non-test) module names: a string
    constant matching :data:`BY_NAME` (``scene_plan.WORLD_PATCHES``' ``"realm.sim.newton_worlds"``). Followed as a lazy
    import edge when it resolves to a module file. Test files name modules as data (monkeypatch targets): not followed."""
    path = Path(path)
    if path.is_dir() or not _shipped_file(path):
        return []
    tree = ast.parse(_source(path), str(path)) if tree is None else tree
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and BY_NAME.match(node.value):
            target = module_file(node.value)
            out.append((node.value, target if target is not None and target.is_file() else None))
    return out


def registry_names(path: Path) -> list:
    """The by-name loads a module keeps as data: :data:`BY_NAME` strings inside a module-scope assignment's value
    (``WORLD_PATCHES = {...}``, ``SIM_MODULES = (...)``), each ``(string, its file or None)``. A logger name or a
    message is not a registry entry."""
    path = Path(path)
    if path.is_dir() or not _shipped_file(path):
        return []
    out = []

    def data(node):              # literal containers only: a call's argument (getLogger("realm.env")) is no entry
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and BY_NAME.match(node.value):
            target = module_file(node.value)
            out.append((node.value, target if target is not None and target.is_file() else None))
        elif isinstance(node, (ast.Dict, ast.Tuple, ast.List, ast.Set)):
            for child in ast.iter_child_nodes(node):
                data(child)

    for node in ast.parse(_source(path), str(path)).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            data(node.value)
    return out


def closure(entries, eager=False) -> tuple:
    """BFS over :func:`imports` from ``entries`` (paths): ``({kept path: (parent path, lazy edge)}, external top-level
    names)``; ``eager``: module-scope imports only. Every package on a kept module's dotted path is kept."""
    kept, external, queue = {}, set(), deque()
    for entry in entries:
        kept[Path(entry)] = (None, False)
        queue.append(Path(entry))
    while queue:
        path = queue.popleft()
        name = module_name(path)
        targets = imports(path) + [(".".join(name.split(".")[:k]), False) for k in range(1, len(name.split(".")))]
        for dotted, lazy in targets:
            if not dotted or (eager and lazy):
                continue
            target = module_file(dotted, near=path)
            if target is None:
                external.add(dotted.split(".")[0])
            elif target not in kept:
                kept[target] = (path, lazy)
                queue.append(target)
    return kept, external


def optional_imports(files) -> set:
    """The :data:`OPTIONAL_IMPORTS` packages that ``files`` import only lazily and only from their allowed files; a
    module-scope import or another importer makes the package a listed requirement again."""
    importers = {}
    for path in files:
        for dotted, lazy in imports(path):
            top = dotted.split(".")[0] if dotted else ""
            if top in OPTIONAL_IMPORTS:
                inside = Path(path).resolve().is_relative_to(ROOT)
                importers.setdefault(top, set()).add((rel(path) if inside else str(path), lazy))
    return {name for name, edges in importers.items()
            if all(lazy and path in OPTIONAL_IMPORTS[name][0] for path, lazy in edges)}


def chain(kept, path) -> str:
    "The import chain from an entry point to ``path`` (BFS parents); a function-scope edge is marked ``(lazy)``."
    out = []
    while path is not None:
        parent, lazy = kept[path]
        out.append(rel(path) + (" (lazy)" if lazy else ""))
        path = parent
    return " -> ".join(out[::-1])


def rel(path) -> str:
    return str(Path(path).resolve().relative_to(ROOT))


# ------------------------------------------------------------------------------------------------
# tests
# ------------------------------------------------------------------------------------------------
def suite_tests() -> tuple:
    "(DROID test files, excluded {file: reason}) from ``tests/run_suite.py``'s SUITE and LEVELS."
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests import run_suite

    shared = {n for level in SHARED_LEVELS for n in run_suite.LEVELS[level]}
    droid, excluded = set(), {}
    for name, spec in run_suite.SUITE.items():
        files = dict.fromkeys(str(a).split("::")[0] for a in spec.get("argv", ()))   # pytest node ids name their file
        for file in (a for a in files if a.startswith("tests/") and a.endswith(".py")):
            words = [w for w in SHARED_TEST_WORDS if w in name.lower() or w in file.lower()]
            if name in shared or words:
                excluded.setdefault(file, f"{name}: " + ("a shared-robot level" if name in shared else f"names {words[0]}"))
            elif (ROOT / file).is_file():
                droid.add(file)
    return sorted(droid), dict(sorted((f, why) for f, why in excluded.items() if f not in droid))


# ------------------------------------------------------------------------------------------------
# data closure
# ------------------------------------------------------------------------------------------------
class OpenTrace:
    "Every checkout file opened while the trace is on (``sys.addaudithook``: a hook cannot be removed, only paused)."

    def __init__(self):
        self.on, self.files = False, set()
        sys.addaudithook(self._hook)

    def _hook(self, event, args):
        if self.on and event == "open" and args and isinstance(args[0], (str, Path)):
            path = Path(args[0])
            path = (path if path.is_absolute() else Path.cwd() / path).resolve()
            if (path.is_relative_to(ROOT) and "__pycache__" not in path.parts
                    and not path.relative_to(ROOT).parts[0].startswith(".")):   # .venv, .git: not the tree
                self.files.add(path)

    def collect(self, work) -> set:
        self.on, self.files = True, set()
        try:
            work()
        finally:
            self.on = False
        return {p for p in self.files if p.is_file() and p.suffix != ".py"}


def import_all(names):
    import importlib

    for name in sorted(names):
        try:
            importlib.import_module(name)
        except Exception:  # noqa: BLE001 - a container-only module (isaaclab, torch at module scope) is not traced
            pass


def plan_all() -> list:
    "Every DROID cell's plans (ten twins x 17 settings, seeds 1234 / 2026, rollouts 0..2) and the DROID settings."
    import numpy as np

    from realm.environments.planner import build_plan
    from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS
    from realm.robots.definition import load_definition, resolve_robot
    from tooling.common import twin_config

    for robot in ("DROID", "DROID_ee_control", "DROID_ee_delta_control"):
        settings, _ = resolve_robot(robot)
        load_definition(settings.definition)
    plans = []
    for task in SUPPORTED_TASKS:
        for kind in SUPPORTED_PERTURBATIONS:
            for seed in (1234, 2026):
                rng = np.random.default_rng(seed)
                for run_id in range(3):
                    try:
                        plans.append(build_plan(twin_config(task), kind, 1, rng, seed=seed, run_ids=[run_id],
                                                multi_view=True))
                    except Exception:  # noqa: BLE001 - a declared refusal plans nothing
                        break
    return plans


def execute_all(plans):
    "The execution gates of every plan (``require_droid_plan_execution``) and the engine registry, caches cleared."
    from realm.environments import availability
    from realm.robots import registry

    availability._robot_tasks.cache_clear()
    registry._shared.cache_clear()
    for robot in ("DROID", "DROID_ee_control", "DROID_ee_delta_control"):
        registry.is_shared_robot(robot)
    for plan in plans:
        try:
            availability.require_droid_plan_execution(plan)
        except NotImplementedError:     # a parked task type: the gate read the robot's list all the same
            pass


def engines() -> dict:
    "The shared engine's modules (``realm/config/engines.yaml``): imported by name, so outside the static closure."
    import yaml

    shared = (yaml.safe_load((ROOT / "realm/config/engines.yaml").read_text()) or {}).get("shared") or {}
    return dict(shared=dict(shared, cut="narrowed: the DROID cut writes shared: null") if shared else None)


def path_literals(paths) -> set:
    """Data files the files name by string constant: a checkout-relative path that exists, or the name of a data file
    under ``tests/`` (goldens and fixtures are joined from their directory and their name)."""
    by_name = {}
    for data in (ROOT / "tests").rglob("*"):
        if data.is_file() and data.suffix in DATA_SUFFIXES and "__pycache__" not in data.parts:
            by_name.setdefault(data.name, set()).add(data)
    out = set()
    for path in paths:
        for node in ast.walk(ast.parse(Path(path).read_text())):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)) or "\n" in node.value:
                continue
            value = node.value
            if value.endswith(DATA_SUFFIXES) and (ROOT / value).is_file():
                out.add(ROOT / value)
            out |= by_name.get(value.rsplit("/", 1)[-1], set()) if value.endswith(DATA_SUFFIXES) else set()
    return out


def plan_assets(plans) -> dict:
    "What the plans reference: repo files (``${REALM_REPO}``), fetched paths (``${REALM_ASSET_ROOT}``), packages."
    repo, fetched, packages = set(), set(), set()
    for plan in plans:
        for spec in plan.env_specs:
            for obj in spec.objects:
                if obj.asset:
                    packages.add(obj.asset)
                path = obj.usd_path or ""
                if path.startswith("${REALM_REPO}/"):
                    repo.add(path[len("${REALM_REPO}/"):])
                elif path:
                    fetched.add(path)
            proxy = (spec.extras.get("panorama") or {}).get("proxy")
            if proxy:
                fetched.add(proxy)
            background = spec.extras.get("background")
            if isinstance(background, str):
                fetched.add(f"background: {background}")
    return dict(repo=sorted(repo), fetched=sorted(fetched), packages=sorted(packages))


def catalogue_pools() -> dict:
    "Catalogue rows each catalogue-drawing setting can draw (its candidate function on the whole catalogue)."
    from realm.config.shared import DISTRACTOR_MAX_DIM, GRASPABLE_MAX_DIM
    from realm.environments.perturbations.object_sampling import candidates
    from realm.environments.perturbations.out_of_domain import catalog_pool
    from realm.environments.planner import default_catalog

    catalog = default_catalog()
    every = candidates(catalog)
    return {"V-SC": dict(rows=len(every), rule=f"every candidate: at most {DISTRACTOR_MAX_DIM} m first, any size when "
                                                  "short (object_sampling.sample_objects)"),
            "VSB-NOBJ": dict(rows=len(catalog_pool(catalog, max_dim=GRASPABLE_MAX_DIM)),
                             rule=f"out-of-domain candidates at most {GRASPABLE_MAX_DIM} m (out_of_domain.catalog_pool)"),
            "SB-VRB": dict(rows=len(every), rule="receivers among every candidate (sb_vrb._sample_receiver)"),
            "catalogue": dict(file="realm/config/objects/simready_catalog.yaml", rows=len(every),
                              packages=sorted(e.package for e in every))}


# ------------------------------------------------------------------------------------------------
# the manifest
# ------------------------------------------------------------------------------------------------
def static_census(tests=None) -> dict:
    """The census's static half (imports only, no planning): the suite's DROID and excluded tests, the import closures
    and every kept module with its reach. ``tests``: ``(droid_tests, excluded_tests)`` already read."""
    droid_tests, excluded_tests = tests if tests is not None else suite_tests()
    runtime = [ROOT / p for p, _ in ENTRY_POINTS]
    kept, external = closure(runtime + [ROOT / t for t in droid_tests])
    lazy_rt, _ = closure(runtime)
    eager_rt, _ = closure(runtime, eager=True)
    shared_kept, _ = closure([ROOT / p for p in SHARED_ENTRY_POINTS] + [ROOT / t for t in excluded_tests])
    files = sorted((p for p in kept if p.is_file()), key=rel)

    def reach(path):
        return "runtime" if path in eager_rt else "runtime-lazy" if path in lazy_rt else "tests"

    return dict(droid_tests=droid_tests, excluded_tests=excluded_tests, kept=kept, external=external, lazy_rt=lazy_rt,
                eager_rt=eager_rt, shared_kept=shared_kept, files=files, reach=reach,
                modules={rel(p): reach(p) for p in files})


def committed_python() -> list:
    "Committed ``.py`` files under :data:`SHIPPED_ROOTS` (``git ls-files``)."
    import subprocess

    out = subprocess.run(["git", "ls-files", "-z", "--", *SHIPPED_ROOTS], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    return sorted(p for p in out.split("\0") if p.endswith(".py") and (ROOT / p).is_file())


def drift(manifest: dict, static: dict | None = None, shipped=None) -> list:
    """Where the committed manifest and the tree disagree, one line each (empty: in step). A registered suite test
    (``tests/run_suite.py``) in neither ``droid_tests`` nor ``excluded_tests``, a module the closure reaches that
    ``modules`` lacks (or with another reach), one listed that it no longer reaches, and a shipped module
    (:func:`committed_python`) with no decision: not kept, not the shared engine's, not named by
    :data:`SHARED_MODULE_WORDS` and not in :data:`NOT_REACHED`; and a by-name registry entry of a kept module
    (:func:`registry_names`) that names no module file."""
    static = static_census() if static is None else static
    out = []
    for key in ("droid_tests", "excluded_tests"):
        now, listed = set(static[key]), set(manifest.get(key) or ())
        out += [f"{key}: {t} is registered (tests/run_suite.py) but not in the manifest" for t in sorted(now - listed)]
        out += [f"{key}: {t} is in the manifest but no longer registered" for t in sorted(listed - now)]
    listed = manifest.get("modules") or {}
    for path, reach in static["modules"].items():
        if path not in listed:
            out.append(f"modules: {path} is reached ({reach}) but not in the manifest")
        elif listed[path] != reach:
            out.append(f"modules: {path} is reached {reach}, the manifest says {listed[path]}")
    out += [f"modules: {p} is in the manifest but no longer reached" for p in sorted(set(listed) - set(static["modules"]))]
    for path in static["files"]:
        out += [f"by name: {rel(path)} names {value}, which resolves to no module file"
                for value, target in registry_names(path) if target is None]
    shared = {rel(p) for p in static["shared_kept"] if p.is_file()}
    for path in committed_python() if shipped is None else shipped:
        if not (path in static["modules"] or path in shared or path in NOT_REACHED
                or any(w in path for w in SHARED_MODULE_WORDS)):
            out.append(f"shipped module {path} has no manifest decision (not reached, not the shared engine's, "
                       "not in droid_manifest.NOT_REACHED)")
    return out


def census() -> dict:
    trace, box = OpenTrace(), {}
    first = trace.collect(lambda: box.update(tests=suite_tests()))   # the suite's own imports read files too
    static = static_census(box["tests"])
    droid_tests, excluded_tests = static["droid_tests"], static["excluded_tests"]
    kept, external, lazy_rt, eager_rt, shared_kept, files, reach = (
        static[k] for k in ("kept", "external", "lazy_rt", "eager_rt", "shared_kept", "files", "reach"))
    modules = static["modules"]
    def why(p):
        return chain(eager_rt if p in eager_rt else lazy_rt if p in lazy_rt else kept, p)

    shared = {rel(p): dict(reach=reach(p), why=why(p), shared_engine=chain(shared_kept, p))
              for p in files if p in shared_kept and rel(p) not in dict(ENTRY_POINTS)}
    seams = {}
    for p in files:
        if reach(p) == "tests" or not any(w in rel(p) for w in SHARED_MODULE_WORDS):
            continue
        hops = why(p).split(" -> ")
        names = [h.replace(" (lazy)", "") for h in hops]
        cut = next(k for k, h in enumerate(names) if any(w in h for w in SHARED_MODULE_WORDS))
        if cut:
            seams.setdefault(f"{names[cut - 1]} -> {hops[cut]}", []).append(rel(p))
    imported = first | trace.collect(lambda: import_all(module_name(p) for p in files if rel(p).startswith("realm/")))
    plans = []
    planned = trace.collect(lambda: plans.extend(plan_all()))
    executed = trace.collect(lambda: execute_all(plans)) - planned
    literals = path_literals([p for p in files if rel(p).startswith("tests/")])
    assets = plan_assets(plans)
    stdlib = set(sys.stdlib_module_names)
    counts = {kind: sum(v == kind for v in modules.values()) for kind in ("runtime", "runtime-lazy", "tests")}
    return dict(
        method=[" ".join(par.split()) for par in re.split(r"\n\n|\n(?=\d\. )", __doc__.split("host planning:")[1])
                if par.strip()],
        entry_points=dict(ENTRY_POINTS),
        counts=dict(modules=len(modules), **counts, shared_modules=len(shared),
                    shared_by_reach={k: sum(v["reach"] == k for v in shared.values())
                                     for k in ("runtime", "runtime-lazy", "tests")},
                    planned_files=len(planned), executed_files=len(executed),
                    imported_files=len(imported - planned - executed), plans=len(plans)),
        droid_tests=droid_tests, excluded_tests=excluded_tests,
        modules=modules, not_reached=dict(sorted(NOT_REACHED.items())), loaded_by_path=list(BY_PATH),
        shared_modules=shared,
        seams={k: sorted(v) for k, v in sorted(seams.items())},
        third_party=sorted(n for n in external if n not in stdlib and n not in optional_imports(files)),
        data=dict(planned=sorted(rel(p) for p in planned), executed=sorted(rel(p) for p in executed),
                  imported=sorted(rel(p) for p in imported - planned - executed),
                  test_literals=sorted(rel(p) for p in literals - planned - executed - imported)),
        engines=engines(),
        repo_assets=assets["repo"], fetched_assets=assets["fetched"], simready_packages_in_plans=assets["packages"],
        catalogue_pools=catalogue_pools(),
    )


HEADER = """# Generated by tooling/release/droid_manifest.py (R7.1, the DROID cut's dependency census): rerun it rather than
# editing this file, uv run python -m tooling.release.droid_manifest. modules: the import closure of the DROID
# entry points and tests, each with how it is reached; shared_modules: those the shared engine's entry points and
# tests import too, each with why it is kept (its import chain from a DROID entry point); data: the checkout files
# the DROID planning and execution gates, the kept modules' import and the kept tests' path literals read. The
# method is below.
"""


def write(manifest: dict, out: Path) -> str:
    import yaml

    text = HEADER + yaml.safe_dump(manifest, sort_keys=False, width=120, allow_unicode=False)
    text = re.sub(r"[ \t]+\n", "\n", text)
    out.write_text(text)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "tooling/release/droid_manifest.yaml")
    args = parser.parse_args(argv)
    manifest = census()
    write(manifest, args.out)
    print(manifest["counts"])


if __name__ == "__main__":
    main()
