"""R7.2: write the DROID release tree (REALM 1.5) from this checkout's commit. A build product, never a fork:

    uv run python -m tooling.release.cut_droid [--out tmp/r15/cut] [--allow-dirty] [--no-repin]

The tree is written under the checkout's gitignored ``tmp/`` only. It is never pushed, published or committed:
there is no remote, and the tag and any release are the maintainer's.

What the tree holds, from the committed files of ``HEAD`` (a dirty checkout is refused without ``--allow-dirty``):

1. **Python, by import closure.** The DROID entry points (``droid_manifest.ENTRY_POINTS`` plus the API example and
   the suite runner) and every DROID test (``droid_manifest.suite_tests``) are closed over their imports
   (``droid_manifest.imports``: module and function scope), never following the shared engine's modules
   (``realm/config/engines.yaml``: ``shared.profiles`` and ``shared.driver``, and every shared-robot module only they
   reach: the shared robots' profiles and policy clients). A test whose closure reaches one of them, or names a committed file the cut leaves out (a path literal), stays out of the tree with that reason
   (``CUT_MANIFEST.json`` ``dropped_tests``), as do the suite entries that run it (``dropped_suite_entries``, which
   ``tests/run_suite.py`` honours). A runtime module that reaches the shared engine is an error: the cut is not
   possible until that edge goes through ``realm.robots.registry``.
2. **Data, by rule.** Every committed non-Python file under ``realm/`` except :data:`DROP_DATA` (each rule says why);
   the test data the kept tests name; the build, container and CI files of :data:`KEEP`; the repo assets the DROID
   plans reference (``custom_assets/impact_drawer``, ``custom_assets/realm_switch``), the committed source folder of
   every object row a DROID plan references by a repo path (:func:`object_source_files`; e.g. the marker under
   ``custom_assets/bimanual/assets/third_party/local``), the code licence (``LICENSE``) and the asset manifest.
3. **Written for the cut** (:data:`WRITTEN`): ``VERSION`` (:data:`RELEASE_VERSION`), the engine registry narrowed to
   DROID (``shared: null``) and to the physx and Newton presets (Steel, an experimental engine, stays behind), the host data roots with none set (``realm/config/host_paths.yaml``: the source cluster's
   paths stay behind; ``realm.paths`` then takes the checkout's ``data/realm_assets``), ``CITATION.cff`` at the release version, a README and the wiki subset
   (:data:`WIKI_PAGES`) regenerated for DROID, the release notes from the ledger (``wiki/Release-Notes.md``) and
   ``CUT_MANIFEST.json`` (every file with why it is kept, what was dropped and why), and the asset manifest's rows
   for what the cut ships or a DROID plan can fetch (:func:`asset_manifest`). A doc's reference to a source-tree
   tool the cut leaves out (:data:`FULL_REPOSITORY`: R2.3's drop series) is marked "runs in the full repository".
4. **Re-pinned in the cut** (``--no-repin`` skips): plans record the version, so the plan golden is rewritten by the
   cut's own ``tests/test_plan_golden.py --update`` for DROID at 1.5.0, the driver replay pins (whose plan files
   record it) by ``tests/test_driver_replay.py --update`` for the DROID scenarios and the scene build-order pins by
   ``tests/test_scene_build_order.py --write`` for the DROID builds, and the plan hashes of R2.1's delivery reference by
   ``python -m tooling.physics.delivery_compare repin``; ``tooling/release/cut_gates.py`` checks those
   plans equal this checkout's with only the version changed (R7.5, host half).

Deterministic: the same commit gives the same files, modes and bytes, so the same :func:`tree_hash`.
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from tooling.release import droid_manifest as M

ROOT = M.ROOT
RELEASE_VERSION = "1.5.0"
DEFAULT_OUT = ROOT / "tmp/r15/cut"
LEDGER = "wiki/REALM-1.5-Release.md"
#: The repository a new user clones (wiki/Installation.md); the maintainer names it (2026-11-29: unchanged).
CLONE_URL = "https://github.com/martin-sedlacek/REALM_v2.git"
CLONE = re.compile(r"git clone https://github\.com/martin-sedlacek/[\w.-]+?\.git\n(cd )[\w.-]+")
#: The DROID entry points of the cut: the census's, the API example, the suite runner with its conftest and the
#: twin prepare step (the twins' panoramas, room proxies and furniture, built from their public sources).
ENTRY_POINTS = (*(path for path, _ in M.ENTRY_POINTS), "examples/01_pi0_eval.py", "tests/run_suite.py",
                "tests/conftest.py", "tooling/twins/prepare.py")
#: Committed files kept verbatim besides the closure and the data rules: build, container, CI, the policy packages'
#: metadata, the DROID repo assets and the asset provenance manifest.
KEEP = (
    "LICENSE", ".python-version", ".dockerignore", "pyproject.toml", "uv.lock", "Makefile", "setup.sh",
    ".docker/control-requirements.lock", ".docker/control-requirements.txt", ".docker/realm-entrypoint.sh",
    ".docker/requirements.txt",
    ".github/workflows/static-checks.yml", ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml", ".github/pull_request_template.md",
    "scripts/run_apptainer.sh", "scripts/run_docker.sh",
    "packages/openpi-batch-server/pyproject.toml", "packages/openpi-client/pyproject.toml",
    "packages/openpi-client/LICENSE",
    "packages/realm-policy-clients/pyproject.toml",
    "images/readme_twins.jpg", "images/readme_perturbations.jpg", "images/readme_robot_droid.jpg",
    "images/realm_overview_fig.png",
    "custom_assets/impact_drawer/", "custom_assets/realm_switch/",
    # the Isaac rooms' dependency list, which the registry fetch (setup.sh --assets) downloads them by
    "custom_assets/bimanual/assets/isaac_env_manifest.json.gz",
)
#: Committed non-Python files under ``realm/`` the cut leaves out: (pattern on the path, why).
DROP_DATA = (
    (r"^realm/config/tasks/(?!REALM_DROID10_TWIN/|task_progressions\.yaml$)",
     "a task suite outside the release: the shared robots' suites, the DROID desk suite (the twins are the "
     "benchmark) and the 1.x archive"),
    (r"^realm/config/robots/(unitree_g1|yam|handheld)/", "a shared robot's settings"),
    (r"^realm/robots/occupancy/(?!franka__Robotiq_2F_85\.json$)",
     "the occupancy of a shared robot or a swappable gripper"),
    (r"^realm/robots/(yam|ur5|handheld)/", "a shared robot's assets (the handheld pairs' design note)"),
    (r"^realm/config/twins/realm10_inventory\.yaml$", "the twin generator's 1.x extract (it names the source "
     "checkout it was read from); the cut carries the generated twins"),
)
#: Contributor and agent guides of the source tree: a test may name them (the link check covers them when present);
#: the cut does not carry them.
NOT_SHIPPED = frozenset({"AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md"})
#: DROID tests left out for a reason other than their imports: the source tree's release tooling, and tests that
#: exercise a shared robot, a shared suite or a swappable gripper at run time (found by running the cut's suite).
_SHARED_AT_RUN_TIME = "exercises a shared robot, a shared task suite or a swappable gripper at run time: "
DROP_TESTS = {
    "tests/test_sweeps.py": "pins the source tree's suite (sweep case counts and every skip site of its tests)",
    "tests/test_droid_manifest.py": "pins the source tree's census (tooling/release), not a tree it writes",
    "tests/test_cut_droid.py": "tests the cut tool of the source tree",
    "tests/test_release_table.py": "tests the source tree's R8 release table (tooling/release), not a tree it writes",
    "tests/test_twin_reach.py": "tests the twin generator (tooling/twins, by pytest.importorskip), which reads the "
                                "1.x extract and the source cluster's shared root; the cut carries the generated twins",
    "tests/test_twin_layout.py": "tests the twin generator (tooling/twins, by pytest.importorskip), which reads the "
                                 "1.x extract and the source cluster's shared root; the cut carries the generated twins",
    "tests/test_doc_reference.py": "checks reference tables of wiki pages the cut does not carry (CLI-Reference)",
    "tests/test_task_type_literals.py": "kept engine code compares task types only the shared suites declare "
                                        "(pour_proxy, open_lid); the cut carries no such config",
    "tests/test_env_private_reads.py": _SHARED_AT_RUN_TIME + "reads of the shared engine's reader",
    "tests/test_task_templates.py": _SHARED_AT_RUN_TIME + "G1 suite templates",
    "tests/test_arm_ik.py": _SHARED_AT_RUN_TIME + "the G1 arm IK (g1s.urdf)",
    "tests/test_benchmark_protocol.py": _SHARED_AT_RUN_TIME + "the shared coverage matrix (G1D)",
    "tests/test_spawn_drop.py": _SHARED_AT_RUN_TIME + "G1D plans (tests/fakes/task_env.py)",
    "tests/test_render_count.py": _SHARED_AT_RUN_TIME + "G1D plans (tests/fakes/task_env.py)",
    "tests/test_tooling_common.py": _SHARED_AT_RUN_TIME + "the shared robots' twin lists",
    "tests/test_moved_entry_points.py": _SHARED_AT_RUN_TIME + "the G1 / gripper asset builders",
    "tests/test_out_of_domain.py": _SHARED_AT_RUN_TIME + "the DROID desk suite (DROID10), not in the release",
    "tests/test_newton_dense_limit.py": _SHARED_AT_RUN_TIME + "G1D on the desk suite",
    "tests/test_one_ladder.py": _SHARED_AT_RUN_TIME + "every shipped shared task's ladder",
    "tests/test_task_success.py": _SHARED_AT_RUN_TIME + "the shared task specifications",
    "tests/test_reset_audit.py": _SHARED_AT_RUN_TIME + "G1D / YAM twin plans",
    "tests/test_audit_summaries.py": _SHARED_AT_RUN_TIME + "G1D / YAM reset audits",
    "tests/test_stream_census.py": _SHARED_AT_RUN_TIME + "the shared robots' native streams",
    "tests/test_drop_series.py": "tests R2.3's drop-series tools (FULL_REPOSITORY), which run in the full repository; "
                                 "the cut carries the thin-floor rule and tests/test_thin_floor.py",
}
#: Source-tree tools a cut doc may name although the cut does not carry them: {path: why}. Where a cut doc names one,
#: the cut writes :data:`FULL_REPOSITORY_MARK` after it (:func:`mark_full_repository`); ``cut_gates`` fails every
#: other doc reference to a file the tree lacks.
FULL_REPOSITORY = {
    "tooling/physics/drop_probe.py": "R2.3's drop series into the receivers (A-R41.3-A-R47), a GPU probe",
    "tooling/physics/drop_summary.py": "the drop series' summary (R2.3)",
    "tooling/physics/floor_read.py": "the receivers' floor thickness read of the drop series (R2.3; needs usd-core)",
    "tooling/docs/reference_tables.py": "the generator of the wiki's reference tables",
    "tooling/placement/rest_poses.py": "the generator of realm/config/objects/rest_poses.yaml (reads the assets)",
    "tests/test_shared_control.py": "the shared robots' controller test",
    "scripts/slurm_job_cleanup.sh": "the source tree's Slurm job cleanup helper (a cluster wrapper)",
    "scripts/cluster_evals/run_single_eval.sh": "the source tree's Slurm evaluation wrapper",
}
FULL_REPOSITORY_MARK = "(runs in the full repository)"
FULL_REPOSITORY_COMMENT = "# runs in the full repository"
#: A command or code file a doc names: ``-m <module>`` of the tree's own top-level packages, or a code file's path.
DOC_MODULE = re.compile(r"(?<![\w.-])-m\s+((?:realm|tooling|tests|examples|scripts)(?:\.\w+)+)")
DOC_PATH = re.compile(r"(?:(?<=\.\./)|(?<![\w./-]))((?:realm|tooling|tests|examples|scripts|packages)/[\w./-]*\w\.(?:py|sh))\b")
#: Wiki pages the cut regenerates for DROID (their source on this tree), in the README's order.
WIKI_PAGES = ("Quick-Start", "Installation", "Containers", "Tasks", "Tasks-and-Perturbations", "Control-Modes",
              "Result-Columns", "Known-Issues", "Reproducibility")
#: Words that name a shared robot, a swappable gripper or their suites: a doc section, row or paragraph carrying one
#: leaves the DROID docs.
SHARED_WORDS = re.compile(
    r"\b(?:YAM\w*|yam(?!l)\w*|G1\w*|g1\w*|Unitree\w*|unitree\w*|[Bb]imanual\w*|BIMANUAL|YUBI\w*|[Yy]ubi\w*|"
    r"[Ss]pecialist\w*|SPECIALIST|AIRoA\w*|airoa\w*|UnifoLM|unifolm\w*|UNIFOLM|LBM|lbm|ABC|abc_\w+|Steel|steel|"
    r"Chiral|DROID10(?!_TWIN)\b|DROID100|GRASP_BENCH|[Hh]umanoids?|shared[- ](?:robots?|engine|tasks?|suites?)|"
    r"Shared[- ](?:robots?|engine|tasks?|suites?)|[Gg]rippers? swap\w*|[Ss]wappable|[Hh]andheld\w*|HANDHELD|UMI_\w+|"
    r"XTac\w*|xtac\w*|DataClaw|dm_dataclaw|TacClaw)")
#: What the ledger rows and the docs must not carry into the cut (internal hosts, paths, job ids): masked to a
#: neutral word when a kept sentence names one.
INTERNAL = re.compile(r"tmp/code-quality\S*|/mnt/\S+|lustre\S*|\bl40s-\d+\b|\bclara\b|\bkarolina\b", re.I)
#: Text the internal-name mask keeps, {cut path: exact text}: the README's funding acknowledgement names the Horizon
#: Europe project CLARA (maintainer, 2026-11-29). Everywhere else the word names the source cluster and is masked.
INTERNAL_ALLOWED = {"README.md": "the European Union's Horizon Europe project CLARA (No. 101136607)"}


def mask_internal(text: str, path: str = "") -> str:
    "``text`` with internal names replaced by ``(internal)``, except :data:`INTERNAL_ALLOWED`'s text for ``path``."
    keep = INTERNAL_ALLOWED.get(path)
    if not keep:
        return INTERNAL.sub("(internal)", text)
    return keep.join(INTERNAL.sub("(internal)", part) for part in text.split(keep))
#: Text of a module that ties it to the source cluster (its shared data root, a user's directory, the cluster
#: wrappers): a test reaching such a module leaves the cut; a runtime module carrying one is an error.
INTERNAL_TEXT = re.compile(r"/mnt/[\w./-]+|home_lustre|\bsedlam\w*|scripts[/.]clara|\bkarolina\b")
ASSET_MANIFEST = "custom_assets/bimanual/assets/MANIFEST.csv"
#: Generated (or rewritten) files of the cut.
HOST_PATHS = "realm/config/host_paths.yaml"
#: The object-list rows a DROID plan can draw (:func:`planned_object_rows`), for ``realm validate --assets``.
DRAWABLE_ROWS = "realm/config/objects/drawable_rows.json"
#: The container recipes: their build-time checks import and test shared-robot modules the cut leaves out.
CONTAINER_RECIPES = (".docker/realm.Dockerfile", ".docker/realm.def")
WRITTEN = ("VERSION", "realm/config/engines.yaml", HOST_PATHS, "CITATION.cff", ".gitignore", ASSET_MANIFEST, "README.md",
           *CONTAINER_RECIPES, DRAWABLE_ROWS,
           "wiki/Home.md",
           "wiki/Release-Notes.md", "CUT_MANIFEST.json", *(f"wiki/{page}.md" for page in WIKI_PAGES))


# ------------------------------------------------------------------------------------------------
# the source: committed files of HEAD
# ------------------------------------------------------------------------------------------------
def git(*args, root=ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout


def committed(root=ROOT) -> dict:
    "{path: mode} of every file committed at HEAD (``git ls-tree``; links and submodules are not files)."
    out = {}
    for line in git("ls-tree", "-r", "-z", "HEAD", root=root).split("\0"):
        if line:
            meta, path = line.split("\t", 1)
            mode, kind = meta.split()[:2]
            if kind == "blob" and mode in ("100644", "100755"):
                out[path] = mode
    return out


def dirty(root=ROOT) -> list:
    "Committed paths whose checkout differs from HEAD (the cut reads the checkout's bytes)."
    return [line[3:] for line in git("status", "--porcelain", "--untracked-files=no", root=root).splitlines()]


# ------------------------------------------------------------------------------------------------
# selection
# ------------------------------------------------------------------------------------------------
def shared_engine_files() -> set:
    "The shared engine's module files named by ``realm/config/engines.yaml``: the closure never follows them."
    shared = (M.engines().get("shared") or {})
    return {M.module_file(shared[key]) for key in ("profiles", "driver") if key in shared} - {None}


#: A string constant naming a ``realm`` module (``realm.sim.physx_worlds``): a by-name load, followed as an import.
BY_NAME = M.BY_NAME


@functools.lru_cache(maxsize=None)
def _imports(path: Path) -> list:
    """``droid_manifest.imports`` (a shipped module's by-name loads included) plus, for a test, the ``realm``
    modules it names by string constant."""
    named = [(value, True) for value in _constants(path) if BY_NAME.match(value)
             and M.module_file(value) is not None and M.module_file(value).is_file()] \
        if path.is_file() and M.rel(path).startswith("tests/") else []
    return M.imports(path) + named
_module_file = functools.lru_cache(maxsize=None)(M.module_file)


def closure(entries, blocked) -> tuple:
    """BFS over ``droid_manifest.imports`` (both scopes) from ``entries``: ({file: parent}, {blocked file: parent})
    -- an edge into ``blocked`` is recorded, not followed."""
    kept, hits, queue = {}, {}, list(entries)
    for entry in entries:
        kept[entry] = None
    while queue:
        path = queue.pop(0)
        name = M.module_name(path)
        targets = _imports(path) + [(".".join(name.split(".")[:k]), False) for k in range(1, len(name.split(".")))]
        for dotted, _ in targets:
            target = _module_file(dotted, near=path) if dotted else None
            if target is None or target in kept:
                continue
            if target in blocked:
                hits.setdefault(target, path)
                continue
            kept[target] = path
            queue.append(target)
    return kept, hits


def chain(kept, path) -> str:
    out = []
    while path is not None:
        out.append(M.rel(path))
        path = kept.get(path)
    return " -> ".join(out[::-1])


@functools.lru_cache(maxsize=None)
def internal_text(path: Path):
    "What in a module's path or text ties it to the source cluster (:data:`INTERNAL_TEXT`), else None."
    match = INTERNAL_TEXT.search(M.rel(path)) or INTERNAL_TEXT.search(path.read_text(errors="replace"))
    return match.group(0) if match else None


#: Where a relative object-list ``source`` lives in the checkout: the bimanual asset root's shipped half, which
#: ``scripts/prepare_assets.sh`` stages under the asset root (``custom_assets/bimanual/`` -> ``$REALM_BIMANUAL_ROOT``).
OBJECT_SOURCE_ROOT = "custom_assets/bimanual/"
#: Object ``source`` prefixes the fetch step downloads (Hugging Face, the Isaac release, the Isaac props it fetches).
FETCHED_SOURCES = ("https://", "assets/third_party/isaac/")


def planned_object_rows() -> dict:
    """{key: object-list row} of every object row a DROID plan can draw: the R7.1 census's planned object paths and
    every row a twin task or stage config names (``registry:<key>``, ``registry: <key>``)."""
    from realm.config.io import load_yaml

    census = load_yaml((ROOT / "tooling/release/droid_manifest.yaml").read_text())
    objects = load_yaml((ROOT / "realm/config/objects/objects.yaml").read_text())
    keys = {m.group(1) for p in census["fetched_assets"] for m in [re.search(r"/objects/([^/]+)/", p)] if m}
    configs = [*(ROOT / "realm/config/tasks/REALM_DROID10_TWIN").rglob("*.yaml"),
               *(ROOT / "realm/config/stages").glob("twin_*.yaml")]
    keys |= {key for path in configs for key in re.findall(r"registry: ?([A-Za-z0-9_]+)", path.read_text())}
    return {key: objects.get(key) for key in sorted(keys)}


def object_source_files(files) -> dict:
    """{committed file: why} of the files a planned object row is built from when its ``source`` is a repo path: every
    committed file in the source's folder (its layer and the textures it references), never an edited copy."""
    out = {}
    for key, row in planned_object_rows().items():
        source = str((row or {}).get("source") or "")
        if not source or source.startswith(FETCHED_SOURCES) or (row or {}).get("procedural"):
            continue
        folder = OBJECT_SOURCE_ROOT + str(Path(source).parent) + "/"
        out.update((p, f"the source of object row {key} (a DROID plan's object)") for p in files if p.startswith(folder))
    return out


def unresolved_object_rows(kept) -> dict:
    "{key: why} of the planned object rows whose source is neither fetched nor a file the cut keeps."
    out = {}
    for key, row in planned_object_rows().items():
        if row is None:
            out[key] = "no object-list row"
            continue
        source = str(row.get("source") or "")
        if row.get("procedural") or source.startswith(FETCHED_SOURCES):
            continue
        if not source:
            out[key] = "no source"
        elif OBJECT_SOURCE_ROOT + source not in kept:
            out[key] = f"source {source} is not in the cut"
    return out


def drop_reason(path: str):
    "Why a committed non-Python file under ``realm/`` leaves the cut (:data:`DROP_DATA`), else None."
    return next((why for pattern, why in DROP_DATA if re.search(pattern, path)), None)


def kept_verbatim(files) -> dict:
    "The :data:`KEEP` files (a trailing ``/``: every committed file under it): {path: why}."
    out = {}
    for item in KEEP:
        hits = [p for p in files if p.startswith(item)] if item.endswith("/") else [item] if item in files else []
        if not hits:
            raise FileNotFoundError(f"KEEP names {item}, which is not committed")
        out.update((p, "build, container, CI, package metadata, DROID repo asset or asset manifest") for p in hits)
    return out


@functools.lru_cache(maxsize=None)
def _constants(path: Path) -> frozenset:
    return frozenset(node.value for node in M.ast.walk(M.ast.parse(path.read_text()))
                     if isinstance(node, M.ast.Constant) and isinstance(node.value, str))


def literal_paths(paths, files) -> set:
    "Committed files the modules ``paths`` name by string constant (a checkout-relative path)."
    return {value for path in paths for value in _constants(path) if value in files}


def select(files) -> dict:
    """The cut's files: ``kept`` {path: why}, ``dropped_tests`` {test: why}, ``dropped_suite_entries`` {name: why},
    ``dropped_data`` {rule reason: count}. Tests are settled to a fixed point: a test whose path literals name a file
    no kept closure or data rule carries leaves, and its own closure with it."""
    blocked = shared_engine_files()
    runtime, hits = closure([ROOT / p for p in ENTRY_POINTS], blocked)
    if hits:
        raise RuntimeError("a DROID runtime module imports the shared engine; route it through realm.robots.registry: "
                           + "; ".join(f"{chain(runtime, parent)} -> {M.rel(t)}" for t, parent in hits.items()))
    tied = [f"{M.rel(p)}: {internal_text(p)}" for p in runtime if p.is_file() and internal_text(p)]
    if tied:
        raise RuntimeError("a DROID runtime module names the source cluster; fix it on main: " + "; ".join(tied))
    base = {M.rel(p): f"runtime: {chain(runtime, p)}" for p in runtime if p.is_file()}
    shared_engine, _ = closure(sorted(blocked), set())
    blocked = blocked | {p for p in shared_engine if p.is_file() and p not in runtime        # the shared robots' own
                         and any(word in M.rel(p) for word in M.SHARED_MODULE_WORDS)}
    data, dropped_data = {}, {}
    for path in files:
        if path.endswith(".py"):
            continue
        if path.startswith("realm/"):
            why = drop_reason(path)
            if why is None:
                data[path] = "realm data (task, stage, robot, object, camera configs; robot and collider assets)"
            else:
                dropped_data[why] = dropped_data.get(why, 0) + 1
        elif path.startswith("tests/") and not SHARED_WORDS.search(path):
            data[path] = "test data (goldens, pins, fixtures)"
    data.update(kept_verbatim(files))
    data.update(object_source_files(files))
    droid_tests, _ = M.suite_tests()
    dropped_tests, candidates = {}, {}
    for test in droid_tests:
        if test in DROP_TESTS:
            dropped_tests[test] = DROP_TESTS[test]
            continue
        reached, test_hits = closure([ROOT / test], blocked)
        if test_hits:
            target, parent = sorted(test_hits.items())[0]
            dropped_tests[test] = f"imports a shared-engine module: {chain(reached, parent)} -> {M.rel(target)}"
        else:
            modules = [p for p in reached if p.is_file()]
            tied = next((p for p in modules if internal_text(p)), None)
            if tied is not None:
                dropped_tests[test] = (f"reaches {M.rel(tied)}, which names the source cluster "
                                       f"({internal_text(tied)}): {chain(reached, tied)}")
                continue
            # The runtime modules' own path names (run_suite naming every suite file, conftest) are not the test's:
            # the suite entries of files the cut leaves out are dropped (dropped_suite_entries).
            candidates[test] = (reached, modules, literal_paths([m for m in modules if m not in runtime], files))
    while True:
        carried = set(base) | set(data) | {M.rel(m) for _, modules, _ in candidates.values() for m in modules}
        extra, leaving, grown = {}, {}, False
        for test, (reached, modules, named) in candidates.items():
            for path in sorted(named - carried - NOT_SHIPPED):
                if drop_reason(path) or SHARED_WORDS.search(path) or INTERNAL.search(path):
                    leaving[test] = f"names {path}, which the cut leaves out"
                    break
                if not path.endswith(".py"):
                    extra[path] = f"data named by {test}"
                    continue
                more, more_hits = closure([ROOT / path], blocked)     # a module the test loads by its path
                if more_hits:
                    target, parent = sorted(more_hits.items())[0]
                    leaving[test] = f"names {path}, which imports a shared-engine module: {chain(more, parent)} -> " \
                                    f"{M.rel(target)}"
                    break
                files_more = [p for p in more if p.is_file() and p not in reached]
                tied = next((p for p in files_more if internal_text(p)), None)
                if tied is not None:
                    leaving[test] = f"names {path}, which reaches {M.rel(tied)} (names the source cluster)"
                    break
                reached.update({p: more[p] if more[p] is not None else ROOT / test for p in files_more})
                modules.extend(files_more)
                named |= literal_paths([m for m in files_more if m not in runtime], files)
                grown = True
        for test, why in leaving.items():
            dropped_tests[test] = why
            del candidates[test]
        if not leaving and not grown:
            break
    kept = dict(base)
    for test, (reached, modules, _) in sorted(candidates.items()):
        for module in modules:
            kept.setdefault(M.rel(module), f"tests: {chain(reached, module)}")
    for path, why in {**data, **extra}.items():
        kept.setdefault(path, why)
    folders = {str(Path(p).parent) for p in kept if p.startswith("tooling/") and p.endswith(".py")}
    for path in files:          # a kept tool's own data (a viewer's text, a probe's arrays), not its job scripts
        if (str(Path(path).parent) in folders and not path.endswith((".py", ".sh", ".sbatch"))
                and not SHARED_WORDS.search(path) and not INTERNAL_TEXT.search((ROOT / path).read_text(errors="replace"))):
            kept.setdefault(path, "data of a kept tool")
    for path in M.BY_PATH:              # loaded by file path by a kept module
        if path in files and any(Path(path).name in (ROOT / k).read_text() for k in kept if k.endswith(".py")):
            kept.setdefault(path, "loaded by file path (spec_from_file_location) by a kept module")
    return dict(kept=dict(sorted(kept.items())), dropped_tests=dict(sorted(dropped_tests.items())),
                dropped_suite_entries=dropped_suite_entries(set(kept)), dropped_data=dict(sorted(dropped_data.items())))


def dropped_suite_entries(kept: set) -> dict:
    "{suite entry: why} for every ``tests/run_suite.py`` entry naming a test or tool file the cut does not carry."
    from tests import run_suite

    out = {}
    for name, spec in run_suite.SUITE.items():
        argv = [str(a) for a in spec.get("argv", ())]
        files = [a for a in argv if a.endswith(".py")]
        missing = [f for f in files if f not in kept]
        robots = [b for a, b in zip(argv, argv[1:]) if a == "--robot" and f"realm/config/robots/{b}.yaml" not in kept]
        if missing:
            out[name] = f"runs {missing[0]}, not in the cut"
        elif robots:
            out[name] = f"runs --robot {robots[0]}, whose settings the cut leaves out"
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------
# documents
# ------------------------------------------------------------------------------------------------
def _blocks(text: str) -> list:
    "Markdown split into blocks: a fenced code block, a table, a list item with its continuation, or a paragraph."
    blocks, current, fence = [], [], False
    for line in text.splitlines():
        if line.startswith("```"):
            current.append(line)
            if fence:
                blocks.append(current)
                current = []
            fence = not fence
            continue
        if fence:
            current.append(line)
            continue
        starts = (not line.strip() or line.startswith("#") or re.match(r"\s*[-*] |\s*\d+\. ", line)
                  or (line.startswith("|") and not (current and current[-1].startswith("|"))))
        if starts and current:
            blocks.append(current)
            current = []
        if line.strip():
            current.append(line)
        elif not current:
            blocks.append([""])
    if current:
        blocks.append(current)
    return blocks


def droid_markdown(text: str, pages: set, files: set, page_dir="wiki") -> str:
    """A wiki page for the DROID cut: a section whose heading names a shared robot leaves with its subsections; a
    table row, list item, paragraph or code block that names one leaves; a link to a page or file the cut does not
    carry becomes its text; internal hosts and paths are masked."""
    out, skip_level = [], None
    for block in _blocks(text):
        head = block[0]
        heading = re.match(r"(#+) ", head) if not head.startswith("```") else None
        if heading:
            level = len(heading.group(1))
            if skip_level is not None and level > skip_level:
                continue
            skip_level = level if SHARED_WORDS.search(head) and level > 1 else None
            if skip_level is not None:
                continue
        elif skip_level is not None:
            continue
        if head.startswith("|"):
            block = _droid_table(block)
        elif _foreign(" ".join(block)) and not heading:
            continue
        out.extend(_relink(line, pages, files, page_dir) for line in block)
    text = "\n".join(_drop_empty_sections(out))
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return INTERNAL.sub("(internal)", text)


def _heading_level(line: str):
    "The level of a Markdown heading line, else None (a line inside a code fence is never one: see the caller)."
    match = re.match(r"(#+) ", line)
    return len(match.group(1)) if match else None


def _drop_empty_sections(lines: list) -> list:
    """``lines`` without the headings whose section the cut emptied: a heading followed (blank lines aside) only by a
    heading of its own or a higher level, or by the end of the page. Lines inside code fences are content."""
    while True:
        kinds, fence = [], False
        for line in lines:
            if line.startswith("```"):
                fence = not fence
                kinds.append("content")
            elif fence or not line.strip():
                kinds.append("content" if fence else "blank")
            else:
                level = _heading_level(line)
                kinds.append(level if level and level > 1 else "content")
        drop = set()
        for i, kind in enumerate(kinds):
            if not isinstance(kind, int):
                continue
            following = next((k for k in kinds[i + 1:] if k != "blank"), None)
            if following is None or (isinstance(following, int) and following <= kind):
                drop.add(i)
        if not drop:
            return lines
        lines = [line for i, line in enumerate(lines) if i not in drop]


def _foreign(text: str) -> bool:
    """Whether doc text (link targets aside: a dangling one becomes its label) names a shared robot or gripper, or
    the source cluster's paths and wrappers."""
    text = re.sub(r"\]\([^)\s]*\)", "]", text)
    return bool(SHARED_WORDS.search(text) or INTERNAL.search(text) or INTERNAL_TEXT.search(text))


def _cells(row: str) -> list:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _droid_table(rows: list) -> list:
    "A Markdown table without its columns headed by a shared robot or engine and its rows naming one; [] when empty."
    header = _cells(rows[0])
    keep = [k for k, cell in enumerate(header) if not SHARED_WORDS.search(cell)]
    if not keep:
        return []
    body = [row for row in rows[2:] if not _foreign(" ".join(_cells(row)[k] for k in keep if k < len(_cells(row))))]
    if not body:
        return []
    def line(cells):
        return "| " + " | ".join(cells[k] if k < len(cells) else "" for k in keep) + " |"
    return [line(header), line(_cells(rows[1])) if len(rows) > 1 else "", *(line(_cells(r)) for r in body)]


def _relink(line: str, pages: set, files: set, page_dir: str) -> str:
    def link(match):
        label, target = match.group(1), match.group(2)
        if re.match(r"[a-z]+:", target) or target.startswith("#"):
            return match.group(0)
        path = target.split("#", 1)[0]
        resolved = os.path.normpath(os.path.join(page_dir, path)) if path else None
        if resolved is None or resolved in files or resolved in pages:
            return match.group(0)
        return label

    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)", link, line)


def ledger_rows(text: str) -> list:
    "The release ledger's gate rows: [{gate, proves, commit, verdict, date}]."
    rows = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[0] not in ("Gate", "---") and not set(cells[0]) <= {"-"}:
            rows.append(dict(gate=cells[0], proves=cells[1], commit=cells[2], verdict=cells[5], date=cells[6]))
    return rows


#: The ledger's closed verdict states (``LEDGER``, "Verdicts"): pass, flag-stated, not_applicable, refused. A verdict
#: is closed when it starts with one (bold marks ignored) and carries no :data:`OPEN_VERDICT` marker.
CLOSED_VERDICT = re.compile(r"^(?:pass|PhysX pass|done|closed|measured|stated|mechanism stated|below bar, stated|"
                            r"retraction recorded|not_applicable|refused|lifted|skipped\b.*\bby the maintainer)\b")
#: What keeps a verdict open whatever it starts with: an open half, an exception, an owed or pending item, a
#: suspension, a deferral.
OPEN_VERDICT = re.compile(r"^open\b|\bhalf open\b|\bpass except\b|\bowed\b|\bpending\b|\bsuspended\b|\bin progress\b|"
                          r"\bblocker\b|\bfrom R8\b")


#: Markdown emphasis marks (bold / italic asterisks, bold underscores); a single ``_`` is part of a word.
EMPHASIS = re.compile(r"\*+|(?<!\w)__|__(?!\w)")


def verdict_closed(verdict: str) -> bool:
    """Whether a ledger verdict is in a closed state (:data:`CLOSED_VERDICT`, no :data:`OPEN_VERDICT` marker), read
    with its Markdown emphasis stripped (``**open**``, ``*open*`` and ``__open__`` are open)."""
    plain = EMPHASIS.sub("", verdict).strip()
    return bool(CLOSED_VERDICT.match(plain)) and not OPEN_VERDICT.search(plain)


def open_rows(ledger_text: str) -> list:
    "The ledger's gate rows whose verdict is not closed (:func:`verdict_closed`), blank verdicts included."
    return [r for r in ledger_rows(ledger_text) if not verdict_closed(r["verdict"])]


def _clean(text: str) -> str:
    "A ledger cell for the release notes: its clauses that name a shared robot leave; internal paths are masked."
    clauses = [c for c in re.split(r"(?<=[;.])\s+", text) if not SHARED_WORDS.search(c)]
    return INTERNAL.sub("(internal)", " ".join(clauses)).replace("|", "/").strip() or "-"


RELEASE_NOTES_HEAD = """# Release notes: REALM {version} (DROID)

REALM {version} is the DROID part of the REALM 2.x line, cut as its own release: the Franka Panda with the Robotiq
2F-85 gripper on the ten REALM10 twin tasks (`REALM_DROID10_TWIN`, drawers included) under the 17 settings, on Isaac
Sim PhysX + Kit RTX (the default) and Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`).

**Validation.** This release was validated with scripted probes and references only; no trained policy was evaluated
on this version. Physics, control, scene settings and scoring were checked with host audits and GPU probes listed in
the gate table below; policy success rates on this version are not established.

## Behaviour kept from 1.x

- `SB-NOUN` on `put_banana_into_box` and `stack_cubes` draws one layout: each scene has one distractor that can be
  promoted to the main object, so the setting has one variant. This is 1.x behaviour.
- The drawers' `V-VIEW` (`open_drawer`, `close_drawer`) is the one pinned 1.x camera pair: one variant. This is 1.x
  behaviour.
- `open_drawer`'s `TOUCH_AND_MOVE_JOINT` stage is earned by touching the handle; it does not require joint motion.
  This is the 1.x rule.
- The plans record the version: results of {version} are a condition of their own, not comparable with other
  versions ([Reproducibility](Reproducibility.md)).

## Robot model

- The simulated Franka (Isaac Sim 6.2 `franka.usd`) models every link as a point mass at its joint origin (inertia
  about 1e-6 kg m^2); robot gravity is disabled; the wrist keeps the Franka hand body (0.558 kg) under the Robotiq
  2F-85, which the real DROID arm does not carry. Joint control compensates the Coriolis term of the identified Panda
  model, not of these links ([Known issues](Known-Issues.md)).

## Known limitations on Newton + OVRTX

PhysX + Kit RTX gates this release; Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`) is reported beside it and is
not gated. What the gate table below and [Known issues](Known-Issues.md) state for it:

- `put_banana_into_box` cannot be done on Newton yet: in the hand probe the pads hold the banana at 40-52 N and it
  still slips out (0/16 carried at both grasps tried; PhysX carries 14/16). The cause is not explained (gate R2.4).
- `open_drawer`: a sweep across the drawer front drags the drawer 13-15 % open on Newton and earns OPEN_JOINT_SMALL
  in 16/16 envs; on PhysX the same sweep earns nothing beyond touch. A stated property: the engines differ in path
  (gate R1.6).
- Gripper: Newton's five Robotiq followers track the leader `finger_joint` through a soft equality; they briefly
  reach 1.27-1.55x the leader's 1.6 rad/s cap, for at most 8 steps (16.7 ms), and track it to 12.9 mrad. Stated,
  not a defect (gate R3.3).
- Determinism: DROID cannot run `--deterministic` on Newton (more than 60 degrees of freedom). Same-seed Newton runs
  differ in the open gripper's closure by up to 7.6e-4 of its range and in the arm joints by up to 6e-6 rad; no
  scoring input moved (gate R2.6).
- Rendering: OVRTX frames are darker than Kit RTX's at the same state, on every channel: by 8.2-43.2 grey levels over
  ten Default pairs (step-0 frames of external_0 and the wrist) and 27.5-41.4 on external_1 (gate R3.6; stated, not
  gated).
- `V-LIGHT`: OVRTX 0.7, the renderer of the release image, authors no ambient term on its render products, so on
  Newton + OVRTX the draw scales the scene's lights and dome only; on Kit RTX it also scales the ambient term.
- The scripted references' Newton column comes from the release run (the R5.3 task rows).

{changes}## Gates

Generated from the release ledger at the cut. A gate is closed when its verdict is pass, flag-stated (a property or
shortfall stated with its numbers), not_applicable or refused; the gates under "Open at the cut" were not closed when
this tree was cut.

| Gate | What it proves | Verdict | Date |
|---|---|---|---|
"""


#: The ledger section whose items the release notes carry as "Changes from 1.x" (what a user of 1.x reads first).
CHANGE_LIST_HEADING = "## 1.x to 1.5 change list"


def change_list(ledger_text: str) -> list:
    """The items of the ledger's :data:`CHANGE_LIST_HEADING` section, each on one line, through :func:`_clean`'s
    rule (a clause naming a shared robot leaves; internal paths are masked); [] when the ledger has no such section."""
    items, inside = [], False
    for line in ledger_text.splitlines():
        if line.startswith("## "):
            inside = line.startswith(CHANGE_LIST_HEADING)
            continue
        if not inside or not line.strip():
            continue
        if line.startswith("- "):
            items.append(line[2:].strip())
        elif items:
            items[-1] += " " + line.strip()
    return [cleaned for cleaned in (_clean(item) for item in items) if cleaned != "-"]


def release_notes(ledger_text: str, version: str) -> str:
    items = change_list(ledger_text)
    changes = ("## Changes from 1.x\n\n" + "".join(f"- {item}\n" for item in items) + "\n") if items else ""
    rows = [r for r in ledger_rows(ledger_text) if not r["gate"].startswith("R6")]
    table = "\n".join(f"| {r['gate']} | {_clean(r['proves'])} | {_clean(r['verdict'])} | {r['date'] or '-'} |"
                      for r in rows)
    open_gates = [r["gate"] for r in rows if not verdict_closed(r["verdict"])]
    tail = ("\n\n## Open at the cut\n\n" + ", ".join(f"`{g}`" for g in open_gates) + "\n") if open_gates else "\n"
    return RELEASE_NOTES_HEAD.format(version=version, changes=changes) + table + tail


README = """# REALM {version}: the DROID release

REALM is a simulation benchmark for generalization in robotic manipulation. A policy runs seeded table-top tasks
under **17 settings** (the unperturbed `Default` and 16 visual, semantic and behavioural perturbations), and the
report gives its success rate per (task, setting) cell. REALM {version} is the DROID release: the Franka Panda with a
Robotiq 2F-85 gripper on Isaac Lab 3.0.0 (Isaac Sim 6.2) with NVIDIA SimReady objects.

This release was validated with scripted probes and references only; no trained policy was evaluated on this
version ([Release notes](wiki/Release-Notes.md)).

> [!WARNING]
> **Results are not comparable with the paper.** The paper's numbers were produced on the 1.x line, with different
> physics, rendering, assets and stages ([Reproducibility](wiki/Reproducibility.md)).

> [!NOTE]
> **Licences.** This release is MIT-licensed code plus REALM's own assets and scans under CC-BY-4.0, with the
> third-party terms listed under Licensing. The DROID robot is NVIDIA Isaac Sim's Nucleus `franka.usd` (Robotiq_2F_85
> variant), fetched at install under NVIDIA's Isaac Sim asset terms and not redistributed by REALM ([Install and
> run](#install-and-run)); the four V-BG rooms are fetched at install under the same terms.
> The release contains no non-commercial file.

| | |
|---|---|
| **Benchmark** | The DROID twin suite (`REALM_DROID10_TWIN`): {tasks} tasks x {kinds} settings |
| **Robot** | DROID: Franka Panda + Robotiq 2F-85; joint, absolute or delta end-effector control |
| **Engines** | Isaac Sim PhysX + Kit RTX (default) · Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`) |
| **Policies** | openpi checkpoints over websocket, DreamZero, and a no-server debug policy |

<p align="center"><img src="images/readme_twins.jpg" alt="The DROID twin tasks" width="100%"></p>

## The tasks

Every task is scored by a ladder of stages; `binary_SR` is 1 when the last stage holds
([Task catalogue](wiki/Tasks.md)).

| ID | Task | Skill | Instruction |
|---:|---|---|---|
{task_rows}

## The 17 settings

One setting applies per cell. Every random draw is made at plan time from a seeded stream (default seed 1234), so a
cell's scenes are the same on every host and engine. Perturbations change the scene specification, never the
simulator: {kind_list}. Ranges, refused cells and sampling rules:
[Scenes and perturbations](wiki/Tasks-and-Perturbations.md).

<p align="center"><img src="images/readme_perturbations.jpg" alt="put_banana_into_box under the settings" width="100%"></p>

## Install and run

A Linux host with an NVIDIA GPU and Docker or Apptainer runs the simulation; [uv](https://docs.astral.sh/uv/) runs
the host tools.

```sh
uv sync --locked
./setup.sh --docker                                  # or: ./setup.sh --apptainer --sif-path /path/to/realm.sif
./setup.sh --assets --data-path /path/to/realm/data  # SimReady catalogue
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none \\
  --task_id 0 --perturbation_id 0 --repeats 1 --max_steps 20 \\
  --model_type debug --model_name debug --port 0 --experiment_name first --log_dir /logs
```

The DROID robot file is Isaac Sim's Nucleus `franka.usd` (variant `Gripper=Robotiq_2F_85`), used under NVIDIA's
Isaac Sim asset terms and not redistributed by REALM; `setup.sh --assets` does not download it. On a node with network
access Isaac Lab opens it from NVIDIA's asset server (`ISAAC_NUCLEUS_DIR`). For offline nodes, fetch it once from a
node with network access: `scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus`
mirrors `franka.usd` and every USD, MDL and texture file it references, with a SHA-256 manifest, into
`$REALM_DATA_PATH/realm_assets/nucleus`. When that manifest is present, the container entrypoint sets
`REALM_NUCLEUS_DIR` to the mirror and the robot loads from it. Add `--verify-only` to check the mirror: it exits with
`DROID asset mirror missing or changed: [...]` when it is absent or a file differs. REALM keeps no other copy and runs no
check before launch, so on an offline node without the mirror the simulator fails to open the remote `franka.usd`
when it spawns the robot.

[Installation](wiki/Installation.md), [Quickstart](wiki/Quick-Start.md), [Docker and Apptainer](wiki/Containers.md).
`uv run make check` runs the host checks.

## Documentation

- [Installation](wiki/Installation.md), [Quickstart](wiki/Quick-Start.md), [Docker and Apptainer](wiki/Containers.md)
- [Task catalogue](wiki/Tasks.md), [Scenes and perturbations](wiki/Tasks-and-Perturbations.md),
  [Control modes](wiki/Control-Modes.md), [Result columns](wiki/Result-Columns.md)
- [Known issues](wiki/Known-Issues.md), [Reproducibility](wiki/Reproducibility.md),
  [Release notes](wiki/Release-Notes.md)

{licensing}
## Citation

If you use REALM, please cite:

```bibtex
@article{{sedlacek2025realm,
         title={{REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation}},
         author={{{authors}}},
         journal = {{arXiv preprint arXiv:2512.19562}},
         year={{2025}}
}}
```
"""


def readme(source_readme: str, version: str) -> str:
    from realm.config.io import load_yaml
    from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS

    rows = []
    for k, task in enumerate(SUPPORTED_TASKS):
        cfg = load_yaml((ROOT / f"realm/config/tasks/REALM_DROID10_TWIN/{task}/default.yaml").read_text())
        rows.append(f"| {k} | `{task}` | {cfg['task_type']} | {cfg['instruction']} |")
    licensing = re.search(r"^## Licensing and acknowledgments\n.*?(?=^## )", source_readme, re.S | re.M)
    licensing = licensing and licensing.group(0)
    citation = load_yaml((ROOT / "CITATION.cff").read_text())
    authors = " and ".join(f"{a['given-names']} {a['family-names']}" for a in citation["authors"])
    return README.format(version=version, tasks=len(SUPPORTED_TASKS), kinds=len(SUPPORTED_PERTURBATIONS),
                         task_rows="\n".join(rows), kind_list=", ".join(f"`{k}`" for k in SUPPORTED_PERTURBATIONS),
                         licensing=licensing or "", authors=authors)


HOME = """# REALM {version} user guide (DROID)

{links}
"""


def documents(files: set, version: str) -> dict:
    "{path: text} of the README, the wiki subset, its home page and the release notes."
    pages = {f"wiki/{p}.md" for p in WIKI_PAGES} | {"wiki/Release-Notes.md", "wiki/Home.md"}
    out = {f"wiki/{page}.md": droid_markdown((ROOT / f"wiki/{page}.md").read_text(), pages, files)
           for page in WIKI_PAGES}
    # the ledger's cells link wiki pages the cut may not carry: those links keep their label only
    notes = release_notes((ROOT / LEDGER).read_text(), version)
    out["wiki/Release-Notes.md"] = "".join(_relink(line, pages, files, "wiki")
                                           for line in notes.splitlines(keepends=True))
    titles = {p: (ROOT / f"wiki/{p}.md").read_text().splitlines()[0].lstrip("# ").strip() for p in WIKI_PAGES}
    links = "\n".join(f"- [{titles[p]}]({p}.md)" for p in WIKI_PAGES) + "\n- [Release notes](Release-Notes.md)"
    out["wiki/Home.md"] = HOME.format(version=version, links=links)
    out["README.md"] = _relink_text(readme((ROOT / "README.md").read_text(), version), pages, files)
    clone = f"git clone {CLONE_URL}\n\\g<1>{CLONE_URL.rsplit('/', 1)[1].removesuffix('.git')}"
    return {path: mark_full_repository(CLONE.sub(clone, text), files) for path, text in out.items()}


#: A shell line that changes into another checkout (``cd openpi``): the rest of its code block runs there.
CD_ELSEWHERE = re.compile(r"(?:^|&&|;)\s*cd\s+(?![.$/~])[\w.-]+")


def doc_lines(text: str, code=False):
    """(line, kind) per line of a document: ``prose``, ``code`` (a fence, or every line when ``code``: a shell
    script) or ``elsewhere`` (code after a ``cd`` into another checkout, up to the end of its block)."""
    fence = elsewhere = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence, elsewhere = not fence, False
            yield line, "code"
            continue
        if (code or fence) and CD_ELSEWHERE.search(line):
            elsewhere = True
        yield line, "elsewhere" if elsewhere else "code" if code or fence else "prose"


def doc_references(line: str) -> list:
    """(name, candidate tree paths, end) of every command or code file ``line`` names: ``-m <module>`` (its module
    file or package ``__main__``) and code-file paths; ``end``: where a mark goes (after the enclosing code span)."""
    spans = [(m.start(), m.end()) for m in re.finditer(r"`[^`]*`", line)]

    def after(end):
        return next((e for s, e in spans if s < end <= e), end)

    out = []
    for match in DOC_MODULE.finditer(line):
        base = match.group(1).replace(".", "/")
        out.append((match.group(1), (f"{base}.py", f"{base}/__main__.py"), after(match.end(1))))
    out.extend((m.group(1), (m.group(1),), after(m.end(1))) for m in DOC_PATH.finditer(line))
    return out


def is_marked(line: str, end: int, kind: str) -> bool:
    """Whether the reference ending at ``end`` needs no file of the tree: marked as running in the full repository
    (a code line by its trailing comment), or another checkout's (``elsewhere``)."""
    if kind == "elsewhere":
        return True
    if kind == "code":
        return line.rstrip().endswith(FULL_REPOSITORY_COMMENT)
    return line[end:].startswith(" " + FULL_REPOSITORY_MARK)


def mark_full_repository(text: str, files: set) -> str:
    """``text`` with :data:`FULL_REPOSITORY_MARK` after every reference to a :data:`FULL_REPOSITORY` tool the cut
    (``files``) does not carry; a code line gets :data:`FULL_REPOSITORY_COMMENT` at its end instead."""
    out = []
    for line, kind in doc_lines(text):
        refs = [r for r in doc_references(line) if not any(c in files for c in r[1])
                and any(c in FULL_REPOSITORY and (ROOT / c).is_file() for c in r[1])
                and not is_marked(line, r[2], kind)]
        if kind == "code" and refs:
            line = f"{line.rstrip()}  {FULL_REPOSITORY_COMMENT}"
        else:
            for end in sorted({end for _, _, end in refs}, reverse=True):
                line = f"{line[:end]} {FULL_REPOSITORY_MARK}{line[end:]}"
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def _relink_text(text, pages, files):
    return mask_internal("\n".join(_relink(line, pages, files, ".") for line in text.splitlines()), "README.md") + "\n"


def citation(text: str, version: str) -> str:
    "``CITATION.cff`` at the release version (CFF 1.2.0)."
    text = re.sub(r"^cff-version: .*$", "cff-version: 1.2.0", text, flags=re.M)
    return re.sub(r"^version: .*$", f"version: {version}", text, flags=re.M)


def planned_isaac_assets() -> list:
    """The Isaac release assets a DROID plan can draw, relative to the release root (``Isaac/...``): the V-BG rooms
    (``realm.config.shared.BACKGROUND_ROOMS``, the rooms the planner draws from, as ``realm.sim.rooms`` places them)
    and any Isaac source of a drawable object row (:func:`planned_object_rows`). The cut's registry fetch and its
    ``realm validate --assets`` take exactly these (``drawable_rows.json`` ``isaac``); nothing is named here."""
    from realm.config.shared import BACKGROUND_ROOMS
    from realm.sim.rooms import ROOMS

    isaac_root = "assets/third_party/isaac/"
    out = set()
    for room in BACKGROUND_ROOMS:
        usd = str(ROOMS[room]["usd"])
        out.add(usd.split(isaac_root, 1)[1])
    for row in planned_object_rows().values():
        source = str((row or {}).get("source") or "")
        if source.startswith(isaac_root):
            out.add(source[len(isaac_root):])
        elif source.startswith(BASE_ISAAC_URL):
            out.add(source[len(BASE_ISAAC_URL):])
    return sorted(out)


#: The Isaac release's public root an object-list ``source`` may name (``realm.assets.isaac.BASE``).
BASE_ISAAC_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/"
#: The provenance of each file the Nucleus mirror downloads (one row per file of realm.assets.nucleus.CLOSURE).
NUCLEUS_LICENCE = "NVIDIA Isaac Sim Additional Software and Materials License (fetch-only; not redistributed)"


def nucleus_rows() -> list:
    "MANIFEST.csv rows (lists) for every file of the DROID robot's Nucleus closure (``realm.assets.nucleus``)."
    from realm.assets.nucleus import closure

    return [[f"nucleus {rel}", f"nucleus/{rel}", "NVIDIA Isaac Sim asset release (the image's ISAAC_NUCLEUS_DIR)",
             f"ISAAC_NUCLEUS_DIR/{rel} (sha256 {sha})", NUCLEUS_LICENCE, "none", "DROID robot (Franka + Robotiq 2F-85)"]
            for rel, sha in sorted(closure().items())]


def droid_fetched_assets() -> tuple:
    """(paths, hdri names) the DROID cut can fetch: the census's fetched assets (relative to ``${REALM_ASSET_ROOT}``:
    the planned objects, the twin room proxies and furniture), the Isaac assets the fetch step downloads
    (:func:`planned_isaac_assets`: the V-BG rooms), the HDRIs it downloads and the ``hdri:`` panoramas the twin stages name."""
    from realm.assets.registry_fetch import DEFAULT_HDRIS
    from realm.config.io import load_yaml

    census = load_yaml((ROOT / "tooling/release/droid_manifest.yaml").read_text())
    paths = {p.split("${REALM_ASSET_ROOT}/", 1)[1] for p in census["fetched_assets"] if "${REALM_ASSET_ROOT}/" in p}
    paths |= {f"assets/third_party/isaac/{rel}" for rel in planned_isaac_assets()}
    names = set(DEFAULT_HDRIS) | {name for stage in (ROOT / "realm/config/stages").glob("twin_*.yaml")
                                  for name in re.findall(r"\bhdri:(\w+)", stage.read_text())}
    return frozenset(paths), frozenset(names)


def asset_manifest(text: str, kept) -> str:
    """The asset provenance table's rows for what the DROID cut ships or fetches, verbatim: a row stays when its path
    (up to a ``;`` or a space; a glob such as ``twins/*/*.usda`` matches) names a file of ``kept`` or an asset the cut
    fetches, or it is the ``hdri <name>`` row of an HDRI the cut fetches (:func:`droid_fetched_assets`). A row for a
    shared robot or gripper, one whose source is a local copy on the source cluster, or one no DROID plan can fetch
    (e.g. an HDRI only the shared robots use) leaves."""
    import csv

    paths, names = droid_fetched_assets()
    targets = set(kept) | paths
    lines = text.splitlines(keepends=True)

    def used(line):
        row = next(csv.reader([line]))
        if len(row) < 2:
            return False
        head = re.split(r"[;\s]", row[1].strip(), maxsplit=1)[0]
        if head and any(fnmatchcase(target, head) for target in targets):
            return True
        return row[0].startswith("hdri ") and row[0][len("hdri "):] in names

    import io

    nucleus = io.StringIO()
    csv.writer(nucleus, lineterminator="\n").writerows(nucleus_rows())
    return lines[0] + "".join(line for line in lines[1:] if not SHARED_WORDS.search(line.split(",", 1)[0] + " "
                                                                                     + line.rsplit(",", 1)[-1])
                              and not INTERNAL_TEXT.search(line) and used(line)) + nucleus.getvalue()


ENGINES_CUT = """# The evaluation engines this tree carries: robot data read by realm.robots.registry. This is the DROID release:
# DROID's engine (realm.eval) only, so every --robot name is a DROID settings file (realm/config/robots/).
shared: null
# The simulation presets this tree carries (realm.sim.presets.PRESETS, --sim_preset): Isaac Sim PhysX + Kit RTX
# (physx, the default) and Newton MuJoCo-Warp (newton with OVRTX, smoke with the Warp renderer); Isaac Lab builds
# each one's physics config.
presets:
  newton: null
  physx: null
  smoke: null
"""


def host_paths(text: str) -> str:
    "``realm/config/host_paths.yaml`` with every root null: its comments verbatim, no source-cluster path."
    return "".join(re.sub(r"^(\w+):.*$", r"\1: null", line) for line in text.splitlines(keepends=True))


# ------------------------------------------------------------------------------------------------
# write and hash
# ------------------------------------------------------------------------------------------------
#: What running inside a tree adds to it (a virtualenv, outputs, caches): not part of the tree.
NOT_TREE = frozenset({".venv", "tmp", "__pycache__", ".ruff_cache", ".pytest_cache"})


#: A REALM module the container recipes import, by its top-level package: the committed directory it lives under.
RECIPE_PACKAGES = {"realm": "", "realm_policy_clients": "packages/realm-policy-clients/src/",
                   "openpi_client": "packages/openpi-client/src/"}
RECIPE_TEST = re.compile(r"/app/(tests/[\w.-]+\.py)(?:::\w+)?")


def _recipe_module_kept(dotted: str, kept) -> bool:
    "Whether a module a recipe imports is carried by the cut (modules outside REALM's packages always are)."
    top = dotted.split(".")[0]
    if top not in RECIPE_PACKAGES:
        return True
    base = RECIPE_PACKAGES[top] + dotted.replace(".", "/")
    return f"{base}.py" in kept or f"{base}/__init__.py" in kept


def container_recipe(text: str, kept) -> str:
    """A container recipe whose build-time checks name only what the cut carries: a test file (``/app/tests/...``)
    or an ``import`` of a REALM module the cut leaves out is dropped, with the line when nothing else is left."""
    out = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n")
        stripped = body.strip()
        if stripped.startswith("import ") and "(" not in stripped:
            names = [name.strip() for name in stripped[len("import "):].split(",")]
            left = [name for name in names if _recipe_module_kept(name.split(" as ")[0].strip(), kept)]
            if left != names:
                if not left:
                    continue
                body = body[:len(body) - len(body.lstrip())] + "import " + ", ".join(left)
        elif RECIPE_TEST.search(body):
            narrowed = RECIPE_TEST.sub(lambda m: m.group(0) if m.group(1) in kept else "", body)
            if narrowed != body:
                if not narrowed.replace("\\", "").strip():
                    continue
                body = re.sub(r"(?<=\S)  +", " ", narrowed)
        out.append(body + line[len(line.rstrip("\n")):])
    return "".join(out)


def tree_files(root: Path) -> list:
    "The tree's files (relative, sorted), without :data:`NOT_TREE`."
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and not NOT_TREE & set(p.relative_to(root).parts))


def tree_hash(root: Path) -> str:
    "sha256 over every file's relative path, mode (executable or not) and bytes, in path order."
    digest = hashlib.sha256()
    for rel in tree_files(root):
        path = Path(root) / rel
        digest.update(f"{rel}\0{'x' if os.access(path, os.X_OK) else '-'}\0".encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def cut(out: Path, *, allow_dirty=False, repin=True) -> dict:
    "Write the tree to ``out`` (replaced); its summary: commit, file count, tree hash, what was dropped."
    out = Path(out).resolve()
    if not out.is_relative_to(ROOT / "tmp"):
        raise ValueError(f"the cut is written under {ROOT / 'tmp'} only (gitignored, never pushed), not {out}")
    changed = dirty()
    if changed and not allow_dirty:
        raise RuntimeError(f"the checkout differs from HEAD ({len(changed)} paths, e.g. {changed[0]}); commit first "
                           "or pass --allow-dirty (the cut then is not the commit's)")
    files = committed()
    selection = select(set(files))
    docs = documents(set(selection["kept"]) | set(WRITTEN), RELEASE_VERSION)
    if out.exists():
        shutil.rmtree(out)
    for path in selection["kept"]:
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, target)
        os.chmod(target, 0o755 if files.get(path) == "100755" else 0o644)
    written = dict(docs)
    written["VERSION"] = RELEASE_VERSION + "\n"
    written["realm/config/engines.yaml"] = ENGINES_CUT
    written[HOST_PATHS] = host_paths((ROOT / HOST_PATHS).read_text())
    written["CITATION.cff"] = citation((ROOT / "CITATION.cff").read_text(), RELEASE_VERSION)
    written[".gitignore"] = "".join(line for line in (ROOT / ".gitignore").read_text().splitlines(keepends=True)
                                    if not INTERNAL.search(line))
    written[ASSET_MANIFEST] = asset_manifest((ROOT / ASSET_MANIFEST).read_text(), set(selection["kept"]))
    written[DRAWABLE_ROWS] = json.dumps(dict(
        why="the object-list rows a DROID plan can draw (tooling/release/cut_droid.py planned_object_rows); "
            "realm validate --assets checks these", rows=sorted(planned_object_rows()),
        isaac=planned_isaac_assets()), indent=1) + "\n"
    for recipe in CONTAINER_RECIPES:
        written[recipe] = container_recipe((ROOT / recipe).read_text(), set(selection["kept"]))
    commit = git("rev-parse", "HEAD").strip()
    kept = dict(selection["kept"], **{p: "written by tooling/release/cut_droid.py" for p in WRITTEN})
    def masked(table):
        return {path: INTERNAL.sub("(internal)", why) for path, why in table.items()}

    manifest = dict(version=RELEASE_VERSION, source_commit=commit, dirty=bool(changed),
                    kept=masked(dict(sorted(kept.items()))), dropped_tests=masked(selection["dropped_tests"]),
                    dropped_suite_entries=masked(selection["dropped_suite_entries"]),
                    dropped_data=selection["dropped_data"])
    written["CUT_MANIFEST.json"] = json.dumps(manifest, indent=1, sort_keys=False) + "\n"
    for path, text in written.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        os.chmod(target, 0o644)
    if repin:
        repin_goldens(out)
    return dict(commit=commit, dirty=bool(changed), files=len(tree_files(out)),
                tree_hash=tree_hash(out), dropped_tests=len(selection["dropped_tests"]),
                dropped_suite_entries=len(selection["dropped_suite_entries"]))


#: Pins of the cut that hold plan hashes, which record the version: (pinned file, the command that rewrites it in
#: the cut). R2.1's delivery reference has only its plan hashes rewritten: its declared rows need pxr, which the cut
#: cannot assume.
DELIVERY_REFERENCE = "tests/golden/r15_delivery_declared.json"
REPIN = (("tests/test_plan_golden.py", ("tests/test_plan_golden.py", "--update")),
         ("tests/test_driver_replay.py", ("tests/test_driver_replay.py", "--update")),
         ("tests/test_scene_build_order.py", ("tests/test_scene_build_order.py", "--write")),
         (DELIVERY_REFERENCE, ("-m", "tooling.physics.delivery_compare", "repin", "--json", DELIVERY_REFERENCE)))


def cut_environment(out: Path) -> dict:
    "The environment a command runs with inside the cut: its own tree first on the path, the suite's host settings."
    from tests.conftest import host_environment

    env = host_environment(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(out), *(str(out / p) for p in (
        "packages/openpi-client/src", "packages/realm-policy-clients/src", "packages/openpi-batch-server/src"))])
    env.pop("VIRTUAL_ENV", None)
    return env


def repin_goldens(out: Path):
    for pinned, argv in REPIN:
        if (out / pinned).is_file():
            subprocess.run([sys.executable, *argv], cwd=out, env=cut_environment(out), check=True,
                           capture_output=True, text=True)
    for cache in out.rglob("__pycache__"):
        shutil.rmtree(cache)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--no-repin", action="store_true", help="leave the plan golden as committed (tests only)")
    args = parser.parse_args(argv)
    summary = cut(args.out, allow_dirty=args.allow_dirty, repin=not args.no_repin)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
