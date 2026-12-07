"""R7.3: the host gates of a written DROID cut (``tooling/release/cut_droid.py``), run on the tree itself.

    uv run python -m tooling.release.cut_gates [--tree tmp/r15/cut] [--make-check] [--plans N] [--final]
        [--docs-only-since F] [--out report.json]

Each gate returns ``dict(ok, hits | rows, ...)``; the report is one JSON object, one key per gate:

- ``imports``: every import (module and function scope, ``importlib.import_module`` constants) of every ``.py`` in
  the tree that names one of the tree's own packages resolves to a file of the tree, and every ``.py`` is listed in
  ``CUT_MANIFEST.json``: a shared-robot import (``realm.robots.manipulators``, ``realm.shared_eval``, ...) fails.
- ``internal``: no internal path (``/mnt/``, lustre, home directories), cluster host name, user name, Slurm job id,
  e-mail address or token in any text file of the tree, and no bare six-digit number (a job id's form) in a page
  (``.md``) unless :data:`PAGE_NUMBERS` lists it with its reason; every hit with its file and line. Plus ``mnt``: the bytes
  ``/mnt/`` in no file of the tree at all, text or binary, whatever its suffix (zero hits required).
- ``process``: no page (``.md``) carries planner bookkeeping: ``A-R<n>``, ``Q-R<n>``, ``NOTE <n>``, ``lane A`` / ``B``.
- ``legacy``: no 1.x dataset key or BEHAVIOR-1K name in the tree; a path naming a shared robot or gripper only where
  the cut manifest says why (an import chain or a data rule); no shared-robot word in the DROID docs.
- ``steel``: no file of the tree names the Steel engine, by path or content, case-insensitive. A hit is allowed only
  in a file of :data:`STEEL_MATERIAL` (the metal: a mass or contact class, a material or catalogue name, each with its
  reason), and there only where the line names no engine symbol (:data:`STEEL_ENGINE`).
- ``licences``: a licence for the code (``LICENSE``) and one row per asset the cut can fetch: the SimReady catalogue,
  every object-list row the DROID plans reference, the V-BG rooms and the twins' backgrounds in
  ``custom_assets/bimanual/assets/MANIFEST.csv``, and every source the registry fetch downloads
  (:func:`fetched_licences` over ``realm.assets.registry_fetch.fetch_sources``); and every row that manifest carries (what the cut ships or fetches)
  states a licence, none still to verify or unrecorded. No row carries a NonCommercial or ShareAlike licence, in
  the source tree or in the cut (``CUT_MANIFEST.json``).
- ``commands``: every command (``-m <module>``) or code-file path that a doc (``README.md``, ``wiki/*.md``: the
  release notes from the ledger, Known-Issues, ...) or a shell script of the tree names resolves to a file of the
  tree, unless the reference is marked as running in the full repository (``cut_droid.FULL_REPOSITORY_MARK``, or
  ``cut_droid.FULL_REPOSITORY_COMMENT`` on a code line) or follows a ``cd`` into another checkout in its code block.
- ``citation``: ``CITATION.cff`` names the tree's version, CFF 1.2.0, title, authors and the preprint DOI.
- ``plans`` (R7.5, host half): the cut's plan golden equals this checkout's plans with only ``version`` changed, on
  the first ``--plans`` DROID cells at seed 1234 (0: every DROID cell of the golden).
- ``ledger``: every gate row of the release ledger (``cut_droid.LEDGER`` of this checkout, from which the cut's release
  notes are written) is in a closed state (``cut_droid.verdict_closed``: pass, flag-stated, not_applicable, refused),
  and the R4.6 and R8 rows exist. Informative (``ok`` true, the open rows listed) until ``--final`` makes it blocking.
- ``docs_only`` (``--docs-only-since F``): ``git diff --name-only F..HEAD`` of this checkout touches nothing under
  :data:`CODE_DIRS`: a final head that differs from the frozen commit ``F`` in docs only.
- ``make_check`` (``--make-check``): ``uv run --locked make check`` inside the tree, its summary and the suite
  entries the tree lists that need a GPU or a policy server (not run on the host).
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from tooling.release import cut_droid as C

ROOT = C.ROOT
#: The tree's own top-level packages and where they live (relative to the tree).
PACKAGE_ROOTS = (".", "packages/openpi-client/src", "packages/realm-policy-clients/src",
                 "packages/openpi-batch-server/src")
LOCAL_TOPS = ("realm", "tooling", "tests", "examples", "scripts", "openpi_client", "realm_policy_clients",
              "openpi_batch_server")
TEXT_SUFFIXES = (".py", ".md", ".yaml", ".yml", ".json", ".toml", ".txt", ".sh", ".cfg", ".cff", ".csv", ".def",
                 ".usda", ".lock", ".html", ".js", "")
INTERNAL_PATTERNS = (
    ("internal path", re.compile(r"/mnt/[\w./-]+|\blustre\b|home_lustre|/home/[a-z][\w-]+|/Users/[\w-]+|/scratch/\S+")),
    ("user name", re.compile(r"\bsedlam\w*\b")),
    ("cluster host", re.compile(r"\b(?:l40s|h200|a100|login)-?\d{1,3}\b|\bclara\b|\bkarolina\b|\bciirc\b|\bit4i\b",
                                re.I)),
    ("slurm job id", re.compile(r"\b(?:ALLOC|SLURM_JOB_ID|jobid|job ids?|jobs?|alloc(?:ation)?s?)[ =:#]+\d{5,9}\b",
                                re.I)),
    ("e-mail", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I)),
    ("token", re.compile(r"\b(?:ghp|gho|ghs|github_pat|hf|sk|xox[abprs])[_-][A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16}|"
                         r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?i:(?:api[_-]?key|secret|password|token)\s*[:=]\s*"
                         r"['\"][^'\"\s$<{]{12,}['\"])")),
)
#: A bare six-digit number in a page of the tree (any ``.md``): the form of a Slurm job id, whatever words surround
#: it (the R1.2 ledger row once published "on H200 322716", which the ``job <n>`` pattern missed). Part of a longer
#: number, a decimal, a hash or an identifier is not bare. A page may carry only the numbers of :data:`PAGE_NUMBERS`.
BARE_NUMBER = re.compile(r"(?<![\w.,])\d{6}(?![\w]|[.,]\d)")
#: The six-digit numbers a page may carry, {number: why}. Keep it short; a job id never belongs here.
PAGE_NUMBERS = {
    "900001": "synthetic replay episode 'step' (tooling/robots/arm_replay/synthetic.py EPISODES), R3.1 gate row",
    "900002": "synthetic replay episode 'chirp' (as above)",
    "900003": "synthetic replay episode 'gravity_hold' (as above)",
    "900004": "synthetic replay episode 'joint_limits' (as above)",
    "900005": "synthetic replay episode 'unreachable_ee' (as above)",
    "900006": "synthetic replay episode 'gripper' (as above), R3.1 / R3.3 gate rows",
    "900007": "synthetic replay episode 'unreachable_ee_long' (as above), R3.1 gate row",
    "900008": "synthetic replay episode 900007 through a reachable waypoint (as above), R3.1 gate row",
}
#: Planner bookkeeping that means nothing to a reader of the release: a review answer or question (``A-R12``,
#: ``Q-R26``, a bare ``Q-R``), a planner note (``NOTE 96``) or a GPU lane (``lane A``). No page may carry one.
PROCESS = re.compile(r"\b[AQ]-R(?![A-Za-z])|\bNOTEs? \d+|\b[Ll]anes? [AB]\b")
LEGACY = re.compile(r"behavior[-_ ]?1k|\bb1k\b|BEHAVIOR-1K", re.I)
#: A 1.x object key: ``category/abcdef`` (a lowercase category, a slash, a six-letter model id), as a YAML / JSON key
#: or a quoted value. A model id is random letters, so it is told from a word by its letters (:func:`model_id`).
LEGACY_KEY = re.compile(r"""(?:^\s*|["'])([a-z]+(?:_[a-z]+)*/([a-z]{6}))(?:["']|\s*:)""", re.M)


def model_id(word: str) -> bool:
    "A random six-letter id, not a word: at most one vowel, or four consonants in a row."
    return sum(c in "aeiouy" for c in word) <= 1 or re.search(r"[^aeiouy]{4}", word) is not None
DOCS = re.compile(r"^(?:README\.md|wiki/.*\.md)$")
STEEL = re.compile(r"steel", re.I)
#: Files of the cut whose ``steel`` is the metal, not the engine: {path: why}.
STEEL_MATERIAL = {
    "realm/assets/mass_rule.py": "the steel mass class (density 7850 kg/m^3) and the material words that map to it",
    "realm/assets/contact_material.py": "the steel contact class (friction on clean metal)",
    "realm/config/shared.py": "a mass example: a steel shell",
    "realm/config/objects/mass_classes.yaml": "the steel mass class's nouns (cutlery, tools)",
    "realm/config/objects/plan_masses.yaml": "the steel mass class of the planned objects and their USD material names",
    "realm/config/objects/simready_semantics.yaml": "SimReady catalogue names (drum_steel, pallet_steel_galvanized, ...)",
    "realm/config/twins/source_2x/pick_spoon.yaml": "an instruction: a tool made from stainless steel",
    "tests/golden/collider_snapshot.json": "the steel mass class of snapshotted bodies",
    "tests/golden/r15_delivery_declared.json": "the steel contact class bound to declared bodies (R2.1 reference)",
    "tests/test_mass_rule.py": "the steel mass class",
    "tests/test_sim_mass.py": "the steel mass class",
    "tests/test_contact_material.py": "the steel contact class",
    "tests/test_contact_material_usd.py": "the steel contact class's USD material",
    "tests/test_value_census.py": "the steel mass class of a dummy body",
    "tests/test_builder_decisions.py": "a material name that is not a pad material",
}
#: What names the engine (its modules, preset, physics selector, solver, knobs) even in a :data:`STEEL_MATERIAL` file.
STEEL_ENGINE = re.compile(r"newton_steel|SolverSteel|steel_(?:manager|gravity|settings|preset|active|substeps|"
                          r"overrides)|REALM_STEEL|sim_preset[ =]+['\"]?steel|preset[\"']?\s*[:=]\s*['\"]steel['\"]|"
                          r"(?-i:\bSteel\s+(?:0\.\d|solver|engine|preset))", re.I)


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
tree_files = C.tree_files


def text_of(path: Path):
    if path.suffix not in TEXT_SUFFIXES:
        return None
    data = path.read_bytes()
    if b"\0" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def resolve(tree: Path, dotted: str, near: Path):
    "The tree file ``dotted`` names (a module or a package's ``__init__``, a namespace directory), else None."
    parts = dotted.split(".")
    for root in [tree / r for r in PACKAGE_ROOTS] + [near.parent]:
        base = root.joinpath(*parts)
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
        if base.is_dir() and root == tree:
            return base
    if len(parts) == 1:                  # a test's sys.path entry: the one tooling/**/<name>.py
        found = sorted(tree.glob(f"tooling/**/{parts[0]}.py"))
        if len(found) == 1:
            return found[0]
    return None


def module_imports(tree: Path, path: Path) -> list:
    """(module, names, line) of every import of ``path`` (both scopes; relative ones resolved; ``import_module``
    constants): ``names`` None for ``import module``, else the names of ``from module import ...``."""
    rel = path.relative_to(tree)
    inner = rel
    for root in PACKAGE_ROOTS[1:]:
        if rel.as_posix().startswith(root + "/"):
            inner = path.relative_to(tree / root)
    package = ".".join(inner.parts[:-1])
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            out.extend((alias.name, None, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                pkg = package.split(".") if package else []
                pkg = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                base = ".".join([*pkg, *([base] if base else [])])
            out.append((base, [alias.name for alias in node.names], node.lineno))
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str) and C.BY_NAME.match(node.value)
              and not rel.as_posix().startswith("tests/") and C.M.module_file(node.value) is not None):
            out.append((node.value, None, getattr(node, "lineno", 0)))      # a by-name load of a realm module
        elif (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None))
              == "import_module" and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)):
            out.append((node.args[0].value, None, node.lineno))
    return out


def defines(path: Path, name: str) -> bool:
    "Whether the module file ``path`` binds ``name`` at any scope (a def, class, assignment or import)."
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(n, ast.Name) and n.id == name for target in targets for n in ast.walk(target)):
                return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (a.asname or a.name.split(".")[0]) == name or a.name == "*" for a in node.names):
            return True
    return False


# ------------------------------------------------------------------------------------------------
# gates
# ------------------------------------------------------------------------------------------------
def gate_imports(tree: Path) -> dict:
    manifest = json.loads((tree / "CUT_MANIFEST.json").read_text())
    hits, unlisted = [], []
    for rel in tree_files(tree):
        if not rel.endswith(".py"):
            continue
        if rel not in manifest["kept"]:
            unlisted.append(rel)
        path = tree / rel
        for module, names, line in module_imports(tree, path):
            if module.split(".")[0] not in LOCAL_TOPS:
                continue
            target = resolve(tree, module, path)
            if target is None:
                hits.append(f"{rel}:{line}: import {module} (not in the tree)")
                continue
            for name in names or ():
                if name == "*" or resolve(tree, f"{module}.{name}", path) is not None:
                    continue
                if target.is_dir() or not (defines(target, name) or defines(target, "__getattr__")):
                    hits.append(f"{rel}:{line}: from {module} import {name} (not in the tree)")
    return dict(ok=not hits and not unlisted, hits=hits, unlisted=unlisted)


def gate_internal(tree: Path) -> dict:
    hits, mnt = [], []
    for rel in tree_files(tree):
        if b"/mnt/" in (tree / rel).read_bytes():
            mnt.append(rel)
        text = text_of(tree / rel)
        if text is None:
            continue
        keep = C.INTERNAL_ALLOWED.get(rel)
        for number, line in enumerate(text.splitlines(), 1):
            if keep:
                line = line.replace(keep, "")
            for kind, pattern in INTERNAL_PATTERNS:
                match = pattern.search(line)
                if match and not _allowed(kind, match.group(0), rel):
                    hits.append(f"{rel}:{number}: {kind}: {match.group(0)}")
            if rel.endswith(".md"):
                hits.extend(f"{rel}:{number}: bare six-digit number: {m.group(0)}"
                            for m in BARE_NUMBER.finditer(line) if m.group(0) not in PAGE_NUMBERS)
    return dict(ok=not hits and not mnt, hits=hits, mnt=mnt, page_numbers=PAGE_NUMBERS)


def _allowed(kind, text, rel) -> bool:
    "Matches that are not internal: an example address of a placeholder domain, a URL's user part, a public host."
    if kind == "e-mail":
        return text.endswith(("@example.com", "@example.org")) or text.startswith("git@github.com")
    return False


def gate_process(tree: Path) -> dict:
    "No page (``.md``) of the tree carries planner bookkeeping (:data:`PROCESS`): every hit with its file and line."
    hits = []
    for rel in tree_files(tree):
        if not rel.endswith(".md"):
            continue
        for number, line in enumerate((tree / rel).read_text(errors="replace").splitlines(), 1):
            hits.extend(f"{rel}:{number}: planner reference: {m.group(0)}" for m in PROCESS.finditer(line))
    return dict(ok=not hits, hits=hits)


def gate_legacy(tree: Path) -> dict:
    manifest = json.loads((tree / "CUT_MANIFEST.json").read_text())
    hits, justified = [], {}
    for rel in tree_files(tree):
        text = text_of(tree / rel)
        if C.SHARED_WORDS.search(rel) and rel not in C.WRITTEN:
            why = manifest["kept"].get(rel)
            if why is None:
                hits.append(f"{rel}: names a shared robot or gripper and the cut manifest does not say why")
            else:
                justified[rel] = why
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            match = LEGACY.search(line)
            if match:
                hits.append(f"{rel}:{number}: 1.x / BEHAVIOR-1K name: {match.group(0)}")
            if rel.endswith((".yaml", ".yml", ".json")):
                for key, tail in LEGACY_KEY.findall(line):
                    if model_id(tail):
                        hits.append(f"{rel}:{number}: 1.x object key: {key}")
            if DOCS.match(rel):
                word = C.SHARED_WORDS.search(line)
                if word:
                    hits.append(f"{rel}:{number}: DROID doc names a shared robot: {word.group(0)}")
    return dict(ok=not hits, hits=hits, justified_paths=len(justified),
                justified=dict(sorted(justified.items())))


def gate_steel(tree: Path) -> dict:
    "No file names the Steel engine: a path or a line with ``steel`` fails, unless it is the metal (STEEL_MATERIAL)."
    hits, material = [], {}
    for rel in tree_files(tree):
        if STEEL.search(rel):
            hits.append(f"{rel}: path names steel")
        data = (tree / rel).read_bytes()
        if not STEEL.search(data.decode("utf-8", errors="replace")):
            continue
        text = data.decode("utf-8", errors="replace")
        lines = [(n, line) for n, line in enumerate(text.splitlines(), 1) if STEEL.search(line)]
        if rel in STEEL_MATERIAL:
            engine = [(n, line) for n, line in lines if STEEL_ENGINE.search(line)]
            hits.extend(f"{rel}:{n}: names the engine: {line.strip()[:120]}" for n, line in engine)
            material[rel] = dict(lines=len(lines), why=STEEL_MATERIAL[rel])
        else:
            hits.extend(f"{rel}:{n}: {line.strip()[:120]}" for n, line in lines)
    return dict(ok=not hits, hits=hits, material=dict(sorted(material.items())))


def gate_licences(tree: Path) -> dict:
    from realm.config.io import load_yaml

    rows, problems = [], []
    if not any((tree / name).is_file() for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING")):
        problems.append("no LICENSE file: the code's licence is not selected (README, Licensing)")
    catalogue = load_yaml((tree / "realm/config/objects/simready_catalog.yaml").read_text())
    rows.append(dict(asset="SimReady catalogue", rows=len(catalogue["entries"]), licence=catalogue.get("license")))
    if not catalogue.get("license"):
        problems.append("realm/config/objects/simready_catalog.yaml: no licence")
    objects = load_yaml((tree / "realm/config/objects/objects.yaml").read_text())
    planned = _planned_object_rows(tree)
    for key in sorted(planned):
        row = objects.get(key)
        licence = (row or {}).get("license")
        rows.append(dict(asset=f"object {key}", licence=licence, source=(row or {}).get("source")))
        if not licence:
            problems.append(f"object row {key}: no licence")
        elif _unsettled(licence):
            problems.append(f"object row {key}: licence to verify ({licence})")
    manifest_csv = tree / "custom_assets/bimanual/assets/MANIFEST.csv"
    table = list(csv.DictReader(manifest_csv.open())) if manifest_csv.is_file() else []
    if not table:
        problems.append("custom_assets/bimanual/assets/MANIFEST.csv: missing or empty")
    for row in table:
        licence = (row.get("license") or "").strip()
        if not licence:
            problems.append(f"MANIFEST.csv row {row['asset']}: no licence")
        elif _unsettled(licence):
            problems.append(f"MANIFEST.csv row {row['asset']}: licence to verify ({licence})")
    problems.extend(_nc_sa_problems(tree, table))
    fetched_rows, fetched_problems = fetched_licences(_tree_fetch_sources(tree, objects), objects, table)
    if not (tree / "realm/config/robots/droid_nucleus_closure.json").is_file():
        fetched_problems.append("realm/config/robots/droid_nucleus_closure.json: missing (the Nucleus mirror's "
                                "downloads cannot be gated)")
    rows += fetched_rows
    problems += fetched_problems
    from realm.config.shared import BACKGROUND_ROOMS
    from realm.sim.rooms import ROOMS

    for room in BACKGROUND_ROOMS:
        usd = str(ROOMS[room]["usd"])
        hit = [r for r in table if r["path"] and usd.endswith(r["path"].split("assets/", 1)[-1])]
        rows.append(dict(asset=f"V-BG room {room}", licence=hit[0]["license"] if hit else None))
        if not hit:
            problems.append(f"V-BG room {room} ({usd}): no MANIFEST.csv row")
        elif "verify" in hit[0]["license"].lower():
            problems.append(f"V-BG room {room}: licence to verify ({hit[0]['license']})")
    for task in sorted(p.parent.name for p in (tree / "realm/config/tasks/REALM_DROID10_TWIN").glob("*/default.yaml")):
        text = (tree / f"realm/config/stages/twin_{task}.yaml").read_text()
        panorama = load_yaml(text).get("panorama") or {}
        noted = re.search(r"^# Panorama: (.*)$", text, re.M)
        for asset in (panorama.get("background"), panorama.get("proxy")):
            if not asset:
                continue
            name = str(asset).split(":", 1)[-1].replace("${REALM_ASSET_ROOT}/", "")
            hit = [r for r in table if name in r["path"] or name in r["asset"]]
            rows.append(dict(asset=f"{asset} ({task})", licence=hit[0]["license"] if hit else None,
                             noted_in_stage=noted.group(1) if noted else None))
            if not hit:
                problems.append(f"twin {task}: {asset} has no MANIFEST.csv row"
                                + (f" (the stage notes: {noted.group(1)})" if noted else ""))
    return dict(ok=not problems, problems=problems, rows=rows)


#: A licence cell with a NonCommercial or ShareAlike term: no row of the source tree or of the cut may carry one
#: (maintainer, 2026-11-29: the 1.x DROID robot USD, NVIDIA RoboLab CC BY-NC-SA 4.0, is gone from the repository).
NC_SA = re.compile(r"\b(?:NC|SA)\b|non-?commercial|share-?alike", re.I)


def _nc_sa_problems(tree: Path, table: list) -> list:
    """Problems: every row whose licence has a NonCommercial or ShareAlike term. A DROID cut (a tree with
    ``CUT_MANIFEST.json``) says so in its own words: the release carries no NC / SA file."""
    if (tree / "CUT_MANIFEST.json").is_file():
        return [f"MANIFEST.csv row {row['asset']}: the DROID cut carries a NonCommercial / ShareAlike row "
                f"({(row.get('license') or '').strip()})" for row in table if NC_SA.search(row.get("license") or "")]
    return [f"MANIFEST.csv row {row['asset']}: NonCommercial / ShareAlike licence ({(row.get('license') or '').strip()})"
            for row in table if NC_SA.search(row.get("license") or "")]


def _tree_fetch_sources(tree: Path, objects: dict) -> list:
    """Everything the documented install downloads for ``tree``: the registry fetch (``setup.sh --assets``' second
    step: the tree's drawable rows and Isaac assets from ``realm/config/objects/drawable_rows.json``, every row and
    the shared engine's Isaac assets without it; the pen textures when the tree stages the pen package; the default
    HDRIs) and the Nucleus mirror (one entry per file of the tree's committed closure)
    (:func:`realm.assets.registry_fetch.fetch_sources`)."""
    from realm.assets.isaac import DEFAULT_ASSETS
    from realm.assets.nucleus import closure
    from realm.assets.registry_fetch import PEN_DIR, fetch_sources

    drawable = tree / "realm/config/objects/drawable_rows.json"
    scope = json.loads(drawable.read_text()) if drawable.is_file() else {}
    keys = scope.get("rows", sorted(objects))
    rows = {key: objects[key] for key in keys if key in objects}
    nucleus = tree / "realm/config/robots/droid_nucleus_closure.json"
    return fetch_sources(rows, pen=(tree / "custom_assets/bimanual" / PEN_DIR).exists(),
                         isaac=scope.get("isaac", DEFAULT_ASSETS),
                         nucleus=closure(nucleus) if nucleus.is_file() else None)


def fetched_licences(sources: list, objects: dict, table: list) -> tuple:
    """(rows, problems) of the licence table for every fetched source: an object row's ``license`` in the object
    list, the MANIFEST.csv row of an Isaac room / prop (by its path), HDRI or the pen package. A source with no
    licence row, a placeholder licence or a NonCommercial / ShareAlike term is a problem: the fetch is part of the
    documented install, so it is gated like a shipped file. The Nucleus mirror's files each need their own row.
    A tree with no committed Nucleus closure fails: the documented install downloads it."""
    rows, problems = [], []
    for src in sources:
        kind, name = src["kind"], src["name"]
        if kind == "object":
            licence = ((objects.get(name) or {}).get("license") or "").strip()
        else:
            needle = {"isaac": f"assets/third_party/isaac/{name}", "hdri": f"polyhaven/{name}",
                      "pen": "pen_plastic", "nucleus": f"nucleus/{name}"}[kind]
            if kind == "nucleus":   # one row per downloaded file, by its exact path
                hit = [r for r in table if (r.get("path") or "") == needle]
            else:
                hit = [r for r in table if needle in (r.get("path") or "")
                       or (kind == "pen" and name in r.get("asset", ""))]
            licence = (hit[0].get("license") or "").strip() if hit else ""
        rows.append(dict(asset=f"fetched {kind} {name}", licence=licence or None, source=src["url"]))
        if not licence:
            problems.append(f"fetched {kind} {name} ({src['url']}): no licence row")
        elif _unsettled(licence):
            problems.append(f"fetched {kind} {name}: licence to verify ({licence})")
        elif NC_SA.search(licence):
            problems.append(f"fetched {kind} {name}: NonCommercial / ShareAlike licence ({licence})")
    return rows, problems


def _unsettled(licence: str) -> bool:
    "A licence cell that is a placeholder: still to verify, or unrecorded."
    return "verify" in licence.lower() or "unrecorded" in licence.lower()


def _planned_object_rows(tree: Path) -> set:
    "Object-list rows the DROID plans reference by fetched path (the R7.1 census of this checkout)."
    import yaml

    manifest = yaml.safe_load((ROOT / "tooling/release/droid_manifest.yaml").read_text())
    return {m.group(1) for p in manifest["fetched_assets"] for m in [re.search(r"/objects/([^/]+)/", p)] if m}


def gate_commands(tree: Path) -> dict:
    "Doc and script references to commands and code files that the tree does not hold, unless marked."
    hits, checked = [], 0
    for rel in tree_files(tree):
        shell = rel.endswith(".sh")
        if not (shell or DOCS.match(rel)):
            continue
        for number, (line, kind) in enumerate(C.doc_lines((tree / rel).read_text(errors="replace"), code=shell), 1):
            for name, candidates, end in C.doc_references(line):
                checked += 1
                if not any((tree / c).is_file() for c in candidates) and not C.is_marked(line, end, kind):
                    hits.append(f"{rel}:{number}: {name} is not in the tree and not marked "
                                f"{C.FULL_REPOSITORY_MARK!r}")
    return dict(ok=not hits, hits=hits, references=checked)


def gate_citation(tree: Path) -> dict:
    from realm.config.io import load_yaml

    cff = load_yaml((tree / "CITATION.cff").read_text())
    version = (tree / "VERSION").read_text().strip()
    problems = [msg for ok, msg in (
        (cff.get("cff-version") == "1.2.0", f"cff-version {cff.get('cff-version')}, not 1.2.0"),
        (str(cff.get("version")) == version, f"version {cff.get('version')} != VERSION {version}"),
        (bool(cff.get("title")), "no title"), (len(cff.get("authors") or ()) > 0, "no authors"),
        (any(i.get("value") == "10.48550/arXiv.2512.19562" for i in cff.get("identifiers") or ()), "no preprint DOI"),
        (bool(cff.get("repository-code")), "no repository-code"),
    ) if not ok]
    return dict(ok=not problems, problems=problems, version=cff.get("version"),
                repository=cff.get("repository-code"), date_released=cff.get("date-released"))


#: Ledger rows the release needs whatever their verdict (gate-name prefixes): the gallery sign-off and the release run.
REQUIRED_ROWS = ("R4.6", "R8")


def gate_ledger(ledger_text: str, final=False) -> dict:
    """Every ledger gate row in a closed state (:func:`cut_droid.verdict_closed`) and :data:`REQUIRED_ROWS` present.
    Informative unless ``final``: ``ok`` is then true whatever is open, and ``open`` lists it."""
    rows = C.ledger_rows(ledger_text)
    still = [dict(gate=r["gate"], verdict=r["verdict"][:160]) for r in C.open_rows(ledger_text)]
    absent = [g for g in REQUIRED_ROWS if not any(r["gate"].startswith(g + " ") or r["gate"] == g for r in rows)]
    complete = not still and not absent
    return dict(ok=complete or not final, final=final, complete=complete, rows=len(rows), open_rows=len(still),
                open=still, missing_rows=absent)


#: Paths a docs-only final head must not touch (relative to the checkout).
CODE_DIRS = ("realm/", "tooling/", "tests/", ".docker/", "scripts/")


def gate_docs_only(since: str, root=ROOT) -> dict:
    "``git diff --name-only since..HEAD`` in ``root`` touches nothing under :data:`CODE_DIRS`."
    changed = [p for p in C.git("diff", "--name-only", f"{since}..HEAD", root=root).splitlines() if p]
    code = sorted(p for p in changed if p.startswith(CODE_DIRS))
    head = C.git("rev-parse", "HEAD", root=root).strip()
    return dict(ok=not code, since=since, head=head, changed=len(changed), code=code,
                docs=sorted(p for p in changed if not p.startswith(CODE_DIRS)))


def _worker_init(version):
    from realm.environments import planner

    planner.realm_version = lambda: version


def _main_plan(cell):
    from tooling.physics.twin_matrix import plan_cell

    row = plan_cell(*cell)
    return row["key"], (dict(status="ready", plan_sha256=row["plan_sha256"]) if row["status"] == "ready"
                        else dict(status=row["status"], reason=row.get("reason", "")))


def gate_plans(tree: Path, limit=0, jobs=None) -> dict:
    """The cut's golden (DROID, its version) against this checkout's planner with the version swapped."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    golden = json.loads((tree / "tests/golden/plan_hashes.json").read_text())
    version = (tree / "VERSION").read_text().strip()
    cells = [k for k in golden["cells"] if k.startswith("DROID/") and k.endswith("/seed_1234")]
    cells = cells[:limit] if limit else [k for k in golden["cells"] if k.startswith("DROID/")]
    work = [(r, t, k, int(s.split("_")[1])) for r, t, k, s in (key.split("/") for key in cells)]
    jobs = jobs or max(1, min(16, os.cpu_count() or 1))
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init,
                             initargs=(version,)) as pool:
        main = dict(pool.map(_main_plan, work, chunksize=4))
    moved = sorted(k for k in cells if main[k] != golden["cells"][k])
    robots = sorted({k.split("/")[0] for k in golden["cells"]})
    return dict(ok=not moved and robots == ["DROID"], cells=len(cells), moved=moved[:20], robots=robots,
                version=version)


def gate_make_check(tree: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    proc = subprocess.run(["uv", "run", "--locked", "make", "check"], cwd=tree, capture_output=True, text=True,
                          env=env)
    text = proc.stdout + proc.stderr
    results = tree / "tmp/suite/results.json"
    failed, counts = [], {}
    if results.is_file():
        data = json.loads(results.read_text())
        rows = data.get("results", data) if isinstance(data, dict) else data
        rows = rows.values() if isinstance(rows, dict) else rows
        for row in rows:
            status = row.get("status")
            counts[status] = counts.get(status, 0) + 1
            if status not in ("PASS", "SKIP"):
                failed.append(row.get("name"))
    listing = subprocess.run([sys.executable, "tests/run_suite.py", "--list"], cwd=tree, capture_output=True,
                             text=True, env=C.cut_environment(tree)).stdout
    gpu = [line.split()[0] for line in listing.splitlines() if line.strip() and ("gpu" in line.lower()
                                                                                 or "server" in line.lower())]
    return dict(ok=proc.returncode == 0, returncode=proc.returncode, counts=counts, failed=sorted(failed),
                tail=text.strip().splitlines()[-3:], not_run_on_host=gpu)


def run(tree: Path, make_check=False, plans=-1, final=False, docs_only_since=None) -> dict:
    report = dict(tree=str(tree.relative_to(ROOT)) if tree.is_relative_to(ROOT) else str(tree),
                  tree_hash=C.tree_hash(tree), files=len(tree_files(tree)))
    report["imports"] = gate_imports(tree)
    report["internal"] = gate_internal(tree)
    report["process"] = gate_process(tree)
    report["legacy"] = gate_legacy(tree)
    report["steel"] = gate_steel(tree)
    report["licences"] = gate_licences(tree)
    report["commands"] = gate_commands(tree)
    report["citation"] = gate_citation(tree)
    report["ledger"] = gate_ledger((ROOT / C.LEDGER).read_text(), final=final)
    if docs_only_since:
        report["docs_only"] = gate_docs_only(docs_only_since)
    if plans >= 0:
        report["plans"] = gate_plans(tree, limit=plans)
    if make_check:
        report["make_check"] = gate_make_check(tree)
    report["ok"] = all(v["ok"] for v in report.values() if isinstance(v, dict) and "ok" in v)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tree", type=Path, default=C.DEFAULT_OUT)
    parser.add_argument("--make-check", action="store_true")
    parser.add_argument("--plans", type=int, default=0, help="R7.5 plan check on N cells (0: all; -1: skip)")
    parser.add_argument("--final", action="store_true",
                        help="the ledger gate blocks: every ledger row closed (informative without it)")
    parser.add_argument("--docs-only-since", metavar="F",
                        help="fail when this checkout's diff F..HEAD touches realm/, tooling/, tests/, .docker/ or scripts/")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = run(args.tree.resolve(), make_check=args.make_check, plans=args.plans, final=args.final,
                 docs_only_since=args.docs_only_since)
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    summary = {k: v["ok"] for k, v in report.items() if isinstance(v, dict) and "ok" in v}
    ledger = report["ledger"]
    print(json.dumps(dict(tree_hash=report["tree_hash"], files=report["files"], **summary, ok=report["ok"],
                          ledger_open=[r["gate"] for r in ledger["open"]] + ledger["missing_rows"]), indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
