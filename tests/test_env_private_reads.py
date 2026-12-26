"""Reads of an env's private names from outside ``realm/`` must name something the env defines (F5, A49).

``tooling/``, ``tests/``, ``packages/``, ``scripts/`` and ``examples/`` reach into the env (``env._origins``, ``env._parking``, ...); when a refactor
removes or renames the private name, the read fails only on the GPU (``twin_cell`` read ``env._progress`` after commit 6
removed it: every DROID twin cell errored on both presets). This AST pass, with no import of the code, collects every
``env._name`` load in those trees and accepts it when ``_name`` is

* defined on the env classes: a method, class attribute or ``self._name =`` in a class of
  ``realm/environments/env.py`` or ``env_logic.py`` (``Env``, its readers and ``DroidWaveLogic``; the test fakes stand
  in for a reader), or an ``env._name =`` store anywhere in ``realm/``;
* stored or defined in the same file (a tool's own marker on the env, a test fake's field); or
* in ``ALLOWED``, each entry with its reason.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_MODULES = ("realm/environments/env.py", "realm/environments/env_logic.py")
SCANNED = ("tooling/*.py", "tests/*.py", "packages/*.py", "scripts/*.py", "examples/*.py")
#: name -> why a read outside the defining file is right although no realm class defines it.
ALLOWED = {
    "_progress_values": "a test-fake field: tests/test_scoring_env.py (fake_env, score_step) creates and writes it; "
                        "tests/test_step_faults.py reads it from that fake",
}


def _files(*patterns):
    return subprocess.check_output(["git", "-C", str(ROOT), "ls-files", *patterns], text=True).split()


def _tree(path):
    return ast.parse((ROOT / path).read_text(), filename=path)


def _class_names(tree) -> set:
    names = set()
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        for node in ast.walk(cls):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                  and isinstance(node.value, ast.Name) and node.value.id == "self"):
                names.add(node.attr)
        for node in cls.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
                node, ast.AnnAssign) else []
            names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names


def _env_stores(tree) -> set:
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name) and n.value.id == "env"}


def env_defined() -> set:
    names = set()
    for path in ENV_MODULES:
        names |= _class_names(_tree(path))
    for path in _files("realm/*.py"):
        names |= _env_stores(_tree(path))
    return names


def private_reads(tree):
    """(line, name) of every ``env._name`` / ``<x>.env._name`` load (dunders excluded)."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and node.attr.startswith("_")
                and not node.attr.startswith("__")):
            owner = node.value
            if (isinstance(owner, ast.Name) and owner.id == "env") or (
                    isinstance(owner, ast.Attribute) and owner.attr == "env"):
                yield node.lineno, node.attr


def own_names(tree) -> set:
    "Attributes stored and functions defined in the file itself."
    return ({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)}
            | {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))})


def undefined_reads(tree, defined) -> list:
    own = own_names(tree)
    return [(line, name) for line, name in private_reads(tree)
            if name not in defined and name not in own and name not in ALLOWED]


def test_every_private_env_read_outside_realm_names_a_defined_attribute():
    defined = env_defined()
    found = [f"{path}:{line} env.{name}" for path in _files(*SCANNED)
             for line, name in undefined_reads(_tree(path), defined)]
    assert not found, "reads of env names no env class defines:\n" + "\n".join(found)


def test_each_allowed_name_is_still_read_and_still_undefined():
    defined = env_defined()
    read = {name for path in _files(*SCANNED) for _, name in private_reads(_tree(path))}
    assert set(ALLOWED) <= read, f"stale ALLOWED entries: {sorted(set(ALLOWED) - read)}"
    assert not set(ALLOWED) & defined, f"ALLOWED names an env now defines: {sorted(set(ALLOWED) & defined)}"


def test_the_check_finds_the_f5_read():
    "7371fff's twin_cell.task_binding read, against today's env classes."
    snippet = ast.parse("def task_binding(payload, env):\n    progress = env._progress[0]\n"
                        "    return env._origins, self.env._park_rows, env._own_marker\n"
                        "def mark(env):\n    env._own_marker = 1\n")
    assert undefined_reads(snippet, env_defined()) == [(2, "_progress")]


# Public reads on a real ``Env``. ``Env`` names its API explicitly (no ``__getattr__`` forwarding to the reader), so a
# name a tool reads on it must be defined on ``Env`` itself: 4f9a0b3 dropped the forwarding and ``twin_cell`` read
# ``env.preset``, which only ``DroidReader`` defined, so every twin-matrix cell would have raised on the GPU. Tests
# are not scanned: their ``env`` is usually a fake reader or wave env.
PUBLIC_SCANNED = ("realm/*.py", "tooling/*.py", "packages/*.py", "scripts/*.py", "examples/*.py")
#: (path, name) -> why the ``env`` there is not an ``Env``.
PUBLIC_ALLOWED = {
    ("examples/05_gym_rollout.py", "action_dim"): "``env`` is the RealmGymEnv wrapper, which defines action_dim",
    ("realm/config/engine.py", "get"): "``env`` is an environment-variable mapping (os.environ by default)",
    ("realm/sim/layout.py", "items"): "``env`` is a plan's per-env dict",
    ("realm/robots/ik_worker.py", "pop"): "``env`` is the worker's os.environ copy",
}


def env_class_names() -> set:
    "Names ``Env`` itself defines: methods and properties, class attributes and ``self.<name> =`` stores."
    tree = _tree(ENV_MODULES[0])
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Env")
    return _class_names(ast.Module(body=[cls], type_ignores=[]))


def _is_env(node) -> bool:
    "``env`` or ``self.env``."
    return (isinstance(node, ast.Name) and node.id == "env") or (
        isinstance(node, ast.Attribute) and node.attr == "env" and isinstance(node.value, ast.Name)
        and node.value.id == "self")


def public_reads(tree):
    """(line, name) of every ``env.name`` / ``self.env.name`` load of a public name."""
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and not node.attr.startswith("_")
                and _is_env(node.value)):
            yield node.lineno, node.attr


def undefined_public_reads(path, tree, defined) -> list:
    stored = {n.attr for n in ast.walk(tree)
              if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and _is_env(n.value)}
    return [(line, name) for line, name in public_reads(tree)
            if name not in defined and name not in stored and (path, name) not in PUBLIC_ALLOWED]


def test_every_public_env_read_names_something_env_defines():
    defined = env_class_names()
    found = [f"{path}:{line} env.{name}" for path in _files(*PUBLIC_SCANNED)
             for line, name in undefined_public_reads(path, _tree(path), defined)]
    assert not found, "reads of names Env does not define (no reader forwarding):\n" + "\n".join(found)


def test_each_public_allowed_entry_is_still_read_and_still_undefined():
    defined = env_class_names()
    read = {(path, name) for path in _files(*PUBLIC_SCANNED) for _, name in public_reads(_tree(path))}
    assert set(PUBLIC_ALLOWED) <= read, f"stale PUBLIC_ALLOWED entries: {sorted(set(PUBLIC_ALLOWED) - read)}"
    assert not {name for _, name in PUBLIC_ALLOWED} & defined


def test_the_check_finds_the_preset_read():
    "4f9a0b3's twin_cell read of ``env.preset``, against an Env without the property."
    snippet = ast.parse("def run(env):\n    preset = env.preset\n    return env.plan, self.env.scorer, env.marker\n"
                        "def mark(env):\n    env.marker = 1\n")
    assert undefined_public_reads("x.py", snippet, env_class_names() - {"preset"}) == [(2, "preset")]


# ``Env`` forwards each of these to the reader (``return self.reader.<name>...``); a forwarder must have the reader's
# kind. 4f9a0b3 wrote ``states`` as a method calling the reader's ``states`` property, so ``env.states`` (read by
# tests/test_env_smoke.py and tooling/placement/support_probe.py) and ``env.states()`` both raised on the GPU.
READER_CLASSES = (("realm/environments/env.py", "DroidReader"), ("realm/environments/env_logic.py", "DroidWaveLogic"))


def _kinds(path, name) -> dict:
    "name -> 'property' | 'method' | 'attribute' for one class (``self.<name> =`` stores are attributes)."
    cls = next(n for n in _tree(path).body if isinstance(n, ast.ClassDef) and n.name == name)
    kinds = {}
    for node in ast.walk(cls):
        if (isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Name)
                and node.value.id == "self"):
            kinds.setdefault(node.attr, "attribute")
    for f in cls.body:
        if isinstance(f, ast.FunctionDef):
            prop = any(isinstance(d, ast.Name) and d.id == "property" for d in f.decorator_list)
            kinds[f.name] = "property" if prop else "method"
    return kinds


def forwarders() -> dict:
    """Env member -> (its kind, how it reaches the reader: 'read' for ``self.reader.<name>``, 'call' for
    ``self.reader.<name>(...)``), for every member whose return value is that same reader name."""
    cls = next(n for n in _tree(ENV_MODULES[0]).body if isinstance(n, ast.ClassDef) and n.name == "Env")
    out = {}
    for f in cls.body:
        if not isinstance(f, ast.FunctionDef) or f.name.startswith("_"):
            continue
        ret = next((n.value for n in f.body if isinstance(n, ast.Return)), None)
        call = isinstance(ret, ast.Call)
        target = ret.func if call else ret
        if (isinstance(target, ast.Attribute) and target.attr == f.name and isinstance(target.value, ast.Attribute)
                and target.value.attr == "reader"):
            prop = any(isinstance(d, ast.Name) and d.id == "property" for d in f.decorator_list)
            out[f.name] = ("property" if prop else "method", "call" if call else "read")
    return out


def test_each_env_forwarder_has_the_reader_s_kind():
    reader = {}
    for path, name in reversed(READER_CLASSES):
        reader.update(_kinds(path, name))
    forwarded = forwarders()
    assert {"plan", "preset", "states", "object_poses", "collision_flags"} <= set(forwarded)
    wrong = []
    for name, (kind, how) in sorted(forwarded.items()):
        want = reader.get(name)
        callable_ = want == "method"
        if want is None or (kind == "method") != callable_ or (how == "call") != callable_:
            wrong.append(f"Env.{name}: {kind} that {how}s the reader's {want}")
    assert not wrong, "\n".join(wrong)
