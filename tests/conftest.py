"""Makes ``pytest tests/`` safe: a directory run collects only the local pytest files of ``run_suite.SUITE``.

Every other ``test_*.py`` here is a simulator driver, a container-only (``assets`` tier) test or not
registered, and is skipped when pytest walks the directory. A file named on the command line is always
collected, which is how ``run_suite.py`` and CI run the container and control-venv tests one by one.

Host tests run without the machine's data tree or exported run settings: in a run of host files only, the
``REALM_*`` path variables (:data:`HOST_PATH_VARIABLE`) and :data:`EXPORTED_RUN_SETTINGS` are removed before any
test starts, so a shell set up for GPU runs (``REALM_ASSET_ROOT``, ``REALM_DATA_PATH``, ``REALM_FULL_RES``, ...)
does not change what they read. A test that needs one sets it itself (``monkeypatch.setenv``). ``run_suite.py`` builds its host-tier subprocesses with
:func:`host_environment` for the same reason; container entries keep the variables.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
#: Environment variables that point REALM at a data tree, a container image or a cache on this machine.
HOST_PATH_VARIABLE = re.compile(r"REALM_\w*(ROOT|PATH|DIR|SIF|CACHE|REPO)(_HOST)?")
#: Run settings an ``evaluate()`` caller may take from the environment (``realm.config.engine.full_res_or_env``).
EXPORTED_RUN_SETTINGS = frozenset({"REALM_FULL_RES"})


def machine_variable(name) -> bool:
    "Whether ``name`` is a REALM path variable or an exported run setting (removed for host tests)."
    return bool(HOST_PATH_VARIABLE.fullmatch(name)) or name in EXPORTED_RUN_SETTINGS


def host_environment(environ) -> dict:
    "``environ`` without the REALM path variables and exported run settings."
    return {name: value for name, value in environ.items() if not machine_variable(name)}


@lru_cache(maxsize=None)
def local_pytest_files() -> frozenset:
    """Names of the files ``run_suite.py`` runs on the host with pytest."""
    # Imported on first use: run_suite imports realm's planning stack, which the isolated DM Robotics venv
    # (no PyYAML: CI's droid-control job, test_control_cpu) cannot import; callers there catch the ImportError.
    from tests.run_suite import SUITE

    return frozenset(Path(spec["argv"][0]).name for spec in SUITE.values()
                     if spec.get("local") and spec.get("pytest"))


def _named_on_command_line(path: Path, config) -> bool:
    root = Path(config.invocation_params.dir)
    return any((root / arg.split("::")[0]).resolve() == path for arg in config.args)


def _host_files_only(config) -> bool:
    "Whether this run collects host test files only (a directory run, or only local files named)."
    root = Path(config.invocation_params.dir)
    named = [path for path in ((root / arg.split("::")[0]).resolve() for arg in config.args) if path.is_file()]
    if not named:
        return True
    try:
        local = local_pytest_files()
    except ImportError:  # the isolated control venv: no run_suite, not a host-tier run
        return False
    return all(path.name in local for path in named)


@pytest.fixture(scope="session")
def catalog():
    "The SimReady catalogue, loaded once per session; tests read it and never change it."
    from realm.assets.catalog import Catalog

    return Catalog.load()


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: left out of `make test-fast`; `make check` and `pytest tests/` run it")
    config.addinivalue_line("markers", "sweep(*cases): only the listed cases of this sweep are fast (tests/_sweeps.py)")
    if _host_files_only(config):
        for name in [name for name in os.environ if machine_variable(name)]:
            del os.environ[name]


def pytest_ignore_collect(collection_path, config):
    path = Path(collection_path).resolve()
    if path.parent != TESTS or not path.name.startswith("test_") or path.suffix != ".py":
        return None
    if _named_on_command_line(path, config):
        return None
    try:
        local = local_pytest_files()
    except ImportError as exc:  # the isolated control venv (no PyYAML): only the files named on the command line
        _NOT_COLLECTED.setdefault("reason", f"{type(exc).__name__}: {exc}")
        _NOT_COLLECTED.setdefault("files", set()).add(path.name)
        return True
    return path.name not in local or None


#: Test files left uncollected because ``run_suite`` cannot be imported (the isolated control venv), and why.
_NOT_COLLECTED: dict = {}


def pytest_terminal_summary(terminalreporter):
    "Say so when the run collected only the named files because the suite runner cannot be imported here."
    if _NOT_COLLECTED:
        terminalreporter.write_line(
            f"conftest: tests/run_suite.py is not importable here ({_NOT_COLLECTED['reason']}; the isolated control "
            f"venv has no PyYAML): collected only the files named on the command line, "
            f"{len(_NOT_COLLECTED['files'])} other test file(s) not collected")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    "A case of a ``sweep`` outside its listed fast cases is ``slow`` (before ``-m`` selects)."
    from tests._sweeps import is_fast

    for item in items:
        sweep = item.get_closest_marker("sweep")
        if sweep is not None and not is_fast(item.callspec.params, sweep.args):
            item.add_marker(pytest.mark.slow)


@pytest.fixture
def simulator(monkeypatch):
    """Simulator stand-ins (tests/fakes/simulator.py) for a host test that imports a shell; yields
    ``module(name, **attributes)``. Import the shell inside the test, after setting what it exercises."""
    from tests.fakes.simulator import stand_ins

    yield from stand_ins(monkeypatch)
