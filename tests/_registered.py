"""The robots and engines a test runs over, read from the robot registry (``realm/config/engines.yaml``).

A DROID test that also covers the shared robots takes them from here instead of importing the shared engine's
modules: on this tree every case runs as written; in a tree without the shared engine (the DROID release cut,
``shared: null``) the shared robots' cases are not collected and the tests of the shared engine skip, so the cut
keeps the test with its DROID cases.

- :func:`profiles` is ``realm.robots.manipulators.ROBOTS`` (empty without the shared engine);
- :func:`registered` filters a parametrisation's robot names to the robots this tree runs, :func:`definitions` a list
  of DROID robot definitions to the ones it carries (the cut carries ``droid`` only);
- :func:`shared_driver` is the shared engine's driver module (``realm.shared_eval``), None without it;
- :data:`needs_shared` marks a test of the shared engine itself.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from realm.robots import registry

ROOT = Path(__file__).resolve().parents[1]
#: Whether this tree carries the shared engine (``engines.yaml`` ``shared``).
SHARED = registry.has_shared_engine()
#: A test of the shared engine (its driver, profiles or planner): skipped in a tree that does not carry it.
needs_shared = pytest.mark.skipif(not SHARED, reason="this tree carries no shared engine (realm/config/engines.yaml)")


def profiles() -> dict:
    "The shared engine's robot profiles (``name -> factory``); empty without it."
    return registry.shared_profiles()


def shared_driver():
    "The shared engine's driver module (``realm.shared_eval``); None in a tree without it."
    return registry.shared_driver() if SHARED else None


def is_droid_robot(name: str) -> bool:
    "Whether ``name`` is a DROID settings file of this tree (``realm/config/robots/<name>.yaml``)."
    return (ROOT / "realm/config/robots" / f"{name}.yaml").is_file()


def has_definition(name: str) -> bool:
    "Whether ``name`` is a DROID robot definition of this tree (``realm/robots/definitions/<name>.yaml``)."
    return (ROOT / "realm/robots/definitions" / f"{name}.yaml").is_file()


def definitions(*names) -> tuple:
    "The DROID robot definitions of ``names`` this tree carries, in order."
    return tuple(name for name in names if has_definition(name))


def runs(name: str) -> bool:
    "Whether this tree runs robot ``name``: a shared profile it carries, or a DROID settings file."
    return registry.is_shared_robot(name) or is_droid_robot(name)


def registered(*cases):
    """The cases of ``cases`` whose robot this tree runs, in order: a case is a robot name, a tuple whose first item
    is one, or a ``pytest.param`` of either."""
    def robot(case):
        values = case.values if hasattr(case, "values") and hasattr(case, "marks") else case
        return values[0] if isinstance(values, tuple) else values
    return [case for case in cases if runs(robot(case))]
