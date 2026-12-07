"""Host stand-ins for the simulator packages, so a host test can import a shell (a ``realm`` module that imports
Isaac Lab, pxr, torch or warp at module scope).

:func:`stand_ins` makes every module below a simulator package importable: ``import isaaclab.sim as sim`` and
``from pxr import Usd, UsdPhysics`` succeed, and every attribute is a class whose attributes, calls and
instances are such classes too. A test sets the attributes it exercises on ``sys.modules[name]`` before it
imports the shell. Everything imported while the stand-ins are installed (the shells and the stand-ins
themselves) is dropped from ``sys.modules`` afterwards, so no other test sees a shell bound to them.
Used through the ``simulator`` fixture (tests/conftest.py).
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from types import ModuleType

PACKAGES = frozenset({"isaaclab", "isaacsim", "omni", "carb", "pxr", "torch", "warp", "newton", "mujoco_warp",
                      "coacd"})


def is_simulator(name: str) -> bool:
    top = name.split(".")[0]
    return top in PACKAGES or top.startswith("isaaclab_")


class _StubType(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = stub(f"{cls.__qualname__}.{name}")
        setattr(cls, name, value)
        return value

    def __getitem__(cls, key):
        return cls


class Stub(metaclass=_StubType):
    """A stand-in value: any attribute is another stand-in class, any call returns an instance."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return stub(name)

    def __call__(self, *args, **kwargs):
        return Stub(*args, **kwargs)


def stub(name: str) -> type:
    return _StubType(name, (Stub,), {})


class StubModule(ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = stub(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if is_simulator(name) else None

    def create_module(self, spec):
        return StubModule(spec.name)

    def exec_module(self, module):
        pass


def module(name: str, **attributes) -> ModuleType:
    """The stand-in module ``name`` with ``attributes`` set on it (set them here, not by replacing
    ``sys.modules`` entries, so the clean-up sees every stand-in)."""
    found = importlib.import_module(name)
    for key, value in attributes.items():
        setattr(found, key, value)
    return found


#: Top-level packages of this repository (and its policy packages): modules that may bind a stand-in.
FIRST_PARTY = frozenset({"realm", "tests", "tooling", "examples", "scripts", "openpi_client", "realm_policy_clients",
                         "openpi_batch_server"})


def stand_ins(monkeypatch):
    """Generator: install the stand-ins (and drop any real or earlier simulator module), yield :func:`module`,
    then restore ``sys.modules`` and the package attributes the imports in between set."""
    before = dict(sys.modules)
    for name in [name for name in sys.modules if is_simulator(name)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])
    yield module
    # Only stand-ins and first-party modules can hold a shell; a third-party module first imported in between (a
    # C extension such as numpy.fft cannot load twice per process) stays.
    for name in [name for name in sys.modules if name not in before
                 and (is_simulator(name) or name.split(".")[0] in FIRST_PARTY)]:
        dropped = sys.modules.pop(name)
        parent, _, child = name.rpartition(".")
        if parent in sys.modules and getattr(sys.modules[parent], child, None) is dropped:
            delattr(sys.modules[parent], child)
    for name, kept in before.items():
        if sys.modules.get(name) is not kept and not is_simulator(name):
            sys.modules[name] = kept
