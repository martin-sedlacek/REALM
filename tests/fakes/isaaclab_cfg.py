"""A recording stand-in for the Isaac Lab cfg classes a robot plugin's ``articulation_cfg`` builds.

Isaac Lab cfgs are configclasses: plain keyword containers until the simulator reads them. These
fakes keep every keyword, so a host test can read back exactly the stiffness / damping / limits a
profile hands Isaac Lab, through the plugin's own code. Only the names the robot plugins import are
provided (realm/robots/g1.py, yam.py, unitree_g1.py; realm/sim/g1_dynamics.py, articulation.py).
"""
from __future__ import annotations

from types import SimpleNamespace


class Cfg(SimpleNamespace):
    def replace(self, **changes):
        return type(self)(**{**vars(self), **changes})


def _spawn_from_usd(*args, **kwargs):
    raise AssertionError("the fake Isaac Lab spawns nothing")


class UsdFileCfg(Cfg):
    def __init__(self, **kwargs):
        kwargs.setdefault("func", _spawn_from_usd)
        super().__init__(**kwargs)


class ArticulationCfg(Cfg):
    InitialStateCfg = type("InitialStateCfg", (Cfg,), {})


def install(module):
    """Set the recording cfg classes on the simulator stand-ins (``module``: the ``simulator`` fixture,
    tests/fakes/simulator.py) for one test."""
    attributes = {
        "isaaclab.sim": dict(UsdFileCfg=UsdFileCfg, RigidBodyPropertiesCfg=type("RigidBodyPropertiesCfg", (Cfg,), {}),
                             ArticulationRootPropertiesCfg=type("ArticulationRootPropertiesCfg", (Cfg,), {})),
        "isaaclab.sim.utils": dict(clone=lambda func: func),
        "isaaclab.actuators": dict(ImplicitActuatorCfg=type("ImplicitActuatorCfg", (Cfg,), {})),
        "isaaclab.assets": dict(ArticulationCfg=ArticulationCfg),
    }
    modules = {"isaaclab": module("isaaclab")}
    modules.update({name: module(name, **values) for name, values in attributes.items()})
    return SimpleNamespace(**{name.replace(".", "_"): found for name, found in modules.items()})
