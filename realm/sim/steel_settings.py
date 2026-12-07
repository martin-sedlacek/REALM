"""Steel's probe knobs (the ``steel`` preset's ``settings`` in ``realm/config/engines.yaml``), read from the environment
at call time, never at import (standard library only, as ``realm.config.engine``).

The field defaults ARE the preset's values; a run records every knob that differs with the engine knobs
(``realm.sim.launcher.engine_settings_line``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

from realm.config.engine import _from_env, _knob, parse_overrides

#: Steel's substeps per physics tick (realm/sim/newton_steel.py; tuned on throughput + the hand probe).
STEEL_SUBSTEPS = 4


@dataclass(frozen=True)
class SteelSettings:
    #: ``SolverSteel`` options on top of the steel preset's (realm/sim/newton_steel.py), as (name, value) pairs
    #: (``REALM_STEEL_OVERRIDES``, e.g. ``drive_mode=augmented,iterations=24``; ``pad_torsion_radius`` sets the pad
    #: spin radius [m] instead of a solver option); probes only.
    steel_overrides: tuple = field(default=(), metadata=_knob(
        "REALM_STEEL_OVERRIDES", lambda raw: tuple(parse_overrides(raw).items())))
    #: Steel's substeps per physics tick on both engines (``STEEL_SUBSTEPS``).
    steel_substeps: int = field(default=STEEL_SUBSTEPS, metadata=_knob("REALM_STEEL_SUBSTEPS", int))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "SteelSettings":
        return _from_env(cls, env)


#: The knob class ``realm.sim.solvers`` and the engine-settings record read from a solver's settings module.
SETTINGS = SteelSettings
