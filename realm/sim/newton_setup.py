"""Newton (MuJoCo-Warp) model setup around ``sim.reset()``: one sequence for both builders."""
from __future__ import annotations

from realm.sim import newton_access
from dataclasses import dataclass
from typing import Callable

import numpy as np

from realm.config.engine import NEWTON_EQ_SOLREF, EngineSettings
from realm.sim import solvers
from realm.sim.newton_dense_limit import set_cell
from realm.sim.newton_pad_friction import set_pad_links
from realm.sim.newton_cfg import (NEWTON_GEOM_SOLIMP, set_mjwarp_model_rows, set_newton_contact_gap,
                                  tune_newton_contacts)

#: Contact time constant (s) of every geom on Newton (softer pads squeeze held objects out); needs >= 2 solver steps.
NEWTON_GEOM_SOLREF = 0.004

#: MuJoCo equality types (mjtEq) for the diagnostic line; connect and weld rows name bodies, the rest joints.
EQ_KINDS = {0: "connect", 1: "weld", 2: "joint", 3: "tendon"}
EQ_BODY_KINDS = (0, 1)
#: MuJoCo contact dimensionality of a mounted gripper's pad geoms (the swappable grippers' ``pad_torsion``).
GRIPPER_PAD_CONDIM = 4


def timeconst(value) -> float | None:
    """A time-constant knob: None / ``off`` / ``none`` / empty -> None (keep MuJoCo's default), else seconds."""
    if value is None or str(value).lower() in ("off", "none", ""):
        return None
    return float(value)


@dataclass(frozen=True)
class NewtonTuning:
    """What :func:`after_reset` writes on the built MuJoCo-Warp model; None keeps the model's value."""

    eq_timeconst: float | None = None
    geom_timeconst: float | None = NEWTON_GEOM_SOLREF
    gripper: str | None = None          # a mounted gripper's name, for its pad-contact lines
    pad_solref: float | None = None
    pad_friction: float | None = None
    log: bool = False                   # DROID's equality-rows and geom-contacts lines


def droid_tuning(environ=None) -> NewtonTuning:
    "DROID's tuning: the Robotiq equality rows and every geom at their constants, each overridable by its env knob."
    settings = EngineSettings.from_env(environ)
    eq, geom = settings.newton_eq_solref, settings.newton_geom_solref
    return NewtonTuning(eq_timeconst=timeconst(NEWTON_EQ_SOLREF if eq is None else eq),
                        geom_timeconst=timeconst(NEWTON_GEOM_SOLREF if geom is None else geom), log=True)


def shared_tuning(knobs, gripper=None, environ=None) -> NewtonTuning:
    """The shared engine's tuning: geoms (``REALM_NEWTON_GEOM_SOLREF`` overrides; ``off`` keeps the authored contacts),
    Dex1 equality rows with ``knobs.newton_finger_mimic``, a gripper's pads."""
    settings = EngineSettings.from_env(environ)
    mimic = knobs is not None and knobs.newton_finger_mimic
    solref = friction = None
    if gripper is not None:
        solref = settings.gripper_pad_solref or gripper.parameters.get("pad_solref")
        friction = settings.gripper_pad_friction
    geom = settings.newton_geom_solref
    return NewtonTuning(eq_timeconst=float(knobs.newton_eq_solref) if mimic else None,
                        geom_timeconst=timeconst(NEWTON_GEOM_SOLREF if geom is None else geom),
                        gripper=None if gripper is None else gripper.name,
                        pad_solref=float(solref) if solref else None,
                        pad_friction=float(friction) if friction else None)


def equality_labels(types, obj1, obj2, bodies, joints) -> list:
    """``kind(a-b)`` per MuJoCo equality row: bodies name connect / weld ends, joints the rest (last path element)."""
    rows = []
    for t, a, b in zip(types, obj1, obj2):
        names = bodies if int(t) in EQ_BODY_KINDS else joints

        def label(i, names=names):
            return names[int(i)].split("/")[-1] if 0 <= int(i) < len(names) else str(int(i))
        rows.append(f"{EQ_KINDS.get(int(t), t)}({label(a)}-{label(b)})")
    return rows


def gripper_pad_column(rows, pads, value, width: int):
    """``rows`` with column 0 set to ``value`` on the ``pads`` (one world's geom mask, tiled); in place and returned."""
    flat = rows.reshape(-1, width)
    flat[np.tile(pads, flat.shape[0] // pads.size), 0] = float(value)
    return rows


@dataclass(frozen=True)
class ResetHooks:
    """What a physics engine needs around ``sim.reset()`` (a preset's ``reset_hooks``): ``before(pad_links, cell)``
    names the gripper pads and the cell before the model is built, ``after(tuning)`` writes the tuning on the built
    model."""

    before: Callable
    after: Callable


def reset_hooks(physics_family: str):
    "The reset hooks of a physics family: Newton's model setup; PhysX needs none (None)."
    return {"newton": ResetHooks(before_reset, after_reset)}.get(physics_family)


def before_reset(pad_links, cell: str = "") -> None:
    "Name the finger links whose colliders are pads, and the cell, of the model ``sim.reset()`` is about to build."
    set_pad_links(pad_links)
    set_cell(cell)


def after_reset(tuning: NewtonTuning) -> None:
    """Write ``tuning`` on the built solver: equality rows, geom contacts, gripper pads, then the detection gap.

    The impedance rows (solref / solimp / condim pads) exist only in MuJoCo-Warp; on a solver the registry adds
    (``realm.sim.solvers``) only the detection gap is written."""
    solver = solvers.active()
    if solver is not None:
        if tuning.log:
            print(f"newton: solver has no MuJoCo-Warp model ({solver.SOLVER_NAME}): impedance / pad tuning not "
                  "applicable", flush=True)
        set_newton_contact_gap()
        return
    if tuning.eq_timeconst is not None:
        values = set_mjwarp_model_rows(eq_solref=(tuning.eq_timeconst, 1.0)).get("eq_solref")
        if tuning.log and values is not None:
            count = values.shape[-2] if values.ndim > 1 else len(values)
            print(f"newton: {count} equality rows set to solref ({tuning.eq_timeconst}, 1): "
                  f"{', '.join(_equality_rows())}", flush=True)
    if tuning.geom_timeconst is not None:
        tune_newton_contacts(tuning.geom_timeconst)
        if tuning.log:
            print(f"newton: geom contacts set to solref ({tuning.geom_timeconst}, 1), solimp {NEWTON_GEOM_SOLIMP}",
                  flush=True)
    if tuning.pad_solref is not None or tuning.pad_friction is not None:
        _gripper_pad_contacts(tuning)
    set_newton_contact_gap()


def _equality_rows() -> list:
    "The built model's equality rows as :func:`equality_labels` (diagnostics only: an error becomes the label)."

    try:
        model, nm = newton_access.solver().mjw_model, newton_access.solver().model
        bodies = list(getattr(nm, "body_key", []) or getattr(nm, "body_name", []) or [])
        joints = list(getattr(nm, "joint_key", []) or getattr(nm, "joint_name", []) or [])
        arrays = (x.numpy() for x in (model.eq_type, model.eq_obj1id, model.eq_obj2id))
        return equality_labels(*(x[0] if x.ndim > 1 else x for x in arrays), bodies, joints)
    except Exception as e:  # diagnostics only
        return [f"<{type(e).__name__}: {e}>"[:120]]


def _gripper_pad_contacts(tuning: NewtonTuning) -> None:
    "A mounted gripper's pad geoms (condim 4): solref and / or sliding friction from ``tuning``."

    model = newton_access.solver().mjw_model
    pads = model.geom_condim.numpy().reshape(-1) == GRIPPER_PAD_CONDIM
    if tuning.pad_solref is not None:
        model.geom_solref.assign(gripper_pad_column(model.geom_solref.numpy(), pads, tuning.pad_solref, 2))
        print(f"newton: {tuning.gripper} pad contacts at solref {tuning.pad_solref} s on {int(pads.sum())} geoms",
              flush=True)
    if tuning.pad_friction is not None:
        model.geom_friction.assign(gripper_pad_column(model.geom_friction.numpy(), pads, tuning.pad_friction, 3))
        print(f"newton: {tuning.gripper} pad friction {tuning.pad_friction} on {int(pads.sum())} geoms", flush=True)
