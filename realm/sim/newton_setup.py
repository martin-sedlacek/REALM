"""Newton (MuJoCo-Warp) model setup around ``sim.reset()``: one sequence for both builders.

The finger pads become contact patches (condim 6: torsional and rolling friction) as the solver converts the model
(``realm.sim.newton_patches``); the rest is written on the built model by :func:`after_reset`."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from realm.config.engine import NEWTON_EQ_SOLREF, EngineSettings
from realm.sim import newton_access, solvers
from realm.sim.newton_dense_limit import set_cell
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


#: Torsional and rolling friction coefficients of a pad contact [m]: the patch radius they stand for.
PAD_TORSION_M = 0.005
PAD_ROLLING_M = 0.005
#: MuJoCo contact dimensionality with sliding, torsional and rolling friction.
PAD_CONDIM = 6

_pad_links: tuple = ()


def set_pad_links(links) -> None:
    """Name the finger links whose colliders are pads in the next Newton model (before ``sim.reset()``)."""
    global _pad_links
    _pad_links = tuple(str(link) for link in links)


def pad_shapes(body_labels, shape_body, links) -> list:
    """Indices of the shapes on a robot body (``/Robot`` in its path) whose last path element is in ``links``."""
    names = set(links)
    picked = []
    for shape, body in enumerate(shape_body):
        if body < 0:
            continue
        label = str(body_labels[body])
        if "/Robot" in label and label.rsplit("/", 1)[-1] in names:
            picked.append(shape)
    return picked


def pad_rows(condim, torsional, rolling, shapes) -> tuple:
    """Per-shape condim / torsional / rolling rows with the pad ``shapes`` raised to the pad values (new arrays)."""
    shapes = np.asarray(shapes, dtype=np.int64)
    out = []
    for rows, floor in ((condim, PAD_CONDIM), (torsional, PAD_TORSION_M), (rolling, PAD_ROLLING_M)):
        rows = np.array(rows, copy=True)
        rows[shapes] = np.maximum(rows[shapes], floor)
        out.append(rows)
    return tuple(out)


def apply_pad_friction(model, links) -> int:
    """Author condim 6 and the pad coefficients on ``links``' shapes of a finalized Newton model; their count."""
    attrs = getattr(model, "mujoco", None)
    condim = getattr(attrs, "condim", None) if attrs is not None else None
    if condim is None or not links:
        return 0
    shapes = pad_shapes(list(model.body_label), model.shape_body.numpy(), links)
    if not shapes:
        return 0
    torsional, rolling = model.shape_material_mu_torsional, model.shape_material_mu_rolling
    for array, rows in zip((condim, torsional, rolling), pad_rows(condim.numpy(), torsional.numpy(), rolling.numpy(), shapes)):
        array.assign(rows)
    return len(shapes)


def author_pads(model) -> int:
    """Author the pads :func:`before_reset` named on ``model`` (in ``SolverMuJoCo.__init__``: condim must be set before
    put_model sizes rows, io.py:471-481) and log them; their shape count."""
    count = apply_pad_friction(model, _pad_links)
    print(f"newton: finger pads {list(_pad_links)}: condim {PAD_CONDIM}, torsional {PAD_TORSION_M} m, "
          f"rolling {PAD_ROLLING_M} m on {count} shapes", flush=True)
    return count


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
    """A physics engine's hooks around ``sim.reset()``: ``before(pad_links, cell)`` names the gripper pads and the
    cell before the model is built, ``after(tuning)`` writes the tuning on the built model."""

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

    The impedance rows exist only in MuJoCo-Warp; on a registry solver only the detection gap is written."""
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
