"""Gripper pads as contact patches on Newton: condim 6 (torsional and rolling friction) on the finger colliders."""
from __future__ import annotations

from realm.sim.newton import access as newton_access
import functools

import numpy as np

from realm.config.engine import EngineSettings, settings_or_env

#: Torsional and rolling friction coefficients of a pad contact [m]: the patch radius they stand for.
PAD_TORSION_M = 0.005
PAD_ROLLING_M = 0.005
#: MuJoCo contact dimensionality with sliding, torsional and rolling friction.
PAD_CONDIM = 6
ENV = "REALM_NEWTON_PAD_FRICTION"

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


def install_newton_pad_friction(settings: EngineSettings | None = None) -> None:
    """Wrap ``SolverMuJoCo.__init__`` once per process: condim must be set before put_model sizes rows (io.py:471-481)."""
    from newton.solvers import SolverMuJoCo

    if getattr(SolverMuJoCo, "_realm_pad_friction", False):
        return
    original = SolverMuJoCo.__init__

    @functools.wraps(original)
    def init(self, model, *args, **kwargs):
        if not settings_or_env(settings).newton_pad_friction:
            print(f"newton: {ENV}=off, finger pads keep point contacts", flush=True)
        else:
            count = apply_pad_friction(model, _pad_links)
            self._realm_pad_shapes = pad_shapes(list(model.body_label), model.shape_body.numpy(), _pad_links)
            print(f"newton: finger pads {list(_pad_links)}: condim {PAD_CONDIM}, torsional {PAD_TORSION_M} m, "
                  f"rolling {PAD_ROLLING_M} m on {count} shapes", flush=True)
        return original(self, model, *args, **kwargs)

    SolverMuJoCo.__init__ = init
    SolverMuJoCo._realm_pad_friction = True


#: Pad contact solimp, mixed in via solmix: a light pinch settles at about 0.19 mm instead of a hull flank deep.
#: Off by default: a stiff pad reaching a heavy object 1-2 mm deep pushes back with kilonewtons for a step.
PAD_IMPEDANCE_DEFAULT = "on" if EngineSettings.newton_pad_solimp else "off"
PAD_SOLIMP = (0.95, 0.999, 0.0002, 0.5, 2.0)
PAD_SOLMIX = 1000.0
IMPEDANCE_ENV = "REALM_NEWTON_PAD_SOLIMP"


def pad_geoms(geom_to_shape, shapes) -> list:
    "MuJoCo geoms (columns of the per-world ``geom_to_shape`` map) that carry any of the pad ``shapes``, sorted."
    return sorted({int(g) for g in np.nonzero(np.isin(geom_to_shape, shapes))[1]})


def apply_pad_impedance(solver=None, settings: EngineSettings | None = None) -> int:
    """Write PAD_SOLIMP / PAD_SOLMIX on the built solver's pad geoms (after the global tuning) when enabled; their count."""
    if not settings_or_env(settings).newton_pad_solimp:
        return 0
    if solver is None:

        solver = newton_access.solver()
    shapes = getattr(solver, "_realm_pad_shapes", None)
    if not shapes:
        return 0
    geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()       # (worlds, ngeom), built with the solver
    geoms = pad_geoms(geom_to_shape, shapes)
    if not geoms:
        return 0
    model = solver.mjw_model
    for name, value in (("geom_solimp", PAD_SOLIMP), ("geom_solmix", PAD_SOLMIX)):
        array = getattr(model, name)
        rows = array.numpy()       # (worlds, ngeom) or (worlds, ngeom, 5)
        rows[:, geoms] = np.asarray(value, rows.dtype)
        array.assign(rows)
    print(f"newton: pad contacts at solimp {PAD_SOLIMP}, solmix {PAD_SOLMIX} on {len(geoms)} geoms", flush=True)
    return len(geoms)
