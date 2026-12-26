"""Gripper pads as contact patches on Newton: condim 6 (torsional and rolling friction) on the finger colliders."""
from __future__ import annotations

import functools

import numpy as np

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


def install_newton_pad_friction() -> None:
    """Wrap ``SolverMuJoCo.__init__`` once per process: condim must be set before put_model sizes rows (io.py:471-481)."""
    from newton.solvers import SolverMuJoCo

    if getattr(SolverMuJoCo, "_realm_pad_friction", False):
        return
    original = SolverMuJoCo.__init__

    @functools.wraps(original)
    def init(self, model, *args, **kwargs):
        count = apply_pad_friction(model, _pad_links)
        print(f"newton: finger pads {list(_pad_links)}: condim {PAD_CONDIM}, torsional {PAD_TORSION_M} m, "
              f"rolling {PAD_ROLLING_M} m on {count} shapes", flush=True)
        return original(self, model, *args, **kwargs)

    SolverMuJoCo.__init__ = init
    SolverMuJoCo._realm_pad_friction = True

