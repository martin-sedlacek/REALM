"""Constraint-row overflow of the MuJoCo-Warp solver, per episode (numpy only; the device side is in
``realm.sim.newton_velocity_limit``).

MuJoCo-Warp sizes its constraint rows per world (``njmax``, ``realm.sim.newton_cfg.MJWARP_NJMAX``) and its contacts
across worlds (``naconmax``, from ``nconmax``). A substep that needs more drops the rest silently (MuJoCo-Warp prints
"nefc overflow"); the step goes on with constraints missing, which can throw bodies (2026-11-21:
conveyor_klt V-SC's defective plan needed 8150 rows, overflowed 4096 from the first tick and diverged in 6/6 runs;
with room for the rows it did not).

The solver's step accumulates, on the device and without a host read, each world's largest ``nefc`` and the
substeps it was over ``njmax``, and the largest ``nacon`` and the substeps it was over ``naconmax``. The wave zeroes
them before its reset (:func:`begin`) and reads them once when it ends (:func:`read`). An episode whose world dropped
rows, or that ran while contacts were dropped (shared by every world), is flagged ``constraint_rows_dropped``; the row
keeps its stage (the flag is a report column, tallied in the cell summary), and the counts go to the report.
PhysX, or a Newton build without the step hook, registers no source: no columns are filled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

#: The report columns this module fills (realm.metrics.RESULT_COLUMNS).
COLUMNS = ("constraint_rows_dropped", "nefc_peak", "nefc_overflow_substeps", "ncon_peak", "ncon_overflow_substeps")


@dataclass(frozen=True)
class Counters:
    """One solver's raw counters: per world ``nefc_peak`` / ``nefc_over`` (substeps over ``njmax``), and the
    all-world ``nacon_peak`` / ``nacon_over`` (substeps over ``naconmax``)."""

    nefc_peak: np.ndarray
    nefc_over: np.ndarray
    nacon_peak: int
    nacon_over: int
    njmax: int
    naconmax: int


@dataclass(frozen=True)
class Overflow:
    "Per env of a wave: the report fields (:meth:`fields`) and ``dropped``."

    nefc_peak: np.ndarray
    nefc_over: np.ndarray
    ncon_peak: int
    ncon_over: int

    @property
    def dropped(self) -> np.ndarray:
        "(N,) envs whose episode ran with constraint rows or contacts dropped."
        return (self.nefc_over > 0) | (self.ncon_over > 0)

    def fields(self, i) -> dict:
        "Env ``i``'s report columns (COLUMNS)."
        return dict(constraint_rows_dropped=bool(self.dropped[i]), nefc_peak=int(self.nefc_peak[i]),
                    nefc_overflow_substeps=int(self.nefc_over[i]), ncon_peak=int(self.ncon_peak),
                    ncon_overflow_substeps=int(self.ncon_over))


def per_env(counters: Counters, num_envs: int) -> Overflow:
    """The wave's envs from a solver's counters: world ``i`` is env ``i`` when the counts match; otherwise (one
    world carrying several envs, or a solver built for more worlds) every env gets the all-world peak and count."""
    peak = np.asarray(counters.nefc_peak, np.int64).reshape(-1)
    over = np.asarray(counters.nefc_over, np.int64).reshape(-1)
    if len(peak) != num_envs:
        peak = np.full(num_envs, peak.max(initial=0))
        over = np.full(num_envs, over.max(initial=0))
    return Overflow(peak, over, int(counters.nacon_peak), int(counters.nacon_over))


_source: dict = {}


def register(zero: Callable[[], None], counters: Callable[[], Counters]) -> None:
    "The current solver's hooks (its constructor calls this; the last solver built is the one stepped)."
    _source.update(zero=zero, counters=counters)


def clear() -> None:
    "No solver (tests; a PhysX run after a Newton one in the same process)."
    _source.clear()


def begin() -> None:
    "Zero the counters before a wave's reset (no-op without a source)."
    if _source:
        _source["zero"]()


def read(num_envs: int) -> Optional[Overflow]:
    "The wave's per-env overflow (one host read), or None without a source."
    if not _source:
        return None
    return per_env(_source["counters"](), num_envs)


def summary_line(overflow: Optional[Overflow], run_ids) -> Optional[str]:
    "The log line for a wave that dropped rows (like PHYSICS_NAN's), or None."
    if overflow is None or not overflow.dropped.any():
        return None
    ids = [run_ids[i] for i in np.flatnonzero(overflow.dropped)]
    return (f"CONSTRAINT_ROWS_DROPPED run_ids {ids}: nefc peak {int(overflow.nefc_peak.max())}, "
            f"{int(overflow.nefc_over.max())} substeps over njmax; ncon peak {overflow.ncon_peak}, "
            f"{overflow.ncon_over} substeps over nconmax")
