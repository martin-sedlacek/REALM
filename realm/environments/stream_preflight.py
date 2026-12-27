"""Plan a cell's whole evaluation stream before the scene is built (host-only, no simulator).

If any rollout's layout cannot be drawn (``PlacementError``), the cell is :class:`UnplannableCell`: reported apart
from runs and declared refusals (``UnsupportedCell``), never as a failed rollout. A resumed run replans the full
stream, so it reaches the same verdict.
"""
from __future__ import annotations

from realm.common.placement import PlacementError


class UnsupportedCell(NotImplementedError):
    """A physically inapplicable cell, with a stable, reviewable reason: declared, never run as a failure."""


class UnplannableCell(RuntimeError):
    "The cell cannot plan all its rollouts at the run's seed; carries the failing wave's ``run_ids`` and the error."

    def __init__(self, cell: str, seed: int, repeats: int, run_ids, error: str):
        self.cell = cell
        self.seed = int(seed)
        self.repeats = int(repeats)
        self.run_ids = list(run_ids)
        self.error = error
        first, last = self.run_ids[0], self.run_ids[-1]
        span = f"rollout {first}" if first == last else f"the wave of rollouts {first}..{last}"
        super().__init__(f"{cell}: cannot plan {self.repeats} rollouts at seed {self.seed}: {span} raises "
                         f"PlacementError: {error}")


def waves(repeats: int, num_envs: int) -> list:
    "The drivers' wave partition: run ids ``0..repeats-1`` in waves of ``num_envs``."
    return [list(range(start, min(start + num_envs, repeats))) for start in range(0, repeats, num_envs)]


def plan_stream(plan_wave, partition, *, cell: str, seed: int, repeats: int) -> list:
    "The plans of ``plan_wave(run_ids)`` per wave, in order; a ``PlacementError`` raises :class:`UnplannableCell`."
    plans = []
    for run_ids in partition:
        try:
            plans.append(plan_wave(run_ids))
        except PlacementError as exc:
            raise UnplannableCell(cell, seed, repeats, run_ids, str(exc)) from exc
    return plans
