"""A46.2: plan a cell's whole evaluation stream before the scene is built (host-only, no simulator).

Both evaluation drivers call :func:`plan_stream` with their own wave partition and their own planning call
(``realm.eval`` on a copy of its generator, ``realm.shared_eval`` on its own generator, which plans every wave up
front anyway). A rollout whose layout cannot be drawn (``PlacementError``) makes the cell :class:`UnplannableCell`:
a third outcome next to "runs" and a declared refusal (``UnsupportedCell``), reported apart from both and counted
like refusals, never as a failed rollout. No threshold: the cell's own stream at the run's seed decides. A resumed
run plans the full stream again, so it reaches the same verdict.
"""
from __future__ import annotations

from realm.placement import PlacementError


class UnplannableCell(RuntimeError):
    """The cell cannot plan all its rollouts at the run's seed: ``cell``, ``seed``, ``repeats``, the failing wave's
    ``run_ids`` and the placement error text. Not an ``UnsupportedCell`` (that is a declared incompatibility)."""

    def __init__(self, cell: str, seed: int, repeats: int, run_ids, error: str):
        self.cell, self.seed, self.repeats, self.run_ids, self.error = cell, int(seed), int(repeats), list(run_ids), error
        first, last = self.run_ids[0], self.run_ids[-1]
        span = f"rollout {first}" if first == last else f"the wave of rollouts {first}..{last}"
        super().__init__(f"{cell}: cannot plan {self.repeats} rollouts at seed {self.seed}: {span} raises "
                         f"PlacementError: {error}")


def waves(repeats: int, num_envs: int) -> list:
    "The drivers' wave partition: run ids ``0..repeats-1`` in waves of ``num_envs``."
    return [list(range(start, min(start + num_envs, repeats))) for start in range(0, repeats, num_envs)]


def plan_stream(plan_wave, partition, *, cell: str, seed: int, repeats: int) -> list:
    """``plan_wave(run_ids)`` for every wave of ``partition`` in order, the plans; a ``PlacementError`` in any wave
    raises :class:`UnplannableCell` naming it."""
    plans = []
    for run_ids in partition:
        try:
            plans.append(plan_wave(run_ids))
        except PlacementError as exc:
            raise UnplannableCell(cell, seed, repeats, run_ids, str(exc)) from exc
    return plans
