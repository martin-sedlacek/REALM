"""The robot contract: `Manipulator`, what the env drives (`DroidFranka`)."""

from __future__ import annotations


class Manipulator:
    """What the env drives (A37.1). Each robot defines ``action_targets(actions)`` (this step's targets from the
    driver's (N, A) actions), ``park(targets, ids, q)`` (the parked envs ``ids`` held at the joint positions ``q``),
    ``command(targets)``, ``hold(q)`` (the reset's settle), ``reset(q)`` (a new episode at the joints the reset wrote)
    and ``substep_control(i)``. DROID's Franka is ``realm.robots.droid_franka.DroidFranka``. The defaults below: no
    warm-up, no faults of its own, nothing to close."""

    #: Control steps between the reset and the episode's start (DROID's warm-up); none by default.
    warmup_steps = 0

    def after_settle(self) -> None:
        "The reset's settle is over."

    def take_faults(self):
        "(N,) envs whose command input was unusable since the last call, or None when none can be."
        return None

    def warmup_actions(self, hold_q) -> list:
        "The warm-up's commands, one (N, A) per control step; none by default."
        return []

    def close(self) -> None:
        "Release what the robot holds (workers, controllers); nothing by default."
