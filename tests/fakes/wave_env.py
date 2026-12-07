"""A scripted environment for the wave loop (``WaveEnv`` in wiki/Code-Quality-Plan.md, Target structure)."""
from __future__ import annotations

import numpy as np

from realm.wave import StepResult  # noqa: F401  (re-exported: tests build scripts from it)


class FakeWaveEnv:
    """Replays ``steps`` (a list of :class:`StepResult`) and records every call it receives.

    ``step`` past the end of the script raises, so a loop that runs too long fails loudly.
    """

    def __init__(self, steps, stage_names=("done",), control_hz=15.0, reset_obs=None, object_poses=None,
                 collision_flags=None):
        self.steps = list(steps)
        self.stage_names = tuple(stage_names)
        self.num_envs = len(self.steps[0].success) if self.steps else 0
        self.control_hz = control_hz
        self.reset_obs = reset_obs
        self._object_poses = list(object_poses or [{} for _ in range(self.num_envs)])
        self._collision_flags = collision_flags
        self.calls = []
        self.actions = []

    def reset(self):
        self.calls.append(("reset",))
        return self.reset_obs

    def step(self, actions, render, passes, ended=None):
        index = len(self.actions)
        if index >= len(self.steps):
            raise AssertionError(f"FakeWaveEnv: step {index} beyond its {len(self.steps)}-step script")
        self.actions.append(np.array(actions, copy=True))
        self.calls.append(("step", bool(render), int(passes)))
        return self.steps[index]

    def object_poses(self):
        return self._object_poses

    def collision_flags(self):
        return self._collision_flags

    def close(self):
        self.calls.append(("close",))
