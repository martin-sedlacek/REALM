"""A scripted environment for the wave loop (``WaveEnv`` in wiki/Code-Quality-Plan.md, Target structure)."""
from __future__ import annotations

import numpy as np

from realm.wave import StepResult  # noqa: F401  (re-exported: tests build scripts from it)


class TaskEnvReads:
    """``SharedReader.object_poses`` / ``collision_flags`` / ``collision_read`` verbatim (realm/environments/env.py; tests/test_engine_layout.py
    pins the copy), for scripted shared-engine envs that define ``objects``, ``object_pose``, ``collisions``."""

    pose_faults = None    # Env.pose_faults: no pose read of a scripted env is unusable
    blank_faults = None   # Env.blank_faults: a scripted env renders nothing to judge

    @property
    def divergence(self):
        "Env.divergence: a scripted env never diverges."
        return np.zeros(self.num_envs, np.int8)

    @property
    def stage_names(self):
        "Env.stage_names: the scorer's stages."
        return tuple(self.scorer.stages)

    def warmup(self, renders=0, obs=None):
        "Env.warmup of a robot without a warm-up: the reset's observation."
        return obs

    def object_poses(self):
        "[{object: (position, quat xyzw)} per env] from the live scene, world frame."
        poses = {name: self.object_pose(name) for name in self.objects}
        return [{name: (pos[i], quat[i][[1, 2, 3, 0]]) for name, (pos, quat) in poses.items()}
                for i in range(self.num_envs)]

    def collision_flags(self, active=None):
        "(N, 2) robot self / environment contact this step; None without collision sensors."
        return None if self.collisions is None else np.stack(self.collisions.flags(), axis=1)

    def collision_read(self, active=None):
        """((N, 2) :meth:`collision_flags`, (N,) the force [N] behind the environment flag) this step, from one
        sensor read; None without collision sensors."""
        if self.collisions is None:
            return None
        self_flags, env_flags, env_force = self.collisions.read()
        return np.stack((self_flags, env_flags), axis=1), np.asarray(env_force, float)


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
