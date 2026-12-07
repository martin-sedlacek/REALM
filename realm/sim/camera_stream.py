"""A camera that streams on its own clock and reaches the policy late (``latency`` s after its shutter)."""

from __future__ import annotations

import zlib

import numpy as np

from realm.config.engine import RenderSettings, render_settings_or_env


def enabled(settings: RenderSettings | None = None):
    "False with REALM_CAMERA_STREAM=0, which turns every camera's own clock off: live views."
    return render_settings_or_env(settings).camera_stream


def phase(episode, camera):
    "The shutter phase in [0, 1) of `camera` in the episode numbered `episode`; draws from no plan RNG."
    return float(np.random.default_rng([int(episode), zlib.crc32(camera.encode())]).uniform())


class Stream:
    "One camera of every env; `rate_hz`, `latency` [s] and each env's shutter phase in [0, 1)."

    def __init__(self, rate_hz, latency, control_hz, phases):
        if not rate_hz > 0 or not latency >= 0:
            raise ValueError("a camera stream needs a positive rate and a nonnegative latency")
        self.period = float(control_hz) / float(rate_hz)  # control steps between exposures
        self.latency = float(latency) * float(control_hz)  # control steps from shutter to policy
        self.control_hz = float(control_hz)
        self.phases = np.asarray(phases, float)
        self.keep = self.latency + self.period + 1.0  # no shutter still wanted is older than this
        self.held = []  # (control step, {name: (num_envs, ...) array}), oldest first
        self.age = np.zeros(len(self.phases))  # seconds, of the frames last delivered

    def shutters(self, step):
        "The control-step instant of each env's newest exposure that has arrived by `step`."
        newest = np.floor((step - self.latency) / self.period - self.phases)
        return (newest + self.phases) * self.period

    def deliver(self, step, **arrays):
        """File this step's renders and return, per name, what the policy holds at ``step`` (step 0 opens an episode)."""
        if step == 0:
            self.held = []
        stale = [index for index, entry in enumerate(self.held) if entry[0] <= step - self.keep]
        self.held = self.held[stale[-1]:] if stale else self.held  # one render behind every shutter
        self.held.append((step, arrays))
        steps = np.array([entry[0] for entry in self.held], float)
        # the nearest render to each env's shutter; of two equally near, the older
        chosen = np.abs(steps[None] - self.shutters(step)[:, None]).argmin(axis=1)
        self.age = (step - steps[chosen]) / self.control_hz
        if (chosen == len(self.held) - 1).all():
            return arrays
        return {name: np.stack([self.held[index][1][name][env] for env, index in enumerate(chosen)])
                for name in arrays}

    def deliver_into(self, step, key, **stores):
        "`deliver` for camera `key` of per-camera stores (`name={key: array}`), which then hold what the policy sees."
        late = self.deliver(step, **{name: store[key] for name, store in stores.items() if key in store})
        for name, value in late.items():
            stores[name][key] = value
