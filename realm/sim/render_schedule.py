"""Render on demand, the same for every embodiment: render only when a query or a recorder consumes the frame."""
from __future__ import annotations

RENDER_SCHEDULE = "query-v2"
#: Captures of the shared engine's first observation after a reset (the scene jumped).
RESET_PASSES = 2


def render_decision(query_next: bool, film: bool, cameras: bool, passes: int, every_step: bool = False):
    """(render, passes) for one control step: a query step makes ``passes`` (RTX / OVRTX accumulate history), a film step one."""
    if not cameras:
        return False, 1
    if every_step:
        return True, 1
    if query_next:
        return True, max(1, int(passes))
    if film:
        return True, 1
    return False, 1


def films(step: int, record_every: int | None) -> bool:
    "Whether a recorder takes step ``step``'s frame (``record_every`` None: not recording)."
    return record_every is not None and record_every > 0 and step % record_every == 0


class RenderSchedule:
    """Which control steps render, both engines; ``obs_is_fresh`` starts True (the reset renders the first observation).

Two frame rules: ``fixed_cadence`` films after every ``record_every``-th step (``film``); otherwise every fresh
observation the policy is shown is filmed, the reset's included (``films_shown``), and ``record_every`` only bounds
the blind steps between renders."""

    def __init__(self, n_pre_obs_renders, record_every=None, *, fixed_cadence=False, every_step=False,
                 cameras=True):
        self.n_pre_obs_renders = n_pre_obs_renders
        self.record_every = record_every
        self.fixed_cadence, self.every_step, self.cameras = fixed_cadence, every_step, cameras
        self.obs_is_fresh = True
        self.film = False
        self._step = 0
        self._steps_since_render = 0

    def schedule(self, query_next):
        """Advance one control step (``query_next``: its observation feeds the next query); returns (render, passes)."""
        if self.fixed_cadence:
            film = films(self._step, self.record_every)
        else:
            film = self.record_every is not None and (self._steps_since_render + 1) >= self.record_every
        render, passes = render_decision(query_next, film, self.cameras, self.n_pre_obs_renders,
                                         every_step=self.every_step)
        self._step += 1
        self._steps_since_render = 0 if render else self._steps_since_render + 1
        self.obs_is_fresh, self.film = render, film and self.fixed_cadence
        return render, passes

    @property
    def films_shown(self) -> bool:
        "Whether the observation the policy is shown next is filmed (not ``fixed_cadence``: each fresh one)."
        return self.obs_is_fresh and not self.fixed_cadence


def refresh_cameras(sim, cameras, passes: int, dt: float) -> None:
    """Render ``passes`` times, capturing all cameras together per pass (later passes advance 0 but still render)."""
    from isaaclab.sensors import SensorBase

    cameras = list(cameras)
    batch = bool(cameras) and all(getattr(c, "supports_batch_update", False) for c in cameras)
    for k in range(max(1, int(passes))):
        sim.render()
        step_dt = dt if k == 0 else 0.0
        if batch:
            # Isaac Lab 3.0.0: sensors/sensor_base.py:214 update_batch; camera/camera.py:734.
            SensorBase.update_batch(cameras, step_dt)
        else:
            for camera in cameras:
                camera.update(step_dt, force_recompute=True)
