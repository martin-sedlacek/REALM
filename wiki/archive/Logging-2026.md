# Logging: history (2026)

Text moved out of the code that writes the run artifacts and metrics. The live page is [Logging](../Logging.md).

## Motion metrics and episode bookkeeping (moved out of code, 2026-11-16)

Verbatim docstrings; the code keeps the constraints in a line or two.

### `realm/metrics.py` module

```text
Motion-quality metrics over a sampled trajectory, shared by both evaluation engines.

`positions` is `[T, D]` sampled once per control step at period `dt`; the DROID engine passes
`CONTROL_DT` (15 Hz), the shared manipulation engine its robot's control period. Derivatives are
forward differences divided by `dt` (so jerk carries 1/dt^3), `jerk` is the mean over steps of
the jerk-vector norm, `path_length` the sum of per-step displacement norms, and `vel_var` /
`acc_var` the mean over dimensions of the sum of squared deviations (variance times sample
count, so they grow with episode length). These are the published benchmark's definitions and must
not change without a `VERSION` bump; see wiki/Logging.md for how they compare with other benchmarks.
```

### `realm/metrics.py` `EpisodeMetrics`

```text
Per-env episode bookkeeping both engines share, over a wave of ``num_envs`` envs (DROID keeps one
per rollout): rising-edge collision counts (self, environment), object drops (a grasp that ends
while the object is not placed), the end-of-episode countdown, initial / final object-pose snapshots
(``{object: (position, quat_xyzw)}`` per env, for :func:`failure_events`) and the control period
``dt`` of the motion metrics.

Engine options: ``terminal_steps`` is how many steps an env keeps running once it has succeeded,
the success step included (DROID ``TERMINAL_STEPS``; the shared engine stops at success, 1), and
``release_is_not_a_drop`` discounts one drop for a successful placement task, whose final release
is not a drop (DROID).
```
