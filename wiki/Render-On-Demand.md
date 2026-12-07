# Render on demand

This page explains when cameras render during a rollout. By default a control step renders only when its
observation feeds the next policy query; every other step runs physics only. The rule is the same for every robot
(`realm/sim/render_schedule.py`).

```sh
python -u examples/02_evaluate.py ...                          # render on demand (default)
python -u examples/02_evaluate.py ... --no-render_on_demand    # render every step
python -u examples/02_evaluate.py ... --n_pre_obs_renders 3    # render passes per query step
python -u examples/02_evaluate.py ... --no_record              # render nothing between queries
```

## The schedule

- A **query step** is a step whose observation goes to the action source: a policy server, the debug policy, or
  anything else that answers with an action chunk. The chunk length (`--horizon`, the queue running dry) sets the
  cadence; there is no fixed interval.
- A query step makes `--n_pre_obs_renders` (default 2) render passes on the same physics state. Each pass captures
  every camera in one batched submission, so the RTX or OVRTX temporal history settles before the policy reads the
  frame.
- The first observation after a reset (and after DROID's 30-frame warm-up) is always rendered.
- **Recording** is the only reason to render between queries: DROID films at least every `--max_render_interval`
  (8) steps, the shared engine every 3rd step, one pass each. With `--no_record` nothing renders between queries,
  and recorded videos, if any, hold one frame per chunk.
- `--no-render_on_demand` renders every step.

The schedule is part of the resume identity. The shared engine refuses a non-default `--max_render_interval`.

## Cost and fidelity

Measured on Newton + OVRTX, 16 environments, debug policy, no recording, env-steps/s
([Status](Status.md#render-on-demand-realmsimrender_schedulepy)):

| | Chunk 8 | Chunk 32 | Every step |
|---|---|---|---|
| DROID | 93 | 108 | 62 |
| G1D | 505 | 621 | 194 |

Against every-step rendering, frames at query steps (2 passes, moving arms) differ by a mean 0.71 grey levels on
DROID with Newton + OVRTX (two every-step runs differ by 0.29), and by 1.72 (Newton + OVRTX) and 1.56 (PhysX + RTX)
on G1D. Geometry is identical; the residual is
denoiser texture on moving surfaces. Passes 2-4 agree with each other to about the noise floor.

## Checking freshness

`Observation.images_fresh` says whether the images were rendered on this step. If frames lag, inspect the sensor
update and `--n_pre_obs_renders`; a nonzero image is not evidence of a fresh one.
