# How an episode runs

This page describes what an evaluation does from the command line to the report row, and the conventions the
rest of the documentation assumes. Both engines follow it; differences are noted.

```text
plan      the seeded planner samples the scene and instruction; plans/*.jsonl is written
build     one simulator scene holds a wave of --num_envs environments
reset     objects and robot go to their planned poses and settle; the first frame renders
loop      observe -> query the policy for an action chunk -> apply one action per control step
          (several physics ticks each) -> score the ladder -> until success or --max_steps
finish    the rollout's report row, trajectories and video are committed; the next wave starts
```

## Plan

The planner is pure Python and runs before the simulator starts. From the task YAML, the setting and a seeded
`numpy.random.Generator` it produces the whole scene: object models, poses, scales, physics overrides, camera
extrinsics, lights and the instruction. Nothing is sampled later, so the plan journal is the record of what was
simulated, and the order of random draws is part of the benchmark contract
([Scenes and perturbations](Tasks-and-Perturbations.md#settings)).

## Build and reset

A wave's environments are tiled copies of one scene; per-environment variants (a swapped object, a rescaled main
object) are spawned in their own slots. A later wave whose plan fits the built scene reuses it instead of
rebuilding (`--fresh_scenes` builds every wave). At reset, objects are written to their planned poses, physics runs
a warm-up so they settle, and the first observation is rendered.

## Step

Each control step either serves the next queued action or, when the queue is empty, renders the cameras, builds an
observation and asks the policy for a new action chunk. `--horizon` actions are consumed from each chunk
([Render on demand](Render-On-Demand.md)). The action goes through the robot's controller for one control period of
physics ticks ([Control modes](Control-Modes.md), [Engines and presets](Engines.md)). Then the ladder is scored.

## Score

Every task type has an ordered ladder of stages, for example `REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE →
PLACE_INTO` for `put`. Stages are checked in order every control step from poses, bounding boxes, finger
positions, contacts and joint state; the first unmet stage stops progression.

| Output | Meaning |
|---|---|
| `task_progression` | Fraction of stages reached |
| `binary_SR` | 1.0 when the last stage held (for its hold steps on the shared engine) |
| `stage` | First stage not reached, `SUCCESS`, or a simulator-fault verdict |

The ladders are in the [task catalogue](Tasks.md#stage-ladders); the predicates and thresholds in
[Scenes and perturbations](Tasks-and-Perturbations.md#one-set-of-predicates-for-both-engines); the other report
columns in [Simulator faults and metrics](Faults-and-Metrics.md).

## Waves

`--repeats` rollouts run in waves of `--num_envs`. Each slot has its own plan, policy state and action queue; a
finished slot holds its last command until the wave ends. Rendering and the policy query are wave-wide. Rollout
*k* draws from the same random stream whatever the wave size, so plans do not depend on `--num_envs`.

Some settings cannot share a scene and run one environment per wave (logged when `--num_envs` asked for more):
V-BG and any `room:` background, V-LIGHT, and on the shared engine the structural settings. The full rule is in
[Scenes and perturbations](Tasks-and-Perturbations.md#parallel-waves---num_envs--1).

## Frames, units and conventions

- Z is up. Lengths in metres, angles in radians, time in control steps unless stated.
- DROID scenes use a canonical env frame: the robot at the origin facing +x. Object poses are axis-aligned
  bounding-box centres with xyzw quaternions; extents are full sizes.
- Shared tasks give object positions in the robot's torso frame (`xy_torso`, `centre_z_above_table`,
  `orientation_torso_xyzw`).
- Cameras use the USD/OpenGL convention (−Z forward, +Y up).
- Gripper commands: DROID's controller takes `+1` open / `−1` closed, and its `gripper` state is closure in
  `[0, 1]`; the shared robots use opening, `1` = open.

## What a result is

A cell is one task under one setting. Its report has one row per rollout and a summary with the success rate, a
95% Beta credible interval and mean progression. The paper used 25 rollouts of 800 steps per cell; the entry
points' defaults (5 or 25 rollouts of 500 steps) are development budgets. A complete artifact set shows that a run
finished, not that the robot did anything useful: check the score, the video and the plan.
