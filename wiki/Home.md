# REALM user guide

REALM is a simulation benchmark for generalization in robotic manipulation: a policy runs seeded
table-top tasks under 17 settings (the unperturbed Default and 16 visual, semantic and behavioural
perturbations), and the report gives its success rate per (task, setting) cell. This guide covers
version 2.5.9, which runs on Isaac Lab main (Isaac Sim 6.2, Newton 1.9).

![](../images/realm_overview_fig.png)

| | |
|---|---|
| Robots | DROID (Franka Panda + Robotiq 2F-85), YAM (single and bimanual), G1D (Unitree G1-D torso with Dex1 grippers) |
| Tasks | 8 runnable DROID tasks (the REALM10 twins) and 76 shared task specifications in 9 suites |
| Engines | Isaac Sim PhysX + Kit RTX (default) or Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`) |

> Results measured with 2.x are not comparable with the paper's tables, which were produced on the
> 1.x OmniGibson stack. See [Reproducibility](Reproducibility.md).

## Getting started

| Page | Contents |
|---|---|
| [Installation](Installation.md) | Host tools, the container image, the asset download, a first check |
| [Quickstart](Quick-Start.md) | One headless rollout, the files it writes, connecting a policy server |
| [Docker and Apptainer](Containers.md) | The launch wrappers, mounts, caches and cluster temporary space |

## Concepts

| Page | Contents |
|---|---|
| [How an episode runs](Simulation-101.md) | Plan, build, reset, step, score; waves; frames and units |
| [Engines and presets](Engines.md) | `--sim_preset`, physics and renderer overrides, rates, object colliders |
| [Scenes and perturbations](Tasks-and-Perturbations.md) | The 17 settings, random streams, refused cells, backgrounds, scoring predicates |
| [Control modes](Control-Modes.md) | Action layouts per robot, DROID's joint and Cartesian modes, gripper conventions |
| [Observations](Observations.md) | Observation fields, cameras, sensor resolutions, depth and masks |
| [Render on demand](Render-On-Demand.md) | When cameras render and what that costs |
| [Simulator faults and metrics](Faults-and-Metrics.md) | Scores, motion and failure metrics, fault verdicts, cell summaries |

## Tasks and robots

| Page | Contents |
|---|---|
| [Task catalogue](Tasks.md) | Every task per suite: skill, success condition, objects, refused settings |
| [REALM10 twins](REALM10-Twins.md) | How the DROID scenes were rebuilt from the 1.x locations |
| [Robots](Robots.md) | Every robot profile: actions, rates, cameras, policy adapters |
| [Shared engine](Shared-Robots.md), [YAM](YAM.md), [Grippers](Grippers.md) | Detail pages for the shared-engine robots and the swappable grippers |

## Workflows

| Page | Contents |
|---|---|
| [Evaluating policies](Running-Evaluations.md) | Entry points, policy adapters, batching, full-benchmark runs, resume |
| [Results and artifacts](Logging.md) | Output layout, plan journals, artifact checks, videos, the results viewer |
| [Cluster runs](Cluster-and-Parallel-Runs.md) | Slurm sweeps, vector waves, output isolation |
| [Adding tasks and robots](Adding-a-Task.md) | Task YAML, object registry, ladders, validation, robot registration |
| [Performance and profiling](Performance.md) | `--perf` switches, phase timings, throughput sweeps; numbers in [Profile](Profile.md) |

## Reference

| Page | Contents |
|---|---|
| [Command line](CLI-Reference.md) | Every flag of the evaluation entry points and `python -m realm` |
| [Environment variables](Environment-Variables.md) | Runtime paths and the engine probe knobs |
| [Result columns](Result-Columns.md) | The per-rollout CSV schema |
| [Known issues](Known-Issues.md) | Limitations and troubleshooting |
| [Architecture](Architecture.md) | Module map, data flow and extension points |

## Development notes

Maintainer logs and plans; they change often and are not user documentation.
[Status](Status.md) (current defaults and GPU-validated results) ·
[Verification protocol](Verification-Protocol.md) ·
[Reproducibility](Reproducibility.md) ·
[Benchmark parity](Benchmark-Parity.md) ·
[Engine layout](Engine-Layout.md) ·
[Code-quality plan](Code-Quality-Plan.md), [phase 2](Code-Quality-Plan-2.md) ·
[Newton TODO](Newton-TODO.md) · [Newton matrix](Newton-Matrix.md) ·
[REALM 1.5 release plan](REALM-1.5-Release-Plan.md), [ledger](REALM-1.5-Release.md) ·
[Roadmap](Roadmap.md) · [Long-term TODOs](Long-Term-TODO.md) ·
[REALM10 completion](REALM10-Completion.md) · [Chiral G1D parity](Chiral-G1D-Parity.md) ·
[Performance verification](Performance-Verification.md) ·
[Archive](archive/README.md)

Contributor rules and host commands: [AGENTS.md](../AGENTS.md).
