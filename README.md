# REALM 1.5.0: the DROID release

<p align="center">
  <a href="https://martin-sedlacek.com/realm"><img src="https://img.shields.io/badge/project-page-brightgreen" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2512.19562"><img src="https://img.shields.io/badge/paper-arXiv-red" alt="arXiv"></a>
  <a href="wiki/Home.md"><img src="https://img.shields.io/badge/docs-wiki-orange" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue" alt="MIT licence"></a>
  <a href="wiki/Licensing.md"><img src="https://img.shields.io/badge/assets-commercial%20use%20OK-blue" alt="Assets usable commercially"></a>
</p>

<p align="center"><img src="images/readme_tasks.jpg" alt="The ten DROID tasks under Default" width="100%"></p>

REALM is a simulation benchmark for generalization in robotic manipulation. A policy runs seeded table-top tasks
under **17 settings** (the unperturbed `Default` and 16 visual, semantic and behavioural perturbations), and the
report gives its success rate per (task, setting) cell. REALM 1.5.0 is the DROID release: the Franka Panda with a
Robotiq 2F-85 gripper on Isaac Lab 3.0.0 (Isaac Sim 6.2) with NVIDIA SimReady objects.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/readme_throughput_dark.png">
  <img src="images/readme_throughput.png" alt="Throughput: REALM 1.x 11.5 environment steps per second, REALM 1.5 71.5, 6.2 times faster" width="100%">
</picture>

<sub>One L40S, debug policy, 32 rollouts x 300 steps, wall clock from launch to exit; each version at its fastest
setting (1.x: 4 envs, 1.5: 32 envs, PhysX). Scenes differ (1.x HDRI, 1.5 twin stage), so read it as indicative.</sub>

> [!TIP]
> **Friendly licensing.** Code is MIT; every asset REALM ships is CC-BY-4.0, CC0, MIT or Apache-2.0, so research and
> commercial use are both fine with attribution.\*
>
> <sub>\* NVIDIA's assets (robot model, `V-BG` rooms) are fetched under NVIDIA's terms, and third-party terms can
> change: see [Licensing](wiki/Licensing.md) and comply with each provider's licence.</sub>

> [!WARNING]
> Results are not comparable with the paper; see [Reproducibility](wiki/Reproducibility.md) to reproduce them.

## The tasks

The ten tasks are twins of the 1.x scenes, each in its own room. Every task is scored by a ladder of stages;
`binary_SR` is 1 when the last stage holds ([Task catalogue](wiki/Tasks.md)). The figure at the top shows, in ID order, the policy's
exterior camera under `Default`: pi0.5 rollouts mid-task, and step 0 for `stack_cubes` and `push_switch`.

| ID | Task | Skill | ID | Task | Skill |
|---:|---|---|---:|---|---|
| 0 | `put_green_block_into_bowl` | put | 5 | `pick_water_bottle` | pick |
| 1 | `put_banana_into_box` | put | 6 | `stack_cubes` | stack |
| 2 | `rotate_marker` | rotate | 7 | `push_switch` | push |
| 3 | `rotate_mug` | rotate | 8 | `open_drawer` | open_drawer |
| 4 | `pick_spoon` | pick | 9 | `close_drawer` | close_drawer |

## The 17 settings

One setting applies per cell. Every random draw is made at plan time from a seeded stream (default seed 1234), so a
cell's scenes are the same on every host and engine. Perturbations change the scene specification, never the
simulator.

| Family | Settings | What changes |
|---|---|---|
| Default | `Default` | Nothing: the unperturbed scene and instruction |
| Visual | `V-AUG`, `V-VIEW`, `V-SC`, `V-LIGHT`, `V-BG` | Image blur/sharpen and gain, a real DROID camera pose, swapped and added distractors, light intensity and colour temperature, one of four rooms |
| Semantic | `S-PROP`, `S-LANG`, `S-MO`, `S-AFF`, `S-INT` | Only the instruction: object properties, paraphrased verbs, spatial relations, affordances, world knowledge |
| Behavioural | `B-HOBJ` | The main object's mass and, if articulated, its joint dynamics |
| Combined | `SB-NOUN`, `SB-VRB`, `VB-POSE`, `VB-MOBJ`, `VSB-NOBJ` | A distractor promoted to main object, a changed skill, a new object pose, anisotropic object scaling, an object of a category DROID never saw |

Each of the 16 perturbations at step 0, on a different task each time (instructions the setting rewrites are quoted;
compare with the `Default` frames above):

<p align="center"><img src="images/readme_perturbations.jpg" alt="The 16 perturbations, one task each" width="100%"></p>

Not every setting applies to every task: `push_switch` refuses `SB-NOUN`, `SB-VRB` and `VSB-NOBJ`, and the drawer
tasks refuse `SB-VRB`, `VB-MOBJ` and `VSB-NOBJ`. Ranges, refused cells and sampling rules:
[Scenes and perturbations](wiki/Tasks-and-Perturbations.md).

## Install and run

A Linux host with an NVIDIA GPU and Docker or Apptainer runs the simulation; [uv](https://docs.astral.sh/uv/) runs
the host tools.

```sh
uv sync --locked
./setup.sh --docker                                  # or: ./setup.sh --apptainer --sif-path /path/to/realm.sif
./setup.sh --assets --data-path /path/to/realm/data  # SimReady catalogue
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none \
  --task_id 0 --perturbation_id 0 --repeats 1 --max_steps 20 \
  --model_type debug --model_name debug --port 0 --experiment_name first --log_dir /logs
```

The DROID robot file is Isaac Sim's Nucleus `franka.usd` (variant `Gripper=Robotiq_2F_85`), used under NVIDIA's
Isaac Sim asset terms and not redistributed by REALM; `setup.sh --assets` does not download it. On a node with network
access Isaac Lab opens it from NVIDIA's asset server (`ISAAC_NUCLEUS_DIR`). For offline nodes, fetch it once from a
node with network access: `scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus`
mirrors `franka.usd` and every USD, MDL and texture file it references, with a SHA-256 manifest, into
`$REALM_DATA_PATH/realm_assets/nucleus`. When that manifest is present, the container entrypoint sets
`REALM_NUCLEUS_DIR` to the mirror and the robot loads from it. Add `--verify-only` to check the mirror: it exits with
`DROID asset mirror missing or changed: [...]` when it is absent or a file differs. REALM keeps no other copy and runs no
check before launch, so on an offline node without the mirror the simulator fails to open the remote `franka.usd`
when it spawns the robot.

[Installation](wiki/Installation.md), [Quickstart](wiki/Quick-Start.md), [Docker and Apptainer](wiki/Containers.md).
`uv run make check` runs the host checks.

## Documentation

- [Installation](wiki/Installation.md), [Quickstart](wiki/Quick-Start.md), [Docker and Apptainer](wiki/Containers.md)
- [Task catalogue](wiki/Tasks.md), [Scenes and perturbations](wiki/Tasks-and-Perturbations.md),
  [Control modes](wiki/Control-Modes.md), [Result columns](wiki/Result-Columns.md)
- [Known issues](wiki/Known-Issues.md), [Reproducibility](wiki/Reproducibility.md),
  [Release notes](wiki/Release-Notes.md), [Licensing](wiki/Licensing.md)

## Licensing and acknowledgments

REALM's code is [MIT](LICENSE) and the assets the release ships are CC-BY-4.0, CC0, MIT or Apache-2.0, so commercial
use is allowed with attribution. The NVIDIA Isaac Sim assets (the robot USD, the KLT bin and the `V-BG` rooms) are not
shipped: they are fetched from NVIDIA under NVIDIA's terms. Every component, its licence and the credit it needs:
[Licensing](wiki/Licensing.md).

This work was supported by the European Union's Horizon Europe projects AGIMUS (No. 101070165), euROBIN (No. 101070596),
ERC FRONTIER (No. 101097822), and ELLIOT (No. 101214398). Pavlo Yefanov (PY) and Georgy Ponimatkin (GP) were also partly
supported by Grant Agency of the Czech Technical University in Prague under allocations SGS25/158/OHK3/3T/13 (PY) and
SGS25/156/OHK3/3T/13 (GP). Martin Sedlacek was partly supported by the ELLIS Unit Amsterdam as part of the MSc Honours Programme.
Compute resources and infrastructure were supported by the Ministry of Education, Youth and Sports of the Czech Republic
through the e-INFRA CZ (ID:90254) and by the European Union's Horizon Europe project CLARA (No. 101136607).


## Citation

If you use REALM, please cite:

```bibtex
@article{sedlacek2025realm,
         title={REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation},
         author={Martin Sedlacek and Pavlo Yefanov and Georgy Ponimatkin and Jai Bardhan and Simon Pilc and Mederic Fourmy and Evangelos Kazakos and Cees G. M. Snoek and Josef Sivic and Vladimir Petrik},
         journal = {arXiv preprint arXiv:2512.19562},
         year={2025}
}
```
