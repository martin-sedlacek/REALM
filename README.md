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
  <source media="(prefers-color-scheme: dark)" srcset="images/readme_table1_dark.png">
  <img src="images/readme_table1.png" alt="REALM versions at stock settings, environment steps per second: v0.1 5.0 at 1 env, v1.1 23.3 at 4 envs and 27.7 at its maximum (16 envs), v1.5 160.7 at 32 envs and 401.9 at its maximum (384 envs)" width="100%">
</picture>

<sub>**I. REALM versions, stock settings** on a single L40S GPU. Two cameras: 1280x720 in v0.1 and v1.1, 320x180 in v1.5. Scenes
differ between versions, so read it as indicative. Maximum: 16 envs in v1.1, 384 in v1.5.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/readme_table2_dark.png">
  <img src="images/readme_table2.png" alt="Four simulators at 32 parallel environments with equalized cameras, environment steps per second: REALM v1.5 153.8, YAMLab 300.6, RoboLab 151.9, RoboDojo 22.5" width="100%">
</picture>

<sub>**II. Equalized cameras and step length**, 32 parallel envs on a single L40S GPU. Three cameras each, 320 px wide (320x180 in REALM and
RoboLab, 320x240 in YAMLab and RoboDojo). Each step is 8 physics ticks of 1/120 s (YAMLab's default is 4), except in RoboDojo,
which keeps its own 10 ticks of 1/250 s. Robots and scenes are each simulator's own.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/readme_table3_dark.png">
  <img src="images/readme_table3.png" alt="Best throughput of each simulator at stock settings, environment steps per second: REALM v1.5 401.9, YAMLab 413.9, RoboLab 121.6, RoboDojo 37.8" width="100%">
</picture>

<sub>**III. Maximum throughput, stock settings** on a single L40S GPU, each simulator with its own cameras and its fastest env
count (RoboDojo: 4 processes of 6 envs; the others: one process).</sub>

<sub>I to III: random noise on the current arm joints (no policy), every camera rendered every step, one run each, loading time
excluded.</sub>

> [!TIP]
> **New licensing.** Codebase is MIT licensed; every asset in REALM v1.5 is CC-BY-4.0, CC0, MIT or Apache-2.0, so both research and commercial usage is fine with proper attribution; see [Licensing](wiki/Licensing.md).
>
> > ⚠️ <sub>NVIDIA's assets are fetched under their terms as a third-party and can change. Please check and comply with each provider's licence.</sub>

> [!TIP]
> **New: Newton support.** Besides the default Isaac Sim PhysX + Kit RTX, REALM 1.5 runs on Newton (MuJoCo-Warp) with the OVRTX renderer; swap with one flag, `--sim_preset newton`. Report the two presets separately; see [CLI, engines, and presets](wiki/CLI-and-Engines.md) and the [Newton limitations](wiki/Release-Notes.md#known-limitations-on-newton--ovrtx).

> [!WARNING]
> Results are not 1:1 comparable with the paper, which uses an older version of the codebase; see [Reproducibility](wiki/Reproducibility.md) for more information.

## The tasks

The ten tasks are twins of the 1.x scenes, each in its own room. Every task is scored by a ladder of stages;
`binary_SR` is 1 when the last stage holds ([Task catalogue](wiki/Tasks.md)). The figure at the top shows, in ID order, the first frame of the
policy's exterior camera under `Default` (seed 1234, PhysX).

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
- [Evaluating policies](wiki/Evaluating-Policies.md), [CLI, engines, and presets](wiki/CLI-and-Engines.md),
  [Control modes](wiki/Control-Modes.md)
- [Task catalogue](wiki/Tasks.md), [Scenes and perturbations](wiki/Tasks-and-Perturbations.md),
  [Result columns](wiki/Result-Columns.md)
- [Known issues](wiki/Known-Issues.md), [Reproducibility](wiki/Reproducibility.md),
  [Release notes](wiki/Release-Notes.md), [Licensing](wiki/Licensing.md)

## Licensing and acknowledgments

REALM's code is [MIT](LICENSE) and the assets the release ships are CC-BY-4.0, CC0, MIT or Apache-2.0, so commercial
use is allowed with attribution. 

However, please note that NVIDIA Isaac Sim assets are fetched from NVIDIA under their third-party terms, which can change. Please check and comply with each
provider's licence before use. Every component, its licence and the credit it needs is listed in
[Licensing](wiki/Licensing.md). This is for informative purposes and convenience only - the authors cannot be held accountable for licensing-related issues.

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
         journal={IEEE Robotics and Automation Letters (RA-L)},
         year={2026}
}
```
