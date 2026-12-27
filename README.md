<p align="center"><img src="images/realm_logo.png" alt="REALM logo" width="240"></p>

<h1 align="center">REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation</h1>

<p align="center">
  <a href="https://martin-sedlacek.com/realm"><img src="https://img.shields.io/badge/project-page-brightgreen?style=for-the-badge" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2512.19562"><img src="https://img.shields.io/badge/paper-arXiv-red?style=for-the-badge" alt="arXiv"></a>
  <a href="wiki/Home.md"><img src="https://img.shields.io/badge/docs-wiki-orange?style=for-the-badge" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue?style=for-the-badge" alt="MIT licence"></a>
  <a href="wiki/Licensing.md"><img src="https://img.shields.io/badge/assets-commercial%20use%20OK-blue?style=for-the-badge" alt="Assets usable commercially"></a>
</p>

![The ten DROID tasks under Default](images/readme_tasks.jpg)


REALM is a simulation benchmark for generalization in robotic manipulation. We target table-top tasks
under **16 distinct perturbation settings** (visual, semantic and behavioural). REALM is currently supporting only the DROID platform (Franka Panda with a
Robotiq 2F-85 gripper) and runs on Isaac Lab 3.0.0.

## News

- **[2026-12-26]** **v1.5 is out!** Runs more than **16× faster** than v1.0, ships with a more permissive licensing and adds support for Newton (MuJoCo-Warp).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/readme_table1_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="images/readme_table1.png">
  <img src="images/readme_table1.png" alt="REALM versions at stock settings, environment steps per second: v0.1 5.0 at 1 env, v1.0 23.3 at 4 envs, v1.5 391.3 at its maximum (16.8 times v1.0)">
</picture>

<sub>**Fig. I:** maximum throughput comparison with previous REALM versions on a single L40S GPU.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/readme_table2_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="images/readme_table2.png">
  <img src="images/readme_table2.png" alt="Three simulators at 32 parallel environments with equalized cameras, environment steps per second: REALM 159.7, RoboLab 151.9, RoboDojo 22.5">
</picture>

<sub>**Fig. II:** comparison with other benchmarks under equalized settings (e.g., num of parallel envs, rendering resolution and num physics steps) on a single L40S GPU.</sub>

> [!TIP]
> **New licensing.** Codebase is MIT licensed and bundled assets are CC-BY-4.0, CC0, MIT, or Apache-2.0, permitting academic and commercial use with attribution as of December 26, 2026. 

> [!TIP]
> **Newton support (experimental).** REALM 1.5 now also supports Newton (MuJoCo-Warp) as a physics engine. You can enable this with `--sim_preset newton`; see [Known issues](wiki/Known-Issues.md#limitations) for Newton's gaps.

> [!WARNING]
> Third-party terms (including NVIDIA assets fetched at install) may change—please read the full disclaimer in [Licensing and acknowledgments](#licensing-and-acknowledgments) and [Licensing wiki](wiki/Licensing.md) before use.

> [!WARNING]
> Results are not 1:1 comparable with the paper, which used v0.1; see [Reproducibility](wiki/Reproducibility.md) for more information.

## Getting Started

### Installation

Requires a Linux host with an NVIDIA GPU, Docker (or Apptainer), and uv (used by `setup.sh --assets` to download and prepare assets on the host). If all these are present, you can run:

```sh
./setup.sh --docker                    # or: ./setup.sh --apptainer
./setup.sh --assets                    # downloads & prepares assets into ./data (override with --data-path <dir>)
source ~/.bashrc                       # loads REALM_DATA_PATH written by setup.sh
./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none \
  --task_id 0 --perturbation_id 0 --repeats 1 --max_steps 20 \
  --model_type debug --model_name debug --port 0 --experiment_name first --log_dir /logs
```

> [!WARNING]
> For installation in offline settings (e.g., some HPC clusters), please see
> [Offline / HPC nodes](wiki/Installation.md#offline--hpc-nodes-nucleus-mirror).

See [Installation](wiki/Installation.md) for full details and [Quickstart](wiki/Quick-Start.md) for next steps toward evluating a policy in REALM.

### Host Tools (optional)

You can also separately install our lightweight host tools environment with [uv](https://docs.astral.sh/uv/). This includes a web-based results viewer, scene editor and a set of offline tests to verify code integrity.

We recommend that you run these first with:
```sh
uv sync --locked
uv run make check
```

## Tasks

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

## Perturbations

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

![The 16 perturbations, one task each](images/readme_perturbations.jpg)

Not every setting applies to every task: `push_switch` refuses `SB-NOUN`, `SB-VRB` and `VSB-NOBJ`, and the drawer
tasks refuse `SB-VRB`, `VB-MOBJ` and `VSB-NOBJ`. Ranges, refused cells and sampling rules:
[Perturbations](wiki/Perturbations.md).

## Documentation

- [Installation](wiki/Installation.md), [Quickstart](wiki/Quick-Start.md), [Evaluating policies](wiki/Evaluating-Policies.md)
- [Task catalogue](wiki/Tasks.md), [Perturbations](wiki/Perturbations.md)
- [Known issues](wiki/Known-Issues.md), [Reproducibility](wiki/Reproducibility.md),
  [Licensing](wiki/Licensing.md)

## Licensing and acknowledgments

REALM's source code is licensed under the [MIT License](LICENSE), and the bundled scene and asset library is
licensed under CC-BY-4.0, CC0, MIT, or Apache-2.0. To the best of the authors' knowledge as of December 26, 2026,
these terms permit both academic and commercial use subject to the applicable attribution requirements.

Certain third-party assets (including NVIDIA Isaac Sim assets such as the robot model and some `V-BG` room scenes) are not
redistributed by REALM and are fetched directly from their providers at installation under those providers' own
terms. A component-by-component summary and attribution list is maintained in [Licensing](wiki/Licensing.md).
**Disclaimer:** All third-party licence information is provided "as is" for informational convenience only, reflects
the terms as reviewed on December 26, 2026, and does not constitute legal advice. Third-party providers may amend
their terms at any time without notice, and the REALM authors assume no obligation to monitor or update these
summaries. End users are solely responsible for independently verifying and complying with all applicable
third-party licences, and the authors disclaim any liability for non-compliance.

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

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Isaac%20Sim-6.2-76B900" alt="Isaac Sim 6.2">
  <img src="https://img.shields.io/badge/Isaac%20Lab-3.0.0-76B900" alt="Isaac Lab 3.0.0">
  <img src="https://img.shields.io/badge/Newton-1.9-76B900" alt="Newton 1.9">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License MIT"></a>
</p>
