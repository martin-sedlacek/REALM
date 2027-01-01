<p align="center"><img src="images/realm_logo.png" alt="REALM logo" width="240"></p>

<h1 align="center">REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation</h1>

<p align="center">
  <a href="https://martin-sedlacek.com/realm"><img src="https://img.shields.io/badge/project-page-brightgreen?style=for-the-badge" alt="Project page"></a>
  <a href="https://ieeexplore.ieee.org/document/11513985/"><img src="https://img.shields.io/badge/paper-IEEE%20RA--L-00629B?style=for-the-badge" alt="IEEE RA-L"></a>
  <a href="https://arxiv.org/abs/2512.19562"><img src="https://img.shields.io/badge/paper-arXiv-red?style=for-the-badge" alt="arXiv"></a>
  <a href="wiki/Home.md"><img src="https://img.shields.io/badge/docs-wiki-orange?style=for-the-badge" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-blue?style=for-the-badge" alt="MIT licence"></a>
  <a href="wiki/Licensing.md"><img src="https://img.shields.io/badge/assets-commercial%20use%20OK-blue?style=for-the-badge" alt="Assets usable commercially"></a>
</p>

![REALM benchmark action shots](images/readme_teaser.jpg)


REALM is a simulation benchmark for generalization in robotic manipulation. We target table-top tasks
under **16 distinct perturbation settings** (visual, semantic and behavioural). REALM is currently designed primarily for the [DROID](https://droid-dataset.github.io) platform (Franka Panda with a
Robotiq 2F-85 gripper), with drop-in support for the [RH20T](https://rh20t.github.io) platform (UR5e with a Robotiq 2F-85 gripper). The benchmark currently runs on Isaac Lab 3.0.0 with open-source assets.


## News

- **[2026-12-31]** **v1.5.1 is out!** Added support for the **RH20T** embodiment (UR5e + Robotiq 2F-85, enable with `--robot RH20T`) and improved documentation.
- **[2026-12-26]** **New licensing.** REALM now ships with much more permissive licensing from v 1.5 onwards. All bundled assets are CC-BY-4.0, CC0, MIT, or Apache-2.0 - permitting academic and commercial use with attribution. 
- **[2026-12-26]** **Newton support (experimental).** REALM now supports Newton (MuJoCo-Warp) as a physics engine. Enable it with `--sim_preset newton`!
- **[2026-12-26]** **v1.5 is out!** Runs more than **16× faster** than v1.0!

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



## Getting Started

  > [!WARNING]
  > Third-party terms (including NVIDIA assets fetched at install) may change—please read the full disclaimer in [Licensing and acknowledgments](#licensing-and-acknowledgments) and [Licensing wiki](wiki/Licensing.md) before use.

  > [!WARNING]
  > Results are not 1:1 comparable with the paper, which used v0.1; see [Reproducibility](wiki/Reproducibility.md) for more information.

> [!TIP]
> For installation in offline settings (e.g., some HPC clusters), please see
> [Offline / HPC nodes](wiki/Installation.md#optional-offline--hpc-node-setup).

### Installation

Requires a Linux host with an NVIDIA GPU, [Docker](https://docs.docker.com/engine/install/) (or [Apptainer](https://apptainer.org/docs/admin/main/installation.html)), and the [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager (used by `setup.sh --assets` to download and prepare assets on the host). See [Installation](wiki/Installation.md) for full details. If all these requirements are present, you can run:

```sh
./setup.sh --docker                    # or: ./setup.sh --apptainer
./setup.sh --assets                    # downloads & prepares assets into ./data (override with --data-path <dir>)
```

Install the local tools environment with [uv](https://docs.astral.sh/uv/) (no GPU or container required) and verify the installation first via the offline test suite:
```sh
source ~/.bashrc                       # loads REALM_DATA_PATH written by setup.sh
uv sync --locked
uv run make check
```

Next, try a short debug run without a policy to verify that the simulation works (this requires a compatible GPU):
```sh
source ~/.bashrc                  
./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none \
  --task_id 0 --perturbation_id 0 --repeats 1 --max_steps 20 \
  --model_type debug --model_name debug --port 0 --experiment_name first
```
This runs a single rollout for 20 steps (1.33s) with a dummy policy that holds the robot stationary at its reset pose. You can check the resulting video and captured metrics from the run inside the `logs/` folder, or use the results viewer tool (see [Tools](#optional-tools) below).

For next steps, see [Quickstart](wiki/Quick-Start.md) for a guide to evaluating a policy in REALM.

### *(optional)* Tools

 The local uv environment also includes a web-based results viewer and a task/scene authoring tool (see [Tools](wiki/Tools.md) for more information). To launch the results viewer and view the output of the debug run:
```sh
uv run streamlit run tooling/realm_viewer/dashboard.py
# reads `./logs` by default; override with `REALM_LOGS=/path/to/logs`
```

## Tasks

REALM currently only supports the set of 10 atomic tasks from DROID (see below). This pools together slightly modified variations of the original paper's two task sets, REALM-base (8 pick-and-place tasks) and REALM-articulated (2 drawer tasks). Each task supports all viable perturbation settings, yielding 161 distinct settings.

Every task is scored with `task progression` based on a sequence of stages to be performed in order, such as reach, grasp, lift, place, etc. (see [Tasks](wiki/Tasks.md)). The `binary success rate` is awarded when the last stage check is passed, regardless of task progression.

### DROID10

![The ten DROID10 tasks under Default](images/readme_tasks.jpg)


| ID | Instruction | Skill | Type | Distractors |
|---:|---|---|---|:---:|
| 0 | "put the green block in the bowl" | `put` | atomic | 5 |
| 1 | "put the banana in the box" | `put` | atomic | 4 |
| 2 | "rotate the marker" | `rotate` | atomic | 4 |
| 3 | "rotate the mug" | `rotate` | atomic | 3 |
| 4 | "pick up the spoon" | `pick` | atomic | 3 |
| 5 | "pick up the water bottle" | `pick` | atomic | 3 |
| 6 | "stack the green block on the yellow block" | `stack` | atomic | 2 |
| 7 | "push the light switch" | `push` | atomic | 0 |
| 8 | "open the top drawer" | `open` | atomic | 0 |
| 9 | "close the top drawer" | `close` | atomic | 0 |

## Perturbations

![The 16 perturbations, one task each](images/readme_perturbations.jpg)

Each perturbation randomizes one specific aspect of the task. Every random draw is made at plan time from a seeded stream (default seed 1234), so a
cell's scenes are the same on every host and engine. We categorize perturbations into 3 categories — visual, semantic, and behavioural. The table below briefly summarizes what changes in each of them, in respective order:

| Family | Settings | What changes |
|---|---|---|
| Default | `Default` | N/A |
| Visual | `V-AUG`, `V-VIEW`, `V-SC`, `V-LIGHT`, `V-BG` | Visual aspects: Image blur/sharpen and gain, camera poses, distractor instances, light intensity and colour, the background scene. |
| Semantic | `S-PROP`, `S-LANG`, `S-MO`, `S-AFF`, `S-INT` | The instruction: object properties, paraphrased verbs, spatial relations, affordances, world knowledge. |
| Behavioural | `B-HOBJ` | The main object's mass and, if articulated, its joint dynamics. |
| Combined | `SB-NOUN`, `SB-VRB`, `VB-POSE`, `VB-MOBJ`, `VSB-NOBJ` | A distractor becomes the main object, a changed skill required on the same manipulated object, a new object pose, changed object shape and proportions, a novel object of a category unseen in the data (e.g., DROID). |

Not every setting applies to every task: `push_switch` refuses `SB-NOUN`, `SB-VRB` and `VSB-NOBJ`, and the drawer
tasks refuse `SB-VRB`, `VB-MOBJ` and `VSB-NOBJ`. Perturbation ranges, refused cells and sampling rules are listed in
[Perturbations](wiki/Perturbations.md).

## Robots

![DROID (Franka Panda + Robotiq 2F-85) in REALM](images/robots_droid.jpg)

**[DROID](https://droid-dataset.github.io)** (`--robot DROID`, default) is the primary embodiment chosen for this benchmark. In our RA-L paper, we performed sys-id for this platform and support both joint-space and EE controllers in their exact real-world parametrization. We also conducted the paired setting real-to-sim verification for DROID policies.

![RH20T (UR5e + Robotiq 2F-85) in REALM](images/robots_ur5.jpg)

  > [!WARNING]
  > RH20T has an aligned controller, but no paired real-to-sim verification was done for this platform and it is not part of the standard benchmark.

**[RH20T](https://rh20t.github.io)** (`--robot RH20T`, UR5e fitted with the same
Robotiq 2F-85 gripper) can be swapped in as an alternative arm. We performed the same sys-id as for DROID to align the robot controller to real-world UR5e trajectories. However, we did not perform any real-to-sim verification for the RH20T arm, so this embodiment is not included in the official benchmarking. 

See [Robots](wiki/Robots.md) for more details on the available robots and their controllers. In future releases we aim to support more robots, primarily bimanual and humanoid platforms such as YAM and Unitree G1.

## Documentation

- [Installation](wiki/Installation.md)
- [Quickstart](wiki/Quick-Start.md)
- [Evaluating policies](wiki/Evaluating-Policies.md)
- [Tools](wiki/Tools.md)
- [Robots](wiki/Robots.md)
- [Tasks and skills](wiki/Tasks.md)
- [Perturbations](wiki/Perturbations.md)
- [Reproducibility](wiki/Reproducibility.md) 
- [Licensing](wiki/Licensing.md)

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
