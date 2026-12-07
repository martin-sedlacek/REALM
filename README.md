# REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation

<p align="center">
  <a href="https://martin-sedlacek.com/realm"><img src="https://img.shields.io/badge/project-page-brightgreen" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2512.19562/"><img src="https://img.shields.io/badge/paper-preprint-red" alt="arXiv"></a>
  <a href="wiki/Home.md"><img src="https://img.shields.io/badge/doc-page-orange" alt="Documentation"></a>
  <a href="https://github.com/martin-sedlacek/REALM_v2/issues"><img src="https://img.shields.io/badge/issues-private-yellow" alt="Issues"></a>
</p>

<p align="center"><img src="images/readme_hero.jpg" alt="DROID on the pick_water_bottle twin; YAM bimanual and G1D on the pick_spoon twin" width="100%"></p>

REALM is a simulation benchmark for generalization in robotic manipulation. A policy runs seeded table-top
tasks under **17 settings** (the unperturbed `Default` and 16 visual, semantic and behavioural perturbations),
and the report gives its success rate per (task, setting) cell. Version 2.5.9 runs on Isaac Lab 3.0.0
(Isaac Sim 6.2) with NVIDIA SimReady objects.

> [!WARNING]
> **2.x results are not comparable with the paper.** The paper's numbers were produced on the 1.x line
> (OmniGibson), with different physics, rendering, assets and stages. To reproduce them use the `v0.1.1`
> release; the last 1.x line is the `v1.0.0` tag. See [Reproducibility](wiki/Reproducibility.md).

> [!IMPORTANT]
> **Licences.** REALM's code is MIT and REALM's own assets and scans are CC-BY-4.0. The DROID robot is NVIDIA Isaac
> Sim's Nucleus `franka.usd` (Robotiq_2F_85 variant), fetched at install under NVIDIA's Isaac Sim asset terms and
> not redistributed by REALM ([Install](#install)). See [Licensing](#licensing-and-acknowledgments).

| | |
|---|---|
| **Benchmark** | The DROID twin suite (`REALM_DROID10_TWIN`): 8 tasks x 17 settings, 134 runnable cells |
| **Robots** | DROID (Franka Panda + Robotiq 2F-85), YAM (single arm, and crank bimanual in ABC's cell), G1D (Unitree G1-D torso with Dex1 grippers) |
| **Engines** | Isaac Sim PhysX + Kit RTX (default) · Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`) |
| **Policies** | openpi checkpoints (e.g. pi05) over websocket, plus DreamZero, LBM, UnifoLM, YAMLab and a no-server debug policy |

## The tasks

The eight DROID tasks are twins of the 1.x scenes, each on its own rebuilt stage
([REALM10 twins](wiki/REALM10-Twins.md)). Every task is scored by a ladder of stages (for example
REACH → GRASP → LIFT_SLIGHT → MOVE_CLOSE → PLACE_INTO); `binary_SR` is 1 when the last stage holds.

<p align="center"><img src="images/readme_twins.jpg" alt="The eight DROID twin tasks" width="100%"></p>

| ID | Task | Skill | ID | Task | Skill |
|---:|---|---|---:|---|---|
| 0 | `put_green_block_into_bowl` | put | 4 | `pick_spoon` | pick |
| 1 | `put_banana_into_box` | put | 5 | `pick_water_bottle` | pick |
| 2 | `rotate_marker` | rotate | 6 | `stack_cubes` | stack |
| 3 | `rotate_mug` | rotate | 7 | `push_switch` | push |

`open_drawer` and `close_drawer` (IDs 8 and 9) run on DROID; the other robots refuse them (`NotImplementedError`). The
planner refuses `push_switch` under `SB-NOUN` and `VSB-NOBJ`. Ladders, prompts and objects per task:
[Task catalogue](wiki/Tasks.md).

## The 17 settings

One setting applies per cell. Every random draw is made at plan time from a seeded stream (default seed 1234), so a
cell's scenes are the same on every host and engine. Perturbations change the scene specification, never the
simulator.

| Family | Settings | What changes |
|---|---|---|
| Default | `Default` | Nothing: the unperturbed scene and instruction |
| Visual | `V-AUG`, `V-VIEW`, `V-SC`, `V-LIGHT`, `V-BG` | Image blur/sharpen and gain, a real DROID camera pair, swapped and added distractors, light intensity and colour temperature, one of four rooms |
| Semantic | `S-PROP`, `S-LANG`, `S-MO`, `S-AFF`, `S-INT` | Only the instruction: object properties, paraphrased verbs, spatial relations, affordances, world knowledge |
| Behavioural | `B-HOBJ` | The main object's mass and, if articulated, its joint dynamics |
| Combined | `SB-NOUN`, `SB-VRB`, `VB-POSE`, `VB-MOBJ`, `VSB-NOBJ` | A distractor promoted to main object, a changed skill, a new object pose, anisotropic object scaling, an object of a category DROID never saw |

The policy's exterior camera at step 0 of `put_banana_into_box` under `Default` and eleven perturbations. `SB-NOUN`,
`SB-VRB` and `VSB-NOBJ` also rewrite the instruction (quoted); `B-HOBJ` changes only the physics:

<p align="center"><img src="images/readme_perturbations.jpg" alt="put_banana_into_box under Default and the visual and behavioural settings" width="100%"></p>

The semantic settings keep the scene and rewrite the instruction "put the banana in the box":

| Setting | Example instruction |
|---|---|
| `S-PROP` | Put the curved yellow fruit into the open brown rectangular container. |
| `S-LANG` | Place banana in box. |
| `S-MO` | Put the fruit beside the lemon into the container holding the orange. |
| `S-AFF` | Put the fruit I could peel in long strips for a snack into the packing container. |
| `S-INT` | Put the fruit associated with potassium into the container made from corrugated paperboard. |

Exact ranges, refused cells and sampling rules: [Scenes and perturbations](wiki/Tasks-and-Perturbations.md).

## Robots

DROID runs on its own engine (`realm/eval.py`); G1D and YAM run on the shared engine (`realm/shared_eval.py`). A
shared robot given `--task_id` runs the same twin scene as DROID; it also has 76 native task specifications in 9
suites (`--task SUITE/name`). Each robot below stands at the `pick_spoon` twin, after the reset has settled:

<table>
<tr>
<td width="33%"><img src="images/readme_robot_droid.jpg" alt="DROID"></td>
<td width="33%"><img src="images/readme_robot_yam.jpg" alt="YAM"></td>
<td width="33%"><img src="images/readme_robot_g1d.jpg" alt="G1D"></td>
</tr>
<tr>
<td><b>DROID</b> · Franka Panda + Robotiq 2F-85 · 8 joint or 7 Cartesian actions · 15 Hz</td>
<td><b>YAM</b> · single arm · 7 actions · 30 Hz</td>
<td><b>G1D</b> · Unitree G1-D torso, Dex1 grippers · 16 actions · 30 Hz</td>
</tr>
<tr>
<td width="33%"><img src="images/readme_robot_yam_crank.jpg" alt="YAM crank bimanual"></td>
<td></td>
<td></td>
</tr>
<tr>
<td><b>YAM_crank_bimanual_aligned_pd_control</b> · two YAM arms, crank fingers · 14 actions · 30 Hz</td>
<td></td>
<td></td>
</tr>
</table>

Profiles, rates, cameras and adapters: [Robots](wiki/Robots.md). The swappable Specialist and YUBI grippers run on
PhysX only ([Grippers](wiki/Grippers.md)); the G1 and official Unitree G1 profiles are registered but parked.

## What the policy sees

Cameras render on demand, when the policy asks for a new action chunk. DROID gets an exterior and a wrist view
(320 x 180 by default, 1280 x 720 with `--full-res`); the shared robots get a head view and one wrist view per arm
(YAM head 320 x 180, G1D 320 x 240 by default; [Observations](wiki/Observations.md)). The step-0 views of
`put_banana_into_box`, rendered with `--full-res`:

<p align="center"><img src="images/readme_policy_views.jpg" alt="DROID exterior and wrist views, YAM bimanual and G1D head views" width="100%"></p>

## Install

A Linux host with an NVIDIA GPU and Docker or Apptainer runs the simulation; [uv](https://docs.astral.sh/uv/) runs
the host tools.

```sh
git clone https://github.com/martin-sedlacek/REALM_v2.git && cd REALM_v2
uv sync --locked
./setup.sh --docker                                  # or: ./setup.sh --apptainer --sif-path /path/to/realm.sif
./setup.sh --assets --data-path /path/to/realm/data  # SimReady catalogue; set HF_TOKEN if Hugging Face rate-limits you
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

The shared-engine robots also need `scripts/prepare_assets.sh --data-path /path/to/realm/data` (objects, rooms,
HDRIs). Offline nodes and the robot asset mirror: [Installation](wiki/Installation.md).

## First evaluation

```sh
export REALM_DATA_PATH=/path/to/realm/data
./scripts/run_docker.sh python -u examples/02_evaluate.py --viz none \
  --task_id 0 --perturbation_id 0 --repeats 1 --max_steps 20 \
  --model_type debug --model_name debug --port 0 --experiment_name first --log_dir /logs
```

This runs one rollout of `put_green_block_into_bowl` under `Default` with a holding policy (no server needed) and
writes the reports, the plan, the trajectories and a video under `logs/first/debug/`. With Apptainer, export
`REALM_SIF` and use `./scripts/run_apptainer.sh`. Add `--robot G1D` (or `YAM_crank_bimanual_aligned_pd_control`, ...) to run the same twin on
another robot, and `--sim_preset newton` to run on Newton + OVRTX ([Quickstart](wiki/Quick-Start.md)).

## Evaluate a policy

Start a policy server outside the container, for example an [openpi](https://github.com/Physical-Intelligence/openpi)
DROID checkpoint, from an openpi checkout:

```sh
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_full_droid_finetune --policy.dir=gs://openpi-assets/checkpoints/pi05_droid_jointpos
```

Then evaluate one cell inside the container (here `pick_spoon` under `VB-POSE`):

```sh
python -u examples/02_evaluate.py --viz none \
  --task_id 4 --perturbation VB-POSE --repeats 25 --max_steps 800 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name my_eval --run_id ckpt_5k --log_dir /logs
```

| Entry point | Use |
|---|---|
| `examples/02_evaluate.py` | One environment at a time |
| `examples/04_vector_evaluate.py` | Several environments per simulator (`--num_envs`), optionally `--batched_inference` |
| `examples/01_pi0_eval.py` | The Python API: `launch` a preset, call `realm.eval.evaluate` |

`--model_type` picks the adapter: `openpi` (DROID, G1D, YAM), `dreamzero` (DROID), `openpi_g1`, `lbm`, `unifolm`
(G1D), `openpi_yam`, `yamlab` (YAM) or `debug`. Clients for servers that are not REALM's live in
[`packages/`](packages): openpi's websocket client, a batched openpi server for `--batched_inference`, and the
AIRoA-0, UnifoLM and DreamZero clients. A full DROID sweep is 134 cells of 25 rollouts; on Slurm, submit one job per
cell with `scripts/cluster_evals/run_evals_for_ckpt.sh`. Rerun a command with `--resume` to finish an interrupted
cell. See [Evaluating policies](wiki/Running-Evaluations.md) and [Cluster runs](wiki/Cluster-and-Parallel-Runs.md).

## Results

Each cell writes under `<log_dir>/<experiment_name>/<model_name>[/<run_id>]`:

```text
reports/<task>_<setting>.csv            one row per rollout
reports/<task>_<setting>.summary.json   success rate, 95% credible interval, mean progression
plans/<task>_<setting>.jsonl            the sampled scene of every rollout, written before execution
qpos/, actions/, videos/                trajectories and MP4s, as Parquet
```

The main report columns are `binary_SR` (every stage held), `task_progression` (fraction of stages reached) and
`stage` (the first stage not reached, `SUCCESS`, or a simulator-fault verdict such as `PHYSICS_NAN`); the rest are
motion, contact and failure metrics ([Result columns](wiki/Result-Columns.md),
[Simulator faults and metrics](wiki/Faults-and-Metrics.md)). Check a run with
`python -m realm check-run <run dir> --repeats N --video`, and browse it with
`REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py`
([Results and artifacts](wiki/Logging.md)).

## Engines

| `--sim_preset` | Physics | Renderer | Use |
|---|---|---|---|
| `physx` (default) | Isaac Sim PhysX | Kit RTX | Benchmark runs; the configuration accepted on the DROID twins |
| `newton` | Newton MuJoCo-Warp | OVRTX | Faster stepping on most robots; open items in [Newton TODO](wiki/Newton-TODO.md) |
| `smoke` | Newton MuJoCo-Warp | Warp rasterizer | Plumbing tests only; its images are not valid policy input |
| `steel` | Newton with Skild AI's Steel solver | OVRTX | Experimental and parked ([Steel TODO](wiki/Steel-TODO.md)) |

Keep runs on different presets, robots, versions or camera sizes apart; they are different conditions
([Engines and presets](wiki/Engines.md)).

## Documentation

The [user guide](wiki/Home.md) covers:

- **Getting started:** [Installation](wiki/Installation.md), [Quickstart](wiki/Quick-Start.md),
  [Docker and Apptainer](wiki/Containers.md)
- **Concepts:** [How an episode runs](wiki/Simulation-101.md), [Engines and presets](wiki/Engines.md),
  [Scenes and perturbations](wiki/Tasks-and-Perturbations.md), [Control modes](wiki/Control-Modes.md),
  [Observations](wiki/Observations.md), [Render on demand](wiki/Render-On-Demand.md),
  [Simulator faults and metrics](wiki/Faults-and-Metrics.md)
- **Tasks and robots:** [Task catalogue](wiki/Tasks.md), [REALM10 twins](wiki/REALM10-Twins.md),
  [Robots](wiki/Robots.md)
- **Workflows:** [Evaluating policies](wiki/Running-Evaluations.md), [Results and artifacts](wiki/Logging.md),
  [Cluster runs](wiki/Cluster-and-Parallel-Runs.md), [Adding tasks and robots](wiki/Adding-a-Task.md),
  [Performance and profiling](wiki/Performance.md)
- **Reference:** [Command line](wiki/CLI-Reference.md), [Environment variables](wiki/Environment-Variables.md),
  [Result columns](wiki/Result-Columns.md), [Known issues](wiki/Known-Issues.md), [Architecture](wiki/Architecture.md)

**Development notes** (maintainer logs, not user documentation): [Status](wiki/Status.md),
[Verification protocol](wiki/Verification-Protocol.md), [Benchmark parity](wiki/Benchmark-Parity.md) and the rest
listed on the [guide's home page](wiki/Home.md#development-notes). Contributor rules: [AGENTS.md](AGENTS.md),
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licensing and acknowledgments

REALM's source code is released under the [MIT License](LICENSE) ("Copyright (c) 2026 REALM contributors"). REALM 1.x
was released under the MIT License, "Copyright (c) REALM contributors"; the 1.x-derived code, configs, task language
and camera poses keep that notice, which `LICENSE` carries. The MIT License covers the code only: assets keep the
terms below, and third-party simulator terms apply independently.

REALM's own assets are [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/): the REALM-authored props and scans
under `custom_assets/` (among them the push switch and the drawer cabinet), the generated twin room proxies and the
twin furniture geometry.

Third-party code and assets, with the credit each needs:

- [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) (the objects, the catalogue and the
  tile textures of the twin furniture): CC-BY-4.0. REALM wraps them, rebuilds their colliders, and tints and copies
  textures.
- [Palatial NV Asset Library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library) (11 objects):
  CC-BY-4.0, modified as above.
- [ForgeCAD SimReady assets](https://huggingface.co/datasets/ForgeCAD/simready-assets) (the drinking glass): CC-BY-4.0.
- [Poly Haven](https://polyhaven.com/license) HDRIs and the ten twin panoramas: CC0 (no credit required; resized to
  4096x2048).
- The dry-erase marker of `rotate_marker`: from the YCB-Video dataset, Copyright (c) 2017 Yu Xiang, MIT License,
  converted to USD by [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab) (`assets/objects/ycb`). The upstream
  [YCB object set](https://registry.opendata.aws/ycb-benchmarks/) is CC-BY-4.0.
- The DROID camera extrinsics pool (`realm/config/env/camera_extrinsics.yaml`): the recalibrated external-camera
  extrinsics of DROID-3D (Bardhan, Sivic, Petrik, "DepthWorld: 3D World Model for Robot Manipulation", CoRL 2026,
  [project page](https://www.jaibardhan.com/depthworld), code [Jai2500/depthworld](https://github.com/Jai2500/depthworld)
  under the MIT License), licensed under CC-BY-4.0. DROID-3D is derived from DROID (Khazatsky et al., "DROID: A
  Large-Scale In-The-Wild Robot Manipulation Dataset", RSS 2024, [droid-dataset.github.io](https://droid-dataset.github.io)),
  CC-BY-4.0. REALM inverts the extrinsics to camera poses in the robot base frame and filters them; the notices are in
  the file's header.
- The vendored openpi client (`packages/openpi-client`, from
  [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)): Apache-2.0, with its
  [licence](packages/openpi-client/LICENSE).
- The Franka Panda description (Franka Robotics' `franka_description` / `franka_ros`, from which the Panda arm URDF
  `realm/robots/panda_robotiq/panda_arm.urdf` and the DROID controller's reference model
  `realm/robots/robot_ik/franka/panda.xml` are generated): Apache-2.0, Copyright 2023 Franka Robotics GmbH; the
  model's licence and NOTICE are next to it. Its inertials are the
  identification of Gaz et al., "Dynamic Identification of the Franka Emika Panda Robot With Retrieval of Feasible
  Parameters Using Penalty-Based Optimization", IEEE RA-L 4(4), 2019.
- REALM carries no RoboLab code: the smoothness metrics of `realm/metrics.py` follow RoboLab's metric definitions
  (ISJ, SPARC after Balasubramanian et al. 2012, joint tracking RMSE) and are written independently.
- NVIDIA Isaac Lab and Isaac Sim, and the NVIDIA Isaac Sim assets REALM uses (the V-BG rooms, the KLT bin, the Franka
  and Robotiq robot USD): NVIDIA's terms (the NVIDIA Isaac Sim Additional Software and Materials License for the
  assets). REALM does not redistribute them; they are downloaded from NVIDIA under NVIDIA's terms. The same
  fetch-at-install arrangement covers `franka.usd` with the 44 files of its Nucleus closure
  (`realm/config/robots/droid_nucleus_closure.json`) and the four V-BG rooms (`Simple_Room`, `full_warehouse`,
  `office`, `hospital`): each is fetched from NVIDIA at install (`setup.sh --assets`, the Nucleus mirror), listed with
  its source and licence in the release's `MANIFEST.csv` as fetch-only, and never shipped in the release.

The DROID end-effector mapper under `realm/robots/robot_ik/` is REALM's own code on the
[DM Robotics](https://github.com/google-deepmind/dm_robotics) (Apache-2.0) Cartesian velocity effector; its tuning (the
per-step limits, the joint-limit keep-out, the null-space gain and the iteration counts) is DROID's
([droid-dataset/droid](https://github.com/droid-dataset/droid)), kept as numbers so REALM's EE control matches the real
robot's.
The 1.x line of the benchmark (the paper's results) was built on other simulation tooling and an external object
dataset; the `v1.0.0` tag records their terms.

This work was supported by the European Union's Horizon Europe projects AGIMUS (No. 101070165), euROBIN (No. 101070596),
ERC FRONTIER (No. 101097822), and ELLIOT (No. 101214398). Pavlo Yefanov (PY) and Georgy Ponimatkin (GP) were also partly
supported by Grant Agency of the Czech Technical University in Prague under allocations SGS25/158/OHK3/3T/13 (PY) and
SGS25/156/OHK3/3T/13 (GP). Martin Sedlacek was partly supported by the ELLIS Unit Amsterdam as part of the MSc Honours Programme.
Compute resources and infrastructure were supported by the Ministry of Education, Youth and Sports of the Czech Republic
through the e-INFRA CZ (ID:90254) and by the European Union's Horizon Europe project CLARA (No. 101136607).

## Citation

If you use REALM or found our results useful for your research, please consider citing this work:

```bibtex
@article{sedlacek2025realm,
         title={REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation},
         author={Martin Sedlacek and Pavlo Yefanov and Georgy Ponimatkin and Jai Bardhan and Simon Pilc and Mederic Fourmy and Evangelos Kazakos and Cees G. M. Snoek and Josef Sivic and Vladimir Petrik},
         journal = {arXiv preprint arXiv:2512.19562},
         year={2025}
}
```
