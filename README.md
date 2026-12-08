# REALM 1.5.0: the DROID release

REALM is a simulation benchmark for generalization in robotic manipulation. A policy runs seeded table-top tasks
under **17 settings** (the unperturbed `Default` and 16 visual, semantic and behavioural perturbations), and the
report gives its success rate per (task, setting) cell. REALM 1.5.0 is the DROID release: the Franka Panda with a
Robotiq 2F-85 gripper on Isaac Lab 3.0.0 (Isaac Sim 6.2) with NVIDIA SimReady objects.

This release was validated with scripted probes and references only; no trained policy was evaluated on this
version ([Release notes](wiki/Release-Notes.md)).

> [!WARNING]
> **Results are not comparable with the paper.** The paper's numbers were produced on the 1.x line, with different
> physics, rendering, assets and stages ([Reproducibility](wiki/Reproducibility.md)).

> [!NOTE]
> **Licences.** This release is MIT-licensed code plus REALM's own assets and scans under CC-BY-4.0, with the
> third-party terms listed under Licensing. The DROID robot is NVIDIA Isaac Sim's Nucleus `franka.usd` (Robotiq_2F_85
> variant), fetched at install under NVIDIA's Isaac Sim asset terms and not redistributed by REALM ([Install and
> run](#install-and-run)); the four V-BG rooms are fetched at install under the same terms.
> The release contains no non-commercial file.

| | |
|---|---|
| **Benchmark** | The DROID twin suite (`REALM_DROID10_TWIN`): 10 tasks x 17 settings |
| **Robot** | DROID: Franka Panda + Robotiq 2F-85; joint, absolute or delta end-effector control |
| **Engines** | Isaac Sim PhysX + Kit RTX (default) · Newton MuJoCo-Warp + OVRTX (`--sim_preset newton`) |
| **Policies** | openpi checkpoints over websocket, DreamZero, and a no-server debug policy |

<p align="center"><img src="images/readme_twins.jpg" alt="The DROID twin tasks" width="100%"></p>

## The tasks

Every task is scored by a ladder of stages; `binary_SR` is 1 when the last stage holds
([Task catalogue](wiki/Tasks.md)).

| ID | Task | Skill | Instruction |
|---:|---|---|---|
| 0 | `put_green_block_into_bowl` | put | put the green block in the bowl |
| 1 | `put_banana_into_box` | put | put the banana in the box |
| 2 | `rotate_marker` | rotate | rotate the marker |
| 3 | `rotate_mug` | rotate | rotate the mug |
| 4 | `pick_spoon` | pick | pick up the spoon |
| 5 | `pick_water_bottle` | pick | pick up the water bottle |
| 6 | `stack_cubes` | stack | stack the green block on the yellow block |
| 7 | `push_switch` | push | push the light switch |
| 8 | `open_drawer` | open_drawer | open the top drawer |
| 9 | `close_drawer` | close_drawer | close the top drawer |

## The 17 settings

One setting applies per cell. Every random draw is made at plan time from a seeded stream (default seed 1234), so a
cell's scenes are the same on every host and engine. Perturbations change the scene specification, never the
simulator: `Default`, `V-AUG`, `V-VIEW`, `V-SC`, `V-LIGHT`, `S-PROP`, `S-LANG`, `S-MO`, `S-AFF`, `S-INT`, `B-HOBJ`, `SB-NOUN`, `SB-VRB`, `VB-POSE`, `VB-MOBJ`, `VSB-NOBJ`, `V-BG`. Ranges, refused cells and sampling rules:
[Scenes and perturbations](wiki/Tasks-and-Perturbations.md).

<p align="center"><img src="images/readme_perturbations.jpg" alt="put_banana_into_box under the settings" width="100%"></p>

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
  [Release notes](wiki/Release-Notes.md)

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
- REALM carries no RoboLab code: the smoothness metrics of `realm/results/metrics.py` follow RoboLab's metric definitions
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

If you use REALM, please cite:

```bibtex
@article{sedlacek2025realm,
         title={REALM: A Real-to-Sim Validated Benchmark for Generalization in Robotic Manipulation},
         author={Martin Sedlacek and Pavlo Yefanov and Georgy Ponimatkin and Jai Bardhan and Simon Pilc and Mederic Fourmy and Evangelos Kazakos and Cees G. M. Snoek and Josef Sivic and Vladimir Petrik},
         journal = {arXiv preprint arXiv:2512.19562},
         year={2025}
}
```
