# Licensing

REALM 1.5.0 has a permissive licensing model: the code is MIT and every asset the release ships is CC-BY-4.0, CC0,
MIT or Apache-2.0, so academic and commercial use are both allowed, with the attribution each licence asks for. This
page lists every component, its licence and the credit it needs.

> [!IMPORTANT]
> **Third-party licence disclaimer (as of December 26, 2026).** The third-party licence summaries on this page
> reflect the terms as reviewed by the REALM authors on **December 26, 2026**, and are provided "as is" for
> informational convenience only. They do not constitute legal advice or a binding representation. Third-party
> providers may change their licence terms at any time without notice, and the REALM authors undertake no
> obligation to monitor, verify, or update this page after that date. In addition, certain components (such as
> NVIDIA Isaac Sim assets) are never redistributed by REALM and are fetched directly from their providers under
> those providers' current terms. End users are solely responsible for independently reviewing and ensuring
> compliance with all applicable third-party licences before use, and the REALM authors disclaim any liability
> arising from third-party licence violations.

## At a glance

| Component | Licence | Shipped by REALM? | Commercial use |
|---|---|---|---|
| REALM source code | [MIT](../LICENSE) | yes | yes |
| REALM's own props, scans, rooms, and furniture (`custom_assets/`) | CC-BY-4.0 | yes | yes, with attribution |
| NVIDIA SimReady, Palatial, ForgeCAD objects | CC-BY-4.0 | yes (modified) | yes, with attribution |
| Poly Haven HDRIs and the scene panoramas | CC0 | yes | yes |
| YCB marker (via NVIDIA RoboLab) | MIT (YCB set: CC-BY-4.0) | yes | yes, with attribution |
| DROID-3D camera extrinsics | CC-BY-4.0 | yes | yes, with attribution |
| openpi client, Franka Panda description | Apache-2.0 | yes | yes |
| DROID robot USD (`franka.usd`, Robotiq 2F-85) and its Nucleus closure, the KLT bin, the four `V-BG` rooms | NVIDIA Isaac Sim Additional Software and Materials License | **no**: fetched from NVIDIA at install | per NVIDIA's terms: use with Isaac Sim / Isaac Lab on NVIDIA GPUs, no redistribution |
| Isaac Sim / Isaac Lab | NVIDIA's terms (Isaac Lab: BSD-3) | no (container base) | per NVIDIA's terms |

`custom_assets/realm/assets/MANIFEST.csv` lists every asset file with its source and licence; the NVIDIA rows are
marked fetch-only. The release contains no non-commercial file.

## *(retired)* B1K licensing (`<= v1.1.0`)

`v0.x` (the paper's results) and `v1.x` up to `v1.1.0` were built on the simulation backend and object dataset of
[BEHAVIOR-1K](https://behavior.stanford.edu/), whose terms prohibit, among other things, commercial use.

> [!TIP]
> From `v1.5.0` onwards, B1K is no longer used.

## Details and attribution

REALM's source code is released under the [MIT License](../LICENSE) ("Copyright (c) 2026 REALM contributors"). REALM 1.x
was released under the MIT License, "Copyright (c) REALM contributors"; the 1.x-derived code, configs, task language
and camera poses keep that notice, which `LICENSE` carries. The MIT License covers the code only: assets keep the
terms below, and third-party simulator terms apply independently.

REALM's own assets are [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/): the REALM-authored props and scans
under `custom_assets/` (among them the push switch and the drawer cabinet), the generated room proxies, and the
scene furniture geometry.

Third-party code and assets, with the credit each needs:

- [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) (the objects, the asset index, and the
  tile textures of the scene furniture): CC-BY-4.0. REALM wraps them, rebuilds their colliders, and tints and copies
  textures.
- [Palatial NV Asset Library](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library) (11 objects):
  CC-BY-4.0, modified as above.
- [ForgeCAD SimReady assets](https://huggingface.co/datasets/ForgeCAD/simready-assets) (the drinking glass): CC-BY-4.0.
- [Poly Haven](https://polyhaven.com/license) HDRIs and the ten scene panoramas: CC0 (no credit required; resized to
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
  [licence](../packages/openpi-client/LICENSE).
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
