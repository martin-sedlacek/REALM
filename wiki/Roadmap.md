# Roadmap: Chiral import, tasks and data sources

What the sibling `chiral` repository (formerly `isaaclab_biman_sim`; its `docs/PLAN.md` sections 19
and 20, 2026-11-10) holds that REALM does not yet, and the order in which to bring it in. REALM is
the reference for style, engineering and data; Chiral is a source to copy from. This page is a
plan: nothing below is implemented unless [Status](Status.md) says so. Update it when a work
package changes state.

Current maintainer scope (2026-11-12 onward) parks the custom and official G1 profiles and all scripted-expert
work ([Long-term TODOs](Long-Term-TODO.md)); work packages that need either (C2, C3, C5-C7, E1-E2) wait for an
explicit reopen. The scripted experts are no longer on `main` (since 2026-11-19 they live on branch `wip-experts`).

## Where the two repositories stand

REALM imported Chiral at `b62eec1` (see `custom_assets/bimanual/PROVENANCE.md`), took G1D's identified dynamics
from `554fb5e` (2026-11-12) and has moved ahead of it on the engine side.

| Area | REALM 2.5 | Chiral since `b62eec1` |
|---|---|---|
| Physics and rendering | PhysX + Kit RTX by default, Newton MuJoCo-Warp + OVRTX selectable, render on demand | PhysX only; Newton is still a plan there |
| Robots | Supported: DROID, G1D (sorting and waist rigs), YAMLab and crank YAM (single, bimanual). Parked: G1, official Unitree G1 | G1-D, G1, ABC's YAM built from ABC's MuJoCo model |
| Grippers | Robotiq, Dex1, YAM linear and crank; Specialist and YUBI on every arm, PhysX only ([Grippers](Grippers.md)) | Specialist and YUBI researched (sources, masses, mounts), not built |
| Tasks | 10 REALM10 DROID twins (8 executable), 76 shared specs in 9 suites (adds `SPECIALIST`) | the same suites plus `SIMREADY_26` (8 specs) |
| Objects | 110 registry entries | 134: adds 36 NVIDIA SimReady 2026-11 props with measured masses |
| Arm dynamics | G1D: Chiral's `g1d_sysid` fit and 0.5022 kg wrist-camera payload (2026-11-12); other robots nominal | `g1d_sysid` (thesis identification of the lab G1-D, 0.502 kg wrist-camera load), ChArUco cameras |
| Experts | G1/G1D, YAM and DROID scripted experts, parked on branch `wip-experts` | the same, plus the stiction-aware insertion square-up (`7beb2d4`) |
| Diagnostics | `controller_response`, real-trajectory alignment | `arm_probe`, `yam_replay`, `yam_grasp_check`, `cam_check_g1d`, `build_valset` |
| Verification | tiered suite, strict evidence, plan and RNG contracts | per-tool result lines |

Available on this machine (read-only sources unless noted):

| Data | Path |
|---|---|
| Container, SimReady mirror, Nucleus pack, staged shared assets | `/mnt/home_lustre/sedlam56/projects/REALM_v2_shared/{realm.sif,data/}` |
| Gripper sources at the pinned commits (Specialist, yubi-hw, yubi-sw, yubi-yam, openarm-pipeline) | `chiral/tmp/research/{spec,yubi}` |
| ABC simulator: 24 YAM scene MJCFs, 38 asset packages (2.3 GB) | `chiral/tmp/research/abcsim`; ABC checkout `/mnt/home_lustre/sedlam56/projects/abc` |
| I2RT YAM description at the yubi-yam pin | `chiral/tmp/research/i2rt_pin` |
| Chiral object registry, SIMREADY_26 specs, inventory tables | `chiral/assets`, `chiral/biman/tasks/specs`, `chiral/docs/inventory` |
| RoboLab objects and HDRIs | `/mnt/home_lustre/sedlam56/projects/sedlam_robolab/assets` |
| Real G1 / G1-D recordings, DROID 1.0.1, ABC replays | `/mnt/home_lustre/ponimgeo/testbed/datasets`, `REALM/data/droid_1.0.1` |

## Rules that carry over

- Plans stay the contract: every new suite, asset and perturbation pool is a catalogue change and
  needs review and a `VERSION` bump. Existing plans, RNG order and default behaviour do not move.
- A task enters a suite only when its scripted expert solves it through physics on the embodiment
  it is listed for; a failed embodiment is recorded in the spec (`validated_robots`), not hidden.
- Every asset gets a `MANIFEST.csv` row with source, commit and licence. Non-commercial sources
  (Lightwheel, RoboLab sets, Genie Sim) are allowed but flagged; gated ones need the maintainer's
  login.
- Controllers and gains are not retuned for alignment (see [Status](Status.md)). Identified
  dynamics arrive as named, selectable presets beside the nominal values, never as new defaults.
- GPU work runs through Slurm on a persistent allocation (see [AGENTS.md](../AGENTS.md)); ask before the first
  large campaign.

## Work packages

Sizes: S a session, M a few sessions, L a campaign. GPU: `-` host only, `s` smoke runs, `c` campaign.

### A. Grippers and embodiments

| WP | Work | Depends | Size / GPU | Done when |
|---|---|---|---|---|
| A1 | Specialist and YUBI modules, layers on YAM, bimanual YAM, G1D, G1 and DROID, plugins, tests | - | M / s | **Done** (merged; PhysX + Kit only, parked on Newton), see [Grippers](Grippers.md) |
| A2 | Lens models: Insta360 X3 (MEI) and ELP L180 (equidistant) as fitted OpenCV-fisheye cameras in `CalibratedCameras`; reprojection-error table | A1 | S / s | error table in Grippers; the pinhole stand-ins removed |
| A3 | Arm-specific flanges: yubi-hw's `UNITREE_G1_FLANGE` and `YUBI_ATTACHMENT` + `FRANKA_FLANGE` done (2026-11-14, `yubi_g1.usd` / `yubi_droid.usd`; the DROID one removed 2026-11-29 with the DROID gripper variants); open: a YAM flange (yubi-yam's is for a re-motored YUBI, not built), the parts' yaw by their locating pins, Specialist adapters (none published) | A1 | S / - | flange meshes and masses replace the stock UR5e stack and the plain cylinders |
| A4 | Coupled jaws on Newton: MuJoCo equality with the sources' solref / solimp instead of two half-servo drives; compare with the PhysX mimic. Parked with the Newton gripper work ([Newton TODO](Newton-TODO.md)) | A1 | S / s | grip test equal on both engines, or the split drive kept with the measured difference |
| A5 | Grip tests per gripper (`grip_probe`, expert-driven, on branch `wip-experts`): squeeze force, slip and closing time against the datasheets | A1 | S / s | table in Grippers, flagged unidentified |
| A6 | Refresh upstream descriptions (Unitree, I2RT, Menagerie, Specialist, yubi-hw / -sw) and diff against the pins before each batch | - | S / - | pins current in `PROVENANCE` |

### B. Dynamics and calibration

| WP | Work | Depends | Size / GPU | Done when |
|---|---|---|---|---|
| B1 | Port `g1d_sysid` as `sysid_g1d.json` / `sysid_g1s.json` for the existing loader, selected by a knob, default unchanged; port `arm_probe`. G1D carries the fit by default since 2026-11-12 (maintainer); the G1 variant and the probe table are open | - | S / s | probe table (step lag, overshoot, 1 Hz delay, 2 Hz gain) for nominal and the fit on Newton and PhysX |
| B2 | Refit on MuJoCo-Warp (`g1d_sysid_mjwarp`) from the probe runs; three-way comparison | B1 | M / c | table; preset selectable |
| B3 | YAM from ABC-130k replays: ABC, Menagerie and fitted values side by side (`yam_replay`) | - | M / c | joint RMSE and lag against real, per model |
| B4 | ChArUco head and wrist cameras for G1D as an opt-in calibration | - | S / s | `cam_check_g1d` scores for both calibrations |
| B5 | Gripper identification from real recordings (finger response, latency, pad friction) | A5, hardware | M / s | fitted values replace the datasheet ones under a new preset |

### C. Tasks

| WP | Work | Embodiments | Depends | Size / GPU |
|---|---|---|---|---|
| C1 | `SIMREADY_26` (8 specs) and its 36 SimReady 2026-11 props with the measured masses | G1D, G1 | - | S / s |
| C2 | Per-robot expert backends: YAM 6-DoF damped least squares on its USD kinematics, single arm, per-gripper grasp frame and width (Dex1 5.5 cm, YAM 2 x 47.5 mm, rotating jaws for Specialist and YUBI) | all | A1 | M / s |
| C3 | Existing suites on the new embodiments (`G1_ST`, `G1_B`, `BIMANUAL`, `GRASP_BENCH`): layouts re-validated per robot, `validated_robots` recorded | all ten gripper embodiments | C2 | L / c |
| C4 | ABC scene converter: the 24 YAM scenes to registry objects and shared specs, workstation walls as a background option | YAM first | - | M / s |
| C5 | ABC P0 tasks (11): bottles in bin, conveyor pick, count into box, put relative, grab from clutter, in-hand transfer, multi-drawer search, mug on rack, sort nuts and bolts, sort LEGO, plates into dish rack; rubrics from ABC's evaluators | YAM, YUBI, Specialist, then G1D / G1 | C2, C4 | L / c |
| C6 | Specialist-sim tasks: sort LEGO, pick-and-place cube to tape. Specs exist (`SPECIALIST/sort_lego`, `SPECIALIST/pick_place`) | Specialist, YUBI, YAM | C2 | S / s |
| C7 | ABC P1: tray balancing, bead pouring, markers into drawers, mug right side up, sweep, chess, block tower, spelling | as C5 | C5 | L / c |
| C8 | Assembly infrastructure: two collider sets per part (coarse for handling, SDF for the fit), collision masks, attachment joints on seating | - | C2 | M / s |
| C9 | Industrial P1 on C8: VABAR USB-C and gears, Isaac Lab Factory peg / gear / nut, NIST board, Assemble-Trocar | YAM, G1D | C8 | L / c |
| C10 | P2: throwing, remaining ABC scenes, `mp_yam_code`, Unitree's four Dex1 tasks as a parity check, kitchen articulations | per task | C7 | L / c |
| C11 | Gated and deformable: Genie Sim kits, Lightwheel SDK kitchens, cable routing, paper scraps | per task | C10, logins | L / c |

DROID tasks stay in the DROID engine; the new grippers there are evaluated on the existing REALM10
twins first (C3 covers the shared engine only).

### D. Data sources

| WP | Source | Licence | Contents | First use |
|---|---|---|---|---|
| D1 | NVIDIA SimReady 2026-11 additions | CC BY 4.0 | 36 YCB-style groceries, hardware, wall switch | C1 |
| D2 | ABC sim packages | code Apache-2.0, `i2rt_yam` MIT, others to verify | bins, mugs, mug tree, dish rack, chess, conveyor, nuts and bolts, drawers, letters | C4, C5 |
| D3 | Specialist sim | MIT | LEGO 2 x 4 bricks, AkroBin 30210 bins, desk | C6 |
| D4 | ArtVIP | Apache-2.0 | 476 articulated objects with tuned joints, 6 scenes | C10 |
| D5 | Isaac Lab Factory, NIST, AutoMate | Isaac Lab assets | 60 ISO-tolerance parts, 100 assemblies | C9 |
| D6 | VABAR | Apache-2.0; USB-C and peg meshes pending | procedural gears, boards, cables | C9 |
| D7 | RoboLab objects | per set (YCB MIT, others CC BY-NC-SA) | 298 objects, 14 HDRIs | distractor pools, V-BG |
| D8 | Lightwheel simready and SDK | CC BY-NC 4.0, SDK behind a login | 259 props, kitchens, fixtures | C10, C11 |
| D9 | Genie Sim kits | CC BY-NC-SA, gated | Ethernet, bearing on shaft, keycaps, cable kits | C11 |
| D10 | MolmoSpaces, Artiverse | to check | large object and scene sets | later |

Each source is added the same way: fetch once into `$REALM_DATA_PATH/realm_assets`, add
a registry entry and record its measured fields (`python -m tooling.assets.record_wrappers KEY`), add manifest rows, and extend `tests/test_prepared_assets.py`.

### E. Demonstrations and review

| WP | Work | Depends | Size / GPU |
|---|---|---|---|
| E1 | Expert video pipeline: front view plus wrist views, preview and full modes; `build_valset` port | C2 | S / s |
| E2 | One expert demonstration per task and embodiment for each finished C batch, failures included | E1, C3-C7 | L / c |
| E3 | Review page with per-task approve / reject and a two-approver rule; export `approved_by` to the specs | E2 | S / - |
| E4 | LeRobot export of the approved demonstrations for every embodiment's action layout | E2 | S / - |

## Order

1. A1 has landed. In parallel and host-only: A6, C1 assets, C4 converter, B1 values.
2. A2-A5 and B1 on a handful of smoke runs; C2 expert backends.
3. First campaign (ask first): C3 with E1 / E2, then C5 and C6.
4. B2, B3 identification campaigns; C7-C9.
5. C10, C11 and the gated sources; B5 once the hardware is here.

## Open questions

- The real YAM wrist bolt pattern (A3) and whether the Specialist mounts by the back face of its
  mount block, as modelled, on every arm.
- Licences of ABC's non-robot packages, VABAR's USB-C and peg meshes, `mp_yam_code`.
- Whether Chiral continues as its own repository or is retired in favour of REALM once C1, B1 and
  the ABC YAM are ported.
- Which suites the DROID engine should gain for the new grippers beyond its ten tasks.
