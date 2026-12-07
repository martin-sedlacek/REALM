# Robots

This page lists every robot profile (`--robot`) and summarises each family. The supported families are **DROID,
YAM and G1D**; the custom and official G1 profiles are registered but parked
([Long-term TODOs](Long-Term-TODO.md)). Action layouts are in [Control modes](Control-Modes.md), cameras in
[Observations](Observations.md).

```sh
python -u examples/02_evaluate.py ... --robot DROID --task_id 0           # DROID engine
python -u examples/02_evaluate.py ... --robot G1D --task G1/put_fruit_on_plate   # shared engine
```

| `--robot` | Family | Arms | Actions | Control / physics Hz | Policy adapters |
|---|---|---:|---:|---|---|
| `DROID` (default), `DROID_ee_control`, `DROID_ee_delta_control` | DROID | 1 | 8 joint, 7 Cartesian | 15 / 120 | `debug`, `openpi`, `dreamzero` |
| `G1D`, `G1D_g1dsort` | G1D | 2 | 16 | 30 / 120 | `debug`, `openpi_g1`, `lbm`, `unifolm` |
| `G1D_waist` | G1D | 2 | 17 | 30 / 120 | as G1D |
| `YAM`, `YAM_base_pd_control` | YAM | 1 | 7 | 30 / 120 | `debug` |
| `YAM_crank_bimanual_aligned_pd_control`, `YAM_default_bimanual_aligned_pd_control` | YAM | 2 | 14 | 30 / 120 | `debug`, `openpi_yam`, `yamlab` |
| `G1D_specialist`, `G1D_yubi`, `YAM_specialist`, `YAM_yubi`, `YAM_crank_bimanual_specialist`, `YAM_crank_bimanual_yubi` (and the parked `G1_specialist`, `G1_yubi`) | swappable gripper on the base profile | as base | as base | base control / 480 PhysX | as base; `airoa0` and `yubi_real2sim` on `YAM_crank_bimanual_yubi` |
| `G1` | G1 (parked) | 2 | 16 | 30 / 120 | as G1D |
| `G1_unitree` | official Unitree G1 (parked) | 2 | 16 | 30 / 120 | `debug`, `openpi_g1` |
| `G1_unitree_native` | official Unitree G1 (parked) | 2 | 16 | 100 / 200 | `debug`, `openpi_g1` |

DROID tasks run only on the DROID engine; every shared task runs on every shared profile unless the
[catalogue](Tasks.md) lists a refusal (the three BIMANUAL tasks refuse the single-arm YAM profiles). The shared
`DROID10` suite ports the DROID tasks to the humanoid table so a skill can be compared across robots. The gripper
profiles run on PhysX only ([Grippers](Grippers.md)). None of the humanoids walks.

## Measured alignment and capacity

Replaying recorded real joint commands and comparing with the recorded states, mean absolute error
([Status](Status.md#control-alignment-against-real-trajectories)); and the most rendered environments that fit on
one 48 GB L40S (measured before the 2.5.4 camera sizes):

| Robot | Joint | End effector | Max rendered envs |
|---|---|---|---|
| DROID | 0.027 rad | 16.6 mm | 96 (Newton + OVRTX) |
| G1D | 0.018 rad | 14.3 mm | 128 (Newton), 64 (PhysX) |
| YAM (aligned gains) | 0.018 rad | 9.6 mm | 48 (Newton), 16-24 (PhysX) |

The remaining gap is mostly real-robot actuation lag. No gain or physics parameter was tuned to obtain these.
Current env-steps/s per robot and engine are in [Profile](Profile.md).

## DROID

Franka Panda with a Robotiq 2F-85, on the [REALM10 twin](REALM10-Twins.md) stages.

- **Asset.** NVIDIA's Franka + Robotiq from the Isaac Sim asset pack (`DROID`, mirrored offline), with the REALM 1.x
  gripper mount, flange coupler and wrist camera re-applied. It is not in the repository: Isaac Lab opens it from
  NVIDIA's asset server, or from the offline mirror `python -m realm.assets.nucleus` writes ([Installation](Installation.md)).
  The 1.x in-repo robot USD and the DROID swappable-gripper profiles were removed on 2026-11-29.
- **Mounting desk.** A SimReady `desk_a01` stands under the robot in every scene. It does not move the calibrated
  robot pose and is not a task object.
- **Control.** `--control joint` (default), `ee_absolute` or `ee_delta`; joint impedance every physics tick, arm
  implicit PD zero ([Control modes](Control-Modes.md)).
- **Gripper.** The Robotiq closes its 0.785 rad stroke in 0.5 s (velocity limit 1.6 rad/s, matched to the 0.4-0.8 s
  transitions of recorded DROID episodes).
- **Cameras.** `external_0`, `external_1` (with `--multi-view`) and `wrist`, 320 x 180 (native 1280 x 720).
- **Setup choices** that differ from the Nucleus asset as shipped:
  - The Robotiq sits on an 18.2 mm adapter with the 1.x finger layout, drawn and colliding as the 1.x 75 x 18 mm
    cylinder (`flange_coupler`); gripper and flange collide as one rigid hand.
  - Robot colliders use a 1 mm contact offset; arm joint friction is 0; `panda_joint7` has armature 0.03 on both
    backends.
  - Finger points for REACH add the definition's `finger_offsets` (`realm/robots/definitions/droid.yaml`), because
    the asset authors every Robotiq link frame at the gripper base.
  - On Newton the Robotiq's mimic joints are equality constraints stiffened to 0.004 s after reset
    (`REALM_NEWTON_EQ_SOLREF`, `REALM_NEWTON_GEOM_SOLREF`).

## G1D

A stationary Unitree G1-D torso with Dex1-1 parallel grippers, built by REALM from measured geometry; the supported
calibrated rig of the shared engine.

- **Profiles.** All G1D profiles load the same articulated `g1d_waist.usd`. `G1D` and `G1D_g1dsort` hold the waist at
  zero with its PD actuator (a held waist can still deflect under load); `G1D_waist` exposes it as action 17.
  `G1D_g1dsort` changes the sorting calibration (start pose, table, gripper and wrist cameras), not the asset.
- **Control.** Joint PD with the profile's gains and Chiral's identified friction and armature on all seven arm
  joints. The Dex1 fingers close in about 0.2 s on both backends.
- **Cameras.** `head_left` (and `head_right` for stereo), `left_wrist`, `right_wrist`; 320 x 240 (native 640 x 480).
- **Not validated:** real-robot system identification of this port. Details: [Shared engine](Shared-Robots.md).

## YAM

The YAM arms and the crank variant, shipped in `realm/robots/yam/`, with calibration in
`realm/config/robots/yam/profiles.yaml`.

| `--robot` | Arms | Gains |
|---|---:|---|
| `YAM` | 1 | `high_pd` |
| `YAM_base_pd_control` | 1 | `base` |
| `YAM_crank_bimanual_aligned_pd_control` | 2 | `abc_aligned` (160/20) |
| `YAM_default_bimanual_aligned_pd_control` | 2 | `abc_aligned` (160/20) |

- **Gripper.** Continuous opening, 1 = open. YAMLab fingers open at [−0.0475, −0.0475] m, crank fingers at
  [+0.0475, −0.0475] m; they move at most 0.16 m/s (0.3 s stroke, the fastest transitions in the ABC recordings).
- **Cameras.** Two wrist cameras with D405 intrinsics, 320 x 240 (native 960 x 720), and a top camera, 320 x 180
  (native 1280 x 720).
- **Policies.** `openpi_yam` and `yamlab` need a bimanual profile.

## Parked G1 profiles

| `--robot` | Model |
|---|---|
| `G1` | The original Chiral hybrid: G1 arms on the G1-D body, nominal dynamics |
| `G1_unitree` | The official 29-DoF Unitree G1 with Dex1 hands, fixed base at 0.75 m, upstream implicit PD |
| `G1_unitree_native` | The same asset at upstream timing |

They differ from G1D in body construction, calibration, gains and gravity handling; a checkpoint for one does not
drive another. UnifoLM and LBM refuse the official profiles. Details:
[Shared engine](Shared-Robots.md#official-unitree-g1).

## Adding a robot

See [Adding tasks and robots](Adding-a-Task.md#adding-a-robot).
