# Robots

REALM ships two robot platforms: **DROID** (default) and **RH20T** (`--robot RH20T`).
Each platform is a robot definition (the asset, joints, links, gripper and wrist camera:
`realm/robots/definitions/<name>.yaml`) plus run-time settings files that choose its control mode
(`realm/config/robots/<name>.yaml`, selected with `--robot`).

## DROID

![The DROID arm at reset: the default external camera, a V-VIEW external camera, and the wrist camera](../images/robots_droid.jpg)

<sub>The DROID arm at its reset pose in the `put_banana_into_box` twin, first policy frames at the default 320×180:
`external_0` under `Default`, `external_0` under `V-VIEW` (another DROID camera pose), and `wrist`.</sub>

The [DROID](https://droid-dataset.github.io) platform is REALM's primary embodiment and has been verified
real-to-sim: a **Franka Emika Panda** 7-DoF arm with a **Robotiq 2F-85**
parallel gripper, on a 15 × 15 cm column that puts the arm base at 0.864 m. The asset
is Isaac Sim's `franka.usd` with the `Robotiq_2F_85` gripper variant; every episode starts from the reset pose
`[0, -0.628, 0, -2.513, 0, 1.885, 0]` rad with the gripper open. The policy is queried at **15 Hz**; physics runs at
**120 Hz**, so every control step is 8 physics ticks.

### Control

Pick the command space with `--control`, or with a settings file that fixes it (`--robot DROID`,
`DROID_ee_control`, `DROID_ee_delta_control`):

| `--control` | Settings file | Dim | Action layout | Controller |
| --- | --- | ---: | --- | --- |
| `joint` *(default)* | `DROID` | 8 | 7 absolute arm joint targets [rad], gripper | Joint impedance every physics tick (120 Hz) + Panda Coriolis term |
| `ee_absolute` | `DROID_ee_control` | 7 | Base-frame xyz [m], Euler RPY [rad], gripper | DM Robotics constrained Cartesian IK (`/opt/realm-control-venv`) + the same impedance |
| `ee_delta` | `DROID_ee_delta_control` | 7 | Base-frame xyz delta [m], rotation-vector delta [rad], gripper | Same Cartesian IK + impedance on the delta targets |

- **Joint impedance.** DROID's own control law (`realm/robots/droid_control.py`): the effort is
  `Kq(q* − q) − Kqd q̇ + Jᵀ(Kx J(q* − q) − Kxd J q̇)` plus the Panda Coriolis term, clipped to the effort limits.

  | | Joint 1 | 2 | 3 | 4 | 5 | 6 | 7 |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `Kq` | 40 | 30 | 50 | 35 | 35 | 25 | 10 |
  | `Kqd` | 4 | 6 | 5 | 5 | 3 | 2 | 1 |
  | Effort limit [N·m] | 87 | 87 | 87 | 87 | 12 | 12 | 12 |

  Task-space gains: `Kx` = 400 (translation) / 15 (rotation), `Kxd` = 37 / 2.
- **End-effector modes.** The original dm_robotics constrained velocity effector (`realm/robots/ee_control.py`,
  `realm/robots/robot_ik/`) turns each Cartesian target into joint targets, which the impedance above tracks. A
  command moves the hand by at most 0.075 m and 0.15 rad per control step. EE poses are in the robot base frame
  (`ee_absolute`: intrinsic Euler roll / pitch / yaw; `ee_delta`: axis-angle rotation vector). A target outside the
  arm's reach saturates the arm.
- **Gripper (Robotiq 2F-85).** The low-level controller takes `+1` (open) / `−1` (closed) with a 0.5 s stroke. Policy
  adapters convert automatically via `realm/common/policy_conventions.py` (DROID-trained adapters such as `openpi`
  and `dreamzero` use `1` = closed in both state and action).
- **Arm dynamics.** The passive arm dynamics (armature, damping, friction in `realm/robots/definitions/droid.yaml`)
  are system-identified on 23 real DROID 1.0.1 episodes, with the controller fixed: held-out worst-joint error
  `1.18° → 0.56°`, hand error `0.60 → 0.38 cm`. This is the one DROID arm; every settings file uses it.

### Cameras

| Camera | Mount | Native size, field of view | Enabled |
| --- | --- | --- | --- |
| `external_0` | Fixed in the room, posed relative to the robot base | 1280×720, 93.7° horizontal | Always |
| `external_1` | Second external camera, the other camera of the same DROID pair | 1280×720, 93.7° horizontal | `--multi-view` |
| `wrist` | Fixed to the hand (`panda_hand`) | 1280×720, 87.7° horizontal | Always |

- **Poses come from real DROID episodes.** The external cameras are the two exterior cameras of a DROID recording,
  posed in the robot base frame (`realm/config/env/camera_extrinsics.yaml`). Each task has a default pair; under
  `V-VIEW` the pair is drawn from a pool of **70,704 DROID episodes**: the recalibrated extrinsics of DROID-3D,
  kept where the cameras are at a plausible distance and height, upright, apart, and facing the workspace
  ([Licensing](Licensing.md) has the attribution).
- **Observation size.** Cameras keep their native field of view and render at **320×180** by default; `--res-2x`
  gives 640×360 and `--full-res` the native 1280×720. Results at different sizes are different conditions.
- **Policy inputs.** What each adapter sends is in [Built-in policy adapters](Evaluating-Policies.md#built-in-policy-adapters);
  observation fields are in [Observation space](Evaluating-Policies.md#observation-space).

### Settings files

| `--robot` | What it selects |
| --- | --- |
| `DROID` *(default)* | `joint` control |
| `DROID_ee_control` | `ee_absolute` control |
| `DROID_ee_delta_control` | `ee_delta` control |

All three use the same definition, `realm/robots/definitions/droid.yaml`: one asset, one sys-id'd arm.

A settings file holds run-time choices only (`definition`, `control`, `actuator_overrides`, `wrist_camera`,
`ee_height_offset`); everything about the asset lives in the definition it names.

## RH20T

![The RH20T (UR5e + Robotiq 2F-85) arm lifting the green block in put_green_block_into_bowl: external_0, external_1, and wrist cameras](../images/robots_ur5.jpg)

<sub>The RH20T (UR5e + Robotiq 2F-85) arm lifting the green block in `put_green_block_into_bowl`: `external_0`, `external_1`, and `wrist` camera views.</sub>

The [RH20T](https://rh20t.github.io) (`Cfg4`) platform: a **Universal Robots UR5e** 6-DoF cobot arm fitted with the
**exact same Robotiq 2F-85 gripper** as DROID, mounted on the same 0.864 m base column
(`realm/robots/definitions/ur5.yaml`). Visually (wrist camera model, mount, and intrinsics) it is aligned to RH20T
`Cfg4`. The asset is NVIDIA Isaac Sim 6.2's
`ur5e.usd` with the `Robotiq_2f_85` gripper variant; every non-drawer task (`task_id` 0–7) starts from the
elbow-up tabletop reset pose `[-0.25, -1.25, 1.75, -2.071, -1.571, 0.0]` rad with the gripper open and pointing
straight down.

- **Same gripper, different arm.** Every Robotiq 2F-85 parameter — `finger_links`, `finger_offsets`,
  `gripper_open`/`closed` (`0.0` / `0.7854` rad), `gripper_passive_joints`, `gripper_linkage_limits`, and all
  three gripper actuator groups (`gripper_drive`, `gripper_finger`, `gripper_passive`) — is identical to DROID,
  so embodiment comparisons isolate the 6-DoF cobot arm itself.
- **Control (`joint` only, 10 Hz).** Queried at **10 Hz** over **120 Hz** physics (`decimation = 12`, matching
  RH20T's 10 Hz camera/joint rate). 7-D action: 6 absolute arm joint targets [rad] (`shoulder_pan_joint`,
  `shoulder_lift_joint`, `elbow_joint`, `wrist_1_joint`, `wrist_2_joint`, `wrist_3_joint`) + gripper (`+1` open /
  `−1` closed), driven by PhysX/Newton implicit joint-position PD.
- **Arm dynamics & validation.** Because RH20T logs measured joints without separate commanded joint targets,
  passive arm dynamics and implicit PD gains (`armature`, `viscous_friction`, `stiffness`, `damping` in
  `realm/robots/definitions/ur5.yaml` — 24 parameters, stage `pd24`) were system-identified with CMA-ES against 24
  real UR5e + GELLO trajectories from
  [Arururu12/UR5e_Gello_Cube_bin_v5](https://huggingface.co/datasets/Arururu12/UR5e_Gello_Cube_bin_v5) (17 train / 7
  held-out, 10 Hz; `tooling/robots/arm_replay/ur5_sysid.py`): held-out tracking error `5.87° → 0.48°` worst joint
  (`1.76° → 0.33°` mean, matching DROID's `0.56°` worst joint), with `≤ 0.0015°`/step chatter on a 5° step at
  120 Hz. Replayed on 5 real RH20T `Cfg4` trajectories (10 Hz), it tracks with `0.18°` median mean joint error.
  Unlike DROID, **no real-to-sim verification has been performed for RH20T**. This is the one RH20T arm.
- **Settings file:** `--robot RH20T` (`joint` control).

- **Cameras.** Uses the same external DROID cameras (`external_0`, `external_1`) plus a 1280×720 native (320×180
  default, 640×360 with `--res-2x`) **Intel RealSense D435** RGB wrist camera (`focal_length: 1.88 mm`,
  `horizontal_aperture: 2.64895 mm`, `70.3° × 43.2°` FOV, matching `fx = 908.43 px` from
  `RH20T_cfg4/calib/1630549492765/intrinsics.npy`) mounted on `wrist_3_link` with the radial/lateral flange
  offset (`[0.0775, −0.027]` m) from [RH20T](https://rh20t.github.io) `Cfg4` (`cam_045322071843`).
