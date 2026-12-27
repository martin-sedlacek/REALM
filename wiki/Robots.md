# Robots

REALM 1.5 ships one robot platform, **DROID**. Each platform is a robot definition (the asset, joints, links,
gripper and wrist camera: `realm/robots/definitions/<name>.yaml`) plus run-time settings files that choose its
control mode (`realm/config/robots/<name>.yaml`, selected with `--robot`).

## DROID

<p align="center"><img src="../images/robots_droid.jpg" alt="The DROID arm at reset: the default external camera, a V-VIEW external camera, and the wrist camera" width="100%"></p>

<sub>The DROID arm at its reset pose in the `put_banana_into_box` twin, first policy frames at the default 320×180:
`external_0` under `Default`, `external_0` under `V-VIEW` (another DROID camera pose), and `wrist`.</sub>

The [DROID](https://droid-dataset.github.io) platform: a **Franka Emika Panda** 7-DoF arm with a **Robotiq 2F-85**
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
  arm's reach saturates the arm ([Known issues](Known-Issues.md#limitations)).
- **Gripper (Robotiq 2F-85).** The low-level controller takes `+1` (open) / `−1` (closed) with a 0.5 s stroke. Policy
  adapters convert automatically via `realm/common/policy_conventions.py` (DROID-trained adapters such as `openpi`
  and `dreamzero` use `1` = closed in both state and action).
- **Arm dynamics.** The passive arm dynamics (armature, damping, friction in `realm/robots/definitions/droid.yaml`)
  are system-identified on 23 real DROID 1.0.1 episodes, with the controller fixed: held-out worst-joint error
  `1.18° → 0.56°`, hand error `0.60 → 0.38 cm`. `--robot DROID_v15pre` reproduces pre-fit 1.5 runs;
  `--robot DROID_sysid28` is the opt-in friction + mass fit.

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
| `DROID` *(default)* | Joint control, sys-id'd arm |
| `DROID_ee_control` | `ee_absolute` control |
| `DROID_ee_delta_control` | `ee_delta` control |
| `DROID_v15pre` | The arm before the 1.5.0 sys-id (reproduces earlier 1.5 runs) |
| `DROID_sysid28` | Opt-in friction + mass fit |

A settings file holds run-time choices only (`definition`, `control`, `actuator_overrides`, `wrist_camera`,
`ee_height_offset`); everything about the asset lives in the definition it names.
