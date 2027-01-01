# Robots

REALM currently ships with two robot platforms: **DROID** (default) and **RH20T**.
Each platform is a robot definition (the asset, joints, links, gripper and camera:
`realm/robots/definitions/<name>.yaml`) plus run-time settings files that choose its control mode
(`realm/config/robots/<name>.yaml`). The robots are selected using the `--robot` argument at runtime.

## DROID

![The DROID arm at reset: the default external camera, a V-VIEW external camera, and the wrist camera](../images/robots_droid.jpg)

<sub>The DROID arm at its reset pose in the `put_banana_into_box` task.</sub>

The [DROID](https://droid-dataset.github.io) platform is REALM's primary embodiment and has been verified
real-to-sim: a **Franka Emika Panda** 7-DoF arm with a **Robotiq 2F-85**
parallel gripper. The robot is controlled at **15 Hz**.

### Control

You can pick the command space with `--control`, or use one of the three presets with fixed settings files (`--robot DROID`,
`DROID_ee_control`, `DROID_ee_delta_control`).

| Control mode | Settings file | Dim | Action layout | Controller |
| --- | --- | ---: | --- | --- |
| `joint` *(default)* | `DROID` | 8 | 7 absolute arm joint targets [rad], gripper | Joint impedance every physics tick (120 Hz) + Panda Coriolis term |
| `ee_absolute` | `DROID_ee_control` | 7 | Base-frame xyz [m], Euler RPY [rad], gripper | DM Robotics constrained Cartesian IK (`/opt/realm-control-venv`) + the same impedance |
| `ee_delta` | `DROID_ee_delta_control` | 7 | Base-frame xyz delta [m], rotation-vector delta [rad], gripper | Same Cartesian IK + impedance on the delta targets |

### Cameras

| Camera | Mount | Native size, field of view | Enabled |
| --- | --- | --- | --- |
| `external_0` | Fixed in the room, posed relative to the robot base | 1280×720, 93.7° horizontal | Always |
| `external_1` | Second external camera, the other camera of the same DROID pair | 1280×720, 93.7° horizontal | `--multi-view` |
| `wrist` | Fixed to the hand (`panda_hand`) | 1280×720, 87.7° horizontal | Always |

## RH20T

![The RH20T (UR5e + Robotiq 2F-85) arm lifting the green block in put_green_block_into_bowl: external_0, external_1, and wrist cameras](../images/robots_ur5.jpg)

<sub>The RH20T arm lifting the green block in the `put_green_block_into_bowl` task.</sub>

The [RH20T](https://rh20t.github.io) platform is a **Universal Robots UR5e** 6-DoF arm with the same
**Robotiq 2F-85** parallel gripper as DROID. The robot is controlled at **10 Hz**. Its wrist camera is aligned to the RH20T UR5 setup and its joint dynamics are system-identified against real
UR5e trajectories from [Arururu12/UR5e_Gello_Cube_bin_v5](https://huggingface.co/datasets/Arururu12/UR5e_Gello_Cube_bin_v5).
Please note that unlike DROID, **no real-to-sim verification has been performed for RH20T** adn the setup is not part of the official benchmark, only serving for policy diagnostics.

### Control

Select with `--robot RH20T` (joint-space control only).

| Control mode | Settings file | Dim | Action layout | Controller |
| --- | --- | ---: | --- | --- |
| `joint` *(default)* | `RH20T` | 7 | 6 absolute arm joint targets [rad], gripper | Implicit joint-position PD (sys-id'd to real UR5e trajectories) |

### Cameras

| Camera | Mount | Native size, field of view | Enabled |
| --- | --- | --- | --- |
| `external_0` | Fixed in the room, posed relative to the robot base | 1280×720, 93.7° horizontal | Always |
| `external_1` | Second external camera, the other camera of the same DROID pair | 1280×720, 93.7° horizontal | `--multi-view` |
| `wrist` | Fixed to the flange (`wrist_3_link`), RealSense D435 aligned to RH20T | 1280×720, 70.3° horizontal | Always |
