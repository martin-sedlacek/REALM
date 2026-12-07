# Control modes

This page lists the action each robot takes, DROID's three control modes and the gripper conventions. Rates are in
[Engines and presets](Engines.md#rates); each robot's details are in [Robots](Robots.md).

```sh
python -u examples/02_evaluate.py ... --control joint          # DROID default
python -u examples/02_evaluate.py ... --control ee_absolute
python -u examples/02_evaluate.py ... --control ee_delta
```

## Action layouts

| Robot | Values | Layout |
|---|---:|---|
| DROID, `--control joint` | 8 | 7 absolute arm joint targets [rad], gripper |
| DROID, `--control ee_absolute` | 7 | Base-frame xyz [m], Euler roll/pitch/yaw [rad], gripper |
| DROID, `--control ee_delta` | 7 | Base-frame xyz delta, rotation-vector delta, gripper |
| `G1D`, `G1D_g1dsort`, `G1`, `G1_unitree*` | 16 | Per arm, left first: 7 joint targets (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw) and a gripper opening |
| `G1D_waist` | 17 | The 16 above, then the waist |
| `YAM`, `YAM_base_pd_control` | 7 | 6 joint targets, gripper opening |
| `YAM_crank_bimanual_aligned_pd_control`, `YAM_default_bimanual_aligned_pd_control` | 14 | Per arm, left first: 6 joint targets, gripper opening |

Shared-engine robots take joint targets only; joints are mapped by name, not simulator order. None of the humanoids
walks: they are fixed-base torsos at a table.

## DROID controllers

| `--control` | Controller |
|---|---|
| `joint` (default) | REALM 1.x joint impedance law, applied every physics tick, with the Panda reference model's Coriolis term |
| `ee_absolute` | DM Robotics constrained Cartesian mapper, then the same task-space impedance |
| `ee_delta` | The same mapper and impedance on delta targets |

The arm's implicit PD gains are zero; the impedance law supplies the torque. The DM Robotics mapper runs in an
isolated worker (`/opt/realm-control-venv`), separate from Isaac Lab's Python environment.

## Shared-engine controllers

Joint PD with each profile's gains (`realm/config/robots/`). G1D uses Chiral's identified friction and armature on
its seven arm joints; YAM profiles select a gain set (`high_pd`, `base` or `abc_aligned` 160/20). The official
Unitree profiles use upstream's implicit PD. See [Shared engine](Shared-Robots.md) and [YAM](YAM.md).

## Grippers

| Robot | Controller command | State | Stroke time |
|---|---|---|---|
| DROID (Robotiq 2F-85) | `+1` open, `−1` closed | closure in `[0, 1]` (1 = closed) | 0.5 s |
| G1D, G1 (Dex1) | opening, `1` = open | opening | about 0.2 s |
| YAM | opening, `1` = open | opening | 0.3 s |

Policy adapters convert to their own convention (`realm/policy_conventions.py`). DROID-trained adapters (openpi,
DreamZero) use the DROID gripper position, 1 = closed, in both state and action, as in REALM 1.x.

## Checks

Controller math is tested on the host without a simulator (`tests/test_droid_controller.py`,
`tests/test_shared_control.py`). Measured alignment against recorded real trajectories is listed per robot in
[Robots](Robots.md); controllers are not retuned for alignment.
