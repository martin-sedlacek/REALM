# Control modes

This page lists the action each robot takes, DROID's three control modes, and the gripper conventions.
DROID runs at **15 Hz control** over **120 Hz physics** (`decimation = 8`); see
[CLI, engines, and presets](CLI-and-Engines.md) for backend presets and
`realm/robots/definitions/droid.yaml` for joint and actuator definitions.

```sh
python -u examples/02_evaluate.py ... --control joint          # DROID default
python -u examples/02_evaluate.py ... --control ee_absolute
python -u examples/02_evaluate.py ... --control ee_delta
```

## Action layouts

| Robot | Values | Layout |
| --- | ---: | --- |
| DROID, `--control joint` | 8 | 7 absolute arm joint targets [rad], gripper |
| DROID, `--control ee_absolute` | 7 | Base-frame xyz [m], Euler roll/pitch/yaw [rad], gripper |
| DROID, `--control ee_delta` | 7 | Base-frame xyz delta, rotation-vector delta, gripper |

## DROID controllers

| `--control` | Controller |
| --- | --- |
| `joint` (default) | REALM 1.x joint impedance law, applied every physics tick, with the Panda reference model's Coriolis term |
| `ee_absolute` | DM Robotics constrained Cartesian mapper, then the same task-space impedance |
| `ee_delta` | The same mapper and impedance on delta targets |

The arm's implicit PD gains are zero; the impedance law supplies the torque. The DM Robotics mapper runs in an
isolated worker (`/opt/realm-control-venv`), separate from Isaac Lab's Python environment.

## Grippers

| Robot | Controller command | State | Stroke time |
| --- | --- | --- | --- |
| DROID (Robotiq 2F-85) | `+1` open, `−1` closed | closure in `[0, 1]` (1 = closed) | 0.5 s |

Policy adapters convert to their own convention (`realm/common/policy_conventions.py`). DROID-trained adapters (openpi,
DreamZero) use the DROID gripper position, 1 = closed, in both state and action, as in REALM 1.x.

## Checks

Controller math is tested on the host without a simulator (`tests/test_droid_controller.py`).
Passive arm dynamics (armature and viscous friction) are fitted to real DROID 1.0.1 replays; see
[Release notes](Release-Notes.md#robot-model) for measured replay accuracy.
