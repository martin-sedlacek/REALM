# Shared manipulation engine

The shared engine (`realm/shared_eval.py`, `realm/sim/shared_*.py`) runs G1D and [YAM](YAM.md) beside the separate
DROID engine. It ships 76 task specs in nine suites (`realm/config/tasks/`), with articulated props,
foam-ball pours, conveyors, rooms and HDRI backgrounds and robot-specific policy adapters. The
custom and official G1 profiles are registered but parked ([Long-term TODOs](Long-Term-TODO.md)). What is validated
on GPU is in [Status](Status.md); trained-policy behaviour is unverified.

```sh
python -u examples/02_evaluate.py --viz none \
  --robot G1D --task G1/put_fruit_on_plate --model_type debug --model_name debug \
  --experiment_name g1_smoke --port 0 --max_steps 3 --repeats 1 --no_record
```

Run this inside the container on a GPU node ([Installation](Installation.md)). Plans are written before the scene
is built; reports and trajectories follow [Results and artifacts](Logging.md).

## Robot identities

The per-family cards (actions, cameras, policies) are in [Robots](Robots.md).

| `--robot` | Identity | Hz: control / physics |
|---|---|---|
| `G1D` | G1-D with Dex1-1 grippers, waist servo-held at zero | 30 / 120 |
| `G1D_g1dsort`, `G1D_waist` | Sorting calibration; the waist profile adds action 17 | 30 / 120 |
| `G1` | G1 arms on the G1-D base: the original Chiral hybrid (parked) | 30 / 120 |
| `G1_unitree` | Official full G1, 29 DoF + Dex1, fixed base (parked) | 30 / 120 |
| `G1_unitree_native` | The same official asset at upstream timing (parked) | 100 / 200 |
| `G1D_specialist`, `G1D_yubi` (and parked `G1_specialist`, `G1_yubi`) | A [swappable gripper](Grippers.md) in place of the Dex1 | 30 / 480 (PhysX only) |

- **One asset for G1D.** Every G1D profile loads the articulated `g1d_waist.usd`. The 16-action profiles hold the
  waist at zero through its PD actuator, which can deflect under load; `G1D_waist` exposes the target as action 17.
  Profiles change calibration and control, never the asset.
- **Actions.** 16 values (17 with the waist), left arm first; grippers are continuous, 1 = open.
- **Different robots, not variants.** The official and hybrid G1 differ in kinematics, calibration and controller;
  a checkpoint for one does not drive another. Neither walks.
- **Dex1 policies.** UnifoLM and LBM need the calibrated Dex1-1 rigs and refuse the
  official G1 and the gripper profiles. Stage hold durations scale with the control rate.

## Scoring and settings

Scoring uses the one ladder of both engines (`realm/environments/ladder.py`); `environments/shared_scoring.py` reads
the hands' contact sensors into it (`LinkContactInputs`) and sets stage holds and the grasp requirement on LIFT.
ROTATED is the table-plane heading change; PLACE_INTO / PLACE_ONTO without `place_check` are DROID's on-top / inside
tests; the drawer twins' TOUCH_AND_MOVE_JOINT follows DROID's 1.x rule. The remaining differences from DROID (no
GRASP closure gate, `place_check` variants, root-pose inputs) are listed under
[One set of predicates](Tasks-and-Perturbations.md#one-set-of-predicates-for-both-engines).

All 17 settings are implemented. Structural changes, global V-LIGHT and V-BG run in serial waves; task, profile and
setting cells that cannot apply are refused explicitly. Cached semantic variants take priority over generated
templates. Some props are approximate (measured extents and hashes, suitability not reviewed): read
[Scenes and perturbations](Tasks-and-Perturbations.md) and [Benchmark parity](Benchmark-Parity.md) before
interpreting generalization scores.

## Pouring

The shipped pour tasks (`task_type: pour_proxy`) pour **rigid foam balls**, not liquid:

| Task | Source → target | Balls (`rubric.n_foam_balls`) |
|---|---|---|
| `G1_ST/pour_pills_into_box` | medicine bottle → pill box | 6 |
| `G1_ST/pour_into_goblet` | bottle → goblet | 15 |
| `DROID10/pour_from_bottle__g1_yellow`, `DROID10/pour_from_bottle__g1_garden` | bottle → bowl | 8 |

- **The balls** (`realm/sim/solids.py`) are rigid spheres, 3 mm radius and 0.3 g, reset as a 2 x 2 x n stack
  inside the source vessel (`foam_balls_ride_source`); segmentation labels them `pills`.
- **Ladder:** REACH, GRASP, LIFT_POUR, MOVE_CLOSE_XY, POURED_PROXY. POURED_PROXY holds when at least one ball is inside
  the target's bounding box and fewer balls are in the source than at reset.
- **Engines.** The pours run on both engines. On PhysX, a pour whose source is a registered hollow vessel (every
  shipped pour except `pour_pills_into_box`) runs the simulation on the CPU device (`step_rules.simulation_device`);
  Newton stays on the GPU.
- **Liquid.** A PBD liquid path (`realm/sim/fluid.py`) remains for a pour task without foam balls; no shipped task
  uses it, and it is PhysX-only.

## Physics backends

PhysX with Kit RTX cameras is the default; `--sim_preset newton` runs the same scenes on Newton MuJoCo-Warp with
OVRTX cameras at the same per-robot rates ([Engines](Engines.md)). `realm/sim/shared_backend.py` owns the
differences:

| Area | PhysX | Newton |
|---|---|---|
| Contacts | PhysX knobs: CCD, friction correlation, bounce threshold, contact-last | Newton's collision pipeline, 4 solver substeps per physics step (`NEWTON_SUBSTEPS`), stiff contacts tuned after reset by `sim/newton_setup.py` |
| Dex1 mimic | PhysX mimic joint, follower passive | MuJoCo equality rows stiffened to `newton_eq_solref` (0.004 s), follower passive (`BIMAN_NEWTON_FINGER_MIMIC=0`: drive-only fingers, which slide) |
| Joint speed | PhysX velocity limits | Each joint target slews toward the command at the joint's limit every substep |
| Gravity-free bodies | `disableGravity` | `mjc:gravcomp = 1` (the official G1 keeps gravity) |
| Robot edits | Authored on every env after cloning | Authored on the prototype by the spawn function (Newton keeps only `env_0` in USD) |
| Props | Authored SimReady variant; zero-range revolute / prismatic joints become fixed joints | SimReady `Newton` variant; convex hulls kept whole, sub-mm³ CoACD slivers dropped; zero-range joints fixed as on PhysX |

The PBD liquid and the PhysX articulation audit refuse on Newton. The measurements behind these choices are in the
[archive](archive/Robot-Docs-2026-11-19.md#physics-backends) and [Bimanual-2026](archive/Bimanual-2026.md).

## Policies and data

`python -m tooling.campaign.eval_policy --help` covers batched openpi, UnifoLM (HTTP + IK), LBM (four views),
`openpi_yam`, `yamlab` and `airoa0`, calibration overrides and rendering controls. Policy servers run in their own
environments; templates are in `scripts/clara/campaign/`.

## Official Unitree G1

`realm/robots/unitree_g1.py` ports
[`G129_CFG_WITH_DEX1_BASE_FIX`](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc/robots/unitree.py)
from `unitree_sim_isaaclab@e30c25b`: direct joint-target implicit PD, without DDS or the walking stack. The values are
upstream tuning, not system identification.

| Parameter | Value |
|---|---|
| Arm KP / KD | [25, 25, 25, 50, 40, 40, 40] / 2 |
| Hand KP / KD | 800 / 3 |
| Waist KP / KD | 10000 / 10000 |
| Gravity / soft joint-limit factor | On / 0.9 |
| Root height / solver iterations | 0.75 m / 8 position, 4 velocity |

- **Files.** Parameters: `realm/config/robots/unitree_g1/profile.yaml`. `measured.json` beside it records joints,
  finger ranges, torso pose and reset hands; regenerate it with `tooling/robots/inspect_unitree_g1.py`
  (`tests/test_unitree_usd.py` checks it). The USD is extracted byte-for-byte from `unitree_sim_isaaclab_usds@394cf24`
  with `SOURCE.json`, licence, manifest and SHA-256 checks; `tooling/assets/fetch_unitree_g1.py` reproduces the extraction
  (its network path is untested).
- **Hand friction.** Upstream's `friction=200` is a legacy PhysX joint coefficient; as an Isaac Lab 3.0.0 actuator
  effort it would lock the 44.5 mm finger range. REALM authors `physxJoint:jointFriction=200` on the four hand joints
  and leaves the actuator field unset; whether Isaac Sim keeps the legacy meaning is open. Newton does not read it.
- **Contacts and cameras.** Grasp requires contacts on both finger groups (three collision links each); official pad
  materials are excluded from REALM's pad-friction rewrite. The root is fixed (`fix_root_link=True`). The D435 head
  camera is on `d435_link`, wrist cameras on `*_hand_base_link`; there is no head stereo pair.
- **Appearance.** `G1` keeps Chiral's `g1s.usd`, stand included; for a full-body G1 with legs use `G1_unitree`.

<a id="chiral-provenance-and-dynamics-gap-2026-11-12"></a>
<a id="arm-dynamics-validation-2026-11-13"></a>

### Arm dynamics

The custom rigs come from [Chiral](https://github.com/ponimatkin/chiral) (`554fb5e`; the shared asset files are
byte-identical) and derive from Unitree `unitree_ros@7d6075f`; `g1s` puts native G1 arms on the G1-D body.

- **G1D** always uses Chiral's identified arm fit (Coulomb and viscous friction and armature on all seven arm joints,
  `fitted_dynamics("g1d")` in `realm/robots/g1_spec.py`) and its wrist-camera payload: 0.5022 kg per Dex1 base link,
  combined into the link's mass, COM and inertia at spawn without rewriting assets. Gains are unchanged.
- **G1** keeps nominal dynamics unless `BIMAN_ARM_DYNAMICS` opts in (table below). Chiral's G1 policy evals ran with
  `g1d_sysid`, as does the [Chiral-parity recipe](Running-Evaluations.md#chiral-parity-g1-policy-evals). Provenance
  records the preset and the fitted joints. The official Unitree profiles are unaffected.
- **Validation.** Replayed against the real G1-D (10,815 commanded steps), the fit lowers the step, sine and sweep
  joint tracking error on both engines, as it did in the original thesis; this is a tracking check, not task success on hardware. Reproduce
  with `tooling/robots/arm_replay/run.sbatch` and `compare.py`. Tables and provenance:
  [archive](archive/Robot-Docs-2026-11-19.md#arm-dynamics-validation-2026-11-13).

| `BIMAN_ARM_DYNAMICS` (G1 only) | Arm joints with the G1D fit | Payload |
|---|---|---|
| `nominal` (default) | none | none |
| `g1d_sysid` | shoulder pitch / roll / yaw, elbow, wrist roll (0-4), as in Chiral | none |
| `g1d_sysid_all` | all seven | none |

## Controller diagnostics and acceptance

Run the ordered [verification gates](Verification-Protocol.md), including `shared_robots`, `yam` and `unitree`. The shared
diagnostic inspects one robot directly:

```sh
python -m tooling.robots.controller_response step --robot G1_unitree --viz none
python -m tooling.robots.controller_response step --robot G1_unitree_native --viz none --hold 1.0
python -m tooling.robots.controller_response replay --robot G1_unitree --viz none \
  --actions /logs/RUN/actions/TASK.parquet --row 0 --states /logs/RUN/qpos/TASK.parquet
```

JSON under `tmp/controller_response/` records live stiffness, damping, friction and limits, gravity sag, effort
shares, step rise / settling / overshoot / error and gripper travel; `replay` measures tracking, lag and optional
recorded-state gaps. The automated verdict requires finite state, half-step arm response and half-range gripper
travel; the other metrics need human review.

A green mobility gate is not fidelity. Before claiming it, inspect friction behaviour, arm sag and contact-free
motion, native 200/100 Hz timing, stage and video durations and calibrated first frames; then run a compatible trained
joint policy and a held-out action/state replay.
