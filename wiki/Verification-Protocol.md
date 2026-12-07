# Verification protocol

Run host checks, Linux CPU preflight, then GPU acceptance in order.
A compiled plan or successful debug rollout establishes plumbing, not physical task success.
Original benchmark gaps in [Benchmark parity](Benchmark-Parity.md) require curation beyond GPU tests.

## Acceptance scope

| Area | Implemented | Still requires acceptance |
|---|---|---|
| DROID | Original joint/task impedance, native DM absolute/delta EE mapping, reference Coriolis, two assets | Native worker; frame/link and signed response checks on Newton and PhysX |
| G1 / Unitree / YAM | Joint layouts, actuators, grippers, cameras and fixed-base scenes | Tracking, reset, contacts and calibrated policy behavior; no sys-ID or walking claim |
| Tasks | 10 built REALM10 twins (the 2 drawer twins DROID only), 76 shared specs, 17 settings and explicit refusals | Full matrix, positive/negative scoring examples and authored-prop suitability |
| Scenes | Rooms/HDRIs, V-BG, pinned fetchers and offline mirrors | Complete downloads, geometry, calibration and exposure |
| Artifacts/performance | Metrics, journals, resume, streaming and opt-in switches | Determinism, decoded video, real policy batches and GPU scaling |

Simulator acceptance remains **VERIFY-IN-CONTAINER** until these checks and reviews are recorded.
Kit exit codes are unreliable; require printed verdicts and complete artifacts. A GPU tier 2 step is judged
by its log's `PASSED` / `FAILED` line and, for comparisons, the comparator's verdict (`compare_e2e.py`,
`compare_reports.py`); never by a missing traceback. A runner that logs srun's status must capture it on the line
right after srun (`rc=$?`): an `echo "$(date) ... $?"` logs the status of the command substitution, which is always
0 (every tmp/code-quality tier 2 script had this until 2026-11-18).
Before a Newton `--deterministic` cell, a tier 2 script asserts it on the host:
`uv run python -m tooling.physics.nv_census --check ROBOT TASK KIND SEED NUM_ENVS` exits non-zero when the cell's
nv per world is over 60 ([Reproducibility](Reproducibility.md#scope-of-the-determinism-gate-on-newton)).
Automated gates do not establish hardware fidelity or original REALM parity.

## 1. Host checks

From the repository root, without a container or GPU:

```sh
uv sync --locked
uv run ruff check realm examples tests scripts tooling packages/realm-policy-clients packages/openpi-batch-server
uv run python tests/run_suite.py --only local --strict --out tmp/verification/host.json --junit-xml tmp/verification/host.xml
uv run python -m realm audit --out tmp/verification/audit.json
uv run python -m realm validate --matrix --out tmp/verification/matrix.json
```

Keep JSON/JUnit and per-test logs under the same verification directory.
The matrix distinguishes ready dependencies, capability refusals and implementation errors.
Refusals are not simulated passes. `uv run python tests/run_suite.py --list` lists registered
tests, runtime requirements and selections without executing them. (`uv run make check` is the
Ruff + local-suite pair.)

### Reset geometry (A51)

No planned pair of bodies may interpenetrate at reset by more than 1 mm: dynamic-dynamic, dynamic-static (table,
conveyor, floor, fixed or surface objects), dynamic-robot and robot-static at the plan's start pose (a fixed object
does not move, so the settle pushes the robot off its hold pose instead: conveyor_klt's container turned G1D's
right shoulder 9.8 deg), and fixed objects against the table / conveyor slab, with collider boxes as upper bounds
(`tooling/physics/reset_geometry.py`; a robot link's box is refined by its occupancy surface cubes). Not judged:
robot links among themselves, the floor the robot stands on, links welded to the robot's root against fixed scenery
(neither moves), and scenery among bounds of scenery. A deeper pair is a violation unless an exception names its
reason (an object held in an open container, scenery pushed under the support an object rests on, or a robot link
inside the box of twin furniture, which bounds legs, seat and back: GPU resets showed 0.00 deg of robot motion for
26-98 mm deep boxes). There is no
allow-list for overlaps a task file authors: a task file must not start anything inside anything (the robot at its
start pose included). The local suite runs a ~10 s sample (`tests/test_reset_geometry.py`);
the full run is a tier-2 host row (about 10 min on 32 cores). There is one registry, the repo's object list
`realm/config/objects/objects.yaml` (the asset root holds only sources):

```sh
uv run python -m tooling.physics.reset_geometry --out tmp/p8/reset_geometry --jobs 32
```

It walks the stream census's cells (twin suite on every robot, native shared suites on every shared robot, every
kind) at the census seed with 25 rollouts (`--seeds 0 1234 2026` for more); the exit status is 1 on any violation
or error. Accept at 0 violations and 0 errors.

### G0 goldens

The local suite includes the plan goldens (`tests/test_plan_golden.py`, `tests/golden/plan_hashes.json`;
every robot, seed 0), the host half of the collider/mass snapshot (`tests/golden/collider_snapshot.json`),
the depth-source checks and the step-order tests (`tests/test_step_order.py`: `install_newton_patches`
and `finish_spawn` order). Any golden diff is a behaviour change: a restructuring must not regenerate
them. The parts that need extra packages or assets:

```sh
REALM_PLAN_GOLDEN_SEEDS=all uv run python -m pytest -q tests/test_plan_golden.py
REALM_ASSET_ROOT=$REALM_DATA_PATH/realm_assets uv run --with usd-core --with scipy python -m pytest -q tests/test_collider_snapshot.py
```

### Controller verification (offline)

Each embodiment's controller chain (policy action -> IK -> joint targets -> actuator -> drive/torque; gripper
command -> finger targets) is host-tested on plain inputs against independent references: Franka's published
DH table for the DROID IK model, the URDF link-tree FK for the G1 IKs, the Lagrangian mass-matrix identity for
the Coriolis term. Shared-engine `articulation_cfg` runs unchanged against recording stand-ins for the Isaac
Lab cfg classes (`tests/fakes/isaaclab_cfg.py`). Every robot refuses a NaN / inf action at `step`
(`realm.robots.joints.finite_actions`, `test_shared_control`).

| Embodiment | Covered offline | Still needs the sim |
|---|---|---|
| DROID | Impedance law: original gains, SPD spring / dissipative damper, saturation at the Franka torque limits (`test_droid_controller`, `test_droid_actuation`); runtime joint order and root-frame Jacobian (`test_droid_torch`); Coriolis vs the mass-matrix identity (`test_droid_ik`); IK model = Franka DH, EE frame (`ee_link`, `ee_offset_rot`, wrist site), limits agreeing across datasheet / MJCF / definitions / controller (`test_droid_kinematics`); EE error law, clamps, gimbal round-off (`test_droid_kinematics`, `test_droid_controller`); DM mapper: per-axis single-step response, closed-loop reach of random poses (< 3 mm / 3 mrad), joint-limit margin, unreachable and singular inputs, determinism, NaN refusal (`test_droid_ik`, control venv); per-engine actuator cfg (zero arm PD, joint7 armature, Robotiq drive), gripper command / state / mirror, Newton slew and 0.49 s stroke (`test_droid_actuation`) | Isaac `franka.usd` joint order / limits / EE body vs the definitions; impedance tracking under contact; EE command tracking with the real dynamics (`controls` level); Robotiq linkage closing on objects |
| G1D (and parked G1) | Action -> named joint targets in any DOF order, Dex1 opening / overdrive / clipping, state readback, waist column, zero command delay (`test_shared_control`, `test_shared_robots`, `test_yam`); actuator cfg: arm KP/KD, Chiral sys-ID armature / friction / viscous, Dex1 drive and mimic followers, waist hold (`test_shared_control`); Newton finger edits; 0.2 s finger stroke on both engines; G1 ArmIK vs URDF FK, round trips and the NumPy IK iterates (`test_g1_ik`, `test_arm_ik`) | Implicit-PD tracking and the identified friction as Isaac Lab / Newton interpret it (`controller_response`); mimic joints on the stage; payload |
| Unitree G1 (parked) | Joint mapping and Dex1 limits (`test_unitree`); upstream gains on every joint (`test_shared_control`); dual-arm casadi IK vs URDF FK, round trips within its regularised 2 cm / 0.1 rad, filter (`test_g1_ik`, `--with casadi`) | Legacy hand friction on PhysX; step responses |
| YAM, YAM_crank_bimanual_aligned_pd_control (+ base PD) | Name mapping, mirrored fingers, crank open direction, gain set per profile, arm / finger effort and finger 0.16 m/s (0.3 s stroke) (`test_yam`, `test_shared_control`); policy units (`test_yam`); USD chain (`test_yam_usd`, pxr) | Arm velocity limits (USD values, read by the Newton slew); tracking with contacts |
| Shared engine | `slew_rate`, `substep_plan`, start rows (`test_builder_decisions`); `slew_step` vs its NumPy reference (`test_droid_actuation`, torch) | The per-substep target writes in `TaskEnv` |

Commands (tier 1 runs the NumPy parts; the extras skip cleanly without their packages):

```sh
uv run python -m pytest -q tests/test_droid_kinematics.py tests/test_droid_actuation.py tests/test_shared_control.py tests/test_g1_ik.py
uv run --with torch --with casadi --with mujoco python -m pytest -q tests/test_droid_actuation.py tests/test_g1_ik.py tests/test_droid_ik.py
# DM Robotics mapper: the control venv from the container's lock (Linux x86_64, Python 3.12)
uv venv --python 3.12 tmp/control-venv && uv pip install --python tmp/control-venv/bin/python -r .docker/control-requirements.lock
PYTHONPATH=. MUJOCO_GL=disable tmp/control-venv/bin/python -m pytest -q tests/test_droid_mujoco.py tests/test_droid_ik.py
```

In the container they run in `preflight` (`test_control_cpu` for the DM tests, `test_droid_ik`,
`test_g1_ik_casadi`, `test_droid_actuation_torch`).

### Still only verifiable in the simulator

Decisions are host-tested on plain inputs (dummy inputs in, expected outputs out); what is left needs a built
scene (GPU tiers below). Shrink this list as decisions move into host-tested functions.

- **Plan layout rules** (`environments/layout_rules.py`): every decision is host-tested; only whether a legal plan
  also rests physically (no off-support drift, no ejection at reset) needs the engines.
- **Colliders / mass** (`sim/colliders/`, `sim/mass.py`): ladder table, per-part depth, CoACD piece merge (CoACD
  injected), mass facts / split / notes and log lines are host tests; USD authoring runs on in-memory stages
  (usd-core) and the collider/mass snapshot (`tests/test_collider_snapshot.py`, pxr + assets). Sim-only: real CoACD
  piece counts (`collider_audit.py --coacd`), how each engine imports the authored approximation and mass (Newton
  hull vertex limit, PhysX SDF vs convex contacts), and the resulting rest / grasp behaviour. Newton's object
  pieces are pinned by digest (`tests/test_coacd_pins.py` on the host cache); the cold rebuild against the pins is
  a CPU-only image run ([Containers](Containers.md#coacd-pins)).
- **Builders** (`tests/test_builder_decisions.py`, `tests/test_newton_setup.py`): Isaac Lab cfg construction and
  spawning in `sim/objects.py` (`object_cfg`, the USD spawners), pxr readers (`inspect_usd`, `body_offset_of`,
  `root_xform_of`), the writes of `scene_builder.write_object_poses` / `write_object_joints` and the shared engine's
  `_write_defaults` / `_advance`, and `newton_setup.after_reset` against a real MuJoCo-Warp model (array layouts of
  `eq_*`, `geom_condim`, `geom_solref`, `geom_friction`).
- **Engine settings and Newton patches** (knob parsing, cfg field dicts and the NumPy references in
  `sim/newton_math.py` are host tests): the Isaac Lab cfg objects the field dicts become
  (`newton_cfg.newton_mjwarp_cfg`, `render_cfg.build_renderer_cfg`, `presets.build_physics_cfg`); writes on a live
  model (`set_newton_contact_gap`, `set_mjwarp_model_rows`, `apply_pad_impedance`, the depth-cap callback inside
  CUDA graph capture, the velocity-limit conditional graph node); the OVRTX render-product hook; the replicator
  wrappers (`newton_worlds.newton_uniform_worlds`, `physx_worlds.physx_single_env_sources`) on a real wave; gripper
  drives and mimic authoring on a stage.
- **Shared-engine knobs** (`tests/test_knobs.py`; code in `sim/{shared_backend,shared_scene,shared_physics}.py`, `robots/g1.py`): whether each `RobotKnobs` / `RenderKnobs` field reaches its Isaac
  Lab / Newton / PhysX setting.

CPU Warp checks of the Newton kernels against their NumPy references, on the host:

```sh
uv run --with warp-lang --with newton==1.6.1 python -m pytest -q tests/test_newton_depth_cap.py tests/test_newton_convex_depth.py tests/test_newton_math.py tests/test_step_order.py
```

`tests/test_newton_math.py`'s velocity-limit kernel comparison also needs `--with mujoco --with mujoco-warp`
(skipped otherwise); the CPU solver tests (`test_newton_velocity_limit`, `test_newton_manifold`) run in the container.

## 2. Linux CPU preflight

Build the container and prepare assets using [Installation](Installation.md).
The suite runner uses Apptainer for container tests; run it from the **Linux host**, where
`REALM_SIF` and `REALM_DATA_PATH` are set. It invokes the runtime wrapper for each child.

```sh
export REALM_SIF=/path/to/realm.sif
export REALM_DATA_PATH=/path/to/realm/data
uv run python -m realm.assets.fetch --catalog --root "$REALM_DATA_PATH/realm_assets" --verify-only
scripts/prepare_assets.sh --data-path "$REALM_DATA_PATH" --verify-only
scripts/run_apptainer.sh python -m realm.assets.nucleus --root /data/realm_assets/nucleus --verify-only
uv run python tests/run_suite.py --level preflight --strict --out tmp/verification/preflight.json --junit-xml tmp/verification/preflight.xml
```

Preflight checks USD structure/hashes, asset references, shared rubrics, native IK, tensor torque,
reference dynamics, fluid arrays and storage/ownership contracts. Missing assets must be prepared
before proceeding.

DM Robotics 0.10.0 requires MuJoCo 3.3.3 in `/opt/realm-control-venv`; never install it into
Isaac Lab's venv. The JSON-lines worker maps EE commands; episode physics stays in Isaac.
The native controller wheel requires Linux x86_64. Host math checks on other platforms do not
replace this native preflight.

Docker users can run individual test drivers through `scripts/run_docker.sh`; the automated
suite's container orchestration requires Apptainer.

## 3. GPU gates

On a Linux GPU workstation or an allocated GPU compute node, first recheck host/preflight
evidence, then run the GPU levels from the host:

```sh
uv run python tests/run_suite.py --only local --report --strict --out tmp/verification/host.json --junit-xml tmp/verification/host.xml
uv run python tests/run_suite.py --level preflight --report --strict --out tmp/verification/preflight.json --junit-xml tmp/verification/preflight.xml
for level in controls bimanual yam unitree grippers determinism e2e; do
  uv run python tests/run_suite.py --level "$level" --strict \
    --out "tmp/verification/$level.json" --junit-xml "tmp/verification/$level.xml"
done
```

No scheduler is required on a workstation. To target an existing Slurm allocation, add
`--jobid JOB_ID` to each executing suite command; it requires one exact RUNNING allocation.
Omitting it executes on the current host, so enter a GPU node before starting remote runs.
Every level runs the default engine (Isaac Sim PhysX + Kit RTX, `realm.sim.presets.DEFAULT_PRESET`)
unless its tests name a preset. Newton + OVRTX: `--level e2e_newton` runs the `e2e` smoke matrix,
`--level scenes_newton` the twin scene hold, `test_throughput_newton` the scaling sweep, and
`--sim_args "--sim_preset newton"` runs any other level (bimanual, yam, unitree, determinism) on Newton.
The last full Newton acceptance of these levels predates the default switch (see [Status](Status.md)).

1. **Controls:** both DROID assets × joint/absolute EE/delta EE × Newton/PhysX.
   Each probe resets before both signs of all 7 joints or 6 Cartesian axes.
   `DROID_RESPONSE` records measured deltas; absolute Euler errors wrap at ±π and delta
   rotations use the root frame. These are direction/mobility gates, not accuracy approval.
   Shared responses cover every arm/finger column, logging live KP/KD/friction, sag, effort
   and travel; inspect the reports described in [Bimanual](Shared-Robots.md).
2. **Scenes:** all G1 rigs, both official G1 rates, every YAM profile, articulated props,
   liquid/solid pouring, conveyors and HDRI. Check reset/hold, mounts, contacts, sensor ordering
   and teardown. Nonzero camera images alone are insufficient visual acceptance.
3. **Determinism:** fresh same-seed processes require complete identical normalized plans/reports
   and finite qpos/actions within absolute tolerance 1e-6. This does not guarantee cross-device,
   renderer or stochastic-policy equality. Nor does it carry across wave compositions on PhysX: a
   change confined to one env, even a contact-free one, has changed other envs of the same wave once
   their contact ran away (measured in the push cell only; whether ordinary contact couples too, and
   whether Newton does, awaits a GPU check). So do not demand per-env equality across a different
   `--num_envs`, shard, resume cut, rebound scene or parked-env variant for contact-rich rollouts;
   expect it for contact-poor ones and compare contact-rich cells by rates
   ([Reproducibility](Reproducibility.md), "Wave composition on PhysX"; P2's 1-vs-4-env probe in
   [Status](Status.md) is consistent with it).
4. **E2E smoke:** one ready task per robot/setting plus DROID control modes, three repeats in
   waves of two. Require every report, trajectory and journal entry; no unsupported/proxy flags
   may appear in completed cells. Five-step holding-policy runs do not test task solvability.

5. **Per-env robot contact (B1; every image or Isaac Lab change):** `--level scenes` includes
   `test_b1_touch_<twin>`: one mixed wave per twin (SB-VRB / VSB-NOBJ / SB-NOUN, 8 envs, seed 1234;
   push_switch at Default) plus `test_b1_touch_pick_spoon_vb_mobj` (VB-MOBJ at 20 envs, the smallest wave the old
   layout exposed), where `tooling/physics/touch_probe.py --require_contact` presses the closed hand onto
   the bare support and onto the main object in every env and fails unless every env collides. Run it on both
   presets after an image switch (`--sim_args "--sim_preset newton"` for Newton). A uniform wave passing is not
   enough: the 47.2 image lost robot contact only in mixed waves, and the v19 image check covered uniform kinds
   only. Any env that "passes through" blocks the image ([Known Issues](Known-Issues.md), B1).
   If one does, run the same cell with `--checks swap` and `--checks swapinv` (touch_probe): the press that collides
   says which env's scene that robot is paired with, the B1 bisect's direction test.
   On the same image switch, run `--level preflight --strict` (section 2) in the new image first: a red entry blocks it.

Run or shard the full artifact matrix **inside the GPU container**:

```sh
python tests/test_benchmark_e2e.py --scope smoke --robots DROID,G1D,YAM_crank_bimanual_aligned_pd_control,G1_unitree --out /logs/e2e-core
python tests/test_benchmark_e2e.py --scope matrix --shards 32 --shard 0 --out /logs/matrix-0
```

Use shards 0–31 with distinct fresh paths. `--list` previews manifests without simulation.
The full matrix covers ready cells and gain aliases. Do not let old output satisfy a failed rerun.

## 4. Review scoring, visuals and trained policies

Current maintainer scope (2026-11-06): trained-policy acceptance is deferred. Prioritize
performance verification, controller behavior, physics correctness and [REALM10 scene
completion](REALM10-Completion.md). Policy use is limited to short DROID debugging sessions;
the checkpoint examples below describe a later acceptance phase.

Record cell/seed, exact command, evidence path, reviewer and PASS/FAIL for each manual check:

- Positive and negative grasp/placement, drawer, switch, hanging and pouring examples.
- Deliberate arm/table and arm/torso collision onsets, with no resting false positives.
- Frozen terminal metrics in early-ending slots while other slots continue.
- First-frame calibration, room/wall/panel geometry, exposure, semantic referents and depth/masks.
- Compatible trained checkpoints for every intended embodiment/controller contract.

Inside the container, start with one environment and a task the deployed checkpoint was trained
to solve:

```sh
python examples/02_evaluate.py --robot DROID --control joint --model_type openpi --model_name CHECKPOINT_ID --port 8000 --experiment_name policy-acceptance --run_id droid --task_id 0 --viz none --num_envs 1 --repeats 3 --log_dir /logs
python examples/02_evaluate.py --robot G1D --model_type openpi_g1 --model_name CHECKPOINT_ID --port 8000 --experiment_name policy-acceptance --run_id g1 --task G1/put_fruit_on_plate --viz none --num_envs 1 --repeats 3 --log_dir /logs
python examples/02_evaluate.py --robot YAM_crank_bimanual_aligned_pd_control --model_type yamlab --model_name CHECKPOINT_ID --port 8000 --experiment_name policy-acceptance --run_id yam --task G1/put_fruit_on_plate --viz none --num_envs 1 --repeats 3 --log_dir /logs
python -m realm check-run /logs/policy-acceptance/CHECKPOINT_ID/droid --repeats 3 --video
```

Replace checkpoint/task/port with a compatible deployment; the name only labels logs.
Record normalization, image keys, horizon and server settings. Official G1 requires its own
checkpoint; DROID EE requires the matching absolute/delta convention. A debug failure is expected
and cannot prove a success predicate can become true.

## 5. Accept performance changes

Follow [Performance](Performance.md) for single-switch A/B commands, 1/4/16-env scaling,
storage/camera/room trials and Nsight profiling. Complete artifacts and matching plans/reports/
trajectories are prerequisites; separately inspect images and decoded cadence.
Test partial/heterogeneous waves, reset history and real stochastic-policy batches.
Performance switches stay off until accepted; GPU speedups require measurements on the target system.

To run the fluid gate separately from the host:

```sh
uv run python tests/run_suite.py --only test_shared_robot_fluid --strict --out tmp/verification/fluid.json --junit-xml tmp/verification/fluid.xml
```

## Evidence and reruns

Reports record `selected`, `suite_sha256` and `complete`. A new invocation removes old JUnit
and starts incomplete JSON; strict checks reject stale, partial, duplicated, failed or missing
evidence. Source/test changes require fresh evidence. Use `--report --strict` with the original
selection and JSON/JUnit paths to recheck a completed stage without executing tests.

Retain SIF SHA-256, asset/registry manifests, source/configuration, GPU/driver and checkpoint/server
identity with every run. A source fingerprint cannot authenticate container bytes or remote weights.
Missing manual reviews remain open even when automated gates pass.
