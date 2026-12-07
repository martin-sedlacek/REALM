# Environment variables

This page lists the environment variables REALM reads: runtime paths, run options, and the simulator probe knobs.
The knob tables are generated from `realm/config/engine.py` and `realm/config/knobs.py` by
`tooling/docs/reference_tables.py`.

## Paths and launch

| Variable | Read by | Meaning |
|---|---|---|
| `REALM_DATA_PATH` | wrappers, `setup.sh` | Parent of `realm_assets/` and the `isaac-sim/` caches |
| `REALM_SIF` | `run_apptainer.sh` | Apptainer image |
| `REALM_IMAGE` | `run_docker.sh` | Docker image tag (default `realm:latest`) |
| `REALM_ASSET_ROOT` | wrappers, `realm.paths`, asset fetcher | Asset root (host default `$REALM_DATA_PATH/realm_assets`; `/data/realm_assets` in the container) |
| `REALM_NUCLEUS_DIR` | `realm.paths` | Offline mirror of the Isaac Sim robot assets; set by the entrypoint when the mirror exists |
| `REALM_LOG_DIR` | wrappers | Host directory mounted at `/logs` (default `<repo>/logs`) |
| `REALM_TMP_DIR` | `run_apptainer.sh` | Host directory mounted at `/tmp` (default `<repo>/tmp`) |
| `REALM_KIT_CACHE`, `REALM_OVERLAY_DIR`, `REALM_APPTAINER_ARGS` | `run_apptainer.sh` | Kit cache, writable overlay and extra flags ([Docker and Apptainer](Containers.md#variables)) |
| `ACCEPT_EULA`, `CONTAINER_HOME` | `run_docker.sh` | EULA prompt, container home |
| `OVRTX_DATASTORE_CACHE_PATH` | `realm/sim/launcher.py` | OVRTX derived-data cache (default `/isaac-sim/kit/cache/ovrtx_datastore`) |
| `HF_TOKEN` | asset fetcher | Hugging Face token against rate limits |
| `REALM_LOGS` | results viewer | Log root it browses (default `logs/`) |

## Run options

| Variable | Meaning |
|---|---|
| `REALM_FULL_RES=1` | Native camera sizes for every entry point given no `full_res`: the CLI without `--full-res` / `--no-full-res`, `realm.eval.evaluate()`, `eval_policy` |
| `REALM_SHIPPED_ASSETS=off` | Spawn the registry wrappers on PhysX instead of the SimReady packages ([Engines and presets](Engines.md#objects-and-colliders)) |
| `REALM_COLLIDER_RULES` | `auto` (default), `legacy` or `off` |

`REALM_RENDER_SCALE` was removed; setting it is an error.

## Engine probe knobs

Every knob below is an A/B probe for engine work. Benchmark runs leave them unset: the defaults are the benchmark
values, and a run records every knob that differs (`EngineSettings.record`). A dash means the code gives no
description.

### Engine (`EngineSettings`)

<!-- BEGIN GENERATED: engine-knobs -->
| Variable | Default | Meaning |
|---|---|---|
| `REALM_MJWARP_OVERRIDES` | empty | `MJWarpSolverCfg` fields on top of the preset, as (name, value) pairs (`REALM_MJWARP_OVERRIDES`). |
| `REALM_NEWTON_COLLIDE_HZ` | `240.0` | Contact refresh rate [Hz] of both engines. |
| `REALM_NEWTON_CONTACT_GAP` | `0.002` | Detection gap [m] written on every shape; None keeps the authored per-asset values (`authored`). |
| `REALM_NEWTON_SUBSTEPS` | `4` | DROID's MuJoCo-Warp substeps (`NEWTON_SUBSTEPS`; the shared engine's probe is its own BIMAN_ knob). |
| `REALM_NEWTON_DEPTH_CAP` | `0.002` | - |
| `REALM_NEWTON_PAD_FRICTION` | on | - |
| `REALM_NEWTON_PAD_SOLIMP` | off | - |
| `REALM_NEWTON_VLIMIT_MIMIC` | `leader` | - |
| `REALM_NEWTON_UNIFORM_WORLDS` | on | - |
| `REALM_NEWTON_LIMIT_SOLREF` | `0.004` | Task-object joint-limit time constant [s] (realm/sim/articulation.py); None keeps Newton's mapping. |
| `REALM_PHYSX_SELF_COPY` | off | - |
| `REALM_SHIPPED_ASSETS` | `auto` | `auto` / `off` text as set (realm/assets/shipped.py `shipped_mode` interprets it). |
| `REALM_OVRTX_SETTINGS` | empty | Extra RenderProduct settings, `type name=value` items separated by `;` (parsed where they are applied). |
| `REALM_GRIPPER_PHYSX` | `split` | - |
| `REALM_GRIPPER_SERVO` | unset | - |
| `REALM_GRIPPER_MOTOR` | `dc` | - |
| `REALM_GRIPPER_PAD_MARGIN` | unset | Pad contact margin [m] as text (None: the gripper's `pad_margin`). |
| `REALM_GRIPPER_MIMIC` | on | - |
| `REALM_GRIPPER_PHYSX_HZ` | unset | run a swappable gripper on Newton although it is parked there (an experiment; realm.environments.availability) PhysX rate [Hz] of a robot with a mounted gripper (None: the gripper's `physx_hz`). |
| `REALM_NEWTON_PHYSICS_HZ` | unset | The shared-engine robots' physics tick on Newton [Hz] (probe); None keeps the profile's (120 Hz, as DROID). |
| `REALM_GRIPPER_PAD_SOLREF` | unset | Shared-engine pad contact time constant / friction as text (None: the gripper's own; realm/sim/newton_setup.py). |
| `REALM_GRIPPER_PAD_FRICTION` | unset | - |
| `REALM_GRIPPER_FRICTION_COMBINE` | unset | PhysX friction combine of a mounted gripper's materials (average, min, multiply, max; None: its `friction_combine`). |
| `REALM_GRIPPER_PAD_STIFFNESS` | unset | PhysX compliant pad contact of a mounted gripper: spring stiffness [N/m] and damping [N s/m] as text (None: its `pad_stiffness` / `pad_damping`; stiffness 0 turns it off). |
| `REALM_GRIPPER_PAD_DAMPING` | unset | - |
| `REALM_NEWTON_EQ_SOLREF` | unset | DROID Newton tuning after reset (realm/sim/newton_setup.py), as text: "off"/"none" disables |
| `REALM_NEWTON_GEOM_SOLREF` | unset | - |
| `REALM_STEEL_OVERRIDES` | empty | `SolverSteel` options on top of the steel preset's (realm/sim/newton_steel.py), as (name, value) pairs (`REALM_STEEL_OVERRIDES`, e.g. `drive_mode=augmented,iterations=24`; `pad_torsion_radius` sets the pad spin radius [m] instead of a solver option); probes only. |
| `REALM_STEEL_SUBSTEPS` | `4` | Steel's substeps per physics tick on both engines (`STEEL_SUBSTEPS`). |
<!-- END GENERATED: engine-knobs -->

### Colliders (`ColliderSettings`)

<!-- BEGIN GENERATED: collider-knobs -->
| Variable | Default | Meaning |
|---|---|---|
| `REALM_COLLIDER_RULES` | `auto` | `auto` (the ladder), `legacy` (the earlier rules) or `off` (every asset as shipped). |
| `REALM_NEWTON_PRECISE_MIN_DEPTH_M` | unset | Newton's hull / decomposition switch [m]; None: the ladder's `NEWTON_PRECISE_MIN_DEPTH_M`. |
| `REALM_NEWTON_HULL_VERTICES` | unset | Cap on Newton's hull vertex count; None keeps the full hull. |
| `REALM_COLLIDER_CACHE` | `~/.cache/realm/colliders` | Disk cache of collider metrics and Newton's convex pieces (`~` expanded where it is used); the first Newton build fills it, later builds reuse it, an empty directory regenerates (Containers.md#coacd-pins). |
| `REALM_COLLIDER_COACD_WORKERS` | unset | One-thread CoACD child processes run at once; None: the CPUs this process may run on. |
<!-- END GENERATED: collider-knobs -->

### Cameras (`RenderSettings`)

<!-- BEGIN GENERATED: render-knobs -->
| Variable | Default | Meaning |
|---|---|---|
| `REALM_CAMERA_PHOTOMETRY` | on | The gripper fisheyes' lens falloff and auto-exposure (`0` turns them off). |
| `REALM_CAMERA_JPEG` | unset | JPEG quality of a round trip added to every gripper fisheye; None: none. |
| `REALM_CAMERA_STREAM` | on | Each camera's own clock and latency (`0`: live views). |
<!-- END GENERATED: render-knobs -->

### Shared-engine Newton scene (`SharedEngineSettings`)

<!-- BEGIN GENERATED: shared-engine-knobs -->
| Variable | Default | Meaning |
|---|---|---|
| `BIMAN_NEWTON_SUBSTEPS` | unset | MuJoCo-Warp substeps instead of the robot's own; None keeps them. |
| `BIMAN_GROUND` | off | One ground collider shared by every world on Newton (`BIMAN_GROUND=shared`) instead of one per env. |
<!-- END GENERATED: shared-engine-knobs -->

### Shared-engine rig (`BimanualKnobs`)

Plan knobs change the task's objects and so the plan; all of them are recorded in the plan's `configuration`. Some
settings used for the Chiral-parity G1 evaluation set `BIMAN_LOOK=real` and `BIMAN_ARM_DYNAMICS=g1d_sysid`
([Evaluating policies](Running-Evaluations.md#chiral-parity-g1-policy-evals)).

<!-- BEGIN GENERATED: biman-knobs -->
| Variable | Group | Default | Meaning |
|---|---|---|---|
| `BIMAN_ASSET_SWAP` | plan | empty | - |
| `BIMAN_ARTIC_SCALE` | plan | `uniform` | - |
| `BIMAN_OBJECT_SCALE` | plan | empty | - |
| `BIMAN_BLOCK_SIZE` | plan | unset | - |
| `BIMAN_FINGER_OVERDRIVE` | robot | `0.005` | - |
| `BIMAN_FINGER_MIMIC` | robot | on | - |
| `BIMAN_FINGER_EFFORT` | robot | `40.0` | - |
| `BIMAN_NEWTON_FINGER_MIMIC` | robot | on | Newton: keep the Dex1 mimic joints as equality rows with time constant [s]; off, the pair slides 2-4 cm. |
| `BIMAN_NEWTON_EQ_SOLREF` | robot | `0.004` | the one coupling time constant (realm.config.engine) |
| `BIMAN_NEWTON_DRIVEN_FOLLOWERS` | robot | off | Newton: also drive the mimic follower with the leader's PD (False: the PhysX arrangement, less chatter). |
| `BIMAN_NEWTON_FINGER_KD` | robot | unset | Newton: Dex1 finger drive damping [N s/m] in place of the PhysX-fitted 94, for experiments (None: 94). |
| `BIMAN_ARM_DYNAMICS` | robot | `nominal` | "nominal" (armature, no friction), "g1d_sysid" (g1_spec.G1D_SYSID; G1: shared joints) or "g1d_sysid_all". |
| `BIMAN_TORSO_PITCH` | robot | `0.0` | - |
| `BIMAN_SELF_COLLIDE` | robot | off | - |
| `BIMAN_TABLE_Z` | robot | unset | - |
| `BIMAN_FRICTION_CORR` | robot | `0.00625` | - |
| `BIMAN_BOUNCE` | robot | `0.01` | - |
| `BIMAN_CONTACT_LAST` | robot | on | - |
| `BIMAN_TORSION` | robot | `0.0` | - |
| `BIMAN_BELT_SPEED` | robot | unset | - |
| `BIMAN_PAD_COMPLIANT` | robot | `0.0` | - |
| `BIMAN_PAD_COMBINE` | robot | `3.0` | - |
| `BIMAN_PAD_DAMPING` | robot | `50.0` | - |
| `BIMAN_HINGE_FRICTION` | robot | unset | - |
| `BIMAN_EXPERT_SPEED` | robot | `1.0` | Unread; recorded in plans; removed with the next all-plan change. This and the next four are the scripted expert's drive knobs (branch wip-experts); every plan records `knobs.as_dict()`. |
| `BIMAN_EXPERT_CLOSE` | robot | `0.0` | - |
| `BIMAN_EXPERT_TELEOP` | robot | empty | - |
| `BIMAN_EXPERT_TELEOP_FALLBACK` | robot | off | - |
| `BIMAN_EXPERT_REST` | robot | empty | - |
| `BIMAN_HEAD_K` | render | unset | - |
| `BIMAN_CAM_CROP` | render | off | - |
| `BIMAN_HEAD_STEREO` | render | off | - |
| `BIMAN_LOOK` | render | empty | - |
| `BIMAN_LOOK_GAIN_HEAD` | render | `0.755,0.786,0.82` | - |
| `BIMAN_LOOK_GAIN_WRIST` | render | `0.676,0.671,0.67` | - |
| `BIMAN_RENDERMODE` | render | empty | - |
| `BIMAN_AA` | render | empty | - |
| `BIMAN_AUTO_DOWNLOAD` | debug | on | - |
| `BIMAN_RUBRIC_TRACE` | debug | `0` | - |
<!-- END GENERATED: biman-knobs -->
