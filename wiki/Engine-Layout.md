# Engine layout: DROID engine vs shared engine (P6 stage 0)

The difference table that [Code quality plan, phase 2](Code-Quality-Plan-2.md) track P6 asks for before any
module leaves a `bimanual` folder. Read-only survey of `main` at `cd6df87`; every line range below is on that
commit. `bimanual` names the second ("shared") engine used by G1, YAM (one- and two-arm) and the Unitree G1; see
[Architecture](Architecture.md) for the module map this refines. Module paths are those after P6 stage 1, which
moved the finished modules out of the three folders (`inference/bimanual/` is gone; `sim/bimanual/` and
`environments/bimanual/` keep the modules stage 2 merges); line ranges stay those of `cd6df87`. Stage 1 also merged
the "merge candidate" functions below.
Later, `dreamzero.py`, the AIRoA-0 and UnifoLM wire protocols and `serve_batched.py` left `realm/inference/` for
`packages/realm-policy-clients` and `packages/openpi-batch-server` ([Architecture](Architecture.md#module-map)); the
paths below are the survey's.

Scope: `realm/sim/bimanual` (19 files), `realm/environments/bimanual` (9), `realm/inference/bimanual` (9),
5,491 lines with the three empty `__init__.py` (the plan's "about 5,800" is high). The shared driver
`realm/shared_eval.py`, the typed plan `environments/shared_plan.py`, the factory `inference/policy.py` and the
YAM codecs `inference/{openpi_yam,yamlab}.py` already sit in the parent packages; they appear where their layer
needs them.

## How to read the verdicts

Every module moves out of its `bimanual` folder in stage 1. The verdict says what else P6 may do with its logic:

| Verdict | Meaning |
|---|---|
| **moves as is** | No DROID counterpart, or it is already the one implementation both engines call. Stage 1 renames / moves it only. |
| **merge candidate** | It holds a function that is the same logic as another one, value-equal on the host (exact-equality sweep). Stage 1 may merge that function. Anything else in the module moves as is. |
| **merge changes results** | Its overlap with DROID logic differs in inputs, thresholds, frames, draw order or float rounding. Only stage 2 can merge it, on the maintainer's word. |

A module with both a host-provable duplicate and a stage-2 overlap is listed as **merge candidate**; its line
names the stage-2 part too.

## Already shared across the folder boundary

The DROID engine already imports these "bimanual" modules; they are shared code living in the wrong place:

| Import (cd6df87) | What DROID takes |
|---|---|
| `eval.py:42`, `eval.py:120` | `sim/bimanual/backend.resolve`, `launcher.active_backend` (shared-engine hand-off) |
| `environments/env.py:35` | `sim/contact_topology.self_mask` |
| `sim/backgrounds.py:38-40` | `backend.newton_visual_only`, `config.STUDIO_*`, `rooms.ROOMS` |
| `sim/layout.py:9`, `sim/background_plan.py:10`, `assets/registry_fetch.py:294` | `rooms.room_extent`, `rooms.ROOMS` |
| `sim/render_cfg.py:17` | `config.render_preset` |
| `environments/waves.py:7` | `environments/bimanual/perturbations.STRUCTURAL` |
| `environments/perturbations/v_view.py:8` | `environments/capabilities.UnsupportedCell` |
| `inference/client.py:129` (message only) | `inference/serve_batched` is DROID's batched server too |

Importers outside the three folders that stage 1 repoints: 28 files in `realm/` (the since-removed expert
included), 52 in
`tests/`, 21 in `tooling/`, none in `scripts/` or `examples/`.

## Layers

### 1. Driver

| DROID | Shared |
|---|---|
| `eval.py` (`_evaluate_droid` 178-244, `_DroidRun` 270-383), `rollout.py` (`DroidWave` 114-148, `DroidPolicy` 151-166, `DroidReads` 169-223, `droid_row` 235-257) | `shared_eval.py` (`_evaluate` 115-139, `_run_waves` 178-217, `SharedWave` 225-249, `SharedReads` 252-284, `_run_wave` 287-325, `_row` 328-356) |

Both drive the one loop `wave.run_wave` with the one progress record `wave.StageProgress` (`{stage: first step}`;
DROID's `LatchedProgress` went in P6s2b (i), 2026-11-18). Since d2 commit 5 both hand it the one env through the one
adapter `wave.EnvWave` (`DroidWave` and `SharedWave` are gone): `reset` includes the robot's warm-up, DROID passes
its gripper convention (`rollout.droid_commands`) as the command map; the reads stay per engine (`DroidReads` over the
env's views, `SharedReads` over its scorer).

- DROID only: plans each wave lazily and replays completed waves' draws on resume
  (`_replay_completed_waves` 386-395); splits a wave the layout refuses into one-env plans (`waves.wave_plans`,
  `eval.py:230`); scene reuse or a fresh build (`_scene`); per-env `InferenceClient` + `PolicyChunks`;
  warm-up renders; EE control; per-run catalogue / preset / `engine_plan`.
- Shared only: builds every wave's plan up front (`shared_eval.py:126-128`) and journals all pending rollouts
  before the first build (`_journal` 152-168); keeps the scene whenever `num_envs`, task spec and room match
  (`_run_waves` 186-204, i.e. scene reuse is the shared engine's default); `make_policy` registry; stereo for
  LBM; NaN worlds zeroed for the policy (`SharedReads.held` 274-276); placed fraction; four-view half-res video.
- Same logic twice:
  - `bimanual_eval._collision_flags` 220-222 and `sim/bimanual/env.py` `TaskEnv.collision_flags` 363-365: same
    body.
  - `SharedWave.object_poses` 239-243 and `TaskEnv.object_poses` 357-361: same body.
  - Parquet mode: `shared_eval.py:122` and `eval.py:219`, same expression.
  - Teardown: `shared_eval.py:211-217` and `_DroidRun.close` 372-383 (recorders, env, `close_parquets`,
    clients, `timings.write`); same steps, different order of client close vs `close_parquets`.
  - Positive-count checks: `bimanual_eval._check` 143-144 and `eval.py:181-182`.
  - Result row: `droid_row` (`rollout.py:235-257`) and `_row` (`shared_eval.py:328-356`) share the
    `result_row` / `motion_fields` / `failure_events` skeleton; progress, stage label, motion columns, drop gating
    and the support height differ.
- One driver would take: a planner callable (lazy per wave or eager), a scene policy
  (`compatible(env, plan)` + `rebind(plan)` + `build(plan)`), the progress class, a reads object, a recorder
  factory, a row builder and the journal record. The two journal timings (per wave vs all up front) give the same
  plan lines but different contents after a crash mid-run.

### 2. Env

| DROID | Shared |
|---|---|
| `environments/env.py` `RealmEnv` 53-407, `environments/env_logic.py` `DroidWaveLogic` 37-142, `EnvView` 145-210 | `sim/bimanual/env.py` `TaskEnv` 45-437 |

- DROID only: warm-up with gripper close/open (`warmup` 159-177); EE control and `DroidController` impedance
  every substep (`_physics_steps` 250-265); `rebind` for `reuse_scene` (113-129); `Observation` dataclass;
  per-env `EnvView` 1.x facade; SB-NOUN main-sensed masking (`env_logic.py:106-109`).
- Shared only: runtime perturber at reset (`reset` 310-319); action delay and `JointLayout`; conveyor belt drive per
  substep; pour (fluid / foam balls); `start_override`; look gain; `audit_summary` 387-423; grasp trace 425-437;
  deferred sensor update (`_advance` 277-290); torso-frame pose writes (`set_object_pose_torso`).
- Same logic twice:
  - Newton target slew: `TaskEnv._set_targets` / `_slew_targets` 129-140 (every joint, rate
    `limits / physics_hz`, `decisions.slew_rate`) and `RealmEnv.step` 195-202 + `_physics_steps` 259-261
    (gripper joint only, rate `limit * h.dt`). Both use `arrays.slew_step`. `x / hz` and `x * (1 / hz)` can
    differ by one ULP: **merge changes results**.
  - Zero object velocities after the settle: `TaskEnv._zero_object_velocities` 329-337 and
    `scene_builder.zero_object_velocities` 467-472 (fixed-base test on `twin.spec` vs the layout prototype).
  - Settle loop: `TaskEnv._settle` 339-342 and `RealmEnv.reset` 140-142 (`settle_steps(seconds, hz)` of hold +
    physics substeps).
  - Camera post-processing: `TaskEnv.images` 206-227 calls `image_post.post_process`; `RealmEnv._render`
    303-330 inlines it: lines 311-312 are `image_post.to_uint8`, 314-318 the fisheye `outside` / photometry
    (in-place `images[:, outside] = 0` vs `np.where`, same values), 320 `augment_frames`. Value-equal on host
    with `gain=None`: **merge candidate** (a DROID-side edit, `environments/env.py`).
  - Depth / segmentation extraction: shared 213-219 (cropped, fisheye-masked) vs DROID 321-325 (neither).
  - Camera stream delivery and phases: shared 224-225 / 325-326 (every stream, clock `self.t`) vs DROID
    326-328 / 151-154 (wrist only, clock `step_count - opened`); both `camera_stream.phase(run_id, key)`.
  - Substep loop: `TaskEnv._advance` 274-294 vs `RealmEnv._physics_steps` 250-265 (write, step, update).
  - Close: both clear `SimulationContext` (`TaskEnv.close` 344-355, `close_scene` 605-630).
- One env class would take: a robot adapter (control law per substep, action width and mapping, gripper slew
  set, warm-up), the reset hook list (perturber, pour, belt), the observation builder, and the scoring adapter
  (layer 8). This is stage-2 row "one env class".

**Since d2 commits 1-3 (branch P6s2d2, 2026-11-20; not yet the one env class).**
- Robot contracts (A37.1): `robots/manipulator.Manipulator` is what an env needs from the robot it drives (warm-up
  steps, the per-substep control hook, `close`; shared defaults), `SharedSuiteRobot` the shared-suite planning
  members on top of it (G1 / YAM / Unitree). DROID's Franka is `robots/droid_franka.DroidFranka`, a `Manipulator`
  built from the scene handles, holding the code moved verbatim from `RealmEnv`: action map, parked rows, the
  substep control (EE re-solve, `DroidController.apply`, Newton gripper slew), warm-up commands, the EE read, close.
  It is not in `manipulators.ROBOTS` (d4). `RealmEnv` keeps the `control` timer around `robot.substep_control(i)`.
- One substep loop: `sim/step_rules.run_substeps` (provider `before()`, robot `control(i)`, write, step with the
  plan's render flag, update by the plan's dt), called by `Env._physics`. No substep renders (d2b) and both robots
  time `control` / `physics` per substep; DROID updates by `get_physics_dt()`, the shared robots by `1/physics_hz`.
- Whether targets are slewed per substep is one preset field, `slews_targets` (SimPreset and the shared Backend).
- One `sim/scene_handles.SceneHandles` for both providers: common fields (scene, sim, robot, cameras, origins, arm ids,
  decimation, dt, device, num_envs), then DROID's and the shared engine's own.
- One scorer class (d2 commit 4, A37.5): `environments/ladder.WaveScorer`, a wave's rows in groups of one task, one
  `Scorer` per group fed by the robot's input adapter; factories `scoring.droid_scorer` (groups by task type and
  target, references captured per row) and `bimanual.rubric.shared_scorer` (one group, the reset snapshot as read).
  `DroidScorer`, `DroidWaveScorer` and `Rubric` are gone. What the shared env reads for its scorer (the spec's roles,
  articulated object, boxes and extra objects, read lazily) is `environments/shared_reader.py`.
- One env module (d2 commit 5, first part): `TaskEnv` moved verbatim into `environments/env.py` beside `RealmEnv`;
  `sim/bimanual/env.py` is deleted. Teardown is DROID's for both (A37.9): `scene_builder.close_scene(sim)`,
  `sim.stop()` (no GUI) before `clear_instance`.
- One env class (d2 commit 5): `environments/env.Env` is the one reset / warm-up / step / read / capture / park /
  close skeleton (one settle loop, one substep call, one capture, one divergence judge, one robot park write, one
  teardown) over the scene handles, the robot it drives (`Manipulator`: `DroidFranka`; the shared robots'
  `robots/joint_drive.JointDrive`, the action delay, joint layout and Newton slew moved from `TaskEnv`) and a reader
  per engine: `DroidReader` (the plan's initial state, the packed read of every link, objects and four contact
  sensors, frames at the capture, `Observation`, rebind) and `SharedReader` (defaults and the perturber at reset, the
  hand-link read, frames at the observation, the expert's attribute surface). `droid_env` / `shared_env` build them.
  `RealmEnv` and `TaskEnv` are gone; the step returns `wave.StepResult` on both (stages from
  `WaveScorer.flags`, success = progress 1.0). `SharedSuiteRobot` no longer derives `Manipulator`.
- One order for both robots (d2b, A47.1; d2's `env.EnvOrder` is gone, no field left): an env the step's read finds
  faulted or diverged is parked in that step and its poses forwarded (`sim.forward`); a rendered step captures after
  the read and the park (no substep renders; render on demand unchanged, `tests/test_render_count.py`); the reset
  reads and judges the settled state before its frame; frames are taken at each capture inside its `render` time,
  the cameras' clock advanced by the control dt; the reset's capture is `RESET_PASSES` deep; timers are the union:
  `control` / `physics` per substep, `score` / `render` / `observe` per step (shared: `physics_render` is gone).

  A parked env's objects go back to their last good state at rest on both robots (DROID's park): root poses and an
  articulated object's joint positions (the shared read packs them, one field per articulated object), with zero
  velocities. DROID's score (host-only) follows the read instead of the capture: no simulator call moves.
- Bridges d2 did not remove: `SharedReader` still reads the shared wave dict (`plan`, `shared_plan`; twins through
  `twin_transfer.shared_view`) ; the reset-time `Perturber` is gone (c2, stacked before d2 on `stage2-all`: `SharedReader.initial_state` is c2's
  one application point before the settle). The wave dict goes when the shared reader reads `EnvSpec`s.

### 3. Scene build

| DROID | Shared |
|---|---|
| `sim/scene_builder.py` (`build_scene` 260-286, `build_scene_cfg` 217-240, `_stage_entities` 124-151, `_object_entities` 154-176, `_camera_entities` 179-197, `_edit_cloned_stage` 289-309, `_reset_physics` 312-322, `_populate_scene` 379-414), `sim/scene_plan.py`, `sim/layout.py`, `sim/presets.py`, `sim/launcher.py` | `sim/shared_scene.py` (`wave_setup` 179-245, `SceneBuilder.build` 278-337, `_build_scene_cfg` 381-537, `_articulated_cfg` 548-586, `_add_background` 588-613, `_apply_look` 615-645, `configure_foam_balls` 652-665, `configure_collision_sensors` 668-683), `decisions.py`, `backend.py`, `launcher.py`, `config.py`, `rooms.py`, `twins.py` |

- DROID only: `SceneLayout` with heterogeneous waves and Newton slots (`realm_scene_class` 94-121,
  `_clone_cfg` 200-214); catalogue spawns; mounting desk (`droid_support`); dome light and ambient term;
  per-env cameras placed from the plan (`place_external_cameras` 514-525); `snapshot_built_state` /
  `restore_built_state` 565-602.
- Shared only: table / ground / conveyor cuboids authored in code (`_build_scene_cfg` 390-443); studio lights,
  V-BG rooms and HDRI (`_add_background`); robot cfg rewritten for Newton at spawn (`backend.robot_cfg`
  159-188, gravity compensation, collision collections, pad friction); `BIMAN_LOOK=real` shading; PBD fluid on
  CPU (`decisions.simulation_device`); foam balls; twin scenery through DROID's `object_cfg`
  (`twins.configure_scenery` 78-95, which calls back into `SceneBuilder._add_background`).
- Same logic twice:
  - Newton reset bracket: `scene.py:328-334` and `scene_builder._reset_physics` 312-322:
    `newton_setup.before_reset(pad links)`, `sim.reset()`, `after_reset(tuning)`. DROID also applies the
    ambient light and `scene.update(0.0)`. Same simulator calls in the same order, but not provable on the host.
  - Spawn wrapper: `scene.object_spawn_cfg` 253-262 and `sim/objects.collider_rules_spawner` 164-169 both wrap
    `spawn_normalize.finish_spawn`; the shared one adds `variants`, `lock_zero_range`, `limit_solref`,
    `log_prefix`. Already one implementation underneath.
  - Physics config: `backend.physics_cfg` 92-104 delegates to `presets.newton_mjwarp_cfg` / `physx_cfg` like
    `presets.build_physics_cfg` 244-271, with different capacities and substeps.
  - Launch: one since d4a, `sim/launcher.launch` / `start` (probe, renderer preparation,
    `install_newton_patches`, `seed_from_args`); `sim/bimanual/launcher.py` is deleted. The seeds still differ as
    per-entry data (shared entries 0, DROID's `DEFAULT_SEED`) until the maintainer's decision A of A38.
  - Room prims and segmentation labels: both call `backgrounds.drop_room_prims` and `cameras.label_prims`
    (`scene.py:314-317, 647-649`; `scene_builder.py:292-299`), with different label maps.
- One builder would take: an entity list per robot (support, table, ground), the object source (catalogue
  `ObjectSpec` vs registry dict), the background policy, the camera source (plan `CameraSpec` vs robot
  `camera_cfgs`), the Newton tuning (`droid_tuning` / `shared_tuning`) and pad links, and the contact layout
  (layer 9). Stage-2 row "one env class ... one scene builder".

**Since P6s2d1 (2026-11-18), one builder.** `realm.sim.scene_builder.build(provider)` runs the build of both engines:
simulation context and its failure guard, `SceneParts` in `SLOTS` order (stage, robot, support, objects, cameras,
sensors: DROID's order) into one scene cfg (Isaac Lab's defaults stated), clone, the two common stage edits (room
prims, then segmentation labels), the provider's own edits, one reset bracket (the preset's `reset_hooks`: Newton's
`before_reset` / `after_reset`, None on PhysX; the provider's ambient light or None; `scene.update(0.0)`), the
provider's handles. Providers give data and their own steps and are never tested for by the builder: `DroidScene`
(scene layout, Newton slots, mounting desk, plan cameras, `SceneHandles`) and `SharedScene` (torso-frame registry and
twin objects, the robot's table, robot cameras, per-link contacts, `TaskEnv`'s handles; still in
`sim/shared_scene.py` until d2). What stays per env class is d2: the two handle types and what each env reads
through them. Pinned on the host by `tests/test_scene_build_order.py`.

**Behaviour differences seen in d1 and kept out of it (A25.7), each its own Q when scheduled:**

| Difference | DROID | Shared | Own Q |
|---|---|---|---|
| Ground model | Isaac Lab ground plane (`/World/defaultGroundPlane`), colliding | a visual grid-sized cuboid, plus a per-env collider on Newton (`step_rules.ground_per_env`) | own Q |
| Ambient light | the plan's light draw scales Kit RTX's ambient term (`apply_ambient_light`) | none (`ambient` None) | own Q |
| Minimum link mass | not applied | `PhysicsEdits.min_link_mass` on articulated props | own Q |
| Teardown | `sim.stop()` unless a GUI runs, then `clear_instance` (`close_scene`) | `clear_instance` only (`TaskEnv.close`); DROID's for both since d2 (A37.9) | done |
| Robot articulation authoring | no stage edit: the asset's per-engine variant (`robot_cfg.robot_variants`) | PhysX at stage-edit time (`configure_articulation`), Newton at spawn (`backend.robot_cfg`) | own Q |

### 4. Object handling

| DROID | Shared |
|---|---|
| `sim/objects.py` (`object_cfg` 206-224), `sim/object_usd.py`, `sim/object_rules.py`, `sim/frames.py`, `sim/scene_handles.py` (`ObjectHandle` 26-46), `environments/object_snapshot.py` (`ObjectStateReader` 28-127), `scene_builder` `write_object_poses` 447-464 / `write_object_joints` 475-488 | `sim/assets.py` (`spawn_cfg` 124-192, `open_box_usd` 62-121), `scene_object.py`, `objects.py` (`ObjectPoses` 32-205), `twins.py` (`object_cfg` 21-75, `prim_pose` 98-106), `env._write_defaults` 243-269, `physics.min_link_mass` 120-134 |

- DROID only: catalogue entries with measured origin offsets; AABB from the planned extent rotated by the live
  quaternion (`object_snapshot.py:72-104`), cached on quaternion bits; per-env object variants and Newton
  slots.
- Shared only: registry assets and primitive stand-ins, generated open-box / flanged USDs; AABB from the
  asset's real geometry points (`ObjectPoses.local_points` 129-170, `object_aabb` 172-205); torso frame
  (`torso_to_env` 27-29, `to_torso`, `set_object_pose_torso` 84-117); articulated-prop box-centre offsets;
  minimum link mass.
- Same logic twice:
  - Registry key: `sim/assets._key` 34-40 and `environments/task_specs.asset_key` 48-53, same
    body. **Merge candidate.**
  - View body to prim origin: `twins.prim_pose` 98-106 (batched, wxyz) and `frames.articulation_prim_pose`
    39-48 (scalar, xyzw). SciPy's batched `apply` can differ by one ULP from the scalar one
    (`object_snapshot.py:93` says so): **merge changes results**.
  - Object root writes at reset: `env._write_defaults` 250-261 (`decisions.initial_root_poses` + `spawn_lifts`
    for twins) and `write_object_poses` 447-464 (`scene_plan.target_root_poses` 111-119 + `spawn_lifts`).
    `spawn_lifts` (`scene_plan.py:97-108`) is already one function.
- One implementation would take: the object record type (`ObjectSpec` vs registry dict), the frame (env AABB
  centre xyzw vs torso xy + height, wxyz), and the AABB source (planned extent vs geometry points). The AABB
  source decides placement scores: stage 2.

### 5. Plan format

| DROID | Shared |
|---|---|
| `environments/spec.py` (`ObjectSpec` 41-137, `EnvSpec` 209-296, `ScenePlan` 298-340), `realm_logging.droid_plan_line` 187 | dict from `environments/shared_planner.py:179-182` and `environments/twin_transfer.py:186-191`; typed view `environments/shared_plan.py` (`SharedObject` 53-72, `TaskSpec` 75-92, `EpisodePlan` 95-113, `SharedPlan` 116-145); `realm_logging.bimanual_plan_line` 194 |

- DROID only: one fully resolved `EnvSpec` per env (objects, cameras, lights, robot, notes), perturbations baked
  into it; env-frame AABB centre, xyzw.
- Shared only: one task spec per wave plus per-episode deltas (`poses`, `camera`, `light`, `room`, `image_aug`,
  `physics`), a V-SC `pool`, `configuration` knobs, `robot_provenance`, `robot_start`, `placeholders`; torso
  frame. A twin plan embeds DROID `ObjectSpec` fields (`asset.source = droid_twin`) and the whole DROID
  `ScenePlan` as `droid_source`.
- Same logic twice: only the line wrapper (`plan_line` 181 is already shared).
- One format would take nothing as a parameter: it is a new schema. Plan hashes and goldens of one engine change.
  Stage-2 row "one plan format and planner".

**Since P6s2c1 (2026-11-18), the twins have one format.** A shared robot's twin plan is the DROID `ScenePlan`
with `EnvSpec.transfer`, a typed `RobotTransfer` (robot, translation, plan knobs, start vector, controller
provenance); DROID leaves it `None`. `spec.env_spec_dict` is the one serialiser and omits only the fields listed in
`OMITTED_WHEN_NONE` when unset, so DROID's plan hashes did not change. The twin dict and `droid_source` are gone as
a format: `twin_transfer.shared_view` reads the shared engine's wave dict from the `ScenePlan` (never journalled;
the journal records the `ScenePlan`), and refuses a plan saved before c1. Host evidence:
`tests/test_twin_plan_format.py` against the frozen planner it replaced (`tests/frozen_twin_plan.py`). BIMANUAL plans
keep the shared dict (P6s2c2: their container moves with d2).

### 6. Planner

| DROID | Shared |
|---|---|
| `environments/planner.py` (`build_plan` 369-427, `build_env_spec` 264-307, `gate_perturbation` 339-345, `PlanRequest` 348-366), `environments/layout_rules.py` / `legalize.py`, `perturbations/registry.py` | `environments/shared_planner.py` (`build_plan` 122-183, `pool_specs` 53-87, `_free_spot` 90-115, `_place_moved` 186-203), `tasks.py` (`load_spec` 21-33, `prepare_spec` 98-120), `capabilities.py` (`check_task` 15-32), `twins.py` (`build_plan` 108-191), `coverage.py` |

- DROID only: task / stage / camera YAML, catalogue, ordered layout legality (`LAYOUT_RULES`), placement retries
  (`PLACEMENT_TRIES`), robot occupancy, view rig, pose workspace.
- Shared only: `BimanualKnobs` plan knobs (`prepare_spec`), refusal by capability, hand-position footprints,
  V-SC fixed pools, twin transfer (wraps the DROID planner twice: an unperturbed copy on a private rng copy,
  then the perturbed one, `twins.py:120-138`), placeholders.
- Same logic twice:
  - Per-rollout stream: `task_stream(rng, key)` once per env (`planner.py:406`) / per episode
    (`bimanual/planner.py:144`); the shared engine draws one more stream first for STRUCTURAL kinds (134).
  - The 17 perturbation names, three times: `bimanual/planner.py:18-19` `KINDS`, `eval.py:68-86`
    `SUPPORTED_PERTURBATIONS` (public `--perturbation_id` order), `perturbations/registry.py` keys. `KINDS`
    order only sets `coverage.cells` iteration order. **Merge candidate** (`KINDS` from
    `SUPPORTED_PERTURBATIONS` changes the coverage listing order only; keep the order to stay value-equal).
  - Pool sizes: V-SC (`shared_planner.pool_specs`) and VSB-NOBJ both size a draw with
    `realm.assets.wrappers.pool_extent` (the row's native extent shrunk uniformly to `POOL_MAX_DIM` /
    `GRASPABLE_MAX_DIM`); merged with the one-list registry (2026-11-21).
- One planner would take: the task source (DROID task YAML vs shared task spec), the per-kind draw functions
  (layer 7), the layout legality pipeline vs footprint discs, and the output format (layer 5). Stage 2.

**Twins since P6s2c1:** one planner, the DROID planner plus a robot transfer (`twin_transfer.build_plan`: the
robot's occupancy, VB-POSE workspace and V-VIEW rig as planner data). RNG order did not change: the twin path already
drew only through the DROID planner.

### 7. Perturbations

| DROID | Shared |
|---|---|
| plan time: `environments/perturbations/*.py` (one fn per kind, `PERTURBATION_FNS`); run time: `env._render` aug (`env.py:320`), `scene_builder.apply_physics_overrides` 501-511, `place_external_cameras` 514-525, lights from `LightSpec` | plan time: `environments/bimanual/perturbations.change_task` 37-104 (STRUCTURAL), per-episode draws in `bimanual/planner.py:150-175`, `semantic.variants` 23-56; run time: `sim/bimanual/perturb.py` `Perturber` 25-132, `physics.PhysicsEdits.capture` / `apply_plan` 73-85, `env.images` augs 209-210 |

- DROID only: perturbations resolved into the `EnvSpec` before the build; drawer SB-NOUN by location; V-VIEW
  drawn from a pool of DROID extrinsics; layout re-legalised after every perturbation.
- Shared only: pose / camera / light changes applied at reset after the settle, with a second settle
  (`env.reset` 310-319); V-LIGHT tilt and azimuth draws (`planner.py:174-175`) and key-light rotation
  (`perturb._light` 114-132); twin V-VIEW relocates the head rig to the DROID camera pose
  (`perturb._twin_view` 91-112, `relocate_camera_rig` 17-22, numpy).
- Already one implementation: `draw_image_aug` (V-AUG), `draw_physics_factors` (`b_hobj.py:12-15`),
  `draw_light` (`v_light.py:24-29`), `draw_scale_factors` (`vb_mobj.py:19-25`), `registry_pool` /
  `catalog_pool`, `require_pool`, `augment_frames`, `hidden_physics.capture` / `apply`.
- Same logic twice:
  - V-BG room draw: `bimanual/planner.py:168` and `perturbations/v_bg.py:9`, the same expression
    `ROOMS[int(rng.integers(len(ROOMS)))]`. **Merge candidate.**
  - B-HOBJ application: `scene_builder.apply_physics_overrides` 501-511 (per entity, `joint_ids` for an
    articulated object) and `PhysicsEdits.apply_plan` 80-85 (main object only, every env, no `joint_ids`, so an
    articulated main's joint scales are not applied). **Merge changes results.**
  - Camera placement: `place_external_cameras` 514-525 and `Perturber._twin_view` 91-112 both end in
    `set_world_poses(..., convention="opengl")`.
  - VB-MOBJ / VSB-NOBJ / SB-NOUN / SB-VRB: `change_task` 37-104 vs `vb_mobj.py:28-49`, `vsb_nobj.py:13-39`,
    `sb_noun.py:14-43`, `sb_vrb.py:20-51`. Same intent, different candidate pools (registry vs catalogue),
    filters (`object_label != old_noun` vs noun ambiguity / stands-on), clipping and prompt rewriting. **Merge
    changes results.**
  - S-*: `semantic.variants` (generated text, cached `prompt_variants` first) vs `perturbations/semantic.py`
    (cached lists, S-LANG synonyms with extra draws). **Merge changes results.**
- One implementation per kind would take: the object record type and frame (layers 4-5), the candidate pool
  source, and when it is applied (plan vs reset). Stage 2.

**Since P6s2c2 (2026-11-19), one application point.** The shared engine writes everything a wave's plan says at one
point of its reset, before the one settle, as DROID's `apply_initial_state`: every object at its planned root pose
(`TaskEnv._write_defaults`; a moved object at its episode's pose, `step_rules.placed_root_pose`, the spawn's frame
chain), the robot at its start, B-HOBJ (`PhysicsEdits.apply_plan`, an articulated main object's task joint only,
DROID's `joint_ids`), the V-VIEW head rig (`sim/head_rig.py`, the twin's absolute pose and the BIMANUAL
jitter through one `relocate_camera_rig`), then the settle. No second settle, no render / `scene.update(0.0)` pass
after the settle. V-LIGHT is authored with the build from one source, the wave's episode (`step_rules.wave_light`:
studio light intensity and colour, the BIMANUAL key-light turn, OVRTX's ambient term). On a preset with
`light_in_place` (`realm/sim/presets.py`: Newton + OVRTX only) a reused scene takes a later V-LIGHT wave's draw in
place (`SharedReader.relight`, DROID `DroidReader.relight`, `realm/sim/relight.py`): the values a fresh build would
author are written into OVRTX's own stage with every RenderProduct's ambient term (and the USD stage), then the
renderer's history restarts; no other light change is taken in place. On PhysX + Kit RTX (`light_in_place` False:
in-place frames were 2-5 grey levels brighter than a fresh build's on 5-14% of pixels) every V-LIGHT wave builds
its scene fresh (`layout.reusable`, `lights.light_rebinds`). The BIMANUAL planner records moved objects as resting poses in
the torso frame, the fields task objects are given in (`xy_torso`, `centre_z_above_table`,
`orientation_torso_xyzw`): VB-POSE at the object's own height, V-SC on the table or parked on the floor; same draws,
same RNG order (`tests/test_shared_application_point.py` against the frozen planner). `Perturber` is gone. BIMANUAL
plans keep the shared wave dict as their container: the move to `ScenePlan` / `EnvSpec` is d2's, with the engine
reading `EnvSpec`s (an open decision, Q_c2).

**Bridges and the step that deletes each (A22.1).**

| Bridge | Deleted by |
|---|---|
| `Perturber`'s twin branches (`perturb.py:57`, `:62`) | c2 (done: the module is gone) |
| `droid_twin.light`, the twin's second copy of its light | c2 (done: `wave_light`) |
| `twin_transfer.shared_view` (the twin `ScenePlan` read as a wave dict) | d2 (the engine reads `EnvSpec`) |
| the wave dict (`shared_plan.SharedPlan`, `bimanual/planner.build_plan`'s output) | d2 |
| d1's providers' handle building and the two `SceneHandles` types | d2 (one env class) |

**The listed remainder (c3, not scheduled; A18.4).** After c1 (twins) and c2 (BIMANUAL format and application
point, after c1's tier 2), 13 of the 17 kinds still have two draw functions, one per suite:

| Kind | DROID suite (twins) | BIMANUAL suite |
|---|---|---|
| V-VIEW | a pool of DROID extrinsics, filtered by the view rule (`perturbations/v_view.py`) | a jitter of the head rig: translation and two angles (`bimanual/planner.py`) |
| V-LIGHT | `draw_light`: scale and colour | `draw_light` plus a key-light tilt and azimuth (two more draws) |
| VB-POSE | layout legality inside the robot's workspace (`layout_rules`, `legalize`) | footprint discs around the hands in the torso frame (`_free_spot`) |
| V-SC | catalogue swaps legalised like any layout | fixed registry pools per distractor slot (`pool_specs`), spare models parked off the table |
| VB-MOBJ, VSB-NOBJ, SB-NOUN, SB-VRB | one function each (`vb_mobj`, `vsb_nobj`, `sb_noun`, `sb_vrb`): catalogue candidates, noun ambiguity and stands-on filters | `change_task`: registry candidates, `object_label != old_noun`, its own clipping and prompt rewrite |
| S-PROP, S-LANG, S-MO, S-AFF, S-INT | `perturbations/semantic.py`: cached lists, S-LANG synonyms with extra draws | `semantic.variants`: generated text, cached `prompt_variants` first |

Already one draw function: Default, V-AUG (`draw_image_aug`), B-HOBJ (`draw_physics_factors`), V-BG (`draw_room`).
Why the 13 stay two: BIMANUAL tasks place registry assets (the measured shared registry, not the DROID catalogue)
by footprint planning around the robot's hands, which the DROID layout rules (catalogue extents, support legality,
`LAYOUT_RULES`) do not cover; and one draw function per kind changes the RNG order of every BIMANUAL plan of that
kind. Each kind is its own Q when it is scheduled.

### 8. Scoring ladder

| DROID | Shared |
|---|---|
| `environments/scoring.py` (`Snapshot`, `DroidInputs`, `droid_scorer`), ladders from `config/tasks/task_progressions.yaml` (`env_logic.task_progressions`); per-env reads `env_logic.DroidWaveLogic` (the 1.x `TaskProgression` / `EnvView` facades removed in d2's commit 6) | `environments/shared_scoring.py` (`LinkContactInputs`, `SharedSnapshot`, `shared_scorer`), `environments/shared_reader.py` (`wave_facts`, `lazy_extras`), `SharedReader.score_snapshot` |

Since d2 commit 4 both columns score with one `ladder.WaveScorer` (the paths before it were `DroidScorer`,
`DroidWaveScorer` and `Rubric`; the rows below describe the engines' input differences, which remain).

- Already one: `StageLadder` (`scoring.py:28-67`) and `predicates.py`.
- DROID only: PUSH with lift poisoning, MOVE_JOINT_* (FULL uses LARGE on purpose), POUR (always False), grasp
  needs gripper closure (`_grasping` 198-200), per-(task type, target) groups, cumulative reward latched by
  `LatchedProgress` (since P6s2b (i): completed / K, `StageProgress`), hold 1 everywhere.
- Shared only: GRASP_BOTH, LIFT_POUR, MOVE_CLOSE_XY, UPRIGHT, ON_TARGET, PYRAMID, PLACE_ALL (+ placed fraction),
  CAPPED, HUNG, POURED_PROXY; `place_check` modes; holds (final stage 15 steps at 30 Hz, scaled to the robot's
  rate, 161-167); lift requires grasp; lazy extra poses / boxes; rubric trace.
- Same logic twice (same predicate, different snapshot): REACH (`rubric.py:373-377` / `scoring.py:209-211`),
  LIFT_SLIGHT/LARGE (390-391 / 214-217), ROTATED (393-395 / 220-221), MOVE_CLOSE (397-402 / 233-236),
  PLACE_INTO/ONTO (415-439 / 244-251), joint stages (444-445 / 260-263), TOUCH_AND_MOVE_JOINT (447-449 /
  254-257), TOGGLED_ON (451-455 / 292), GRASP (379-380 + 312-321 / 198-200), TOUCH (387-388 + 323-329 /
  194-195).
- The inputs differ: env frame xyzw with AABB from the planned extent and filtered force magnitudes (DROID) vs
  world frame wxyz with geometry AABB and per-link contact columns (shared); contact eps 1e-3 vs 0.05 (one
  `CONTACT_FORCE_EPS` = 0.05 N for both since the scoring package, Simulation-Truth S8); openness over joint limits vs the registry's closed/open;
  TOGGLED_ON on a fraction vs a degree threshold.
- One ladder would take: a per-robot grasp-input adapter (closure + finger force vs per-finger link contacts), a
  snapshot adapter fixing frame and quaternion order, the hold table, `lift_requires_grasp`, and one task-ladder
  YAML. Stage-2 row "one scoring ladder"; equal results need the adapters to reproduce today's inputs exactly.

### 9. Contact reading

| DROID | Shared |
|---|---|
| `sim/contacts.py` (`contact_sensor_cfgs` 22-44: finger links and all robot links filtered to main / target, robot self), `environments/env.py` `_build_self_mask` 332-346, `_contact_tensors` 348-384, `scene_builder._robot_adjacent_pairs` 244-257 | `scene.py:491-537` (per hand link filtered to every contact object, `contact_main`), `configure_collision_sensors` 668-683 (one sensor per arm body), `_newton_contact_order` 364-374; `contacts.py` (`arm_topology` 11-38, `self_mask` 41-44, `partner_order` 71-99); `contact_sensors.py` (`PartnerOrder` 16-33, `ContactForces` 36-46, `CollisionMonitor` 49-75) |

- Already one: `contacts.self_mask` (DROID imports it).
- DROID only: one packed device-to-host copy of five per-env scalars; root body excluded from the residual;
  refuses a Newton counterpart order that differs from the configured names (`env.py:336-339`).
- Shared only: Newton partner reorder (`partner_order`, `PartnerOrder`); per-link contact columns for grasp
  scoring; `contact_main` for placement / HUNG.
- Same logic twice:
  - Robot adjacency: `_robot_adjacent_pairs` (stage prim names of the cloned robot) vs `arm_topology` edges (paths
    relative to the robot USD's default prim). Both walk `UsdPhysics.Joint` body0 / body1.
  - Environment contact: DROID residual `|net| - sum |filtered|` over main, target and self, then `amax`
    (`env.py:362-376`); shared max over obstacle columns, plus on Newton `|total - sum vectors|`
    (`contact_sensors.py:61-73`). Different formulas: **merge changes results.**
- One reader would take: the sensor layout (which bodies, which filters), the partner order, and the residual
  rule per engine.

### 10. Policy clients

| DROID | Shared |
|---|---|
| `inference/client.py` (`_DebugAdapter` 22-34, `_OpenPIAdapter` 37-60, `_DreamZeroAdapter` 63-83, `InferenceClient` 94-138, `PolicyChunks` 141-155), `dreamzero.py`, `utils.extract_from_obs`, `rollout.inference_request` 90-98 | `inference/policy.py` (`POLICIES`, `make_policy`), `inference/bimanual/` `client.py` (`OpenPIG1Client`), `openpi_g1.py`, `yam_client.py`, `lbm_client.py`, `airoa0_client.py`, `unifolm_client.py`, `unitree_ik.py`, `serve_batched.py`; `inference/openpi_yam.py`, `yamlab.py` |

- Already one: `chunks.ChunkClient` queues and fan-out, `hold_chunk`, `close_connection`, `ObservationBatcher`;
  `serve_batched` serves both engines.
- DROID only: one adapter object per env wrapped by `InferenceClient`; a 1-D answer is one action
  (`single_action`); debug holds the observed pose; DreamZero sessions.
- Shared only: per-family registry with refusals; JPEG round trip; EE-pose policies solved to joints (AIRoA-0
  DLS IK, UnifoLM casadi IK with moving filter); ready-pose move.
- Same logic twice:
  - `openpi_g1.policy_state` 26-33 and `openpi_yam.policy_state` 23-29: `[left arm, 1 - clip(closure), right
    arm, ...]` in float32, parameter `ARM_DOF`; only the error type differs (assert vs `ValueError`).
    **Merge candidate.**
  - Gripper-column clip: `openpi_g1.policy_actions_to_realm` 51-59, `openpi_yam.policy_actions_to_realm` 40-45
    and `LBMClient.chunk` 62-67 (`[:horizon, :action_dim]`, clip `GRIPPER_IDX`). Value-equal on valid input;
    the width checks differ (slice vs exact 14 vs assert). **Merge candidate.**
  - `UnifoLMClient.steps_to_query` 92-95 is `ChunkClient.steps_to_query` (`chunks.py:73-76`) verbatim;
    `UnifoLMClient` is not a `ChunkClient`. **Merge candidate.**
  - Debug hold: `_DebugAdapter` (1024 rows of the observed pose, trimmed to `--horizon` by `keep_rows`) vs
    `HoldPolicy` (`chunks.py:135-147`, `horizon` rows of the start pose); both `hold_chunk`, different rows.
  - Batched path: `InferenceClient.infer_batch` 123-134 and `ChunkClient.refill` both check the batch size.
- One client would take: the wire codec per model (`request(i, obs, prompt)`, `chunk(result)`), the state
  layout (arm DOF, gripper columns), image keys and resize, and the transport. That is `ChunkClient` already;
  DROID's adapters are the remaining odd shape.

## Per-module verdicts

| Module (lines) | Verdict | Note |
|---|---|---|
| `sim/bimanual/__init__.py` (1) | moves as is | removed with the folder |
| `sim/assets.py` (192) | merge candidate | `_key` 34-40 = `task_specs.asset_key`; registry spawn cfgs have no DROID twin |
| `sim/shared_backend.py` (356) | merge changes results | `Backend` overlaps `SimPreset`; folding them changes `journal()` / resume identity; DROID imports `resolve`, `newton_visual_only` |
| `sim/scene_constants.py` (48) | moves as is | `STUDIO_*` and `render_preset` are used by DROID (`backgrounds.py`, `render_cfg.py`); `render_preset` now in `render_cfg.py`, the reset settle in `step_rules.py` |
| `sim/link_contacts.py` (75) | merge changes results | env-contact residual differs from `RealmEnv._contact_tensors` |
| `sim/contact_topology.py` (99) | moves as is | already both engines' (`self_mask`); adjacency vs `_robot_adjacent_pairs` is stage 2 |
| `sim/step_rules.py` (103) | moves as is | host step / reset rules; `slew_rate` vs DROID's gripper rate differs by rounding |
| `sim/bimanual/env.py` (437) | merge changes results | deleted in d2: one env class (`environments/env.Env`, `SharedReader`) |
| `sim/fluid.py` (123) | moves as is | PhysX PBD pour, shared engine only |
| `sim/bimanual/launcher.py` (108) | merge changes results | deleted in d4a: one runtime launch (`sim/launcher.py`); the seeds stay per-entry data |
| `sim/object_poses.py` (205) | merge changes results | geometry AABB vs planned-extent AABB |
| `sim/bimanual/perturb.py` (132) | merge changes results | deleted in P6s2c2: one application point (`head_rig.py` keeps V-VIEW's rig) |
| `sim/shared_physics.py` (157) | merge changes results | B-HOBJ main only; task joint ids since P6s2c2 |
| `sim/rooms.py` (91) | moves as is | already used by DROID (`backgrounds`, `layout`, `background_plan`) |
| `sim/shared_scene.py` (683) | merge changes results | stage-2 "one scene builder" |
| `sim/scene_object.py` (76) | moves as is | tooling and tests read it dict-style (`__getitem__` 62-67) |
| `sim/solids.py` (52) | moves as is | foam-ball pour |
| `sim/shared_twins.py` (106) | merge changes results | `prim_pose` batched vs scalar `articulation_prim_pose` (ULP) |
| `environments/bimanual/__init__.py` (1) | moves as is | removed with the folder |
| `environments/capabilities.py` (32) | moves as is | `UnsupportedCell` already used by DROID `v_view.py` |
| `environments/plan_coverage.py` (41) | moves as is | host coverage of the shared planner |
| `environments/perturbations/structural.py` (104) | merge changes results | structural kinds differ from DROID's in pools, filters, prompts |
| `environments/shared_planner.py` (203) | merge candidate | V-BG draw (168) = `v_bg.py:9`; `KINDS` = the 17 names (order kept); the planner itself is stage 2 |
| `environments/shared_scoring.py` (556) | merge changes results | stage-2 "one scoring ladder" |
| `environments/perturbations/semantic_variants.py` (56) | merge changes results | generated S-* text vs cached lists |
| `environments/task_specs.py` (120) | merge candidate | `asset_key` 48-53 = `assets._key` |
| `environments/twin_transfer.py` (191) | moves as is | the twin adapter over the DROID planner |
| `inference/bimanual/__init__.py` (1) | moves as is | removed with the folder |
| `inference/airoa0_client.py` (247) | moves as is | YAM + YUBI only |
| `inference/openpi_g1_client.py` (37) | moves as is | `OpenPIG1Client`; name collides with `inference/client.py` |
| `inference/lbm_client.py` (67) | merge candidate | `chunk` 62-67 = gripper clip of `policy_actions_to_realm` + horizon |
| `inference/openpi_g1.py` (59) | merge candidate | `policy_state` / `policy_actions_to_realm` = `openpi_yam`'s with `ARM_DOF` |
| `inference/serve_batched.py` (83) | moves as is | serves both engines |
| `inference/unifolm_client.py` (162) | merge candidate | `steps_to_query` 92-95 = `ChunkClient.steps_to_query` |
| `inference/unitree_ik.py` (125) | moves as is | casadi IK |
| `inference/yam_client.py` (38) | moves as is | YAM codecs already in `inference/openpi_yam.py`, `yamlab.py` |

Counts: 19 **moves as is**, 6 **merge candidate**, 12 **merge changes results** (37 modules).

Merge candidates outside the three folders, for the same stage-1 pass: `bimanual_eval._collision_flags`
220-222 and `SharedWave.object_poses` 239-243 (verbatim `TaskEnv` methods); `RealmEnv._render` 311-320
(`image_post.to_uint8` / `post_process`).

Name collisions stage 1 must resolve when it flattens: `sim/objects.py`, `sim/contacts.py`, `sim/launcher.py`,
`environments/planner.py`, `environments/perturbations/` (package) and `perturbations/semantic.py`,
`inference/client.py`, and the two `twins.py` (sim and environments).

## Found while surveying

- Two task-ladder files define the stage lists: `config/tasks/task_progressions.yaml` (DROID) and
  `config/tasks/bimanual/task_progressions.yaml` (shared).
- The shared engine already reuses its scene across waves by default (`shared_eval.py:186-204`); P3 makes the
  same the DROID default.
