# Architecture

REALM evaluates seeded manipulation tasks on Isaac Lab main (Isaac Sim 6.2, Newton 1.9) with two engines: DROID's, and the shared engine of
G1D and YAM. Planning is simulator-free; execution runs in the container. Both engines share artifacts, metrics, the
scoring ladder and policy conventions. This page is the source map for contributors; [Engine layout](Engine-Layout.md)
refines it module by module. The simulator, assets and task distribution differ from the paper release; see
[Benchmark parity](Benchmark-Parity.md) before comparing results.

## Reading order

| Question | Start here |
|---|---|
| Which command runs an evaluation? | `examples/02_evaluate.py` → `realm/evaluation_cli.py` |
| How does DROID execute a wave? | `realm/eval.py` → `rollout.py` → `environments/env.py` |
| How do G1/YAM/Unitree execute? | `realm/shared_eval.py` → `environments/env.py` (`shared_env`: the one `Env` with `SharedReader`) |
| What changes between tasks or perturbations? | The corresponding planner, then its configuration and scoring modules below |
| How are actions and cameras mapped? | `robots/definition.py` for DROID; `robots/manipulator.py`, `joints.py`, `cameras.py` for shared profiles |
| What is written and checked? | `realm_logging.py`, `artifacts.py`, `run_state.py`, `metrics.py`, `stats.py` |

`examples/04_vector_evaluate.py` uses the same dispatcher with different defaults; `realm/vector_eval.py` is an older
Python alias, not another engine.

## Module map

| Layer | DROID | Shared G1 / YAM / Unitree |
|---|---|---|
| Driver | `eval.py`, per-env `rollout.py` | `shared_eval.py` |
| Plan contract | `environments/spec.py` dataclasses | `environments/shared_planner.py` task/episode dictionaries |
| Planning | `environments/planner.py`, `environments/perturbations/` | `environments/shared_planner.py`, `environments/perturbations/{structural,semantic_variants}.py`, `environments/{task_specs,capabilities,twin_transfer,plan_coverage}.py` |
| Scoring | One ladder and one scorer class for both: `environments/ladder.py` (stage checks, reference, ladder walk, `WaveScorer`) over `environments/predicates.py`. DROID inputs and scorer factory: `environments/scoring.py` (`DroidInputs`, `droid_scorer`); the DROID driver reads each env's ladder and checks through `env_logic.DroidWaveLogic` (`stage_done`, `grasping`; the 1.x `EnvView` / `TaskProgression` facades are gone since d2's commit 6) | Same ladder and `WaveScorer`. Hand inputs: `environments/shared_scoring.py` (`LinkContactInputs`, `shared_scorer`); what the env reads for it: `environments/shared_reader.py` |
| Runtime | One env class for both: `environments/env.py` `Env` (reset / warm-up / step / read / capture / park / close; the engines' order differences as `EnvOrder` data), driving a `robots/manipulator.Manipulator`. DROID: `droid_env`, `DroidReader` (+ `env_logic.py`), `robots/droid_franka.py`, `sim/{scene_builder,objects,frames,layout,cameras,camera_stream,contacts,lights}.py` | `shared_env`, `SharedReader`, `robots/joint_drive.py`, `sim/{shared_backend,shared_scene,shared_physics,shared_twins,object_poses,link_contacts}.py`, `sim/{step_rules,contact_topology,assets,fluid,solids,scene_object,rooms}.py` (host decisions in `step_rules.py`), `sim/{cameras,camera_rules,camera_stream}.py` |
| Robot configuration | `robots/definitions/*.yaml`, `robots/definition.py`, `robots/robot_cfg.py` | `robots/manipulator.py`, `manipulators.py::ROBOTS`, `g1.py`, `yam.py`, `unitree_g1.py`, `grippers.py` |
| Policy adapters | `inference/client.py::ADAPTERS` | `inference/policy.py::make_policy`; `inference/{openpi_g1,openpi_g1_client,lbm_client,yam_client,airoa0_client,unifolm_client,unitree_ik}.py`; YAM wire conversions in `inference/{openpi_yam,yamlab}.py` |

Paths are relative to `realm/`. The name `bimanual` identifies the shared engine; it also runs single-arm YAM.
`policy_conventions.py` defines wire units and gripper direction for both engines; `inference/chunks.py` owns chunk
queues, query fan-out and connection ownership.

Policy-server protocols that are not REALM's live under `packages/`, outside `realm/`:

| Package | Contents | Installed |
|---|---|---|
| `packages/openpi-client` | openpi's websocket client and image tools (vendored) | pip-installed in the image |
| `packages/realm-policy-clients` | `realm_policy_clients.{airoa0,unifolm,dreamzero}`: the AIRoA-0 (HTTP + npz) and UnifoLM (HTTP + json_numpy) transports and DreamZero's session client; no REALM imports | host: editable path dependency (`uv sync`); image: on `PYTHONPATH` from the checkout (`.docker/realm-entrypoint.sh`) |
| `packages/openpi-batch-server` | `serve_batched.py`, the batched openpi server for `--batched_inference` | run by path in openpi's environment |

An adapter in `realm/inference/` maps observations to a request and the reply to canonical actions; it imports its
package module when the model type is built, never at module scope.

| Repository area | Contents |
|---|---|
| `realm/config/` | Active task, stage, robot, camera and catalogue YAML; typed runtime/performance settings |
| `realm/assets/` | Catalogue, asset fetching/mirroring, measured USD inspection and offline verification |
| `custom_assets/` | Authored props, shared asset wrappers, pinned robot assets and provenance |
| `packages/` | Policy-server clients and the batched openpi server (table above) |
| `scripts/` | Operator entry points only: container launchers (`run_apptainer.sh`, `run_docker.sh`), asset staging (`prepare_assets.sh`) and cluster submission (`clara/`, with the shared-robot campaign set in `clara/campaign/`, `karolina/`, `cluster_evals/`). They wrap `realm` or install things; no logic the benchmark needs lives here |
| `tooling/` | Developer tools, importable as `tooling.*`: diagnostics (`physics/`, `placement/`), asset authoring and USD fix-ups (`assets/`, `twins/`, `catalog/`), robot measurement and arm diagnostics (`robots/`), swappable-gripper checks (`grippers/`), policy transport stand-ins (`policies/`), the shared-robot evaluation campaign (`bimanual/`), result viewing (`realm_viewer/`), the docs generators (`docs/`) and the profile summary; `tooling/common.py` holds their shared helpers. Nothing under `realm/` imports it |
| `tests/` | Host regressions, native CPU checks and GPU drivers; `run_suite.py` selects them |
| `wiki/` | User guide, reference and development notes |
| `realm/config/tasks/_legacy_1x/` | Archived task definitions, not executable specifications |

The task-authoring tooling is 1.x legacy that cannot run on this tree ([its README](../tooling/task_authoring/README.md));
do not use it to generate active tasks.

Asset provenance records name tools at the path they had when the asset was built, and asset files are never
edited: `scripts/build_gripper_usds.py`, `scripts/fetch_unitree_g1.py`,
`scripts/hide_drawn_colliders.py` and `scripts/rename_yam_finger_joints.py` in `custom_assets/**` and
`realm/robots/yam/PROVENANCE` (and in the generated `realm/robots/definitions/droid_{specialist,yubi}.yaml`
headers, which the gripper builder reproduces verbatim) are now in `tooling/assets/`.

## Execution and ownership

```text
CLI / evaluate()
  → seeded planner → recorded plan
  → build or reset a compatible tiled scene
  → observe → refill action chunks → physics substeps → score
  → finalize report, trajectories and optional video
```

- **One generator per evaluation.** Perturbations consume it at plan time, before scene construction; repeats
  continue the stream. Never remove or reorder draws or re-sort candidates in a refactor. Plan compilation
  establishes dependencies, not physical solvability.
- **Waves.** Structural shared settings require serial waves; incompatible cells fail explicitly.
- **DROID layout legality** is one ordered, draw-free pipeline, `environments/layout_rules.py` `LAYOUT_RULES`: collider
  rest (authored) → support edge (authored) → rest poses → solids apart → light bodies apart → robot clearance. Every
  planned box's vertical bound is the delivered collider's under the planned rotation where it differs from the turned
  extent box by more than 1 mm (`environments/collider_hull.planned_z`, the measured hulls of `rest_poses.yaml`; read by
  `ObjectSpec.height` / `bottom` / `rest_bottom_at` and by `tooling/physics/reset_geometry.py`), so placement rests
  colliders, not boxes. `legalize(spec, "authored")`
  runs in `build_env_spec`, `legalize(spec, "perturbed", robot_boxes)` after each perturbation; every rule moves
  objects through `environments/legalize.move_to_nearest_free`. The order is part of every plan
  (`tests/test_layout_rules.py`).
- **Slots.** DROID builds `ScenePlan` / `EnvSpec` objects and reads each tiled slot by its env index (`env_logic.DroidWaveLogic`); the shared
  engine builds a task, an optional object pool and per-episode changes. Mutable progression state never crosses
  slots. Resume replays planning; interrupted physics and remote policy state restart.
- **Performance paths.** DROID reuses a built scene for the next wave when the plans allow it (`--fresh_scenes`
  builds every wave); the remaining `--perf` switches and `--batched_inference` are journaled opt-ins with their own
  A/B gates ([Performance](Performance.md)).

## Frames, geometry and actions

| Value | Convention |
|---|---|
| DROID `EnvSpec` object pose | Env-frame AABB centre, metres, xyzw quaternion; scene builder adds the env origin |
| Extent / bounding box | Full size per axis; scale is requested extent divided by measured native extent |
| USD prim placement | Convert AABB centre using the measured native origin offset and orientation |
| Shared task input | Torso-frame positions and explicitly named `orientation_torso_xyzw`; runtime helpers use wxyz where named |
| Camera pose | USD/OpenGL camera convention: −Z forward, +Y up |
| DROID joint action | Seven arm targets plus gripper; environment gripper is `1` open / `-1` closed |
| DROID EE action | Six robot-frame Cartesian coordinates plus gripper; explicit absolute or delta mode |
| Shared action | Arm joints and gripper opening per side, left first; optional waist last; map by joint name |

## Physics and controllers

- **Presets.** `sim/presets.py` `DEFAULT_PRESET` is the one place the default (PhysX + Kit RTX) is named; the shared
  engine's `backend.DEFAULT` derives from it, and `resolve_preset` / `resolve_shared` are the resolvers
  ([Engines](Engines.md)). Shared profiles keep their declared rates on either engine (`sim/shared_backend.py`).
- **Spawning.** Both builders finish every spawned object through `sim/spawn_normalize.py` `finish_spawn` (source
  materials, collider rules, SimReady variants and zero-range joints on the shared engine, then the spawn
  normaliser, which authors PhysX's reading explicitly where the two importers diverge). On PhysX the DROID engine
  spawns registry stand-ins as their SimReady packages with shipped colliders (`assets/shipped.py`).
- **DROID control.** Arm implicit KP/KD stay zero; `robots/droid_control.py` applies the reference joint/task
  impedance law every 120 Hz physics tick on both engines, with the reference-model Coriolis term computed on the
  simulator's device (`TorchCoriolis`, pinned against `tests/droid_dynamics_reference.py`). EE commands use
  `robots/ee_control.py` and the native DM mapper through `robots/ik_worker.py` in `/opt/realm-control-venv`.
- **Shared robots.** Robot plugins provide joint names, actuator settings, finger limits, torso transforms, cameras
  and assets; `JointLayout` owns the canonical-to-joint mapping. G1 rigs are fixed-base ([Shared engine](Shared-Robots.md)).

Colliders and mass: one implementation for both engines and both builders (`from realm.sim.colliders import ...`).

| Module | Holds | Extension point |
|---|---|---|
| `sim/colliders/geometry.py` | pure numpy/scipy mesh measurements: `concavity_depth`, `mesh_metrics`, `hull_mesh`, `solid_properties` | new metric the ladder reads |
| `sim/colliders/ladder.py` | pure decisions: `LADDER` (ordered rule rows over a `ColliderCase`), `choose_collider`, `effective_depth`; the `REALM_COLLIDER_*` / Newton depth switches, read at call time | new rung or engine exception: a `LADDER` row (bump `COLLIDER_RULES_VERSION`) |
| `sim/colliders/newton_coacd.py` | Newton's CoACD wrapper (`newton_decomposition_filter`), `merge_pieces` with CoACD injected, robot-support hulls (`support_hulls`), disk cache | piece cap / thickness rule |
| `sim/colliders/author.py` | USD side: `plan_colliders`, `auto_colliders`, `apply_collider_rules` (the spawn entry point), log lines | — |
| `sim/mass.py` | the mass rule's stage side: `body_mass_facts` -> pure `summarise_body`, `mass_shares`, `apply_mass_rule`, inertia fixes | — |
| `assets/mass_rule.py` + `config/objects/mass_classes.yaml` | the host decision (classes, densities, `decide_body`); hint phrases (overrides, nouns) in YAML | new noun: the YAML (coverage test in `tests/test_mass_rule.py`) |

Object spawn, engine configuration and Newton setup:

| Module | Holds |
|---|---|
| `sim/objects.py` | `object_cfg`: a planned DROID `ObjectSpec` -> Isaac Lab cfg, for the DROID scene builder and the shared engine's twin objects (`sim/shared_twins.py`); the pxr readers of the referenced asset |
| `sim/frames.py` | numpy plan-centre / prim-origin / view-body conversions (scene builder, `environments/object_snapshot.py`, shared twins) |
| `sim/presets.py` | preset names and the one resolver for both engines; builds `PhysicsCfg` / `SimulationCfg`; re-exports `newton_cfg` and `render_cfg` |
| `sim/newton_cfg.py` | Newton + MuJoCo-Warp fields: capacities, substeps (one count for both engines), contact refresh, detection gap, `tune_newton_contacts`, `set_newton_contact_gap` |
| `sim/render_cfg.py` | camera renderers: Kit RTX render modes, the OVRTX render-product hook and ambient term |
| `config/engine.py` | frozen `EngineSettings`: every `REALM_NEWTON_*`, `REALM_GRIPPER_*`, `REALM_MJWARP_*`, `REALM_PHYSX_*`, `REALM_OVRTX_SETTINGS`, `REALM_SHIPPED_ASSETS` knob; `NEWTON_SUBSTEPS` (4, both engines), `DEPTH_CAP` |
| `config/knobs.py` | the shared engine's `BIMAN_<FIELD>` knobs in four frozen groups (`PlanKnobs`, `RobotKnobs`, `RenderKnobs`, `DebugKnobs`; `BimanualKnobs` is all four); every plan records them as `configuration` |
| `sim/newton_setup.py` | around `sim.reset()` on Newton, for both builders: `before_reset(pad_links)`, `after_reset(tuning)` (equality rows, geom contacts, a mounted gripper's pads, contact gap); values from the pure `droid_tuning(env)` / `shared_tuning(knobs, gripper, env)` |
| `sim/newton_math.py` | NumPy references of the Newton patches (depth cap, face-axis depth, box seeds, support plane, velocity-limit targets and coverage, monitor verdict); the Warp kernels in `sim/newton_*.py` are ports tests compare against them |
| `sim/launcher.py` | the one runtime launch of both engines (d4a): `launch` for DROID and the shared robots, `start` / `done` keeping a shared process's runtime open, `active_backend`; `install_newton_patches`; prints the engine-settings record |
| `sim/articulation.py`, `sim/articulation_usd.py` | fixed-base articulation spawning shared by both engines; the USD it authors (e.g. `author_jaw_mimic`, the flange coupler) |
| `sim/step_rules.py` | the shared engine's step and reset rules on plain values: substep plan, slew rate, start rows, reset predicates, simulation device |

`EngineSettings` defaults are the benchmark values; functions take it as an argument and read the environment only
when none is passed. `sim/launcher.launch` prints its record (`engine settings: defaults`, or the non-default fields).
The bimanual object registry and stand-in shapes load in `assets/registry.py`.

## Artifacts and compatibility

Both engines write `reports/*.csv` and summaries, `plans/*.jsonl`, and per-task Parquet files under `qpos/`,
`actions/` and optional `videos/`. `realm_logging.py` owns writing, `metrics.py` defines the result schema, `stats.py`
aggregates and compares, `artifacts.py` validates complete cells, and `run_state.py` enforces resume identity and a
committed contiguous prefix. The layout is a public contract for the result viewer and downstream tools
([Results and artifacts](Logging.md)).

## Extension points

| Change | Update and verify |
|---|---|
| DROID task | A twin spec in `config/twins/realm10_twins.yaml` (+ `config/twins/source_2x/`) built by `tooling/twins/build_twins.py` into schema-2 YAML under `config/tasks/REALM_DROID10_TWIN/`, `eval.py::SUPPORTED_TASKS`, existing/new stage checks |
| Shared task | `config/tasks/<SUITE>/`, asset registry entries, executable rubric and capability checks |
| Stage | One check in `environments/ladder.py::STAGE_CHECKS` and the input groups it reads in `STAGE_INPUTS`; an input neither adapter reads yet goes into `scoring.DroidInputs` / `shared_scoring.LinkContactInputs`; host tests on both sides of each threshold (`tests/test_one_ladder.py`) |
| Perturbation | Planner implementation/registry, stable setting IDs, explicit refusals and seeded draw-order tests |
| Robot | DROID definition/settings YAML or shared plugin + `ROBOTS`; measured asset, named joints, camera and USD/control tests |
| Gripper | `config/robots/grippers/grippers.yaml` (servo and variants, per-arm flanges, camera, photometry), `tooling/assets/build_gripper_usds.py`, `robots/grippers.py`; `tests/test_grippers.py`, `test_gripper_usd.py`, `test_camera_photometry.py`, the `grippers` suite level; real-camera checks with `tooling/grippers/real/`; see [Grippers](Grippers.md) |
| Policy | Active adapter, explicit `policy_conventions.py` units, request/action regression and live-checkpoint acceptance; a removed prototype (GR00T, MolmoAct: checkpoint `71657c7`) needs a reviewed wire/action contract |
| Stage / asset | Stage YAML or registry/catalogue entry with measured extents, dependency/provenance hashes and placement tests; rerun `tooling/placement/top_profiles.py` (container floors in `config/objects/top_profiles.yaml`, what `environments/resting.py` rests objects on) |

Catalogue additions and other intentional changes to benchmark numbers need review and a statement of which plans
change (no `VERSION` bump unless the maintainer asks). Never edit asset files; fix assets in build-time code. Preserve
archived definitions; do not hand-type extents.

## Verification boundary

`uv run make check` runs Ruff and the strict host tests, including the G0 goldens (plan hashes per robot, the
collider/mass snapshot's host half, `install_newton_patches` and `finish_spawn` step order); a restructuring must
keep them green without regenerating them. Register tests in `tests/run_suite.py` and never run `pytest tests/`.
Changed simulator calls cite Isaac Lab 3.0.0 file:line and carry `VERIFY-IN-CONTAINER` until exercised; native
control, physics, rendering, contacts, trained policies and performance need their
[verification gates](Verification-Protocol.md).
