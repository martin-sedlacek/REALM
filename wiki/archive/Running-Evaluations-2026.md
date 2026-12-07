# Running evaluations: Chiral-parity reproduction details (2026)

Moved verbatim from [Running evaluations](../Running-Evaluations.md#chiral-parity-g1-policy-evals) on
2026-11-15. The live page keeps the settings, the command, the summary and the known differences.

With `--background studio --num_envs 50` (below) use `BATCH=50 MEMFRAC=0.45`; pi05 scores about 5 points
lower on studio than on `room:simple_room` (below).

LBM uses the same eval arguments with `--policy lbm --batched` against the lbm repository's server
(`serve_policy.py`). The client sends the views the server advertises, letterboxed to its `image_size`.
`room:` backgrounds run one env per wave (their dome light would light every env), so `--num_envs` has no
effect. A 12-task checkpoint then costs about 14 L40S GPU-hours (LBM, h30: 54-80 min per task).

Reproduction (2026-11-13, 48b6910, 50 episodes per task, success %):

| Task | LBM @40k | Chiral | pi05 @5k | Chiral |
|---|---|---|---|---|
| collect_eggs | 64 | 64 | 98 | 100 |
| find_green_blocks | 22 | 16 | 96 | 92 |
| put_fruit_on_plate | 50 | 44 | 100 | 100 |
| put_pens_in_box | 18 | 8 | 68 | 46 |
| store_camera | 4 | 22 | 58 | 62 |
| stack_rgy_blocks | 0 | 0 | 50 | 48 |
| put_green_block_into_bowl | 16 | 14 | 88 | 98 |
| rotate_mug | 0 | 12 | 14 | 36 |
| pick_water_bottle | 6 | 6 | 58 | 52 |
| put_apple_in_basket | 0 | 0 | 100 | 100 |
| banana_on_yellow_plate | 0 | 0 | 76 | 86 |
| battery_in_green_box | 4 | 4 | 56 | 58 |
| **Mean** | **15.3** | **15.8** | **71.8** | **73.2** |

The policies are `lbm-g1-abc-beta-sd10-abs-vlr1-b4096-3view` step 40000 (karras0.10 EMA) and
`pi05-midtrain-lr1e-4` step 5000. Mean differences (REALM_v2 minus Chiral, with standard errors): LBM -0.5 +- 1.8,
pi05 -1.3 +- 2.2. Both are within noise: about +-7 points per task and +-4 on the 12-task mean at 50 episodes.
Cells off by more than 2 standard errors:
- rotate_mug, for both policies (-12, -22), where the ROTATED test differs (below);
- LBM's store_camera (-18);
- pi05's put_pens_in_box (+22).

**Studio, a cheap stand-in for checkpoint sweeps.** `--background studio --num_envs 50` (320 x 240 cameras,
the default; 50 envs per wave, because the studio's dome and key light are spawned once) costs about 0.84 L40S
GPU-hours per 12-task checkpoint, against 14.3 for `room:simple_room`.
- It matches Chiral on average for LBM, but shifts individual checkpoints by up to about 8 points, more
  for delta-action models: enough to reorder checkpoints of different recipes. Within one recipe (steps,
  EMAs, protocol) it ranks them fine. Over 21 LBM checkpoints with Chiral cells, studio minus Chiral is +0.8 (sd 2.8)
  for absolute-action models and +2.4 (sd 2.5) for delta-action ones; the Spearman rank correlation with
  Chiral is 0.64.
- `beta-sd10-delta-vlr01` @40k (karras0.10, h30) shows the shift: Chiral 9.3, room:simple_room 11.1
  (+1.8 +- 1.5, no task beyond 2 SE) and studio 15.3 (+6.0 +- 1.6). find_green_blocks alone scores 52 on
  studio, 16 in the room and 8 in Chiral.
- `unif-sd25-delta-vlr01` @40k (karras0.10, h30): studio 20.3 against room:simple_room 12.5, +7.8 +- 1.7
  (collect_eggs 82 / 60, find_green_blocks 58 / 36, pick_water_bottle 18 / 2, store_camera 18 / 4).
  It is studio's best checkpoint, yet ranks below the absolute-action leader in the room.
- Room anchors @40k: absolute-action leader 15.3 (Chiral 15.8), sd25 12.5, beta-sd10-delta-vlr01 11.1
  (Chiral 9.3). `room:simple_room` matched Chiral within noise on both checkpoints with Chiral cells
  (+1.8 and -0.5), so Chiral-comparable numbers and picks across recipes need it.

LBM on studio, same placements (VB-POSE seed 0), REALM_v2 minus Chiral over 12 tasks x 50 episodes:

| LBM checkpoint | REALM_v2 (studio) | Chiral | mean diff | cells beyond 2 SE |
|---|---|---|---|---|
| @40k karras0.10 | 14.3 | 15.8 | -1.5 +- 1.8 | 0 |
| @20k karras0.10 | 14.0 | 12.3 | +1.7 +- 1.6 | put_fruit_on_plate (52 vs 24) |
| @20k karras0.05 | 15.3 | 12.8 | +2.5 +- 1.6 | put_fruit_on_plate (+32), find_green_blocks (+16) |

put_fruit_on_plate is easier here at 20k (52-56 at both steps, where Chiral has 24 at 20k and 44 at 40k), so
read step-to-step comparisons on that task with care. With RTC (@20k, horizon 8) studio gives 17.3 against
Chiral's 16.7 at karras0.05 and 17.8 against 14.8 at karras0.10.

pi05 shifts on studio as well: pi05 @5k scores 67.0 there (one job, 63 min) against Chiral's 73.2, -6.2 +- 2.2, outside the +-4 tolerance, where `room:simple_room` gives 71.8
(-1.3 +- 2.2). Chiral-comparable pi05 numbers need `room:simple_room`. Most of the loss is in four tasks
(studio / room / Chiral): rotate_mug 4 / 14 / 36, pick_water_bottle 40 / 58 / 52, put_green_block_into_bowl
82 / 88 / 98 and stack_rgy_blocks 38 / 50 / 48. The rest, studio / Chiral: banana_on_yellow_plate 78 / 86,
battery_in_green_box 58 / 58, collect_eggs 98 / 100, find_green_blocks 96 / 92, put_apple_in_basket 100 / 100,
put_fruit_on_plate 100 / 100, put_pens_in_box 56 / 46, store_camera 54 / 62.

The flight check for one studio cell (LBM @40k karras0.10, collect_eggs: expected 58 +- 14) runs through the lbm repository's `slurm/eval_sim.sbatch` with
`BIMAN_ROOT` pointed at a snapshot of this checkout.

The same LBM checkpoint with `--background hdri:empty_workshop` (25 or 50 envs per wave, ~1.5 GPU-hours per
checkpoint) scores 11.0 at 640 x 480 and 11.5 at 320 x 240 (-4.8 +- 1.7 against Chiral). That background is not
interchangeable with Chiral's.

## Command line and wave loop (moved out of code, 2026-11-16)

Verbatim docstrings; the code keeps the constraints in a line or two.

### `realm/evaluation_cli.py` module

```text
The command line shared by examples/02_evaluate.py and examples/04_vector_evaluate.py.

One parser, one engine. The two entry points differ only in defaults: `--num_envs` 1 vs 4,
`--repeats` 5 vs 25, `--log_dir` `/app/logs` vs `/logs`. Everything else is available on both.

Launcher arguments
------------------
Isaac Lab's launcher owns part of the surface: `--device`, `--viz/--visualizer`, `--livestream`,
`--experience`, `--kit_args`, `--deterministic`, `--verbose`, `--info` come from
`realm.sim.launcher.add_realm_launcher_args` (which wraps `isaaclab.app.add_launcher_args`).
`--physics`, `--renderer`, `--seed` and `--sim_preset` are REALM's own; `physics` and `seed` are
also keys `launch_simulation` / `launch` read from the parsed namespace.

The launcher args have to be on the parser before parsing, and `isaaclab.app.sim_launcher` is
NOT a light import -- it pulls `isaaclab_newton` / `isaaclab_ov` / `isaaclab_physx` (warp, torch)
at module scope, though no Kit. So `--help` inside the container costs a few seconds of imports
(the same as every Isaac Lab script) and never starts a simulator. On a host without isaaclab the
parser adds `_HOST_LAUNCHER_FLAGS`, a copy of the launcher's flag names with the same defaults, so
`--help` and the parser tests run on a laptop and show the same contract. The two are kept in
step by tests/test_evaluation_cli.py.

`realm.eval` is host-importable; the launchers and the robot registry are imported after parsing.
```

### `realm/wave.py` module

```text
The one wave loop of both engines (wiki/Code-Quality-Plan.md, Target structure).

:func:`run_wave` steps the ``num_envs`` rollouts of one wave together until every env has finished or
``max_steps`` is reached. The simulator steps every env regardless, so an env that finished (or whose
physics went non-finite) is held: it repeats its last command and nothing more is recorded for it.
Rendering is one decision for the whole wave (``RenderSchedule``): render when some active env queries
its policy next, or when the video is due a frame.

What differs between the engines is passed in, not branched on: the environment (:class:`WaveEnv`),
the policy (``realm.inference.policy.Policy``), the engine's reads of robot state, grasps and hands
(:class:`WaveReads`), its progress rule (:class:`StageProgress` or :class:`LatchedProgress`), its
episode options (``realm.metrics.EpisodeMetrics``: terminal steps, release-is-not-a-drop) and
:class:`WaveConfig`. Host-importable: numpy only.
```

## DROID environment and evaluation-engine docstrings (moved from `realm/environments/env.py` and `realm/eval.py`, 2026-11-16, T8d4)

The code keeps one-line docstrings, the Isaac Lab references, the per-step simulator call order, the RNG statement
and the `ast.parse` constraint on the task / perturbation lists; the full text each one replaced is kept here
verbatim (whitespace joined), per file and function.

- **`realm/environments/env.py`**
  - `(module)`: RealmEnv: the Isaac Lab 3.0 environment behind ``realm.eval.evaluate`` (container only). One RealmEnv is one wave: ``ScenePlan`` -> scene (``realm.sim.scene_builder``) -> ``reset`` -> ``warmup`` -> ``step`` ... -> ``close``. Contract: wiki/Architecture.md "RealmEnv"; the engine's use is ``realm.wave.run_wave`` through ``realm.rollout.DroidWave``. Control loop (per ``step``): joint-position targets for the 7 arm joints (direct in ``joint`` control; from :class:`realm.robots.ee_control.EEControl` in the EE modes) and the finger-joint target for the gripper command in ``{1, -1}`` go through ``set_joint_position_target_index`` + ``scene.write_data_to_sim()``; ``decimation`` x ``sim.step(render=False)``; ``scene.update(dt)``. Rendering is on demand: ``n_render_iterations`` passes of ``sim.render()`` plus one forced capture of every camera (``realm.sim.render_schedule.refresh_cameras``), then one read of ``camera.data`` (see realm/sim/cameras.py for why that never renders again). Images are cached on the host until the next render, so a non-rendering step returns the previous images with ``images_fresh=False``. Per step one :class:`Snapshot` of the wave is built from the scene data (object poses -> AABBs, finger / EE poses, filtered contact forces) and scored by one :class:`DroidWaveScorer`; an :class:`EnvState` per env and a read-only :class:`TaskProgression` view per env serve :class:`EnvView`, the per-env facade ``realm.rollout`` reads. Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source): base_articulation.py:1641 set_joint_position_target_index(target=, joint_ids=, env_ids=) interactive_scene.py:440 write_data_to_sim(); :457 update(dt) simulation_context.py:724 step(render=); :750 render() base_articulation_data.py:777/1177/1190/964 body_link_pose_w / body_link_pos_w / body_link_quat_w / joint_pos base_rigid_object_data.py:685/691 root_pos_w / root_quat_w base_contact_sensor_data.py:79/104 net_normal_forces_w (E,S,3), normal_force_matrix_w (E,S,F,3) camera_data.py:97 data.output["rgb"] (N,H,W,3|4) uint8
  - `RealmEnv.rebind`: `reuse_scene` (high risk, see wiki/Performance.md): point the built scene at the next wave's plan without rebuilding. Only for plans ``layout.reusable`` accepts: the handles keep their assets and instances and take the new specs, so ``reset()`` writes the new poses, joints, physics overrides and camera poses onto the same prims.
  - `RealmEnv.warmup`: ``renders`` renders (1.x: 30), then WARMUP_STEPS joint-hold steps (gripper closed, then open), then the progression reference is captured (1.x capture_mo_reference). 1.x sent +1 then -1 in OmniGibson's convention (+1 closes), so its episodes start with the gripper open.
  - `RealmEnv.step`: ``actions``: 7 joint targets or 6 robot-frame EE coordinates, followed by gripper in {1 open, -1 closed}. Returns (Observation, progression[N]).
  - `RealmEnv._fisheye_post`: ``(outside, photometry)`` of the wrist fisheye at ``shape`` (H, W), as ``realm.sim.cameras.fisheye_post`` gives them; ``(None, None)`` for any other camera.
  - comments: The plan this engine spawns: on PhysX registry stand-ins are their shipped SimReady packages / (realm/assets/shipped.py); the same world geometry, so everything below reads one plan. / lifecycle / Without a slew the Robotiq snaps open / closed in one MuJoCo-Warp substep and kicks a held / object away, so the target is slewed at the drive's velocity limit every substep (see bimanual / env._slew_targets). The limit itself is also enforced per tick as on PhysX / (realm.sim.newton_velocity_limit); the validated slew is kept. / internals / EE modes re-solve the held command from the current state at the 1.x rate (every 2nd / Newton 240 Hz substep, every PhysX 120 Hz substep); joint mode holds its target. / Newton reports its own counterpart order (isaaclab_newton contact_sensor.py:377); PhysX / keeps the order of the explicit per-body filter expressions. / mirrored jaws meet each other when they close (and, on the Specialist, at their roots / when fully open): the gripper working, not the robot colliding with itself
- **`realm/eval.py`**
  - `(module)`: The REALM evaluation engine: `repeats` rollouts of one (task, perturbation), in waves of `num_envs`. One engine for both entry points: `num_envs=N` steps N rollouts together in one Isaac Lab `RealmEnv`. Per wave: build the `ScenePlan` for the next `num_envs` rollouts (every perturbation is sampled here, at plan time), write each rollout's plan line, build the scene, reset, warm up, run the batched control loop, write the artifacts, tear the scene down. See wiki/Architecture.md "Evaluation engine". Artifacts, under `log_dir` (the directory `realm.paths.run_log_dir()` names): reports/{task}_{perturbation}.csv rewritten after EVERY rollout, so a run that dies part way leaves a readable prefix, which `resume` reads plans/{task}_{perturbation}.jsonl one JSON line per rollout: the EnvSpec it was built from {qpos,actions,videos}/{task}.parquet one row per (perturbation, repeat) Randomness: ONE `numpy.random.Generator` seeded from `seed` is created per `evaluate()` call and handed to every `build_plan`, so repeats share the stream and a run with the same seed, version and arguments reproduces the same plans. The simulator's own RNGs are seeded by the launcher (`realm.sim.launcher.launch`) from the same `--seed`. `SUPPORTED_TASKS` and `SUPPORTED_PERTURBATIONS` must stay top-level list literals in this module: the tests and the batch scripts read them with `ast.parse` rather than importing this file. Host-importable: the simulator-facing modules (`realm.environments.env`, `realm.sim.presets`) and the catalogue are imported in `_import_stack`, so `import realm.eval` works on a laptop; calling `evaluate()` outside the container raises a clear ImportError naming what is missing. The wave loop is `realm.wave.run_wave`; DROID's environment, policy and reads for it are in `realm.rollout`.
  - `_evaluate_shared_engine`: The one hand-off from ``evaluate`` (and the CLI) to ``realm.bimanual_eval`` for G1/YAM/Unitree. Arguments the shared engine does not honour are refused, never dropped. Its physics/renderer are the launched runtime's (``realm.sim.bimanual.launcher.launch``); ``sim_preset`` / ``physics`` / ``renderer`` must name that same backend.
  - `evaluate`: Evaluate one policy on one (task, perturbation) for `repeats` rollouts, `num_envs` at a time. Must run inside `realm.sim.launcher.launch(...)` (the CLI does this; examples/01_pi0_eval.py shows the API form). `sim_preset` is a preset name (`newton` | `physx` | `smoke`), an already-resolved `SimPreset`, or None for the default (`realm.sim.presets.DEFAULT_PRESET`, on both engines); `physics` / `renderer` override the named preset's parts. `model_type` selects the inference client AND the policy's gripper convention; it is taken verbatim and never inferred from the model's name. `control` is the robot command space (`joint` | `ee_absolute` | `ee_delta`); None takes it from the `--robot` settings file. `full_res` renders the cameras at their native resolution instead of the observation sizes (None: ``REALM_FULL_RES=1``). Returns the result rows.
  - `_DroidRun`: One DROID (task, perturbation) cell while it runs: the scene kept between waves, the policy clients, the report so far (``start`` rows were committed by an earlier run).
  - `_replay_completed_waves`: Replay whole completed waves of ``request`` (one ``PlanRequest`` per wave of ``request.num_envs``) and return the interrupted wave's original start. A partial wave is simulated again with all original slots; the caller keeps previously saved rows and writes only unfinished rollouts. This preserves draw order and topology.
  - `execution_record`: What a plan alone does not fix about a run: the simulator preset, the sensors, the perf switches, the catalogue the draws came from and the actual source, recorded per plan line. ``object_assets``: whether registry stand-ins spawned as their shipped SimReady packages (PhysX) or as the registry wrappers the plan names (``realm.assets.shipped``).
  - comments: Task, stage, robot and object configs: `realm/config` next to this file (/app/realm/config in / the container). Overridable per call with `config_root=`. / Index into each list is the --task_id / --perturbation_id the entry points take. A task id names / `realm/config/tasks/<DROID_SUITE>/<task>/default.yaml` (realm/config/shared.py); the ids keep the / published ordering and stay complete while the drawer twins are parked (execution raises NotImplementedError). / What this engine spawns for the plan just journalled (PhysX: registry stand-ins as their shipped / packages, realm/assets/shipped.py), so the wave rules count the bodies that will exist.
