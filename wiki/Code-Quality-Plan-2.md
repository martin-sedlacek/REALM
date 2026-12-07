# Code quality plan, phase 2

Follows [phase 1](Code-Quality-Plan.md) (Waves 0-3). Starts when Wave 3 has its DONE entry and its
result is on `main`. Same working method: one track per agent in its own worktree, the integrator gates
and merges, questions go to `tmp/code-quality/integrator.md` and are answered in
`tmp/code-quality/answers.md`.

Decided by the maintainer on 2026-11-16:

- Scene reuse becomes the default on the DROID engine, with V-BG handled (track P3).
- The small defects found in phase 1 are fixed (tracks P1, P2).
- The `bimanual` subfolders are merged into the main packages; parallel logic folders stay only where
  necessary (track P6).

## Rules carried over

1. Design rules 1-8 of phase 1 hold. The ratchet may only fall; `make check` green before every merge.
2. Plans, RNG order and `tests/golden/*` do not change, except where a track below says so in bold.
3. Asset files are never edited. The expert package (`realm/expert/`, `sim/expert_facade.py`,
   `sim/expert_geometry.py`) left `main` on 2026-11-19 and lives on branch `wip-experts`; no track keeps an
   interface for it.
4. No VERSION bump. No new dependency.
5. GPU work runs in a held L40S allocation through `srun --overlap`, from a frozen worktree.
6. A change of a default is compared with the previous default on both presets before it merges. The
   maintainer's acceptance rule: **different from before but consistent with itself is acceptable; noisy
   is not.** "Consistent" means two same-seed runs agree as `tests/test_determinism.py` judges them, and
   the result of a rollout does not depend on which rollouts ran before it in the same process.
7. A new `raise` on a default path needs evidence that no planner-emitted plan reaches it (host sweep
   over real plans), stated in the report.
8. A test that takes its cases from a manifest, registry or filter has its case count pinned.

## Measured starting point

T9 result (STATUS entry in `tmp/code-quality/integrator.md`, full analysis in
`tmp/code-quality/t9_analysis.md`): Newton + OVRTX, cameras on, render on demand, hold-still policy,
16 envs x 800 steps, `main` bd531bc against 91ca724. A gain counts only when its range over three runs
does not overlap the baseline's.

| | DROID | G1D |
|---|---|---|
| env-steps/s excluding build, reset and artifacts | 162 (91ca724: 162) | 396 (91ca724: 377, +5 %) |
| scene build / reset | 34-38 s / 11-12 s | 31 s / 8 s |

- `reuse_scene`, DROID, 3 waves: whole run 1.37x (build 70 -> 37.5 s, reset 30.4 -> 21.0 s); scores and
  plans equal, trajectories within the baseline's own spread; images not compared; PhysX not measured.
- `ffmpeg_video`, G1D recording: whole run 2.30x (wall 233 -> 117 s); scores and trajectories equal; a
  different encode of the same frames, files 30-35 % smaller. No gain on DROID.
- No other switch gives a measurable gain. `keep_context` crashes from the second wave on Newton.
- DROID's per-step cost is physics, not control: the 26.6 s "control readback" is asynchronous physics
  paid at the first read; synchronised (`sync_profile`), readback is 1.6 s and physics 51.4 s, and the
  Coriolis term about 1.7 s per run. `wiki/Profile.md` and `wiki/Status.md` say otherwise and are wrong.
- `parallel_inference` and `skip_finished_inference` cannot be judged without a real policy server;
  `sensor_update_per_control_step` cannot be judged without a policy that makes contacts.

## Tracks

Wave A runs P1, P2, P3, P4 in parallel. Wave B runs P5 and P6 stage 1 in parallel after Wave A is
merged. P6 stage 2 and P7 each start on the maintainer's word.

### P1. Small fixes (one commit each)

**Owns:** `realm/wave.py`, `realm/shared_eval.py` (`_row` and the non-finite block only),
`realm/trajectory.py`, `realm/run_config.py` (identity functions),
`realm/environments/env_logic.py` (`_assemble_states`, the finger read), DROID's `WaveReads`,
`realm/environments/env.py` and `realm/sim/bimanual/env.py` (timings hand-over lines only),
`realm/robots/droid_control.py` (timings line only), `tests/test_bimanual_smoke.py`,
`tests/test_yam_smoke.py`, `tests/test_sim_snapshots.py`, new host tests.

1. **DROID non-finite guard covers what the step reads.** Today `run_wave` tests the state vector
   only; a finger link pose can go non-finite with finite `qpos` (about 1 run in 40 on Newton, also on
   91ca724), and `definition.finger_points` then raises inside `env.step` (`env_logic._assemble_states`),
   before the wave loop sees the step. `_assemble_states` computes a per-env mask "body poses finite and
   of non-zero quaternion norm" from the arrays it already read (no new simulator read;
   `tests/test_driver_reads.py` stays equal) and calls `finger_points` for good rows only. The mask
   reaches the wave loop as an explicit per-env field of DROID's reads, OR-ed into the existing
   non-finite test; it is not smuggled in by writing NaN into `qpos`. That env ends `PHYSICS_NAN`, the
   others continue, and the stored trajectory keeps the values that were read.
   Host test: a fake wave with one env's finger pose NaN, then all-zero; that env ends `PHYSICS_NAN`,
   the others score as without it. Repro for GPU: `tmp/code-quality/zq_repro.sh`, 40 runs, no wave lost.
2. **An env blown at step 0 yields a row.** `bimanual_eval._row` reads
   `trajectories.trajectory("qpos", i, lengths[i])` with length 0 and raises. The row is written with
   stage `PHYSICS_NAN` and empty trajectory columns; the same for DROID if its row writer has the same
   read. Host test for both drivers. The step-0 blow-up itself (shared twins on Newton) is not fixed here.
3. **Profile buckets reach `performance.json`.** `droid_control` and the shared `Rubric` keep the
   `env.timings` object they saw at construction; the driver replaces it afterwards. The driver's
   timings object is passed in at construction; nothing is replaced later. Host test: `control_*` and
   `score_*` buckets present after a fake wave. Instrumentation only.
4. **Three stale tests.** Bimanual and YAM smoke assert the profile's observation sizes, not 480x640;
   `test_sim_snapshots`' stand-in gets `definition.finger_points`. They must pass on GPU on both presets.
5. **`full_res` joins the resume identity** of both engines, so a resume at another resolution is
   refused. **This changes the identity of existing runs**: say so in `wiki/Status.md`. Host test: same
   arguments resume; a different `full_res` is refused with a message naming the field.

Tier 2: `make test-smoke` on both presets; the repro of item 1; one shared twin on Newton for item 2.

### P2. SB-NOUN contact forces per env

**Owns:** `realm/sim/contacts.py`, the contact part of `realm/environments/scoring.py` and
`env_logic.py`, their tests.

Today the contact sensors filter on env 0's main and target names. Under SB-NOUN, envs of one wave have
different mains (6 of the 8 tasks it applies to), so those envs can never pass TOUCH or GRASP when
`num_envs > 1`. Fix for every task, not per object: the sensors filter on the union of the wave's main
(and target) objects, and each env takes the force columns of its own objects through a mask computed
once at `_bind` (T2fix already keeps such masks). A wave whose envs all share env 0's names takes the
same columns as today.

**This changes scores of SB-NOUN multi-env waves**; nothing else may change. Evidence:

- host: for every DROID (task, perturbation) cell, per-env forces equal those of the same env run alone
  (`num_envs = 1`), on fakes with distinct forces per object;
- GPU, both presets: SB-NOUN cells with `num_envs` 1 and 4 give the same per-rollout stages and scores
  (the invariant in `environments/waves.py`: plans and results do not depend on the wave size); every
  non-SB-NOUN cell of the reduced e2e equals `main` exactly.

If the union filter exceeds a sensor limit (filter count per body) on either engine, stop with a
BLOCKED entry and the numbers; the fallback (one-env waves for SB-NOUN, as rooms already do in
`waves.py`) is the maintainer's choice.

### P3. Scene reuse by default (DROID engine)

**Owns:** `realm/eval.py` (`_scene`), `realm/sim/layout.py` (`reusable`, `_env_signature`),
`realm/environments/env.py` (`rebind`), `realm/sim/scene_builder.py` (`snapshot_built_state`,
`restore_built_state`), `realm/config/perf.py` (the `reuse_scene` entry), `realm/run_config.py`
(journal field), `wiki/Performance.md`, `wiki/Status.md`, their tests.

Known before starting ([Performance](Performance.md), [Status](Status.md)): on Newton a reused wave is
bit-identical in physics to a fresh build under `--deterministic`; on PhysX it is not (contact and
friction caches survive a rebind, objects up to 3 mm apart after the reset settle); on both engines the
renderer keeps its history across a rebind.

1. **Measure first, both presets, before changing the default** (rule 6). Multi-wave DROID twin cells,
   the reuse switch on:
   a. same-seed repeat: two runs agree (exactly on PhysX, within `test_determinism` tolerances on Newton);
   b. order independence: waves `[A, B, C]` in one process, then `[C]` alone and `[B, C]` after a resume;
      rollout C's report, final state and first observation are the same in all three;
   c. against fresh builds: what differs and by how much (states after reset, stages, scores, first
      policy frame as `tmp/code-quality/t9_firstframe.py` measures it).
   Report the three per preset in a STATUS entry.
2. **Close what fails 1b.** A reused wave must start from the built state, not from the previous wave's
   leftovers. On PhysX that means clearing what survives a rebind (contact / friction caches, solver
   warm start) in `restore_built_state`; for the renderer, the warm-up frames after a rebind must be at
   least as many as after a fresh build, so no frame of the previous wave reaches a policy (step 1
   first establishes which warm-up count each path really uses; `n_pre_obs_renders` is the passes per
   query step, a different number). If PhysX cannot be made order-independent with the public API, write a BLOCKED entry with
   the measurements; the options then (reuse by default on Newton only, or accept an order-dependent
   PhysX) are the maintainer's.
3. **V-BG and every other spawn-time difference.** `_env_signature` already carries the background, the
   lights, cameras, object prototypes and physics overrides, so a wave with another room rebuilds. Pin
   it: a host test over real plans that, for every perturbation kind, lists the pairs of consecutive
   waves `reusable` accepts, and asserts that no accepted pair differs in background, room, dome or
   backdrop light, object set, scale, mass, collider or material override, articulation gains or camera
   intrinsics. V-BG, V-LIGHT, VB-MOBJ, V-SC, VSB-NOBJ, SB-NOUN and B-HOBJ each get an explicit case:
   either "rebuilds" or "reuses, and here is why that is safe". Rooms keep running one env per wave.
4. **Make it the default.** `_scene` reuses whenever `reusable` says so. The `reuse_scene` name moves
   to `RETIRED_PERF_FLAGS` ("now the default"). One opt-out for A/B work and for debugging,
   `--fresh_scenes` (every wave builds), journalled; the journal records `scene_reuse` and the number of
   rebinds and builds per run. `keep_context` is unchanged and stays opt-in (it crashes on Newton from
   the second wave; not fixed here).
   **Outcome (2026-11-17).** Step 2 closed on Newton + OVRTX with ovrtx's public `Renderer.reset` on
   rebind (the order-independence gate passes on both cells). On PhysX + Kit no public call clears the
   rebind leftover (distractors up to 0.0255 mm / 2.1 mrad, first frame 1-2 grey levels, growing with
   earlier waves); the maintainer accepted it as within noise on 2026-11-17 and chose one setting for
   both presets. So reuse is the default on both presets; `--fresh_scenes` builds every wave (bit-exact
   builds); each wave's `built` / `rebound` choice and a refused rebind's reason are journalled per wave
   in `scenes/<task>_<perturbation>.jsonl`, outside the resume identity.
5. **Benchmark evidence.** Reduced e2e and the determinism cells on both presets with the new default,
   compared with `--fresh_scenes`: on Newton equal; on PhysX equal after step 2, or the difference
   table of 1c with the maintainer's acceptance. The plan goldens do not change (plans are untouched).
   Report the speed: whole-run env-steps/s and build + reset seconds, multi-wave, both presets.

### P4. `--perf` list clean-up

**Owns:** `realm/config/perf.py` and the branches each removed switch guards; `wiki/Performance.md`,
the speed statements of `wiki/Profile.md` and `wiki/Status.md`.

| Switch | Action | Decided? |
|---|---|---|
| `minimal_backgrounds`, `batched_cameras` | already no-ops: move to `RETIRED_PERF_FLAGS` | yes |
| `vectorized_scoring` | results equal (G1D bit-identical): the vectorised path becomes the default and only path, the scalar branch is deleted, the name is retired | yes (maintainer, 2026-11-16) |
| `reuse_scene` | track P3 | yes |
| `ffmpeg_video` | 2.3x on G1D recording, results equal, different encode | maintainer |
| `rowgroup_parquet` | no gain; files unreadable until the run ends | maintainer |
| `skip_warmup_renders` | no gain; first frame within repeat noise | maintainer |
| `sensor_update_per_control_step` | no gain under a hold policy; contact timing unjudged | after P7 |
| `parallel_inference`, `skip_finished_inference` | unjudged without a policy server | after P7 |
| `keep_context` | crashes on Newton from the second wave, refused on the shared engine | maintainer |
| `profile`, `sync_profile`, `nvtx` | instrumentation | keep |

P4 does the "yes" rows, corrects the wiki statements the T9 entry lists as contradicted (control vs
physics attribution, the determinism command that cannot run on Newton, "no switch has a recorded GPU
pass", `policy_observe` vs `policy` not comparable), and applies the maintainer's answers when the
planner writes them to `answers.md`. A switch that becomes the default keeps no second code path.

### P5. DROID step cost: attribute it correctly, then decide

**Owns:** nothing in `realm/` until its step 2 is answered; `wiki/Profile.md`.

T9 overturned this track's premise: DROID control is not the cost. Synchronised, physics is 51 s of a
125 s run, control readback 1.6 s, Coriolis 1.7 s.

1. One synchronised profile of DROID and G1D on Newton, same scene size, with the physics phase split
   as far as Newton exposes it (collision, solver, substeps per control step, bodies and contacts per
   world). State why DROID runs at 162 env-steps/s against G1D's 396: substep count, solver settings,
   scene content or the per-substep torque write.
2. Report as a Q entry with what each candidate change would alter. Substep counts, solver settings
   and collider choices are physics and are the maintainer's decision; nothing is changed here.
3. Scene build (34-38 s): phase breakdown only. P3 removes most rebuilds.

### P6. One engine layout: dissolve the `bimanual` subfolders

`bimanual` names the second ("shared") engine, used by G1, YAM (one- and two-arm) and the Unitree G1;
it is not two-arm-specific code. Three folders hold it: `realm/sim/bimanual` (19 files),
`realm/environments/bimanual` (9), `realm/inference/bimanual` (9), about 5,800 lines, each mirroring a
layer the DROID engine has in the parent package.

**Stage 0, read-only, one agent: the difference table.** For each layer (driver, env, scene build,
object handling, plan format, planner, perturbations, scoring ladder, contact reading, policy clients):
the DROID module and the shared module, what each does that the other does not, which functions are the
same logic written twice (with line ranges), and what a single implementation would have to take as a
parameter. Deliverable: `wiki/Engine-Layout.md`. No code change. The planner reviews it and answers
with the target layout before stage 1 starts.

**Stage 1, structure only, no behaviour change** (target layout: the planner's 2026-11-16 note in `tmp/code-quality/answers.md`).
Only modules already in their final form move; the `bimanual` folders shrink to the 12 modules that
still need a logic merge, which stay where they are, unrenamed, until stage 2 (no stop-gap names that
stage 2 would rename again).
1. `realm/inference/bimanual/` disappears: every file moves to `realm/inference/`
   (`client.py` -> `openpi_g1_client.py`); the value-equal merges (openpi_g1 / openpi_yam helpers by arm
   DOF, the lbm chunk clip, unifolm `steps_to_query`) are done in the same pass.
2. From `realm/sim/bimanual/` to `realm/sim/`: rooms, config (named for its content), contacts ->
   `contact_topology.py`, decisions -> `step_rules.py`, fluid, solids, scene_object, facade ->
   `expert_facade.py` (parked: import lines only), assets (with `_key` folded into `asset_key`).
3. From `realm/environments/bimanual/` to `realm/environments/`: capabilities, coverage ->
   `plan_coverage.py`, twins -> `twin_transfer.py`, tasks -> `task_specs.py`; the planner's V-BG draw and
   `KINDS` are de-duplicated in place.
4. The value-equal duplicates outside the folders (`bimanual_eval._collision_flags`,
   `SharedWave.object_poses`, `RealmEnv._render`'s inline image post) are merged.
5. One stage table: `config/tasks/bimanual/task_progressions.yaml` (a superset whose nine DROID task
   types are identical) becomes `config/tasks/task_progressions.yaml`; host test that every DROID task
   type's stage list is unchanged.
6. Importers repointed, no re-export shims, the expert by import lines only; a proposed name that does
   not fit is a Q entry.
Every merge in this stage is provably value-equal on the host (exact-equality sweep over real plans, as
T2 did). Gate: `make check`, goldens untouched, ratchet not higher, the full container-only list, reduced
e2e and determinism on both presets equal to the pre-P6 `main`.

**Stage 2, logic merges, each on the maintainer's word** (each changes results or plan hashes on one
engine and needs its own comparison):

| Merge | What changes | Evidence needed |
|---|---|---|
| one scoring ladder, per-robot grasp-input adapter | nothing, if the adapters reproduce today's inputs | host equality on all task types; GPU twins |

**One scoring ladder (track P6s2a, 2026-11-17, maintainer's go).** Done on the host: `realm/environments/ladder.py`
holds the one set of stage checks and the one ladder walk; `scoring.DroidInputs` (Franka gripper) and
`bimanual/rubric.LinkContactInputs` (G1 / YAM / Unitree hands) read the inputs. Equal bit for bit to the two
frozen scorers (`tests/frozen_ladders.py`) on every task type and stage, the 162 DROID e2e cells, the 254 shared
smoke waves and the 383 shared plan cases. The same track wrote the missing ARRANGED, POUR and MOVE_JOINT_* checks
(pinned in `tests/test_one_ladder.py`); arrange, pour and turn_faucet are no longer refused. Still per engine
(changing them changes DROID scores, the maintainer's "success hold" decision): stage holds and the LIFT grasp
gate. GPU tier 2 owed (reduced e2e of DROID and G1D / YAM on both presets against `056dcf5`).
| one env class (DROID as another robot on the shared env, one scene builder) | scene construction order on one engine | scores per task on both presets; policy-driven slice (P7) |
| one plan format and planner | **plan hashes and goldens of one engine**, RNG order | goldens regenerated once, by decision |

### P7. Policy-driven verification slice (owed from phase 1)

The GPU comparisons of phase 1 used a hold-still policy: past the first scoring stage in 4 of about 150
shared-engine rows and 0 of 153 DROID rows. Stages beyond the first are verified against the legacy
scorers on the host only. P7 runs a policy that reaches them, on `main` after Wave A ("new") and on
91ca724 ("base"), and compares.

**What runs.** Existing launchers and checkpoints only; nothing new is stood up.

| Engine | Launcher | Policy | Cells |
|---|---|---|---|
| DROID | `scripts/clara/interactive/sbatch_eval_twins_pi05.sh` | pi0.5 `pi05_droid_jointpos` (checkpoint path in the script) | every runnable twin of `REALM_DROID10_TWIN`, 16 envs x 16 repeats, default perturbation |
| shared | `scripts/bimanual/eval_ckpt.sbatch` as in [Running evaluations](Running-Evaluations.md) | the openpi checkpoint the Chiral G1 reproduction used; `openpi_yam` for YAM if its checkpoint is on disk | the tasks of `scripts/bimanual/chiral_g1_tasks.txt`; one YAM task |

The integrator confirms each checkpoint exists and that the base commit can still run its launcher (the
launcher may postdate 91ca724; then the base runs the same `evaluate` arguments by hand), and writes
the final cell list as a Q entry before submitting. L40S only, as the launchers request; never an H200.

**How it is compared**, in this order, stopping at the first that applies:

1. Is the policy server reproducible? Two base runs of one task, same seed. If per-rollout actions are
   equal, the comparison is **exact**: per rollout, stage reached, success and step count equal on
   PhysX; on Newton those exactly and continuous columns within `tests/test_determinism.py`
   tolerances. Any difference is a BLOCKED entry.
2. If the server is not reproducible (sampling noise it does not seed), an exact comparison of live
   runs means nothing. Then **replay**: record the base run's action chunks per rollout and feed the
   same chunks to new and base through a replay client that reads the recorded trajectory. Scoring is
   then compared on identical actions, exactly, which is the question this track asks; rollouts
   diverge only if the simulator side changed.
3. Only as a supplement, never as the verdict: success rate and mean stage per task, new vs base, with
   the base-vs-base spread from step 1 beside it. A refactor is not accepted on "rates look similar".

**Report:** per engine and task, rollouts compared, how many reached each stage (so the depth of the
check is visible), equal / different, and for every difference the first step and column where it
appears. P7 changes no code.

### P8. Simulation truth audit: values, delivery, computation, scoring, the hand

Written by the planner on 2026-11-19 at the maintainer's request ("carefully read this blogpost and understand
what issues from there apply to our case too ... then make next steps in the plan accordingly").
Source: "What does RoboDojo really simulate?" (Bo Peng, Wenhao Chai, Zhifei Li, November 2026),
https://p-b-p-b.github.io/blog/2026/what-does-robodojo-really-simulate/ .

#### What the post found, and what it means for REALM

The post follows one number from the real world to the leaderboard through four links, each of which can fail
alone, and adds the gripper as a fifth place. Its checklist: ask the engine what it is using; compare values
with the real thing; rerun it differently; try to pass without doing the task; look at what demonstrations
recorded.

| Link | RoboDojo finding | REALM today (read from the code and this week's results; "unmeasured" where nobody has looked) |
|---|---|---|
| Delivery | Friction set after the engine loaded the object: every object ran at the default 0.5. Mass set after inertia was computed: a 3.5x heavier block spun the same | Same class of defect already seen three times here: PhysX keeps `diagonalInertia` but drops `principalAxes` (mass rule); DROID's robot solver iterations were configured 8/0 and ran 16/1, the Robotiq's authored 64/1 is not in effect (A33); CoACD pieces differed per run (A31). The only read-back tool, `tooling/physics/hobj_readback.py`, covers the main object in chosen cells. There is no read-back of friction, restitution, combine mode, offsets, joint limits or drive gains for every body, and none on the shared engine. Unmeasured: whether `realm.sim.assets.MATERIAL` (1.0 / 0.8), the table materials (`TABLE_MATERIAL*`, combine mode `min`), shipped SimReady materials and Newton's `shape_material_mu` are what each engine steps with |
| Values | Cube at 22,400 kg/m^3, coin at 65,205; joints allowed 573 deg; half of the demonstrations exceed the real arm | Masses come from one material-class rule (`realm/assets/mass_rule.py`), which is the right design, but nobody has listed effective densities and masses of every spawned body against a plausible range. Fallbacks exist that bypass the rule: `DENSITY = 450`, `OPEN_BOX_MASS`, `BALL_MASS`, `DEFAULT_PRIMITIVE_MASS`, a primitive's own `mass`. One friction pair (1.0 / 0.8) for every object regardless of material; the post argues about 0.3 for plastic. Robot joint position, velocity and effort limits against the manufacturers' sheets: unmeasured (`soft_joint_pos_limit_factor=1.0`) |
| Computation | A stabilising switch made a pushed bottle slide further at finer steps; a dropped bottle left a collision faster than it arrived | Unmeasured. No step-refinement run and no check against a closed-form answer exists. Candidates for the same effect here: `friction_correlation_distance`, `bounce_threshold_velocity=0.01`, `max_depenetration_velocity` (1.0 objects, 5.0 robots), `enable_ccd`, `solve_articulation_contact_last`, the compliant pad contact, Newton's 4 substeps and 240 Hz contact refresh. Known symptoms of energy from nowhere: the PhysX gripper-into-desk blow-up (finger joint to 170 rad), Newton's put_banana NaN, objects flung in the 64/1 cell. Known: PhysX GPU envs are not independent in contact (documented) |
| Scoring | Hovering scored a strike; pushing scored a pick; quitting at once scored 100; 150 games shared one layout | Stronger than RoboDojo: TOUCH is contact-based, LIFT has a grasp gate, the final stage holds 0.5 s. Unmeasured: what a policy that does nothing, or only pushes, is credited with on every task and perturbation; whether any plan is already successful or partly credited at reset; how many distinct layouts a cell's seeds give. The hold, sweep and push probes already run on every twin but their stage credit is not tabulated |
| Hand | Controller capped the squeeze near 25 N and restarted it at every command; fingers too light for the real controller | Related finding here: finger joint runaway under press. `realm/robots/grippers.py` models the servo (stall, back-EMF, armature) and a compliant pad. Unmeasured: the squeeze force through the policy's action path at the control rate against the direct drive and against the real gripper's range; finger link mass and armature against the real hand; a carry test |
| Demonstrations | Recorded the capped squeeze and impossible joint angles | Experts are parked and REALM ships no demonstrations, so only one check applies: the real DROID episodes used for the EE-control replay stay inside the simulated joint limits |

#### Rules for this track

- The audit only reads. No default changes in an audit commit; PhysX + Kit stays frozen. Every fix is its own Q.
  A fix that changes PhysX results goes to the maintainer with the measured before/after.
- Rules, not objects: every check runs over all robots, tasks and perturbation kinds from the plans, and a fix must
  be a build-time rule that also covers generated tasks. No asset file is edited.
- One implementation for both engines: the comparison rules are host-pure (numpy, tested offline with dummy
  read-backs); only the dump needs a GPU. Tools go under `tooling/physics/`, rules under test.
- Standard: plausible, not exact (the post's bar). A mismatch is "declared value differs from the engine's" or
  "value no real thing has"; small differences are listed, not chased.
- No trained policies (P7 stays parked). Scripted probes only: hold, sweep, push, and the new ones below.
- Each step ends with a table in `wiki/` (new page `Simulation-Truth.md`, linked from Status) and a Q that lists
  the findings ranked by effect on stage outcomes, with a recommendation per finding.

#### Steps

##### P8.1 Delivery census: ask both engines what they step with (first; everything else depends on it)

1. Extend `hobj_readback.py` into `tooling/physics/delivery_census.py`: for one cell, after build and after the
   second reset, dump for every body of every entity (robot links, support, every object incl. distractors):
   mass, diagonal inertia and principal axes, centre of mass; per shape: static and dynamic friction,
   restitution, combine modes, contact and rest offset, collider kind and vertex count; per joint: position
   limits, velocity and effort limits, stiffness, damping, armature, joint friction, drive type; per actor and
   scene: solver iteration counts in effect, time step, substeps, gravity, the PhysX scene flags and the Newton
   solver options. PhysX: the tensor views and the PhysX property query; Newton: the model arrays and the
   MuJoCo-Warp model the solver steps (not the builder's inputs).
2. The declared side, host-pure: one function that lists what REALM intends for the same cell from the robot
   definition, the mass rule's decision, `MATERIAL` and the table materials, the collider ladder and the plan
   (B-HOBJ scales included).
3. The comparison rule (host test with dummy dumps): per field, equal within a stated tolerance, else one row
   `declared, engine, ratio, where it is declared`. Also list every authored attribute found on the stage that
   the engine does not report (the "64/1 not in effect" class).
4. Run: Default plus B-HOBJ for every robot x every task of the twin suite and the native suites, both presets,
   2 envs. Output the mismatch table and the count per field.
5. Three planted defects prove the tool sees what the post saw: friction bound after spawn, mass set after
   inertia, a joint limit overridden in the definition but not delivered. Each must be reported (probe-only
   overrides, not merged).

##### P8.2 Value census: compare with the real thing (host-only, can start now)

1. Objects: from the mass rule and the collider geometry, list mass, volume and effective density of every
   spawned body in every plan; flag density outside 30-12,000 kg/m^3, mass above `MASS_CLIP_KG` or below 2 g,
   and every body whose mass came from a fallback constant instead of the rule (name the constant).
2. Friction: list the friction pairs in use by material class. State what a per-class table would be (plastic,
   wood, metal, glass, rubber, ceramic, cardboard, paper, food) with a source per number. Proposal only.
3. Robots: joint position, velocity and effort limits and gripper stroke, speed and force for Franka + Robotiq,
   G1, YAM and the Unitree variants, against the manufacturers' public sheets, with the source of every number;
   flag a simulated range wider than the real one.
4. Real DROID replay episodes: maximum of every joint against the simulated limits.

##### P8.3 Computation: rerun it differently, and against closed-form answers

Probes on a bare cell (support plus one body, both presets, the cell's own materials and step):
1. Slide: a box given 0.5 m/s on the support stops after v^2 / (2 mu g). Run at the shipped step, half and a
   quarter; 1, 16 and 64 envs. Report distance against the closed form and against step size.
2. Incline: the support tilted (gravity vector rotated, no asset change); slip starts at atan(mu_static).
3. Drop: restitution 0, drop from 5, 20 and 50 cm onto the support and onto another free body; rebound height
   and total energy after contact must not exceed before. Include the post's case: a heavy body onto a light one
   resting on the support.
4. Rest: a stack of three and a slender standing object for 10 s; drift, jitter energy and tipping.
5. Robot: the arm holds a pose for 10 s (energy and drift); the gripper closes on a rigid block.
6. For any probe off by more than 10 % or gaining energy: toggle one candidate at a time
   (`friction_correlation_distance`, `bounce_threshold_velocity`, `max_depenetration_velocity`, `enable_ccd`,
   `solve_articulation_contact_last`, pad compliance; Newton substeps and contact refresh) and report which one
   moves it. Probe overrides only.
The energy check then becomes a monitor: kinetic plus potential energy of free bodies per env in the existing
hold and sweep probes, flagged when it rises without robot contact.

##### P8.4 Scoring: try to pass without doing the task

1. Credit table: for every task x perturbation kind x the suite's seeds, on both presets where the task runs,
   the stages credited and the final score for four scripted policies: hold (does nothing), random joint
   noise, sweep, push. Reuse the probe runs; add the stage columns. Required: hold and noise earn no stage;
   sweep and push earn no stage that names a grasp, a lift or a placement into a container. Every exception
   is a finding with the snapshot values that satisfied the predicate.
2. Reset audit (host where the plan suffices): no plan satisfies any stage predicate at the end of the warm-up;
   list the margin to each threshold.
3. Predicate audit (host, on synthetic snapshots): for each stage kind, the cheapest state that satisfies it.
   Is contact required, is the object required to be supported by the target rather than above it, is the
   gripper required to be open at a placement, can it be met by tipping the target. Table per stage kind.
4. Layout diversity (host): per task x kind, the number of distinct plan hashes and distinct main-object poses
   over the suite's seeds, and the minimum pairwise pose distance.
5. Watch what is scored: a gallery of the first and last frame of every credited episode from item 1.

##### P8.5 The hand

1. Squeeze force: gripper closed on an instrumented rigid block (contact force read-back) through the policy's
   action path at the control rate, and by a direct joint target. Report the force over time for both and the
   real gripper's stated range. Look for the two RoboDojo effects: a cap, and a restart at each command.
2. Carry: a 0.5 kg bottle-shaped body lifted 15 cm and held 1 s, then 5 s, then moved at arm speed; tilt and
   slip per robot and preset.
3. Finger links: mass, inertia and armature in the engine (from P8.1) against the real hand, including the
   reflected motor inertia.
4. Press: the gripper pushed into the support at the cause track's two press cells with the energy monitor on;
   states which term injects the energy. This closes the gripper-into-desk cause track with a mechanism.

##### P8.6 Fixes and the standing gate

- After each step: one Q with the ranked findings. Newton-only fixes that pass the Newton gates may merge on my
  answer; anything that moves PhysX is the maintainer's.
- The read-only checks that are cheap enough join tier 2 for good: the delivery comparison on one cell per robot
  and preset (zero unexplained mismatches), the hold-policy credit row (no stage), the energy monitor.
- `wiki/Simulation-Truth.md` keeps the five tables current and states for each row: checked on which commit.

#### Order and lanes

- Host lane, now: P8.2, P8.4 items 2-4, the declared side and comparison rule of P8.1 (items 2-3).
- GPU lane, next holder: P8.1 dump and run, then P8.4 item 1 (credit columns on the probes), then P8.3, then P8.5.
- The first queue of the 2026-11-18 plan resumption (d1 merge, then c2, d2-d4) keeps priority on its own holder; P8 does not wait for it and
  must not edit the files d1 touches before d1 merges.

## Not planned here (maintainer's Newton list)

- the cause of the finger-pose fault (P1.1 contains it; it does not explain it);
- shared-engine twins going non-finite at step 0 on Newton;
- `keep_context` on Newton: world indices carried over into the second wave's cloner;
- the dense-solver limit `nv > 60`: DROID determinism and the G1D pour cannot run on Newton;
- UnifoLM under `skip_finished_inference`; retiring the exported `REALM_FULL_RES`.

## Agent brief additions

Each brief names: Owns, the rule numbers above that bind it, the exact comparison that proves "no
change" or measures the intended one, and what must come back as a Q or BLOCKED entry instead of being
decided by the agent. A report states every new `raise`, every simulator call moved, added or removed,
and every count that a filter or manifest could have shrunk.
