# Code quality and testability plan

Audit of `main` at `6a014de` (2026-11-16) and the work plan derived from it. Written to be handed to
implementing agents one track at a time: each track in [Tracks](#tracks) is a self-contained brief with
its own files, steps, tests and gates.

Priorities, in order: **speed of the running code**, **offline testability** (every decision callable
with plain inputs, no simulator), **clear typed objects**, **no bloat and no over-importing**, **code a
person reads without help** (no narration in comments).

What was read in full for this audit: both drivers (`eval.py`, `shared_eval.py`), both environments
(`environments/env.py`, `sim/bimanual/env.py`), `rollout.py`, the scoring entry points
(`task_progression.py`, `bimanual/rubric.py` to line 330, `object_snapshot.py`), `droid_control.py`,
`manipulator.py`, `inference/chunks.py`, `config/perf.py`, `sim/arrays.py`, the core of
`sim/scene_builder.py`, the head of the expert package, and the test harness. Everything else was
measured with AST scripts (imports, sizes, signatures) and is marked **candidate** where a claim rests
on a signature rather than on reading the body. An implementer confirms a candidate before acting on it.

## Baseline

| Measure (tracked `realm/` + `examples/`, 206 files, 37,908 lines) | Value |
|---|---|
| Comment lines / docstring lines | 1,976 / 4,497 (17% of all lines) |
| Function-level `import` statements | 787 (367 of `realm.*`, 292 of heavy third-party, 47 of `numpy`, 35 stdlib) |
| ... of which `pxr` 88, `scipy.spatial.transform` 32, `isaaclab.sim` 32, `torch` 24 | |
| Functions of 80 lines or more | 31 (longest: `eval.evaluate` 243 lines / 31 parameters) |
| `os.environ` reads outside `realm/config/` | 39 in 18 files |
| `--perf` switches that select a second implementation of the same computation | 14 (`config/perf.py`) |
| Test files / lines | 152 / 24,683; 102 host pytest files, each run as its own subprocess by `run_suite.py` |
| `uv run make check` at `6a014de` | clean, 103 of 103 PASS; 10 min 39 s wall on a login node, partly sharing it with a coverage run (the `run_suite.py` docstring says about 10 s). T0 re-times it alone and against one-process `make test-fast` |
| Ruff configuration | `.ruff.toml`: `select = ["F"]`, `exclude = [".claude"]` (T0 folded it into `pyproject.toml`) |
| Host-test line coverage of `realm/` | not measured; T0 step 3 produces the baseline |

Worst files per measure:

- Function-level imports: `sim/scene_builder.py` 42, `sim/backgrounds.py` 38, `expert/droid.py` 36,
  `sim/mass.py` 27, `sim/objects.py` 24, `sim/spawn_normalize.py` 24, `sim/shared_backend.py` 23,
  `sim/colliders/author.py` 21, `eval.py` 20, `sim/bimanual/env.py` 19, `sim/articulation.py` 18,
  `sim/colliders/geometry.py` 16 (a pure numpy module that imports numpy inside its functions).
- Comment + docstring share: `config/shared.py` 46%, `sim/newton_cfg.py` 44%, `sim/colliders/ladder.py`
  40%, `sim/launcher.py` 35%, `sim/shared_backend.py` 33%, `sim/layout.py` 30%, `placement.py` 29%,
  `environments/predicates.py` 29%.
- Largest classes: `DroidExpert` 764 lines / 35 methods, `Rubric` 515 / 51, `MotionMixin` 503 / 24,
  `RealmEnv` 447 / 21, `YamExpert` 428 / 25, `TaskEnv` 405 / 17 (+ three mixins, 663 more lines).

## Findings

### F1. Two drivers implement one episode loop twice

`eval.py:293-470` (DROID) and `shared_eval.py:218-351` (shared) both do: plan, journal, build or reuse
the scene, reset, refill chunks, step, render on schedule, score, record trajectories and video, build
the result row, save. They share `RenderSchedule`, `prepare_cell`, `save_results` and `EpisodeMetrics`,
and nothing else:

- DROID keeps one Python object per env per concern (`Rollout`, `RolloutMetrics`, `EnvView`,
  `Observation.member(i)`); the shared loop keeps arrays over envs (`TrajectoryBuffer`, `done`, `blown`).
- `RolloutMetrics` (`rollout.py:114`) wraps a one-env `EpisodeMetrics` behind eight forwarding properties.
- Result rows are built twice (`rollout.build_result_entry`, `shared_eval.py:320-341`), plan lines
  twice (`eval.rollout_plan_line`, `realm_logging.bimanual_plan_line`).
- The non-finite-physics guard exists only in the shared loop (`shared_eval.py:264-271`).
- `evaluate` takes 31 parameters on DROID and 28 on the shared engine, forwarded by name through
  `_evaluate_shared_engine` (`eval.py:127-153, 202-210`).
- Neither loop can be run without a simulator, so the wave/resume/finish logic has no direct test.

### F2. Scoring runs per env in Python on the default path

- DROID, every control step: `_read_states` builds `num_envs` `EnvState` objects, each with two dicts
  (`env.py:511-527`); `ObjectStateReader.read` builds one `ObjectState` per object per env
  (`object_snapshot.py:80-88`); one `TaskProgression.update` per env (`env.py:276`). The arrays these
  are built from are already batched.
- Shared: `Rubric` has three evaluation paths (`_update_scalar`, `_check_pending_scalar`,
  `_check_batch`; `rubric.py:193-330`). The batched one runs only under `--perf vectorized_scoring`;
  the default loops over envs and stages.
- The two engines share the predicates (`environments/predicates.py`) but not the ladder: stage
  dispatch, hold counts, "first incomplete stage stops", lift-needs-grasp are implemented in both
  `TaskProgression` (32 methods) and `Rubric` (51 methods).
- `Rubric` takes the whole `TaskEnv` and reads 26 distinct attributes of it; it cannot be constructed
  without one. `shared_eval.py:283` reads `env.rubric._cache["fingers"]`.

### F3. Pure logic and simulator calls share files, which is what the 787 lazy imports are

AGENTS.md allows module-scope simulator imports in `realm/sim/*`, but host tests and tooling import about 40 of
those modules for the pure functions inside them (`realm.sim.scene_builder` 18 times,
`realm.sim.colliders` 27, `realm.sim.presets` 24). So every simulator import in a mixed file had to move
into a function body. `sim/bimanual/env.py` already shows the other arrangement: `isaaclab` and `torch`
at module scope in a file only ever imported after launch.

The remaining lazy imports are of three kinds: `realm.*` imports deferred out of habit or to dodge an
import cycle (367), `scipy` / `numpy` deferred in host modules where both are always installed (79), and
a small legitimate set (optional transports such as `openpi_client`, `casadi`, `mujoco`; the Kit boot
order in the launchers).

### F4. Objects are implicit

- `TaskEnv(SceneMixin, ObjectsMixin, PhysicsMixin)`: the mixins communicate through the roughly 70
  attributes assigned in `env.py`, most of them in a 174-line `__init__` whose statement order is the contract (`sim/bimanual/env.py:45-218`).
- The shared engine's scene objects are `info` dicts with 23 distinct keys read across 12 files
  (`info["key"]`, `["kind"]`, `["spec"]`, `["articulated"]`, `["droid_object"]`, ...); tasks, plans and
  episodes are dicts (`plan["episodes"]`, `plan["task"]`, `plan["configuration"]`, `spec["objects"]`).
  The DROID side has dataclasses for the same things (`environments/spec.py`).
- The `Manipulator` contract is a docstring; callers probe with `getattr(robot, "gripper", None)` (4
  places), `camera_outside` (2), `camera_photometry`, `floor_z`, `newton_substeps`, `waist`,
  `held_joint_positions`.
- `Expert(MotionMixin, GraspMixin)` drives the robot through an OmniGibson-shaped facade
  (`sim/bimanual/facade.py`; `core.py:18` takes `og, th`; `robot.links[...].get_position_orientation()`
  returning tensors). There are two `ArmIK` classes (`expert/ik.py:21`, `expert/yam.py:103`) and two
  `UsdChain` classes (`assets/usd_kinematics.py:70`, `expert/yam.py:51`).
- Policies: `ChunkClient` subclasses, a separate `UnifoLMClient`, and DROID's `InferenceClient` +
  adapters + `PolicyChunks`. `shared_eval.py:194, 249` branch on `isinstance(policy, ChunkClient)`;
  `make_policy` is an if-chain (`shared_eval.py:34-64`).

### F5. Settings are read where they are used

`config/engine.py` (`EngineSettings`) and `config/bimanual.py` (knob groups) are the right pattern and
cover most knobs. Still read in place: `sim/cameras.py:61-195` (4 variables), `sim/colliders/ladder.py:71-102`
(4), `sim/camera_stream.py:23`, `sim/shared_backend.py:148`, `sim/shared_scene.py:55`,
`robots/definition.py:210-215`, `assets/catalog.py:193-198`, `inference/bimanual/airoa0_client.py:162-228`,
`unifolm_client.py:120`, `expert/droid.py:107`, `expert/prims_reorient.py:322`. `Manipulator.knobs`
defaults to `BimanualKnobs.from_env` at construction (`manipulator.py:34`), and
`Manipulator.gripper_physics_hz` asks the launcher which backend is active (`manipulator.py:49`).
`evaluation_cli.py:209` writes `REALM_FULL_RES` into the environment to pass an argument to
`sim/cameras.py`.

### F6. Duplicated helpers

Rotation helpers are defined in at least twelve places: `geometry.py`, `sim/frames.py`,
`sim/newton_math.py:18`, `sim/mass.py:88`, `sim/arrays.py:48-57`, `sim/bimanual/facade.py:19`,
`environments/rest_poses.py:381`, `resting.py:76`, `spec.py:44`, `env.py:71`, `predicates.py:187`,
`perturbations/_helpers.py:24-68`, `expert/geometry.py:7`, `expert/prims_reorient.py:527, 556`.
`perturbations/_helpers.py` (639 lines, 49 functions) holds rotations, footprints, layout legalisation,
robot clearance, nouns and spec construction together. Camera post-processing (crop, fisheye mask,
photometry, augmentation, blank check) is written once in `RealmEnv._render` (`env.py:387-408`) and
again in `TaskEnv.images` (`sim/bimanual/env.py:268-298`).

### F7. Hot-path costs found by reading (unmeasured unless a number is given)

Per control step unless noted. Measure on Newton + OVRTX with cameras, render on demand, before and
after; nothing here is a claim of a speed-up.

| # | Where | Cost |
|---|---|---|
| a | `env.py:511-527`, `object_snapshot.py:80-88`, `env.py:276` | F2: per-env Python objects and ladders (DROID) |
| b | `rubric.py:217-242` | F2: per-env, per-stage Python on the default path (shared) |
| c | `droid_control.py:139-153`, every physics substep | device-to-host read, CPU MuJoCo RNE, host-to-device write. Measured: 3.5 ms per call, 48 s of the DROID Newton profile against 14 s of physics ([Status](Status.md)) |
| d | `env.py:255`, `env.py:284` | Python list comprehension over envs building a tensor / array for the gripper |
| e | `env.py:388-392`, `sim/bimanual/env.py:281` | one host transfer per camera per render; `images.max()` scans the whole batch to guess the dtype |
| f | `eval.py:425` | every active rollout is observed and sliced (`obs.member(i)`, image extraction) every step, also on steps with no policy query |
| g | `sim/bimanual/env.py:259` | `default_joint_pos.clone()` plus a host-to-device upload per step in `joint_targets` |
| h | `shared_eval.py:260, 270` | `dict(obs, state=...)` copies per step |

### F8. Test harness

- No `conftest.py` and no pytest configuration. 16 files named `tests/test_*.py` are simulator drivers
  with no test functions, which is why `pytest tests/` is forbidden.
- Tier 1 starts one Python process per test file (102 for pytest files).
- `tests/_fake_isaaclab.py` (51 lines) fakes cfg classes only. There is no fake scene, articulation,
  sensor or camera, so no logic in either environment class is reachable from a host test.
- Nothing measures which logic has no host test (no coverage tool in the dev group).

## Design rules

Every track applies these. T0 turns the countable ones into a ratchet test.

1. **Core and shell.** A file is either *core* (numpy, dataclasses, stdlib; importable on the host; no
   simulator import anywhere in it, including inside functions) or *shell* (imports `isaaclab`, `torch`,
   `warp`, `pxr` at module scope; contains no branching logic beyond what the simulator call needs). A
   shell is imported only by other shells and, lazily, at one named place per driver after launch
   (`eval._import_stack` is that place for DROID). Host tests import cores only.
2. **Imports at module scope.** Allowed inside a function: the driver's single post-launch import of its
   shell stack; an optional third-party transport (`openpi_client`, `casadi`, `mujoco`, `moviepy`); the
   launchers' Kit boot order. An import cycle is fixed by moving the shared piece down, not by deferring.
3. **Typed values across module boundaries.** Frozen dataclasses (or `NamedTuple`) for anything two
   modules exchange. Dicts exist at the YAML / JSON edge and are converted once, with a `to_dict` that
   reproduces the journalled bytes. More than six parameters means a missing dataclass.
4. **One implementation per concern for both engines** (predicates already; extend to the ladder, the
   wave loop, metrics, result rows, camera post-processing, the policy interface).
5. **Settings enter once.** The CLI or launcher builds typed settings (`EngineSettings`, knob groups, a
   new `RenderSettings`) from arguments and environment; everything below takes them as arguments. No
   `os.environ` outside `realm/config/`, the launchers and `robots/ik_worker.py`.
6. **One runtime path.** A `--perf` switch that is bit-identical or accepted becomes the only
   implementation and the slower twin is deleted; a reference implementation needed for a test lives in
   `tests/`. A switch that is not accepted stays off and is listed in T9, not half-maintained.
7. **Comments state a constraint the code cannot.** One-line docstrings. Removed: history ("1.x did",
   "as before", dates), measurements and anecdotes (they go to `wiki/archive/`), restatements of the next
   line, banner separators. Kept: Isaac Lab `file:line` citations and `VERIFY-IN-CONTAINER` (AGENTS.md
   requires them), units, frame and quaternion-order statements, bit-identity warnings.
8. **Size.** Functions under about 60 lines; a class owns one thing and can be built in a test from plain
   values.

Constraints that hold throughout (AGENTS.md): serialized plans, RNG draw order and candidate order are
unchanged; `tests/golden/*` is never regenerated by these tracks; PhysX + Kit behaviour is frozen; no
asset file is edited; host modules stay valid Python 3.9; no `VERSION` bump. A float computed by a
different expression is a behaviour change: move code verbatim, and do not replace `scipy` rotations
with hand-written numpy on any path that feeds a plan or a score (`object_snapshot.py:67` documents a
one-ULP difference between batch and scalar `apply`).

## Target structure

Paths relative to `realm/`. Existing public entry points (`eval.evaluate`, `bimanual_eval.evaluate`,
the CLI) stay where they are and become thin.

| Concern | Core (host) | Shell (simulator) |
|---|---|---|
| Run configuration | `run_config.py`: `RunConfig`, `CameraSetup`, `PolicyConfig` (frozen) | - |
| Wave loop | `wave.py`: `run_wave(env, policy, config, sinks)` on arrays; `WaveEnv` protocol; `StepResult` | - |
| Metrics, rows | `metrics.py`: `EpisodeMetrics` (N envs), one `result_row` builder | - |
| Scoring | `environments/scoring.py`: `Snapshot` (struct of arrays), `StageLadder`, stage tables for DROID and shared | snapshot readers in each env |
| DROID env | `environments/env_logic.py`: action mapping, gripper slew, reset sequence as data, snapshot assembly | `environments/env.py`: `RealmEnv` holding `SceneHandles` |
| Shared env | `sim/bimanual/decisions.py` (exists, grows), `scene_plan.py`: `SceneObject`, table/floor/room decisions | `sim/bimanual/{builder,env,objects,physics}.py` as composed classes |
| Camera post | `sim/image_post.py`: one chain for both engines | camera read in each env |
| Scene build (DROID) | `sim/scene_plan.py`, `sim/layout.py`, `sim/background_plan.py`, `sim/mass_rule.py`, `sim/spawn_rules.py` | `sim/scene_builder.py`, `backgrounds.py`, `mass.py`, `objects.py`, `spawn_normalize.py`, `articulation.py` |
| Rotations | `geometry.py`: the single home; order (`xyzw` / `wxyz`) in every name | `sim/arrays.py` keeps the Isaac Lab boundary conversions |
| Planning | `environments/{footprints,legalize}.py` split out of `perturbations/_helpers.py`; `PlanRequest`; shared `TaskSpec` / `EpisodePlan` | - |
| Robots | `robots/manipulator.py`: complete `Manipulator` with defaults for every optional member | `articulation_cfg` bodies |
| Policies | `inference/policy.py`: `Policy` protocol + registry keyed `(family, model_type)` | transports |

`WaveEnv` (what both environments expose to the one loop):

```python
class StepResult(NamedTuple):
    obs: Obs | None          # None when the step was not rendered
    stages: np.ndarray       # (N, K) bool, stage k passed
    success: np.ndarray      # (N,) bool

class WaveEnv(Protocol):
    num_envs: int
    control_hz: float
    stage_names: tuple[str, ...]
    def reset(self) -> Obs: ...
    def step(self, actions: np.ndarray, render: bool, passes: int) -> StepResult: ...
    def object_poses(self) -> list[dict]: ...
    def collision_flags(self) -> np.ndarray | None: ...    # (N, 2) self, environment
    def close(self) -> None: ...
```

## Tracks

Nine tracks (T1 is split in two; there is no T7: the expert package is out of scope, see
[Not planned](#not-planned)). Files listed under **Owns** are edited only by that track while it is open; this is what
lets them run in parallel. Shared files (`AGENTS.md`, `wiki/Architecture.md`, `tests/run_suite.py`,
`config/shared.py`) are touched append-only, under the track's own marker in `run_suite.py` (T0 adds the
markers).

| Wave | Tracks (parallel within a wave) | GPU needed |
|---|---|---|
| 0 | T0 | no |
| 1 | T1a, T2, T4, T5, T6 | T4 and T6: one smoke per preset at the end |
| 2 | T3, T1b | smoke + determinism per embodiment |
| 3 | T8 (per package), T9 | T9: A/B per switch |

Gate for every track, before merge:

- `uv run make check` green; `git diff --stat main -- tests/golden` empty.
- The ratchet (T0) does not rise for any file the track owns, and falls by the amount the track states.
- Each new core function has a host test registered in `tests/run_suite.py`.
- A track that moves or reorders a simulator call lists the calls moved, keeps their Isaac Lab
  `file:line` citation, and records the tier-2 command it ran (or owes) per
  [Verification](Verification-Protocol.md), from a frozen worktree inside a held L40S allocation.
- The review states plan / result impact ("none" is the expected answer for T0-T8).

### T0. Guard rails (one agent, merges first)

**Owns:** `tests/conftest.py` (new), `tests/test_quality_ratchet.py` (new), `tests/golden/quality_baseline.json`
(new), `tests/fakes/` (new), `pyproject.toml`, `Makefile`, marker comments in `tests/run_suite.py`.

1. `tests/conftest.py` with `collect_ignore` built from `run_suite.SUITE` (every entry that is not a
   local pytest file), so `pytest tests/` collects only host tests and is safe. Add `make test-fast`
   (one pytest process over `tests/`) for the edit loop; `make check` and its evidence format are unchanged.
2. `tests/test_quality_ratchet.py`: an AST pass over `realm/` producing, per file: function-level
   imports (split into allowed per rule 2 and not), simulator imports in files not declared shells,
   `os.environ` reads outside the allowed files, functions over 80 lines, functions with more than 8
   parameters. It fails when any count exceeds `tests/golden/quality_baseline.json`. Lower counts pass;
   only the integrator rewrites the baseline, after each wave. The shell list is a literal in the test.
3. Coverage: add `coverage` to the dev group and `make coverage` (host pytest files in one process,
   `--source=realm`); commit the per-module table to `tests/golden/coverage_baseline.txt`. Tracks report
   the before / after line for the modules they own.
4. `tests/fakes/`: move `_fake_isaaclab.py`, `_fake_catalog.py`, `_franka.py` here and add the
   fakes later tracks need, each a few dozen lines of numpy:
   `FakeWaveEnv` (scripted `StepResult`s for T1), `FakeArticulation` / `FakeSensor` / `FakeCamera`
   (objects exposing `.data.<field>.torch`-shaped numpy arrays for T2 / T3).
5. `[tool.ruff]` in `pyproject.toml`: the `.ruff.toml` rule set (`F`, exclude `.claude`) moved there and
   `.ruff.toml` deleted (two config files shadow each other), plus `PLC0415` (import outside top level) for
   `realm/` only, with per-file ignores equal to today's offenders, one line per file, so new code is held to
   rule 2 from day one. No reformatting, no import sorting.

**Done when:** `pytest tests/` passes on the host; the ratchet passes at the baseline numbers in this
document; `make coverage` prints the table.

### T1a. Run configuration and driver characterisation (no simulator)

**Owns:** `realm/run_config.py` (new), `realm/evaluation_cli.py`, `realm/metrics.py`, `realm/rollout.py`
(result-row and metrics parts), `realm/realm_logging.py` (plan-line builders), `tests/test_driver_replay.py` (new).

1. Characterisation first: `tests/test_driver_replay.py` runs **today's** `eval.evaluate` and
   `bimanual_eval.evaluate` end to end on the host with the debug policy and a fake environment
   substituted at the existing seams (`eval._import_stack`; `realm.sim.bimanual.env.TaskEnv` and
   `launcher.active_backend`), over: one wave, two waves, a partial last wave, resume after a committed
   prefix, an env finishing early, an env going non-finite (shared). It pins the report CSV, the plan
   JSONL and the trajectory arrays. If a seam is missing, add the smallest injection point and say so.
   This test is the gate for T1b and stays afterwards.
2. `RunConfig` (frozen; nested `CameraSetup`, `PolicyConfig`, `RenderConfig`) built by
   `evaluation_cli.evaluate_kwargs`; `evaluate(**kwargs)` keeps working by building a `RunConfig` from
   them, so every caller and script is unaffected. The resume identity dict is `RunConfig.identity()`
   and must equal today's dict key for key (test).
3. One `result_row` builder and one plan-line builder used by both drivers, fed by `EpisodeMetrics` for
   N envs. `RolloutMetrics` loses its eight forwarding properties; DROID's per-env lists become rows of
   a `TrajectoryBuffer`.
4. `REALM_FULL_RES` stops travelling through the environment (`evaluation_cli.py:209`): it becomes a
   `RenderConfig` field (coordinate the reader in `sim/cameras.py` with T4).

**Done when:** replay test green before and after; `evaluate` signatures unchanged for callers;
ratchet: `eval.evaluate` and `bimanual_eval.evaluate` under 8 parameters internally.

### T1b. One wave loop (after T2 and T3)

**Owns:** `realm/wave.py` (new), `realm/eval.py`, `realm/shared_eval.py`, `realm/rollout.py` (rest).

1. `wave.run_wave(env: WaveEnv, policy: Policy, config, sinks)`: the shared loop's array form
   (`bimanual_eval._run_wave`) generalised with DROID's differences as data, not branches: terminal
   steps (`TERMINAL_STEPS` vs 1), release-is-not-a-drop, gripper binarisation, the video tiling, the
   request builder. The non-finite guard applies to both.
2. `eval.evaluate` and `bimanual_eval.evaluate` reduce to: build `RunConfig`, plan and journal, obtain
   an env (build / reuse rule stays per engine), call `run_wave`, save. `Rollout`, `EnvView` and
   `Observation.member` go where nothing reads them. The DROID expert reads `EnvView` (`expert/droid.py:96`)
   and is out of scope, so `EnvView` and whatever else `realm/expert/` uses keep their current interface.
3. F7f: observe and slice images only on query steps and film steps; state is recorded every step.

**Gates:** `tests/test_driver_replay.py` byte-identical; `tests/test_determinism.py` for DROID and G1D on
both presets; one smoke per embodiment. `env.step` keeps its return type: `DroidWave` / `SharedWave`
adapt each env to `WaveEnv`. The loop changes what is read per step, so this track needs the GPU.

### T2. One scorer, vectorised (no simulator for the refactor)

**Owns:** `realm/environments/scoring.py` (new), `task_progression.py`, `predicates.py`,
`bimanual/rubric.py`, `object_snapshot.py`, `environments/spec.py` (`EnvState`, `ObjectState` only),
`tests/test_scoring_*.py`.

1. `Snapshot`: a frozen struct of arrays for N envs (object centres, quaternions, AABB low / high, joint
   positions, finger points, per-finger contact flags, robot / target contact, EE pose). Both engines
   fill the same type. `ObjectStateReader.read` returns its arrays directly instead of N dicts of
   `ObjectState`; `EnvState` becomes a row view of `Snapshot` for the callers that still want one env.
2. `StageLadder(stage_names, holds, lift_requires_grasp)`: the mechanics only, on `(N, K)` arrays:
   hold counters, first-incomplete rule, done matrix, progression fraction, reset, reference capture.
   No predicate knows about it.
3. Stage tables: `{stage name: fn(snapshot, reference, options) -> (N,) bool}`, one per engine: the
   predicates are shared, but the inputs differ (DROID: finger force + gripper closure, env-frame AABB
   centres; shared: per-link contact columns, world-frame root poses), so the engines keep two input
   adapters; unifying them would change one engine's scoring inputs. Every entry calls
   `environments/predicates.py`. `Rubric._check_batch` (`rubric.py:276-330`) is the starting point: it
   is already this, as an if-chain.
4. `TaskProgression` and `Rubric` become thin: build the table and the ladder for a task, hold the
   reference. `Rubric(env)` becomes `Rubric(task_spec, robot_facts, object_facts)`; whatever it read
   from the env arrives in `Snapshot`. `bimanual_eval` stops reading `rubric._cache`.
5. Equivalence tests before deleting anything: old scalar path vs new ladder on random snapshots and on
   random stage sequences (holds, regressions, LIFT without grasp), for every task type of both engines,
   exact equality. Then delete `_update_scalar`, `_check_pending_scalar`, `_check_scalar`, the per-env
   `TaskProgression` loop, and the `BATCH_STATUS_STAGES` special case.
6. `--perf vectorized_scoring` then selects only the packed device read (`cache_object_poses`), which is
   T9's decision; the predicates are batched for everyone.

**Risk:** scores must not change. Two known traps: scalar vs batch `scipy` rotation rounding
(`object_snapshot.py:67`; keep the existing per-row call where it is documented), and the debug trace
(`rubric_trace`), which reads the scalar path: re-express it on the arrays or drop it with the
maintainer's agreement. **GPU:** none for steps 1-5; the env-side change is consumed by T1b / T3.

### T3. Shared environment as composed objects (after T2, T6)

**Owns:** `realm/sim/bimanual/*` except `facade.py` (expert, out of scope), `realm/sim/image_post.py` (new).

1. `SceneObject` (frozen dataclass) replaces the `info` dict: the 23 keys become fields; articulated
   and DROID-twin extras become optional sub-records.
2. (Moved to T3b, Wave 3, after Wave 2 is merged: first the source-pinning tests become behaviour tests,
   then the split.) Split construction from running. `build_scene(task, robot, plan, backend, config) -> SceneHandles`
   (the shell that today is `TaskEnv.__init__` lines 107-216 plus `SceneMixin`) and
   `TaskEnv.compose(handles, scorer, perturber)` with `reset / step / obs / close`. `TaskEnv.__init__` keeps
   its signature (the expert, the drivers and tooling call `TaskEnv(spec, robot=..., ...)`) as a thin adapter
   that only builds the setup, the handles and the scorer and calls the same attach as `compose`. Objects, physics edits and
   fluid become collaborators that hold `handles`, not mixins: `ObjectPoses` (cache + torso / env frame
   conversion + AABBs), `PhysicsEdits` (capture / apply plan, belt, pads, min link mass), `Fluid`.
3. Every decision still inside the constructor moves to `decisions.py` or `scene_plan.py` as a function
   of plain values with a test: table / floor heights (`env.py:110-116`), device choice for PhysX pours
   (`env.py:120-123`), room spacing (`env.py:149-158`), ground per env or shared (`scene.py:49-56`),
   which stage prims get which segmentation label (`env.py:173-179`).
4. `sim/image_post.py`: one pure function `post_process(frames, crop, outside, photometry, gain, aug)`
   used by `TaskEnv.images` and `RealmEnv._render` (coordinate the DROID call site with T1b), tested on
   dummy frames against both current chains. Dtype is known from the sensor once, not from
   `images.max()` per frame.
5. Hoist the 128 function-level imports in `sim/bimanual/`; after the split each file is a shell or a core.
6. `TaskEnv` implements `WaveEnv`.

**Gates:** `tests/test_bimanual*.py`, `test_shared_control.py`, `test_step_order.py` (the `finish_spawn`
and reset order is pinned there; keep statement order inside the builder identical and say so);
tier 2: `test_bimanual_smoke`, `test_yam_smoke`, `test_determinism` for G1D and YAM on both presets.

### T4. DROID simulator layer: core / shell split

**Owns:** `realm/sim/*.py` and `realm/sim/colliders/` (not `sim/bimanual/`), `realm/config/engine.py`.

Mechanical, file by file, code moved verbatim. For each mixed file: functions that take and return
plain values go to the core file; functions that touch a stage, cfg class or tensor stay in the shell,
whose simulator imports move to module scope.

The table lists, per file, the top-level functions that import no simulator module themselves or through
a callee in the same file (AST pass at `6a014de`). That is necessary, not sufficient: a function that
receives a stage, prim, tensor or `SceneHandles` (`drop_room_prims`, `hold_robot`,
`apply_physics_overrides`, `capture_physics_baseline`, `hidden_physics.apply`) stays in the shell.

| File | Shell fns | Core candidates |
|---|---|---|
| `scene_builder.py` | 18 | `instance_env_map`, `nearest_env_ids`, `newton_world_error`, `planned_aabb`, `resolve_definition`, `spawn_lifts`, `target_root_poses`, `world_strategy` |
| `backgrounds.py` | 13 | `background_of`, `validate_background`, `is_hdr`, `hdri_intensity`, `room_ray_depth`, `wall_layout`, `room_key`, `room_pose`, `room_work_point`, `light_irradiance`, `work_light_radiance` |
| `mass.py` | 12 | `inertia_problems`, `geometric_mass_properties`, `kept_com`, `summarise_body`, `part_weight`, `part_mass_geometry`, `mass_shares`, `mass_changed`, `mass_note` |
| `spawn_normalize.py` | 11 | `needs_bake`, `primitive_points`, `zero_range`, `carries_simready_variants`, `spawn_log_lines` |
| `objects.py` | 17 | `cylinder_dims`, `init_joint_q`, `usd_path_of`, pose helpers |
| `cameras.py` | 3 | everything but the cfg / spawn builders: sizes, fisheye mask and photometry, colour transforms, `jpeg_roundtrip`, masks, blank checks |
| `newton_cfg.py` | 5 | `newton_substeps`, `mjwarp_overrides`, `mjwarp_solver_fields`, `droid_newton_fields`, `newton_collision_decimation`, `newton_triangle_pairs` |
| `newton_setup.py` | 3 | `timeconst`, `droid_tuning`, `shared_tuning`, `equality_labels`, `gripper_pad_column` |
| `presets.py` | 3 | the resolvers and validators; only the three cfg builders are shell |
| `render_cfg.py` | 2 | `ovrtx_product_settings`, `ovrtx_ambient`, `rtx_render_mode_settings` |
| `colliders/author.py` | 14 | log-line builders, `is_static_spawn` |
| `colliders/newton_coacd.py` | 1 | `piece_volume`, `decomposition_cap`, `merge_pieces` |
| `articulation.py`, `lights.py`, `contacts.py`, `materials.py`, `droid_support.py` | all but 1-4 | shell; hoist imports |
| `layout.py`, `frames.py`, `colliders/geometry.py`, `colliders/ladder.py` | 0 | already core: hoist the lazy numpy / scipy imports (16 in `geometry.py`) |

Then:

1. Host tests that import a shell for a core function are repointed to the core. Host tests that
   exercise a shell through `monkeypatch`ed fake modules (e.g. `test_host_contracts.py:188`) keep working
   because the shell is imported inside the test after the fakes are installed; note each such test.
2. Rule 5 for this layer: `REALM_RENDER_SCALE`, `REALM_FULL_RES`, `REALM_CAMERA_PHOTOMETRY`,
   `REALM_CAMERA_JPEG`, `REALM_CAMERA_STREAM`, the four `REALM_COLLIDER_*` / depth variables in
   `ladder.py`, `BIMAN_NEWTON_SUBSTEPS`, `BIMAN_GROUND` become fields of `EngineSettings` or a sibling
   `RenderSettings`, read by `from_env` once and passed down. `launcher.report_engine_settings` already
   prints unowned variables; the list of those shrinks to none.
3. Long functions: `build_scene_cfg` (107 lines) and `_populate_scene` (110) are sequences of
   independent steps (ground and lights, backdrop, robot and support, objects, cameras, contacts; then
   reset, id lookup, per-object handles). Split along those steps without reordering any simulator call;
   `test_step_order.py` must stay green untouched.
4. `colliders/__init__.py` re-exports through `__getattr__`: replace with explicit imports of the core
   names; shells are imported by path.

**Expected ratchet:** function-level imports in `realm/sim` (non-bimanual, with `colliders/`) from 320 to under 20.
**Gates:** G0 goldens untouched; tier 2 once at the end: `test_env_smoke` and one twin on `newton` and
`physx` (module import order relative to Kit start is the thing a host test cannot see).

### T5. Planning layer

**Owns:** `realm/environments/*.py` except those owned by T2, `realm/environments/perturbations/`,
`realm/environments/bimanual/{planner,perturbations,tasks,twins,semantic,capabilities,coverage}.py`,
`realm/placement.py`, `realm/geometry.py`.

1. Split `perturbations/_helpers.py` by responsibility, code verbatim: rotations to `geometry.py`;
   `footprints.py` (`_surface`, `_half_footprint`, `env_extent`, tops, `footprints`, `crossing`,
   `leaves_support`); `legalize.py` (`move_to_nearest_free`, `keep_on_support`, `separate_solids`,
   `pinch_pairs`, `separate_light_bodies`, `clear_robot`, `robot_overlap`), which `layout_rules.py`
   already fronts; noun helpers to `assets/nouns.py`; `spec_from_entry`, `object_cfgs`,
   `apply_cfg_positions` next to `planner.object_from_cfg`. Each perturbation module then imports what
   it uses by name.
2. `geometry.py` becomes the one rotation module. Fold in a duplicate only when the two bodies are the
   same expression; where they differ (different `scipy` call, different order of operations) keep both
   under distinct names and list them in the review. Plan hashes are the judge:
   `tests/test_plan_golden.py` must pass without touching `tests/golden/plan_hashes.json`.
3. `PlanRequest` (frozen) replaces the 14 parameters of `planner.build_plan` and the 12 that
   `eval._replay_completed_waves` forwards; `build_env_spec` (8) takes the same object.
4. Shared-engine plans as types: `TaskSpec`, `SharedObject`, `EpisodePlan`, `SharedPlan` with
   `from_dict` / `to_dict`. Round-trip test: for every task under `config/tasks/bimanual/` and every
   perturbation, `to_dict` of the built plan serialises to the same JSON bytes as today. Consumers move
   from `plan["episodes"][i]["run_id"]` to attributes (T3 and T1b consume; until they merge, `SharedPlan`
   also supports `__getitem__` and that shim is deleted in wave 3).
5. Plan-time speed: profile one `build_plan` per engine with `cProfile` on the host and act only on what
   the profile shows (repeated YAML reads, catalogue scans, `copy.deepcopy` of specs are the suspects;
   `config/io.load_yaml` deliberately returns fresh containers, so cache the parsed text or the frozen
   result, not the mutable dict).
6. Module-scope work at import: `task_progression.py:35` and `rubric.py:35` read YAML on import. Make
   them lazy `functools.lru_cache` loaders (coordinate with T2, which owns those files).

**GPU:** none. **Risk:** plan hashes; run `uv run python -m realm validate` and the plan goldens after
every step, not only at the end.

### T6. Robots, policies, remaining settings

**Owns:** `realm/robots/*`, `realm/inference/*`, `realm/config/bimanual.py`, `realm/policy_conventions.py`.

1. `Manipulator` declares every member a caller probes for, with a default: `gripper = None`,
   `camera_outside = {}`, `camera_photometry = {}`, `floor_z = None`, `held_joint_positions`, `waist`,
   `newton_substeps`. Then delete the `getattr(robot, ..., default)` probes (11 sites; T3 deletes the
   ones in `sim/bimanual/`). Abstract members raise `NotImplementedError` in the base so a new robot
   fails at construction, and `tests/test_shared_control.py` gains a loop asserting every `ROBOTS` entry
   provides the full contract.
2. `Manipulator.knobs` is passed in (`ROBOTS[name](knobs=...)`), defaulting to `BimanualKnobs()` (the
   benchmark values), not `from_env`. The CLI / launcher is the one caller of `from_env`.
   `gripper_physics_hz(default, family, settings)` takes the engine family instead of importing the launcher.
3. `Gripper` (27 methods, **candidate**): its drive, material, mount and camera groups look separable
   into `GripperDrive`, `GripperCamera` records plus the USD-editing shell (`configure`, `_materials`).
   Read first; split only if the groups do not share state.
4. `g1_spec.py` (433 lines, **candidate**): separate the data (names, poses, fitted dynamics) from
   `UrdfKinematics`; the kinematics class joins `assets/usd_kinematics.py` if it is the same computation
   (nothing moves into or out of `realm/expert/`).
5. Policies: `inference/policy.py` with a `Policy` protocol (`reset`, `act(obs, active, hold)`,
   `steps_to_query`, `close`) and a registry `{(family, model_type): factory}` replacing
   `bimanual_eval.make_policy` and `inference/client.ADAPTERS`. `UnifoLMClient` implements the protocol,
   which removes the `isinstance` branches in the driver. Request building and action parsing stay pure
   functions (`openpi_g1.py`, `openpi_yam.py`, `yamlab.py` already are); extend
   `tests/test_inference_contracts.py` to every registry entry with a fake transport.
6. Client environment reads (`REALM_A0_READY_X/Y`, `REALM_A0_TRACE`, `UNIFOLM_DUMP`) become constructor
   arguments set by the registry factory from settings.
7. `robots/definition.py:210-215` and `assets/catalog.py:193-198` read the same three path variables in
   two places: one `Paths` record in `realm/paths.py`.

**Gates:** `test_robot_definition_parity`, `test_shared_control`, `test_yam`, `test_unitree`,
`test_grippers`, `test_inference_contracts`, plan goldens (robot provenance is hashed). **GPU:** one
smoke per embodiment at the end; a live-server check is owed for any client whose transport code moved.

### T4b. Remaining DROID simulator imports (Wave 2, after T1b and T3)

**Owns:** `realm/sim/*.py` (not `sim/bimanual/`), `realm/sim/colliders/*`, `tests/test_step_order.py`,
`tests/test_newton_setup.py`, T4's re-import scaffolding and T5's `perturbations/_helpers.py` re-export module.
Hoist what can be hoisted once `environments/env.py` is no longer host-imported; remove T4's re-export
scaffolding and T5's `_helpers.py`; tests patch module attributes, not lazy imports. Stop on any hoist that
changes import order before Kit starts. Result: 172 -> 159; the premise that only env.py kept the shells
host-imported was false (`eval.py` imports `scene_builder` inside `evaluate()`; launcher and backend reach
`presets` / `spawn_normalize` before Kit starts), so the rest is T4c.
**Gates:** `make check`; tier 2 `make test-smoke` on both presets and `--level scenes` / `scenes_newton`.

### T4c. Shell or core, honestly (Wave 3, parallel with T3b)

**Owns:** as T4b. In this order, each its own commit with its host test: (a) scene handle records and
`eval`'s body counting become cores so `eval.py` imports no shell outside `_import_stack`; then
`scene_builder`, `objects`, `backgrounds`, `articulation`, `cameras`, `contacts`, `droid_support`, `materials`
hoist; host tests use the extracted cores, or one shared fixture installs the fakes before importing a
shell. (b) Pure, already host-tested parts of `newton_worlds`, `physx_worlds`, `newton_midphase`,
`g1_dynamics`, `newton_depth_cap`, `newton_velocity_limit` become cores; the rest is a shell. (c) `presets`,
`newton_cfg`, `render_cfg`, `lights` are split only where the core is real; an import that must follow
`AppLauncher` stays deferred and goes on the ratchet's allowed list with the reason "pre-launch: imported
before AppLauncher by <chain>". No one-function files to satisfy a counter; the `spawn_normalize` /
`materials` cycle is broken by moving the shared pure piece to a core. Target: no unallowed deferred
imports in `realm/sim` outside `bimanual/`; allowed ones each with a one-line reason. Nothing imported
earlier relative to `AppLauncher` than today; the `finish_spawn` caller in `sim/shared_backend.py` moves in
T3b on T4c's request. **Gates:** as T4b.

### T8. Comment and docstring diet (per package, after its structural track merged)

**Owns:** whatever package its sub-agent is given; comments and docstrings only.

Apply rule 7. Start with the files in [Baseline](#baseline). Dated measurements and investigation
narrative that are not already in `wiki/` move to `wiki/archive/` under the page that owns the topic;
they are not deleted. Proof that nothing else changed: a script that compares `ast.dump` of every
touched file before and after with docstrings stripped; attach its output. Expected: comment +
docstring share from 17% to under 10%.

Test speed (moved here in Wave 3): `make test-fast` is the edit loop, `make check` the complete run. The
cost of the host suite is the planner itself (about 1,700 DROID `build_plan` calls in plan-heavy sweeps,
150-180 s), not repeated fixture work, so session fixtures alone do not reach the 120 s target. The
plan-heavy parametrised sweeps are marked `slow`; each keeps a fixed subset in test-fast (one task per task
type x one perturbation per family x one seed) as parameters of the same test; a host test asserts that
`make check` still collects every case. `pytest-xdist` is the maintainer's decision.

### T9. Speed, measured (GPU; Newton + OVRTX, cameras on, render on demand)

**Owns:** `realm/config/perf.py`, `wiki/Performance.md`, `wiki/Status.md` speed table; code changes land
in the owning track's files after that track merged.

1. Baseline first, per [Performance verification](Performance-Verification.md): DROID and G1D,
   16 envs x 800 steps, second of two runs, phase timings (`--perf profile`), before any change.
2. Re-measure after T2 + T1b (F7 a, b, d, f, h) and after T3 (F7 e, g). Report env-steps/s excluding
   build and reset, and the phase table.
3. F7c, DROID control at 3.5 ms per substep call: the `control_readback` / `control_dynamics` /
   `control_upload` buckets already exist; report them. A bit-identical saving (pinned buffers, one
   transfer instead of `torch.stack(...).cpu()`) can land. Moving the Coriolis term to the device or to
   the control rate changes the controller and is the maintainer's decision; bring numbers, do not do it.
4. Rule 6, one decision per switch. In Wave 3, T9 only measures (per switch: speed-up with spread, change
   against the baseline, same-seed consistency with itself, usable / avoid / cannot tell); the maintainer
   decides which become defaults. The recommendations below are the starting hypotheses for that table:

| Switch | Recommendation |
|---|---|
| `vectorized_scoring` | after T2 only the packed read remains; A/B scores on the twin slice, then make it the default and delete the switch |
| `ffmpeg_video`, `rowgroup_parquet` | make default if artifacts validate with `artifacts.check_run`; delete the PNG-spool and rewrite paths |
| `parallel_inference` | default on (independent clients, order preserved by `refill`); delete the serial branch |
| `sensor_update_per_control_step` | A/B contact-derived stages on Newton; default or delete |
| `skip_warmup_renders` | maintainer decision (changes the first observation's convergence) |
| `skip_finished_inference` | stays opt-in (changes server RNG consumption) |
| `reuse_scene`, `keep_context` | `reuse_scene`: the default since 2026-11-17 (plan-2 P3); `keep_context` stays opt-in |
| `minimal_backgrounds`, `batched_cameras` | already no-ops: remove the names |
| `profile`, `sync_profile`, `nvtx` | keep (instrumentation) |

5. Newton scene build is 33-37 s against 11-15 s on PhysX ([Status](Status.md)); out of scope here,
   recorded so it is not mistaken for a per-step issue.

## Agent brief template

Give each implementing agent: this file, its track section, and:

- Work in a worktree branched from `main` after the previous wave merged; touch only the files under
  **Owns**; add `tests/run_suite.py` entries under the track's marker.
- Move code verbatim; do not rewrite an expression while moving it. One commit per step of the track,
  each leaving `uv run make check` green.
- If a step cannot be done without changing a plan hash, a score or a simulator call order, stop that
  step, keep the rest, and report it with the file and line.
- Report at the end: steps done / skipped, ratchet before / after for owned files, coverage before /
  after for owned modules, simulator calls moved (with the tier-2 command run or owed), anything found
  that contradicts this plan.

## Not planned

- The expert package (`realm/expert/`, `sim/bimanual/facade.py`, `sim/expert_geometry.py`): parked code,
  dropped from this plan by the maintainer on 2026-11-16. No track edits it. (Since 2026-11-19 it is off
  `main`, on branch `wip-experts`, with its tests; no interface is kept for it.)
- No change to controllers, gains, delays, solver settings, plans, RNG order, assets or `VERSION`.
- No repository-wide reformat or import sort: the diff would collide with every track.
- No unification of the DROID robot definition (YAML + `RobotDefinition`) with the shared `Manipulator`
  plugins: they describe different control contracts (AGENTS.md calls the split intentional).
- `tooling/` and `scripts/` beyond what a moved import requires; `packages/openpi-client` (vendored).
