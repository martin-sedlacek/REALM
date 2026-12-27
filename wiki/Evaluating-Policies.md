# Evaluating policies

REALM decouples policy inference from simulation through a lightweight adapter layer
(`realm/inference/client.py`). Your policy runs as a separate server (or in-process Python class),
and REALM feeds it observations at **15 Hz** while stepping physics at **120 Hz** (8 substeps per
control step).

**Contents:**
[Observation space](#observation-space) ·
[Control modes](#control-modes--action-space) ·
[Adapters](#built-in-policy-adapters) ·
[Running evaluations](#running-evaluations) ·
[CLI, presets & flags](#cli-presets-and-flags) ·
[Custom policies](#adding-a-custom-policy) ·
[Outputs, metrics & viewer](#output-layout-metrics-and-viewer)

```mermaid
flowchart LR
    P["Policy Server (openpi / DreamZero / custom)"] <-->|"obs dict / action chunk [H, D]"| A["Adapter (realm/inference/client.py)"]
    A <-->|"15 Hz control"| E["Vectorized Env (N parallel scenes)"]
    E -->|"8x 120 Hz physics ticks"| S["Isaac Lab (PhysX or Newton)"]
    E -->|"CSV, JSONL, Parquet"| L["Logs & Streamlit Viewer"]
```

## Observation space

At every policy query step, the environment produces a batched `Observation`
(`realm/environments/spec.py`) for the active wave of `N` environments:

| Field | Shape / type | Meaning |
| --- | --- | --- |
| `base_im` | `[N, H, W, 3]`, `uint8` RGB | Primary external camera (`external_0`) |
| `base_im_second` | `[N, H, W, 3]`, `uint8` RGB or `None` | Second external camera (`external_1`); enabled with `--multi-view` |
| `wrist_im` | `[N, H, W, 3]`, `uint8` RGB | Wrist-mounted camera (`wrist`) |
| `joint_pos` | `[N, 7]`, `float` [rad] | Franka Panda arm joint positions |
| `gripper` | `[N]`, `float` in `[0, 1]` | Robotiq 2F-85 closure (`0` = open, `1` = closed) |
| `ee_pos` | `[N, 3]`, `float` [m] | End-effector position in the robot base frame |
| `ee_quat` | `[N, 4]`, `float` `xyzw` | End-effector orientation in the robot base frame |
| `depth` | dict of `[N, H, W]` [m] or `None` | Ground-truth depth per camera; enabled with `--depth` |
| `masks` / `mask_labels` | dict or `None` | Ground-truth segmentation masks; enabled with `--segmentation` |

- **Camera resolution:** By default, DROID's 1280×720 calibrated cameras render at **320×180** for speed.
  Pass `--res-2x` (or export `REALM_FULL_RES=2x`) for 640×360, or `--full-res` (or export `REALM_FULL_RES=1`) to
  render at native 1280×720.
- **Action space:** Determined by `--control` (`joint`, `ee_absolute`, or `ee_delta`); see
  [Control modes & action space](#control-modes--action-space).

### Coordinate frames & conventions

| Quantity | Convention |
| --- | --- |
| Env / scene frame | Metres, right-handed, **Z-up** (origins per env in a wave) |
| Robot / EE frame | Robot base frame, metres, Z-up |
| Quaternions | `xyzw` (`ee_quat`, `ObjectSpec.orientation`) |
| `ee_absolute` orientation | Intrinsic Euler roll / pitch / yaw [rad] in robot base frame |
| `ee_delta` orientation | Axis-angle rotation-vector delta [rad] in robot base frame |
| Camera axes | USD / OpenGL (`-Z` forward, `+Y` up) |
| Gripper state | `[0, 1]` closure (`0` = open, `1` = closed) |

## Control modes & action space

Select the robot command space with `--control`:

| `--control` | Dim | Action layout | Controller |
| --- | ---: | --- | --- |
| `joint` *(default)* | 8 | 7 absolute arm joint targets [rad], gripper | Joint impedance every physics tick (120 Hz) + Panda Coriolis term |
| `ee_absolute` | 7 | Base-frame xyz [m], Euler RPY [rad], gripper | DM Robotics constrained Cartesian IK (`/opt/realm-control-venv`) + impedance |
| `ee_delta` | 7 | Base-frame xyz delta, rotvec delta [rad], gripper | Same Cartesian IK + impedance on delta targets |

- **Gripper (Robotiq 2F-85):** The low-level controller takes `+1` (open) / `−1` (closed), stroke time `0.5 s`.
  Policy adapters convert automatically via `realm/common/policy_conventions.py` (DROID-trained adapters like
  `openpi` and `dreamzero` use `1` = closed in both state and action).
- **Arm dynamics:** Passive arm dynamics (`realm/robots/definitions/droid.yaml`) are sys-id fitted to 23 real
  DROID 1.0.1 episodes (held-out worst-joint error `1.18° → 0.56°`, hand error `0.60 → 0.38 cm`). Pass
  `--robot DROID_v15pre` to reproduce pre-fit 1.5 runs.

## Built-in policy adapters

Select an adapter with `--model_type`:

| `--model_type` | Server / transport | Observations sent | Gripper action convention |
| --- | --- | --- | --- |
| `debug` | None (in-process) | Holds current pose, gripper open | `1` = open |
| `openpi` | WebSocket (`openpi-client`) | `prompt`, `joint_position`, `gripper_position`, `exterior_image_1_left` (224×224 letterboxed), `wrist_image_left` (224×224) | `1` = closed |
| `dreamzero` | `DreamZeroClient` | `prompt`, `joint_position`, `cartesian_position`, `gripper_position`, `exterior_image_0_left`, `exterior_image_1_left`, `wrist_image_left` (all 320×180). Requires `--multi-view` | `1` = closed |

Adapters return an action chunk of shape `[H, action_dim]`; REALM executes up to `--horizon` steps
from the chunk before querying again.

## Running evaluations

### Single-environment CLI (`examples/02_evaluate.py`)

Runs one environment per wave (`--num_envs 1`, default `--repeats 5`):

```sh
python -u examples/02_evaluate.py --viz none \
  --task_id 0 --perturbation_id 0 --repeats 25 --max_steps 800 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name eval --run_id single --log_dir /logs
```

### Vectorized CLI (`examples/04_vector_evaluate.py`)

Steps `N` rollouts in parallel in one simulator process (default `--num_envs 4`, `--repeats 25`).
This is the recommended way to run full-budget evaluations:

```sh
python -u examples/04_vector_evaluate.py --viz none \
  --num_envs 16 --repeats 25 --max_steps 800 \
  --task_id 0 --perturbation_id 0 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name eval --run_id vec --log_dir /logs
```

Add `--perf parallel_inference` to query multiple policy connections concurrently across envs in a
wave. A wave runs until its last active env finishes or hits `--max_steps`; finished envs hold in
place without affecting scores.

### Full-benchmark sweep & reporting protocol

A full DROID evaluation covers **10 tasks × 17 settings** minus **9 refused cells** = **161 valid cells**
([refused cells](Perturbations.md#refused-cells)), using the default `physx` preset and `--seed 1234`
(standard budget: `--repeats 25 --max_steps 800`):

```sh
for task_id in $(seq 0 9); do
  for pert_id in $(seq 0 16); do
    python -u examples/04_vector_evaluate.py --viz none \
      --num_envs 16 --repeats 25 --max_steps 800 --seed 1234 \
      --task_id "$task_id" --perturbation_id "$pert_id" \
      --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
      --experiment_name full_sweep --run_id "t${task_id}_p${pert_id}" --log_dir /logs || true
  done
done
```

- Refused cells exit cleanly without writing a fake pass; `not_applicable` cells (whose plan reproduces `Default`)
  are tracked separately ([Summary and simulator faults](#summary-and-simulator-faults)).
- **Aggregating results:** Each cell writes `reports/<task>_<setting>.csv` and `.summary.json`. Launch the
  Streamlit dashboard (`REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py`) to
  compute per-setting averages and category means (**V-Avg**, **S-Avg**, **B-Avg**) and export the consolidated CSV.

### Resuming an interrupted cell

Pass `--resume` with the same `--run_id`, `--seed`, `--repeats`, and `--num_envs`. REALM
regenerates the deterministic plan stream, skips committed episodes, and restarts any interrupted
wave cleanly from its rollout start.

### Python API & Gymnasium (`01_pi0_eval.py`, `05_gym_rollout.py`)

To call the evaluator from Python without the CLI wrapper, resolve a preset, open the simulator
with `launch()`, and call `evaluate()`:

```python
from realm.run.eval import evaluate
from realm.sim.launcher import launch
from realm.sim.presets import resolve_preset

preset = resolve_preset("physx")
with launch(preset, args):
    evaluate(
        task_id=1,
        perturbation_id=0,
        repeats=5,
        max_steps=500,
        model_type="openpi",
        port=8000,
        log_dir="/logs/api_example/openpi",
        sim_preset=preset,
        seed=1234,
    )
```

- See [examples/01_pi0_eval.py](../examples/01_pi0_eval.py) for the complete `evaluate()` script.
- For RL/VLA harnesses expecting a standard Gymnasium loop (`reset() -> (obs, info)` and
  `step(action) -> (obs, reward, terminated, truncated, info)`), wrap a built `Env` with
  `realm.gym_env.RealmGymEnv` — see [examples/05_gym_rollout.py](../examples/05_gym_rollout.py) for a
  runnable random-action example.

## CLI, presets, and flags

### Simulation presets (`--sim_preset`)

Every preset runs DROID at **15 Hz control** over **120 Hz physics** (`decimation = 8`, `physics_dt = 1/120 s`).

| Preset | Physics | Renderer | Notes |
| --- | --- | --- | --- |
| `physx` *(default)* | Isaac Sim PhysX | Kit RTX (`isaacsim_rtx`) | Release-gated backend for benchmark runs |
| `newton` | Newton MuJoCo-Warp (`newton_mjwarp`) | OVRTX (`ovrtx`) | Kitless backend; faster startup, reported alongside PhysX ([Known issues](Known-Issues.md)) |
| `smoke` | Newton MuJoCo-Warp (`newton_mjwarp`) | Warp rasterizer (`newton_warp`) | Fastest preset for plumbing checks; images are not photorealistic |

Override individual components with `--physics` (`isaacsim_physx`, `newton_mjwarp`, `newton_vbd`,
`ovphysx`) and `--renderer` (`isaacsim_rtx`, `ovrtx`, `newton_warp`). Kitless `ovrtx`/`ovphysx`
cannot be mixed with Kit-based `isaacsim_physx`/`isaacsim_rtx`.

### Common CLI flags

Run `python examples/02_evaluate.py --help` for the full list:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--task_id` / `--task` | `0` | Task index (`0`–`9`) or config path relative to `realm/config/tasks/` |
| `--perturbation_id` / `--perturbation` | `0` (`Default`) | Setting index (`0`–`16`) or name (e.g. `V-VIEW`, `B-HOBJ`) |
| `--repeats` | `5` (`02`) / `25` (`04`) | Total rollouts to run for the cell |
| `--num_envs` | `1` (`02`) / `4` (`04`) | Parallel environments stepped together per wave |
| `--max_steps` | `500` | Control-step horizon per rollout |
| `--horizon` | robot default | Action-chunk steps executed per policy query |
| `--seed` | `1234` | Seeds both the deterministic scene planner and simulator RNGs |
| `--control` | `joint` | Command space: `joint`, `ee_absolute`, or `ee_delta` ([Control modes](#control-modes--action-space)) |
| `--model_type` | *(required)* | Policy adapter: `debug`, `openpi`, `dreamzero` ([Adapters](#built-in-policy-adapters)) |
| `--model_name` | *(required)* | Label for the output subdirectory |
| `--host` / `--port` | `127.0.0.1` / *(req)* | Policy inference server address |
| `--experiment_name`, `--run_id`, `--log_dir` | `/app/logs` (`02`) / `/logs` (`04`) | Output path `<log_dir>/<experiment_name>/<model_name>/<run_id>` |
| `--viz` | `none` | Headless (`none`) or GUI viewer (with `run_docker.sh --gui`) |
| `--resume` | off | Skip committed episodes and resume an interrupted cell |
| `--fresh_scenes` | off | Rebuild the scene every wave instead of reusing/rebinding |

### Rendering and recording flags

By default, REALM uses **render-on-demand** (`--render_on_demand`): cameras render only on policy
query steps (once per action chunk) and recorded video frames, rather than every control step.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--rendering_mode` | `rt` | Render quality: `rt` (ray-traced), `pt` (path-traced), `r` (fast raster), `quality` (GI/reflections/AO), `fast` (`quality` with GI/reflections/AO/translucency off on Kit RTX) |
| `--full-res` / `--no-full-res` | off (`REALM_FULL_RES`) | Render cameras at native 1280×720 instead of 320×180 |
| `--res-2x` | off (`REALM_FULL_RES=2x`) | Render cameras at 640×360, twice the default width and height |
| `--multi-view` | off | Enable the second external camera (`external_1`) |
| `--depth` / `--segmentation` | off | Also render ground-truth depth [m] or object masks (not written to disk) |
| `--render_on_demand` / `--no-render_on_demand` | on | Toggle render-on-demand; `--no-render_on_demand` renders every control step |
| `--n_pre_obs_renders N` | `2` | Extra render passes on each query step so RTX/OVRTX temporal history converges |
| `--render_passes N` | *(shorthand)* | Sets `--n_pre_obs_renders N` (or `--no-render_on_demand` if `N < 0`) |
| `--video_every N` | `None` | Record every `N`-th control step at fixed cadence (`15/N` fps) instead of policy-query frames |
| `--max_render_interval N` | `8` | Max blind control steps between recorded video frames |
| `--no_record` | off | Disable video recording |
| `--no_render` | off | Build no cameras; observation images are zeros (for physics-only benchmarks) |

### Performance switches (`--perf`)

Opt-in comma-separated switches (`realm/common/performance.py`), all off by default:

| Switch | Effect |
| --- | --- |
| `parallel_inference` | Query multiple policy websocket clients concurrently across envs in a wave |
| `profile` | Record wall-clock phase timings without extra GPU sync |
| `sync_profile` | Phase timings with CUDA sync around each phase (slower; for attribution) |
| `nvtx` | Emit Nsight Systems (`nvtx`) range labels |
| `skip_finished_inference` | Skip policy queries for already-finished slots in a wave *(changes shared-server RNG consumption)* |

### Environment variables

| Variable | Meaning |
| --- | --- |
| `REALM_DATA_PATH` | Parent directory of `realm_assets/` and `isaac-sim/` caches (required by container wrappers) |
| `REALM_SIF` | Path to the Apptainer `.sif` image (required by `run_apptainer.sh`) |
| `REALM_ASSET_ROOT` | Override downloaded assets path (default `$REALM_DATA_PATH/realm_assets`; `/data/realm_assets` in container) |
| `REALM_LOG_DIR` / `REALM_TMP_DIR` | Override host paths mounted at `/logs` and (Apptainer) `/tmp` |
| `REALM_KIT_CACHE` | Apptainer Kit shader cache (`shared` writes to `$REALM_DATA_PATH/isaac-sim/kit/cache`; default on Slurm is a per-job copy) |
| `REALM_NUCLEUS_DIR` | Local Nucleus mirror for offline nodes (set automatically by container entrypoints when present) |
| `REALM_FULL_RES` | Set to `1` to enable `--full-res` by default, or to `2x` for `--res-2x` |
| `REALM_COLLIDER_CACHE` | Override Newton's CoACD collider cache directory (default `~/.cache/realm/colliders`) |
| `REALM_COLLIDER_COACD_WORKERS` | Worker count for cold CoACD decomposition |
| `REALM_LOGS` | Default log root for the Streamlit dashboard (`tooling/realm_viewer/dashboard.py`) |
| `HF_TOKEN` | Hugging Face token to avoid HTTP 429 rate limits during asset download |

## Adding a custom policy

To evaluate a new policy backend:

1. **Register an adapter** in `realm/inference/client.py` under `ADAPTERS`:
   - Implement `__init__(self, host, port)` and `infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state, use_base_im_second=False, ee_control=False, cartesian_position=None) -> np.ndarray`.
   - Return an array of shape `[chunk_len, action_dim]` matching the active `--control` layout
     ([Control modes & action space](#control-modes--action-space)).
2. **Declare its gripper convention** in `DROID_CONVENTIONS` in `realm/common/policy_conventions.py`
   (`"closure"` if `1` = closed, `"opening"` if `1` = open).
3. Run with `--model_type <your_key>`.

## Output layout, metrics, and viewer

Every run writes to `<log_dir>/<experiment_name>/<model_name>/<run_id>/`:

```text
reports/<task>_<setting>.csv           one row per rollout (CSV columns below)
reports/<task>_<setting>.summary.json  cell success rate, credible interval, sim_faults
plans/<task>_<setting>.jsonl           deterministic scene plan, written before execution
qpos/, actions/, videos/               trajectories and MP4 frames, stored as Parquet
```

Verify completeness on the host or inside the container:

```sh
python -m realm check-run /logs/eval/pi05/vec --repeats 25 --video
```

Inspect tables, plots, and videos on the host with the Streamlit dashboard
([tooling/realm_viewer/README.md](../tooling/realm_viewer/README.md)):

```sh
REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py
```

Or extract MP4s from Parquet directly:

```sh
uv run python tooling/realm_viewer/videos_parquet_to_mp4.py /path/to/run_dir
```

### Scoring predicates

`realm/config/tasks/task_progressions.yaml` defines one ordered ladder per task type
([Task catalogue](Tasks.md#stage-ladders)). The first unmet stage stops progression;
`task_progression` is the fraction of stages reached, and `binary_SR = 1.0` when all stages hold.
Thresholds live in `realm/config/shared.py` and `realm/environments/ladder.py`:

| Stage | Predicate |
| --- | --- |
| `REACH` | A finger point within `0.10 m` of the object, or touching it (touch only for drawers and lids) |
| `TOUCH` / `GRASP` | Every finger touching; `GRASP` also requires normalised closure `>= 0.25` |
| `LIFT_*` | Lowest point risen and object moved (`LIFT_SLIGHT`: `1 cm / 5 cm`, `LIFT_LARGE`: `3 cm / 10 cm`) with grasp held |
| `ROTATED` | Table-plane heading change `> 1.1 rad`, tilted `<= 20°` from reset attitude, and released |
| `MOVE_CLOSE` | Within `0.125 m` of the target centre (for `put`: of the target's bounding box) |
| `PLACE_INTO` / `PLACE_ONTO` | Released inside / on top of the target (measured in the target's rest frame for laid or basin targets) |
| `TOUCH_AND_MOVE_JOINT`, `TOGGLED_ON` | Joint openness moved past `2.5 %` while touched / switch past its per-asset threshold |
| `OPEN_JOINT_*` / `CLOSE_JOINT_*` | Openness moved from reset by more than `12.5 %` (`SMALL`), `65 %` (`LARGE`), or `95 %` (`FULL`) |

### CSV report columns

`reports/<task>_<setting>.csv` contains one row per rollout (`realm.results.metrics.result_row`,
`RESULT_COLUMNS`); unmeasurable values are blank.

<!-- BEGIN GENERATED: report-columns -->
| Column | Meaning |
| --- | --- |
| `run_id` | rollout identifier within the cell |
| `task` | task name |
| `perturbation` | setting name (`Default`, `V-AUG`, ...) |
| `instruction` | the instruction the policy received, after semantic settings |
| `model` | `--model_type` |
| `robot` | robot profile |
| `real2sim` | always `Simulated` |
| `env` | always `REALM` |
| `binary_SR` | 1.0 when every stage of the ladder held, else 0.0; blank when the simulator ended the rollout (`stage` `PHYSICS_NAN`, `PHYSICS_DIVERGED` or `BLANK_FRAMES`): such a rollout is not scored |
| `task_progression` | fraction of the ladder's stages reached; blank when the simulator ended the rollout |
| `task_progression_timestamps` | control step at which each stage was first reached |
| `stage` | first stage not reached, `SUCCESS`, or a simulator-fault verdict |
| `steps` | control steps recorded |
| `joint_vel_var` | joint velocity variance (forward differences; duration-dependent) |
| `joint_acc_var` | joint acceleration variance (forward differences; duration-dependent) |
| `joint_jerk` | mean joint jerk-vector norm (forward differences) |
| `joint_path_length` | summed joint displacement norms |
| `joint_isj` | integrated squared joint jerk (central differences, not normalised by duration) |
| `joint_sparc_mean` | per-joint SPARC smoothness, averaged |
| `joint_rmse_mean` | per-joint RMS error of command t against state t+1, averaged (blank for DROID Cartesian control) |
| `cart_path_length` | end-effector path length |
| `cart_jerk` | mean end-effector jerk norm (forward differences) |
| `ee_isj` | integrated squared end-effector jerk |
| `ee_sparc` | SPARC of the end-effector speed profile |
| `ee_speed_max` | maximum end-effector speed |
| `ee_speed_mean` | mean end-effector speed |
| `collisions_self` | robot self-contact onsets while the episode is active |
| `collisions_env` | robot contact onsets with the table, ground and props (main and target excluded) |
| `env_contact_force_peak` | largest robot contact force [N] with the table, ground and props (the force `collisions_env` thresholds; largest over robot links, sampled at control steps); empty without collision sensors |
| `env_contact_impulse` | that force summed over the episode's control steps times the control period [N s] |
| `object_drops` | grasp losses while the object is not placed; a loss counts after the grasp reads false for 3 control steps in a row |
| `main_out_of_scene` | main object ends more than 5 cm below the support top (or below its start, if that is lower) |
| `main_tipped` | main object's up axis ends tilted more than 60 deg |
| `distractors_moved` | distractors displaced more than 2 cm in the table plane |
| `ncon_peak` | largest MuJoCo-Warp contact count, all worlds of the wave |
| `ncon_overflow_substeps` | substeps of the wave with more contacts than nconmax |
<!-- END GENERATED: report-columns -->

### Summary and simulator faults

Each cell also writes `reports/<task>_<setting>.summary.json` with the cell's success rate, credible
interval, `rollouts` (count of scored rollouts), and `sim_faults`.

- **Simulator faults:** If the simulator terminates a rollout due to `PHYSICS_NAN`, `PHYSICS_DIVERGED`
  (runaway joint speeds), or `BLANK_FRAMES` (renderer produced black/empty frames), `stage` records that
  fault, `binary_SR` and `task_progression` are left blank, and the rollout is excluded from score
  statistics (unless the task had already succeeded before the fault).
- **`not_applicable` cells:** Besides `ready` and `refused`, a cell whose plan reproduces `Default`
  (for example `close_drawer` under `V-VIEW`, whose one camera pair is the pinned default pair) is marked
  `not_applicable`, runs no rollout of its own, and is counted separately from passes, failures, and refusals.
