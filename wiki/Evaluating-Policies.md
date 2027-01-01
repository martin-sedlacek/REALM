# Evaluating policies

REALM decouples policy inference from simulation through a lightweight adapter layer
(`realm/inference/client.py`). Your policy runs as a separate server (or in-process Python class) while
REALM steps physics at **120 Hz** and queries the policy at the robot's control rate (**15 Hz** for DROID,
**10 Hz** for RH20T).

```mermaid
flowchart LR
    P["Policy Server (openpi / DreamZero / custom)"] <-->|"obs dict / action chunk [H, D]"| A["Adapter (realm/inference/client.py)"]
    A <-->|"control step"| E["Vectorized Env (N parallel scenes)"]
    E -->|"120 Hz physics"| S["Isaac Lab (PhysX or Newton)"]
    E -->|"CSV, JSONL, Parquet"| L["Logs & Viewer"]
```

## Running evaluations

### Vectorized CLI (recommended)

`examples/04_vector_evaluate.py` steps `N` rollouts in parallel in one simulator process (use
`examples/02_evaluate.py` for single-env debugging):

```sh
python -u examples/04_vector_evaluate.py --viz none \
  --num_envs 16 --repeats 25 --max_steps 800 \
  --task_id 0 --perturbation_id 0 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name eval --run_id vec --log_dir /logs
```

Add `--perf parallel_inference` to query multiple policy connections concurrently across envs, or pass
`--resume` with the same `--run_id`, `--seed`, `--repeats`, and `--num_envs` to continue an interrupted run.

### Full-benchmark sweep

A full DROID10 evaluation covers **10 tasks × 17 settings** minus **9 unsupported cells** = **161 valid cells**
([unsupported combinations](Perturbations.md#unsupported-combinations)), using `physx`, `--seed 1234`,
`--repeats 25`, and `--max_steps 800`:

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

Unsupported cells exit cleanly without writing a fake pass. Use the Streamlit results viewer
([Tools](Tools.md#results-viewer)) to aggregate per-setting and category averages (**V-Avg**, **S-Avg**, **B-Avg**).

### Python API & Gymnasium

Call `evaluate()` directly from Python (see [examples/01_pi0_eval.py](../examples/01_pi0_eval.py)):

```python
from realm.run.eval import evaluate
from realm.sim.launcher import launch
from realm.sim.presets import resolve_preset

preset = resolve_preset("physx")
with launch(preset, args):
    evaluate(
        task_id=1, perturbation_id=0, repeats=5, max_steps=500,
        model_type="openpi", port=8000, log_dir="/logs/api_example/openpi",
        sim_preset=preset, seed=1234,
    )
```

For a standard Gymnasium loop (`reset()` / `step()`), wrap an `Env` with `realm.gym_env.RealmGymEnv`
(see [examples/05_gym_rollout.py](../examples/05_gym_rollout.py)).

## Observation & action space

At every policy query step, the environment produces a batched `Observation` (`realm/environments/spec.py`)
for `N` parallel environments:

| Field | Shape / type | Meaning |
| --- | --- | --- |
| `base_im` | `[N, H, W, 3]`, `uint8` RGB | Primary external camera (`external_0`) |
| `base_im_second` | `[N, H, W, 3]`, `uint8` RGB or `None` | Second external camera (`external_1`), enabled with `--multi-view` |
| `wrist_im` | `[N, H, W, 3]`, `uint8` RGB | Wrist-mounted camera (`wrist`) |
| `joint_pos` | `[N, D]`, `float` [rad] | Arm joint positions (`D = 7` for DROID, `6` for RH20T) |
| `gripper` | `[N]`, `float` in `[0, 1]` | Robotiq 2F-85 closure (`0` = open, `1` = closed) |
| `ee_pos` / `ee_quat` | `[N, 3]` [m] / `[N, 4]` `xyzw` | End-effector pose in the robot base frame (right-handed, Z-up) |
| `depth` / `masks` | dict or `None` | Ground-truth depth [m] (`--depth`) or segmentation masks (`--segmentation`) |

- **Camera resolution:** Renders at **320×180** by default; pass `--res-2x` for 640×360 or `--full-res` for native 1280×720.
- **Action space:** Selected via `--control` (`joint` default, `ee_absolute`, or `ee_delta`); see [Robots](Robots.md) for per-robot layouts and controllers.

## Built-in policy adapters

Select an adapter with `--model_type`:

| `--model_type` | Transport | Observations sent | Gripper convention |
| --- | --- | --- | --- |
| `debug` | In-process | Holds reset pose, gripper open | `1` = open |
| `openpi` | WebSocket (`openpi-client`) | `prompt`, `joint_position`, `gripper_position`, `exterior_image_1_left` (224×224), `wrist_image_left` (224×224) | `1` = closed |
| `dreamzero` | `DreamZeroClient` | `prompt`, `joint_position`, `cartesian_position`, `gripper_position`, `exterior_image_0_left`, `exterior_image_1_left`, `wrist_image_left` (320×180; requires `--multi-view`) | `1` = closed |

Adapters return an action chunk `[H, action_dim]`; REALM executes up to `--horizon` steps before querying again.

## CLI, presets, and flags

### Simulation presets (`--sim_preset`)

| Preset | Physics | Renderer | Notes |
| --- | --- | --- | --- |
| `physx` *(default)* | Isaac Sim PhysX | Kit RTX (`isaacsim_rtx`) | Standard backend for benchmark runs |
| `newton` | Newton MuJoCo-Warp (`newton_mjwarp`) | OVRTX (`ovrtx`) | Experimental kitless backend; faster startup |
| `smoke` | Newton MuJoCo-Warp (`newton_mjwarp`) | Warp rasterizer (`newton_warp`) | Fastest preset for plumbing checks (non-photorealistic) |

### Common flags

Run `python examples/04_vector_evaluate.py --help` for the full list:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--task_id` / `--task` | `0` | Task index (`0`–`9`) or config path relative to `realm/config/tasks/` |
| `--perturbation_id` / `--perturbation` | `0` (`Default`) | Setting index (`0`–`16`) or name (e.g. `V-VIEW`, `B-HOBJ`) |
| `--robot` | `DROID` | Robot profile (`DROID`, `DROID_ee_control`, `DROID_ee_delta_control`, `RH20T`) |
| `--control` | `joint` | Command space: `joint`, `ee_absolute`, or `ee_delta` |
| `--repeats` / `--num_envs` | `25` / `4` (`04`) | Total rollouts and parallel envs per wave (`5` / `1` on `02_evaluate.py`) |
| `--max_steps` / `--horizon` | `500` / robot default | Rollout horizon and action-chunk steps executed per policy query |
| `--seed` | `1234` | Seeds deterministic scene planning and simulator RNGs |
| `--model_type` / `--model_name` | *(required)* | Policy adapter and output subdirectory label |
| `--host` / `--port` | `127.0.0.1` / *(req)* | Policy inference server address |
| `--experiment_name`, `--run_id`, `--log_dir` | `/logs` | Output path `<log_dir>/<experiment_name>/<model_name>/<run_id>` |
| `--viz` | `none` | Headless (`none`) or GUI viewer (with `run_docker.sh --gui`) |
| `--resume` | off | Skip completed episodes and resume an interrupted run |

### Rendering, recording, and performance

By default, REALM uses **render-on-demand** (`--render_on_demand`), rendering cameras only on policy
query steps and recorded video frames.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--res-2x` / `--full-res` | off (`320×180`) | Render at `640×360` or native `1280×720` |
| `--multi-view` | off | Enable the second external camera (`external_1`) |
| `--depth` / `--segmentation` | off | Render ground-truth depth or object masks (in-memory only) |
| `--rendering_mode` | `rt` | Render quality (`rt`, `pt`, `r`, `quality`, `fast`) |
| `--no-render_on_demand` | off | Render every control step instead of only on query/video frames |
| `--video_every N` / `--no_record` | query frames / on | Record every `N`-th control step, or disable video recording |
| `--no_render` | off | Build no cameras (physics-only benchmarks) |
| `--perf parallel_inference` | off | Query multiple policy connections concurrently across envs in a wave |

### Environment variables

| Variable | Meaning |
| --- | --- |
| `REALM_DATA_PATH` | Parent directory of `realm_assets/` and `isaac-sim/` caches |
| `REALM_SIF` | Path to the Apptainer `.sif` image (`run_apptainer.sh`) |
| `REALM_ASSET_ROOT` | Override downloaded assets path (default `$REALM_DATA_PATH/realm_assets`) |
| `REALM_LOG_DIR` / `REALM_TMP_DIR` | Override host paths mounted at `/logs` and (Apptainer) `/tmp` |
| `REALM_LOGS` | Default log root for the Streamlit viewer |
| `REALM_FULL_RES` | Set to `2x` (`--res-2x`) or `1` (`--full-res`) |
| `HF_TOKEN` | Hugging Face token to avoid HTTP 429 rate limits during asset download |

## Adding a custom policy

1. **Register an adapter** in `realm/inference/client.py` under `ADAPTERS` implementing `__init__(self, host, port)`
   and `infer(...) -> np.ndarray` returning `[chunk_len, action_dim]` for the active `--control` mode.
2. **Declare its gripper convention** in `DROID_CONVENTIONS` in `realm/common/policy_conventions.py`
   (`"closure"` if `1` = closed, `"opening"` if `1` = open).
3. Run with `--model_type <your_key>`.

## Output layout & metrics

Every run writes to `<log_dir>/<experiment_name>/<model_name>/<run_id>/`:

```text
reports/<task>_<setting>.csv           one row per rollout
reports/<task>_<setting>.summary.json  cell success rate, credible interval, sim_faults
plans/<task>_<setting>.jsonl           deterministic scene plan
qpos/, actions/, videos/               trajectories and video frames (Parquet)
```

Verify a completed run with `uv run python -m realm check-run <run_dir> --repeats N --video`, or inspect
tables, plots, and videos in the Streamlit viewer ([Tools](Tools.md)).

### CSV report columns

Each row in `reports/<task>_<setting>.csv` records metadata, `binary_SR`, `task_progression`, `stage`,
`steps`, smoothness/kinematic metrics, contact counts, and object-stability checks.

<details>
<summary>Full CSV column reference (36 columns)</summary>

| Column | Meaning |
| --- | --- |
| `run_id` | rollout identifier within the cell |
| `task` | task name |
| `perturbation` | setting name (`Default`, `V-AUG`, ...) |
| `instruction` | instruction received by the policy |
| `model` | `--model_type` |
| `robot` | robot profile |
| `real2sim` | always `Simulated` |
| `env` | always `REALM` |
| `binary_SR` | `1.0` when every stage of the rubric held, else `0.0` (blank on simulator fault) |
| `task_progression` | fraction of the rubric's stages reached (blank on simulator fault) |
| `task_progression_timestamps` | control step at which each stage was first reached |
| `stage` | first stage not reached, `SUCCESS`, or a simulator-fault verdict |
| `steps` | control steps recorded |
| `joint_vel_var` | joint velocity variance (forward differences) |
| `joint_acc_var` | joint acceleration variance (forward differences) |
| `joint_jerk` | mean joint jerk-vector norm (forward differences) |
| `joint_path_length` | summed joint displacement norms |
| `joint_isj` | integrated squared joint jerk (central differences) |
| `joint_sparc_mean` | per-joint SPARC smoothness, averaged |
| `joint_rmse_mean` | per-joint RMS error of command `t` vs state `t+1` (blank for Cartesian control) |
| `cart_path_length` | end-effector path length |
| `cart_jerk` | mean end-effector jerk norm |
| `ee_isj` | integrated squared end-effector jerk |
| `ee_sparc` | SPARC of the end-effector speed profile |
| `ee_speed_max` / `ee_speed_mean` | maximum / mean end-effector speed |
| `collisions_self` | robot self-contact onsets while active |
| `collisions_env` | robot contact onsets with table, ground, and props (main and target excluded) |
| `env_contact_force_peak` | peak robot contact force [N] with table, ground, and props |
| `env_contact_impulse` | contact force summed over control steps × control period [N·s] |
| `object_drops` | grasp losses while not placed (grasp false for 3 consecutive control steps) |
| `main_out_of_scene` | main object ends `> 5 cm` below the support top |
| `main_tipped` | main object's up axis ends tilted `> 60°` |
| `distractors_moved` | distractors displaced `> 2 cm` in the table plane |
| `ncon_peak` | peak MuJoCo-Warp contact count across all worlds of the wave |
| `ncon_overflow_substeps` | substeps with more contacts than `nconmax` |

</details>

### Summary and simulator faults

- **`summary.json`:** Stores cell success rate, credible interval, `rollouts` (scored count), and `sim_faults`.
- **Simulator faults:** If a rollout hits `PHYSICS_NAN`, `PHYSICS_DIVERGED`, or `BLANK_FRAMES`, `stage`
  records the fault, `binary_SR` and `task_progression` stay blank, and the rollout is excluded from score
  statistics (unless it had already succeeded).
- **`not_applicable` cells:** Cells whose plan reproduces `Default` (e.g. `close_drawer` under `V-VIEW`)
  run no rollout and are counted separately from passes, failures, and unsupported cells.
