# Evaluating policies

REALM decouples policy inference from simulation through a lightweight adapter layer
(`realm/inference/client.py`). Your policy runs as a separate server (or in-process Python class),
and REALM feeds it observations at **15 Hz** while stepping physics at **120 Hz** (8 substeps per
control step).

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
  Pass `--full-res` (or export `REALM_FULL_RES=1`) to render at native 1280×720, or
  `--res-2x` (`REALM_FULL_RES=2x`) for 640×360.
- **Coordinate frame:** Env frame is metres, Z-up; quaternions are `xyzw`.
- **Action space:** Determined by `--control` (`joint`, `ee_absolute`, or `ee_delta`); see
  [Control modes](Control-Modes.md).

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

### Resuming an interrupted cell

Pass `--resume` with the same `--run_id`, `--seed`, `--repeats`, and `--num_envs`. REALM
regenerates the deterministic plan stream, skips committed episodes, and restarts any interrupted
wave cleanly from its rollout start.

### Full-benchmark runs

The paper's budget is 25 rollouts of 800 steps per cell. A full DROID sweep is the 10 tasks x 17 settings minus the
refused cells ([refused cells](Tasks-and-Perturbations.md#refused-cells)). Run it as one job per cell, each with its
own run directory:

```sh
for task in $(seq 0 9); do for setting in $(seq 0 16); do
  python -u examples/04_vector_evaluate.py --viz none --task_id $task --perturbation_id $setting \
    --num_envs 8 --repeats 25 --max_steps 800 --model_type openpi --model_name pi05 --port 8000 \
    --experiment_name sweep --run_id t${task}_s${setting} --log_dir /logs
done; done
```

A refused cell exits at once with its reason. The success rate does not depend on `--num_envs`; per-rollout
trajectories can ([Reproducibility](Reproducibility.md#wave-composition-on-physx)).

### Cluster jobs

Run one cell per job through `scripts/run_apptainer.sh`, with a policy server the job can reach:

- Give every job its own real-disk `REALM_TMP_DIR` and, when two jobs share a node, its own server port.
- Keep the V-BG cells of a sweep together: a cold room compiles its materials for about 15 minutes before its first
  frame ([render caches](Containers.md#render-caches)).
- Do not trust the exit code: Isaac Sim can exit 0 after an exception and crash at teardown after a clean run.
  Check the run with `python -m realm check-run <run dir>`.

### Python API (`examples/01_pi0_eval.py`)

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

See [examples/01_pi0_eval.py](../examples/01_pi0_eval.py) for the complete runnable script. For
RL/VLA harnesses expecting a standard `reset() -> (obs, info)` / `step(action) -> (obs, reward, terminated, truncated, info)` loop, wrap a built `Env` with `realm.gym_env.RealmGymEnv`.

## Adding a custom policy

To evaluate a new policy backend:

1. **Register an adapter** in `realm/inference/client.py` under `ADAPTERS`:
   - Implement `__init__(self, host, port)` and `infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state, use_base_im_second=False, ee_control=False, cartesian_position=None) -> np.ndarray`.
   - Return an array of shape `[chunk_len, action_dim]` matching the active `--control` layout
     ([Control modes](Control-Modes.md)).
2. **Declare its gripper convention** in `DROID_CONVENTIONS` in `realm/common/policy_conventions.py`
   (`"closure"` if `1` = closed, `"opening"` if `1` = open).
3. Run with `--model_type <your_key>`.

## Output layout and viewer

Every run writes to `<log_dir>/<experiment_name>/<model_name>/<run_id>/`:

```text
reports/<task>_<setting>.csv           one row per rollout (Result columns)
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
