# CLI, engines, and presets

This page summarises the simulation backends, presets, command-line flags, and environment variables
used by `examples/02_evaluate.py` and `examples/04_vector_evaluate.py`.

## Simulation presets (`--sim_preset`)

Every preset runs DROID at **15 Hz control** over **120 Hz physics** (`decimation = 8`,
`physics_dt = 1/120 s`).

| Preset | Physics | Renderer | Notes |
| --- | --- | --- | --- |
| `physx` *(default)* | Isaac Sim PhysX | Kit RTX (`isaacsim_rtx`) | Release-gated backend for benchmark runs |
| `newton` | Newton MuJoCo-Warp (`newton_mjwarp`) | OVRTX (`ovrtx`) | Kitless backend; faster startup, reported alongside PhysX (see [Known issues](Known-Issues.md)) |
| `smoke` | Newton MuJoCo-Warp (`newton_mjwarp`) | Warp rasterizer (`newton_warp`) | Fastest preset for plumbing checks; images are not photorealistic |

You can override individual components with `--physics` (`isaacsim_physx`, `newton_mjwarp`,
`newton_vbd`, `ovphysx`) and `--renderer` (`isaacsim_rtx`, `ovrtx`, `newton_warp`). Note that
`ovrtx` and `ovphysx` are kitless and cannot be mixed with Kit-based `isaacsim_physx` or
`isaacsim_rtx`.

## Common CLI flags

Run `python examples/02_evaluate.py --help` for the full list. The most frequently used flags:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--task_id` / `--task` | `0` | Task index (`0`–`9`) or config path relative to `realm/config/tasks/` |
| `--perturbation_id` / `--perturbation` | `0` (`Default`) | Setting index (`0`–`16`) or name (e.g. `V-VIEW`, `B-HOBJ`) |
| `--repeats` | `5` (`02`) / `25` (`04`) | Total rollouts to run for the cell |
| `--num_envs` | `1` (`02`) / `4` (`04`) | Parallel environments stepped together per wave |
| `--max_steps` | `500` | Control-step horizon per rollout |
| `--horizon` | robot default | Action-chunk steps executed per policy query |
| `--seed` | `1234` | Seeds both the deterministic scene planner and simulator RNGs |
| `--control` | `joint` | Command space: `joint`, `ee_absolute`, or `ee_delta` ([Control modes](Control-Modes.md)) |
| `--model_type` | *(required)* | Policy adapter: `debug`, `openpi`, `dreamzero` ([Evaluating policies](Evaluating-Policies.md)) |
| `--model_name` | *(required)* | Label for the output subdirectory |
| `--host` / `--port` | `127.0.0.1` / *(req)* | Policy inference server address |
| `--experiment_name`, `--run_id`, `--log_dir` | `/app/logs` (`02`) / `/logs` (`04`) | Output path `<log_dir>/<experiment_name>/<model_name>/<run_id>` |
| `--viz` | `none` | Headless (`none`) or GUI viewer (with `run_docker.sh --gui`) |
| `--resume` | off | Skip committed episodes and resume an interrupted cell |
| `--fresh_scenes` | off | Rebuild the scene every wave instead of reusing/rebinding |

## Rendering and recording flags

By default, REALM uses **render-on-demand** (`--render_on_demand`): cameras render only on policy
query steps (once per action chunk) and recorded video frames, rather than every control step.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--rendering_mode` | `rt` | Render quality: `rt` (ray-traced), `pt` (path-traced), `r` (fast raster), `quality` (GI/reflections/AO), `fast` (`quality` with GI/reflections/AO/translucency off on Kit RTX) |
| `--full-res` / `--no-full-res` | off (`REALM_FULL_RES`) | Render cameras at native 1280×720 instead of 320×180 |
| `--res-2x` | off (`REALM_FULL_RES=2x`) | Render cameras at 640×360, twice the default in each direction |
| `--multi-view` | off | Enable the second external camera (`external_1`) |
| `--depth` / `--segmentation` | off | Also render ground-truth depth [m] or object masks (not written to disk) |
| `--render_on_demand` / `--no-render_on_demand` | on | Toggle render-on-demand; `--no-render_on_demand` renders every control step |
| `--n_pre_obs_renders N` | `2` | Extra render passes on each query step so RTX/OVRTX temporal history converges |
| `--render_passes N` | *(shorthand)* | Sets `--n_pre_obs_renders N` (or `--no-render_on_demand` if `N < 0`) |
| `--video_every N` | `None` | Record every `N`-th control step at fixed cadence (`15/N` fps) instead of policy-query frames |
| `--max_render_interval N` | `8` | Max blind control steps between recorded video frames |
| `--no_record` | off | Disable video recording |
| `--no_render` | off | Build no cameras; observation images are zeros (for physics-only benchmarks) |

## Performance switches (`--perf`)

Opt-in comma-separated switches (`realm/config/perf.py`), all off by default:

| Switch | Effect |
| --- | --- |
| `parallel_inference` | Query multiple policy websocket clients concurrently across envs in a wave |
| `profile` | Record wall-clock phase timings without extra GPU sync |
| `sync_profile` | Phase timings with CUDA sync around each phase (slower; for attribution) |
| `nvtx` | Emit Nsight Systems (`nvtx`) range labels |
| `skip_finished_inference` | Skip policy queries for already-finished slots in a wave *(changes shared-server RNG consumption)* |

## Environment variables

Container and cache variables (`REALM_DATA_PATH`, `REALM_SIF`, `REALM_KIT_CACHE`, etc.) are listed
in [Docker and Apptainer](Containers.md#variables). Runtime variables read by REALM itself:

| Variable | Meaning |
| --- | --- |
| `REALM_ASSET_ROOT` | Path to downloaded assets (inside containers: `/data/realm_assets`) |
| `REALM_NUCLEUS_DIR` | Local Nucleus mirror for offline nodes (set automatically by container entrypoints when present) |
| `REALM_FULL_RES` | Set to `1` to enable `--full-res` by default, or to `2x` for `--res-2x` |
| `REALM_COLLIDER_CACHE` | Override Newton's CoACD collider cache directory (default `~/.cache/realm/colliders`) |
| `REALM_COLLIDER_COACD_WORKERS` | Worker count for cold CoACD decomposition |
| `REALM_LOGS` | Default log root for the Streamlit dashboard (`tooling/realm_viewer/dashboard.py`) |
| `HF_TOKEN` | Hugging Face token to avoid HTTP 429 rate limits during asset download |
