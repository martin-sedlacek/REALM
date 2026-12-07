# Command line

This page lists every flag of the evaluation entry points and the `python -m realm` host commands. The flag tables
are generated from the parser by `tooling/docs/reference_tables.py`; `tests/test_doc_reference.py` fails when they
go stale.

## Evaluation entry points

```sh
python -u examples/02_evaluate.py --model_type debug --model_name debug --port 0 --experiment_name NAME [flags]
python -u examples/04_vector_evaluate.py ...     # the same flags; defaults differ where marked "vector"
python -m tooling.campaign.eval_policy --task SUITE/name [flags]   # the campaign entry: same flags plus a summary
python -u examples/02_evaluate.py --help         # prints without starting a simulator
```

All three run `realm/evaluation_cli.py` and `realm.eval.evaluate`; a `--robot` registered in
`realm/robots/manipulators.py` runs on the shared engine (`realm.shared_eval`). Output:
`<log_dir>/<experiment_name>/<model_name>[/<run_id>]`, the campaign's `<out>/<tag>`. The campaign entry keeps its
own flag names as aliases (`--episodes`, `--policy`, `--batched`, `--out`, `--tag`, `--render`, `--task`).

Changes with the one command line (d4a, 2026-11-20; no default changed):

- `--task` and `--task_cfg_path` are one flag. DROID now honours `--task` (it used to ignore it); both given with
  different values are refused at parsing.
- `--rendering_mode` (`--render`) on a shared robot sets its render quality (`quality` or `fast`) instead of being
  refused.
- The campaign entry also prints the `PASSED -- N bimanual rollouts completed` line before its `EVAL` line.
- `--full-res` honours an exported `REALM_FULL_RES=1` when neither `--full-res` nor `--no-full-res` is given.

<!-- BEGIN GENERATED: evaluate-flags -->
| Flag | Default | Description |
|---|---|---|
| `--num_envs` | per entry | rollouts stepped together in one simulator (waves of num_envs) |
| `--repeats`, `--episodes` | per entry | total rollouts, run in waves of num_envs |
| `--max_steps` | per entry | control steps per episode before it ends unsuccessfully |
| `--horizon` | per entry | actions consumed from each action chunk before the policy is queried again |
| `--task_id` | `0` | DROID task index into `realm.eval.SUPPORTED_TASKS` (0-9) |
| `--perturbation_id` | `0` | setting index into `realm.eval.SUPPORTED_PERTURBATIONS` (0-16) |
| `--perturbation` | unset | perturbation name; overrides --perturbation_id |
| `--task_cfg_path`, `--task` | per entry | task config (DROID: relative to realm/config/tasks or absolute; shared robots: SUITE/name, or a DROID twin config REALM_DROID10_TWIN/<task>/default.yaml); overrides --task_id |
| `--model_type`, `--policy` | required | policy adapter: `debug`, `openpi`, `dreamzero` (DROID); see Evaluating policies for the shared robots |
| `--model_name` | required | label of the output directory; does not select the server's checkpoint |
| `--port` | required | policy server port (unused by `debug`, but required) |
| `--host` | per entry | Inference server host |
| `--batched_inference`, `--batched` | off | one request per wave; requires REALM's batched policy server (packages/openpi-batch-server, serve_batched.py) |
| `--experiment_name`, `--tag` | required | output directory under `--log_dir` |
| `--run_id` | per entry | output subdirectory under the model name; required to resume |
| `--log_dir`, `--out` | per entry | log root; the run goes to <log_dir>/<experiment_name>[/<model_name>][/<run_id>] |
| `--robot` | `DROID` | robot definition; supported families: DROID, YAM, G1D. G1/G1_unitree/G1_unitree_native are retained but parked |
| `--background` | per entry | studio, room:NAME or hdri:NAME; DROID also takes bimanual_studio (the shared engine's lights, floor and table material) |
| `--control` | unset | robot command space; one of `joint`, `ee_absolute`, `ee_delta` |
| `--rendering_mode`, `--render` | per entry | render quality: DROID maps it onto the preset's renderer settings (rt: ray-traced, pt: path-traced, r: cheap, quality: the shared engine's GI/reflections/AO); shared robots: quality or fast; one of `rt`, `pt`, `r`, `quality`, `fast` |
| `--multi-view` | off | Enable second external camera |
| `--head_stereo` | off | shared robots: render the head's right eye too ('head_right') |
| `--full-res`, `--no-full-res` | off | render cameras at their calibrated native resolution instead of the fixed small observation presets (default: on when REALM_FULL_RES=1 is exported) |
| `--no_record` | off | Do not record rollout videos |
| `--no_render` | off | Build no cameras; observation images are zeros |
| `--depth` | off | Also render ground-truth depth (Observation.depth, metres) |
| `--segmentation` | off | Also render ground-truth object masks (Observation.masks / mask_labels) |
| `--perf` | unset | opt-in performance switches, comma-separated (wiki/Performance.md): nvtx, skip_finished_inference, profile, sync_profile, parallel_inference |
| `--fresh_scenes` | off | DROID: build every wave's scene instead of rebinding the previous one when the plans allow it (the default reuses; wiki/Performance.md) |
| `--resume` | per entry | Resume from an existing run report (same --run_id) |
| `--render_on_demand`, `--no-render_on_demand` | on | Render only the steps whose observation feeds a policy query (once per action chunk, whatever the policy's chunk length) or a recorded video frame; pass --no-render_on_demand to render every step (realm/sim/render_schedule.py). |
| `--n_pre_obs_renders` | `2` | render passes of a query step: each re-captures every camera on the same physics state so RTX/OVRTX temporal history converges on it |
| `--render_passes` | unset | the two above in one: passes of a query step, or -1 to render every step |
| `--max_render_interval` | `8` | DROID, while recording: at most this many blind steps between two video frames (no effect with --no_record) |
| `--video_every` | `3` | shared robots, while recording: film every k-th step |
| `--no_jpeg` | off | shared robots: send the policy raw images instead of JPEG |
| `--unnorm_key` | `g1_stack_block` | unifolm: which training set's action/state bounds |
| `--table_z` | unset | shared robots: scene override, exported as BIMAN_TABLE_Z (wiki/Environment-Variables.md) |
| `--torso_pitch` | unset | shared robots: scene override, exported as BIMAN_TORSO_PITCH (wiki/Environment-Variables.md) |
| `--block_size` | unset | shared robots: scene override, exported as BIMAN_BLOCK_SIZE (wiki/Environment-Variables.md) |
| `--object_scale` | unset | shared robots: scene override, exported as BIMAN_OBJECT_SCALE (wiki/Environment-Variables.md) |
| `--head_k` | unset | shared robots: scene override, exported as BIMAN_HEAD_K (wiki/Environment-Variables.md) |
| `--sim_preset` | unset | physics + renderer + dt preset (realm/sim/presets.py); default: presets.DEFAULT_PRESET (physx: Isaac Sim PhysX + Kit RTX) on both engines. The shared G1/YAM engine keeps each robot's own rates and takes only the backend and renderer; one of `newton`, `physx`, `smoke`, `steel` |
| `--physics` | unset | override the preset's physics backend (Isaac Lab selector: physx, isaacsim_physx, newton_mjwarp, newton_vbd, newton_steel, ovphysx) |
| `--renderer` | unset | override the preset's renderer (ovrtx, isaacsim_rtx, newton_warp) |
| `--seed` | per entry | seeds the planner's RNG stream and the simulator RNGs |
<!-- END GENERATED: evaluate-flags -->

### Defaults per entry point

A flag marked "per entry" takes the value of its entry point and robot, from `realm.run_config.entry_defaults`
("api" is `realm.eval.evaluate()`); `required` lists the entry's mandatory flags. The seed is one value everywhere
(`DEFAULT_SEED`, 1234); `max_steps` / `horizon` are the robot's (`DroidFranka` 500 / 8, every shared robot's
`SharedSuiteRobot` 1200 / 15). A shared robot given only `--task_id` runs the twin
`REALM_DROID10_TWIN/<SUPPORTED_TASKS[task_id]>/default.yaml`, DROID's scene, with its stage's background
(`hdri:twin__<task>`, shown as `None`) and one env per wave; the drawers (`--task_id 8`, `9`) are refused before the
runtime starts. The shared columns show G1D with no task; with a native task (`SUITE/name`) the background is
`studio` and `num_envs` the entry's (1, or 4 for cli_vector and the campaign).

<!-- BEGIN GENERATED: entry-defaults -->
| Value | api / droid | api / shared | cli / droid | cli / shared | cli_vector / droid | cli_vector / shared | campaign / shared |
|---|---|---|---|---|---|---|---|
| robot | `DROID` | `DROID` | `DROID` | `DROID` | `DROID` | `DROID` | `G1D` |
| background | `None` | `None` | `None` | `None` | `None` | `None` | `studio` |
| experiment_name | - | - | - | - | - | - | `policy` |
| horizon | `8` | `15` | `8` | `15` | `8` | `15` | `15` |
| host | `127.0.0.1` | `127.0.0.1` | `127.0.0.1` | `127.0.0.1` | `127.0.0.1` | `127.0.0.1` | `localhost` |
| log_dir | `/app/logs` | `/app/logs` | `/app/logs` | `/logs` | `/logs` | `/logs` | `outputs/eval` |
| max_steps | `500` | `1200` | `500` | `1200` | `500` | `1200` | `1200` |
| model_type | `openpi` | `openpi` | - | - | - | - | `openpi` |
| num_envs | `1` | `1` | `1` | `1` | `4` | `1` | `4` |
| port | `8000` | `8000` | - | - | - | - | `8000` |
| rendering_mode | `None` | `quality` | `None` | `quality` | `None` | `quality` | `quality` |
| repeats | `1` | `1` | `5` | `5` | `25` | `25` | `8` |
| required | - | - | model_type, model_name, port, experiment_name | model_type, model_name, port, experiment_name | model_type, model_name, port, experiment_name | model_type, model_name, port, experiment_name | task |
| resume | `False` | `False` | `False` | `False` | `False` | `False` | `True` |
| run_id | - | - | `None` | `None` | `vec` | `None` | `None` |
| seed | `1234` | `1234` | `1234` | `1234` | `1234` | `1234` | `1234` |
| task | `None` | `REALM_DROID10_TWIN/{}/default.yaml` | `None` | `REALM_DROID10_TWIN/{}/default.yaml` | `None` | `REALM_DROID10_TWIN/{}/default.yaml` | `None` |
<!-- END GENERATED: entry-defaults -->

### Launcher flags

Isaac Lab's launcher flags, as mirrored for the host (`realm.sim.launcher.HOST_LAUNCHER_FLAGS`); inside the
container the parser takes them from Isaac Lab itself.

<!-- BEGIN GENERATED: launcher-flags -->
| Flag | Default | Description |
|---|---|---|
| `--device` | `cuda:0` | Simulation device: "cpu", "cuda" or "cuda:N". |
| `--visualizer`, `--viz` | unset | Visualizer backends as CSV, or 'none' (headless). |
| `--livestream` | `-1` | Isaac Sim livestream mode; one of `0`, `1`, `2` |
| `--experience` | unset | Kit experience file |
| `--kit_args` | unset | extra Kit command-line arguments |
| `--deterministic` | off | run-to-run deterministic physics (`PhysicsCfg.deterministic`); slower |
| `--verbose` | off | verbose launcher output |
| `--info` | off | informational launcher output |
<!-- END GENERATED: launcher-flags -->

### `--perf` switches

Comma-separated, off unless named, journaled with the run (`realm/config/perf.py`; [Performance](Performance.md)).

<!-- BEGIN GENERATED: perf-switches -->
| Switch | Risk and effect |
|---|---|
| `nvtx` | low: label existing wall-clock phases for Nsight Systems; requires CUDA-enabled torch |
| `parallel_inference` | medium: persistent thread pools fan out independent DROID/shared websocket clients |
| `profile` | low: record wall-clock phase timings without extra GPU synchronization |
| `skip_finished_inference` | high (shared websocket): skip finished slots and their render-query pressure; server RNG consumption changes |
| `sync_profile` | medium: phase timings with a device synchronization before and after every phase, so each bucket holds its own GPU work; attribution only, slower |

Retired (naming one is an error): `batched_cameras`, `ffmpeg_video`, `keep_context`, `minimal_backgrounds`, `parallel_dynamics`, `render_passes`, `reuse_scene`, `rowgroup_parquet`, `sensor_update_per_control_step`, `skip_warmup_renders`, `vectorized_scoring`.
<!-- END GENERATED: perf-switches -->

## `python -m realm`

| Command | Effect |
|---|---|
| `validate [--assets] [--matrix] [--out FILE]` | Check configs, catalogue and plans on the host; `--assets` also checks installed robot USDs; `--matrix` compiles every task x setting x profile cell with its rubric; prints JSON, exits 1 when invalid |
| `check-run PATH --repeats N [--task T] [--perturbation P] [--video]` | Check one cell's reports, trajectories and plan journal for completeness; prints `PASSED -- complete cell artifacts` |
| `audit [--out FILE]` | Report the original benchmark's capacity and language-grounding gaps |

## Other scripts

| Command | Purpose |
|---|---|
| `./setup.sh --docker \| --apptainer [--sif-path P] \| --assets [--data-path D] [--force-build]` | Build the image, fetch the catalogue ([Installation](Installation.md)) |
| `scripts/run_docker.sh`, `scripts/run_apptainer.sh` | Open the container or run one command in it ([Docker and Apptainer](Containers.md)) |
| `scripts/cluster_evals/run_evals_for_ckpt.sh` | One Slurm job per DROID cell ([Cluster runs](Cluster-and-Parallel-Runs.md)) |
| `python -m realm.assets.fetch --catalog \| --tasks [--verify-only]`, `scripts/prepare_assets.sh` | Fetch the SimReady packages / stage the shared-engine assets ([Installation](Installation.md)) |
| `python -m realm.assets.install_hdri hdri.zip` | Install the per-task DROID panoramas as `hdri:base__<task>` / `hdri:wrist__<task>` ([Tasks and perturbations](Tasks-and-Perturbations.md)) |
| `tooling/realm_viewer/videos_parquet_to_mp4.py RUN_DIR` | Extract MP4s from a run's video Parquet files |
| `tooling/profile_summary.py RUN_DIR` | Phase table of a `--perf profile` run ([Performance](Performance.md#profile-a-run)) |
| `tooling/realm_viewer/dashboard.py` (via `streamlit run`) | Results viewer ([Results and artifacts](Logging.md#results-viewer)) |
| `tooling/docs/task_catalogue.py`, `tooling/docs/reference_tables.py`, `tooling/docs/check_links.py` | Regenerate the task catalogue and these tables; check the docs' links |
