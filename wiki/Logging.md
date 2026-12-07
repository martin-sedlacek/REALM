# Results and artifacts

This page describes what a run writes, how to check it, how resume works, and how to look at the results. Runs
write to `<log_dir>/<experiment_name>/<model_name>[/<run_id>]/`.

## Layout

```text
reports/{task}_{setting}.csv           one row per committed rollout (Result columns)
reports/{task}_{setting}.summary.json  cell aggregates and credible interval
plans/{task}_{setting}.jsonl           the sampled scene of every rollout, written before execution
plans/{task}_{setting}.run.json        execution identity, checked on resume
scenes/{task}_{setting}.jsonl          DROID: whether each wave's scene was built or reused, and why; with B-HOBJ, `physics`:
                                       the engine values each env's main stepped with (velocity cap, damping, ..., mass)
qpos/{task}.parquet                    joint trajectories, one row per setting and rollout
actions/{task}.parquet                 commanded actions
videos/{task}.parquet                  MP4 bytes, when recording
performance.json                       phase timings, with --perf profile
```

Both engines, the viewer and the checks share this layout. Report columns are listed in
[Result columns](Result-Columns.md); their meaning in [Simulator faults and metrics](Faults-and-Metrics.md).

## Check a run

```sh
python -m realm check-run /logs/EXPERIMENT/MODEL/RUN_ID --repeats 25 --video   # --video only when recording
```

It requires unique, complete report, trajectory and plan IDs and finite trajectories, and prints
`PASSED -- complete cell artifacts`. It does not decode images or judge physical behaviour. Simulator exit codes are
not evidence: Kit can exit 0 after an exception and segfault after a pass.

## Plan journals

Each line of `plans/*.jsonl` is one rollout: `run_id`, `seed`, `version`, `task`, `perturbation`, `wave_index`,
`num_envs`, `simulation` (on DROID: preset, physics, renderer, object assets, render mode and rates, device,
cameras, `--perf` switches, policy, background, catalogue and source hashes, Git commit) and the rollout's plan. DROID stores the full `env_spec` (objects, extents, poses, physics overrides, cameras, lights, instruction);
the shared engine stores the episode's `plan` with the resolved `BimanualKnobs` (`configuration`) and the registry
hash. `realm.realm_logging.read_plan_lines` reads both.

The execution identity in `.run.json` holds the source and configuration SHA-256, the Git revision and the
catalogue and registry hashes. Keep the image, asset and policy identities alongside
([Reproducibility](Reproducibility.md)).

## Commit boundary and resume

- Reports, summaries and Parquet files are written to a temporary file and renamed, after every rollout, so they
  are readable while a run is going and a failed write never replaces a good file.
- A fresh run replaces only the selected cell's rows and files.
- `--resume` requires the same source and configuration, seed, repeats and wave size (`.run.json`). Committed
  reports must form a contiguous prefix with matching artifacts; trajectory and video rows beyond it are removed and
  those rollouts rerun from their start.
- Runs written before the current identity format, or at another camera resolution, do not resume; start them fresh.

## Videos

| Engine | Layout | Rate |
|---|---|---|
| DROID | Base and wrist views side by side (2 x 2 grid with `--multi-view`), 480 px high | 15 fps; a frame at least every `--max_render_interval` steps |
| Shared | The robot's views | control rate / 3 |

Every recorded video streams through a bounded asynchronous queue into ffmpeg (H.264, `veryfast`, CRF 23), dropping
no frames. The encoder is `ffmpeg` on `PATH`, else `imageio_ffmpeg`'s bundled binary (in the image); a recording run
with neither stops before the simulator launches. `--no_record` turns recording off. Under render on demand the
videos are sparse between queries ([Render on demand](Render-On-Demand.md)); `--no-render_on_demand` films every
step.

Extract MP4s without changing the Parquet files:

```sh
python tooling/realm_viewer/videos_parquet_to_mp4.py /logs/EXPERIMENT/MODEL/RUN_ID
```

## Results viewer

```sh
REALM_LOGS=/path/to/logs uv run streamlit run tooling/realm_viewer/dashboard.py --server.port 8501
```

The viewer runs on the host without a GPU (`REALM_LOGS` defaults to `logs/`). Filters apply to plots, videos and
exports; "Unpack All Parquet Videos" writes MP4s next to their Parquet files. An experiment's `metadata.json`
(written by the cluster launchers) lets it check completeness against the intended budget. The "Causal Insights"
view shows statistical comparisons, not causal effects. The "Generate PDF Report" export is broken (it passes
matplotlib axes to Plotly functions).

## Compare runs

`realm.stats.compare_runs` rejects incomplete artifact sets and compares two runs' reports and finite trajectories.
