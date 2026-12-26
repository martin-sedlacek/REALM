# Running evaluations

This page covers running a policy on REALM: the entry points and presets, the policy adapters, full-benchmark runs,
resume, cluster jobs, and what a run writes. Run everything inside the container ([Quickstart](Quick-Start.md)),
headless with `--viz none`. `python examples/02_evaluate.py --help` lists every flag.

## Run one cell

```sh
python -u examples/02_evaluate.py --viz none \
  --task_id 4 --perturbation_id 13 --repeats 25 \
  --model_type openpi --model_name pi05 --host 127.0.0.1 --port 8000 \
  --experiment_name my_eval --run_id ckpt_5k --log_dir /logs
```

| Entry point | Defaults | Use |
| --- | --- | --- |
| `examples/02_evaluate.py` | 1 env per wave, 5 rollouts, logs under `/app/logs` | One environment at a time |
| `examples/04_vector_evaluate.py` | 4 envs per wave, 25 rollouts, logs under `/logs`, run ID `vec` | Several rollouts stepped together in one simulator |
| `examples/01_pi0_eval.py` | - | The Python API (`realm.run.eval.evaluate`) |

Both command-line entries write the same artifacts. Required: `--model_type`, `--model_name`, `--port`,
`--experiment_name`. `--model_name` only labels the output; the server decides the checkpoint. Unless given, the seed
is 1234, `--max_steps` 500 and `--horizon` (actions executed per policy query) 8. `--perturbation NAME` and
`--task NAME` select a cell by name instead of ID ([Task catalogue](Tasks.md)).

## Presets

| `--sim_preset` | Physics, renderer | Use |
| --- | --- | --- |
| `physx` (default) | Isaac Sim PhysX, Kit RTX | The release's gating preset |
| `newton` | Newton (MuJoCo-Warp), OVRTX | Measured and reported beside PhysX; see the [release notes](Release-Notes.md#known-limitations-on-newton--ovrtx) |
| `smoke` | Newton, Warp rasterizer | Plumbing tests only; its images are not representative |

`--physics` and `--renderer` override one half of a preset. Keep results from different presets, control modes,
backgrounds or camera sizes (`--res-2x`, `--full-res`) apart: they are different conditions.

## Policy adapters

An adapter turns REALM observations into one server's request and its answer into actions
(`realm/inference/client.py`, `ADAPTERS`).

| `--model_type` | Server and contract |
| --- | --- |
| `debug` | No server: holds the current joints with the gripper open (`--port` still required) |
| `openpi` | openpi websocket; 224 x 224 padded images, DROID gripper convention |
| `dreamzero` | DreamZero server; 320 x 180 images; requires `--multi-view` |

Websocket clients wait up to 300 s for the connection and 1800 s for each inference. Check that the server answers
before allocating a long run. By default the envs of a wave query the server one after another;
`--perf parallel_inference` gives each env its own connection and queries them concurrently.

## Full-benchmark runs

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

## Resume

Rerun the original command with `--resume`. Run ID, configuration, seed, repeats, wave size and source must be
unchanged. Completed rollouts with complete artifacts are kept, and the rest rerun from their start: interrupted
physics and policy state are not restored.

## Cluster jobs

Run one cell per job through `scripts/run_apptainer.sh`, with a policy server the job can reach:

- Give every job its own real-disk `REALM_TMP_DIR` and, when two jobs share a node, its own server port.
- Keep the V-BG cells of a sweep together: a cold room compiles its materials for about 15 minutes before its first
  frame ([render caches](Containers.md#render-caches)).
- Do not trust the exit code: Isaac Sim can exit 0 after an exception and crash at teardown after a clean run.
  Check the run with `python -m realm check-run <run dir>`.

## What a run writes

```text
<log_dir>/<experiment_name>/<model_name>/<run_id>/
  reports/<task>_<setting>.csv            one row per rollout (Result columns)
  reports/<task>_<setting>.summary.json   the cell summary
  plans/<task>_<setting>.jsonl            the sampled scenes, written before execution
  qpos/, actions/, videos/                trajectories and MP4s, as Parquet
```

The columns are listed in [Result columns](Result-Columns.md). `python tooling/realm_viewer/videos_parquet_to_mp4.py
<run dir>` extracts the videos; `REALM_LOGS=<logs> uv run streamlit run tooling/realm_viewer/dashboard.py` browses
runs on the host.

### Simulator faults

Three `stage` verdicts end one env early because the simulator, not the policy, broke it. The rest of the wave
continues.

| Verdict | Trigger |
| --- | --- |
| `PHYSICS_NAN` | The state went non-finite, or a pose read was unusable |
| `PHYSICS_DIVERGED` | The state is finite but impossible: a robot link or task object more than 25 m from its env origin, or an arm joint faster than 5x its velocity limit |
| `BLANK_FRAMES` | The env's views stayed blank for 2 s of sim time over at least 2 captures |

A faulted env is parked until the next reset so it cannot disturb the others. Its rollout is not scored
(`binary_SR` and `task_progression` blank) and counts in no statistic of the summary; a success reached before the
fault stands. When every env's views are blank at once, the renderer failed and the run stops with `BlankFrameError`.

### Cell summary

`summary.json` holds `rollouts` (scored rollouts), `successes`, `success_rate`, the equal-tailed 95 % credible
interval `success_ci95` (Beta(k+1, n-k+1)), `task_progression_mean`, the mean progression of failed rollouts
(`score_fail`), the means of the other numeric columns, and `sim_faults` (`{"PHYSICS_NAN": n, ...}`) when there are
faulted rollouts. An empty cell has no rate or interval.
