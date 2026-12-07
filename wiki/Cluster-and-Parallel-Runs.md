# Cluster runs

This page covers running many cells: one Slurm job per (task, setting) cell, several environments per simulator,
and keeping outputs separate. The generic Slurm templates are in `scripts/cluster_evals/`; add your site's account,
partition and resources when submitting.

## Prepare

Install the full asset set, including the Nucleus mirror, before using offline compute nodes
([Installation](Installation.md)). Then, on the submitting host:

```sh
export REALM_SIF=/path/to/realm.sif
export REALM_DATA_PATH=/path/to/realm/data
export REALM_LOG_DIR=/path/to/results
```

Jobs run through `scripts/run_apptainer.sh` ([Docker and Apptainer](Containers.md)); give each job its own
real-disk `REALM_TMP_DIR` (the batch launcher uses `tmp/<jobid>` and keeps it for diagnosis).

## Submit a DROID sweep

```sh
export OPENPI_SIF=/path/to/openpi.sif
scripts/cluster_evals/run_evals_for_ckpt.sh \
  --model_type openpi --policy_config pi05_droid --checkpoint_path /path/to/ckpt \
  --policy_run_dir /path/to/openpi --task_ids 0-7 --perturbation_ids 0-16 \
  --repeats 25 --max_steps 800 --horizon 8 --num_envs 1 --sim_preset physx --seed 1234
```

| Behaviour | Detail |
|---|---|
| Cells | One job per (task, setting). IDs take comma lists and inclusive ranges. Without lists: tasks 0-7 and settings 0-15; pass `--perturbation_ids 0-16` to include V-BG |
| Refused cells | Skipped (`UNSUPPORTED_BY_PERTURBATION`) |
| Policy server | Each job starts openpi in its own environment on port `--base_port` (8000) `+ perturbation_id + 100 * task_id`, waits up to 300 s for it and fails early if it exits |
| Check | Each job ends with `realm check-run` on its cell |
| Pass-through | `--perf`, `--background`, `--batched_inference`, `--robot`, `--control`, `--rendering_mode`, `--multi-view`, `--no_record`, `--no_render`, `--resume`; `--debug` uses the holding policy and no server |
| Defaults | `--sim_preset physx`, `--repeats 25`, `--max_steps 800`, `--horizon 8`, `--num_envs 1`, `--seed 1234` |

`--batched_inference` starts REALM's batch server ([Evaluating policies](Running-Evaluations.md#batching-and-parallel-calls)).
DreamZero needs a separately started server: its wrapper `scripts/clara/run_dreamzero_eval.sh` calls the deleted
`scripts/run_dreamzero_server.sh` and does not work.

## Isolate outputs

- Each cell owns `<run_id>/t<task_id>_p<perturbation_id>/`; never let two processes write one cell.
- The experiment's `metadata.json` records the expanded ID lists and settings for the viewer.
- Keep the command, image, asset and policy identities with the results.
- Resume uses each cell's identity file and committed artifacts, not CSV row counts
  ([Results and artifacts](Logging.md#commit-boundary-and-resume)). Scheduler status and Kit exit codes do not
  establish success; check the verdicts and artifacts.

## Clean up after each job

Inside a Slurm job the wrapper puts a per-job Kit cache (3-9 GB) and per-container overlays on the node's `/tmp`.
Every batch script that starts containers should remove them on exit (only this job's directories are touched):

```sh
source scripts/slurm_job_cleanup.sh
trap realm_job_cleanup EXIT
```

## Several environments per simulator

```sh
python -u examples/04_vector_evaluate.py --num_envs 16 --repeats 32 ...
```

`--repeats` rollouts run in waves of `--num_envs`; each slot has its own plan, policy state and action queue, and
rendering is wave-wide ([How an episode runs](Simulation-101.md#waves)).

- Plans do not depend on the wave size, but the journal records it: do not change `--num_envs` when resuming.
- V-BG, `room:` backgrounds, V-LIGHT and the shared engine's structural settings run one environment per wave
  ([the full rule](Tasks-and-Perturbations.md#parallel-waves---num_envs--1)).
- Try 1, 4 and 16 environments and increase only while throughput improves and memory allows; camera buffers and
  RTX scene memory usually limit before physics. Measured limits on a 48 GB L40S are in [Robots](Robots.md).
- Different tasks never share a wave: run one job per task.
