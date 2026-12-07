# Interactive Apptainer harness for REALM on Clara

Clara has no Docker. These scripts drive the REALM 2.x Apptainer image (`realm.sif`, built from
`.docker/realm.def` on `nvcr.io/nvidia/isaac-sim:6.2.0` with Isaac Lab main) from a held Slurm allocation, so you iterate
without `sbatch` queue time. Every path (`REALM_ROOT`, `REALM_SIF`, `REALM_DATA_PATH`,
`REALM_LOG_DIR`) comes from `scripts/clara/lib/paths.sh`, derived from the script's own location,
so a worktree's copy runs that worktree's code.

**Only artifacts belong in `tmp/`**: `tmp/interactive/logs/` for run logs, `tmp/<jobid>/` for the
per-job `/tmp` bind.

## Getting an allocation

```bash
salloc --no-shell --job-name=realm-interactive --partition=l40s --nodes=1 \
       --cpus-per-task=32 --gres=gpu:L40S:1 --mem=120G --time=24:00:00
srun --jobid=<ID> --overlap nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv
```

That second line is not optional: a GPU Slurm hands you is not necessarily empty.

## The two entry points

| | |
| --- | --- |
| `rr` | runs a command inside the container (`scripts/run_apptainer.sh` with the paths from `lib/paths.sh` and a per-job `/tmp`). |
| `go` | runs a script inside the held allocation `ALLOC`, tees to `tmp/interactive/logs/<name>.log`, appends an explicit `### EXIT_CODE=` marker. Refuses a non-RUNNING allocation and a non-executable script. |

**Always set `ALLOC`.** `go` falls back to a hard-coded job id (`190155`) that is long gone, so
without it every call fails with "allocation 190155 is not RUNNING".

The example uses the `smoke` preset (Newton, fast); drop `--sim_preset` for the default PhysX + Kit.

```bash
./scripts/clara/interactive/rr python -u examples/02_evaluate.py --viz none --task_id 0 --sim_preset smoke \
    --model_type debug --model_name debug --port 8000 --experiment_name probe --log_dir /logs
ALLOC=<ID> ./scripts/clara/interactive/go smoke ./scripts/clara/interactive/rr python -u tests/test_single_task.py
```

## Everything else

| file | what it is for |
| --- | --- |
| `check_run.py` | the REALM pass criteria; exit 0 alone is not one of them. `--repeats N` also demands the full rollout count and `--newer-than EPOCH` that the artifacts are *this* run's; `sbatch_eval_pi05.sh` gates on it |
| `sbatch_eval_pi05.sh` | self-contained pi0.5 eval: own policy server, eval (`VEC=` num_envs, default 4; `SIM_PRESET=`, default `physx`), gate |
| `sbatch_eval_twins_pi05.sh` | pi0.5 on the REALM10 twins: own server, every built twin (`TASKS=` to pick) at 16 envs x 16 repeats, horizon 8, `SIM_PRESET=physx` by default (`newton` for Newton + OVRTX), `--perf profile`, per-task timeout (`TASK_TIMEOUT=`, 5400 s) and GPU-memory log, each task gated by `check_run.py`. Submit from a frozen worktree (it refuses a dirty tree); `DRY_RUN=1` prints the commands |
| `pi05_server.sh` | resident pi0.5 policy server (`PORT=`, default 8000) for a held allocation; a batch job must pick its own port, see below |

## Five traps these encode

1. **Use `run_apptainer.sh`.** It explicitly invokes the shared entrypoint that activates the
   Isaac Lab venv and Kit environment. Bare `apptainer exec ... python` skips that setup.
2. **Never `bash -lc` inside the container.** Apptainer binds `$HOME`, so a login shell re-sources
   the host `~/.bashrc` and can shadow the container's python.
3. **The exit code is not a verdict.** Kit hard-exits 0 after an unhandled exception and can
   segfault at teardown after a pass. Count report rows (`check_run.py`), scan the log.
4. **Pass `--viz none`.** Headless is a launcher flag now, not an environment variable; a run
   without it may try to open a Kit window on a node with no display.
5. **One port per job.** An L40S node has 8 GPUs, so two of your jobs can land on one node. Two
   policy servers on a fixed `8000` collide: the second dies on "address already in use" and its
   eval silently talks to the first job's server until that job ends. Both sbatch launchers use
   `8000 + job id % 1000`.
