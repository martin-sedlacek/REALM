# Performance and profiling

This page covers the opt-in `--perf` switches, how to see where a run spends its time, and how to measure
throughput. Current numbers for every robot and engine are in [Profile](Profile.md) and
[Status](Status.md#speed-2026-11-15-1f5bc21). REALM runs one simulator process per GPU with many tiled
environments; plans, random draws, control rates, solver settings and policy image sizes never change for speed.

## Profile a run

```sh
python -u examples/02_evaluate.py --model_type debug --model_name debug --port 0 --viz none \
  --robot DROID --task_cfg_path REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml \
  --num_envs 16 --repeats 16 --max_steps 128 --horizon 8 --no_record --seed 1234 \
  --perf profile --experiment_name prof_droid_n16_h8 --log_dir /logs
uv run python tooling/profile_summary.py /logs/prof_droid_n16_h8/debug
```

`--perf profile` writes `performance.json` next to the reports: wall-clock seconds and call counts per phase
(`build`, `reset`, `control` with `control_*` on DROID, `physics`, `render`, `snapshot` with `snapshot_*`, `score`
with `score_*` on the shared engine, `policy`, `collisions`, `status`, `trajectory_bookkeeping`, `video_queue`,
`artifacts`). `profile_summary.py` prints whole-run and reset-excluded env-steps/s
(`steps / (elapsed - build - reset - artifacts)`) and the phase table.

`profile` adds no GPU synchronisation, so a phase can be charged for work another phase queued (asynchronous
physics often lands in `control` or `render`). For attribution run the same cell with `--perf sync_profile`, which
synchronises before and after every phase; take throughput from the `profile` run. Nested phases overlap; do not sum
them. Compare one change at a time on the same node with nothing else on the GPU, and keep the plan journals: a
profile with different plans measured a different scene.

## Switches and batching

`--perf name[,name]`; all are off unless named, the same on both engines, and journaled with the run.

| Switch | Effect |
|---|---|
| `profile` | Phase timings in `performance.json`, no extra synchronisation |
| `sync_profile` | The same with a CUDA synchronisation around every phase (`"synchronized": true`); slower, for attribution |
| `nvtx` | Labels the phases `REALM/<phase>` for Nsight Systems; needs CUDA-enabled torch |
| `parallel_inference` | One websocket connection per slot, called concurrently; slot order kept |
| `skip_finished_inference` | Shared websocket clients leave finished slots out of requests; can change the server's random draws |

`parallel_inference` and `skip_finished_inference` change how a policy server is called and need a real server to
judge. Naming a retired switch is an error that says why (`RETIRED_PERF_FLAGS` in `realm/config/perf.py`); the
retired ones became the default path or were removed. One-request batching is `--batched_inference`
([Evaluating policies](Running-Evaluations.md#batching-and-parallel-calls)).

DROID reuses a built scene for the next wave when the plans allow it; `--fresh_scenes` builds every wave. On PhysX a
reused wave is not bit-identical to a fresh one (distractor poses differ by up to 0.026 mm and 2.1 mrad after the settle; scores and
plans are equal), so pass `--fresh_scenes` when you need bit-exact builds.

## Measure on a GPU system

Preview the commands on any host:

```sh
uv run python tests/test_throughput.py --robot DROID --envs 1,4,16 --list
```

Inside the container, with fresh output directories (default engine; add `--sim_preset newton` for Newton):

```sh
python tests/test_throughput.py --robot DROID --out /logs/perf-droid
python tests/test_throughput.py --robot G1D --out /logs/perf-g1d
python tests/test_throughput.py --robot YAM_crank_bimanual_aligned_pd_control --out /logs/perf-yam
python tests/test_throughput.py --robot G1D --perturbation V-BG --modes cameras --out /logs/perf-rooms
```

Each sweep runs 1, 4 and 16 environments, blind, with cameras and with video, three waves each, with a holding
policy. `throughput.json` reports wall time, env-steps/s, simulated seconds per second and phase timings; a speedup
is rejected if the reports, trajectories or plans differ from the baseline. Use one switch at a time, and the same
`--background` in both arms. A pass does not approve image quality; check determinism with
`tests/test_determinism.py --perf SWITCH`.

### Nsight Systems

```sh
nsys profile --trace=cuda,nvtx,osrt --sample=none -o /logs/realm-droid \
  python examples/02_evaluate.py --viz none --robot DROID --model_type debug --model_name debug \
  --port 0 --experiment_name nsight --run_id droid --log_dir /logs --sim_preset physx \
  --num_envs 4 --repeats 8 --max_steps 200 --no_record --perf profile,nvtx
```

Inspect the `REALM/control`, `physics`, `snapshot`, `render` and policy ranges, CPU gaps and transfers.

## Choosing the wave size

Try `--num_envs` 1, 4 and 16 and increase only while throughput improves and memory allows; camera buffers and RTX
scene memory usually limit before physics. Short runs are dominated by scene build: compare several waves per
process. Split independent cells across GPUs with the [cluster launchers](Cluster-and-Parallel-Runs.md).

The design references, the list of optimisations already made and the scene-reuse equivalence measurements are in
the [archive](archive/User-Docs-2026-11-19.md#from-performance-wikiperformancemd-at-00b2f64).
