# Performance verification

How to accept a performance change, and the capacity limits that are set in code. The current measured
throughput (2026-11-15, `1f5bc21`, one L40S, 16 envs, both engines) is the speed table in
[Status](Status.md); the profiling workflow is in [Performance](Performance.md#profile-a-run). The
2026-11-07 Newton camera A/B, capacity and control-batching audit is in the
[archive](archive/Performance-Verification-2026.md).

## Accepting a change

- Run the baseline and the change on the same node type, same plans, same steps, and compare complete
  artifacts (`python -m realm check-run`); plans must match and trajectories must be identical or
  explained (Newton without `--deterministic` differs at the 1e-5 level from float reordering).
- Report both whole-run and reset-excluded throughput: reset-excluded is
  `sum(report steps) / (elapsed - build - reset - artifacts)`. Use the second run of two so render and
  shader caches are warm.
- `realm.performance.Timings` records CPU wall time without CUDA synchronization, and reset warm-up is
  timed inside the control, physics, snapshot and render sections. Asynchronous GPU work is paid at the next
  synchronization, often in another section: use a synchronized trace or profiler before ranking phases.
- `--deterministic` is a correctness mode: it can be much slower and can exceed Warp's signed-32-bit
  workspace at large world counts. Do not mix deterministic and non-deterministic runs in one scaling table.

## Capacity limits in code

| Limit | Value | Where |
|---|---|---|
| Newton mesh-contact reducer (one buffer for all worlds) | Newton's default 1,000,000 triangle pairs, raised to 16,384 per world above that (62 worlds and up) | `newton_cfg.newton_triangle_pairs`, `DROID_TRIANGLE_PAIRS_PER_WORLD` |
| MuJoCo-Warp constraint rows / contacts per world | `njmax` 4096, `nconmax` 2048 | `newton_cfg.MJWARP_NJMAX`, `MJWARP_NCONMAX` |

Rendered 128-env DROID waves exhausted OVRTX memory on a 48 GB L40S in the 2026-11-07 audit; no
rendered-capacity increase beyond that is claimed.
