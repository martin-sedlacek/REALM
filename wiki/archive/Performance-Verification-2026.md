# Performance verification audit, 2026-11-07

Moved verbatim from [Performance verification](../Performance-Verification.md) on 2026-11-15. These are
Newton + OVRTX numbers from before the 2026-11-15 profile; the current throughput table is in
[Status](../Status.md). Superseded since: MuJoCo-Warp `njmax` / `nconmax` are now 4096 / 2048
(`realm/sim/newton_cfg.py`), not 1200 / 400.

This note audits the completed 2026-11-06 Newton + OVRTX camera runs and the saved DROID
collision-capacity patch. It does not claim trained-policy acceptance or original REALM parity.
The current target is cameras rendering at policy chunk queries, with unchanged controllers.

## Camera A/B audit

Evidence: `REALM_v2_shared/logs/merge_nc/ab-*/debug/run`, launched by
`REALM_v2/tmp/merge_val/queue3.sh` and `ev.sh`. Baseline is `ba03586`; the main side includes
CPU cleanup and later timing fixes (source fingerprints are in each run journal).
Each n=16 cell contains two waves of 128 debug steps with chunk lengths 8 or 32.
All six n=16 A/B pairs have complete, finite reports, plan journals and qpos/action Parquet
artifacts (`realm.artifacts.check_run`, rechecked on 2026-11-07).

| Robot / configuration | Chunk | Whole-run env-steps/s, baseline / main | Reset-excluded env-steps/s, baseline / main |
|---|---|---|---|
| DROID | 8 | 31.3 / 31.5 | 86.3 / 88.9 |
| DROID | 32 | 32.9 / 33.2 | 97.1 / 100.0 |
| G1D default scoring | 8 | 60.0 / 58.9 | 309.2 / 324.0 |
| G1D default scoring | 32 | 61.7 / 62.6 | 383.8 / 411.6 |
| G1D vectorized scoring | 8 | 59.7 / 61.9 | 317.1 / 335.9 |
| G1D vectorized scoring | 32 | 62.5 / 61.6 | 388.0 / 418.4 |

Reset-excluded throughput is `sum(report steps) / (elapsed - build - reset - artifacts)`.
Whole-run throughput retains those costs. These short A/B runs suggest modest improvement in
the evaluation loop, but do not demonstrate a large overall speedup or statistical confidence.
They run each pair once; node load, JIT/cache history and build costs affect the outcome.

G1D reports and all qpos/action samples are bit-identical for these pairs. Its normalized plans
match after excluding source/git provenance and simulation metadata. DROID plans match; its
non-deterministic Newton qpos differs by at most 1.65e-5 and actions by 1.1e-6. Some motion
metrics consequently differ. This does not establish bit-equivalence for DROID.

### Timing interpretation

`Timings` records CPU wall time without CUDA synchronization. Reset warm-up is also timed
inside control, physics, snapshot and render sections. The old `tmp/merge_val/nc_table.py`
subtracts build and artifacts, but retains reset in the quantity labelled "loop". For example,
DROID n=96 h32 is 94.2 env-steps/s by that formula, versus 204.7 after excluding reset
(whole-run 69.7). Its phase buckets cannot be ranked as pure GPU costs: asynchronous work can
be paid at the next synchronization, often in a different section. Shared-engine older runs
also lack separate render timing. Use a synchronized trace or profiler before selecting the
next control/physics optimization from these buckets.

The saved n=1 A/B runs used deterministic physics; n=4/16 performance runs did not. Do not
interpret their scaling as one consistent performance condition. Determinism is a correctness
mode and can be substantially slower or exceed Warp's signed-32-bit workspace limit at larger
world counts.

The saved Unitree h8 profiles are complete, but their rates retain the same reset/timing caveats:
G1_unitree n=16 whole-run/reset-excluded 56.5/278.7 env-steps/s, native 58.3/339.3.
These are 128-step debug runs, not evidence of task completion or calibrated policy behavior.

## DROID collision capacity

Newton's mesh-contact reducer has one buffer shared by all worlds. The default is 1,000,000
triangle pairs. `97e1d0c` increases it to 16,384 per world only when that exceeds the default
(62 worlds and up). This changes allocation, not control gains, integration rates or planned scenes.

Fresh camera acceptance (2026-11-07, `agent-a1a0ae58ecec0d2b1/tmp/capreuse/accept-20261106T234610Z/`,
`acceptance_summary.json`, every cell with complete finite artifacts and no runtime errors):

| Cell | Default buffer | Scaled buffer |
|---|---|---|
| 4 envs, h8, `--deterministic`, cameras | physics bit-identical to the scaled run (2352 arrays); reset images differ by 0.14-0.17 levels (renderer noise) | same |
| 64 envs, h32, cameras, reset-excluded env-steps/s | 173.4 | 173.4 |
| 96 envs, h32, cameras, reset-excluded env-steps/s | 195.0 | 194.3 |

On the integrated tree (`7403340`, `REALM_v2_wt_7403340/tmp/capacity/`) 128 envs without cameras
complete 96 steps: 99.8 s in total, 250.6 env-steps/s reset-excluded; the control phase takes
59.5 s against 3.5 s of physics, so DROID control, not Newton, bounds that cell. Rendered 128 envs
still exhaust OVRTX memory on a 48 GB L40S; no rendered-capacity increase is claimed.

Per-world MuJoCo-Warp capacity is a separate limit. The ten default scenes held for 60 steps at one env
peak at 906 constraint rows / 230 contacts (pick_water_bottle) and 658 / 170 (rotate_marker); with the
earlier `njmax=600` both overflowed and pick_water_bottle diverged. `424765f` sets `njmax=1200`
(`nconmax` stays 400); the hold passes 10/10 afterwards. Measured with
`REALM_v2_wt_7403340/tmp/scenes/scene_probe.py` (`tmp/scenes/nj2000/capacity.json`).

## DROID control batching

`bcaec57` + `4591611` on Newton + OVRTX with cameras rendering at h32, debug policy, 128 steps,
`put_green_block_into_bowl`, `ee_absolute`, not deterministic (`agent-a3fadba32dee9da81/tmp/droid_speed/verify-20261107/comparison.json`).
Plans are identical and every cell has complete artifacts.

| Envs | Base env-steps/s (whole run / rollout+reset) | Batched | Ratio |
|---|---|---|---|
| 16 | 21.7 / 42.3 | 22.9 / 46.9 | 1.06 |
| 64 | 52.5 / 75.8 | 63.5 / 88.6 | 1.21 |
| 96 | 61.0 / 80.6 | 72.0 / 92.2 | 1.18 |

Trajectories differ by at most 2.4e-5 rad (qpos) and 3.8e-6 (actions): float reordering inside the
batched IK; the archived deterministic 16-env joint A/B is bit-identical and the CPU tests check the
batched solver bitwise against per-env solvers. Signed-motion gates pass 6/6 (DROID and
DROID_realm_usd, joint / ee_absolute / ee_delta). Controller gains, rates and impedance arithmetic are unchanged.
