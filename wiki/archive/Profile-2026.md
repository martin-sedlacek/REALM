# Simulator profiles: earlier measurements (2026)

Moved verbatim from [Profile](../Profile.md) on 2026-11-15, when the 2026-11-15 L40S profile of both
engines (`1f5bc21`, in [Status](../Status.md)) replaced them as the current numbers. These were taken on
other trees, GPUs and settings: the frozen PhysX + Kit baseline on H200 (2026-11-13), the Newton + OVRTX
phase profiles, wall-clock estimates and G1 re-profile (2026-11-07 / 09), and the GPU memory model and
historical render-scale study. `--render_scale` / `REALM_RENDER_SCALE` no longer exist.

## Frozen PhysX + Kit baseline (2026-11-13)

Source `ede63bf` (2.5.4), H200-02, one dedicated H200 per run, 16 environments × 800 control
steps, debug hold policy, horizon 16, fixed small sensor presets, no video. Render on demand
with two captures on the same state at each query; no camera updates between queries.
DROID has external + wrist sensors; G1D and crank YAM retain their configured sensor sets.
No inference server. DROID uses the green-block twin; shared profiles use `G1/put_fruit_on_plate`
because transferred DROID twins currently support one environment, not a 16-env wave.

| Embodiment | Measured elapsed s | Reset/build/artifact-excluded s | Whole env-steps/s | Excluded-overhead env-steps/s | Render s / calls |
|---|---:|---:|---:|---:|---:|
| DROID | 104.6 | 74.9 | 122.4 | 170.8 | 14.92 / 52 |
| G1D | 87.7 | 69.1 | 146.0 | 185.3 | 23.00 / 50 |
| YAM_crank_bimanual | 135.1 | 112.5 | 94.7 | 113.7 | 71.32 / 50 |

All three runs have 16 complete 800-step episodes (12,800 env-steps), complete artifacts and
`realm check-run --repeats 16` PASS. DROID's two extra render calls are reset/warm-up;
800/16 = 50 query render events. Normal render passes per event remain two. DROID uses 15 Hz
control, G1D/YAM 30 Hz; these are control-step rates, not equal simulated durations.
The elapsed timers exclude process/Kit launch; cold process wall time is longer.
Phase timings are unsynchronized wall-clock measurements, not isolated CUDA kernel attribution.
DROID: build 24.15 s, reset 5.23 s, physics 47.25 s, control 6.63 s, render 14.92 s.
G1D: build 15.36 s, reset 2.05 s, physics+render 60.87 s (render 23.00 s included).
Crank YAM: build 16.45 s, reset 5.04 s, physics+render 104.35 s (render 71.32 s included).
Do not add the shared engine's render subset to physics+render again.

Evidence: `tmp/profile/physx_kit_20261113/`, `summary.json`, `summary.md`, `source.json`,
per-profile `performance.json`, report/action/qpos artifacts and logs. Jobs DROID `282542`,
G1D `282549`, crank YAM `282550`. Camera image acceptance is separately recorded in Status.
This is simulator throughput with a hold policy; it does not establish task-solving success.
Maintainer requested freezing this PhysX phase after recording these results, with drawers and
experts still parked. Subsequent work prioritizes Newton collider/contact integrity.

## Historical Newton + OVRTX measurements

Measured throughput, per-step cost split and wall-clock estimates for the Newton stack (`--sim_preset
newton`; the default engine since 2026-11-11 is PhysX + Kit RTX, profiled above): Newton
MuJoCo-Warp physics, the kitless OVRTX renderer, cameras on, render on demand. How to take a
profile yourself: [Performance](../Performance.md#profile-a-run). Optimizations and their
equivalence checks: [Performance](../Performance.md).

## Changes since the measurement

The cells below were measured on 2026-11-07 (frozen tree `5f7a515`). Two later changes alter them:

| Change (2026-11-08) | Effect on throughput |
|---|---|
| DROID: two MuJoCo-Warp substeps per 240 Hz physics step for the Robotiq linkage (`DROID_NEWTON_SUBSTEPS`) | DROID, 16 envs, horizon 8, idle L40S: 84 reset-excluded env-steps/s at one substep, 77 at two (default), 71 at four. An earlier 83 -> 48 was measured on a node shared with other GPU jobs and is retracted. The 96-env cell was not re-measured |
| Gripper velocity limits matched to the recordings, Dex1 passive follower | No measurable change on the bimanual family (same substep count; the finger slew is a clamp on the target) |
| Elliptic friction cones, impratio 10, on both engines | None: G1D n16 h8 271 vs 275, YAM_bimanual 215 vs 213, DROID two substeps 80 vs 77 env-steps/s (elliptic vs pyramidal) |

## Measurement (2026-11-07)

Final phase profile of the Newton + OVRTX stack (the default at the time) on one L40S with nothing else on the GPU (allocation
271838, frozen tree `5f7a515`, container `realm.sif`). Debug policy, cameras on, render on demand,
128 steps, one wave of `num_envs` episodes, `--seed 1234`, `--no_record`. Every cell ran twice:
`--perf profile` (unsynchronized; the throughput column) and `--perf sync_profile` (CUDA
synchronized around every phase; the split columns). Raw `performance.json` files and the driver:
`REALM_v2_wt_5f7a515/tmp/prof/`; the table is `tooling/profile_summary.py --root tmp/prof/logs`.

Whole-run throughput counts build and reset; reset-excluded is
`steps / (elapsed - build - reset - artifacts)` and is the steady-state number to compare.

| Cell | Episodes | Env-steps | Elapsed s | Build s | Reset s | Whole env-steps/s | Reset-excluded env-steps/s |
|---|---|---|---|---|---|---|---|
| DROID, 16 envs, horizon 8 | 16 | 2048 | 95.7 | 26.5 | 16.7 | 21.4 | 82.9 |
| DROID, 16 envs, horizon 32 | 16 | 2048 | 75.2 | 37.9 | 16.7 | 27.2 | 102.4 |
| DROID, 96 envs, horizon 32 | 96 | 12288 | 161.2 | 37.3 | 66.7 | 76.2 | 213.0 |
| G1D, 16 envs, horizon 8 | 16 | 2048 | 49.8 | 34.9 | 5.9 | 41.1 | 296.1 |
| G1D, 16 envs, horizon 32 | 16 | 2048 | 47.3 | 33.8 | 5.9 | 43.3 | 371.0 |
| G1_unitree, 16 envs, horizon 8 | 16 | 2048 | 53.6 | 35.7 | 5.8 | 38.2 | 253.4 |
| G1_unitree_native, 16 envs, horizon 8 | 16 | 2048 | 38.8 | 24.6 | 6.1 | 52.8 | 307.6 |
| YAM, 16 envs, horizon 8 | 16 | 2048 | 50.1 | 21.7 | 8.0 | 40.9 | 286.0 |
| YAM_bimanual, 16 envs, horizon 8 | 16 | 2048 | 55.3 | 24.1 | 9.0 | 37.0 | 229.3 |

Build and reset times are from the synchronized run (the unsynchronized run charges GPU work to
whichever phase waits for it; the two runs agree within 2 s). Build is the Kit / OVRTX stage load
and dominates every 128-step cell; a 16-env DROID reset is 17 s and scales with the environment
count (67 s at 96 envs), a bimanual-family reset is 6-9 s.

**Where a step goes (synchronized, per environment step, milliseconds).** Bimanual family: one
`physics_render` call per step holds the decimated Newton substeps and, when the policy asks for
a frame, the OVRTX capture (`render`, nested); the physics column is `physics_render - render`.
"Other" is `collisions + score + observe + status + bookkeeping`.

| Cell | Physics | Render | Other | Loop total | Render ms per capture (16 envs) |
|---|---|---|---|---|---|
| G1D, horizon 8 | 0.79 | 0.75 | 0.51 | 2.05 | 95.5 (16 captures) |
| G1D, horizon 32 | 0.78 | 0.19 | 0.46 | 1.43 | 98.8 (4 captures) |
| G1_unitree, horizon 8 | 1.32 | 0.72 | 0.60 | 2.64 | 92.6 |
| G1_unitree_native, horizon 8 | 0.67 | 0.73 | 0.60 | 2.00 | 93.0 |
| YAM, horizon 8 | 0.67 | 1.12 | 0.44 | 2.23 | 143.9 |
| YAM_bimanual, horizon 8 | 0.82 | 1.61 | 0.66 | 3.09 | 205.9 |

DROID (Isaac Lab environment, 16 Newton substeps per 15 Hz control step): the `control` and
`physics` buckets also hold the reset's settle substeps (3008 calls for 2048 loop substeps), so
the per-call costs are the attribution:

| Cell | Physics ms per substep call | Control ms per substep call | Render ms per capture | Snapshot ms per call |
|---|---|---|---|---|
| DROID, 16 envs, horizon 8 | 7.2 | 1.5 | 560 (18 captures) | 6.0 |
| DROID, 16 envs, horizon 32 | 7.2 | 1.5 | 1233 (6 captures, first one after reset included) | 5.7 |
| DROID, 96 envs, horizon 32 | 20.7 | 1.7 | 8185 (6 captures) | 23.2 |

Conclusions:

- **Bimanual family is physics-bound at long horizons and render-bound at short ones.** At
  horizon 8 the OVRTX capture (about 95 ms per 16-env frame on G1 rigs, 144 ms on YAM, 206 ms on
  YAM_bimanual with its second 960x720 wrist camera) costs as much as the physics; at horizon 32 the
  loop runs at 371 env-steps/s and render is 13 % of it. Scoring, collisions and bookkeeping are
  under 0.7 ms per env-step everywhere.
- **DROID is Newton-substep-bound.** (Measured at one MuJoCo-Warp substep per 240 Hz step; the
  Robotiq fix of 2026-11-08 runs two, which costs about 8 % on the n16 h8 cell: 84 -> 77 reset-excluded
  env-steps/s.) 16 substeps of 7.2 ms (16 envs) make a 15 Hz control step cost
  115 ms, about 7 ms per env-step, before the 3-camera capture (560 ms per 16-env frame, 35 ms
  per environment). The substep cost is per-call overhead, not per-environment work: 96 envs pay
  20.7 ms per substep, 2.9x the cost for 6x the environments, which is why reset-excluded
  throughput grows from 83 to 213 env-steps/s. Larger DROID batches are the lever; the earlier
  unsynchronized profiles that charged this time to `control` (19 s against 4.4 s synchronized)
  were attribution artefacts.
- **Build dominates short runs** (22-38 s per cell) and is a Kit stage-load cost independent of
  the engine; `reuse_scene` (see [Performance](../Performance.md)) removes it between waves.

## Wall clock for 128 episodes x 1000 steps

128,000 env-steps per embodiment at the best measured setting, from the reset-excluded rates
above. Totals add the measured build and reset per wave and assume the rate holds over 1000
steps (nothing in the loop depends on episode length). Early termination on success only
shortens them.

| Embodiment, best measured setting | env-steps/s | Loop time | Waves | Total, fresh scene per wave | Total, scene reused |
|---|---|---|---|---|---|
| DROID, 96 envs, horizon 32 (one substep) | 213 | 10.0 min | 2 (96 + 32) | 12.8 min | 12.2 min |
| G1D, 16 envs, horizon 32 | 371 | 5.8 min | 8 | 11.1 min | 7.1 min |
| G1D, 16 envs, horizon 8 | 296 | 7.2 min | 8 | 12.5 min | 8.6 min |
| G1_unitree_native, 16 envs, horizon 8 | 308 | 6.9 min | 8 | 11.0 min | 8.2 min |
| G1_unitree, 16 envs, horizon 8 | 253 | 8.4 min | 8 | 14.0 min | 9.8 min |
| YAM, 16 envs, horizon 8 | 286 | 7.5 min | 8 | 11.4 min | 8.9 min |
| YAM_bimanual, 16 envs, horizon 8 | 229 | 9.3 min | 8 | 13.7 min | 10.9 min |

- **DROID is at its practical batch maximum.** 96 envs used 45 GB of the L40S, so 128 in one wave
  does not fit, and the second wave of 32 runs below the table's rate: expect about 14 min at one
  substep. The current two substeps cost about 8 % at 16 envs (84 -> 77),
  so expect about 15 min until the 96-env cell is re-measured.
- **Larger bimanual waves.** The G1 rigs were re-measured at 64 and 128 envs (next section): the
  physics call is per-call overhead, so 128 envs in one wave run at 780-890 reset-excluded env-steps/s
  (G1D, G1_unitree, G1_unitree_native at horizon 8), about 3x the 16-env rate; one 128-env wave then
  takes 2.4-2.7 min of loop plus 60-75 s of build and reset for 128 episodes x 1000 steps, against
  11-14 min above. YAM and YAM_bimanual are still measured at 16 envs only (render-scale capacity
  numbers below). Horizon 32 is the better setting wherever the policy allows it (render falls from
  half the loop to 13 % at 16 envs).
- **Scene reuse** saves one build per wave (22-38 s) but carries the renderer-history and PhysX-cache
  differences listed in [Status](../Status.md#open); on Newton states agreed within 3 mm and images
  within 0.2 8-bit levels.

## G1 family re-profile and larger waves (2026-11-09)

Same method as the 2026-11-07 measurement (debug policy, cameras on, render on demand, one wave,
128 steps, `--seed 1234`, `--no_record`, `--perf profile` for throughput and `--perf sync_profile`
for the split), all on `DROID10/pick_spoon`. Tree `53efe20` for 16 / 64 envs (job 275858, l40s-02),
`d7bab23` for the 128-env G1_unitree cells (job 276138, l40s-06; see "128-env NaN worlds" below).
Raw data and drivers: `tmp/prof_g1u/` in the agent worktree recorded in the runbook stream
`realm_v2_isaaclab` (2026-11-09); tables from `tmp/prof_g1u/prof_table.py`.

| Cell, horizon 8 unless noted | Build s | Reset s | Whole env-steps/s | Reset-excluded env-steps/s | Simulated s per wall s (all envs) |
|---|---|---|---|---|---|
| G1D, 16 envs | 37.6 | 6.4 | 39.8 | 283 | 9.4 |
| G1D, 16 envs, horizon 32 | 37.9 | 6.3 | 42.0 | 353 | 11.8 |
| G1D, 64 envs | 38.2 | 14.7 | 118.0 | 632 | 21.1 |
| G1D, 128 envs | 38.1 | 31.9 | 173.3 | 836 | 27.9 |
| G1_unitree, 16 envs | 39.4 | 6.6 | 44.6 | 211 | 7.0 |
| G1_unitree, 64 envs | 38.6 | 14.7 | 120.3 | 618 | 20.6 |
| G1_unitree, 128 envs (`d7bab23`) | 32.7 | 30.8 | 180.6 | 777 | 25.9 |
| G1_unitree_native, 16 envs | 39.6 | 6.9 | 38.5 | 287 | 2.9 |
| G1_unitree_native, 64 envs | 42.6 | 15.4 | 120.6 | 647 | 6.5 |
| G1_unitree_native, 128 envs (`d7bab23`) | 42.0 | 30.4 | 169.1 | 889 | 8.9 |

Synchronized split (milliseconds; physics is `physics_render - render`, "other" is collisions,
scoring, observation, status and bookkeeping; one MuJoCo-Warp substep is a quarter of a physics
step, so 16 per 30 Hz control step and 8 per G1_unitree_native 100 Hz step):

| Cell | Physics per env-step | Render per env-step | Other per env-step | Loop per env-step | Render per capture | Physics per substep call |
|---|---|---|---|---|---|---|
| G1D, 16 envs | 0.90 | 0.78 | 0.60 | 2.28 | 100 | 0.90 |
| G1D, 16 envs, horizon 32 | 0.90 | 0.20 | 0.52 | 1.61 | 100 | 0.90 |
| G1D, 64 envs | 0.21 | 0.63 | 0.29 | 1.13 | 324 | 0.85 |
| G1_unitree, 16 envs | 1.54 | 0.80 | 0.70 | 3.04 | 103 | 1.54 |
| G1_unitree, 64 envs | 0.35 | 0.61 | 0.29 | 1.25 | 311 | 1.40 |
| G1_unitree_native, 16 envs | 0.77 | 0.79 | 0.71 | 2.28 | 102 | 1.54 |
| G1_unitree_native, 64 envs | 0.19 | 0.62 | 0.31 | 1.11 | 315 | 1.50 |

- **Env-steps/s does not compare across control rates.** G1_unitree_native steps at 100 Hz, so its
  higher env-steps/s is less simulated time: per simulated second it is the most expensive rig
  (2.9 simulated s per wall s at 16 envs against 7.0 for G1_unitree and 9.4 for G1D).
- **The official Unitree asset costs ~1.7x G1D per substep** (1.4-1.5 ms against 0.85-0.90 per call,
  both variants): it is the full 29-DOF body whose legs, ankles and waist are live joints
  (`realm/robots/unitree_g1.py`: legs and feet on the USD drive values, waist kp = kd = 10000), where
  G1D carries 18 DOFs. Locking the legs would remove that cost but changes the robot's physics, so it
  is not done.
- **Bigger waves are almost free in physics** (per-call cost is flat from 16 to 128 envs), so
  render dominates from 64 envs on: one 16-env OVRTX capture of the three 640x480 cameras is
  ~100 ms, 64 envs ~315 ms, 128 envs ~500 ms (0.5 of the 0.9 ms loop per env-step). Peak GPU memory
  (20 s nvidia-smi samples) was 13-16 GB at 64 envs and 23-31 GB at 128.
- **Same code, different day: +14 % physics.** The per-substep costs above are 14-17 % over the
  2026-11-07 table (G1D 0.79 -> 0.90, G1_unitree 1.32 -> 1.54). A same-GPU A/B (job 276024, l40s-05,
  two interleaved repeats) gave the 11-07 tree `5f7a515` 0.89 / 0.92 ms against 0.88 / 0.89 on the
  current tree for G1D and 1.46 against 1.46 for G1_unitree, and pyramidal cones with impratio 1
  (`REALM_MJWARP_OVERRIDES=cone=pyramidal,impratio=1`) 0.885 / 0.92 and 1.45: no code regression and
  no cost from the elliptic cones. Compare rates only within one allocation; across nodes and days
  expect about 15 %.

**128-env NaN worlds (fixed in `d7bab23`).** At 128 envs on `53efe20`, G1_unitree and
G1_unitree_native wrote no reports: 37-38 and 31 of 128 worlds had non-finite joint states from the
first control step, `sparc` raised `IndexError` on their NaN spectra and the process exited 1. The
failing worlds were exactly the outer ring of the 12 x 11 env grid (origins 40-44 m from the centre;
at 64 envs no origin is past 28 m). G1D at 128 never failed. Both rigs stand with their feet on the
floor, which was one shared grid-sized box (146 m at 128 envs) colliding with every world.
Scaling Newton's shared mesh-contact buffer with the wave (`372422b`, kept: it is world-shared like
DROID's) did not change the failure; one floor tile per env (job 276121) removed it (0 of 128). The
bimanual engine now collides the floor per env on Newton while the shared box stays as the visual
floor (`d7bab23`). Equivalence on a 16-env wave (job 276138): G1D joint trajectories bit-identical,
YAM within 5e-10 rad, G1_unitree within 3e-7 rad, the same as two runs of identical physics
(1.8-3e-7 rad, non-deterministic mode); recorded frames differ only by path-tracing / encoder noise
(no floor-shaped region in the difference). PhysX keeps the shared collider; `BIMAN_GROUND=shared`
restores it on Newton. Reports also survive a diverged world now (`2b85c08`: SPARC is NaN on a
non-finite profile, and the run prints `[realm] run N (env i): qpos non-finite from control step k`).

## GPU memory and how many environments fit (2026-11-09)

Peak per-process GPU memory (nvidia-smi, allocation 273991, idle L40S 48 GB), Newton + OVRTX, debug
policy. Physics, scene and objects are small: every robot is under 1.2 GB at 32 envs without
cameras, and DROID scenes with 1, 3, 5 objects or the VB-MOBJ distractor set differ by < 1.3 GB at
16 envs. The cameras are the cost. Memory fits `fixed + bytes x tiled pixels` to within 0.26 GB on
every run, where tiled pixels are each camera's OVRTX tiled framebuffer (`ceil(sqrt(N))` columns,
so 32 envs render 36 tiles, 128 render 132):

| Robot (cameras at 1x) | Fixed GB | Bytes per tiled pixel |
|---|---|---|
| G1D (3 x 640x480) | 3.4 | 253 |
| YAM (1280x720 + 960x720) | 4.0 | 282 |
| YAM_bimanual (1280x720 + 2 x 960x720) | 4.1 | 258 |
| DROID (2 x 1280x720) | 5.6 | 239 |

OVRTX renders with real-time path tracing and DLSS in "auto" mode, which at 1280x720 renders
internally at about 640x360 and upscales (forcing DLSS "performance" reproduces the default images
to the noise floor). The output-sized buffers still cost ~240 B/px.

**Historical render-scale measurements (before 2.5.4).** The relative option below has been
removed; current fixed presets and `--full-res` are documented in
[Running evaluations](../Observations.md#sensor-resolutions). These measurements
do not validate the smaller current defaults.

**Render scale (historical).** `--render_scale S` (or `REALM_RENDER_SCALE`) renders every camera at S times its
calibrated resolution with width, height and pixel intrinsics scaled together (same field of view),
and switches OVRTX to native antialiasing (`omni:rtx:post:dlss:execMode = rtxaa`; any other setting
via `REALM_OVRTX_SETTINGS`). Equivalence at the policy input (openpi `resize_with_pad` to 224x224,
8 scenes, reset frames; PSNR against the default 1x render):

| Setting | DROID external / wrist | YAM head / wrist | YAM_bimanual head / wrists |
|---|---|---|---|
| default, second run (noise floor) | 46 / 49 dB | 58 / 57 dB | 56 / 55-57 dB |
| 0.5, native AA (`--render_scale 0.5`) | 54 / 51 dB | 48 / 51 dB | 48 / 50-51 dB |
| 0.5, DLSS auto (a plain halving) | 43 / 38 dB, p99 error 12 | 35 / 36 dB, p99 22 | 34 / 35 dB, p99 24 |
| 0.33 (auto = native at this size) | 45 / 44 dB | 43 / 45 dB | 43 / 44-45 dB |

A plain halving under DLSS auto upscales from a quarter of the pixels and blurs every edge (the
difference maps are all edges); that is the earlier "halved resolution hurt the VLA" result. At 0.5
with native AA the DROID images are inside the default's own run-to-run noise.

Capacity at `--render_scale 0.5` (64 control steps, horizon 8, reset-excluded env-steps/s):

| Cell | Peak GB | Env-steps/s |
|---|---|---|
| DROID 16 / 64 / 96 / 128 envs | 10.0 / 25.2 / 36.9 / 45.2 | 72 / 135 / 148 / 161 |
| YAM 16 / 64 / 96 / 128 envs | 8.6 / 24.9 / 37.1 / 45.1 | 208 / 470 / 536 / 572 |
| DROID 64 envs at 0.33 | 8.4 | 165 |

128 envs fit at 0.5 with ~1 GB to spare on a 48 GB card; 0.33 leaves room for far more. Raw data:
`tmp/mem/`, `tmp/res/` (probes `tmp/res/res_probe.py`, comparison `tmp/res/compare.py`).
