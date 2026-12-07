# Simulator profiles

Measured throughput and cost splits of both engines. How to take a profile yourself:
[Performance](Performance.md#profile-a-run); how to accept a change: [Performance verification](Performance-Verification.md).
Earlier measurements (the H200 PhysX + Kit baseline, Newton phase splits, the GPU memory model, the render-scale
study) are in the [archive](archive/Profile-2026.md); the narrative of the P5 / P5c studies below is in the
[2026-11-19 archive](archive/Robot-Docs-2026-11-19.md#from-simulator-profiles-wikiprofilemd-at-4eaed9a).

Reading the numbers:

- Env-steps/s do not compare across control rates: DROID steps at 15 Hz, G1D and YAM at 30 Hz. Compare per simulated
  second.
- Phase timings are unsynchronised wall clock unless taken with `--perf sync_profile`; asynchronous GPU work can be
  charged to a later phase.
- DROID's `policy_observe` bucket (up to `91ca724`) became `policy` plus separate `status`, `collisions` and
  `terminal_snapshot` buckets; do not compare `policy_observe` with `policy` across commits.
- Env timer buckets are the same for every robot since d2b (stage 2): `control` and `physics` per physics substep,
  `score`, `render` and `observe` per control step. Before it the shared robots (G1D, YAM, Unitree) had
  `physics_render` (substeps and the in-step Kit render together) and no `control` / `physics`, and DROID had no
  `score` / `observe` (its `snapshot` is now inside `score`). DROID's `control` (the speed gate's bucket) keeps its
  meaning: the drive's substep control, every substep. A shared robot's `render` now also holds its frame work (crop,
  post-processing, blank check), which was in `observe`; do not compare those buckets across d2b.

## Current (2026-11-15, `1f5bc21`, L40S)

One L40S per run, 16 envs x 800 steps, debug hold policy, render on demand, the second run of two so the render
cache is warm (`tmp/profile/l40s_1f5bc21/`). Env-steps/s, whole run / excluding build and reset:

| profile | PhysX + Kit | Newton + OVRTX | Newton / PhysX (excl.) |
|---|---|---|---|
| DROID | 134.6 / 171.8 | 106.6 / 176.2 | 1.03x |
| G1D | 182.3 / 220.4 | 182.0 / 413.7 | 1.88x |
| YAM crank bimanual | 196.8 / 242.7 | 174.6 / 387.3 | 1.60x |

- Newton steps faster (G1D physics + render 16 s against 47 s on PhysX) but builds slower (33-37 s against 11-15 s),
  so short runs favour PhysX and long ones Newton.
- DROID on Newton, synchronised (T9, 2026-11-16, `bd531bc`, 16 envs x 800 steps, hold): physics 51.4 s (3.7 ms per
  240 Hz physics tick of two solver substeps), control 33.1 s, `control_readback` 1.6 s, the Coriolis term
  (`control_dynamics`) about 1.7 s per run.

## DROID step cost against G1D (P5)

**2.25x = 2.00 from 15 Hz vs 30 Hz control x 1.12 real cost.** P5, 2026-11-17, `533764e`, one L40S, Newton + OVRTX,
cameras on, render on demand, debug hold policy, 16 envs x 800 steps; DROID twin `put_green_block_into_bowl` against
G1D `DROID10/put_green_block_into_bowl` (the same seven objects). At the time DROID ran 16 ticks of 240 Hz x 2
substeps per control step, G1D 4 ticks of 120 Hz x 4 substeps; both use the same MuJoCo-Warp solver settings
(`mjwarp_solver_fields`).

| | DROID | G1D |
|---|---|---|
| Env-steps/s, excluding build and reset | 169.2 | 380.7 |
| Wall ms per simulated second, unsynchronised | 1419 | 1261 |
| Collision shapes / convex hulls per world | 311 / 292 | 123 |
| Mesh triangles / explicit shape pairs per world | 92,208 / 508,272 | 20,316 / 99,488 |
| Contacts / constraint rows per world | 65 / 100 | 82 / 120 |
| Collision pass / solver substep | 1.09 / 0.73 ms | 0.29 / 0.94 ms |
| Solver iterations used per world | about 3.2 | about 3.2 |

Where DROID's extra cost per simulated second comes from (synchronised wall ms, 16 envs):

| part | DROID | G1D | DROID - G1D |
|---|---|---|---|
| host impedance control, every 240 Hz tick (`control`) | 549 | 0 | +549 |
| Newton GPU, whole tick graph | 812 | 662 | +149 |
| of which collision (1.09 ms against 0.29 ms per pass, 240 passes/s each) | 261 | 71 | +190 |
| of which solver substeps | 310 | 482 | -172 |
| of which sensors | 19 | 49 | -30 |
| of which the rest of the tick graph (not split) | 222 | 61 | +161 |
| Isaac Lab around the tick (Newton host, `sim.step`, write, `scene.update`) | 321 | 529 | -208 |
| render | 135 | 204 | -69 |
| scoring (DROID `snapshot`; G1D `score` + `collisions` + `observe`) | 80 | 269 | -189 |
| rest of the loop | 69 | 147 | -78 |
| total, synchronised | 1965 | 1811 | +154 |
| total, unsynchronised | 1419 | 1261 | +158 |

- DROID's host impedance control (36.6 ms of a 131 ms synchronised control step) is the largest single part; G1D's
  implicit PD runs inside the solver.
- G1D's scoring row splits into `collisions` 206, `score` 56 and `observe` 7; its `scene.update` is 436 ms per
  simulated second (3.6 ms per 120 Hz tick).
- Counterfactual, speed only: DROID at 120 Hz x 8 ticks with 4 substeps ran 182.8 env-steps/s (1.08x), with no
  PHYSICS_NAN, drops or moved distractors under the hold policy. This is the current DROID tick.
- Impedance inside the CUDA graph (P5c option C): ceiling about 5 % after the GPU Coriolis term and the 120 Hz tick;
  not worth doing on current data.

## Shared engine: `scene.update` per entity (P5c)

G1D on `DROID10/put_green_block_into_bowl`, 16 envs x 800 steps, hold, Newton + OVRTX, `e329e0f`, 2026-11-18; every
entity's `update` timed with a CUDA synchronisation before and after:

| part, synchronised | ms per 120 Hz tick | share |
|---|---|---|
| `scene.update`, whole | 4.42 | 100 % |
| 7 filtered hand contact sensors (`contact_main`, 6 Dex1 finger / base links), 0.25-0.28 ms each | 1.84 | 42 % |
| 22 per-arm-body collision sensors, 0.058 ms each | 1.28 | 29 % |
| 7 rigid objects | 0.42 | 10 % |
| 3 cameras / articulation | 0.18 / 0.14 | 4 % / 3 % |

The contact read in scoring (`collisions`) is 6.0 ms per control step synchronised, `score` 1.9 ms. Unsynchronised
the loop is GPU-bound, so these synchronised costs bound, but do not predict, wall-time savings (T9 measured deferring
the sensor updates as no gain: 0.977x [0.92-1.03]).

## Robot support colliders (P5c-D)

The robot's static support (DROID's `desk_a01`) collides as reduced convex pieces built once for both engines
(`support_hulls` in `realm/sim/colliders/newton_coacd.py`; the rule is described under
[Engines](Engines.md#objects-and-colliders)). Measured on the desk, 2026-11-18:

| | Before | After |
|---|---|---|
| Pieces / hull vertices | 151 / 35,775 | 323 / 4,649 |
| Pieces PhysX's cook rejects (oblong) | 18 of 151 | 0 |
| Newton + OVRTX, env-steps/s (16 envs x 800 steps, hold) | 210.6 | 257.3 (1.22x) |
| PhysX + Kit, env-steps/s (unsplit pieces) | 160.0 | 162.2 |

- Worst piece distance from its source: 0.4990 mm (Euclidean, limit 0.5 mm).
- The shipped `support_<key>.npz` (238 KB) loads in under 1 s; without it the build decomposes once and fills the
  collider cache.

Task-object decomposition (Newton's importer, A31): each CoACD call runs in a one-thread child process from a pool of
one child per CPU (`REALM_COLLIDER_COACD_WORKERS`). Filling an empty collider cache for the 60 shipped components
takes 228-230 s wall on 16 workers (L40S node, two cold runs), against 1,690 s serially on one core. A warm cache
skips it. Re-measured 2026-11-22 over every plan and the object list: 61 components, 393-458 s on 8 workers, two
cold runs identical. The pieces are generated per install and pinned by digest, not committed
([Containers](Containers.md#coacd-pins)).

## Scene build (first wave, synchronised)

Build: DROID 39.6 s, G1D 34.7 s (34.2 s on `put_fruit_on_plate`). Newton + OVRTX, P5 cells:

| step | DROID s | G1D s |
|---|---|---|
| `InteractiveScene.__init__` | 29.4 | 25.6 |
| of which clone preparation (`ReplicateSession.__enter__`), almost all the OVRTX renderer start: settings bindings for the shader-cache redirect about 13.6 s, `create_renderer` about 6.6 s (cProfile) | 20.9 | 20.4 |
| of which spawning entities (REALM collider and mass rules, about 3.3 and 2.7 s under cProfile on DROID) | 4.9 | 1.4 |
| of which Newton replication into the builder (`ReplicateSession.__exit__`) | 3.6 | 3.7 |
| `sim.reset()`: `start_simulation` (model finalize about 3.1 s, sensor and camera initialisation) | 8.2 | 7.3 |
| `sim.reset()`: `initialize_solver` (MuJoCo-Warp model, collision pipeline) | 1.1 | 0.9 |
| everything else (scene cfg, catalogue, handles, simulation context) | 0.9 | 0.9 |

- The first reset adds 13.2 s on DROID (960 settle and warm-up ticks, 5.1 s of them physics; CUDA graph capture
  0.6 s) and 7.8 s on G1D (60 ticks). Warp module loads take about 0.5 s of each build.
- The OVRTX renderer start is about 20 s of every fresh build; a `reuse_scene` rebind costs about 0.05 s plus a
  3-4 ms renderer reset, so a reused wave skips it ([Performance](Performance.md)).

<a id="frozen-physx--kit-baseline-2026-11-13"></a>
The frozen PhysX + Kit baseline of 2026-11-13 (`ede63bf`, H200) is kept in the
[archive](archive/Profile-2026.md#frozen-physx--kit-baseline-2026-11-13).
