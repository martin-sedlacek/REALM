# Status

What is the default, what is validated on GPU, what is parked and what is open, on `main` (VERSION 2.5.9).
Update this page when an item changes state; acceptance needs printed verdicts and complete evidence
([Verification](Verification-Protocol.md)). The dated log this page carried until 2026-11-15 (handovers,
per-commit GPU checks, job ids, superseded results) is in [archive/Status-2026.md](archive/Status-2026.md).
Newton-specific open work is in [Newton TODO](Newton-TODO.md); original-REALM parity in
[Benchmark parity](Benchmark-Parity.md).

## Defaults

| Setting | Default | Alternative |
|---|---|---|
| Physics, every embodiment | Isaac Sim PhysX (`--sim_preset physx`, `realm.sim.presets.DEFAULT_PRESET`; since 2026-11-11) | `--sim_preset newton`: Newton (MuJoCo-Warp); open list in [Newton TODO](Newton-TODO.md) |
| Renderer | Isaac Sim (Kit) RTX | OVRTX (with Newton); Warp rasterizer (`smoke` preset) for plumbing only |
| DROID twin objects | On PhysX: the SimReady package behind each registry stand-in, with its shipped SDF collider (`realm/assets/shipped.py`; its material only until `material-unify`), collider rules `auto`. On Newton: the registry wrappers (REALM convex hulls). One task YAML, one plan for both | `REALM_SHIPPED_ASSETS=off`: wrappers on PhysX too; `REALM_COLLIDER_RULES=off`: no REALM collider rule |
| Object masses | One material-density mass rule for both engines and the planner (`realm/assets/mass_rule.py`, applied at spawn by `realm.sim.mass.apply_mass_rule`) | None |
| Object materials | One material per material class (`realm/assets/contact_material.py`, the mass rule's classification), bound at spawn on every collider on every engine: one coefficient, restitution 0, combine `max` (PhysX set to MuJoCo's rule; since 2026-11-22, confirmed delivered on both engines). Supports keep their declared coefficient (shared table 0.7); shared pads 2.0 on both engines. See [Simulation truth](Simulation-Truth.md#object-materials-one-rule-every-engine) | None |
| Camera cadence | Render on demand: cameras render when a policy or debug policy requests an action chunk (the chunk length comes from the model) and for recorded video frames | `--no-render_on_demand` renders every step |
| Camera size | Fixed small sensors (DROID external/wrist and YAM head 320 x 180; YAM wrists and G1D head/wrists 320 x 240) | `--full-res`: native sizes (DROID/YAM head 1280 x 720, YAM wrists 960 x 720, G1D 640 x 480). `REALM_FULL_RES=1` is read once, at the config boundary (`realm.config.engine.full_res_or_env`): an explicit `full_res` argument wins, and the CLI passes its flag, so on the CLI the flag decides. Both engines' resume identity records `full_res` (since 2026-11-16): a resume at another resolution is refused by name, and every run identity written before that date changed, so those runs do not resume (start them fresh) |
| DROID scenes across waves | Reused on both presets (since 2026-11-17): a wave whose plan `realm.sim.layout.reusable` accepts against the plan the scene was built for is rebound instead of rebuilt; on OVRTX the renderer's history is reset (ovrtx `Renderer.reset`). Each wave's choice, and why a rebind was refused, is journalled in `scenes/<task>_<perturbation>.jsonl` | `--fresh_scenes`: build every wave (bit-exact builds). `--perf reuse_scene` is retired |
| Controllers | DROID impedance law every 120 Hz physics tick (both engines) with zero implicit arm PD; G1/G1D/YAM joint PD | None. Do not retune for alignment (see below) |
| Recorded video | Streamed through the bounded asynchronous ffmpeg encoder on both engines and every robot (since 2026-11-17; G1D recording 2.30x faster, same scores and trajectories, a different encode of the same frames) | `--no_record`. `--perf ffmpeg_video` is retired (always on); the PNG spool and in-memory frame list are gone |
| Run artifacts and stepping | Parquets rewritten after every rollout (readable during a run); DROID warm-up renders 30 frames; shared scene buffers update after every physics substep; each DROID wave that is not rebound builds a fresh simulation context | None: `--perf rowgroup_parquet`, `skip_warmup_renders`, `sensor_update_per_control_step` and `keep_context` are retired (2026-11-17; no measurable gain, `keep_context` crashed on Newton) |
| `--perf` switches | Off. What remains: `profile`, `sync_profile`, `nvtx` (diagnostics), `parallel_inference`, `skip_finished_inference` (need a real policy server to judge) | [Performance](Performance.md#switches-and-batching); naming a retired switch is an error |
| Seed, episode, shared default task (d4c, 2026-11-21) | One seed, 1234 (`realm.config.shared.DEFAULT_SEED`), on every entry, request (`PlanRequest`, `WaveRequest`), launch and tool; `--max_steps` / `--horizon` are the robot's (`DroidFranka` 500 / 8, `SharedSuiteRobot` 1200 / 15) on every entry; a shared robot given only `--task_id` runs the twin `REALM_DROID10_TWIN/<task>` (DROID's scene, `hdri:twin__<task>`, one env per wave, drawers refused) | Pass `--seed`, `--max_steps`, `--horizon`, `--task SUITE/name` |
| Determinism gate | `tests/test_determinism.py`: PhysX and the shared robots run `--deterministic` and must match exactly. DROID on Newton runs without it (the dense solver refuses nv > 60; the DROID scene has 73) and must stay within Newton's fresh-vs-fresh spread: plans and discrete report columns equal (the solver's contact / row peaks within 24 / 3 on Newton 1.9), trajectories within 1e-5 (since 2026-11-17) | None |
| Kit crash reporter | Offline on every launch (`realm.sim.launcher.OFFLINE_CRASH_REPORTER`, since 2026-11-21): breakpad writes the minidump uncompressed and keeps it in `/crashreporter/dumpDir` (`<REALM_DATA_PATH>/isaac-sim/kit/data/Kit/IsaacLab/3.0` under `run_apptainer.sh`), uploads nothing and skips re-uploading old dumps. Kit's defaults zipped, uploaded to services.nvidia.com and deleted every dump; two startup crashes hung in the zip step until scancel | `--kit_args "--/crashreporter/<key>=<value>"`: a setting the caller names wins |

Control / physics rates: DROID 15 / 120 Hz on both engines (Newton ticked at 240 Hz until P5c, 2026-11-18);
G1, G1D, YAM and G1_unitree 30 / 120 Hz; G1_unitree_native 100 / 200 Hz; a robot carrying a swappable gripper
steps PhysX at 480 Hz. Newton runs 4 MuJoCo-Warp substeps per tick on every profile
(`realm.config.engine.NEWTON_SUBSTEPS`) and refreshes contacts at 240 Hz (`REALM_NEWTON_COLLIDE_HZ`).

DROID has one robot definition since 2026-11-29 (maintainer): `realm/robots/definitions/droid.yaml`, the Isaac Sim
Nucleus `franka.usd` with `Gripper=Robotiq_2F_85`, behind `DROID`, `DROID_ee_control` and `DROID_ee_delta_control`.
`DROID_realm_usd` (the 1.x in-repo `droid.usd`, NVIDIA RoboLab CC BY-NC-SA 4.0), `DROID_specialist` and `DROID_yubi`
were removed with their USDs, occupancy, notice and tests; the repository carries no NC / SA file. The DROID-wrist
stream-clock tests cited below (`test_droid_wrist_*` in `tests/test_grippers.py`) went with them. Their leftovers
followed (maintainer, 2026-11-29): the YUBI-on-DROID mount and flange (`grippers.yaml` `mounts.droid`,
`yubi.flanges.droid`, `yubi_droid.usd`), the unused `panda_robotiq_85.urdf` / `panda_robotiq_description.yaml`, and the
DROID engine's wrist stream clock, wrist fisheye post-processing and gripper mirror joint, which only those variants
used. The YUBI grippers, their G1 / YAM mounts and the shared robots' fisheye, stream and mimic paths stay.

## Supported scope

| Area | State |
|---|---|
| Embodiments | **DROID, YAM (single, bimanual, crank bimanual) and G1D** supported. `G1`, `G1_unitree`, `G1_unitree_native` and the G1 gripper profiles are parked ([Long-term TODOs](Long-Term-TODO.md)); their code, assets and evidence are kept |
| DROID suite | The REALM10 twins (`REALM_DROID10_TWIN`, the only DROID suite): 10 executable twins x 17 settings on DROID (the drawers since R1.7). `open_drawer` / `close_drawer` raise `NotImplementedError` for every other robot (the per-robot list in `realm/config/robot_tasks.yaml`, read by `realm/environments/availability.py`). push_switch SB-VRB is a declared planner refusal for every robot ("no compatible skill for push": the cell planned equal to Default); on the shared twins (G1D, YAM) this moved 12 golden entries, 3 seeds x 4 robots (2026-11-27) |
| PhysX + Kit | Accepted for the eight non-drawer twins (maintainer, 2026-11-12) on existing evidence and targeted checks; no blanket rerun is owed. Frozen state before the Newton and gripper merges: tag `physx-kit-frozen-20261113` (2.5.4) |
| Newton + OVRTX | Twin matrix validated at `1f5bc21` (below); merges straight into `main` |
| Swappable grippers (Specialist, YUBI) | PhysX + Kit only; both env constructors refuse a gripper robot on Newton ([Grippers](Grippers.md)) |
| Scripted experts | Parked and removed from `main` (on branch `wip-experts`, with the AIRoA-0 scripted data generator; [Long-term TODOs](Long-Term-TODO.md)). Five unread `RobotKnobs.expert_*` fields stay because plans record them; they go with the next change that moves every plan hash |
| Trained policies | Deferred; short DROID debugging sessions only. Not a completion gate |

## Validated on GPU

### Newton + OVRTX twin matrix (2026-11-15, `1f5bc21`)

Seed 0, all 5 profiles (DROID, G1D, YAM, YAM_bimanual, YAM_crank_bimanual) x 17 perturbations:
**651 PASS, 0 FAIL, 0 review** of 651 runnable cells; 3,083 objects, **0 off support, 0 sunk, 0 nonfinite**,
peak object speed 1.17 m/s (V-SC settle). Two DROID cells (`put_banana_into_box` V-SC, `rotate_mug` S-MO)
segfaulted once mid-run (numpy / Warp, no verdict) and passed on rerun; the crashed attempts are kept
in `tmp/newton_matrix_final/infra_segfaults/`. Output: `tmp/newton_matrix_final/` (scripts `prepare.sh`,
`worker.sh`). One-task Newton gallery (`put_green_block_into_bowl`, 17 kinds x 5 examples): 17/17 ok, 0 flagged
(`tmp/gallery_newton_1f5bc21/`). What the matrix checks and how to run it: [Newton matrix](Newton-Matrix.md);
the general fixes that got Newton here and where they live in code: [Newton TODO](Newton-TODO.md#fixed-and-where-in-code).
Since P6s2c1 (2026-11-18) its saved plans (`input.json`) of the shared robots, and every saved plan or journal
(`plans/*.jsonl`) of a shared-robot twin run written before c1, **do not load or resume**: a shared robot's twin
plan is now the DROID `ScenePlan` with `EnvSpec.transfer`, and the shared engine refuses a plan embedding
`droid_source` by name. Replan (`twin_matrix prepare` without `--plans`): the draws are the same
(`tests/test_twin_plan_format.py`). DROID's saved plans are unchanged and still load.

### Speed (2026-11-15, `1f5bc21`)

One L40S each, 16 envs x 800 steps, second run of two so the render cache is warm
(`tmp/profile/l40s_1f5bc21/`); env-steps/s, whole run / excluding build and reset:

| profile | PhysX + Kit | Newton + OVRTX | Newton / PhysX (excl.) |
|---|---|---|---|
| DROID | 134.6 / 171.8 | 106.6 / 176.2 | 1.03x |
| G1D | 182.3 / 220.4 | 182.0 / 413.7 | 1.88x |
| YAM crank bimanual | 196.8 / 242.7 | 174.6 / 387.3 | 1.60x |

DROID against G1D on Newton (P5, 2026-11-17, `533764e`, 16 envs): 169 against 381 env-steps/s,
**2.25x = 2.00 from 15 Hz vs 30 Hz control x 1.12 real cost**. It is not a 2.25x cost gap: a DROID env-step
simulates twice as long. Per simulated second DROID costs 1.12x G1D, mostly its host impedance control
every 240 Hz tick and denser colliders ([Profile](Profile.md#droid-step-cost-against-g1d-p5)).
Since P5c-B (2026-11-18) the joint-mode Coriolis term runs on the GPU, so a tick no longer waits for the queued
physics: 167.2 -> 198.0 env-steps/s (1.18x; 3 runs each, [164.7-170.3] and [194.6-201.0]) on the same cell.
Since P5c (2026-11-18) DROID ticks at 120 Hz on Newton as on PhysX, with PhysX's joint7 armature 0.03 on both:
196.5 [190.6-200.1] -> 210.5 [208.4-212.2] env-steps/s (1.07x, 3 runs each). Measured under the object-push
probe (8 twins x 16 envs, 640 objects per run): objects pushed off the desk 3.46 % at 120 Hz (6 runs, 133 / 3840)
against 2.99 % at 240 Hz (6 runs, 115 / 3840: 3 with joint7 0.01, 2.55 %, and 3 with 0.03, 3.44 %); the tick
itself moves it by +0.02 % (both with 0.03), the armature from 2.55 % to 3.44 % (+0.89 +- 0.47 %, both at 240 Hz).
One PHYSICS_NAN in 1,920 rollouts (240 Hz with 0.03, put_banana_into_box, step 222); none at 120 Hz.
Since P5c-D (2026-11-18) the robot's static support (DROID's mounting desk) collides on both engines as its
decomposition pieces reduced to sub-hulls within 0.5 mm and cut to PhysX's GPU convex limits: 151 CoACD pieces,
35,775 hull vertices -> 323 pieces, 4,649 vertices. A cold build reproduces them bit for bit (hash
`c4c9c250397e77de`), and PhysX's first cook reports no CPU-fallback piece
([Simulation 101](Simulation-101.md)). Newton: 210.6 [207.9-212.8] -> 257.3 [253.7-260.1] env-steps/s (1.22x,
3 runs each, interleaved). The pieces ship in the repository as a derived file
(`realm/sim/colliders/derived/support_<key>.npz`, 238 KB), so every build loads the same pieces in under 1 s.
Build seconds against main, interleaved: PhysX 42.4 -> 43.3 cold and 13.4 -> 13.0 cached; Newton 97.7 -> 60.5 cold
and 38.3 -> 28.1 cached (main's importer no longer decomposes the desk). Without a matching file (a new support, a
changed rule), a build decomposes once per collider cache, about 95 s.
Since the B1 fix (2026-11-28, `2bb41c93`) a PhysX wave that varies an object across envs spawns that object once per env
(no variant prototype shared by several envs; objects the wave does not vary stay shared). Build seconds, SB-VRB
`put_green_block_into_bowl`, before -> after: 20.8 -> 34.8 at 8 envs, 26.3 -> 37.0 at 16, 43.2 -> 52.4 at 64; step time
within shared-GPU noise, peak GPU memory <= 10 GiB. Uniform waves and Newton are unchanged ([Known issues](Known-Issues.md)).
Since the CoACD track (A31, merged 2026-11-19) every CoACD call of Newton's importer runs in the
same one-thread child process, built ahead in a pool of one child per CPU (`REALM_COLLIDER_COACD_WORKERS`); before,
in-process CoACD gave different pieces on 56 of 60 shipped components between two runs, so Newton's task-object
colliders depended on whose cache a run used. 55 shipped objects go through it (40 of 148 twin objects over all
settings, 24 of 110 BIMANUAL entries). The 10 mm hull test is measured in metres at the shape's scale (it was in
mesh units; one shipped case flips: bottle_of_water's cap at one pick_water_bottle VB-MOBJ scale). Serial cold cost
1,690 s on one core; the pool's cold wall time is 228-230 s on 16 workers ([Profile](Profile.md)). The child
gives the same pieces on the login node and an L40S node (60 of 60 components). Tier 2 against main: PhysX e2e equal
on 11 of 11 columns; Newton discrete columns equal between two cold runs and against main; det_DROID and det_G1D
(fruit task) pass on Newton. Newton validity, new vs main x2: hold and sweep 0 off-desk / toppled / ejected /
non-finite on all three; push 27 off the desk of 640 (main 26, 29), 25 ejected (27, 28), 0 PHYSICS_NAN (1, 0).
Newton speed, 16 envs x 800 steps, hold: 257.5-261.7 env-steps/s (main 254.9-260.5). No stage outcome moves.
Newton validity with these pieces: hold and sweep have 0 off-desk, toppled, ejected or non-finite on 8 twins.
Push: 28 and 23 objects off the desk out of 640 per run (4.4 %, 3.6 %), with 0 PHYSICS_NAN in 256 rollouts.
Over all 6 runs with the rule (this round and round 4) that is 144 / 3840 = 3.75 %, against main's 3.46 %.
Resting poses: 608 / 640 within 0.5 mm of main's, against 605 / 640 between two runs of main.
The round-4 measurements below are of the unsplit pieces (146, round 4). PhysX + Kit: 160.0 -> 162.2 with hold,
sweep and replay bit-identical on 8 / 8 / 7 twins.
On Newton, objects pushed off the desk 3.63 % (4 runs, 93 / 2560: 4.8, 3.1, 3.6, 3.0 %) against 3.46 % before
(6 runs); hold and sweep 0 off-desk, toppled, ejected or non-finite. The resting poses after the settle differ
from main's as much as two fresh runs of main differ from each other: 609 / 640 objects within 0.5 mm against
605 / 640, median 0.7 um both; the larger moves are round objects with two resting states up to 1 cm apart, on
main too. The first frames differ at the same level (base mean |diff| <= 0.95 / 255 against 1.18 / 255).
Two PHYSICS_NAN in 384 push rollouts (put_banana_into_box, steps 81 and 113; none in main's 768 at 120 Hz): the
whole env goes non-finite in one step with every object at rest and the banana in the box, as in main's 240 Hz one.

Newton steps faster (G1D physics+render 16 s vs 47 s) but builds slower (33-37 s vs 11-15 s). DROID on Newton
pays for physics, not control: unsynchronised, asynchronous physics is charged to the control phase's first read;
synchronised (T9, 2026-11-16, `bd531bc`, Newton + OVRTX, 16 envs x 800 steps, hold policy) physics is 51.4 s,
control 33.1 s, its readback 1.6 s and the Coriolis term about 1.7 s.
DROID's `policy_observe` bucket (up to `91ca724`) is now `policy` plus `status`, `collisions` and
`terminal_snapshot`; the two do not compare across commits.
Per-embodiment phase splits and older measurements: [Profile](Profile.md).

### PhysX + Kit on the shipped twins (2026-11-11)

The 8 non-drawer twins x 17 kinds (134 cells; the planner refuses push_switch SB-NOUN / VSB-NOBJ), 8 envs,
seed 1234, support probe with a per-substep ejection count: 0 NaN, 0 crashes, 1 of 4,008 objects off its
support with rules `auto`, no collision-driven ejection after the tray-orange fix. Acceptance bar
(maintainer): a low off-support rate is expected from object geometry; collision-driven ejections, NaN and
crashes are defects. The DROID scripted expert (now on branch `wip-experts`) solved all 8 non-drawer twins on this
configuration (before the mass rule below). Detail: [archive](archive/Status-2026.md#open).

Camera review of the 2.5.4 sensor sizes: 22 paired views, sensor PSNR 35.6-40.9 dB against native captures at the
policy's 224 x 224 input (JPEG-based; not a policy-success equivalence).

### Control alignment against real trajectories

Replaying recorded joint commands from real datasets (DROID 1.0.1, ABC YAM, public Unitree G1 data; arms and
torso only) and comparing to the recorded states. Mean absolute error, sim vs real:

| Robot | Joint | EE position |
|---|---|---|
| DROID | 0.027 rad | 16.6 mm |
| G1 | 0.017 rad | 15.0 mm |
| G1D | 0.018 rad | 14.3 mm |
| YAM (aligned) | 0.018 rad | 9.6 mm |
| G1_unitree | 0.045 rad | 60 mm (upstream kp=25 gravity sag) |

The remaining gap is mostly real-robot actuation lag (3-5 control steps vs 1 in sim). Newton and PhysX agree.
No gain, delay or physics parameter was changed to obtain these, and the controllers stay as they are.
DROID's recorded `cartesian_position` matches REALM's EE frame exactly (0.00 mm, 0.000 deg).

**DROID EE control on real episodes** (DROID 1.0.1 episodes 0/1/3/7, Newton; PhysX within 0.5 mm). The EE
command is re-solved at the 1.x rate (120 Hz) and the `ee_absolute` rotation error is DROID's `angle_diff`.
Mean absolute error, sim vs real:

| Control | EE position | Joint |
|---|---|---|
| joint (baseline) | 12.5-24.8 mm | 0.021-0.034 rad |
| `ee_absolute` (recorded `cartesian_position`) | 14.5-26.1 mm | 0.025-0.041 rad |
| `ee_delta`, closed loop (recorded target composed against the sim pose) | 15.8-30.1 mm | 0.027-0.046 rad |

The 120 Hz re-solve adds about 10-20 ms per single-env DROID step (noisy wall-clock) and moves `ee_absolute`
by under 0.5 mm. G1D uses Chiral's identified arm dynamics (`chiral@554fb5e`); PhysX step response and
read-back pass on all 14 arm joints and both payload bodies. This is simulator evidence, not hardware
validation.

### Throughput and capacity (measured on Newton + OVRTX unless named)

- **Without cameras** (env-steps/s, Newton / PhysX): G1D 66/20, 249/80, 900/292 and YAM 64/22, 241/82,
  876/298 at 1/4/16 envs.
- **Max envs on one 48 GB L40S, rendering**: DROID 96 (Newton+OVRTX; 211 env-steps/s rendering on demand every
  32 steps, 49 rendering every step); G1D 128 on Newton (64 PhysX); YAM 48 on Newton (16-24 PhysX). The REALM
  1.x OmniGibson stack peaked at 4 DROID envs (26 env-steps/s). These were measured before the fixed small sensor
  sizes of 2.5.4.

### Render on demand (`realm/sim/render_schedule.py`)

Cameras render only on the step whose observation feeds the next chunk query, whatever its length, plus the
recorder's frames while recording. A query step makes 2 render passes; each pass is a real capture of every
camera, batched. Results at 16 envs, debug policy, no recording, env-steps/s:

| | Chunk 8, before / after | Chunk 32, before / after | Every step |
|---|---|---|---|
| DROID Newton+OVRTX | 98 / 93 (16 renders in 128 steps both) | 96 / 108 (16 / 4 renders) | 62 |
| G1D Newton+OVRTX | 161 / 505 (48 / 16 renders) | 496 / 621 (12 / 4 renders) | 194 |

Image fidelity at query steps against every-step rendering (moving arms, mean absolute difference in 8-bit levels):

| | Every-step repeat (noise floor) | Previous every-step code path | On demand, 1 / 2 / 3 / 4 passes |
|---|---|---|---|
| DROID Newton+OVRTX | 0.29 | 0.73 | 0.79 / 0.71 / 0.66 / 0.66 |
| G1D Newton+OVRTX | 0.59 | 1.48 | 2.27 / 1.72 / 1.69 / 1.64 |
| G1D PhysX+RTX | 0.00 | 0.71 | 1.80 / 1.56 / 1.53 / - |

Geometry is identical, with no ghosting or lag; the residual is denoiser texture on moving surfaces. Passes 2 to 4
agree with one another to within about the noise floor; 2 passes is the default. The resume identity records the
schedule (`render_schedule`).

### Simulator faults (P1f, 2026-11-18)

`PHYSICS_NAN`, `BLANK_FRAMES` and `PHYSICS_DIVERGED` end one env and the wave goes on; the summary counts them as
rollouts that did not succeed and tallies them under `sim_faults` ([Logging](Logging.md)); decided by the maintainer
2026-11-22 (they are not dropped from the success rate). `PHYSICS_DIVERGED`
(`realm/sim/divergence.py`, both engines, both presets) fires on a body farther than **25 m** from its env origin
(reason `distance`) or an arm joint faster than **5x** its velocity limit (reason `joint_speed`); a PHYSICS_NAN or
PHYSICS_DIVERGED env is parked at its last good state for the rest of the wave. The check reads what the step's packed
snapshot already transfers (joint velocities ride in it; no new simulator query).

The two numbers, from every recording on disk: 475 P5c probe waves (hold, sweep, EE sweep, push, replayed pi0.5
actions; `tmp/p5c/runs` of the P5c tracks, rounds 1-3) and 3,924 DROID e2e rollouts (`tmp/verification` of the
frozen trees; 224 pi0.5 rollouts besides). A blown-up wave is a PhysX push cell whose arm blew up (FINDING, 2026-11-18).

| recordings | waves | env-episodes | non-finite | max arm speed / limit | max body distance (m) |
|---|---|---|---|---|---|
| Newton hold / sweep / EE sweep / push / replay | 411 | 6,249 | 5 (PHYSICS_NAN) | 1.01 | 1.77 |
| PhysX hold / sweep / push (clean cells) / replay | 60 | 960 | 0 | 2.46 (sweep, push_switch) | 1.26 |
| PhysX push, blown-up waves (banana x 2, green block, smoke) | 4 | 50 | 0 | 1.2e8 | 8.7e6 |
| DROID e2e, step-mean speed (no body positions recorded) | | 3,924 | 0 | 1.00 | |
| pi0.5 twin rollouts, step-mean speed | | 224 | 0 | 1.25 | |

- 25 m: clean bodies stay within 1.77 m (a dropped object lands on the floor about 2 m away); the env spacing is 4 m
  (with a room, its extent + 2 m, up to 90 m: rooms run one env per wave); one far body first changes other envs'
  frames between 1e2 m (no effect, A23.2 probe) and 1e3 m. Every recorded body beyond 3 m is in a blown-up env, so
  every hit of 25 m is a blow-up: 27 env-episodes, 75 m to 8.7e6 m (r3PXD banana 10, r3PXD green block 6, r3PXM banana
  10, the 2-env smoke 1), plus the A23.2 teleports (1e2-1e8 m, by construction).
- The arm's velocity limit is enforced in free motion: it is authored (124.6 / 149.5 deg/s), held by Isaac Lab
  and read back by PhysX (`get_dof_max_velocities`) as 2.175 / 2.61 rad/s, and in the PhysX sweep cells the arm
  saturates at exactly 1.000x with no sample above it on 7 of 8 twins. Ratios above 1 occur only in contact cells
  (a contact impulse within a substep is not bounded by the limit): the clean maximum 2.46x is push_switch's sweep,
  in contact with the switch. An earlier reading ("the limit is not enforced", A28.1) was wrong (cause track,
  2026-11-18, `tmp/code-quality/cause/`).
- 5x: the largest clean ratio is 2.46, the smallest peak of a blown-up env 9.26 (it flung nothing; the next three,
  14.6-15.3, flung objects 75 m and 1.9 km in two of them): 5 sits about 2x from each. 10 (the planner's start) would miss the
  9.26 env. Gripper and hand joints are not judged: on PhysX the Robotiq's driven joint (limit 1.6 rad/s) and a passive
  joint (limit 10 rad/s) reach 6x-900x at the grasp in all 16 push envs of put_banana_into_box, including the 4 whose
  arm and objects stay sane, so their nominal limits separate nothing. "Arm joints" is robot data: the joints the
  robot definition names for arm control (DROID's `arm_joints`, each side's `arm_joints` on the shared robots).
- k = 5 is measured on DROID only. For the shared robots (G1, Unitree G1, YAM) it is an assumption until the d1
  contact probe has recorded waves for them; their table goes here then.
- Not checked: bodies the step's snapshot does not read. These are the shared engine's foam balls (pour tasks),
  authored scenery bodies (desk, back wall: `scene_builder.authored_body_globs`), and on the shared engine every
  robot link but the tracked hand links (the robots are fixed-base).

**Parking test** (GPU, L40S, 2026-11-18; `tooling/physics/parking_probe.py` and `parking_compare.py`).
put_green_block_into_bowl twin, hold policy, 16 envs, every step rendered, 60 steps; env 3's main object moved 1e6 m
or written NaN once, before step 10's physics. Frames: largest change of another env's mean pixel (0-255) against the
no-fault run of the same tree; states: the other 15 envs' joints, links and objects. "Park after capture" is the first
P1f tree (`06257ae`: the state read after the capture, the parked poses written before the next step); "P1f" the
final one (A28.3: the state is read before the capture, and on the step that parks an env its poses are written and
synced with `sim.forward()` before any capture).

| preset | fault | tree | env 3 afterwards | other envs' states | other envs' frames |
|---|---|---|---|---|---|
| PhysX | none | P1f vs main | | bit-identical | bit-identical |
| PhysX | 1e6 m | main | object at 1e6 m to the end | bit-identical | 32-36 at every capture from 10 |
| PhysX | 1e6 m | park after capture | DIVERGED (distance) at 10, parked | bit-identical | 32.4 at captures 10-11, then 0.60, decaying to 0.056 at 59 |
| PhysX | 1e6 m | P1f | DIVERGED (distance) at 10, parked: finite, within 1.57 m, at rest | bit-identical | at most 0.016 (11-15 envs from capture 10) |
| PhysX | NaN | main | PHYSICS_NAN at 10, non-finite to the end | bit-identical | up to 0.034, from 10 to the end |
| PhysX | NaN | P1f | PHYSICS_NAN at 10, parked as above | bit-identical | at most 0.016 |
| Newton | none twice | P1f | | spread: objects 6.6e-3 m, joints 1.2e-6 | spread: 0.037-0.049 |
| Newton | 1e6 m | main | object at 1e6 m to the end | within the spread | 15-37 at every capture from 10 |
| Newton | 1e6 m | park after capture | DIVERGED (distance) at 10, parked | within the spread | 24.7 / 27.7 at captures 10-11, at most 0.56 after |
| Newton | 1e6 m | P1f | DIVERGED (distance) at 10, parked as on PhysX | within the spread | at most 0.034 (within the spread) |
| Newton | NaN | main | PHYSICS_NAN at 10, non-finite to the end | within the spread | up to 0.076 |
| Newton | NaN | P1f | PHYSICS_NAN at 10, parked as on PhysX | within the spread | at most 0.047 (within the spread) |

- With the final tree no capture of another env contains the far body, on either preset. Parking only after the
  capture left it in two captures (the detection step's, and the next one: a pose written before a step reached Kit
  and OVRTX one capture late) at 25-32 grey levels, then a renderer-history residual under 1. The read before the
  capture moves no simulator read (same packed transfer, a render moves no body; the PhysX no-fault run stays
  bit-identical to main); `sim.forward()` runs only on a step that parks an env.
- What is left on PhysX, after a far body as after a NaN one, is at most 0.016 levels in the other envs' frames
  (11-15 envs, not decaying): the write and sync themselves. On Newton nothing is above the run-to-run spread.
- Shared engine (until d2b): its capture was the Kit frame of the last physics substep, so the state was read after
  it, and a parked env's poses were written and synced before the next step's physics. Since d2b (stage 2) both
  robots read, park and forward before the capture, as DROID above. GPU (stage 2 batch, H200, G1D, env 3 sent far
  away at step 10): the far push no longer reaches the other envs' frames: up to 192 grey levels before d2b (PhysX
  open_cabinet; 11.6 put_fruit_on_plate, 53.5 on Newton), at most 0.13 now; reports and parquets unchanged.
- PhysX push (A24.2 / A26.2a rerun, P5c's push probe, ee_absolute, 360 steps): put_banana_into_box completes; 11 of
  16 envs end PHYSICS_DIVERGED (`joint_speed`, steps 46-59, the arm at 5.2x-24x), and from then on their objects stay
  within 1.13 m and their arm at rest; one had flung an object 8.3 m in its detection step, parked back. On main
  12 envs reached 1.2e8 rad/s and flung objects to 1.4e6 m. put_green_block_into_bowl completes with no
  BlankFrameError and no BLANK_FRAMES env (main: BlankFrameError on envs 0, 5, 9, twice, deterministic); 6 envs end
  PHYSICS_DIVERGED (steps 43-57); two active envs knocked an object 7.9 m and 3.6 m off the desk (inside the bound:
  `object_drops`, not this rule). So the zero buffers of A24.2 were a consequence of the ejections. The final tree
  (park before the capture) gives the same verdicts in both cells, the same envs at the same steps, and both
  complete; the object flung 8.3 m is now parked back before any capture.
- Parking the robot at its last good joints instead (first version) was not enough on PhysX: the fingers are inside
  the object there, the held contact re-exploded every step (arm up to 849x after parking) and one env flung an
  object 82 m after it was parked. Hence the episode-start joints.
- Under these blow-ups PhysX does not keep the envs independent: two trees that differ only in how the parked envs
  are held (exploding every step vs at rest) give different verdict sets in the same push cells (banana: env 6 vs
  env 7; green block: envs 2, 13, 15), although no body of one env touches another's; a repeat of both cells on the
  final tree is bit-identical. One env's violent contacts change other envs' dynamics on the GPU solver, which is a
  second reason to park.
- No false positive on the same tree: P5c validity (8 twins, hold 150 + sweep 300 steps, joint mode, 16 envs) 256
  env-episodes per preset, 0 PHYSICS_DIVERGED (Newton: 1 PHYSICS_NAN, sweep pick_spoon, the known finger fault);
  push on all 8 twins, Newton 0 of 128 (1 PHYSICS_NAN), PhysX 17 of 128, all in the two blow-up cells above; every
  cell completes.

### Other validated behaviour

- **Foam-ball pours.** All four pour tasks use rigid 3 mm foam balls (`rubric.n_foam_balls`), not PBD liquid. A
  150-step hold keeps every ball in the source vessel on both engines; a pour succeeds when at least one ball
  lands in the target (`SolidPour.min_in_target`).
- **Blank frames end one env, not the wave** (P6s2b, 2026-11-18). Both engines raise `BlankFrameError` only when
  every checked env's every view is blank in one capture (a renderer failure, typically out of device memory). An
  env whose every view, or one view while its others render, stays single-valued for `BLANK_FRAMES_S` (2.0 s of
  sim time) and at least 2 captures in a row ends with its own verdict, stage `BLANK_FRAMES` (not PHYSICS_NAN: its
  state is finite), and the wave goes on. The summary counts such a row as a rollout that did not succeed, exactly
  as PHYSICS_NAN, and tallies both under `sim_faults` (2026-11-18; 661b3e7 had left BLANK_FRAMES rows out
  of the statistics, which was wrong: [Logging](Logging.md)). Before, one such env raised and lost the wave. Seen on PhysX push, put_green_block_into_bowl, seed 1234, 16 envs: 5-6
  envs all-zero from step 287 on 91ca724 and 9a5965c alike (pre-existing), with finite states; in 3 of them
  objects had been flung 10^3-10^8 m away, in two none had (cause probe: P6s2b, A23.2).
- **Heterogeneous waves.** Every per-env variant of a movable object is one body at its prim on both engines
  (`realm.sim.layout.variant_body_at_prim`); on Newton slot variants are padded to one shape layout
  (`realm/sim/newton_worlds.py`). What a layout still refuses runs as one-env waves of the same plan
  automatically (`realm.environments.waves.wave_plans`, logged).
- **Scene reuse on Newton + OVRTX** passes the order-independence gate (twin put_green_block_into_bowl and
  stack_cubes, VB-POSE, both orders and a resume): state within fresh-vs-fresh, discrete report columns exact, first
  frame at the fresh floor after ovrtx's public `Renderer.reset` on every rebind ([Performance](Performance.md)).
  An earlier claim, "bit-identical with `--deterministic`", cannot be reproduced: DROID cannot run
  `--deterministic` on Newton (dense-solver limit, nv > 60). The determinism gate therefore judges DROID on
  Newton against the fresh-vs-fresh spread (Defaults above); that DROID Newton gate has not run on GPU yet.
- **Packed scoring** is the shared engine's only score read (the `vectorized_scoring` switch is retired).
  `tests/test_packed_scoring.py` compares it bit for bit with the retired scalar read on every shared task, every
  perturbation of one task per task type, the push twin on YAM and synthetic put_and_close, arrange, pour and
  turn_faucet waves. Unmeasured: the parked drawer twins (`REALM_DROID10_TWIN/open_drawer`, `close_drawer`; no
  plan reaches them).
- **One scoring ladder for both engines** (P6s2a, 2026-11-17; GPU tier 2 passed 2026-11-17, see Open). One set of stage
  checks and one ladder walk (`realm/environments/ladder.py`) score DROID and the shared engine; only the inputs
  are read per robot: the Franka gripper by `scoring.DroidInputs` (filtered force on the object, both pads, drive
  joint closure), the G1 / YAM / Unitree hands by `shared_scoring.LinkContactInputs` (per-link contact columns,
  per-finger link groups). On the host the ladder equals both scorers it replaced, frozen in
  `tests/frozen_ladders.py`, bit for bit: every task type and stage on random waves, the 162 DROID cells of the
  e2e manifest, the 254 shared smoke waves and all 383 shared plan cases of `tests/test_packed_scoring.py`.
- **One success rule for every robot** (P6s2b, 2026-11-18). From P6s2b (iii)-(iv) on, the DROID twins are scored with
  the same stage holds and LIFT grasp gate as every other robot: the last stage must hold for 0.5 s (8 control steps
  at DROID's 15 Hz; 15 at 30 Hz, 50 at 100 Hz), HUNG for 3 s, and a task's `rubric:` may override either; a LIFT_*
  stage passes only while the main object is grasped (`rubric.lift_requires_grasp: false` opts out). Holds are seconds
  in one table (`realm/environments/ladder.py`, `task_rules`), steps = ceil(seconds x control rate). Since P6s2b (ii)
  the DROID warm-up is not scored: the ladder, its hold counters and PUSH's lift memory start at the first state the
  policy observes. Since P6s2b (i) DROID progress is completed stages / K and `task_progression_timestamps` is
  `{stage: first step}` on both engines. DROID numbers from before these commits are not comparable on success for
  tasks that end in a placement or a lift.
- **One read point** (d3, 2026-11-19; GPU passed in the stage-2 batch `04de72a`). Both engines read status (grasps and
  drops, contacts, hands) after every step, from the state the step produced, as the stages; `qpos` is recorded
  before the step (the policy input). On DROID this moved `collisions_*`, `object_drops` and the motion columns
  (`cart_*`, `ee_isj`, `ee_sparc`, `ee_speed_*`) at the boundary sample only: a contact of the reset / warm-up state
  is no longer charged to the policy, the last step's state is read ([Benchmark parity](Benchmark-Parity.md)). The
  policy's EE pose is taken from the observation (value-equal) and DROID's video frame rule is schedule data
  (`RenderSchedule.films_shown`), so requests and videos are unchanged. **Stated change, camera stream clock:** a
  DROID wrist stream (droid_yubi, droid_specialist) opens at the first observation, after the warm-up, as on the
  shared engine, not at the reset render. droid_yubi delivers the same renders under every schedule (30 warm-up
  steps are 60 shutter periods). droid_specialist at horizon 4 hands the policy another render on 11.9 % of
  deliveries (2,000 runs x 400 steps; a different uniform shutter phase, not a bias); at every other horizon it is
  unchanged (`tests/test_grippers.py`, `test_droid_wrist_stream_clock_opens_at_the_first_observation`).
  **This changes policy inputs:** on droid_specialist at horizon 4, the wrist image a policy sees shifts by one
  render (4 control steps, 0.27 s; older or newer) on 11.9 % of steps that deliver a frame, against the clock
  before d3. The stage-2 GPU delivery log matches the stream model on all 124 deliveries of 4 runs, 22 of them
  shifted (`test_droid_wrist_delivery_indices_follow_the_stream_model`). In recorded videos one shifted frame
  moves every frame of the clip, frame 0 included, because the H.264 encoder (one I-frame, mbtree lookahead)
  spreads it. Compare pre-encoder frames to localize a change.
- **Known property of the camera stream** (d3, no change). At the default horizon 8, and whenever renders are 5 or
  more steps apart, the stream always delivers the live render: the latency (0.10 s / 0.12 s, 1.5 / 1.8 control
  steps at 15 Hz) shows only when renders are at most 3 steps apart, or 4 on droid_specialist (59 % of deliveries
  at horizon 4 are the previous render). The d3 analysis said "2 or fewer steps"; it had measured spacings 1, 2, 4
  and 8 only.
- **ARRANGED, POUR and MOVE_JOINT_* are scored** (P6s2a; before, a task of type arrange, pour or turn_faucet was
  refused at construction, "no executable rubric", and DROID's POUR was always false). Rules, pinned in
  `tests/test_one_ladder.py`: ARRANGED, every `rubric.placements` entry released on / in its target (PLACE_ALL's
  rule); POUR, the held main object's z axis more than 90° from world up with its centre within 0.125 m of the
  target's in the table plane; MOVE_JOINT_SMALL / _LARGE / _FULL, openness moved from its reset value by more than
  0.125 / 0.65 / 0.95 of the range, either way (it was the 1.x "open past X or closed past Y", true for every
  openness); turn_faucet's TOUCH_AND_MOVE_JOINT, touched and moved by more than 0.025 either way. No shipped task
  has these types; a shared turn_faucet task still needs an articulated main object with a hinge (the joint
  stages read it), and arrange needs `rubric.placements`.
  **Every one of these checks is defined 2026-11-17, not yet exercised by a shipped task, thresholds open to the
  maintainer, except POUR's tilt (signed off 2026-11-22, below).** Where each number comes from ("1.x" is REALM 1.x, `realm/environments/env_base.py` of the
  OmniGibson repo; line numbers at its `119301a`, every cited line unchanged since its first commit `6e895fd`,
  2025-12-22, then `realm_environtment_base.py`; 1.x is not vendored here):
  - ARRANGED: no number of its own. It is PLACE_ALL's check (`ladder._place_all`), so it takes PLACE_ALL's
    placement tolerances (`CONTAINER_RIM_MARGIN` 0.02, `CONTAINER_WALL_MARGIN` 0.01, `ON_TOP_Z_TOL` 0.02 in
    `realm/config/shared.py`). PLACE_ALL itself has no 1.x counterpart (1.x placed with OmniGibson's Inside /
    OnTop states); it dates from the port, `71657c7`.
  - POUR tilt > 90° (`POUR_MIN_TILT_DEG`, `realm/config/shared.py:282`): **REALM's own threshold, decided by the
    maintainer 2026-11-22**; no external source exists. New in `7800d17`; 1.x's POURED check returns False
    (env_base.py:392-393), and no DROID constant held a tilt.
  - POUR centre within 0.125 m in xy (`POUR_MOVE_CLOSE_XY_DIST`, `realm/environments/ladder.py:40`): the shared
    engine's MOVE_CLOSE_XY distance since the port (`71657c7`, then `environments/bimanual/rubric.py:16`, now `shared_scoring.py`), which is 1.x's
    MOVE_CLOSE distance (env_base.py:375, `distance < 0.125`, measured in 3D there) and DROID's
    `MOVE_CLOSE_DISTANCE` (`realm/config/shared.py:231`). Its use for POUR is new.
  - MOVE_JOINT_SMALL / _LARGE / _FULL 0.125 / 0.65 / 0.95 (`MOVE_JOINT_THRESHOLDS`, `realm/config/shared.py:264`):
    DROID's `OPEN_JOINT_SMALL` / `_LARGE` / `_FULL` (`realm/config/shared.py:234-236`), the 1.x literals of
    OPEN_JOINT_* (env_base.py:306-313). The rule they enter is new: 1.x's MOVE_JOINT_* (env_base.py:324-331)
    were absolute ("openness > 0.125 or < 0.875", "> 0.65 or < 0.35"; _FULL repeated _LARGE's pair), not a move
    from reset.
  - turn_faucet's TOUCH_AND_MOVE_JOINT > 0.025 (`JOINT_MOVE_THRESHOLD`, `realm/config/shared.py:233`): the drawers'
    1.x default (`check_touching_and_moved_mo_joint(threshold=0.025)`, env_base.py:285). 1.x raised
    NotImplementedError for any other task type; "either way" for turn_faucet is new.
- **SB-NOUN contact forces per env** (P2, `32440e3`). The finger and robot-main contact sensors filter the
  union of the wave's main objects; each env reads the columns of its own main (`DroidWaveLogic._bind`). GPU
  probe (`tmp/code-quality/p2_contact_probe.py`, `p2_compare.py`: each env's own main placed between its open
  fingers, gripper then closed), rotate_marker and pick_spoon SB-NOUN, 4 envs vs one env per wave. Before P2
  (`cd6df87`) every env whose main is not env 0's (teaspoon, ticket, can_of_soda) read robot-main force 0 on all
  120 probe steps, where the single-env run read 408-4893. With P2 those envs read nonzero force (ticket 408.016
  vs 408.018 single-env, can_of_soda 4610 / 4318 vs 4893, teaspoon 230 / 255 vs 517): the zero read is gone.
  Exact 1-vs-4 agreement is not a fair demand of a placement that penetrates the fingers: rollouts P2 does not
  affect (env 0's main) differ too (half_apple 918 vs 885). One teaspoon rollout (env 2) read force on 5 of 120
  steps: after a 769 N spike its unmasked column and its net force both drop to 0 from step 5 while the
  single-env run stays in contact (120 / 120), so contact ended physically; it is a placement artefact, not a
  filter fault. The 1-vs-4 differences of the other rollouts are consistent with the measured PhysX wave coupling
  ([Reproducibility](Reproducibility.md), "Wave composition on PhysX"); on the current tree a contact-free
  difference does not couple envs in ordinary contact (PhysX, 2026-11-22); Newton is not measured.
- **One set of task predicates** for DROID and the shared engine (`realm/environments/predicates.py`); DROID
  unchanged over 20k random snapshots and 2.1k ladder rollouts.
- **V-BG room work light** (2026-11-14): a room whose local lights give the table less than 2000 (office,
  hospital) gets one disk light over the work centre on both engines, so metal no longer renders black; V-LIGHT
  scales it ([Tasks and perturbations](Tasks-and-Perturbations.md)). Checked at seed 0 on 4 rooms x 6 cells, both
  engines.
- **V-AUG magnitudes** (2026-11-15, `42b4c25`, maintainer decision): |sigma| 1.0-2.5 px (blur or sharpen),
  brightness gain 1.2-1.6x up or down; directions stay a coin flip; RNG order unchanged.

## Open

- **Handheld gripper pairs (2026-11-27, branch `umi-frame`; host only, nothing on GPU yet).** XTac-UMI-G1 and Daimon
  DM-DataClaw / TacClaw as shared robots (`UMI_xtac_g1`, `UMI_dm_dataclaw`): two free-floating grippers per profile on
  virtual 6-DoF chains, a limited pose reference with critically damped drives, the jaw's squeeze offset and force
  limit, raw wrist fisheyes (f-theta, or a proxy render with an exact host remap) and an openpi-style client
  (`openpi_handheld`); design and device spec schema in `realm/robots/handheld/README.md`. A profile registers when
  its device spec lands (the device lanes `umi-xtac`, `umi-daimon`); host tests run on a fake example spec. Owed
  (GPU, staged, not run): the spawn smoke on both engines, a recorded-trajectory replay and the wrist-render export
  (commands in the README).
- **The 1.9 image is the one image (2026-11-26, merged `a57b989`, verified `c22654d`).** `realm.sif` is the 1.9
  build; the Newton 1.6.1 image is retired (maintainer). PhysX + Kit is bit-identical between the two images on the
  twin slice (93 cells), the determinism gate, the hand probe and the contact-force cells, so the switch needs no
  PhysX re-baseline. Newton 1.9 matches 1.6.1 on the 72 common twin cells (no stage flips; rest within 1.75 cm). The
  determinism gate bounds the solver's contact / row peaks (see [Reproducibility](Reproducibility.md)), and the
  CoACD pins were re-taken for 1.9's importer (11 components re-keyed, the plastic tray split differently).
  Owed (GPU, staged, not run): the known Newton failure cases rerun on 1.9 and the A/B of the remaining knobs, and
  the tray's SB-VRB twin cells (put_green_block_into_bowl and rotate_marker, every robot, seed 1234) on both
  engines. From source, not re-measured: 1.9 still needs the joint velocity caps (`SolverMuJoCo` ignores
  `joint_velocity_limit`), uniform worlds, disabled bodies imported as kinematic (the image's USD 0.26.8 is below
  26.11) and the contact / row capacities. `SolverSteel` imports.
- **Newton 1.9 port with G1, Specialist, YUBI and ABC (2026-11-22/23, branch `georgy/newton19-pr`, merged with `main`
  at `7cbc5c2`; one PR).** One image for both engines (`.docker/realm.def`):
  Isaac Sim 6.2.0 + Isaac Lab main `85362ac33d`, Newton 1.9.0.dev0, MuJoCo-Warp 3.17, OVRTX 0.7 (Newton kitless, PhysX
  through Kit; Kit's prebundled scipy repointed to the venv's, as Isaac Lab repoints torch / warp / newton).
  Port: the solver / contacts / model / state through `realm.sim.newton_access` (on Isaac Lab main they live on
  `SimulationContext.backend_manager.backend`), the cloner modules, OVRTX 0.7's `build_render_product_as_string`,
  a launch probe the launcher's config walk can enter (else every shared-engine run falls back to Kit), MuJoCo-Warp
  3.17's `vec12` equality rows. Removed patches (the engine now carries them or they no longer fit): MPR interior
  seeds, deep-convex face-axis depth, the implicitfast free-body solve, the elliptic-cone Hessian, the midphase width
  cap, the narrow-manifold weld. Kept: depth cap, joint velocity caps, pad condim 6 (a `SolverMuJoCo.__init__`
  wrapper; authoring it as USD found no colliders on DROID's instanced Robotiq fingers). One physics for every robot:
  120 Hz x 4 substeps, contacts at 240 Hz, one geom contact (0.004 s), one coupling constant; a collider whose asset
  authors its own contact (`mjc:solmix`) keeps it, which YUBI's pads use on `georgy/newton-yubi` (solref 0.02 s,
  solimp 0.9 / 0.95 / 1 mm, tuned on `cup_on_plate`). OVRTX 0.7's own look is the default;
  `REALM_OVRTX_SETTINGS=legacy_look` re-authors 0.5's ambient term and eco mode for A/Bs.
  Regression against the 1.6.1 numbers (Newton, 120 Hz x 4, new look unless named):
  G1 12 tasks (n=25): 10 within 3 episodes of 1.6.1; `store_camera` 33 / 75 over 3 seeds (1.6.1 14 / 25; old look
  13 / 25), `stack_rgy_blocks` 45 / 100 over 4 seeds (1.6.1 14 / 25; old look 10 / 25), both inside the 1.6.1
  sample's interval; `rotate_mug` 8 / 75 (1.6.1 3 / 25). Specialist IK expert: YAM 8 / 8, G1-D 7 / 8 (as 1.6.1).
  ABC: bottles 4 / 10, plates 3 / 10, mug 4 / 10 (all as 1.6.1); versor scenes, never above the crank, are removed with the abc_sim diagnostic profile. YUBI `cup_on_plate`
  (n=20): 11 and 13 on two seeds with the tuned pads (1.6.1: 10, only at 8 substeps), 7 with the asset's pad values, 2 with the engine
  contact, 1 with the release config's rubber. Scripted pick (`SPECIALIST/pick_place`, 4 seeds) on every gripper
  platform: YAM, YAM crank, G1, G1-D x Specialist / YUBI hold (G1-D YUBI 3 / 4: one seed
  jams the pads on the table). G1's 12-task mean 68.0 % (1.6.1 71.0 %; paired -3.0 +- 1.7 points): the two task
  flags are seed noise (maintainer). YUBI-Real2Sim policies on every YUBI robot (Newton 1.9, no NaN): `cup_on_plate`
  YAM bimanual 17 / 20, G1 13 / 20, G1-D 17 / 20; pack tape right 8 / 10 on both YAMs, pen and LAN cable 0 on every
  robot and 0 / 10 on PhysX too (the policy or task, not the engine). The FR3 Duo is dropped (not planned here).
  Martin's twin-matrix slice (14bb632's plans; DROID, G1D, YAM_bimanual x 8 tasks x 4 kinds) on this branch: Newton
  1.9 90 / 90 pass (main on 1.6.1: 90 / 90), PhysX on the current shared SIF 88 pass, 2 review (main: the same two),
  one crash per engine passing on rerun as on main; again from the one image (Newton and PhysX both in it, 7401439's
  recipe): Newton 90 / 90, PhysX 88 pass + the same 2 review, no crash. Versor scenes and the abc_sim diagnostic
  profile are removed (ABC on `YAM_crank_bimanual_aligned_pd_control` only).
  One bimanual YAM rig, the gripper the only difference (maintainer, 2026-11-23): `YAM_crank_bimanual_aligned_pd_control`
  (ABC's arm in ABC's cell: bases clamped 6 mm over the table, 5 cm short of its edge, ABC's 640 x 480 cameras, ABC's
  home, `abc_aligned` 160/20) with the crank fingers; `YAM_default_bimanual_aligned_pd_control` the same rig with YAM's
  default fingers (YAMLab's asset, bases moved to the crank's 0.31 m; every arm link matches at home);
  `YAM_crank_bimanual_yubi` / `_specialist` the same rig with the swappable grippers (they had stood on YAMLab's mount
  and cameras). The stock `YAM_bimanual` is removed; the twin-matrix and plan-golden YAM cells run on the crank. On the
  new cell (Newton 1.9): Specialist scripted pick 8 / 8 on both engines; YUBI `cup_on_plate` 12 / 20, pack tape right
  5 / 10, tape left 1 / 10, pen 0 / 10 (the old crank stance: 10-13 / 20, 8 / 10, 2 / 10, 0); the default-finger rig
  passes the YAM smoke on both engines.
  Merged with `main`'s 143 commits: our ABC and YUBI objects are rows of the object list (`realm/config/objects/
  objects.yaml`, rows naming their own file, one per file; abc_sim's per-seed rescaled meshes keep a row each), their
  masses authored on the task objects; the 1.6.1 manifold and convex-depth patches stay removed (Newton 1.9 and Steel's
  1.9 fork carry the depth refinement; `main` had already kept the manifold patch off a 1.9 manifold). Steel's image
  (`realm-steel.def`, from `realm.sif`) is not rebuilt on the one image yet.

- **V-SC / VB-POSE / structural planning defect fixed, confirmed on GPU (R4, 2026-11-21) (A50.3, A51, 2026-11-20,
  `vsc-plan-fix`).** 69 of 161 shared V-SC cells planned bodies inside one another by more than 1 mm (conveyor_klt
  27 mm into the belt on every rollout, the cause of its Newton divergence: [Newton TODO](Newton-TODO.md)). Rules now
  (`realm/environments/shared_planner.py`): a moving support (a `scene.conveyor` with a belt speed) is occupied area,
  never a rest surface; a static support rests a model only when it holds its whole footprint; heights and footprint
  radii come from the oriented box; objects not moved, replaced slots' authored footprints and the robot's start-pose
  boxes at the object's height are kept clear; a slot without a free spot keeps its authored pose whole and a drawn
  pool model without one is dropped (counted per rollout in `episode["clutter"]`); a V-SC stream that substitutes no
  model is a declared refusal (`refuse_empty_clutter`); every object a stage reads is immutable under V-SC and
  SB-NOUN (`shared_reader.stage_named`); VB-MOBJ / VSB-NOBJ redraw a main object that would cut a neighbour or the
  robot deeper than authored (`no_worse`, 256 draws, then the cell is unplannable). The pool grid starts behind the
  robot's start-pose occupancy (YAM's mount frame). Native plans moved in 485 of 5,168 cells at seed 1234 (V-SC 215,
  VB-POSE 230, VSB-NOBJ 24, VB-MOBJ 16); 11 V-SC cells now refuse (no replaceable slot: store_coins,
  sort_cubes_cylinders, pack_stationery); twin plans and the plan goldens are unchanged. The reset-geometry audit
  (`tooling/physics/reset_geometry.py`, [Verification](Verification-Protocol.md#reset-geometry-a51)) is at 0
  violations over 5,848 cells (re-run on the repo registry after `wrapper-builder`). The 12 overlaps the task files
  used to author are gone and so is their allow-list (`AUTHORED_OVERLAPS`, maintainer decision 2026-11-21): store_coins'
  piggy bank moved forward off G1D's left hand, sort_cubes_cylinders' box and bin moved clear of G1D's arms and a
  cylinder off a cube, and small moves in put_green_block_into_bowl, rotate_mug and prepare_fruit (DROID10 and UNIFOLM
  native tasks); their Default plans changed, nothing starts inside anything. Since `overlaps2` the audit also judges
  the robot's start pose against fixed scenery and fixed objects against the table slab (it judged only pairs with a
  dynamic body, so conveyor_klt's robot started 36 mm inside the fixed red_container, itself 40 mm into the table,
  and G1D's shoulder turned 9.8 deg in the settle); conveyor_klt, close_drawer / open_drawer, close_toolbox /
  screwdriver_in_toolbox, push_switch, stack_cup_on_two and sort_lego were re-authored.

- **Object-registry provenance of stored shared-engine results (A51.7).** A shared run's manifest
  (`plans/<task>_<kind>.run.json`) and plan journal record `registry_sha256`; resume refuses a different one and
  `python -m tooling.physics.run_registry <roots>` refuses to compare runs across registries. The registry decides
  the V-SC pools. Since `wrapper-builder` it is always the repo's list (`realm/config/objects/objects.yaml` since `registry-list`;
  the asset root holds sources only), so host and GPU plans use the same one. Stored results
  under `tmp/` (2,159 manifests scanned 2026-11-20): 897 shared-engine manifests used Clara's staged registry
  `df1806eca20a…` (`REALM_v2_shared/data/realm_assets/bimanual`, staged 2026-11-10; every stage-2, c2, P8, d1-d4 and
  coacd run), 50 used `e65a2d3135ea…` (`tmp/worktree_evidence/…/prof_g1u`), 39 used `6e58cfb8d2b7…`
  (`tmp/grip_probe`, `tmp/mem`); the rest are DROID runs, which use no registry. The repo's registry is `0c224b84c3e2…`
  (`custom_assets/bimanual`, 2026-11-14; it lacked the staged `frying_pan/aewpzn` entry, so its sorted V-SC pools
  differed); `wrapper-builder` added the entry and rewrote the file, so runs before it compare to none after it.

- **One seed, robot episodes, shared default task = the twin (d4c, 2026-11-21); GPU passed on the merged tree
  `028e114`, both engines (2026-11-22, integrator.md "infra-docs merged").** Maintainer
  decisions D7-D9 of 2026-11-21. Moves: unseeded campaign (`eval_policy`) runs plan at 1234, not 0 (the Chiral
  recipe passes `--seed 0` and is unchanged; `tooling/campaign/campaign.py` now passes `--seed`, default 1234);
  shared-robot CLI / `evaluate()` runs without `--max_steps` / `--horizon` run 1200 / 15, not 500 / 8; a shared
  robot given only `--task_id` runs `REALM_DROID10_TWIN/<task>`, not the `DROID10/<task>` port; seed defaults of
  `PlanRequest`, `WaveRequest`, the shared launch and five `tooling/physics` probes 0 -> 1234. Every such earlier
  run is refused on `--resume` by its identity. Pinned by `tests/test_entry_surface.py`. Follow-up (`twin-seed`):
  the shared twin planner records the run's seed in its plan (it recorded 0); provenance only, no draw reads it
  (`tests/test_twin_plan_format.py`, every golden seed: draws equal the frozen planner's), so shared twin plan hashes
  at seeds 1234 / 2026 moved once (1036 golden cells), seed 0 unchanged. GPU (2026-11-21, frozen `86b7356`, the
  d4c branch before its rebase; `tmp/code-quality/d4c_gpu/`): `--robot R --task_id 0` alone for G1D, YAM,
  YAM_bimanual and YAM_crank_bimanual on both presets ran with seed 1234, 1200 / 15, one env, task
  `REALM_DROID10_TWIN/put_green_block_into_bowl`, background `hdri:twin__put_green_block_into_bowl`; 0 NaN, no
  traceback in the eight run cells. G1D `--resume` added no rollouts; `--resume --seed 0` was refused ("resume configuration/source
  differs in seed") on both presets. Every tool's `--seed` default now reads `DEFAULT_SEED`, and the launch
  scripts' `SEED` literals are pinned to it (`tests/test_cluster_launchers.py`).

- **Simulation truth audit (P8, 2026-11-19/20):** host audits of values, scoring and the declared side are in
  [Simulation-Truth](Simulation-Truth.md) with ranked findings and their fixes; the engine read-back (P8.1) ran on GPU
  2026-11-20 on `6dd09bf` ([Delivery](Simulation-Truth.md#delivery-p81-gpu-census-2026-11-20)).

- **One object list, one wrapper builder, no 1.x dataset keys (2026-11-21, `registry-list`); GPU slice passed on
  `72a6720`: PhysX 88 pass + the 2 known bottle reviews, Newton 90 / 90 (`tmp/registry_slice_72a6720`).** The registry is `realm/config/objects/objects.yaml`: 101 rows, one per source mesh, keyed by a neutral
  name from the source (SimReady folder, `palatial_<id>_<name>`, `forgecad_<name>`, `realm_<name>`). Rows are data
  only (`realm/assets/wrappers.py`); a row has no size: the wrapper is built for (row, task size, task colour) by
  `realm/sim/wrapper_usd.py`, which names no object. The axes permutation is the rule at the task size; the 18
  per-object `edits` became rules (collider overrides dropped: the runtime ladder decides; wall scenery of a
  world-welded body; a container's welded lid; the task object's `rgb` recolours the largest mesh's material;
  `mass` on the task object) or row data (`joints`, `turn` for the switch, `hollow`, procedural part lists).
  Merged rows: the two bowls, wine glasses, pens, storage trays, Palatial trays, lunch box / green toy box,
  NVIDIA trays, dice and the three toolboxes (the 120 / 135 deg variants were unused). Task assets are
  `{source: registry, key, category}`; VSB-NOBJ reads each row's `domain`; pools draw native size shrunk to
  `POOL_MAX_DIM` / `GRASPABLE_MAX_DIM`. Host: every wrapper rebuilds byte-identical to `14bb632`'s at the old
  sizes except the five dropped collision overrides and float noise on the switch; `top_profiles`, `plan_masses`
  and `rest_poses` re-keyed (`registry/<key>`, measured in source axes, turned at plan time).

- **Registry wrappers are built, not shipped (2026-11-21); GPU slice passed on both engines.** Slice (frozen
  `14bb632`, L40S, twin matrix: 8 tasks x Default / V-SC / B-HOBJ / VSB-NOBJ, seed 0, DROID + G1D + YAM_bimanual):
  PhysX 88 pass + 2 review (the known `pick_water_bottle` VSB-NOBJ bottle displaced at reset on G1D and YAM, as on
  `4643f3d` and the mass-fix slice), Newton 90 / 90; 6 cells first died in a warp segfault (infra, 6 workers on 2 GPUs)
  and passed on rerun. Every shared-registry object is one
  entry of the repo's `custom_assets/bimanual/assets/objects/registry.yaml` (source, target extent, per-object
  `edits` or `procedural`); `realm.assets.wrappers.build` makes its wrapper at scene build into
  `<asset root>/bimanual/tmp/wrappers/<input hash>/`, and no `model.usda` is checked in or copied any more. This
  closes the drift it caused: Clara's root lacked `orange/wholec01` (60 V-SC cells unbuildable), the repo lacked
  `frying_pan/aewpzn` (a twin object) and the repo's banana still had the single hull 6ddb58b replaced.
  Host (usd-core, sources on Clara's root): 92 of 110 entries rebuild byte-identical to the installed wrappers,
  the other 18 differ in render materials only (the frosted-glass overrides `realm.sim.materials` undid at spawn;
  that undo is removed since no built wrapper carries them,
  `tray/msv_part` now gets its curated dark colour, one float in the 17th digit), and every entry's measured fields
  match (`tests/test_wrappers.py`). `plan_masses.yaml` regenerated from the built wrappers: `orange/wholec01` gains
  its row (0.59 kg) and the three pens (`pen/enfumt`, `pen/gzrbrx`, `pen/simready_body`) drop from 0.097 / 0.062
  to 0.039 / 0.020 kg. The old rows were measured on the frosted-glass override, which spawn removes before the
  mass rule runs, so the plan weighed them as glass and spawn as plastic; plans that hold a pen can change.
  `top_profiles.yaml` gains the orange's row. `rest_poses.yaml` was left as committed: regenerating it on `main`
  also changes every asset's geometry hash and some Newton hull/decomposition counts (it predates the collider
  package split of 2026-11-15), a separate refresh.

- **Mass rule on PhysX: accepted on the slice (maintainer, 2026-11-20); no full matrix owed.** omni.physx keeps a collider's authored
  `physics:diagonalInertia` but drops its `physics:principalAxes`, so the rule's per-collider inertia spun
  markers off their pose at reset. PhysX colliders now carry their mass share only and PhysX integrates the
  cooked geometry (`realm.sim.mass.SHAPE_INERTIA_ENGINES`). The 58-cell slice: 57 pass, 1 review (G1D
  pick_water_bottle VSB-NOBJ, displaced bottle, already reviewed before the rule); the pre-rule baseline had a
  DROID bottle fail the fix clears. Newton slice 59/59 unchanged. Slice of `main` `4643f3d` (Default, V-SC,
  B-HOBJ, VSB-NOBJ x 8 tasks x 5 profiles, seed 0, `tmp/final_slice_4643f3d/`): Newton 152/152 pass; PhysX
  148 pass, 4 review, all pick_water_bottle VSB-NOBJ on G1D / YAM / YAM_bimanual / YAM_crank_bimanual
  (bottle displaced at reset; 3 PhysX warp segfaults passed on rerun). A representative slice that passes is enough (maintainer, 2026-11-20); the full twin matrix on PhysX + Kit
  is not owed ([archive](archive/Newton-TODO-2026.md#one-mass-rule-for-both-engines-2026-11-15-branch-mass-unify)).
- **Same-plan PhysX reference, partial.** PhysX + Kit ran the Newton matrix's own seed-0 plans for seven kinds:
  DROID 54 of 54, G1D 41 of 49, 0 off support on both engines. Not run: seeds 1234 / 2026, eight G1D cells, YAM,
  ten kinds; 15 G1D PhysX `fail` verdicts are a read-back defect fixed in `e17c7dd`, not rerun
  ([archive](archive/Newton-Matrix-2026.md#same-plan-physx-reference-2026-11-14-partial)).
- **G1D policy scores vs Chiral.** Identified drive values match; the gripper speed limit (0.14 vs 0.1875 m/s)
  is the largest measured control difference. No checkpoint success rate was reproduced
  ([Chiral G1D parity](Chiral-G1D-Parity.md)).
- **V-BG work light** not verified at seeds other than 0, on other twins, on the remaining YAM profiles, or for
  the cost of a whole V-BG cell; the warehouse's own authored lights do not follow the V-LIGHT draw.
- **Scene reuse on PhysX + Kit, accepted (maintainer, 2026-11-17).** A rebound scene differs from a fresh build by
  up to 0.0255 mm / 2.1 mrad on distractor objects after the reset settle and by 1-2 grey levels in the first policy
  frame, and the difference grows with the number of earlier waves (internal PhysX state; no public call clears
  it). So on PhysX a resumed or sharded run is not bit-equal to an unbroken one; a same-seed rerun cut the same way
  is. `--fresh_scenes` gives bit-exact builds. The maintainer judged the difference to be within noise
  ([Performance](Performance.md)).
- On-demand query frames on PhysX+RTX differ from every-step frames by about twice the difference between the two
  every-step capture paths (denoiser texture, not geometry). Check trained-policy success before calling them
  equivalent.
- PhysX: the 8-env wave of pick_water_bottle V-SC at seed 1234 failed at scene build
  (`lid__v7: instances resolve to envs [4], expected [7]`, 2026-11-11), and a second heterogeneous cell built in
  one probe process failed to create its variant bodies (run one cell per process). Not rechecked since.
- SB-VRB keeps the orange's xy, so on a 15-18 cm bowl it is planned on the rim and drops 3-6 cm into or beside
  the bowl (0 ejections, 0 off the table).
- Real liquid and cloth (`tooling/newton_fluids/`, `tooling/newton_cloth/`) are standalone Newton 1.6.1
  prototypes, not benchmark-ready (one solver per Isaac Lab scene, 20-27x slower than real time, MPM volume
  loss). The foam-ball pour proxy stays.
- Held by the maintainer: the Steel solver; drawer pose, VERSION bump and DROID studio default (do not raise).
  Newton 1.9 is the image since `a57b989`.
- **Newton (maintainer's list): PHYSICS_NAN in DROID put_banana_into_box under the push probe.** 20 runs x 16
  envs each (cause track, 2026-11-18): main `89c1e36` 0 / 320 env-episodes (95 % CI 0-1.15 %), the D tree
  `27ea790` (reduced support hulls) 3 / 320 (0.19-2.72 %); not separable (two-sided Fisher p about 0.25). Two
  signatures: (1) mid-episode (steps 81-132): the whole env goes non-finite in one control step, every object at
  rest or slow, the arm at 0.1-0.9 rad/s, the gripper open; (2) control step 0: settle poses finite, the env
  non-finite after the first step. The first non-finite MuJoCo-Warp quantity is not known (a per-substep probe
  caught none in 240 env-episodes). Until it is, comparisons treat this cell's NaN as a background of about 1 %
  and compare the cell by rate.
- **A press into the robot's support is a counted collision, not a force (DROID, measured).** In the PhysX push
  cells on `acd06d5` the per-step `robot_env_contact` flag (net link force not explained by main, target or self
  contact; root link excluded; `realm/environments/env.py`) is set in all 16 envs from step 32 (banana) / 31
  (green block), the step the gripper is pressed into the desk and one step before or at the step `finger_joint`
  leaves its range, including every env that later ends PHYSICS_DIVERGED; `collisions_env` counts its rising
  edges (1-9 per rollout). Hold: 0. Until 2026-11-22 the report had no force magnitude:
  a 20 N touch and a 3.5 kN press read the same. It now carries `env_contact_force_peak` / `env_contact_impulse`,
  the force the flag thresholds (both eval engines, both presets; GPU 313983: force_check PASS on 22 reports,
  `tmp/code-quality/bigbatch/contact-force.md`) (cause track, `tmp/code-quality/cause/flags_*.txt`).
- **Retracted 2026-11-28 (R2.5): the press cells no longer diverge.** P5c's push probe
  (`tmp/code-quality/cause/cause_probe.py`) on `6a992e6c` gives 0/16 and 0/16 PHYSICS_DIVERGED at 16/1 (and
  0/16, 0/16 at 32/1) in put_banana_into_box and put_green_block_into_bowl; the eight-twin GPU queue's `rest_credit_probe` push on
  `6916107` gives 0 and 0 too. The 10/16 and 6/16 below were P5c's probe on `acd06d5`. What changed between the
  two (484 commits) is not identified, and no bisect is planned. The 32/1 remedy is dropped. The fling count
  (envs with an object ejected, beside the divergence flag) stays reported under R2.3's rate: 0/16 and 1/16.
  The original reading, kept for the record:
- ~~**PhysX known behaviour: a gripper pressed into the support diverges at today's solver iterations (DROID,
  measured on `acd06d5`, 16 envs per cell).** The GPU solver runs the scene maximum, the objects' 16/1 (the robot
  at 8/0 or 16/1 is bit-identical in every cell; the Robotiq's authored 64/1 is not in effect). In the two press
  cells (push probe, put_banana_into_box and put_green_block_into_bowl) 10 and 6 of 16 envs end PHYSICS_DIVERGED;
  at 32/1, 0 and 0, at about 0.75x the physics env-steps/s, and hold and sweep change from step 0 (a PhysX + Kit
  re-baseline). Not adopted: kept at the effective 16/1, the maintainer's call pending; 32/1 stays the measured
  remedy; 64/1 is closed (about 0.5x, and the banana press flings 14 of 96 objects). Numbers:
  `tmp/code-quality/cause/summary_acd06d5.txt`, `ident_acd06d5.txt`.~~
- **Shared robots, from the code (not GPU-checked):** each `collision_arm_<i>` sensor sits on a rigid body
  downstream of an arm joint (`realm/sim/contact_topology.py`, `arm_topology`), which includes the hands and
  fingers, filtered against the robot bodies and the obstacles, the table (`BimanTable`) first
  (`realm/sim/shared_scene.py`); on Newton the unexplained net force counts too. So the table is a counted
  partner for the hands as well as the arm links, and `collisions_env` (`realm/shared_eval.py`) counts the
  rising edges; `env_contact_force_peak` / `env_contact_impulse` carry the force.
- **One scoring ladder (P6s2a), GPU tier 2 passed 2026-11-17 (`115c2f4` vs `056dcf5`):** e2e PhysX 11 / 11 exact,
  Newton 11 / 11 discrete-equal, six synthetic arrange / pour / turn_faucet smokes pass (integrator.md, STATUS
  2026-11-17 15:46). Host evidence above.
- **One twin plan format (P6s2c1), GPU tier 2 passed 2026-11-18 (`a3feeaf` vs `e8089f7`):** twins on G1D and
  YAM_bimanual, PhysX 40 / 40 exact, Newton 40 / 40 discrete-equal (integrator.md, STATUS 2026-11-18 05:15). Host:
  DROID plan hashes 0 of 399 changed; the 1,554 shared-robot hashes changed in schema only, every resolved draw equal
  and the shared engine's wave dict equal key for key to the one it replaced (`tests/test_twin_plan_format.py`, seeds
  0, 1234, 2026).
- **One scene builder (P6s2d1, merged 2026-11-20).** `realm.sim.scene_builder.build` builds every wave of
  both engines from an entity provider (`DroidScene`, `SharedScene`) in DROID's order. DROID: every build call of every
  twin x 17 perturbations x both engines unchanged on the host (`tests/test_scene_build_order.py`). Shared robots: the
  robot now comes before the table, twin scenery and conveyor, and on twins the backdrop before the scenery (prim and
  body order, so every shared cell may move at float level on both presets); room prims are dropped before the
  segmentation labels; the reset bracket ends with `scene.update(0.0)`; a failed build clears the simulation context.
  Tier 2 (3bb37ab against main acd06d5, holders 308680/308681): PhysX exact on DROID (twin matrix 61/61 equal,
  e2e, determinism) and on the shared twins (40/40, values equal with bodies matched by name; only the global body
  indices move) and native row 6 (6/6 cells). Newton (not bit-repeatable): DROID twin matrix 8-9 of 62 cells differ
  from main against 6 of 61 between two main runs, all velocity-clamp ticks +-1..2 or a tied spawn-contact partner
  label; shared twins and row 6 (without `--deterministic`, which cannot build these scenes) within main's own spread;
  speed 259.2-261.1 env-steps/s against main's 259.4-262.0. Row 6 covers the three BIMANUAL tasks the folder holds,
  conveyor_klt and pour_pills_into_box (pour_into_goblet on PhysX only). The merge with main (A35's cell label in the
  reset hooks) was re-checked: PhysX e2e 11/11 equal to main `c4addcc`, Newton det_DROID and det_G1D(fruit) pass,
  the over-limit cell refuses with its cell named. The scene-order pins are regenerated with
  `uv run python -m tests.test_scene_build_order --write`. d1 adds 34 statements (providers, preset data, the
  `engine_object` path); d2 removes the handle building and the teardown difference.
  **A silent difference it removed:** before d1 the shared-robot twins ignored `REALM_SHIPPED_ASSETS`
  (`shipped_mode()`): with `off`, a G1D / YAM twin on PhysX still spawned the shipped SimReady packages while DROID
  spawned the registry wrappers. They now take their objects through `shipped.engine_object`, as DROID's
  `engine_plan`; the default (`auto`) is unchanged.
- **Stage 2 (d3, c2, d4a, d4b, d2, d2b, commit 6) was GPU-verified as one batch and merged as `04de72a`
  (2026-11-20):** every expected change observed, everything else PhysX-exact against `c231924`; F1-F5 resolved or
  accepted (`tmp/code-quality/stage2/gpu_verify.txt`, integrator.md 3521-3566). The track entries below cite its rows.
- **One read point (d3), GPU passed in the stage-2 batch:** DROID PhysX e2e (102 cells) and matrix shard with
  invariants, `qpos` and actions equal and only the cart / ee column groups moved, as stated; G1D / YAM PhysX
  bit-identical; DROID videos frame-identical; DROID_specialist h4 (F1) accepted (gpu_verify.txt).
- **One application point on the shared engine (P6s2c2, 2026-11-19), GPU passed in the stage-2 batch** (PhysX classes
  hold on all 50 cells; Newton within BASE x5, F2 accepted as contract lines A50; gpu_verify.txt). A shared wave's
  reset writes everything its plan says before its one settle, as DROID's `apply_initial_state`: moved objects
  (VB-POSE, V-SC) at their planned resting poses, B-HOBJ, the V-VIEW head rig; then the settle. The reset-time
  perturber, its 0.3 s second settle and its render / `scene.update(0.0)` pass are gone; V-LIGHT is authored with
  the build for every shared wave (before: BIMANUAL waves edited the lights at reset, which OVRTX may not see).
  BIMANUAL simulation changes for VB-POSE, V-SC (objects settle once, VB-POSE's main object at its own planned
  height instead of its settled one) and V-VIEW / V-LIGHT images (same pose and light, authored earlier); plans:
  2,454 of 24,548 BIMANUAL cells change form only (VB-POSE / V-SC moved poses as resting poses), every draw equal;
  DROID and twin plan hashes unchanged. Two defects fixed: B-HOBJ scaled every joint of an articulated main object
  (Isaac Lab 3.0.0 writes every joint when `joint_ids` is omitted; host reading, VERIFY-IN-CONTAINER)
  (G1_B open_cabinet / close_cabinet: both doors), now its task joint only, as DROID; and a reused scene
  (`bimanual_eval`, repeats > num_envs) reapplied its first wave's B-HOBJ factors to later waves, now each wave's.
  **Do not quote, affected by that defect:** every BIMANUAL-suite (native task) B-HOBJ cell evaluated on the shared
  engine with `--repeats` greater than its wave size (`--num_envs`), before P6s2c2: rollouts of the second and later
  waves ran wave 1's mass / joint factors while their journal and report recorded their own draws. Single-wave cells
  and the DROID twins (one env per wave, a rebuilt scene per plan) are not affected. Host test:
  `test_a_reused_scene_simulates_the_b_hobj_draws_its_journal_records` (fails on `3bb37ab`).
  A reused scene is rebuilt when the wave's V-LIGHT differs (one build per V-LIGHT wave, as twins already did).
  Cost (A50.2): shared-robot V-LIGHT cells build every wave (25 builds per 25-rollout cell, was 1); each extra
  build is 1.6-4.2 s on PhysX and 5.4-20 s on Newton, so about 40-100 s (PhysX) and 130-480 s (Newton) per cell.
  Every other kind builds as often as before (host count, `tmp/code-quality/stage2/a50_reuse.txt`).
  V-LIGHT in place (maintainer decision D2, 2026-11-20): on Newton + OVRTX a kept scene takes the next V-LIGHT draw
  in place, DROID twins and shared robots, one build per V-LIGHT cell (GPU gate G2: in-place frames equal fresh
  builds). PhysX + Kit RTX keeps a build per wave (G1: in-place frames 2-5 grey levels brighter on 5-14% of pixels).
  The split is data, `SimPreset.light_in_place` (`realm/sim/presets.py`). Host count (`a50_count_builds.py`, 25
  rollouts, 4 envs): V-LIGHT 1 build / 24 rebinds on Newton, 25 builds on PhysX, DROID and G1D; every other kind
  unchanged. G7 GPU PASS (`e7f3ed7`, 2026-11-21, integrator.md "vlight-preset"): Newton 1 build + 24 relights, PhysX
  25 builds. Owed (R4.1): a PhysX V-LIGHT frame comparison.
  Tier 2 before the rebase (holder 310826, BASE `3bb37ab` vs NEW `edf4bc8`, `tmp/code-quality/c2/tier2_h200.txt`
  RUN 2): PhysX Default exact in state and pixels; the kinds that
  apply nothing at reset state-exact; B-HOBJ on the G1_B cabinets scales only the task joint (door_1), the cabinet
  moves by at most 1.4e-6 m, robot state equal; V-VIEW state-exact (twin G1D: head camera pose about 1e-7 m,
  float32 rounding of the one rig path that replaced the twin's own; physics equal); V-LIGHT has its own class:
  wave 1 exact, waves 2+ robot state equal, objects 1e-7..2.5e-5 m, images changed by design, because every
  V-LIGHT wave is now built while the old code reused wave 1's scene and its light; VB-POSE / V-SC judged by reset
  rates (not worse; conveyor_klt better). **BASE's Newton V-LIGHT never lit OVRTX:** on Newton + OVRTX a BIMANUAL
  V-LIGHT frame equalled Default up to renderer noise, so **earlier Newton V-LIGHT results for BIMANUAL are void**;
  c2 fixes it (the draw now reaches OVRTX as on PhysX). Newton risk to watch: V-SC G1D conveyor_klt diverged once
  (step 66) in NEW only; V-SC YAM on the same task diverges in every tree.
- **One launcher entry surface (P6s2d4a, 2026-11-20), GPU passed in the stage-2 batch** (CLI rows EXPECTED, DROID
  `--full-res` included; gpu_verify.txt). One `evaluate()`, one
  command line and one runtime launch (`realm/sim/launcher.py`; `sim/bimanual/launcher.py` deleted, `eval_policy` a
  thin wrapper); no default changed: where the entries differed (seed, the shared default task, max_steps and
  horizon, log root) the value is per-entry / per-robot data until the maintainer answers A38's A/B/C. Pinned by
  `tests/test_entry_surface.py` (resolved `RunConfig` and plan hash per entry). Stated changes
  ([CLI reference](CLI-Reference.md)): `--full-res` honours `REALM_FULL_RES` (a defect; only CLI runs with it exported
  and no flag move); DROID honours `--task`, and `--task` / `--task_cfg_path` with different values are refused;
  `--rendering_mode` sets a shared robot's render quality; the campaign prints its `PASSED` line. Moves:
  `realm/config/bimanual.py` -> `realm/config/knobs.py`; the campaign set to `tooling/campaign/` and
  `scripts/clara/campaign/`. A defect found by its tier 2 (the shared runtime closed right after `start`) is fixed
  and pinned. Statements of the touched modules -71; engine_conditionals 77 -> 74.
- **Twins on the shared robots through the one entry (d4b, 2026-11-20), GPU passed in the stage-2 batch** (12 / 12
  twin cells; gpu_verify.txt). A shared
  robot (G1D, YAM, YAM_bimanual, ...) takes a DROID twin config, `--task REALM_DROID10_TWIN/<task>/default.yaml`,
  through the CLI, `evaluate()` and `eval_policy`, as DROID does; before, the shared driver read every task as
  `SUITE/name` and refused it ("missing or ambiguous"). The driver plans the twin with `twin_transfer.build_plan`
  (one env per wave, `--num_envs` above 1 logged and run as 1), journals each rollout's `ScenePlan` and runs its
  `shared_view`. A twin task's background default is its stage's own panorama on every entry
  (`run_config.TWIN_DEFAULTS`, as DROID's rows); every other default is the entry's. Pinned: the new twin cells of
  `tests/test_entry_surface.py` plan exactly as `tooling.physics.twin_matrix.plan_cell`, and a driver run journals
  the census stream (`layout_diversity.eval_stream`); existing cells and plan goldens unchanged.
- **The 1.x facades are gone (d2's commit 6, 2026-11-20), GPU passed in the stage-2 batch** (DROID smoke equal;
  F5 `twin_cell` read fixed in `885f0a1`, 4 / 4 per preset; integrator.md 3549-3554). `EnvView` and
  `environments/task_progression.py` (`TaskProgression`) are deleted: `realm.rollout` reads a DROID env by index
  through `env_logic.DroidWaveLogic` (`ee_pose`, `contact_pair`, `grasping`, `placed_on_target`, `stage_done`,
  `to_robot_frame`, `poses_of`), the same values the views returned (GRASP is the wave scorer's value of the step).
  With them went the scorer's facade-only paths (`Snapshot.from_states`, `Body.from_objects`, `WaveScorer.check`,
  its per-row reset and observed EnvStates, `Reference.rows`, `StageLadder.first_incomplete`); the tests that
  compare with the legacy ladders keep them as a test adapter (`tests/fakes/droid_progression.py`).
  `test_driver_reads` REFERENCE and `test_driver_replay` EXPECTED unchanged. The parked expert's tooling path
  A37.3 worried about (`tooling/physics/interaction_cell`) left main with the experts, so nothing needed
  repointing. Statements -206 (touched modules); scorer files 694 -> 666 (A37.5 met).
- **d2 (the Franka as a Manipulator on the one env class), P6s2d2, GPU passed in the stage-2 batch** (determinism
  4 / 4, teardown pairs, speed PASS; gpu_verify.txt). The contract split and `DroidFranka` (moved verbatim from `RealmEnv`), one substep loop
  (`step_rules.run_substeps`), one `SceneHandles`, one scorer class (`ladder.WaveScorer`, A37.5: scoring + rubric +
  ladder 762 -> 694 statements; the shared spec facts in `environments/shared_reader.py`), one env module
  (`sim/bimanual/env.py` deleted, A37.4), DROID's teardown for both engines (`sim.stop()` before `clear_instance`,
  A37.9), and **one env class** (commit 5): `environments/env.Env` (one reset / warm-up / step / read / capture /
  park / close skeleton) over the robot it drives (`DroidFranka`; `robots/joint_drive.JointDrive` for the shared
  robots), a reader per engine (`DroidReader`, `SharedReader`) and the engines' remaining order differences as data
  (`env.EnvOrder`: park on the read or at the next step, render in the step or after the read, the reset read,
  where frames are taken, reset passes, timer scopes; Engine-Layout layer 2). `RealmEnv` / `TaskEnv` and `DroidWave` /
  `SharedWave` are gone (`droid_env` / `shared_env`, one adapter `wave.EnvWave`). The DROID and shared simulator
  journals with written-value digests (`tests/test_droid_env_order.py`, `tests/test_shared_env_order.py`),
  `test_driver_reads`, `test_driver_replay` (EXPECTED), `test_plan_golden` and `test_scene_build_order` are unchanged
  at each commit. **Statements are over the target:** d2 is +40 against its base 57b3842 (commit 5 +33 against
  e37ff7f; A37.8 asks -340 to -450), so the stage 2 running total is +91 ((b) -15, c1 +36, d1 +34, d3 -4, d2 +40)
  before c2's -20 and d4a's -71 (touched modules), which `stage2-all` adds: about 0, not yet negative (A22). The Q's estimate counted the shared env's own reset, read and
  expert code (~260 statements: defaults and perturber, hand-link read, frames, audit, trace, the expert surface) as
  duplicates; it moved into `SharedReader`, and the order kept as data keeps both read / capture / park paths.
  engine_conditionals 76 (target 75/76 met). Next: "d2b" (unify `EnvOrder` to DROID's order and the parked objects'
  joint write, with a d1-style shared comparison, A37.2).
- **d2b (stage 2), GPU passed in the stage-2 batch** (G1-G5 pass; DROID renders per episode 49 -> 50 as stated;
  gpu_verify.txt): one order for both robots, `env.EnvOrder` gone (A47.1):
  park on the read, capture after the read and the park (no substep renders; renders per chunked-policy episode
  pinned unchanged, `tests/test_render_count.py`), the settled state read and judged at reset, frames taken at the
  capture (camera clock + control dt), `RESET_PASSES` for DROID's reset capture too, the union of timer scopes
  ([Profile](Profile.md)), and the parked articulated objects' joints written back on the shared robots too. Deleted
  (A47.2): the shared audit, the grasp trace (`BIMAN_PHYS_AUDIT` / `BIMAN_GRASP_TRACE` retired: fields kept for the
  plans' recorded configuration, never read), the reader's dead wrappers, aliases and copied attributes. realm/
  statements -74 against `da2c93b` (env.py 721 -> 651); engine_conditionals 73 -> 72. Expected GPU changes:
  `tmp/code-quality/stage2/d2b_expected_changes.txt`.
- **Unverified on GPU while P7 (policy-driven slice) is not run:** scoring stages beyond the first with a real
  policy (every GPU comparison so far drives a hold or sweep policy that ends in the first stage); TOUCH / GRASP for
  a non-env-0 main in multi-env SB-NOUN waves (host-verified only; P2's GPU probe shows forces, not stages).
- **Newton with `--deterministic` cannot build scenes over 60 DOF per world:** the flag pins MuJoCo-Warp's dense Jacobian (`realm/sim/newton_cfg.py`), which stops at nv > 60; runs without the flag keep `auto` and are not limited. nv is per world (robot + 6 per free or kinematic body + articulated joints); a host census puts 19.6 % of planned rollouts over 60 (most twin cells, 93 % of V-SC catalogue cells). Such cells, and those past the solver's index range (G1D `DROID10/put_banana_into_box`, nv = 55), refuse with `DenseDofLimitError` / `IndexRangeError` naming the cell. The maintainer wants no deterministic path for large scenes: Newton runs without the flag, judged by discrete columns and rates against repeated main runs.
- **Plans no longer depend on the host CPU (A40, 2026-11-20):** plan-building math goes through `realm/plan_math`
  (no BLAS/LAPACK, libm transcendentals); all 17,544 twin and native plans hash the same on login01 (AVX2) and an
  AVX-512 L40S node ([Reproducibility](Reproducibility.md)). The 357 G1D goldens moved (reset posture, <= 1.5e-15 rad);
  G1D runs from saved plans made before this report `reproduced: False`. Before the fix, node-built plans differed in
  the last bits (G1D reset posture, pick_spoon B-HOBJ); BASE and NEW in each comparison were built on the same node.
- **Newton object CoACD pieces: regenerated per install, pinned by digest (decided 2026-11-22):** the pieces stay in
  the collider cache (first Newton build fills it, never committed); `tests/golden/coacd_pins.json` pins one digest
  per component, the parameters and CoACD 1.0.7, and `tests/test_coacd_pins.py` (in `make check`) checks the local
  cache against it ([Containers](Containers.md#coacd-pins)). Census with Newton's importer split: 69 components
  (715 spawn items, 300 declared refusals, 0 failures); all 69 pinned, 0 unbuilt, from a full cold `--census
  --rebuild` in the 1.9 image (`2601b46`, 2026-11-26).
- **Docker launcher collider-cache mount (`ecf2dd0`), host-tested only:** `scripts/run_docker.sh` persists
  `~/.cache/realm` under `$REALM_DATA_PATH/isaac-sim/cache/realm` ([Containers](Containers.md#collider-cache));
  `tests/test_cluster_launchers.py` runs the launcher against a stub `docker` and checks the mount and the host
  directory. Docker does not run on Clara. Owed: one Docker run that builds a Newton scene twice and shows the
  second build reading the cache.
- Original parity scope: [Benchmark parity](Benchmark-Parity.md).

## Working on top of this state

- Branch from `main`; run `uv run make check` before pushing. GPU claims need container evidence.
- Keep the defaults above (named once, `realm.sim.presets.DEFAULT_PRESET`). New engine/renderer work must keep
  Newton selectable (`--sim_preset newton`) and must key rates, wave rules and render cadence on the preset
  selected, never on "the default".
- Do not change controllers, gains or delays for sim-to-real alignment. The maintainer accepted the measured
  alignment above as is (target: EE about 1 cm, joint under 1 deg mean).
- Do not hardcode a render interval; render cadence follows policy chunk queries.
- `RenderSettings.from_env` / `ColliderSettings.from_env` parse every field of their class: an invalid value in
  any of their variables raises in every reader of that class. Valid values are read as before.
- Record corrections here when a claimed result turns out wrong.
