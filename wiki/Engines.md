# Engines and presets

This page covers how a run selects its physics backend and renderer, the control and physics rates, and how
objects collide on each backend. Both REALM engines (DROID's, and the shared engine of G1D and YAM) take the same
flags.

```sh
python -u examples/02_evaluate.py ... --sim_preset physx     # the default: Isaac Sim PhysX + Kit RTX
python -u examples/02_evaluate.py ... --sim_preset newton    # Newton MuJoCo-Warp + OVRTX
python -u examples/02_evaluate.py ... --sim_preset smoke     # Newton + Warp rasterizer, plumbing tests only
```

## Presets

| `--sim_preset` | Physics (`--physics`) | Renderer (`--renderer`) | Use |
|---|---|---|---|
| `physx` (default) | `isaacsim_physx` | `isaacsim_rtx` (Kit RTX) | Benchmark runs; the configuration accepted on the DROID twins |
| `newton` | `newton_mjwarp` | `ovrtx` (kitless) | Faster stepping for most robots; its open items are in [Newton TODO](Newton-TODO.md) |
| `smoke` | `newton_mjwarp` | `newton_warp` (Warp rasterizer) | Plumbing tests; its images are not valid policy input |
| `steel` | `newton_steel` | `ovrtx` (kitless) | Experimental: Skild AI's Steel solver (Steel 0.2 = skild-ai/newton `f6fc82a8b`, Newton 1.9.0.dev0) inside the same Newton path; needs a Newton 1.9 environment, see [Steel](#steel) |

The default is `realm.sim.presets.DEFAULT_PRESET`. `--physics` and `--renderer` override one part of the preset;
combinations Isaac Lab cannot run are refused (OVRTX with Isaac Sim PhysX, OvPhysX with Kit RTX). The selection is
written to the plan journal and the resume identity, so a Newton run never resumes a PhysX one.

The swappable [grippers](Grippers.md) run on PhysX only; both engines refuse a gripper robot on Newton.

## Steel

Open items are parked in [Steel TODO](Steel-TODO.md).

Steel is a solver preset of the engine registry (`realm/config/engines.yaml`, `presets.steel`: its physics selector
`newton_steel`, renderer, host module `realm/sim/newton_steel.py`, knobs `realm/sim/steel_settings.py` and config
builder `realm/sim/steel_manager.py`). Nothing imports those modules at module scope: `realm.sim.presets`, the CLIs'
choice lists and the shared engine's physics take the preset from the registry, and the env, both scene builders and
the Newton setup reach its hooks through `realm.sim.solvers` when a run selects its physics
(`tests/test_solver_imports.py`). A tree whose registry lists no solver preset (the DROID release cut) carries none
of its files.

`--sim_preset steel` (shared engine: `--physics newton_steel` or `steel`) swaps MuJoCo-Warp for
`newton.solvers.SolverSteel`; scene import, Newton's collision pipeline, colliders, OVRTX and scoring are the Newton
path's. Options follow Skild's porting guide (`realm/sim/newton_steel.py`): 24 PGS iterations (Steel's 12 let a
held block turn 2-4 deg in the grip; 24 match MuJoCo-Warp's ~1 deg for +8 % step time at 64 worlds), joint limits,
joint velocity limits and joint friction on (Steel defaults them off) -- except that the gripper joints the robot
config declares (DROID: `gripper_joint`, `gripper_passive_joints`; shared robots: `finger_joints`)
get no velocity-limit rows, which halved the pad force (36 vs 63 N), so the drive's effort limit bounds the closing
instead -- friction / restitution combine `max` (`realm.assets.contact_material.COMBINE`; Steel averages unless
told), `drive_mode="rows"` so effort limits bound the drive reaction, row
watermarks with a capacity check every run (256 articulation rows per world; free-body rows sized per scene, 1.3 x 64 per free body, at least 1024; dropped rows fill `constraint_rows_dropped` / `nefc_*` and end the episode as `rows_dropped`), friction
anchors without contact warm start, RUN_TO_RUN under `--deterministic`, torsional friction (`contact_torsion_device`, spin radius 0.02 m) on the finger pads: Steel takes torsion on primitives only, so at Steel model build every mesh pad of the pad links the robot definition names is replaced by a box fitted to its bounds (same body and material; assets and the other engines untouched). Steel ignores per-body gravity switches, so
the gravity-free robots (`mjc:gravcomp` bodies) get `g(q)` added to `joint_f` every substep
(`realm/sim/steel_gravity.py`). Contacts are hard: the MuJoCo-Warp impedance knobs (geom / equality / pad solref,
solimp) do not apply. The solver manager is Isaac Lab main's #8940 `SteelSolver` on the 3.0.0 manager API
(`realm/sim/steel_manager.py`); contact sensors read Steel's `CONTACT_F` observable.

Throughput tuning (Skild's one-knob-at-a-time procedure, 64 DROID worlds blind, 2026-11-22; a knob is kept only if
>= 5 % faster and the hand probe stays within the preset's numbers): baseline 148-178 ms/step over 6 repeats on a
shared GPU (mean ~163). Faster but rejected on the hand probe: 2 substeps (-36 to -46 %; held block 2-3 deg,
off-centre bottle 3.5-5 deg), 2 substeps + 32 iterations (-42 %; bottle 3-4 deg), 3 substeps (-19 %; bottle up to
4.5 deg), `contact_gap_gate=0` (-11 to -16 %; drops objects), `joint_limit_activation_gap=0.1` (-11 %; block
1.2-1.7 deg, bottle 0.9-1.2 deg, just outside the preset's 0.3-1.4 / 0.7-1.1). Within noise: 16 iterations (-4 %),
colored propagation (-6 %), articulation rows 100 (+3 %). No knob adopted; `REALM_STEEL_SUBSTEPS` (Steel's own
substep count, default 4) and `REALM_STEEL_OVERRIDES` reproduce each run.

Torsion (open question with Skild): before the gripper velocity-limit exemption and 24 iterations, an off-centre
grasp of the water bottle (2 cm along x) turned 8-10 deg in the grip on Steel (MuJoCo-Warp 0.2-0.4 deg), and the pad
spin radius (0, 0.02, 0.05 m) made no measurable difference under Steel's friction patches (Steel builds torsion per
contact group; under patches a group is a patch region, and a one-anchor region has no torsional friction of its
own). With the preset as it is now the same grasp turns 0.7-1.1 deg (pad force 63-67 N), so the large rotation came
from the grip setup, not from missing torsion; whether the pad torsion rows contribute at all is still unmeasured
(DROID hand probe, `tooling/physics/hand_probe.py --grasp_offset`, 2026-11-22).

The released image carries Newton 1.6.1, which has no Steel 0.2. The Steel image is `.docker/realm-steel.def`
(`realm.sif` plus the packages below). Run it with Newton 1.9 from skild-ai/newton
`f6fc82a8b` and MuJoCo / MuJoCo-Warp 3.17.0 ahead of the image's packages (`REALM_PYDEPS`, installed with
`uv pip install --target DIR --no-deps`); Isaac Lab 3.0.0 stays, with the Newton 1.9 renames shimmed in
`realm/sim/newton_compat.py`.

## Rates

| Robot | Control | Physics | Controller |
|---|---|---|---|
| DROID | 15 Hz | 120 Hz (8 ticks per control step) | Joint impedance every tick; DM Robotics mapper for Cartesian modes |
| G1, G1D, YAM, G1_unitree | 30 Hz | 120 Hz | Joint PD with the profile's gains |
| G1_unitree_native | 100 Hz | 200 Hz | Upstream implicit PD |
| Shared-engine profile with a swappable gripper | as its base profile | 480 Hz (PhysX) | as its base profile |

Rates are the same on both backends. On Newton every physics tick runs 4 MuJoCo-Warp substeps
(`realm.config.engine.NEWTON_SUBSTEPS`) and contacts refresh at 240 Hz. Controllers and gains do not change with
the backend ([Control modes](Control-Modes.md)).

## Objects and colliders

| | PhysX (default) | Newton |
|---|---|---|
| DROID twin objects | The SimReady package behind each registry stand-in, with its shipped SDF collider, mass and material (`realm/assets/shipped.py`) | The registry wrappers, with REALM convex hulls |
| Shared-engine objects | Registry wrappers | Registry wrappers |
| Collision pipeline | PhysX | Newton's own (`use_mujoco_contacts=False`) |

Both backends spawn the same pose and size, so plans and plan hashes are identical; the run record names which
assets spawned (`simulation.object_assets`: `shipped` or `registry`).

- **Collider rules** (`REALM_COLLIDER_RULES`, both backends): `auto` (default) applies one ladder to every object
  (sphere or box, convex hull, capped convex pieces) plus the thin-feature and mass rules; `legacy` the earlier
  rules; `off` passes every asset through as shipped (`realm/sim/colliders/`).
- **Masses**: under `auto`, every movable body's mass is material class x closed volume
  (`realm/assets/mass_rule.py`, classes in `realm/config/objects/mass_classes.yaml`); an authored mass is kept
  when plausible. Under `off` and `legacy` authored masses pass through.
- **Materials**: every object steps with its material class's material on every engine,
  bound at spawn over whatever the asset binds: one coefficient, restitution 0, combine `max`
  (`realm/assets/contact_material.py`; exceptions per engine in
  [Simulation truth](Simulation-Truth.md#object-materials-one-rule-every-engine)).
- **Shipped assets** (`REALM_SHIPPED_ASSETS=off`): spawn the registry wrappers on PhysX too.
- **Robot support**: the static support named in the robot definition (DROID's mounting desk `desk_a01`)
  collides as convex pieces, each reduced to a sub-hull within 0.5 mm and split to PhysX's GPU convex limits.
  The pieces ship as `realm/sim/colliders/derived/support_<key>.npz`; a support without a matching file is
  decomposed once (about 95 s) and cached under `REALM_COLLIDER_CACHE`. Every build prints a `support hulls:` line.
- **Reset drop**: movable objects are written slightly above their planned rest height and settle
  (`realm.config.shared.spawn_drop_m`).

Never edit asset files to change physics; the rules above act at build time.

## Newton solver settings

DROID on Newton runs MuJoCo-Warp with the `implicitfast` integrator, elliptic friction cones and impratio 1000
(`realm/sim/newton_cfg.py`). Constraint rows and contacts are per world (4096 and 2048, `MJWARP_NJMAX` /
`MJWARP_NCONMAX`), so they do not grow with `--num_envs`. A log line `Number of Newton contacts (N) exceeded MJWarp
limit (M)` or `nefc overflow` means that step's physics dropped contacts: find the bodies that fill the buffer
before raising a capacity (`tooling/physics/contact_census.py`, which counts them under the DROID scripted expert,
is on branch `wip-experts`).

## Determinism

`--deterministic` sets Isaac Lab's `PhysicsCfg.deterministic`: PhysX enhanced determinism, and Warp's
run-to-run mode for Newton's collision pipeline and MuJoCo-Warp. Without it, same-seed Newton runs differ in the
trajectories from the first step (plans never differ). Deterministic Newton uses MuJoCo-Warp's dense Jacobian, which refuses scenes
with more than 60 degrees of freedom; DROID scenes have 73, so DROID cannot run `--deterministic` on Newton.
Deterministic results hold on one GPU model only.

## Render quality

`--rendering_mode` changes the renderer settings (`realm/sim/render_cfg.py`):

| Mode | Kit RTX | OVRTX |
|---|---|---|
| `rt` (default) | Ray tracing | Ray tracing |
| `pt` | Path tracing, 8 samples per pixel | as `rt` |
| `r` | Reduced effects | Shadows off |
| `quality` | The shared engine's camera settings (GI, reflections, AO, translucency, DLAA) | as `rt` |

The Warp rasterizer ignores it. Any non-default mode changes the policy's input images. The shared engine refuses
`--rendering_mode`; it is DROID-only.
