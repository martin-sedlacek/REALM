<!-- Archived verbatim from wiki/Newton-Matrix.md at a72e430 (2026-11-15). Only relative link targets were rewritten for this directory. -->

> **Archive.** Newton twin-matrix campaigns of 2026-11-13 and 2026-11-14 (pilots, eb927e9, 6e63436, same-plan PhysX reference), moved out of Newton matrix. The live page is [Newton-Matrix](../Newton-Matrix.md). This snapshot is history: commits, jobs and numbers are as recorded at the time and may be superseded.

# Newton twin verification

Maintainer scope (2026-11-13): continue physics integrity, then establish perturbation execution
and sensor/render acceptance for the eight active twins across DROID, G1D and YAM. Drawers,
G1 profiles, scripted experts and trained-policy success remain parked. PhysX main remains frozen.

The matrix includes DROID, G1D, single YAM, bimanual YAM and crank bimanual YAM, all 17 settings,
and seeds 0, 1234 and 2026: **2040 requested cells**. Declared incompatible push settings and the
push verb opt-out stay visible and never count as simulated perturbation passes. Every applicable
cell needs its own saved plan, complete matching-source verdict, physics evidence and policy-camera
images. Image files and logs live outside Git. Automated completion alone does not establish visual
acceptance or task solvability.

## Execution

`tooling.physics.twin_matrix prepare` samples every plan on the host, before simulation. It preserves
the DROID planner's scene, language, category sampling and RNG. Shared transfers run one environment
per scene. Geometry undergoes the established horizontal translation; B-HOBJ factors and V-AUG
settings are copied into the shared runtime. V-BG uses the drawn room; V-LIGHT authors the recorded
dome intensity/tint before OVRTX scene construction. Under transferred V-VIEW, the sampled DROID
external viewpoint becomes the shared head-rig anchor, preserving the rig's relative stereo pose,
its own pixel calibration and wrist mounts. Default and VB-POSE plans keep their existing structure.

`tooling.physics.twin_cell` executes the saved plan with Newton + OVRTX. It resets/settles, holds for
60 control steps and renders on demand every 16 steps. A GPU monitor observes each actual solver
integration inside the production CUDA graph without synchronizing during capture or modifying
state/forces. It records nonfinite bodies/quaternions and near-spawn object speeds over 1.5 m/s.
Capacity exhaustion is inconclusive. Images must be nonblank, runtime prompts must match the plan,
and camera/dome/native-mass readbacks validate the relevant perturbations. Cooked support-map bounds check final tabletop support without rotated-AABB false penetration.
These checks are under GPU development; no full matrix pass has been claimed.

Use a committed frozen checkout and the prepared asset environment from Verification. Reuse the
persistent allocation sequentially; do not create a batch per cell. The current allocation is
**H200 `284293`** (one GPU, eight hours) plus **`284672`** (four GPUs, eight hours): L40S `284249` was queued, while H200-06 had idle capacity; the L40S
request was cancelled when H200 started. Node-local Kit/OVRTX caches are reused.

```sh
uv run python -m tooling.physics.twin_matrix prepare --out tmp/newton_matrix
uv run python -m tooling.physics.twin_matrix run --out tmp/newton_matrix --jobid 284293
uv run python -m tooling.physics.twin_matrix report --out tmp/newton_matrix
```

`run` supports robot/task/kind/seed subsets and `--limit` for interactive probes. Existing verdicts,
including failures, are preserved: after a source fix, prepare a fresh manifest/output. A source or
plan mismatch, missing image, incomplete process or declared refusal cannot satisfy a pass.

## Physics checkpoint before expansion

VERSION 2.5.8 cup regression: eight environments, 72 objects PASS, peak 1.141 m/s (`283079`).
G1D and crank YAM shared contact checks: eight environments each PASS on `284293` using frozen
`54004e1`. The corrected four-asset mixed sponge replay still fails, peak about 7.3 m/s.

An exact assembled-model shadow comparison preserves geometry, masses and contact parameters.
The corrected native snapshot matches the pre-integration body position exactly. A native MuJoCo
rollout from a contact-free state 119 integrations (0.248 s) before the Newton launch also ejects
the sponge, **7.274 m/s**, with the same 0.004 s contact time constant and impedance. This shows the
pathological contact context also fails in native MuJoCo; it does not certify Newton's normals or
justify an object-specific patch. Keep the context unqualified and the source assets unchanged.
The earlier `native_shadow_258/` comparison read state after stepping and is diagnostic-invalid;
use only `native_shadow_258_corrected/`, including its saved native model/history and replay script.

Evidence under `tmp/newton_integrity_20261113/`: `convex_2_5_8_remaining/`,
`native_shadow_258_corrected/`, `matrix_host_tests.log` (128 PASS), and
`monitor_cpu_tests.log` (actual Warp CPU reduction, 1 PASS). Expanded transfers and the graph monitor
still require current-source GPU acceptance; `VERIFY-IN-CONTAINER`. See [Status](../Status.md) and
[Newton TODO](../Newton-TODO.md) for the broader physics qualification boundaries.

## Current campaign and worker lifecycle

Frozen source **`6e053bf`**, VERSION **2.5.9**; full manifest and independent per-profile worker reports
are under `tmp/newton_matrix_6e053bf/`. Of 2040 requested cells, 1995 are runnable, 30 are declared
incompatible and 15 are deliberate push verb opt-outs. Plans are preserved exactly from `230049d`
only after checking unchanged runtime and plan-builder fingerprints. No older execution evidence
is reused. The first full DROID worker is running; shared profile background checks precede their
full workers. Visual review remains pending.

At `230049d`, all five profiles passed Default, V-AUG, V-VIEW, V-LIGHT and B-HOBJ on the green-block
task, seed 0. Two warehouse reruns completed physics/camera checks; a watchdog then captured native
`ovrtx/_src/bindings.py:1940` spinning in interpreter-exit cleanup. The isolated cell now publishes
its verdict before launcher teardown, flushes output and exits, as the shared launcher already does.
Failure and inconclusive verdicts remain nonzero and cannot count as passes. DROID warehouse
acceptance under the new worker: PASS, 56.51 s, native CUDA graph enabled, timestep 1/480 s.
This workaround is limited to the one-cell verification worker; native OVRTX cleanup remains an
upstream/runtime limitation. No physics, source asset or Hub-mode change was made.

Diagnostic evidence: `tmp/newton_integrity_20261113/warehouse_profile_230/` (py-spy),
`warehouse_repeat_230/` (watchdog cleanup stack), `warehouse_lifecycle/` (new-worker checks).
Focused host lifecycle/report checks: 23 PASS; transfer checks: 117 PASS; actual Warp CPU
monitor/cooked-bounds checks: 2 PASS. Required-tree Ruff plus the new matrix tooling passes.

## Expanded support/native acceptance (`eb927e9`)

Current full matrix: `tmp/newton_matrix_eb927e9/`, immutable source **`eb927e9`**. Fixed mechanisms
are checked against their physical root topology rather than a tabletop. Scalar B-HOBJ joints are
checked against native MuJoCo-Warp gain/bias, friction-loss and effort-range arrays. Switch probes
on all five profiles have zero anchor error and no physics failures, but correctly report **partial**:
SolverMuJoCo does not enforce joint velocity limits. Existing large default limits are not an authored
low-speed cap, but a matching Lab/model array cannot prove enforcement. This blocks an unqualified
full B-HOBJ pass. Details in [Newton TODO](../Newton-TODO.md).

Focused host checks: **141 PASS**. Runtime and plan-builder hashes still match `230049d`; old pilot
execution results are preserved separately and not relabelled under the expanded verifier. Periodic
traceback dumps diagnose stalls. Exact same-source switch probe results are copied with an
`evidence_origin.json` record, preserving their partial verdicts. No source asset was edited.

At 2026-11-13 23:43 UTC the campaign had **779 PASS, 186 review, 3 FAIL, 10 partial**; 1012 pending
and five live/incomplete workers. This is progress, **not acceptance**. Most reviews are marker
roll-off and shared half-apple loss. The three failed near-spawn speed gates are 1.51–1.59 m/s;
no nonfinite states were reported in those failures. The machine-readable report holds exact cells.

The marker begins with the existing 5 cm reset drop. Native MuJoCo with the same assembled geometry,
inertia, mass, friction, contact parameters and initial state stays near x=0.5499 m; Newton's
multicontact path can move it 0.3 m or roll it off. The CPU replay uses constant initial external
robot forces and reports only counter contact for the marker; it is a bounded contact diagnostic,
not a policy replay. Exact same-state one-step shadows confirm a contact/manifold difference near
first impact. Evidence: `marker_trace_eb/`, `marker_impact_eb/`, `marker_graph_eb/` under
`tmp/newton_integrity_20261113/`. The graph trace is read-only and does not fix the failure.

A diagnostic-only global candidate always retains the primary MPR/GJK contact in the generated
manifold. First marker comparison reduces horizontal drift from about 0.30 m to 0.03 m. This is
**not a production fix or acceptance**; repeatability, shared scenes and general regressions remain
owed. Candidate source/evidence: `marker_deepest_candidate/`. No object names are used in its
physics rule and no asset file, mass, friction or pose is changed.

## Fixed-source matrix (`6e63436`, 2026-11-14)

Output `tmp/newton_matrix_6e63436/` (15 units `<PROFILE>_s<seed>`, frozen worktree
`REALM_v2_wt_newton_6e63436`). Of 2040 requested cells 1953 are runnable: 42 G1D `push_switch` cells
are refused (no policy camera can frame the wall switch from the shared head rig), 30 are declared
incompatible, 15 are verb opt-outs. The verifier is the stricter one: application evidence for all
17 kinds, displacement from plan, depth-aware task visibility, first-step contact depth.

| | cells |
|---|---|
| PASS | 1849 |
| review | 60 |
| partial | 11 |
| FAIL | 0 |
| not run (allocation expired, owed) | 31 (YAM_crank_bimanual seed 2026) |

Objects: 9,152 checked, 0 off support, 0 sunk, 0 nonfinite bodies; no ejection gate tripped.

General defects fixed on the way (none names an object, task or scene):

- **Manifold weld tolerance.** Newton 1.6.1 `geometry/multicontact.py:28` compares `EPS = 1e-5`
  against squared lengths, welding manifold points within 3.16 mm; a narrow patch collapses to a
  biased segment and a resting cylinder rolls. `realm/sim/newton_manifold.py` (marker 55/60 -> 0/60).
- **Contact refresh.** Contacts were refreshed at 120 Hz inside a 480 Hz solver; now 240 Hz
  (`presets.NEWTON_COLLIDE_HZ`). Shared half-apple loss gone.
- **Reset drop** 5 cm -> 2 cm on Newton (`config/shared.py spawn_drop_m`); PhysX keeps 5 cm.
- **Plan-time solid overlap** predicate (`resting.solid_overlap`, `_helpers.separate_solids`).
- **View rules** at plan time (`environments/view_rules.py`): clearance, visibility, robot share;
  V-VIEW redraws inadmissible placements. OVRTX ambient follows the V-LIGHT draw.
- **Fixed bodies simulated as free** (`12a3f42`): Newton imports a body with
  `physics:rigidBodyEnabled = false` as a free body (`utils/import_usd.py:1679`). The DROID mounting
  desk rested on the ground plane and fell under the raised floor of one room; it is now kinematic,
  and the verifier reports any moving body that is neither the robot's nor a movable plan object's.
  DROID seed 1234 rerun on `12a3f42`: 132 PASS, 1 partial, desk speed 0.

Review and partial classes:

- 49: single-arm YAM, the main object is under the raised gripper at reset and hidden from the head
  camera by the robot's own arm (42 are `put_banana_into_box`). **Accepted** (maintainer,
  2026-11-14); `49675a7` counts what the robot's own bodies hide as shown.
- 10: `pick_water_bottle` VB-MOBJ, the per-axis rescale draws a bottle 3-3.5 cm thick and ~17 cm
  tall, which tips at reset and stays on the table. **Accepted** (maintainer, 2026-11-14);
  `30fe4b4` records a slender shape (base under tan 15 deg of its height) lying near its place as
  tipped. Whether PhysX tips the same plans is being measured.
- 1: YAM_bimanual `push_switch` V-SC, clutter planned 13.6 mm inside a finger at the start posture.
  Open: no plan rule tests objects against the robot's reset occupancy.
- 11 partial: `push_switch` B-HOBJ, SolverMuJoCo does not enforce joint velocity limits. Open.

Operational: every cell on one node hung in `import carb` for 1 h 50 min behind a stale
`/dev/shm/sem.carbonite-sharedmemory` left by a killed Kit process; delete it when cells stall at
import. Those timeouts are kept in `infra_timeouts_h200-06/` and were rerun.

## Same-plan PhysX reference (2026-11-14, partial)

The PhysX figure the Newton matrix was read against (1 of 4,008 objects off support) came from another
harness: `tooling/placement/support_probe.py` on DROID only, 8-env waves it sampled itself at seed 1234,
cameras off, a rotated planned-extent box instead of collision geometry, and no scene, sensor or
perturbation read-back. `twin_cell` now executes a saved plan on either preset through one code path;
what differs is isolated in `tooling/physics/twin_engines.py` (Newton: solver arrays and the in-graph
monitor; PhysX: one tensor rigid-body view, the stage's collider prims, a host monitor after every
`sim.step`). PhysX is not asked for spawn contacts or solver buffer capacity (`not_measured` in every
result). Nothing in `realm/` changed.

```sh
uv run python -m tooling.physics.twin_matrix prepare --out OUT --preset physx --plans tmp/newton_matrix_6e63436/DROID_s0 --robots DROID --seeds 0
uv run python -m tooling.physics.twin_matrix run --out OUT --shard 0/1
```

`--plans` takes the plans of an earlier output byte for byte and records whether the current planner
still reproduces them (all 428 prepared here do). `--spawn-drop-m` is a diagnostic that replaces the
reset drop; its cells report partial, never pass.

Run on allocation 288531 (source `2887151`), seed 0, kinds Default, VB-POSE, VB-MOBJ, V-SC, VSB-NOBJ,
SB-NOUN, B-HOBJ: DROID **54 of 54** cells, G1D **41 of 49** (the allocation ended; G1D refuses
push_switch at plan time). Against the Newton matrix results of the same plans, 95 cells / 553 movable
objects:

| | PhysX + Kit | Newton + OVRTX |
|---|---|---|
| Off support / sunk (main, target, distractor rows) | 0 / 0 of 488 | 0 / 0 of the 483 paired |
| Nonfinite bodies | 0 of 3,142 | 0 |
| Settle displacement from plan, xy cm, median / p90 / max | 0.01 / 1.36 / 21.30 | 0.00 / 1.41 / 10.93 |
| After the hold, median / p90 / max | 0.01 / 1.17 / 21.19 | 0.01 / 1.21 / 10.80 |
| Same object, between engines, median / p90 / max | 0.01 / 0.67 / 21.10 | |
| Peak near-spawn speed, m/s | 1.62 (5 cm drop lands at 0.99) | 0.79 (2 cm drop: 0.63) |
| Slender objects tipped | 1 | 1 (the same object) |
| Blank policy images / main object not visible | 0 of 231 / 0 | 0 / 0 |

Findings, none of them an object-specific rule:

- **VB-MOBJ slab** (a standing object rescaled to a 3.0 or 3.5 cm base under 17.5 cm): tips on PhysX at
  its 5 cm drop (DROID seed 0, tilt 72 deg) as on Newton at 2 cm. Diagnostics on both seeds and both
  profiles: at a 2 cm drop PhysX tips 4 of 4; at 5 cm Newton tips 4 of 4 and the 3.0 cm slab leaves its
  pan (18 cm); at 2 mm Newton stands 4 of 4, PhysX stands the 3.0 cm slab and still drops the 3.5 cm one
  (2 of 2). The reset drop tips it, on both engines. A general remedy to evaluate: bound each object's
  reset drop by its own planned stability (base width over height), not one drop per engine.
- **Near-spawn speed gate**: one PhysX cell exceeds 1.5 m/s (DROID pick_water_bottle VSB-NOBJ, the
  swapped-in object lands in the pan at 1.62 m/s and stays within 6 mm of its plan). Newton peaks at
  0.72. The same plan on G1D PhysX reaches 1.22 m/s and the object leaves the pan (21 cm from plan, on
  the table); on Newton it stays within 1 mm. This is the only main-object disagreement in the slice.
- **V-SC distractors**: eight end 3 to 8 cm apart between engines; six of them are 6 to 12 cm from
  their plan on both engines (they roll). One PhysX distractor is still moving after the settle (4 cm
  and a flip during the hold). A thin distractor rests tilted on G1D PhysX (height 1.29 x planned) and
  flat on Newton. No task object is involved and none leaves the table.
- 15 G1D PhysX cells read `fail` for a primitive collider extent. That is a defect of the first PhysX
  read-back (it took the view's pose at attach as the authored pose; the shared engine has stepped by
  then), fixed in `e17c7dd` and **not yet rerun**. Bounds, displacement, support and speed in those
  cells do not use that baseline; tilt and own-frame extent of the G1D PhysX cells are void.

Not run: G1D PhysX pick_spoon Default / VB-POSE, pick_water_bottle V-SC / VB-MOBJ, stack_cubes V-SC /
B-HOBJ / VB-MOBJ / VSB-NOBJ; seeds 1234 and 2026 on PhysX (prepared, `tmp/physx_parity/wide_2887151/`);
the YAM profiles; the other ten kinds; a same-source Newton rerun (2 of 103 cells, within 3 mm of the
matrix). Evidence: `tmp/physx_parity/` of the `newton-physx-parity` worktree (`comparison/`,
`slice_2887151/`, `drop_901de09/`).
