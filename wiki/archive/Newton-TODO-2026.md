<!-- Archived verbatim from wiki/Newton-TODO.md at a72e430 (2026-11-15). Only relative link targets were rewritten for this directory. -->

> **Archive.** Newton investigation log of 2026-11-13 to 2026-11-15 (integrity, contact residuals, robot interaction, grasp slip, catalogue, mass rule, velocity limits), moved out of Newton TODO. The live page is [Newton-TODO](../Newton-TODO.md). This snapshot is history: commits, jobs and numbers are as recorded at the time and may be superseded.

# Newton TODO

PhysX + Kit with the dataset's shipped colliders is the default and the configuration validated on the DROID
twins (2026-11-11). Newton + OVRTX stays selectable (`--sim_preset newton`) and is the second priority. This
page is the one list of what is open on Newton; job ids refer to the runbook stream `realm_v2_isaaclab`.
Acceptance bar (maintainer): a low rate of objects leaving their support is expected from object geometry;
collision-driven ejections, NaN and crashes are defects.

The 2026-11-12 shipped-category DROID split, wrapper-aware clutter exclusions, sensible receiver
categories and flat-support posture also change plans. Only targeted PhysX reset/render checks were
run (5/5, job 281277); none of these changed pools has fresh Newton runtime acceptance.

## State after the fixed-source matrix (2026-11-14)

The twin matrix on `6e63436` has no physics failure (1849 PASS / 60 review / 11 partial / 0 FAIL,
0 of 9,152 objects off support; [Newton matrix](../Newton-Matrix.md)). The sections below that describe
marker roll-off, half-apple loss and the 202 support failures are history. Open now:

- Joint velocity limits: enforced on Newton since `newton-velocity-limits`, mimic groups through their
  leader since `newton-velocity-limits-2`; drawer probe still parked (see the item below).
- Catalogue ejections (section below): deep hull/hull MPR depths refined along face axes, sheared
  collider transforms baked at spawn, contacts deeper than the detection gap capped (corpus ejections
  2 -> 0). Round 3: plan-time masses measured (the light-body plan rule now moves objects in 24 of 2040
  plans); the spoon flip and the 1 g packet through the desk are the pinch class itself (spin of a thin
  light body within one step), left to the plan rule; the collider-census outliers were census artefacts.
- OVRTX vs Kit image parity; reflective materials render dark in the V-BG office and hospital rooms.
- Contact residuals: detection gap of 0, 2 or 10 mm by source asset; round clutter drifting 5-10 cm
  on the table; planned objects are not tested against the robot's reset occupancy.
- Robot interaction (scripted experts on the saved twin plans, below): convex-convex contact depth spikes
  under a robot finger (the crank YAM ejects the mug, 11.6 kN in one control step, every run). The teaspoon
  that slipped out of the DROID and G1D pinch was the solver's soft friction and point pad contacts, not the
  collider (fixed, section "Grasp slip" below; the crank YAM water bottle is now held too, the crank cubes are open).
- Maintainer decisions (2026-11-14, evening):
  - Robot clearance at plan time checks the 5 cm (PhysX) reset drop so one plan holds on both engines.
  - Joint velocity limits: **before drawers are unparked**, add a general per-tick speed clamp on
    Newton (the drawer cabinet authors 0.1 m/s on all five drawers; PhysX enforces it). Acceptance: a
    2 rad/s cap reads 2.000 on Newton under 0.01 and 0.1 N m. **Done 2026-11-15** (`newton-velocity-limits`,
    2.000 / 2.000); the verifier now reports enforcement instead of `partial`.
  - Glass: OVRTX renders the shipped glass like Kit; the wrappers' opaque override is undone at spawn on
    both engines (`realm.sim.materials`, branch `glass-build-time`); put_green_block_into_bowl names them
    "water glass" / "wine bottle" (was "white cup" / "white bottle"; plans changed, no VERSION bump).
  - Rolling produce: measured rest poses (`tooling/placement/rest_poses.py` ->
    `realm/config/objects/rest_poses.yaml`, 352 assets) and the planner rule `realm/environments/rest_poses.py`
    (merged from `rest-orientations`, `988ee96`): an object whose planned orientation does not roll onto a stable
    rest of its collider hull within 6 mm is turned onto the nearest rest its own geometry holds (a rest catching
    a wide basin; yaw kept, no draw); objects in open containers are left to the walls. Predicate vs the 6e63436
    rows: 428 of 438 movers called unstable (missed: the VB-MOBJ bottle slab; thresholds fitted on these rows).
    357 of 1,953 matrix plans change (255 pick_water_bottle: the twin orange). Newton slice (DROID + G1D seed 0,
    4 tasks x Default / V-SC / VSB-NOBJ / VB-MOBJ, 32/32 pass): turned objects median 47.5 -> 2.3 mm from plan,
    > 2 cm 15 -> 0; unturned objects unchanged. PhysX + Kit DROID slice: turned > 2 cm 7 -> 0. Not on GPU: seeds
    1234 / 2026, YAM profiles, PhysX G1D; the native bimanual planner is not covered.
  - Kit crash reporter: no change; only PhysX + Kit and Newton + OVRTX are supported pairs.
- Grippers (PR #1) are merged with this work and **parked on Newton** (maintainer, 2026-11-14): both env
  constructors refuse a gripper robot on Newton. Their fisheye wrist cameras go through `camera_models`
  (native size, uncropped) and are left out of the plan-time view rules, which project pinhole cameras
  only. Their 8 Newton substeps were tuned with one collision pass per 120 Hz tick; rerun that A/B under
  the 240 Hz refresh before unparking.

## Asset compatibility policy (maintainer, 2026-11-13)

Keep shipped source assets unchanged. Do not add object-name or scene-specific physics patches,
hand-adjust mass/inertia/colliders, or tune a scene until a particular object passes. General engine
fixes require reproducible evidence and regressions. Use the same declared drop/hold/push protocol
for assets; record which tested contexts pass or fail. The current runtime corpus is 317 measured
catalogue/registry entries, not the entire 2677-package shipped-category inventory; untested
packages remain unqualified. A pass is bounded by its test conditions,
not proof of compatibility with every possible contact.

Separate failures of an asset/contact pair from invalid tests such as exhausted engine buffers.
A mixed wave's crash alone does not identify which member is incompatible. Isolated passes do
not erase that mixed failure. Gate evidence now records protocol, physics version and a test-settings
fingerprint; cached results are reused only for isolated tests, since dropping cached members from
mixed waves changes their neighbours. No gate has been wired into benchmark sampling yet; doing
so changes the plan distribution and needs the normal review/version procedure.

## Active integrity investigation (2026-11-13)

PhysX + Kit is frozen at `physx-kit-frozen-20261113`; Newton work merges into `main`.
The current priority is collider/contact integrity, not perturbation-matrix coverage.
Sections below retain the investigation chronology; the latest canonical qualification is the
2.5.7 section above the broader-acceptance list.
Evidence root: `tmp/newton_integrity_20261113/`.

### Convex interior seeds — 2.5.8 candidate

**CPU-confirmed general defect, GPU scene acceptance pending.** A tetrahedron with vertices
`(0,0,0), (2,0,0), (0,2,0), (0,0,2)` has exterior AABB centre `(1,1,1)`.
A convex cube of half-size 0.05 centred at `(0.475321,0.504625,1.388600)` is separated by
126.178 mm along the tetrahedron's slanted face. The SDK's actual Newton collision pipeline
nevertheless produces four penetrating contacts, with a false sideways depth of 525.321 mm.
The generalized seed fix produces correct positive separation. The CPU pipeline also exports
separated GJK witnesses, so tests use signed world-space surface separation, not contact count.

- Every convex partner now uses its scaled vertex mean, which lies inside its convex hull.
  The earlier local box-face seed, native primitive centres and triangle-relative policy are
  preserved. Both Newton launchers install the generalized factory before collision construction.
  No source asset, geometry, mass, friction, margin, impedance, object sampling or RNG changes.
- Production factory versus exact tetrahedron/box SAT, fixed seed 42: 30,000 positions, 29,996
  outside a 0.1 mm boundary tolerance. Both SDK centre modes yield **812 false positives** and
  **110 shallow penetrations over four times SAT**; both corrected modes yield **zero** of either.
- Native CPU container: **16 tests PASS**, covering actual broad/narrow phase and manifolds,
  overlap/separation, reversed pair order, common rotation/translation, nonuniform scale,
  cached/uncached centres and unchanged triangle policy. Reproducer:
  `/opt/isaaclab-venv/bin/python -m pytest -q tests/test_newton_contact_seeds.py` inside the SIF.
  Full host `make check`: **72 groups PASS**, `host_checks.log` in the same evidence directory.
- A separate native MuJoCo primitive-box sweep at mass ratios 1–2000 and three offsets stays
  finite, below 0.875 m/s, with 5–7.1 mm maximum light-body penetration at ratio 2000. Thus mass
  ratio alone does not reproduce the 13.14 m/s compound-collider sponge failure; the exact contact
  geometry still needs comparison. This simplified reference does not certify the real assets.
- Evidence: `tmp/newton_integrity_20261113/mass_ratio_reference/`: `convex_seeds_production.json`,
  `convex_seed_production_probe.py`, `pipeline_original.log`, `pipeline_interior.log`,
  `contact_seeds_tests.log/.xml`, primitive `result.json` and their scripts/logs.
- **Partial GPU acceptance:** cup regression PASS on L40S `283079`, eight environments,
  72 tracked objects, no failures, peak 1.141 m/s. The subsequent sponge replay mistakenly used
  the isolated one-asset list; its four-asset guard stopped the sequence before G1D/YAM ran.
  Isolated sponge PASS is preserved as `sponge_isolated_283079.json/.log` and does not qualify the
  mixed push. Allocation `283079` timed out after four hours.
- **VERIFY-IN-CONTAINER:** mixed sponge and shared acceptance are still owed. The four-asset list
  is corrected; replacement persistent L40S `284249` was requested. Sequential resume runner:
  `srun --jobid=284249 --overlap --ntasks=1 --cpus-per-task=8 bash tmp/interactive_debug/newton_seed_remaining.sh`.
  It verifies matching runtime hashes before reusing the completed cup evidence, checks the exact
  four-asset input, and writes new evidence under `convex_2_5_8_remaining/`.
  Check `tmp/interactive_debug/newton_seed_waiter.log` before starting it manually; a local waiter
  can already own that sequential replay and must not be duplicated.
  It records source hashes and runs the mixed sponge replay and supported shared embodiments.
  The accepted 2.5.7 corpus remains historical evidence; do not reuse its gate
  entries under VERSION 2.5.8 or claim the sponge is resolved from these CPU tests.

### Earlier fixes and qualification

- Current-source `pick_spoon:V-SC`, seed 1234, 8 envs reproduces the plastic cup ejection:
  **84.724 m/s** (job `282566`); replaying the exact fourth environment alone gives
  **84.726 m/s** (`282592`). Thus heterogeneous-world padding is not required for this failure.
- Eager solver-substep tracing (`282606`) identifies a false 128.6 mm sideways penetration
  between the tabletop and a convex cup piece while actual vertical penetration is about 3.6 mm.
  One 1/480 s solve changes cup velocity from 1.02 m/s downward to ~82 m/s sideways/upward.
  Normals/witnesses and native body states are recorded in `cup_eager_trace.log`.
- **Fixed in `2f57ca7`, VERSION 2.5.5:** box/convex MPR seeds now select an interior box
  point below the nearest face, locally aligned with the convex partner. Its vertex mean is
  guaranteed inside the hull. The override handles both pair orders and preserves all other
  pairs. It is installed only on Newton before collision pipeline construction. Geometry,
  margins, mass, friction, object choices, poses, RNG and solver tuning are unchanged; plan VERSION advances. A vertex-mean-only
  prototype still launched at 77 m/s and was rejected.
- GPU regression jobs `282627`–`282639`: 13 cases × 8 environments PASS, including every
  Default non-drawer twin, three spoon-clutter seeds and two bottle-OOD seeds. Peaks 0–1.217 m/s,
  no observed nonfinite state or ejections. Scope is reset/settle/hold physics, not expert success.
  Evidence: `box_seeds/`. G1D and crank YAM fruit-on-plate jobs `282650`–`282651` also pass
  eight environments each. Native CPU Warp seed tests `282640`: 2 PASS. Host `make check`:
  71 groups PASS (`host_checks_final.log`).
- The old catalogue probe used a fixed grid for a larger archived desk; its first isolated slot
  was outside the current support. Corrected placements fit whole footprints on the actual
  rectangular, rotated or round support. Objects that roll off then under the table are no
  longer labelled penetration. Gate caches now require the diagnostic protocol and physics
  version as well as geometry identity.
- Corrected 317-entry catalogue/registry gate, source `04073a9`, jobs `282641`–`282648`:
  317 PASS. **Preliminary:** that protocol measured peak motion during the push phase only.
  The stronger continuous monitor, source `9158bcf`, jobs `282654`, `282656`–`282662`, flags
  three coupled push cases: wine flute 4.41 m/s / 0.35 m rise, sponge 7.68 m/s transient, coffee
  cup 12.9 mm below the support plane near its edge. No NaN. All three pass alone (`282663`–
  `282665`). Do not raise tolerances or tune the solver to hide these unresolved results.
  Follow-up `1baef4e` synchronizes Warp/Torch observations, tags warmup/hold/push peaks and uses
  collider AABB centres rather than rigid-body origins for the support classification. Targeted
  synchronized replays (`282784`–`282786`) confirm wine-flute 4.38 m/s and sponge 12.73 m/s
  launches during pushes. Coffee-cup replay passes; its old edge-penetration flag is unconfirmed.
  Solver-substep contact and energy traces are running for both confirmed launches.
- Exact historical plate-in-pan plan replayed with current runtime, single environment:
  original box seeds 3.055 m/s (`282652`), fixed seeds 3.053 m/s (`282653`), rather than the old
  96.9 m/s. Making the pan static gives 1.022 m/s (`282670`). The pan is normally dynamic;
  transfer of its energy may explain the moderate bounce. This does not establish that the
  historical 97 m/s failure is fixed. Eight-environment replay (`282787`) reaches 5.16 m/s with the current box fix;
  this remains open for contact/energy tracing, and does not reproduce the historical 97 m/s.
- Bare probes must match production contacts (`solref=0.004`, 480 Hz solver substeps).
  Leaving MuJoCo's 0.02 s default creates cutting-board failures absent with production tuning.
  Raw triangle-mesh supports still differ from native MuJoCo contacts in isolated tests;
  production's collider ladder uses convex supports, so this has not yet been assigned as the
  cause of an in-scene defect. Do not "fix" valid mass tensors to compensate for contact errors.

### Free-body integration correction (2.5.6, `809c88d`)

A contact-free body with the sponge's mass/inertia and ~200 rad/s initial spin gains 3544×
energy in 102 steps at 480 Hz in installed MuJoCo-Warp implicitfast. Native MuJoCo 3.12 stays
stable; increasing the step rate to 960 or 1920 Hz merely postpones the Warp runaway. RK4
also stays stable, but switching all robot integration to RK4 was not adopted.

Native MuJoCo 3.12 `engine_forward.c:1743` performs a local unsymmetric 6×6 solve for standalone
free bodies, including gyroscopic velocity derivatives. Installed MuJoCo-Warp
`_src/forward.py:579-620` omits that block. `realm/sim/newton_free_body.py` restores it only for
awake standalone six-DOF trees; articulated accelerations and other integrators retain their
existing path. It includes COM and principal-inertia rotations, leaves geometry/mass/friction
unchanged, and is installed only by Newton launchers before CUDA graph capture.

- Bare spin A/B evidence: `synced_gate/free_spin*.log`, jobs `282796`, `282799`, `282803`.
  Corrected energies agree with native at 480/960/1920 Hz without runaway.
- Production GPU/native test `282808`, `free_body_809c88d/native_compare.json`: two cases × four
  worlds × 480 steps, centred/offset COM and rotated inertia with an articulated neighbour,
  PASS; maximum relative velocity errors 0.000119 and 0.0000283.
- Coupled wine-flute group now PASS (`282805`). Sponge remains a **confirmed open stress case**:
  corrected gyroscopic integration prevents the later free-spin divergence, but the 3.6845 kg
  can landing on the 0.001899 kg sponge drives it about 45 mm into the tabletop contact before
  ejecting it. Eager contact/energy trace `282807`, `synced_gate/gyrotrace_sponge.log`.
- Hard-contact experiments (`282813`, `282814`) are diagnostic only. Constant impedance 0.999
  passes one sponge-group replay; 0.9999 crashes the coupled wave. No hardening, mass changes
  or increased substeps have been adopted as a fix. Generic convex-centre prototypes also
  failed to fix the sponge and remain ignored diagnostic scripts.
- Native CPU scene reference cannot run through current Isaac bindings: Newton CPU solver's
  `get_max_contact_count()` raises NotImplementedError (`282806`); this is not a physical verdict.
- Full continuous catalogue recheck on source `809c88d`: jobs `282809`–`282812`, `282816`–`282819`,
  `free_body_809c88d/chunk_*.json`; first 160 entries PASS at this checkpoint, remaining jobs
  in flight. Cup regression `282820`, exact historical eight-env plate replay `282821`, shared
  G1D/YAM probes `282822`–`282823` also in flight. Require complete JSON/printed verdicts.
- Gate protocol v5 keeps a coupled-wave crash as a failed verdict even when every isolated
  rerun passes. Earlier `bad=0` totals with `crashed_waves>0` must not be treated as acceptance.
  Focused host checks after this fix: 47 PASS, 3 optional skips; full host rerun in
  `host_checks_free_body.log` is in progress.

### Consistent asset qualification and buffer fix (2.5.7)

Maintainer explicitly rejects manual asset edits and per-object/per-scene physics exceptions.
The final canonical run uses source `bfc077b`, unchanged source asset files and the standard REALM
collider policy: 18 cm maximum dimension, 2 cm collider-bottom drop, 30 hold / 45 push control
steps, 0.8 m/s mixed pushes, seed 0, four assets per wave on the current measured green-block
support. This qualifies the recorded context, not arbitrary contacts or all shipped packages.

- **316 / 317 PASS**, 216 movable SimReady packages + 101 registry assets, 80 mixed waves,
  jobs `282984`–`282991`. No NaNs, crashes, capacity exhaustion or final support penetration.
  One failure: `cleaning_sponge_f01`, 13.14 m/s / 3.15 m rise when the heavy spray can lands on it.
  It passes alone (`282978`); keep the mixed-contact limitation, without changing its mass or USD.
- The previous four-asset crash (book, brush, sponge-e, light bulb) came with 1315 contacts and
  2406 constraint rows, exceeding the old 800/1200 budget. All four pass at adequate capacities
  (`282976`, then new defaults `282977`, guarded probe `282982`). Global Newton defaults are now
  **2048 contacts / 4096 rows per world**, shared by both engines, without changing contact tuning.
- The probe checks engine overflow even during reset. Intentionally small buffers (`282983`)
  produce ProbeCapacityError and four **inconclusive** asset verdicts; isolated retries cannot
  turn that invalid engine configuration into a compatibility pass. Inconclusive results are
  never cached. A missing blacklist entry is not proof of compatibility; qualification requires pass.
- Canonical evidence: `tmp/newton_integrity_20261113/qualification_bfc077b/`:
  `compatibility.json`, `compatibility.csv`, `source.json`, eight chunk JSON/log/verdict files.
  Each entry includes geometry hash, companions, causes and evidence path. Protocol/settings
  fingerprints prevent mixing easier or differently tuned runs. Reports reject duplicate assets
  and partial corpora. Generated data stays out of Git; no benchmark sampling filter was changed.

```sh
uv run python -m tooling.physics.compatibility_report \
  --chunks tmp/newton_integrity_20261113/qualification_bfc077b --expected-assets 317
```

- Current-source Default task regressions (`283043`–`283050`): all eight non-drawer twins × eight
  environments PASS, peaks ≤ 1.172 m/s. Spoon clutter ×16 also PASS (`282979`, 1.201 m/s),
  G1D/crank YAM ×8 shared-engine checks PASS (`282980`–`282981`). These are held-control physics
  checks, not expert or trained-policy success.
- Native-reference integration extended to joint damping (`283038`): three cases × four worlds
  ×480 steps PASS; peak relative velocity errors 0.000119, 0.0000283, 0.0000784. Runtime source
  `bfc077b`; copied test SHA recorded in `native_test_source.json` (test committed `cd16b2a`).
- Historical plate energy trace (`283041`): ~3.07 m/s at impact of a 0.0448 kg plate and 1.0477 kg
  moving pan. Total tracked prop energy remains below its pre-impact value, although the impact
  recovers ~0.18 J from the prior penetration. This is consistent with energy transfer/compliant
  contact but does not certify the contact geometry or reproduce/fix the historical 97 m/s event.
  Keep this archived plan unqualified under the conservative 1.5 m/s gate; no bespoke fix was made.
- Host `make check`: 71 groups PASS (`host_checks_capacity.log`); newer qualification/report
  changes: 16 PASS, 2 optional skips and full Ruff PASS. Native USD cache tests: 3 PASS.
  The new report tests are registered. Cache hashes now also include composed physics properties,
  scale/transforms and material bindings, so a mass/inertia update cannot reuse a mesh-only pass.
  Canonical artifacts retain their original `bfc077b` hash format; those old keys are intentionally
  invalidated by the stronger cache, without changing the completed physical measurements.

## Contact residuals (2026-11-14, branch `newton-contact-residuals`)

Evidence: `tmp/contact_residuals/` of the worktree that ran it (ignored; scripts, traces, tables). Matrix
mined: `tmp/newton_matrix_6e63436`, 1,920 result files, 8,998 movable-object rows.

- **Contact detection gap: one value for every shape (`6b44a5f`).** The assembled models carried 0 mm
  (SimReady packages: their Newton variant authors `newton:contactGap = 0`; the DROID desk, room
  furniture, every swapped prop), 2 mm times the object scale (twin assets with an authored PhysX contact
  offset), 10 mm (Isaac Lab's `NewtonShapeCfg.gap`, everything unauthored) and 10 / 20 mm (robot). Every
  shape margin is 0 and MuJoCo-Warp activates a contact only below the summed margins, so the gap adds no
  force and no rest offset; it decides how early a pair is reported. A SimReady prop on the SimReady desk
  was found only once it overlapped. `presets.NEWTON_CONTACT_GAP = 0.002` is written on every shape after
  `sim.reset()` on both engines (`REALM_NEWTON_CONTACT_GAP=authored` restores the per-asset values).
  Physics-only DROID traces, 22 cells (8 twins x Default / V-SC / VSB-NOBJ, seed 0), 144 objects, authored
  -> uniform: landing overshoot median 0.82 -> 0.82 mm, 90th percentile 2.51 -> 0.91 mm; rest height of
  the 124 objects that stay put differs by 0.000 mm median, 0.10 mm at the 95th percentile; objects still
  moving when the settle ends 19 -> 13; moved more than 2 cm 9 -> 9; no NaN. PhysX on the same plans: 6
  moved more than 2 cm, 29 still moving. **VERIFY-IN-CONTAINER:** the rendered matrix slice on the
  shared engine (G1D / YAM) with this source; grasp / expert behaviour with the robot's gap at 2 mm instead
  of 10-20 mm.
- **Round clutter rolling: not a Newton defect, no fix.** 438 of 8,998 objects end more than 2 cm from
  their planned centre, in 15 of 104 assets: 13 ovoid produce on a single convex hull (garlic, apple d01 /
  b01, pear, avocado, two potatoes, onion, kiwi, tomato, egg, the twin lemon and orange) and two that tip
  over (a chocolate bar planned on edge, the rescaled bottle); cans, glasses, cups and
  every primitive stay within 0.1 mm, so there is no table tilt and no manifold bias. They turn 110-170
  deg while they travel: the planned pose (the catalogue's upright box) is not a rest pose of the hull
  and the body rolls to one. PhysX with the shipped SDF colliders does the same on the same plans (garlic
  92 vs 105 mm, apple d01 80-133 vs 82-96 mm, avocado 89 vs 74 mm) and is still moving at the end of the
  hold more often (11 vs 2 objects drifting more than 2 mm). Contacts are `condim` 3 on both engines'
  MuJoCo rows: the `newton:rollingFriction 1e-4` / `torsionalFriction 0.005` the SimReady Newton variant
  authors reach `geom_friction` but create no constraint row. `condim` 6 with those coefficients did not
  stop a top-heavy apple (5 cells; 8 -> 6 objects past 2 cm, within run-to-run scatter) and doubles the
  rows per contact; not enabled. Open, plan level, both engines: a measured rest orientation per asset
  (as `top_profiles.yaml` measures basins) so that ovoids are planned where they stay.
- **Plan overlap after a swap (`3298b59`).** `keep_on_support` lets a swapped object keep the box
  crossings of the object it replaced; a crossing of boxes only (a knife across the box of a round bowl)
  became 2.9 mm of solid overlap for a rectangular tray. `build_plan` now runs `separate_solids` on the
  perturbed layout too. 5,360 host plans (8 twins x 17 settings x 40 seeds): 8 overlapping pairs -> 0,
  exactly those 8 plans change; of the 1,953 ready matrix plans 8 change (put_green_block_into_bowl SB-VRB
  seeds 1234 and 2026 on four profiles; the knife moves 8 cm). The matrix showed no runtime effect of the
  overlap (the knife's collider is thinner than its box).
- **Objects planned inside the robot (`94ca038`).** No rule tested a planned object against the robot at
  its reset posture; on a transferred twin the scene is DROID's and the robot is not. `clear_robot` moves
  an object that holds an occupied cube of a measured link (`realm/robots/occupancy`) within the heights
  it passes at reset (planned rest up to `SPAWN_DROP_M` above) to the nearest free spot. 50 of the 1,953
  matrix plans change: YAM_bimanual push_switch V-SC seeds 0 and 1234 (the 13.6 mm finger contact of the
  matrix), and all 48 YAM put_green_block_into_bowl plans, whose water glass stands 3.7 cm under the right
  finger: inside it after PhysX's 5 cm drop, clear after Newton's 2 cm. No DROID plan changes.
  **VERIFY-IN-CONTAINER:** rerun of those cells.
- **Other outliers the gates do not hold** (final matrix): no object rests more than 1 mm above its plan;
  484 rest 4-8 mm below it, all riders in a container (half apple on its plate, bottle in its pan and
  whatever VSB-NOBJ puts there: the plan's 2 mm clearance plus a collider floor 2 mm under the render
  mesh); 66 end lying down or tilted (chocolate bar c01 10 of 10, a slab planned on edge; rescaled bottle
  9 of 224; garlic, kiwi, half apple); peak speed exceeds 1.15 x the drop speed on 16 rows (rescaled
  bottle, chocolate c01, one bean can; max 0.95 m/s).

## Robot interaction (2026-11-15, branch `newton-interaction`)

The matrix above holds the arm still. Here the robots move, touch, grasp, lift, place, push and press: the
scripted experts (DROID `realm.expert.droid` in `ee_absolute`, G1D `realm.expert.expert`, YAM profiles
`realm.expert.yam`) drive the saved `6e63436` twin plans (the current plan only where the planner no longer
reproduces the saved one: glassware nouns, shared-plan metadata, the YAM water glass moved off the finger), seed 0,
Newton + OVRTX. Final numbers below are on `ad7020e` plus this branch (`0e16276`; the shared-engine depth fix
on `9b2313e`); a first pass on `45e57c4` (Default, VB-POSE, part of B-HOBJ / VB-MOBJ) is kept in the evidence. `tooling.physics.interaction_cell` records per control step the
drive targets and joint / EE state, every object's pose, and from an in-graph reduction over every solver
integration (`tooling.physics.interaction_monitor`) each body's largest contact force, deepest contact (shapes,
normal, point) against robot bodies and against everything else, and its peak speed; the production
`NewtonMonitor` runs alongside. `tooling.physics.interaction_report` turns the trace into the checks.
The experts are test drivers: a task failure of the script is reported as such, not as physics.
Evidence: `tmp/interaction/` of the worktree (README there); allocation 295191.

Default, seed 0, all five profiles (`final_ad7020e/default`, 37 of 39 cells; crank stack_cubes / push_switch not
reached before the allocation ended; they ran on `45e57c4`):

| Robot | Task success (scorer) | Settled tracking, free of contact | Grasp hold | Contact | Monitor / ejections |
|---|---|---|---|---|---|
| DROID | 7 / 8 | EE p95 1.1-2.8 mm (banana 6.4 mm, pads standing on the box rim), joint p95 <= 0.6 deg | slip <= 1.6 mm except the teaspoon; 0 drops; Robotiq mirror (finger_joint vs right_outer_knuckle) <= 0.018 rad | <= 2.0 mm (depth cap), <= 64 N | teaspoon 1.65 m/s once (falls after a slip); nothing else |
| G1D | 4 / 7 | joint p95 0.13-0.34 deg (rotate_marker 3.7 deg: two 4-5-step wrist transients) | teaspoon dropped; banana 44 mm slip, still placed | <= 2.4 mm, <= 22 N | none |
| YAM | 7 / 8 | joint median 0.01-1.6 deg, p95 <= 2.5 deg on 2-25 settled samples per cell | slip 6-9 mm on 4 cells, 0 drops | <= 2.2 mm except the rocker 13.6 mm (no depth cap on the shared engine, see below) | none |
| YAM_bimanual | 8 / 8 | joint p95 1.1-1.4 deg | slip 6-19 mm on 3 cells (spoon, banana, mug), 0 drops | <= 1.6 mm except mug 3.8 mm and the rocker 10.8 mm | none |
| YAM_crank_bimanual | 4 / 6 | joint p95 <= 2.2 deg | water bottle dropped from 16 cm (38 mm slip, 26 deg turn); slip 5-11 mm on 3 more | mug 26.5 mm / 12.3 kN before the fix below; banana 1.09 kN for one step | mug 4.75 m/s before the fix; the dropped bottle 1.78 m/s |

No nonfinite state, no object off its support, no object below its support, no collision-driven ejection of an
object the robot was not holding in any cell. While gripping, jaws mirror within 0.0007 (Dex1) and 0.004 (YAM; 0.014 in the failed crank green-block cell).
The YAM settled samples are few because the YAM script rarely holds a command for 10 steps; their errors sit in the
first settled steps after a fast move. VB-POSE on `45e57c4` (`B_vbpose_5863efd`, 38 cells): DROID 5 / 8, G1D 4 / 7,
YAM 3 / 8, YAM_bimanual 6 / 7; the failures are reach / IK / placement of the script (DROID water bottle at x = 1.04 m
stops 28 cm short) and the in-hand turns below (YAM cubes 24-41 deg, banana dropped); no nonfinite state or
off-support object.

Driver failures (not physics): DROID put_banana_into_box (the open pads land on the box rim beside the banana,
64 N, nothing moves), G1D pick_water_bottle (no grasp IK solution), G1D stack_cubes (no PLACE_ONTO), single and
crank YAM push_switch (the YAM script measures the rocker 0.0 cm tall and presses at its pivot; YAM_bimanual
toggles it), crank put_green_block_into_bowl (descent stopped 1.5 cm short). The scorer's stages latch: a teaspoon
lifted and then dropped still scores LIFT_LARGE.

- **Convex-convex contact depth under a finger: the shared engine ran without the depth fixes (fixed, `9b2313e`).**
  YAM_crank_bimanual rotate_mug, every run (5 of 5, step 70): while the wrist turns with the fingers on the mug wall,
  the deepest finger / mug-hull contact goes from 0.15-0.32 mm along the pinch axis (normal +-y) to 20-30 mm with a
  vertical or 45 deg normal (`right_finger_col_5` / `left_finger_col_6` against the mug's `convex_8` / `convex_30`)
  in one control step; the contact pushes 11.6-12.3 kN, drives the mug 2.7 mm into the table and throws it at
  1.7-4.75 m/s (NewtonMonitor flags it). YAM_bimanual (197 N, 8.35 mm) and single YAM (135 N, 6.3 mm) show the same
  normal flip at smaller size. The depth is read along MPR's seed ray, the defect `realm/sim/newton_convex_depth.py`
  and `newton_depth_cap.py` (`ad7020e`) fix, but only `realm/sim/launcher.py` (DROID) installed them;
  `realm/sim/bimanual/launcher.py` (G1, G1D, YAM) did not. It now installs both. Same cell, same plan
  (`shared_depth/cells`): crank mug 12.3 kN / 26.5 mm / 4.75 m/s -> 1.07 kN / 1.5 mm / 0.81 m/s with the normal kept
  on the pinch axis, no monitor flag; YAM_bimanual 197 N -> 100 N; crank banana 1.1 kN for one step at 2.0 mm
  (fast carry, no slip) before and after; single YAM rotate_mug 133 N / 2.0 mm, banana cells 40-78 N, no monitor flag.
  Twin-matrix slices on `9b2313e` (`twin_matrix`, Default, seed 0, saved `6e63436` plans): crank YAM 8 PASS, G1D 7
  PASS (+1 refused each), the same verdicts and near-spawn peaks (<= 0.67 m/s) as the matrix
  (`tmp/interaction/shared_depth/`). The shared-engine catalogue corpus was not rerun with the two fixes.
- **Teaspoon pinch. Retracted 2026-11-15: the cause is the solver's soft friction and point pad contacts, not
  the collider; see "Grasp slip" below. Both engines run a single convex hull of the same spoon mesh (PhysX's
  `thin_hull` rung is a hull too), and the turn is not about the pinch axis on DROID.** DROID pick_spoon on Newton: 4 of 8 runs lose the spoon in
  the air with the gripper closed and 7 of 8 turn it 40-93 deg in the hand (the eighth 23 deg), about the axis
  through both pads; in
  the traced drop the pads first stop at closure 0.64 (18 N), then close on to 0.765 and the pad force falls to
  0.15-0.3 N (the 17 N m/rad drive has little error left near its 0.785 stop). G1D: 4 of 4 runs drop it the same way
  (60-72 deg about the pinch axis); the banana leaves the G1D hand the same way (105 deg within 24 steps, then
  slides out). The same scene on PhysX + Kit (`physx_spoon/`, 3 runs) holds it: closure 0.617, 25 N per
  pad, lifted 12 cm to the end. The engines run different colliders: Newton the registry wrapper's single convex
  hull of the whole spoon ("hull 1"), PhysX the shipped package (`thin_hull` rung). A hull of a curved spoon gives
  the pads slanted faces to squeeze it out along. Finger `condim` 4 (torsional friction) was tried and dropped:
  G1D 1 of 3 runs turned 14 deg instead of 60-72 but still dropped, 2 of 3 failed earlier on carry IK; on DROID the
  authoring reached no collider (the Robotiq colliders are instance proxies), so that arm of the A/B is void.
  This is evidence for the open item "decide whether Newton should also run the shipped packages".
- **Light rocker under a finger.** On `45e57c4` DROID read 4.8 mm at 0.5 N and the shared engine 8.8-13.6 mm at
  <= 1.5 N of finger-rocker depth while the hand pushed the base plate at 57-154 N; with the depth fixes DROID reads
  2.0 mm (the cap). The shared-engine push_switch cells were not rerun with `9b2313e`.

### Task-object joint limits held at the contact solref (`6f667b4`, `8e54830`)

Newton 1.6.1 maps every joint's force-space limit gains (`joint_limit_ke` 1e4, `kd` 10 by default) to a MuJoCo
`(timeconst, dampratio)` scaled by the joint's `dof_invweight0` (`kernels.py update_jnt_solref_from_invweight0_kernel`).
For a light joint the time constant falls far below MuJoCo's refsafe floor of two solver steps: the DROID rocker
gets `(2.5e-5 s, 4.49)` (invweight 1.6e5). MuJoCo raises the time constant to the floor (4.2 ms at 480 Hz) and keeps
the inflated dampratio, so the stop holds about 0.37 N m/rad instead of 1e4. Robot arm joints map to time constants
of 0.04-8.6 s and are unaffected; the Robotiq finger joints are clamped the same way (not changed here).

`realm.sim.articulation.newton_limit_solref` authors `mjc:solreflimit = (0.004, 1)` and `mjc:solimplimit =
(0.95, 0.99, 0.001, 0.5, 2)` (the values every contact runs at) on each limited revolute / prismatic joint of a
spawned task object, Newton only, both engines (DROID: `newton_limit_spawner` on articulated objects; shared
engine: `object_spawn_cfg`). Newton forwards an authored value raw on every model update, so B-HOBJ writes and
resets keep it (read back after a second reset). `REALM_NEWTON_LIMIT_SOLREF=off` restores Newton's mapping. No
asset file, joint range, damping or object name is involved.

DROID push_switch twin, saved plan, `tmp/interaction/ab_condim/limit_switch.json` (before, `299ab10`) against
`ab_limit/limit_switch*.json` (after, on `45e57c4`; repeated on `ad7020e` + this branch with the same numbers, `final_ad7020e/limit_switch.json`):

| Rocker (range +-0.25 rad) | Before | After | After, B-HOBJ plan |
|---|---|---|---|
| Constant joint torque 0.01 / 0.1 / 1 N m: final angle past the stop, rad | 0.027 / 0.255 / 2.78 | 0.0006 / 0.0028 / 0.028 | 0.0005 / 0.0018 / 0.018 |
| Stop stiffness, N m/rad | 0.37-0.39 | 35.7 | 56.7 |
| Scripted press, peak past the stop | 0.017 | 0.003 | 0.003 |
| Fingertips held 1 / 2 / 4 cm into the rocker, past the stop | 0.097 / 0.092 / 0.101 | 0.0016 / 0.0027 / 0.0028 | 0.0024 / 0.0017 / 0.0027 |

A stiffer mass-scaled stop is not available at this step (refsafe); a 1 N m torque started from the far stop still
reaches the stop at several hundred rad/s on this 6e-6 kg m2 rocker and overshoots 0.73 rad transiently before it
settles 0.028 rad past it (before: it ended 2.78 rad past). The push_switch expert cells pass on DROID and
YAM_bimanual (Default and B-HOBJ) with the fix; single YAM and crank YAM fail the press with or without it (the
expert's stroke, above). Regression slice on the pre-rebase fix (`81c4710` on `45e57c4`) (`twin_matrix`, 8 twins x Default / V-SC / VSB-NOBJ, DROID
seed 0, the saved `6e63436` plans byte for byte): 23 PASS, 1 refused (push_switch VSB-NOBJ, declared), the same
verdicts as the matrix, no near-spawn peak above it (max 0.72 m/s), `tmp/interaction/regression_81c4710/`.
Host: `test_newton_joint_limits` (container, pxr) 2 PASS; `uv run make check` 80 groups PASS.

## Grasp slip (2026-11-15, branch `newton-grasp-slip`)

Evidence: `tmp/grasp_slip/` in the `newton-grasp-slip` worktree (README there). Source `472a0f0` (before) and
`e25d8bf` (fix); allocation 295252, physics-only cells (`--no-record`). A tracer (`grasp_trace.py`) records per
control step every MuJoCo-Warp contact on the held object (partner geom, point, normal, depth, normal / friction
forces) on top of `interaction_cell`.

**Mechanism.** MuJoCo's friction rows are soft constraints: under a steady load inside the friction cone the
held body does not stick, it creeps at a rate proportional to the load over its inertia and to the friction
rows' regulariser, which `impratio` divides. The teaspoon is 2.4 g on Newton (registry wrapper, density 1000;
PhysX spawns the shipped package's authored 191 g), so its load-to-inertia ratio is large. Two loads drove it:

- DROID: the pads close with their lower edges on the spoon hull's sloped flank (the expert puts the fingertips
  at the centre height): the left pad touches at one point with a normal 17-24 deg above horizontal, the right
  pad along a line. The squeeze is then a couple about the spoon's long axis, and at 0.25-0.45 of the cone the
  spoon rolls about that axis (|axis . pinch| 0.02-0.06, not the pinch axis) by 13 deg while still on the
  table, the flank turns steeper, and the pads end on the 6 mm thickness instead of the 25 mm width: closure
  0.765 at the drive's stop, 0.2-0.4 N per pad, dropped (`trace/droid_base_r1`, 2 of 2 lost).
- G1D: each Dex1 finger touches the spoon at one point, so the pair is a hinge about the pinch axis that only
  the soft friction elsewhere resists: the spoon rolls 95 deg on the table, then swings 57 deg about the pinch
  axis during the lift (`trace/g1d_base_r1`).

Same state, same hold, only `opt.impratio_invsqrt` written between windows (`same_state.py`): the spoon held in
the air turned 27.8 / 1.74 / 0.22 deg/s at impratio 10 / 100 / 1000 and 10.2 deg/s again back at 10 (191 g
spoon); 36.3 / 0.70 / 0.12 / 8.3 deg/s at 19 g. Mass alone (19 g, 191 g) still turned 38-44 deg. impratio 1000
alone held the DROID spoon 6 of 6 (turn <= 5.9 deg) but not G1D's point-contact hinge (swung 47 deg, dropped).

**Fix (`e25d8bf`).** (1) `presets.NEWTON_IMPRATIO = 1000` on both engines (was 10). (2)
`realm/sim/newton_pad_friction.py`: the robot's two finger links (DROID `finger_links`, the shared engine's
first two `hand_links` per side) get MuJoCo condim 6 with torsional and rolling coefficients of 5 mm (a pad's
contact patch; MuJoCo's default torsional value, unmeasured like the swappable grippers' `pad_torsion`), applied
to the Newton model before `SolverMuJoCo` converts it (MuJoCo-Warp sizes its rows from the largest condim at
`put_model`; the Robotiq colliders are instance proxies, which is why authoring `mjc:condim` on the stage
reached none of them). Higher authored condims are kept. `REALM_NEWTON_PAD_FRICTION=off` and
`REALM_MJWARP_OVERRIDES=impratio=10` restore the old behaviour. No asset, mass, collider or object rule changes;
PhysX is untouched.

| pick_spoon, Default seed 0 | before (`472a0f0`) | after (`e25d8bf`) |
|---|---|---|
| DROID: held to the end / largest turn in the hand | 0 of 2 (turned 118-170 deg; earlier 4 of 8 lost, 7 of 8 turned 40-93 deg) | **8 of 8** (turn <= 0.4 deg, slip <= 0.06 mm, 18-20 N per pad) |
| G1D | rolled 111 deg (earlier 4 of 4 lost) | **5 of 8** held to the end (turn <= 1.5 deg, slip 0.53 mm); the 3 others held through the lift with no turn, then the script's carry IK failed: once it carried the spoon into the robot's own head (5.5 N, knocked out), twice the spoon left in one step from a single-point contact on the hull's sloped flank (normal 25-29 deg off the pad face, 0.65 of a mu 2 cone; not resolved) |

Regression on the fix (`fix_e25d8bf/report.md`, interaction matrix, Default seed 0, 5 profiles, physics-only;
"before" is the `newton-interaction` final run, same saved plans, and `base2_472a0f0/` reruns of the cells that
changed): task success DROID 7/8 (as before), G1D 5/7 (was 4/7: pick_spoon now passes, the banana is no
longer dropped: slip 44 -> 2.7 mm), YAM 7/8, YAM_bimanual 7/8 (push_switch fails before and after on `472a0f0`:
the script's press), crank 5/8 (water bottle now held; green block and stack_cubes fail, below). No nonfinite state; slip
falls or stays in 25 of 31 grasping cells. Changes to review: G1D rotate_mug peak robot force 22 -> 172 N (26
steps over 60 N, the Dex1 palm against the turning mug; still rotated); YAM stack_cubes one run 458 N for 4 steps
at a fingertip (2 mm, the depth cap), 39.6 / 15-30 N in three reruns; DROID put_green_block "slip" 0.9 -> 23.6 mm
is the release sample (held-phase displacement <= 0.3 mm in both). **Crank YAM cubes: not a regression (retracting the earlier "possible regression").** The crank script grips
the cube at the jaws' full opening (3.7-4.2 cm of the same) and turns the wrist for the stack; the cube then
leaves the jaws (1.5-1.8 m/s) at the same phase on both sources. stack_cubes, Default seed 0, runs that reached
the carry (`carries/`, `carries2/`): `472a0f0` 5 of 13 dropped, `e25d8bf` 4 of 13 (6 of 16 with the first
three), impratio 1000 alone 1 of 7, pads alone 0 of 6, impratio 300 + pads 1 of 4. put_green_block reached no
carry in 7 runs on either source (the descent stops short); its one drop (the matrix run) is the same grip.
Rebased on `969f793` (velocity cap + normaliser; `rebased/`): DROID pick_spoon held 4 of 4 with the fix, no creep in
the air (<= 0.5 deg/s), but the spoon now turns 16-28 deg once, within 4 control steps of first pad contact
while the pads close (left pad first, on the flank, normal 25 deg up); `969f793` without the fix holds 2 of 2
but turns 26-54 deg with 4-10 mm slip. That closing transient is new with `969f793` (not seen in 8 runs on
`e25d8bf`) and was not investigated; the Robotiq closing under the merged mimic-group velocity cap is the first
suspect. G1D on the rebased source: 1 run, lost on the carry-IK-failed branch as above.
impratio 300 with the pads also holds the DROID spoon 8 of 8 (turn <= 0.6 deg, slip <= 0.17 mm); 1000 stays the
default, since nothing measured here prefers the lower value.
Twin-matrix
slice on the fix (saved `6e63436` plans, DROID + G1D x Default / V-SC / VSB-NOBJ, seed 0): every cell keeps the
saved matrix's verdict except pick_water_bottle Default on both robots, `no_effect`: the saved plan's orange no
longer matches the current planner (light-body plan rule, a plan check, independent of physics).

**Step cost of impratio 1000** (`timing/`, one CUDA graph of 200 `SolverMuJoCo.step` replayed with
`impratio_invsqrt` written to 10 or 1000; MuJoCo-Warp's solver loop early-exits inside the graph, so iteration
counts are included): DROID pick_spoon twin 0.562 -> 0.564 ms per solver step (+0.3 %), G1D 0.587 -> 0.590 ms
(+0.6 %), 41 repeats each, the scene at rest (props on their supports; a held grasp was not timed).

**G1D's two one-step losses: a contact-normal flip, not the friction cone.** Static for 100+ control steps
before (one point per finger, 17-20 N, |ft|/fn 0.65 of a mu 2 cone, contact point fixed on the spoon), then in
one control step the spoon reaches 1.4-2.1 m/s with no other contact: the next step's deepest finger contact
(`dex1_col_1` / spoon hull) reads 1.96 mm deep with a near-vertical normal (-0.07, -0.19, -0.98) instead of the
pad's horizontal one, the class the MPR refinement / depth cap address for hull-hull pairs. PhysX cannot give
the same pose: G1D pick_spoon on PhysX + Kit (shipped 191 g spoon) never lifts it (0 of 3, REACH only).

**Crank YAM water bottle.** Not the creep mechanism. The jaws take the 5.0 cm bottle at 4.9 cm, both pads
on its shoulder with normals 13-23 deg above horizontal and the friction at 0.6-1.0 of the cone already on the
table; at the lift both contacts open in one step and the bottle spins out (`trace/crank_bottle_base_r1`).
impratio 1000 alone does not change it (cone-limited, not creep). With the pad patch friction of the fix it is
held in 2 of 2 runs (lifted 15 cm, 12 deg turn, 2.7-3.4 mm slip, the left pad still at the cone limit:
`verify/crank_bottle_r*`); not yet repeated further.

## Flying contacts in the pinch, round 2 (2026-11-15, branch `newton-grasp-slip-2`)

Evidence: `tmp/grasp_slip/` of the `newton-grasp-slip` worktree (`r2/`, `r3/`, `videos/`; README). Allocation 298816,
physics-only cells except the videos and the twin slice. Base: main `d0371a1` (mimic-group velocity cap on).

**Videos** (`videos/`, external + wrist views, one frame per control step): DROID pick_spoon on Newton and on
PhysX + Kit, G1D pick_spoon on Newton; the G1D rollout shows the spoon leaving the closed fingers at control
step 863 (0.01 -> 2.17 m/s), frames in `g1d_flying_frames_858_862_864_867.png`.

**Sweep of single-step speed jumps** (> 1 m/s, object touched by the robot; `jump_sweep.py`, `classify_jumps.py`,
every interaction / trace cell of this investigation and of `newton-interaction`, 377 cells; `jumps_all.json`,
`jumps_classified.txt`): 21 events. Robot body: 5 (the G1D script's "carry IK failed" branch carries the spoon into
the robot's own head / logo link, arm blocked 2-28 deg). Environment: 3 (the spoon pressed into the table while the
pads close, 1.0-2.0 m/s). Earlier, already fixed: 4 crank YAM mug (before `9b2313e`), 1 DROID teaspoon slip (before
impratio 1000). Fingers only: 8 -- 2 DROID runs of the impratio-100 A/B and 6 in G1D runs, every one of those the
same state: steady for 100+ steps with one finger at 1.48 mm (horizontal normal) and the other at 1.27 mm on the
hull's flank (normal 25-30 deg up), then 1.4-2.2 m/s in one step with no other contact.

**Why the MPR refinement does not catch it: there is nothing for it to correct.** Same pose (trace step 869 of a
flying run), Newton's own pipeline, the finger moved on a 0.25 mm grid (`r2/flip_probe.py`, `r2/flip/grid_r3_*`):
the finger's lower edge sits on the spoon hull's top corner; 0.25 mm deeper or 0.5 mm higher and the separating
normal turns 50-70 deg towards vertical, with and without `newton_convex_depth` (`REALM_NEWTON_CONVEX_DEPTH=off`):
MPR itself returns it, and the refinement, which keeps the shallowest face axis, agrees. Both fingers are Newton
convex hulls (GeoType 10), so the refinement's path is the one taken. The defect is the depth: MuJoCo's soft
contact settles at a penetration of about F (1 - d) / (d k m) -- the squeeze over the held body's mass, k fixed
by refsafe at two solver steps -- 1.46 mm predicted, 1.48 mm measured for the 2.4 g spoon at 20 N per Dex1
finger, as deep as the hull's flank is tall. dmax 0.999 alone: 0.79 mm (the 1 mm solimp width caps it);
dmax 0.999 with a 0.2 mm width: 0.19 mm.

**Pad impedance: built, measured, opt-in.** `realm/sim/newton_pad_friction.apply_pad_impedance`: the finger-pad
geoms take solimp (0.95, 0.999, 0.2 mm) and solmix 1000 (a pad pair uses the pad's impedance; friction and condim
keep their rules), written after the global contact tuning (`presets.tune_newton_contacts`); pinch penetration
0.15-0.19 mm. On the 2.4 g spoon (`5055bad`, cap on): G1D 6 of 8 held, turn <= 0.3 deg, **0 finger-only throws**
(before: 4 in 11 runs), the 2 losses carried into `head_link` by the script; DROID 8 of 8, turn 1.5-17.6 deg. But
the interaction matrix on it (`r3_5055bad/report.md`, Default seed 0, 5 profiles) shows single-step pad forces of
1-10 kN wherever a pad reaches a heavier object 1-2 mm deep between two contact refreshes (crank YAM rotate_mug
10.2 kN, crank / bimanual banana 4.5 / 3.9 kN, YAM cubes 3.1 kN; 0.03-0.8 kN at the global impedance); no ejection
followed, task outcomes as before except YAM rotate_marker (failed once). So it is off by default
(`REALM_NEWTON_PAD_SOLIMP=on` applies it). A stiffness rule that scales with the held body's mass (raise dmax only
where F / (k m) would sink a pinch past a fraction of a millimetre) would keep the light-body benefit without the
heavy-body spikes; not built.

**With the material-density masses (main `5dbd998`, teaspoon 18.4 g) the pinch is 0.55 mm deep at the global
impedance**, and on the branch rebased onto it (`814b088`, pad impedance off = the default; `r4/off_*`):

| pick_spoon, Default seed 0, cap on, `5dbd998` + branch | held to the end | turn in the hand | single-step jumps > 1 m/s |
|---|---|---|---|
| G1D, 8 runs | **7 of 8** (the loss: the script's failed carry presses the spoon into `head_link`, arm blocked 14 deg) | 2.7-2.8 deg | 0 |
| DROID, 8 runs | **8 of 8** | 0.7-0.9 deg | 0 |

The DROID closing turn of `d0371a1` (16-28 deg) is gone at 18 g; the leader-only cap still closes the Robotiq
lopsided (0.056 / 0.10 rad). With the pad impedance on as well (`r4/g1d_*`, `r4/droid_*`): G1D 7 of 8 (head again),
DROID 8 of 8 with 0.6-23 deg turns, 0 jumps.

The mimic-group cap stays on by default (maintainer): `REALM_NEWTON_VLIMIT_MIMIC=exempt` / `group` close the Robotiq
mirrored and stay A/B knobs; group pushes the arm 0.044 rad in the ee_delta warmup; more refine passes, slowing
only followers that run ahead, no reaction (0.21) and skipping followers in the leader's subtree (0.078) did not
remove it.

Twin-matrix slice with the pad impedance on (`twin_5055bad/`, saved `6e63436` plans, DROID + G1D x Default / V-SC /
VSB-NOBJ, seed 0): every cell keeps the saved matrix's verdict except pick_water_bottle Default on both robots
(`no_effect`, the saved plan no longer matches the current planner), as before. Open: the G1D script's
"carry IK failed" branch carries the held object into the robot's own head (5 of the 21 jumps; 1 in 8 rebased
runs).

## Hull / decomposition threshold: 10 mm on Newton (2026-11-15, branch `hull-threshold`)

The DROID pick_spoon video showed the fingers holding "something invisible": the twin teaspoon collided as one
convex hull (ladder rung 2, `concavity_depth` 10.2 mm <= 15 mm), 10.2 mm p99 / 12.0 mm max outside the drawn
spoon and 3.3x its volume; a top-down Robotiq pinch closed 21.5 mm (p90) wider than on the drawn mesh. The switch
is now its own Newton constant, `colliders.NEWTON_PRECISE_MIN_DEPTH_M` (env `REALM_NEWTON_PRECISE_MIN_DEPTH_M`
for A/B probes; PhysX keeps `PRECISE_MIN_DEPTH_M`, 15 mm), used per collider and per connected component inside
the CoACD filter. **Default 10 mm.** Evidence: `tmp/hull_threshold/` of the branch worktree (README.md).

| depth | assets changing rung (of 346 catalogue / registry / twin) | twins | new pieces < 3 mm / < 1 mm | changed: over p99 median, 15 mm -> d | settle (150 assets: changed + 16 controls) | DROID matrix slice (23 cells) |
|---|---|---|---|---|---|---|
| 15 | - | - | - | - | 2 runs: 0 bad, 0 NaN / flung / sunk, off-desk 8 | 22 pass, 1 no_effect (bottle Default, as before), 1 refused |
| 10 | 45 | teaspoon: 1 hull -> 4 pieces, thinnest 6.7 mm, over p99 10.2 -> 6.4 mm, pinch +21.5 -> +2.4 mm | 20 / 6 | 10.2 -> 4.7 mm | 2 runs: 0 NaN / flung / crash, off-desk 8; 1 sunk each run in the push (candle 11.3 mm, ketchup 6.9 mm; not the same asset twice) | = 5 mm |
| 7 | 80 | + water bottle (5 pieces, 3.05 mm) | 38 / 14 | 8.7 -> 4.2 | 1 run: off-desk 8, 1 sunk (ketchup 5.2 mm) | not run (= 5 mm for twins but the bottle) |
| 5 | 109 | + bottle 24 pieces | 53 / 18 | 7.0 -> 3.4 | stopped after 16 / 38 waves (no bad wave) | 22 pass, identical verdicts and peaks |
| 3 | 140 | + bag of cookies (8 pieces) | 67 / 25 | 6.3 -> 3.0 | not run | 22 pass, identical |

- Spoon grasp (`interaction_cell`, Default seed 0): DROID held 3/3 at 10 mm and 3/3 at 15 mm, spoon peak
  0.35-0.54 vs 0.62-1.21 m/s, turn 0 vs 0.4-1.2 deg; G1D 3/3 at 10 mm, 1/3 at 15 mm (the spoon thrown at
  1.8-1.9 m/s twice). Rebased on `1c13bcb` (plan-time masses, current plans): DROID 2/2 and G1D 2/2 at 10 mm;
  at 15 mm G1D lost it once (4.5 m/s ejection in the carry). Videos (external + wrist):
  `videos/droid_pick_spoon_newton_d10mm_784682f.mp4` and `..._d15mm_...`.
- Below 15 mm the settle probe first crashed MuJoCo's compile ("mesh volume is too small") on two catalogue tools:
  a decal shell component of a rung-3 collider became its own ~1e-17 m^3 hull in the CoACD filter. Fixed generally
  (`90da2ff`): the piece volume floor applies to component hulls too (after the cache).
- The occasional push-phase sink of one catalogue prop at 10 mm (a different asset each run, 7-11 mm, no NaN
  or fling) is treated as solver imprecision under the probe's head-on push, not a defect (maintainer
  decision 2026-11-15). `realm/config/objects/rest_poses.yaml` still records the 15 mm Newton rungs
  (`hull` for the teaspoon etc.); the convex hull it stores is that of the pieces' union, nearly the same; not
  regenerated (it feeds the planner).
- Infra: OVRTX on GPU 0 of allocation 298858 lost the device on every rendered cell (also with a node-local Kit
  cache and all GPUs visible); physics-only runs there were fine. Rendered work ran on 298816.

## Scale check before the generated tasks (2026-11-14, branch `newton-scale-check`)

Evidence: `tmp/scale_check/` in the scale-check worktree; frozen runtime `bf1fff7` (= `30fe4b4` plus the
`REALM_NEWTON_COLLIDE_HZ` probe knob). Allocations 288531 / 290567, overlap steps. No source asset was edited
and no object or scene is named in any rule.

### Catalogue corpus on the fixed source

Same 317 entries as `qualification_bfc077b`. The v7 rows use its chunk lists and wave membership. The v8
rows (probe `3bcc064`, runtime unchanged, allocation 295041, one process each) run the concatenated lists:
waves 0-59 are the same, waves 60-79 are shifted by one or two assets, on Newton and PhysX alike.

| Run | Assets | Rests | Leaves support after the push | Leaves support at rest | Ejects | Sinks | NaN / crash | Buffer exhaustion | Bottom unmeasured |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Newton `bfc077b` (2.5.7, 2026-11-13) | 317 | 285 | 16 | 2 | 1 | 0 | 0 | 0 | 13 |
| Newton `bf1fff7` (today's fixes) | 317 | 290 | 10 | 0 | 4 | 0 | 0 | 0 | 13 |
| Newton `3bcc064`, probe v8 | 317 | 302 | 10 | 0 | 4 | 1 | 0 | 0 | 0 |
| **PhysX** `3bcc064`, probe v8 | 317 | 313 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |

Outcome classes are `tooling.physics.compatibility_report.classify`. "Leaves support after the push" is an
object pushed at 0.8 m/s that slides or rolls off without an ejection; PhysX does it too. "Bottom unmeasured"
is a defect of probe v7, not of the assets: the 13 procedural registry assets collide with Cube / Cylinder
gprims, the probe read mesh colliders only, their bottom was NaN and they were reported off the support while
resting. Probe v8 (`3bcc064`) measures primitives and marks an unmeasurable collider inconclusive: all 13
rest or slide off after the push. The earlier "316 / 317" counted those 13 and the two roll-offs below as
passes. Peak near-spawn speed on PhysX is 2.2 m/s (Newton 29.9 m/s); an earlier partial PhysX v7 run of
160 assets (`physx_bf1fff7/`) agrees: 0 ejections.

What today's fixes changed, measured: the marker (`registry:marker/asrobz`) and pencil (`registry:pencil/almpve`)
no longer roll off at rest (876.9 -> 0.1 mm and 813.8 -> 0.0 mm hold drift); objects drifting more than 1 mm in
the 2 s hold fall from 41 to 21, more than 20 mm from 12 to 5 (v8: 26 and 4; PhysX v8: 79 and 19, so
Newton now holds resting objects stiller than PhysX). No NaN, crash or overflow in 80 waves; peak 625
contacts per world.

Failures on the fixed source (the union of the v7 and v8 runs is six assets), three classes:

- **A light body pinched under a heavy one** — `cleaning_sponge_f01` (1.9 g, under the 3.7 kg spray can;
  8.5-11.5 m/s, known since 2.5.7) and `consumable_sugarPacket_a01` (1.0 g, the 0.9 kg wine glass rides onto it;
  7-1269 m/s). Sugar-packet wave repeats: 3 of 6 eject with the manifold fix, 3 of 4 without, so the
  fix is not the cause and the earlier pass was one lucky sample. Trace (`ab/sugar_nomanifold_kick.log`): the
  packet has the glass on top (normals within 20 degrees of vertical) and the table below, and spins up to
  680 rad/s within five ticks. MuJoCo's soft contact produces a reference acceleration, so the force a contact can carry
  scales with the mass of the lighter body: holding a load `M` on a body of mass `m` needs a penetration of
  about `M g / (m k)`, `k` near 77,000 s^-2 at the 0.004 s time constant that 480 Hz allows (an estimate from
  the solver's reference law, not a measurement): 2 mm at a mass ratio near 15, 0.26 m for the sponge under
  the can. Native MuJoCo ejects the sponge
  as well (7.3 m/s, 2.5.8 section). Engine limitation, not a contact-geometry defect. Nine corpus entries
  weigh under 5 g (sugar packet, cork, ticket, a teaspoon, sponge f, bandage, a fork, a pen, dahlia); any of
  them is unqualified for carrying or being pinned by an object more than roughly 15 times its mass. PhysX
  passes the same two waves (`ab/sugar_physx.log`, `ab/sponge_physx.log`). In the v8 run the sugar packet
  rests and `dishware_plastic_spoon_a01` (10.6 g, beside the 0.38 kg mug and the 0.68 kg bottled drink in
  its shifted wave) ejects at 6.0 m/s instead; it was not traced, and its class is assumed from the masses.
- **Wine flute falling onto the big plate** — `dishware_glass_wineFlute_a01` (24 hull pieces) and
  `dishware_plastic_bigPlate_a01` (32 pieces), 3-7 m/s, 0.1-1.3 m rise. **New with the manifold weld of
  `139724f`:** with `realm/sim/newton_manifold.py` installed the wave ejects in 11 of 12 runs (six repeats and
  six with the hold length or drop height varied), without it in 0 of 12, and it passed at `bfc077b`. Halves:
  the 0.1 mm weld alone ejects 5 of 5, the support-plane guard alone 0 of 5, but with the SDK weld the marker
  and the pencil roll off again (0.82 m and 0.81 m in the hold), so the weld cannot simply be withdrawn.
  Always keeping the MPR witness does not help (3 of 3 eject). Contact dump at the first kick
  (`ab/flute_dump_base.log` against `ab/flute_dump_nomanifold.log`, gaps at the poses the collision pass saw):
  the toppled flute reaches the plate 5-6 mm deep in one 240 Hz refresh in both runs; for the same shape pair
  the unpatched run reports normal (0.28, -0.12, -0.95) at -5.5 mm and the patched run normal (1, 0, 0) at
  -14.3 mm, and the 37 g plate leaves at 1.7 m/s in that tick. Before the impact the patched run already
  differs: the resting plate's table contacts change every tick (4 to 8 points) where the unpatched set is
  constant. The horizontal 14 mm reading is MPR measuring depth along its seed ray rather than the smallest
  separation (the 2.5.5 cup defect, here between two convex pieces where no local seed applies). Whether
  the weld is causal beyond steering the trajectory into that reading is **not established**. PhysX passes
  the wave. **Contact refresh at 480 Hz clears it**: `REALM_NEWTON_COLLIDE_HZ=480` passes 3 of 3 varied
  runs (`ab/fv_c480_*.log`, no object over 4 m/s) where the same three variations eject at 240 Hz, which fits
  the depth of the first contact being the trigger. It costs DROID 8-13 % (below) and three runs are not a
  qualification. A minimum-translation depth for convex pairs remains the principled fix.
- **Resting 5-6 mm into the support** — `registry:pruner/lucqrs` (30 g, four hulls): lowest collider point
  1.8 mm below the table top at `bfc077b`, 4.0 mm in the v7 run (under the 5 mm tolerance), 5.2-6.1 mm in the
  v8 run; 1.9 mm on PhysX. Deeper since today's fixes, cause not investigated.

Unqualified on Newton in the recorded mixed contexts, all passing on PhysX in the same waves:
`cleaning_sponge_f01` (every run), `dishware_glass_wineFlute_a01` and `dishware_plastic_bigPlate_a01` (every
run with the manifold weld), `consumable_sugarPacket_a01` and `dishware_plastic_spoon_a01` (one run each,
stochastic), `registry:pruner/lucqrs` (sinks). Reports: `tmp/scale_check/corpus/newton_3bcc064_v8/compatibility.json`,
`newton_bf1fff7/compatibility.json`, `compare_v8.json`; reproduce with

```sh
uv run python -m tooling.physics.compatibility_report --chunks tmp/scale_check/corpus/newton_bf1fff7 --expected-assets 317
uv run python tmp/scale_check/corpus/compare.py prev=tmp/newton_integrity_20261113/qualification_bfc077b now=tmp/scale_check/corpus/newton_bf1fff7
```

### Cost of the 240 Hz contact refresh

Newton + OVRTX, cameras on, render on demand, debug hold policy, horizon 16, 480 control steps, fixed small
sensor presets, one H200 with no other process on it; `REALM_NEWTON_COLLIDE_HZ` selects the rate. DROID's
`collision_decimation` did not change (0 before and after: one pass per 240 Hz tick), so its "before" is its
"after"; the 480 Hz rows price one more pass. Reset-excluded env-steps/s, each run listed.

| Robot, task | Envs | 120 Hz (shared engine before) | 240 Hz (production) | 480 Hz | Wall ms per policy step at 240 Hz |
|---|---:|---|---|---|---:|
| G1D, `G1/put_fruit_on_plate` | 1 | 38.8, 28.6 | 31.1, 34.7 | | 30.5 |
| G1D | 16 | 277.0, 199.7, 248.4 | 280.9, 216.8, 236.4 | 264.6 | 66.2 |
| G1D | 128 | 456.7, 457.2 | 453.8 | | 282.1 |
| DROID, green-block twin | 1 | = 240 Hz | 14.1 | | 71.1 |
| DROID | 16 | = 240 Hz | 144.1 | 124.9 | 111.0 |
| DROID | 96 | = 240 Hz | 431.4 | 397.4 | 222.5 |

The second collision pass per shared-engine tick costs less than the run-to-run spread: paired runs differ
by -5 % to +9 % at 16 envs (240 Hz against 120 Hz) and -0.7 % at 128, where rendering is 76 % of the wall time. A further doubling to
480 Hz would cost DROID 13 % at 16 envs and 8 % at 96 (one run each). The spread comes from CPU load: another
workstream's four workers started on the node during the campaign (1-minute load 3 to 62); round 1 of the
128-env cells shared its GPU with them and is discarded (`throughput/contaminated/`). Missing: a second
240 Hz run at G1D 128, DROID repeats, and CUDA-synchronized phase splits (`run_cells_sync.sh` is ready).
Table: `tmp/scale_check/throughput/summary.md`.

## Catalogue ejections and the sinking pruner (2026-11-14, branch `newton-catalogue-ejections-2`)

Evidence: `tmp/catalogue_ejections/` in that worktree (README there); allocations 295183 / 295252, overlap
steps, probe `probe.py` = the settle probe plus read-only tracing, state save / inject and a collider census.
No asset file was edited; every fix is runtime code and names no object, task or scene; PhysX is untouched.

### Deep hull/hull penetration read along MPR's seed ray (`22e5a9c`, `realm/sim/newton_convex_depth.py`)

**Mechanism.** MPR reports the depth along the ray from its interior seed to the origin, not the minimum
translation. Between two thin decomposition pieces whose seeds sit side by side the ray is nearly
horizontal: at the first impact of the toppled wine flute on the big plate the solver receives normal
(1, 0, 0) at 14.3 mm and (-1, 0, 0) at 3.8 mm for pieces that overlap 2-3 mm vertically.

**Causality, same state.** The full Newton state (joint/body q, qd, MuJoCo warm start) was saved before
tick 1505 of the failing run and injected into fresh runs (controls reproduce both originals exactly):

| From the same saved state | Contacts at the impact tick | Plate after the tick | Wave |
|---|---|---|---|
| manifold patch (`139724f`) | (1,0,0) at -14.3 mm, (-1,0,0) x3 at -3.8 mm | 1.7 m/s | ejects |
| SDK manifold (3.16 mm weld) | the same two MPR results, (-1,0,0) once | 0.9 m/s | passes |
| manifold patch + face-axis refinement | (0.02,-0.04,-1.0) at -2.7 mm, (-0.01,0,-1) at -2.2/-3.3 mm | 0.02 m/s | passes |

MPR's answer is identical with either weld; the 0.1 mm weld keeps three manifold points on the wrong-normal
patch where the 3.16 mm weld keeps one, so it doubles the kick. Trajectories with and without the patch
agree to 1 um until the push (tick ~1444) and diverge by mm within 20 ticks after it; from injected states at
ticks 1450 / 1500 the SDK manifold ejects too. The weld amplifies, the wrong normal is the defect.

**Rule.** When MPR reports more than 1 mm between two convex hulls (or boxes), the overlap along every face
normal of either shape (both signs) is measured with the shapes' support functions; one below 0.8 x MPR's
depth replaces MPR's normal, depth and witness, and the SDK builds its manifold along it. Every candidate is a
true separating translation, so the reported depth can only fall to a valid one; shallower (resting)
contacts, other shape types and the 0.1 mm weld are unchanged. Generated thin pieces (1.5-4 mm thick,
overlapping 0.5-8 mm, CPU, `mtd/`): depth above 1.25x the exact separating-axis depth in 5 of 281 deep pairs
before, 0 after.

| Wine-flute wave, 12 runs (hold 27-33 steps, drop 15-25 mm) | ejecting runs | peak speed |
|---|---|---|
| `17cd2f6` (scale-check source, the regression) | 11 of 12 | 1.5-9.9 m/s |
| `17cd2f6` + refinement | **0 of 12** | 1.0-1.5 m/s |
| `1cfe838` (current source, 2 mm contact gap) without / with refinement | 0 of 12 / 0 of 12 | 0.8 / 0.8 m/s |

**Second reproduction (collider-fidelity probe, `tooling/physics/place_into_probe.py` on branch
`collider-fidelity`, run from a copy):** the put_banana_into_box twin's banana released 3 cm above the box
(seed 0, round 2, four drops per process; drops repeat bit for bit within a process, so the 3.2 cm runs
decorrelate them): `45e57c4` lands inside 0/4 at 3.0 cm (4.4-6.1 m/s, on the floor) and 2/4 at 3.2 cm;
`d7fa703` 4/4 and 4/4 (1.3 m/s, on the box floor); `d7fa703` with the depth cap off (refinement and bake
only) 4/4 at 3.0 cm. The refinement is what fixes it.

On the current source the wave no longer reaches the plate (the uniform 2 mm gap changes the push), so the
regression is shown on the source that had it. Thin cylinders keep resting: marker and pencil hold drift
0.0-0.1 mm in all four waves with the refinement on both sources (pen in the v7 marker wave 10.8 -> 2.0 mm on
`17cd2f6`). Probe step time +1.5 % hold / +4 % push (27 runs each, one env).

### A light body under a heavy one (`74e8aa7` depth cap, `40496f0` plan rule; impedance rule withdrawn in `d7fa703`)

**Mechanism, two parts.** (1) MuJoCo's contact row (mujoco_warp constraint.py `_efc_row`) asks for the
reference acceleration `-k imp r - b v` and regularises with `R = invweight (1 - imp)/imp`; at rest a
contact carries `k imp^2 / (invweight (1 - imp))` newtons per metre, proportional to the lighter body's
mass (~11 kN/m for the 1.9 g sponge). Both solref forms give `k` as an acceleration: the direct form
`(-stiffness, -damping)` is mass-scaled exactly like the time-constant form. (2) The stiffness term turns
whatever penetration the solver is given into separation speed at `k r dt` per substep. A light body
struck off-centre spins (the 10.6 g spoon: 0.6 mm contact, then -194 rad/s) and sweeps 7-15 mm into its
neighbour between two 240 Hz contact refreshes (spoon/bottle: -0.6, -7.2, -10.2 mm on three consecutive
ticks); that depth comes back as metres per second and spins it further (43 m/s spoon, 5438 m/s sugar
packet in single runs). The earlier `M g / (m k)` estimate (0.26 m) dropped `(1-d)/d` and is withdrawn.

**Native MuJoCo stack test** (`stack/`, our solver settings, a 1 kg box on 1 kg ... 0.5 g slabs, rest /
2 cm drop / 0.6 m/s slam):

| Contacts of the light slab | Rest depth at 1:1000 / 1:2000 | Slam peak at 1:1000 / 1:2000 | Stable |
|---|---|---|---|
| uniform (production) | 0.79 / 1.12 mm | 2.5 / 3.9 mm | yes |
| direct solref scaled so the force stiffness is a 100 g body's | -- | -- | **no**: slab launched at 4-555 m/s (the direct form bypasses the two-step time-constant floor) |
| impedance scaled so the force stiffness is a 100 g body's | 0.03 / 0.03 mm | 0.21 / 1.7 mm | with a regular inertia (<= 0.62 m/s); **not** with a zero principal moment (below) |

**Kept: bounded penetration recovery (`74e8aa7`).** Before every solver substep, contacts deeper than 2 mm (the
detection gap) are moved out along their normal to 2 mm, so penetration recovery is bounded like PhysX's
`maxDepenetrationVelocity` (`realm/sim/newton_depth_cap.py`, an in-graph `state_force` callback;
`REALM_NEWTON_DEPTH_CAP` overrides). Resting, stacked and grasped contacts are shallower than the cap.

**Withdrawn: light-body impedance (`cc81575`, `e2261f9`, reverted in `d7fa703`).** Every geom of a free body
under 100 g got `(1-d)/d` scaled by `m / 0.1 kg` (gain capped at 10x) and a dominant `solmix`. It removed the
remaining launches (table below) but took Newton worlds to NaN: 2 of 80 corpus waves uncapped
(`corpus/final_74e8aa7`), 2 of 80 with the 10x cap (`corpus/final_e2261f9`: a bandage / sponge wave and a
plum / knife / toothbrush / tray wave), 1 of 6 runs of one of those waves with the rule alone and the cap
off, 0 of 6 with the cap alone. Native MuJoCo reproduces it: a 1 g slab with a zero principal moment
(the sugar packet's is 0) under a slammed 1 kg box goes non-finite at 10x and reaches 15-17 m/s at rest
at 100x, while uniform contacts stay below 1.8 m/s (`stack/degenerate.py`). Not every crashed wave holds a
degenerate body, so no safe sub-rule was found.

**Same state** (spoon wave, state saved 3 ticks before the kick, reloaded): no rule -> spoon/bottle depth
-0.6, -7.2, -10.2 mm, spoon flung; impedance rule only -> -15.7 mm, flung; depth cap only -> -0.7, -1.0,
-1.6 mm, not flung; both -> -1.4, -1.6 mm, not flung.

| Light-body waves, current source, decorrelated runs | sponge | spoon | sugar packet | fork wave | peak speed |
|---|---|---|---|---|---|
| `45e57c4`, no rule | 1/6 | **6/6** | 2/6 | -- | up to 29 m/s |
| depth cap (the shipped state) | 0/6 | 2/6 | 0/6 | 0/4 | up to 4.7 m/s |
| depth cap + impedance rule (withdrawn) | 0/6 | 0/6 | 0/6 | 0/4 | <= 3.6 m/s, but NaN in corpus |

The two remaining spoon runs peak at 4.7 m/s against the probe's 4 m/s flung threshold (were 11-29 m/s).
The direct `solref` form is not a remedy: it is mass-scaled the same way and, rescaled to be mass-independent,
unstable.

**Plan rule (`40496f0`, `_helpers.separate_light_bodies`).** Nothing is planned on a movable body lighter than
1/50 of its own mass, nor with that body inside its toppling reach (a body taller than its narrowest footprint
side reaches its height from its footprint centre); the lower-ranked object of a pair moves to the nearest
free spot at the layout gap (`_SOLID_RANK`, the heavy one on a tie; no draw). Mass only. It changes **0 of
2040** prepared matrix plans: the plan carries a mass for only 7 of 117 movable objects in the DROID twin
plans sampled (catalogue entries with `mass_kg`; registry and twin assets have none at plan time), so it
acts only where a mass is known. Recording plan-time masses for the registry and twin assets is the open
step that would make it bite.

### Sheared colliders (`dd5dfa6`, `colliders.bake_sheared_colliders`)

**Mechanism.** Newton's USD import keeps a collider as a rigid transform plus one scale per axis. A per-axis
spawn scale above a rotated child composes to a shear, which that form cannot hold; the importer keeps a
permuted diagonal. The 4-hull pruner (spawn scale 1.51 / 0.48 / 0.82, parts rotated 90 deg and ~87 deg)
came out 44 % wider along one axis and 3 % shorter along another (`HULLCHECK`); it rested on that collider
with the authored mesh 4.9-5.2 mm in the desk. **Rule (Newton only, at spawn, in memory):** a collision mesh
whose body-frame linear map is not rotation x diagonal gets that map written into its points and a local
transform that makes it rigid; world geometry unchanged to 4e-9 m, unsheared meshes untouched. Pruner:
collider = authored mesh, bottom 0.0 mm in settle / hold / push, rest orientation now PhysX's.
In the 317-asset corpus it is the only asset whose colliders carry shear.

### Corpus and twin matrix, final source (`d7fa703` against `45e57c4`)

317 assets, probe v8 settings, one process each (`corpus/base_45e57c4`, `corpus/final_d7fa703`):

| Run | Rests | Leaves support after push | Ejects | Sinks | NaN / crashed waves | Deepest bottom while resting |
|---|---:|---:|---:|---:|---:|---|
| `45e57c4` | 308 | 7 | 2 (sugar packet 27 m/s, spoon) | 0 | 0 / 0 | -4.8 mm (pruner) |
| `d7fa703` | 306 | 10 | **0** | 1 | 0 / 0 | -0.7 mm |
| `e2261f9` (with the withdrawn impedance rule) | 307 | 8 | 1 | 0 | 0 / **2** | -- |

The one sink is the sugar packet (1 g) under the push: no longer flung (27 -> 4.0 m/s) but driven through the
desk to the floor. Four push roll-offs are new and one is gone (bottles / a can rolling off after the
0.8 m/s push; PhysX has such roll-offs too); hold drift max 133 -> 98 mm. The step-time medians of these two
corpora are not comparable (the final one shared its GPU); paired single waves: +1.7 % hold, +2.9 % push.
Collider census (the probe's `HULLCENSUS`, Newton shapes against the USD collider points, AABB deviation):
the pruner leaves the list (9.4 mm -> 0); still above 3 mm and not investigated: an office mouse (68 mm,
primitive colliders), a dahlia (49 mm), a registry bottle (17 mm), a registry pen (4.5 mm).

Twin matrix slice, DROID seed 0, Default / V-SC / VSB-NOBJ, the same 23 saved plans, Newton + OVRTX
(`matrix3_45e57c4/`, `matrix3_d7fa703/`): 23 PASS / 0 FAIL on both, 0 of 128 objects off support, every
cell's peak near-spawn speed (max 0.72 m/s) and lowest point identical. Images were not reviewed.

### Earlier corpus and matrix (`1cfe838` -> `adb7265`: pre-rebase hashes of the refinement + bake, before the pinch work)

317 assets, probe v8 settings (80 waves, one process each, `corpus/`):

| Run | Rests | Leaves support after push | Ejects | Sinks | NaN | Deepest bottom | Hold drift p95 / max | Push ms |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `1cfe838` | 302 | 13 | 2 | 0 | 0 | -3.9 mm (pruner) | 2.5 / 112.9 mm | 70.2 |
| `adb7265` (both fixes) | 303 | 12 | 2 | 0 | 0 | -0.7 mm | 2.9 / 138.9 mm | 72.2 |

Ejecting in both: the sugar packet (1 g, 28-30 m/s) and the bottled drink of the spoon wave (pinch class).
Three assets change class, all push roll-offs (two fewer, one more); the largest hold drifts are rolling
produce, bottles and a cutting board (the open round-clutter item), which move run to run. The pruner was
-3.9 mm on `1cfe838` (under the 5 mm sink threshold; -5.2 mm in the v8 run on `3bcc064`).

Twin matrix slice, DROID seed 0, Default / V-SC / VSB-NOBJ, the same 23 saved plans (push_switch VSB-NOBJ
refused at plan time), Newton + OVRTX (`matrix_1cfe838/`, `matrix_adb7265/`): 23 PASS / 0 FAIL on both,
0 of 128 objects off support, every cell's peak near-spawn speed and lowest support point identical
(max 0.72 m/s): neither fix triggers in the twin scenes. Images were not reviewed.

## One mass rule for both engines (2026-11-15, branch `mass-unify`)

Maintainer decision (2026-11-15): "Unify the mass logic and make it better for both -- no need to revalidate,
just do this blindly now." **This changes PhysX masses** (and Newton's) for most movable objects, by that
decision; it was **not GPU-revalidated** (host tests and plan compilation only). Evidence: `tmp/mass_unify/`
in the `mass-unify` worktree.

Before: PhysX spawned the twins' shipped SimReady packages with their authored masses, the old rule replacing
one only between 1.5x and 10x of the asset's own density x closed volume (teaspoon 191 g at 10.2x and, at the
twin's scale, the wine glass 0.91 kg kept); Newton spawned the registry wrappers, which delete the source's
MassAPI, at 1000 kg/m^3 (teaspoon 2.3 g, wine glass 0.025 kg); the shared engine overrode registry objects to
500 kg/m^3. Now one implementation, `realm/assets/mass_rule.py` (host) + `realm.sim.colliders.apply_mass_rule`
(spawn, called from `spawn_normalize.finish_spawn` on both engines and both scene builders):

- **Facts** per movable body, asset frame at scale 1 (`colliders.body_mass_facts`, the same function at spawn
  and in `tooling/placement/plan_masses.py`): closed collider-mesh volume (a shell, not its hull), surface area,
  hull, grouped by the material class the material bindings name (face-weighted; SimReady
  `m_opaque__metal__spoon_b01`, `frosted_glass`, `WhitePorcelain`; mixed meshes take the weighted mean density),
  the authored `physics:mass` (also where a wrapper deleted the MassAPI that carried it: a wrapper and its package
  read the same value), the authored density.
- **Class and density** (`mass_rule.CLASSES`): steel 7850, aluminium 2700, glass 2500, ceramic 2300, plastic
  1100, rubber 1200, wood 700, cork 240, paper/cardboard 700 (sheet: capped at area x 1 mm), fabric 300
  (sheet), foam/sponge 50, produce 950, baked goods 300, other food 1000, wax 900, stone 2600; filled and
  packaged goods over the body's hull: liquid-filled 1000 (cans, bottles, jars, cartons), packaged snacks 200,
  inflated balls 80; unknown 1000 (both engines' default). Resolution: a filled / packaged / sponge noun in the
  object's semantic hint (`mass_rule.object_hint`: its noun, catalogue category and name -- identical for a
  stand-in and its shipped package) overrides; else the material bindings (a family word such as `metal` /
  `organic` refined by the noun: a muffin is baked); else the hint's material word, then noun; else the asset's
  authored density; else 1000. Volume basis: `mesh` = closed mesh (open meshes: area x the class's wall),
  `solid` (food, foam, wax) = the closed mesh unless it fills under 30 % of its hull, then the hull.
- **Decision**: the authored mass is kept within `PLAUSIBLE_MASS_RATIO` (0.5-1.5) of the estimate, now on both
  sides and without the 10x cap (`MASS_RULE_MAX_FACTOR` removed); for a convex-piece body (>= 4 parts, each its
  own hull: REALM's piece wrappers) down to 0.1x, since pieces overstate a thin wall (frying pan 0.95 kg vs 8.2 kg
  of steel pieces). At spawn the body gets the mass, each collider its share with its closed mesh's inertia;
  the body's own authored inertia / centre of mass are cleared (`UsdPhysics`: computed from the colliders).
- **Plan time**: `plan_masses.yaml` holds the facts and, per asset, the decision under its own category with
  provenance (rule version, source path, class source, authored vs estimate); `masses.plan_mass` runs the same
  decision with the object's hint and spawn scale. Plan = spawn by construction (`tests/test_mass_rule.py`
  references real wrappers at a spawn scale and compares).

Over 355 assets at scale 1: 486 bodies, 188 keep their authored mass, 298 take the estimate; class from the
material bindings 323, a hint override 112, the hint's noun 48, default 12. Against the old plan-time model
136 assets are >10 % heavier, 123 >10 % lighter. Twin objects (DROID Default seed 0, planned scale), kg:

| object | Newton before | PhysX before | after (both) | why |
|---|---:|---:|---:|---|
| teaspoon (pick_spoon) | 0.0023 | 0.191 | 0.0184 | steel shell 2.4 cm^3; 191 g authored replaced |
| wine glass (put_green_block, 0.35 vol.) | 0.025 | 0.908 | 0.061 | glass shell; 0.91 kg authored replaced |
| water glass | 0.135 | 0.135 | 0.303 | glass; source's authored 0.303 kept |
| mug (rotate_mug) | 0.141 | 0.365 | 0.323 | ceramic; 2.24 kg authored replaced |
| can of soda (pick_spoon, 2.86 vol.) | 0.221 | 0.035 | 0.902 | filled can over the hull; empty-can 35 g replaced |
| water bottle | 0.012 | 0.171 | 0.404 | filled bottle over the hull |
| banana (put_banana) | 0.106 | 0.056 | 0.101 | produce 950 |
| bowls (pick_water_bottle / put_green_block / rotate_marker) | 0.34 / 0.26 / 0.09 | 1.32 / 0.67 / 0.24 | 0.78 / 0.59 / 0.21 | ceramic |
| cardboard box (put_banana, 0.09 vol.) | 1.168 | 1.168 | 0.144 | sheet cap; 1.17 kg kept unscaled before |
| frying pan | 1.048 | 1.048 | 0.95 | source's authored mass, pieces band |

Full table: `tmp/mass_unify/twin_masses.md`. Plans (`twin_matrix prepare`, DROID + G1D, seeds 0 / 1234 / 2026, against `d0371a1`):
**108 of 756 ready cells change**, no status change, all through the light-body plan rule (1/50): every
pick_spoon cell on both robots (51 + 51: the planned 2.86x can of soda is now a filled 0.90 kg can, the paper cup
12 g, so the can moves away from the cup), and put_green_block_into_bowl V-SC s1234 and rotate_marker SB-VRB s0 /
V-SC s1234 on both robots, where a move is no longer needed (the corkscrew is 0.26 kg, not 2.8 kg; the
rotate_marker teaspoon 53 g). No VERSION bump (maintainer, 2026-11-11). Primitives (cubes) are unchanged: their
`mass_kg` or 0.05 kg.

Open / not verified: GPU behaviour on both engines (by decision; owed: the twin matrix and the scripted experts
on PhysX + Kit and Newton + OVRTX with the new masses, e.g. `python -m tooling.physics.twin_matrix run --out
<dir> --jobid <L40S>` on both presets). VERIFY-IN-CONTAINER: that both importers take the body-level
`physics:mass` with per-collider masses / inertia summing to it (UsdPhysics precedence) and the cleared body
inertia (0, 0, 0) / centre of mass (-inf) as unset. Known approximations: a welded multi-body package (bottle +
cap, `layout.merged_body`) is planned per body and spawned as one; articulated objects keep their authored
masses at spawn (as before) while `plan_mass` reports the rule's value (fixed-base: not used by the plan rule);
the shared engine's primitive placeholders keep 450 kg/m^3 and a curated registry `mass` (the green KLT) is
authored before the rule, which then treats it as the authored mass.

## Catalogue round 3: plan-time masses, pinch residuals, collider census (2026-11-15, branch `newton-catalogue-round3`)

Evidence: `tmp/catalogue_ejections/` in that worktree; allocation 295252. No asset file was edited.

### Plan-time masses (`b086a60`, `8a4129c`)

`tooling/placement/plan_masses.py` measures once, offline, the mass every plannable asset (SimReady catalogue,
registry stand-ins and the packages behind them: the `top_profiles` list) spawns with on DROID, and writes
`realm/config/objects/plan_masses.yaml`: per body / collider that authors `physics:mass`, the authored mass
and the mass rule's expected mass (density x closed volume); for colliders that author none, density
(collider, body or the engines' default 1000 kg/m^3) x the authored mesh's closed volume (Newton integrates
the mesh also for a hull collider: a teaspoon spawns at 2.3 g, its hull would weigh 25 g), an open mesh as
its area x the 3 mm thinnest decomposition piece. `realm.environments.masses.plan_mass` applies the planned
scale (density terms x the product of the per-axis scale) and REALM's mass rule at that scale (the rule
compares authored and expected mass at the spawn scale: a wine glass's 0.91 kg is corrected at scale 1 and
kept when shrunk). Primitives: their `mass_kg` or 0.05 kg. `pinch_pairs` uses these masses.

| Against runtime masses | objects | within 10 % | within 2x |
|---|---:|---:|---:|
| Newton, 317-asset corpus at probe scale (`mass_validate.py`) | 313 | 93.3 % | 96.8 % |
| Newton, twin plans Default s0 (`twin_mass_probe.py`) | 40 | 38 | 39 |
| Newton, twin plans V-SC s1234 | 64 | 63 | 64 |
| PhysX, twin Default s0 | 40 | 24 | 29 |

(Superseded on 2026-11-15 by one mass rule for both engines, section below.) PhysX spawned the twins from the
shipped SimReady packages with their authored masses (`realm/assets/shipped.py`; the old rule kept them beyond
10x): a wine glass 0.91 kg on PhysX, 0.025 kg on Newton. The plan rule is a Newton rule and uses the
masses Newton spawns. Worst Newton mismatches: hollow candles (2.2 / 3.9 kg spawned, 0.9 / 1.4 planned),
thin registry pens (4-9 g spawned, 2-3x planned), the pick_spoon can of soda (0.90 kg spawned, 0.22 planned).

The light-body rule now changes **24 of 2040** prepared matrix plans (5 DROID, 19 shared engine: V-SC
s1234 of put_green_block_into_bowl / rotate_marker, SB-VRB s0 of rotate_marker / pick_spoon, VB-POSE s1234 of
pick_spoon): e.g. a 2.8 kg corkscrew moved off a 53 g water glass's reach. Those 24 cells, rerun on Newton
+ OVRTX with the old plans (`45e57c4`) and the new ones (`8a4129c`): 24 / 24 PASS on both, 0 of 161 objects off
support, peak near-spawn speed 0.94 -> 0.93 m/s (`plans_full_base/`, `plans_full_mass2/`).

### Pinch residuals (spoon flip, sugar packet through the desk)

Same-state reloads on `d7fa703` (states saved every 4 ticks, `s3_*`, reloaded `r3_*` / `sp_*`):

- **Sugar packet** (1 g stick, 1.2 x 11 x 0.7 cm): the toppling 0.9 kg glass reaches its edge at 0.65 mm;
  the packet spins to 397 rad/s about its long axis in one tick, then its edge goes through the desk top
  at 2.6-3.6 m/s. Its authored moment about that axis, 5e-9 kg m^2, is 0.44x a solid stick's: genuine,
  not a defect. Depth cap off from the same state: 74 m/s instead of 5 m/s (the cap bounds it, does not
  prevent it). Newton speculative contacts (velocity-derived gap up to 2 cm, collision dt 1/240 s): same
  result to the mm/s from the same state -- the glass approaches at 0.3 m/s, the motion is the spin inside
  one solver step.
- **Spoon** (10.6 g, one hull): the 0.68 kg bottle rests on its bowl edge; contacts at 1.2-1.5 mm spin it
  at 170-260 rad/s about its long axis (0.5e-6 kg m^2) each tick until it flips off. Cap off: 8.2 m/s
  instead of 5.0; speculative contacts: unchanged.

Both are the pinch class itself: MuJoCo resolves an off-centre contact on a body with a tiny moment about one
axis within one step, i.e. as a spin. No contact parameter tested removes it without the NaNs of the
withdrawn impedance rule; the plan rule (masses above) keeps tasks from setting it up. The probe's push waves
are not planned, so they keep showing it (spoon 2/6, sugar packet 1 in 80 corpus waves).

### Collider census mismatches: census artefacts, no importer defect

The probe's `HULLCENSUS` measured Newton's mesh shapes only and counted non-colliding shapes. Measuring box /
sphere / capsule / cylinder shapes analytically and skipping shapes without the collide flag
(`probe.py`): office mouse 68 -> 1.35 mm (a box mouse pad and a sphere were unmeasured), dahlia 49 -> 0.04 mm
(16 boxes, 2 spheres), registry bottle 17 -> 0.01 mm (two source colliders that do not collide), registry pen
4.5 -> 0.0 mm (a box). The registry bottle's 241 wall boxes sit under a per-axis spawn scale and are turned
15 deg steps: sheared primitives, which the `spawn-normalize` branch already meshes
(`spawn_normalize.mesh_sheared_primitives`: 200 of them become convex meshes there); nothing to duplicate here.

## Perturbation acceptance — active maintainer scope (2026-11-13)

The maintainer explicitly reopened full perturbation verification on the eight active twins for
DROID/G1D/YAM after physics investigation. [Newton matrix](../Newton-Matrix.md) records the new
saved-plan runner, all active YAM profiles, seeds, exclusions and evidence. Shared transfers
previously implemented only Default and VB-POSE; VERSION 2.5.9 extends that support. Host checks
do not establish GPU acceptance. Keep the older items below until current-source evidence closes them.

## Broader acceptance still owed

Every plan changed on 2026-11-11 (per-task random streams, layout redraw, riders on the surface under their
footprint, round supports, V-VIEW from the DROID pool, nouns from the spawned asset, VSB-NOBJ out-of-domain
pool). Newton was only spot-checked along the way.

- [ ] Full twin matrix on Newton at the current HEAD: 8 non-drawer twins x 17 kinds, support probe with the
      ejection metric (`tmp/eject/probe4.py` in the maintainer's checkout; one cell per process). The last
      Newton matrices predate placement-2 (279379, 279380). Spot checks since: the box twin, 7 kinds, 0 ejected
      (280388-280411); pick_water_bottle 5 kinds x 3 seeds (281007, 281008), only the VSB-NOBJ item below.
- [ ] `--deterministic` fails on the larger twin scenes (`ValueError: Dense is unsupported for nv > 60`:
      pick_water_bottle, pick_spoon; job 281036), so a deterministic A/B of two commits is not available there.
- [ ] Perturbation gallery on Newton + OVRTX (`tooling/gallery/`, `PRESET` / asset-root options): the galleries
      the maintainer reviewed are PhysX + Kit only.
- [ ] Newton runs the registry wrappers with REALM hulls, PhysX maps each wrapper to its shipped package at
      spawn (`realm/assets/shipped.py`): decide whether Newton should also run the shipped packages, and state it.

## Physics

- [ ] **Edge kick.** A 14 g object landing on a table edge at 1 m/s leaves at 5.5-7 m/s through the arm
      (PhysX slides off). It launches the lighter fruit in pick_spoon V-SC (2 -> 7 off after placement-2).
- [ ] **pick_water_bottle VSB-NOBJ.** NaN after placement-2 (279379); with the rider rule 2 of 8 swapped mains
      ejected (a tea cup at 1.7 m/s, a small plate at 99 m/s), 1 of 8 before (279958, 279991; one seed). The
      replacement lands in the frying pan. At `8a13204`: the small plate at 95 m/s in 1 of 24 (281008).
- [x] pick_spoon V-SC plastic cup 85 m/s launch: reproduced and fixed by local box/convex seeds;
      three seeds × eight environments PASS (see active investigation above).
- [ ] **Historical thin / flat catalogue NaNs.** Old 15-object count used the invalid probe grid;
      fresh contained-placement passes supersede that count, with coupled push flags still open (see above).
      Original catalogue gate list:

- [ ] pick_spoon V-SC s1234: a plastic cup distractor leaves at 85 m/s (281007, 281008; same before and after
      the yawed-table rule).
- [ ] **G1 policy waves (2128701, before the main merge).** A world's joint state goes non-finite mid-rollout under
      trained policies (LBM and pi05, VB-POSE, 32-100 envs; 4 of 8 waves, ~1 world in a few hundred, put_fruit_on_plate
      and collect_eggs); a 32-env rerun of a failed wave was clean. Such a world now ends as a `PHYSICS_NAN` failure
      instead of aborting the wave (bimanual_eval); cause not known. After the merge it persists in large waves
      (112b424, LBM, 100-env `hdri:` waves: 3 worlds in 1,400 episodes). It was not seen in 400 Newton
      episodes run one env per wave (27dd2ae, `room:simple_room`).
- [ ] **G1 Dex1 grasps under trained policies (2026-11-13, 27dd2ae).** With Chiral's eval settings (see
      [Chiral-parity G1 policy evals](../Running-Evaluations.md#chiral-parity-g1-policy-evals)), 4 tasks x 20
      episodes, Newton + OVRTX scores below PhysX + Kit. Success % on collect_eggs / find_green_blocks /
      put_fruit_on_plate / store_camera, then the mean:

      | Policy, `BIMAN_ARM_DYNAMICS` | PhysX | Newton | Newton, `BIMAN_NEWTON_SUBSTEPS=8` |
      |---|---|---|---|
      | LBM, `nominal` | 65 / 5 / 45 / 5 = 30.0 | 45 / 5 / 20 / 5 = 18.8 | |
      | LBM, `g1d_sysid` | 55 / 20 / 55 / 10 = 35.0 | 75 / 10 / 5 / 10 = 25.0 | 65 / 10 / 20 / 20 = 28.8 |
      | LBM, `g1d_sysid_all` | 75 / 25 / 40 / 5 = 36.2 | 70 / 15 / 10 / 10 = 26.2 | |
      | pi05, `g1d_sysid` | 90 / 95 / 100 / 65 = 87.5 | 90 / 90 / 80 / 45 = 76.2 | |

      Chiral: LBM 64 / 16 / 44 / 22 = 36.5. Most of the deficit is put_fruit_on_plate. The arm step
      responses and the G1-D probe replay agree between the engines ([Bimanual](../Shared-Robots.md#arm-dynamics-validation-2026-11-13)),
      so the gap comes from grasp contact, not arm tracking. Eight MuJoCo-Warp substeps, which fixed the
      gripper profiles' slipping grasps, recover only part of it.
- [ ] **Thin / flat catalogue objects.** 15 objects go NaN under any collider rule (catalogue gate list,
      `.claude/worktrees/agent-a7007f09a0dfb6d16/tmp/collider_gpu/logs/gate_*.verdicts.json`).
- [ ] Toppled bottles sink 5-20 mm into the support after a push.
- [ ] The twin pot lid's 118 hull parts dominate the contact count.
- [ ] The twin marker topples in rotate_marker SB-VRB.
- [ ] Rare zero-norm quaternion (1 in 8) for the cupcake in pick_spoon V-SC.
- [ ] Heterogeneous waves with articulated variants (open_drawer VB-POSE, push_switch VB-MOBJ) still need
      `--num_envs 1`.
- [ ] Contact friction of the same object differs by engine (shipped mug 0.35 / 0.3 on PhysX, 0.3 on Newton;
      primitive cube 0.5 vs 1.0), found by the B-HOBJ read-back (279490, 279491). Decide which is intended.
- [ ] Catalogue gate: old 285 / 317 (277950, 277951) is superseded by corrected placement diagnostics
      above; latest canonical result is 316 / 317 with no NaNs or overflows (see 2.5.7 section).
      Sponge-f remains unqualified for the mixed push. Gate is not wired into samplers;
      generated verdict files are not committed.

## Rendering (OVRTX)

- [ ] **V-LIGHT.** The draw scales and tints the background dome on both renderers, but the renderer's ambient
      term is scaled for Kit RTX only (`realm/sim/lights.py apply_ambient_light`, `renderer == "isaacsim_rtx"`).
      Whether OVRTX has such a term is unchecked; dark draws may stay too bright. Render V-LIGHT on Newton + OVRTX
      and compare with `tmp/gallery/vlight16_a99498b/`.
- [ ] `pt` / `r` render modes were not rendered with V-LIGHT (the backdrop's emission may count there).

## Read-backs and checks that stopped at Isaac Lab's buffers

- [x] Scalar switch joint stiffness, damping, friction and effort factors now checked in native MuJoCo-Warp
      gain/bias, friction-loss and effort-range arrays, not just Isaac Lab buffers. DROID readback across
      two resets passes; frozen `eb927e9` also checks all five profiles with production CUDA graphs.
      Anchor errors are zero and no physics failures were reported. Evidence:
      `tmp/newton_integrity_20261113/switch_native_6e/` and `switch_anchor_eb/`.
- [x] **Joint velocity limits enforced on Newton as on PhysX (2026-11-15, branch `newton-velocity-limits`
      on `45e57c4`: `7096b0c` clamp, `45ed72c` joint-equality exemption, `4dba71e` authored-cap reader,
      `d80b9fc` equality scan only for a DOF over its cap).**
      Evidence: `.claude/worktrees/agent-a72ef849055e7ac72/tmp/velocity_limits/` (`summary.md`).

      **Update (2026-11-15, branch `newton-velocity-limits-2` on `ad7020e`, `f4bfe16`): mimic groups are
      capped too, and the cap is a joint-space impulse.** It supersedes the clamp and the mimic
      exemption described below.
      - *Impulse.* Each DOF over its cap gets a target speed and a generalized impulse
        (target - v) / invweight0; dv = M^-1 f with MuJoCo-Warp's factor of M from the same step
        (`smooth.solve_m`), one Jacobi pass with each DOF's effective inverse inertia, then the targeted
        DOFs are set exactly and every changed DOF's position advanced with its new speed. The parent
        chain therefore takes the reaction, as with PhysX's impulse. CPU check: a two-link chain with a
        torque on the capped child keeps the unactuated parent's generalized momentum at 4.6e-5 (a bare
        clamp: 1.67). The solves run behind a conditional graph node (`wp.capture_if`) only on ticks
        where some DOF is over its cap.
      - *Mimic groups.* A joint-equality group is capped through its leader: with leader speed v and
        each follower's coupled speed g_f*v (g_f = the equality polynomial's derivative at the leader's
        position), the leader's target is s*v, s = min(1, cap_L/|v|, cap_f/|g_f v|); the followers
        follow through the equality. Robotiq on Newton: leader **1.600 rad/s** (was 77), followers
        coupled.
      - *Arm drift, DROID warmup, uncommanded arm off its reset pose (rad):*

        | | ee_delta | joint | ee_absolute |
        |---|---|---|---|
        | PhysX | 2.5e-4 | 2.2e-5 | 0.021 |
        | Newton `ad7020e` (Robotiq uncapped) | 2.2e-4 | 3.4e-5 | 0.021 |
        | Newton, this branch | **2.1e-5** | **3.4e-5** | 0.021 |
        | Retracted: leader + followers rewritten without reaction | 0.21 | 3.3e-4 | |
        | Retracted: leader + followers as impulses | 0.044 | 5.8e-5 | 0.021 |

        Writing the followers' speeds, even as impulses, leaked momentum into the arm; why is not
        understood. Leader-only has no such leak. Cost of that choice: a Robotiq follower overshoots its
        own 10 rad/s cap transiently through the equality's give, peaking at 16.4 rad/s in the warmup
        (78 before; PhysX holds them at the leader's 1.6).
      - *Gripper target slew* (`env.py`; bimanual `_slew_targets`): with the cap, removing the DROID
        slew leaves the leader at 1.60 rad/s, the same finger trajectory and the same arm drift
        (1.4e-5 / 3.4e-5). The followers' transient peak rises from 16.4 to 24.8 rad/s. The slew is no
        longer needed to cap the leader; it is kept here, and removing it is a separate change. The
        bimanual slew was not tested.
      - *Grasps* (scripted DROID expert, Newton, seed 0): this branch and `ad7020e` agree on 5 of 5
        tasks.
        - pick_water_bottle, pick_spoon, stack_cubes and put_green_block_into_bowl are held and lifted
          about 12 cm on both. Closures match except the spoon (0.754 vs 0.641; both held).
        - put_banana_into_box fails on both with `descent_tracking_failed`, which predates this branch.
      - *Controls.* DROID joint / ee_absolute / ee_delta smokes PASS; responses are within 3e-6 / 7e-6 /
        1e-4 rad of `45e57c4`. G1D step response: arms within 4e-6, grippers with the same positions and
        rise times, effort share +-0.024. `tooling/bimanual/controller_response.py` now runs on Newton:
        `dynamic_friction` is None there, because Newton's ArticulationData has no
        `joint_dynamic_friction_coeff`.
      - *Twin-matrix slice: not run.* Every OVRTX cell on GPU 0 of allocation `295252` ended in a Vulkan
        `ERROR_DEVICE_LOST` / "GPU crash" about 25 s in (2026-11-15 04:23-04:40 UTC). It hit this branch,
        base `ad7020e` and `7096b0c` (which passed 45 of 45 at 01:00 UTC), with a fresh render cache too.
        So it is the node or GPU, not this change; the slice is owed.
      - *Step cost* (CUDA graphs of 200 `SolverMuJoCo.step`, DROID twin): +17.6 us per step (+4.4 %).
        Running both solves every tick (`62e11c4`) cost +44 us (+9.9 %).

      *How PhysX enforces it.* PhysxSchema (omni.physx 110.4) `physxJoint:maxJointVelocity`: "the solver
      will apply appropriate joint-space impulses in order to enforce the per-axis joint-velocity limit",
      for every DOF of an articulation, inside the solve with contacts, drives and mimic couplings.
      Isaac Lab writes one per-DOF value on both engines (`write_joint_velocity_limit_to_sim_index`:
      PhysX `set_dof_max_velocities`, Newton `model.joint_velocity_limit`): the authored USD cap, an
      actuator cfg's `joint_velocity_limit` (a solver clamp in Isaac Lab 3.0, unlike
      `actuator_velocity_limit`) or the B-HOBJ value. At runtime on PhysX (`get_dof_max_velocities`):
      DROID panda 1-4 2.175 rad/s, 5-7 2.61, Robotiq `finger_joint` 1.6, its five mimic followers 10; the
      rocker 5.9e36 (none). G1D (from `realm/robots/g1.py`, not read back): Dex1 fingers 0.14 m/s, waist 5.

      *Newton mechanism.* `realm/sim/newton_velocity_limit.py` wraps `SolverMuJoCo._mujoco_warp_step`
      (after the MuJoCo-Warp step, before `_update_newton_state`, so FK / `body_q` see the result). One
      kernel over (world, joint) reads `model.joint_velocity_limit` every tick (B-HOBJ writes apply
      without rebuild): a revolute, prismatic or D6 DOF faster than its limit is set to it and its `qpos`
      integrated with the limited speed (`qpos -= h * excess`, MuJoCo's semi-implicit advance). In-limit,
      NaN, free, ball and kinematic DOFs are never written. No host sync; both launchers install it
      before the first capture. MuJoCo has no velocity-limit constraint; mapping the cap to damping
      changes motion below the cap. For a DOF moving its child against a fixed parent (switch rocker,
      cabinet drawers) the clamp is exactly PhysX's joint-space impulse; in a chain PhysX's impulse
      also moves coupled DOFs through the mass matrix, the clamp does not.
      **DOFs in a MuJoCo joint equality (mimic leader and followers) are exempt** (`45ed72c`): PhysX
      solves the cap with the coupling, a post-step clamp on one side of a stiff equality does not.
      With them clamped (`7096b0c`) the Robotiq leader sat at 1.6 rad/s, the followers at 10, the
      equality rows fought the clamp every tick and pushed the uncommanded DROID arm **0.49 rad** off
      its reset pose during the `ee_delta` warmup (`test_env_smoke` FAIL on 3 of 3 tasks; 0.0002 rad on
      `45e57c4`; `diag_*_ee_delta.json`). So on Newton the Robotiq still runs uncapped (77 rad/s peak in
      warmup, as before) and only the Newton-only target slew limits it; PhysX caps it at 1.6.
      `NewtonMonitor` counts clamped ticks per DOF (`physics.velocity_limit_clamps` in a twin cell);
      `NewtonEngine.joint_evidence` checks the clamp is installed and covers the task joint
      (`checks.velocity_limit_enforced`). `twin_cell` read the authored cap through a non-existent
      `inspect_usd` and recorded every joint as `unreadable` (`4dba71e` reads it with `inspect_stage`).

      | Rocker (DROID push_switch, one env) | PhysX | Newton `45e57c4` | Newton `45ed72c` / `d80b9fc` |
      |---|---|---|---|
      | Cap 2 rad/s, torque 0.01 / 0.1 N m: peak | 2.000 / 2.000 | 4.992 / 47.7 | **2.000 / 2.000** |
      | Same, final q (stop at 0.25) | 0.2500 / 0.2500 | 0.2713 / 0.4919 | 0.2552 / 0.2773 |
      | 50 rad/s written at the cap, next tick | 0.151 | 17.88 | 1.196 |
      | No cap: torques 0.001-3 N m, kicks, press / slam | | | = `45e57c4` within run-to-run noise (no DOF clamped) |

      Same source plans, Newton `45ed72c` vs `45e57c4`:
      - DROID control smokes (`smoke` preset) joint / ee_absolute / ee_delta: PASS / PASS / PASS on both;
        per-axis responses differ by at most 1e-6 / 7e-6 / 4e-5 rad on 0.05-0.08 steps.
      - G1D step response (Newton; `controller_response.py` raises on Newton's ArticulationData, run
        from a tolerant copy `controller_response_newton.py`): every field within 1e-6.
      - Twin-matrix slice, 8 twins x Default/B-HOBJ/V-SC, DROID + G1D seed 0 (45 runnable, 3 G1D
        push_switch cells refused at plan time by visibility): **45 PASS** vs 44 PASS + 1 partial
        (`DROID/push_switch/B-HOBJ`: now `checks.velocity_limit_enforced`; on `45e57c4` partial because
        of the unreadable authored cap). 0 physics failures on both, identical peak speeds (max
        0.674 m/s), no DOF clamped in any cell (`matrix_compare.txt`).
      - Step cost, CUDA graphs of 200 `SolverMuJoCo.step` (DROID twin, 1 world, nv 32, GPU shared with
        another job, 41 alternating replays, `timing.py`): `d80b9fc` with vs without the clamp 529.6
        vs 530.1 us median, 402.2 vs 398.7 us minimum; the clamp alone 3.3-4.1 us per launch (<1 % of a
        step). `7096b0c`: 418.1 vs 417.3 us (+0.19 %). Rocker 2.000 / 2.000 and the ee_delta warmup
        (0.0002 rad) rechecked on `d80b9fc`.

      Not verified: the drawer probe (parked), PhysX-vs-Newton on a drawer, robot joints binding their
      cap in a chain (no arm joint reached its cap in any run), ball joints (none in the benchmark).
      Mimic groups: capped through the leader since `newton-velocity-limits-2` (above); followers can
      still overshoot their own cap transiently.

      History (2026-11-14), when SolverMuJoCo enforced nothing:
      Newton 1.6.1 `_src/solvers/mujoco/solver_mujoco.py:396` lists `joint_velocity_limit` as unsupported;
      :5872 leaves its conversion commented out. Lab/model arrays accept the B-HOBJ factor, the solver
      enforces nothing. Measured on the DROID push_switch twin, both engines, frozen `bf1fff7`
      (`tmp/scale_check/velocity/`, `summary.md`; probe `probe.py`, joint state after every physics tick):

      | Rocker joint (range ±0.25 rad, damping 0.002 N m s/rad) | PhysX | Newton |
      |---|---|---|
      | Velocity limit the engine holds, no cap authored in `switch.usda` | 5.9e36 rad/s (none) | 1e6 rad/s, unenforced |
      | The same at the lowest B-HOBJ factor (x e^-1) | 2.2e36 | 3.7e5, unenforced |
      | Scripted expert press, 3 mm per control step: peak joint speed | 3.6 rad/s | 3.2 rad/s |
      | Slam, 75 mm per control step (the EE controller's clamp): peak | 6.5 rad/s | 5.0 rad/s |
      | Constant joint torque 0.001 / 0.01 / 0.1 N m: peak (terminal speed is torque / damping) | 0.499 / 4.993 / 46.2 | 0.499 / 4.992 / 47.7 |
      | Limit written to 2 rad/s, torque 0.01 / 0.1 N m: peak | **2.000 / 2.000** | **4.992 / 47.7** |

      The switch authors no speed cap, so it has none on PhysX either: `max_velocity_scale` scales a bound
      at least three orders of magnitude above any speed a press, a slam or a 3 N m joint torque (100 N at
      3 cm; Newton peaks at 321 rad/s) reaches, and is a no-op on **both** engines. Below a limit the two
      engines agree within 0.03 % at 0.001-0.01 N m and 3 % at 0.1 N m, where the whole travel lasts about
      one PhysX tick (damping is the binding term).
      They differ only where a cap is authored and reached: PhysX clamps the joint speed at the cap,
      Newton runs through it.

      **Scope now implemented** (`tooling.physics.twin_checks.velocity_limit_limitations`, `a1adc45`): a task
      joint whose source asset authors no `physxJoint:maxJointVelocity` (read by `usd_inspect`) carries no
      limitation, so push_switch B-HOBJ is a full pass with `checks.velocity_limit_unauthored`; a joint
      with an authored cap, or an unreadable asset, stays **partial**. Scan of the 11 articulated
      benchmark assets, 26 joints (`scan_limits.json`): only the drawer cabinet authors one
      (`custom_assets/impact_drawer/usd/cabinet.usd`, 0.1 m/s on all five drawer joints).

      **Open before drawers are unparked.** With damping 1000 N s/m the cabinet's 0.1 m/s cap binds on
      PhysX above a 100 N pull, and at B-HOBJ's low end (cap and damping both x e^-1) above 13.5 N, well
      inside policy forces; on Newton the drawer would then move at force / damping instead. The drawer
      force-step probe (`probe_drawer.py`) was refused by the drawer park gate and has **not** run.
      Recommended: a general clamp of joint speed at the limit after each physics tick for task-object
      joints with an authored cap (PhysX's semantics; robots keep their slewed targets), accepted by the
      rocker row above reading 2.000 on Newton and by the drawer probe on both engines. Mapping the cap to
      joint damping is rejected: it changes the motion below the cap, where the engines agree today.
      Do not add an object-specific clamp or change source assets.
      Also seen in the same probe (not a velocity-limit effect): Newton's rocker stop is soft under a
      direct joint torque, ending 0.02 rad past its limit at 0.01 N m and 0.24 rad at 0.1 N m (PhysX stops
      at the limit); the scripted press reaches 0.01 rad past the stop on Newton and stays inside it on
      PhysX. **Fixed on `newton-interaction`** (cause and numbers under "Robot interaction" below).

## Shared engine (G1 / G1D / G1_unitree / YAM), either engine

- [ ] VSB-NOBJ out-of-domain pool: 808 shared-engine plan cells changed (407 refused -> ready, 42 ready ->
      refused: `BIMANUAL/cap_the_pen`, `G1_B/hang_mug_on_tree`, `G1_B/stand_mug_upright`, `UNIFOLM/prepare_fruit`)
      and were planned on the host only. Run them on GPU.
- [ ] Collider default, reset drop, thin-feature and mass rules: host tests only. Since 2026-11-15 the one mass
      rule weighs every registry object too (the 500 kg/m^3 registry override is gone); not run on GPU.
- [ ] V-LIGHT: the shared planner inherits the 0.25x-2x range; its ambient term is not scaled; nothing rendered.

## Held by the maintainer

- Newton 1.9 / Steel.
- Drawer twins and all scripted-expert work (the DROID expert solves both drawers on Newton, 279388).

## Module docstring moved out of `realm/assets/mass_rule.py` (2026-11-16)

Verbatim; the code keeps a short summary of the constraints.

```text
REALM's one mass rule: what mass an object spawns with, on both engines and at plan time (host-only).

The rule is split so that the planner (host, no pxr) and the spawn step (``realm.sim.mass.apply_mass_rule``,
on the in-memory stage, both engines and both scene builders) run the same decision on the same numbers:

* ``realm.sim.colliders.body_mass_facts`` measures, per movable rigid body of a USD asset in the asset's own
  frame at scale 1, the geometry the rule needs (closed mesh volume, convex hull volume, surface area,
  :data:`SOLID_MIN_FILL`) grouped by the material class its material bindings name, the asset's authored
  ``physics:mass`` (also where a wrapper removed the schema that carried it) and its authored density.
  ``tooling/placement/plan_masses.py`` stores those facts per plannable asset in
  ``realm/config/objects/plan_masses.yaml``; the spawn step measures them on the spawned stage.
* :func:`decide_body` turns the facts, the object's semantic hint (:func:`object_hint`: its noun, its
  catalogue category, its name) and the spawn's volume scale (the product of the per-axis scale) into one
  mass: the material class of each part (:func:`resolve_class`), the class's density over the class's volume
  basis gives the estimate, and an authored mass is kept only when it lies within
  ``PLAUSIBLE_MASS_RATIO`` of the estimate (down to :data:`PIECES_MIN_RATIO` for a body whose colliders
  are a convex decomposition, whose pieces overstate a thin wall). Pure Python: the planner
  (``realm.environments.masses``) and the spawn step call it with the same arguments.

Material classes (:data:`CLASSES`): a density (kg/m^3) and the volume it applies to:

* ``mesh``: the closed collider mesh -- a thin-walled object's shell, not its hull (a teaspoon's 2.4 cm^3 of
  steel, a wine glass's 70 cm^3 of glass). An open mesh counts as its area x the class's ``wall_m``; a
  ``sheet`` class (paper, fabric) caps a closed mesh at that too (a sealed cardboard box is modelled as a
  solid block; its mass is its walls);
* ``solid``: food, foam, wax, cork, stone: the closed mesh where it fills at least :data:`SOLID_MIN_FILL` of
  its hull, else the hull (a skin modelling a solid);
* ``contents``: filled and packaged goods (cans, bottles, jars, cartons, bags of chips, inflated balls): the
  body's convex hull at the contents' effective density. A semantic hint naming one overrides the material
  bindings (a soda can is aluminium outside, 0.33 l of liquid inside).

Resolution order for one part (:func:`resolve_class`): a ``contents`` / foam class named by the hint; the class
its material bindings name (SimReady: ``m_opaque__metal__spoon_b01``, ``frosted_glass``; several materials on
one collider: their face-weighted mean density), refined by the hint within its family (``metal`` -> aluminium for a can, ``organic`` -> baked goods for a muffin); the hint's
material word, then its noun (the last word that names one); the asset's authored density; else
:data:`DEFAULT_CLASS` (1000 kg/m^3, both engines' default). No object, task or scene names: classes come from
material words and the category nouns of the catalogue and the registry. The hint phrases (overrides and
nouns) live in ``realm/config/objects/mass_classes.yaml`` (:func:`phrase_tables`).
```

## Comments and docstrings moved out of `realm/sim/newton_*.py` (2026-11-16)

Moved verbatim by the comment diet (rule 7 of [Code-Quality-Plan](../Code-Quality-Plan.md)); the code keeps the constraint in
one line, with the line each text stood at in `ad2ce4d`. The rest of `realm/sim/` is in [Simulation-2026](Simulation-2026.md).

### `realm/sim/newton_cfg.py`

comment, line 21 at `ad2ce4d`:

```text
#: MJWarp contact / constraint capacities per world (per world in the pinned MuJoCo-Warp 3.12.0, io.py
#: put_data, so they need no scaling with ``num_envs``). Contacts past ``nconmax x worlds`` are cut by buffer
#: index (newton solvers/mujoco/kernels.py, "Number of Newton contacts ... exceeded MJWarp limit"), whichever
#: pair they belong to, and rows past njmax print "nefc overflow": either drops arbitrary constraints and can
#: blow the state up (NaN robot quaternions). The unchanged-asset catalogue's coupled reset peaks at about
#: 1.3k contacts / 2.4k rows per world, so these leave global headroom instead of per-asset exceptions.
#: Physics below these limits is unchanged. Under ``--deterministic`` the sort workspace grows with njmax
#: (see _deterministic_mjwarp_cfg_class).
```

comment, line 32 at `ad2ce4d`:

```text
#: Newton's mesh-contact reducer is ONE buffer shared by every world: ``max_triangle_pairs``
#: (CollisionPipeline default 1_000_000, newton 1.6.1 collide.py) sizes both its contact buffer and
#: its hashtable (narrow_phase.py GlobalContactReducer). A DROID world fills about 9.5k slots at
#: rest (the SimReady desk and props are meshes), so ~100 envs overflow the default: failed inserts
#: probe the whole hashtable (minutes per step) and the garbage contacts end in CUDA error 700. The
#: capacity is scaled per world above the default; at or below it the pipeline keeps Newton's defaults.
```

`set_mjwarp_model_rows` (docstring), line 49 at `ad2ce4d`:

```text
Overwrite every world's rows of the named MuJoCo-Warp model arrays after ``sim.reset()``.

Both engines' Newton contact tuning goes through here (``scene_builder.newton_contact_tuning`` /
``newton_equality_tuning`` for DROID, ``bimanual.backend.newton_contact_tuning``), each with its
own values, e.g. ``geom_solref=(0.004, 1.0), geom_solimp=(...), eq_solref=(0.004, 1.0)``. A None
value, or an array the model lacks or that has no rows (no equality constraints), is skipped.
Returns ``{name: written numpy array}`` for the arrays it changed.
```

comment, line 75 at `ad2ce4d`:

```text
#: MuJoCo (timeconst s, dampratio) and solimp of a task object's joint limits on Newton, the values every
#: contact runs at (newton_setup.NEWTON_GEOM_SOLREF / NEWTON_GEOM_SOLIMP); ``REALM_NEWTON_LIMIT_SOLREF``
#: overrides the time constant, ``off`` keeps Newton's force-space mapping.
```

`tune_newton_contacts` (docstring), line 89 at `ad2ce4d`:

```text
Every MuJoCo-Warp geom at solref ``(geom_timeconst, 1)`` and solimp :data:`NEWTON_GEOM_SOLIMP`, and with
``eq_timeconst`` every equality row at ``(eq_timeconst, 1)``: the one contact tuning of both builders
(``scene_builder.newton_contact_tuning``, ``bimanual.backend.newton_contact_tuning``), each with its own
time constants. Returns :func:`set_mjwarp_model_rows`'s written arrays.
```

`_deterministic_mjwarp_cfg_class` (docstring), line 100 at `ad2ce4d`:

```text
``MJWarpSolverCfg`` plus MuJoCo's ``jacobian`` option, pinned to ``"dense"``.

Isaac Lab forwards every solver-cfg field that ``SolverMuJoCo`` accepts (newton_manager.py:1441),
but ``MJWarpSolverCfg`` (3.0.0) does not declare ``jacobian``. Under Warp's deterministic mode
every atomic becomes a sorted record. ``auto`` picks the sparse Jacobian above 32 DoFs
(mujoco_warp io.py:181; a DROID world has 55), and its JTDAJ Hessian kernel (solver.py:3127)
reserves ``max(njmax, nv(nv+1)/2)`` records for each of ``worlds x njmax x 32`` threads: 59 M
records for two DROID worlds, a 2.4 GB sort workspace that Warp refuses (int32 array shape).
```

comment, line 119 at `ad2ce4d`:

```text
#: MuJoCo-Warp substeps per DROID physics step (1/240 s). The Robotiq linkage equalities and the pad
#: contacts run at 0.004 s (newton_setup.NEWTON_EQ_SOLREF / NEWTON_GEOM_SOLREF), which MuJoCo's refsafe
#: needs >= 2 solver steps for; at one 240 Hz step the linkage can go NaN under a pinch and grasps drop.
#: Two substeps are the minimum and cost under 10 % throughput.
#: ``REALM_NEWTON_SUBSTEPS`` overrides. The per-profile record is ``realm.config.engine.NEWTON_SUBSTEPS``.
```

`newton_substeps` (docstring), line 128 at `ad2ce4d`:

```text
MuJoCo-Warp substeps of an engine ``profile`` (``droid`` / ``shared``): ``override`` (a probe knob), else a
robot's own count (``robot``: the shared engine's mounted grippers), else the profile's record.
```

`mjwarp_overrides` (docstring), line 136 at `ad2ce4d`:

```text
Probe knob: ``REALM_MJWARP_OVERRIDES="tolerance=1e-8,cone=elliptic,impratio=3"`` sets
``MJWarpSolverCfg`` fields on top of the preset (numbers parsed, ``true``/``false`` as bools).
Unset in every benchmark run; the values in effect are printed once.
```

comment, line 145 at `ad2ce4d`:

```text
#: Newton contact refresh rate (Hz), one value for both engines. Isaac Lab runs Newton's collision
#: pipeline once per physics tick unless ``NewtonCfg.collision_decimation`` asks for more
#: (isaaclab_newton/physics/newton_manager.py:1687 ``_run_solver_substeps``, newton_manager_cfg.py:174);
#: the solver substeps in between integrate on that contact SET (depths follow the bodies, new pairs do
#: not appear). A pair is only found within the sum of its two shapes' gaps (newton
#: geometry/narrow_phase.py:215), so a prop arriving at the reset drop's 1 m/s is first seen up to
#: ``1 m/s / rate - gaps`` deep; at the shared engine's own 120 Hz tick that was deep enough for the stiff
#: contact to throw props off their supports. Both engines refresh at this rate
#: (:func:`newton_collision_decimation`); DROID's stepping is unchanged.
#: ``REALM_NEWTON_COLLIDE_HZ`` overrides (probe knob for cost / sensitivity A/B; unset in every benchmark run).
```

`newton_collision_decimation` (docstring), line 160 at `ad2ce4d`:

```text
``NewtonCfg.collision_decimation`` that refreshes contacts at ``collide_hz`` or faster: the solver
substeps between two collision passes, 0 when the pass at the top of every physics tick is enough.
``physics_hz x num_substeps`` is the solver rate both engines hold at 480 Hz. ``collide_hz`` None takes
``settings.newton_collide_hz`` (``REALM_NEWTON_COLLIDE_HZ``).
```

comment, line 174 at `ad2ce4d`:

```text
#: Newton contact detection gap (m) of every shape, one value for both engines. A pair is reported once its
#: surfaces are closer than the sum of its two shapes' gaps (newton geometry/narrow_phase.py:215,
#: sim/collide.py:213); the gap adds no force: MuJoCo-Warp activates a contact only below the summed shape
#: MARGINS (solvers/mujoco/kernels.py:173 and write_contact; mujoco_warp constraint.py ``pos = dist -
#: includemargin``), which are 0 on every shape here, so resting heights do not depend on it. As authored the
#: gap varies by source (SimReady's Newton variant 0, PhysX-offset assets 2 mm x scale, Isaac Lab's default
#: 10 mm, the robot 20 mm), so the same prop met the table early or only once overlapping depending on the
#: pair. One value for every shape removes that dependence: 2 mm per shape finds every pair 4 mm ahead, more
#: than the reset drop covers between two collision passes, and is the value SimReady authors for PhysX;
#: larger gaps change nothing further and fill the contact buffers with not-yet-touching pairs.
#: ``REALM_NEWTON_CONTACT_GAP`` overrides (``authored`` keeps what the assets say).
```

`set_newton_contact_gap` (docstring), line 189 at `ad2ce4d`:

```text
Write one detection gap (``settings.newton_contact_gap``, default :data:`NEWTON_CONTACT_GAP`) on every
shape of the assembled Newton model, after ``sim.reset()``.

The collision pipeline reads ``Model.shape_gap`` at every ``collide`` (newton sim/collide.py:2224, 2245),
so the write takes effect at the next pass; margins, geometry and solver rows are not touched. A gap of
None (``REALM_NEWTON_CONTACT_GAP=authored``) keeps the per-asset values. Returns the gap written (m) or None.
```

comment, line 205 at `ad2ce4d`:

```text
#: MuJoCo friction-to-normal impedance ratio (elliptic cones) on Newton, both engines. MuJoCo's friction rows are
#: soft constraints: under a steady load inside the friction cone a held object does not stick, it creeps at a
#: rate proportional to the load over its inertia and to the friction rows' regulariser, which impratio divides
#: (mujoco_warp constraint.py:4276, 4697). At 10 a pinched teaspoon rolled out of the pads and fell; creep
#: falls roughly in proportion to the ratio. PhysX friction is rigid (no creep).
#: ``REALM_MJWARP_OVERRIDES=impratio=10`` restores the old value (A/B).
```

comment, line 220 at `ad2ce4d`:

```text
# Elliptic friction cones (MuJoCo's advice for grasping): under pyramidal cones a held object
# chattered in the hand. REALM_MJWARP_OVERRIDES=cone=pyramidal,impratio=1 restores the old setting.
```

comment, line 225 at `ad2ce4d`:

```text
# Newton's collision pipeline, not MuJoCo's: MuJoCo reduces every mesh to one convex
# hull with a single contact per pair, so resting SimReady props crept and spun on the desk.
```

`droid_newton_fields` (docstring), line 234 at `ad2ce4d`:

```text
DROID's :func:`newton_mjwarp_cfg` keywords for a preset's ``physics_dt`` and the wave's world count:
substeps (``settings.newton_substeps``), the mesh-contact capacity and the contact refresh.
```

`newton_mjwarp_cfg` (docstring), line 246 at `ad2ce4d`:

```text
Newton + MuJoCo-Warp with Newton's collision pipeline: the DROID preset and, with the shared
engine's capacities, ``realm.sim.bimanual.backend``. ``max_triangle_pairs`` None keeps the
collision pipeline's defaults (no ``collision_cfg``). ``collision_decimation`` comes from
:func:`newton_collision_decimation` (0: one collision pass per physics tick).
```

comment, line 254 at `ad2ce4d`:

```text
# Isaac Lab 3.0.0: physics/newton_collision_cfg.py:74,130 defines this capacity;
# every other field keeps Newton's default. VERIFY-IN-CONTAINER: fresh camera acceptance.
```

### `realm/sim/newton_contact_seeds.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Interior MPR seeds for Newton 1.6.1 convex contacts (runtime only).

MPR exits its portal along the ray from an interior Minkowski seed. Using the centre of a large
thin box can select its distant side face when a small convex piece has just entered its top.
The DROID tabletop/cup reproducer reports 128.6 mm sideways penetration at a 3.6 mm vertical
impact and launches the cup at 84.7 m/s. Moving the box's interior seed below the local impact
keeps the portal near that face. Geometry, margins, mass, friction and solver parameters stay
unchanged. Convex vertex means give guaranteed interior partner points; AABB centres do not.
For an asymmetric tetrahedron, the SDK's exterior AABB seed also creates four contacts with
a separate convex cube 126 mm away. Use vertex means for every convex partner, preserving the
SDK's triangle-relative seeds and the local box seed above.

SDK: newton/_src/geometry/support_function.py:708 (centre factory), mpr.py:233 (portal seed),
narrow_phase.py:1258 (shared MPR/GJK support maps). Install before the collision pipeline exists.
```

comment, line 42 at `ad2ce4d`:

```text
# A port of realm.sim.newton_math.local_box_interior (the NumPy reference the tests compare against).
# All coordinates stay strictly inside the box. Even when the partner centre is inside
# a thin face, put the seed deeper along that axis instead of reverting to the far origin.
```

`install_newton_contact_seeds` (docstring), line 59 at `ad2ce4d`:

```text
Use valid convex interior seeds and local box seeds, once per process.

VERIFY-IN-CONTAINER: the generalized convex path has CPU collision regressions;
current-source GPU scene acceptance remains pending.
```

comment, line 85 at `ad2ce4d`:

```text
# SDK support_function.py:749-760; keep its primitive centres and triangle
# adjustment, but never use a convex AABB centre as an interior point.
```

### `realm/sim/newton_convex_depth.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Deep convex/convex penetrations in Newton 1.6.1: keep the shallowest face axis (runtime only).

MPR (newton/_src/geometry/mpr.py:188) reports the penetration along the ray from its interior seed to the
origin: the portal it exits through, not the minimum translation that separates the shapes. For two thin
hull pieces (a convex decomposition of a plate, a glass, a can) whose seeds sit side by side, that ray is
nearly horizontal. On the wine-flute / big-plate impact the same state gives normal (1, 0, 0) at 14.3 mm and
(-1, 0, 0) at 3.8 mm for pieces that overlap 2-3 mm vertically; the 37 g plate leaves at 1.7 m/s in that one
tick. Generated thin pieces overlapping 0.5-8 mm: 5 of 281 pairs read more than 1.25x the exact
separating-axis depth (worst 2.8x).

:func:`install_newton_convex_depth` post-processes MPR's result for two convex hulls (or boxes): when MPR
reports more than :data:`MIN_DEPTH`, the overlap of the two shapes along every face normal of either shape
(both signs) is measured with the shapes' own support functions; when one is below :data:`GAIN` times MPR's
depth, that axis, its depth and its witness replace MPR's. Each candidate is a true separating translation,
so the result is never deeper than a valid one; edge-edge axes are not searched, so MPR's own answer is kept
where it is the best. Resting contacts (shallower than MIN_DEPTH), every other shape type, geometry,
margins, mass, friction and solver parameters are unchanged; the multi-contact manifold is then built along
the corrected normal by the SDK as before. ``refined_core`` is a port of ``realm.sim.newton_math.face_axis_depth``.

SDK: collision_convex.py:122 (``create_solve_convex_multi_contact``), narrow_phase.py:1259 (split MPR
kernel) both build MPR through ``create_solve_mpr``; mpr.py:469 exposes the core they call. Install before
the collision pipeline exists.
```

`install_newton_convex_depth` (docstring), line 137 at `ad2ce4d`:

```text
Refine deep MPR results of hull pairs along face axes, once per process.
``REALM_NEWTON_CONVEX_DEPTH=off`` (``EngineSettings.newton_convex_depth``) keeps MPR's own answer (A/B).
```

### `realm/sim/newton_depth_cap.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Bounded penetration recovery for Newton + MuJoCo-Warp contacts (runtime only).

MuJoCo's contact row asks for the reference acceleration ``-k imp r - b v`` (mujoco_warp
constraint.py ``_efc_row``): the stiffness term turns penetration ``r`` into separation speed at about
``k r dt`` per solver step, whatever caused the penetration. Newton refreshes contacts at 240 Hz and a
pair is first seen up to ``v / 240 Hz - gap`` deep; a light body spun by an impact sweeps 7-15 mm into its
neighbour between two refreshes (a 10.6 g spoon under a falling bottle: 0.6 mm, then 7.2 and 10.2 mm in
the next two ticks), and that depth is returned as metres per second of separation, which spins it
further. PhysX bounds the same recovery per body (``maxDepenetrationVelocity``).

:func:`install_newton_depth_cap` registers an in-graph callback that runs before every solver substep
(isaaclab_newton physics/newton_manager.py ``_state_force_callbacks``) and moves the second contact point
of every Newton contact deeper than :data:`DEPTH_CAP` out along the contact normal to that depth, so the
solver sees at most ``DEPTH_CAP`` of penetration. The approach-velocity term ``b v`` (no energy gain) and
every contact shallower than the cap -- resting, stacked and grasped contacts, below 1.2 mm in the
stack tests -- are unchanged. Geometry, normals, friction and solver parameters stay as they are.
``REALM_NEWTON_DEPTH_CAP`` (metres, or ``off``) overrides.
```

comment, line 24 at `ad2ce4d`:

```text
# DEPTH_CAP (warp-free, realm/config/engine.py): the contact detection gap, i.e. what a prop arriving at
# 1 m/s can reach between two 240 Hz refreshes beyond the gap. Re-exported for callers of this module.
```

`install_newton_depth_cap` (docstring), line 92 at `ad2ce4d`:

```text
Register the cap before every solver initialisation (callbacks are cleared with each scene and must
exist before CUDA graph capture), once per process.
```

### `realm/sim/newton_free_body.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Restore MuJoCo 3.12's implicitfast gyroscopic solve for standalone free bodies.

The installed MuJoCo-Warp forward.implicit omits native MuJoCo's local unsymmetric free-body
solve. A contact-free 1.9 g body at 200 rad/s gains >3500x its energy in 0.21 s at 480 Hz.
The native solve stays stable. Use the same independent 6x6 velocity block, including COM
and inertial-frame offsets; articulated trees retain the existing symmetric solve.

Algorithm: MuJoCo 3.12.0 engine_forward.c:1743 and engine_derivative.c:716-907,
https://github.com/google-deepmind/mujoco/tree/3.12.0/src/engine (Apache-2.0).
Installed MuJoCo-Warp: _src/forward.py:579-620. Install before CUDA graph capture.
```

### `realm/sim/newton_manifold.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Narrow contact patches in Newton 1.6.1 convex contact manifolds (runtime only).

Newton builds a convex/convex manifold from five support points per shape, queried along the contact
normal tilted by 2 degrees (newton/_src/geometry/multicontact.py:852-889), clips the two polygons and
writes up to four of the clipped vertices. Neighbouring support points and clipped vertices are
welded with ``EPS = 1e-5`` (:28), but every comparison is against a *squared* length (:603, :610,
:640, :644): the effective weld radius is sqrt(1e-5) m = 3.16 mm, not the 10 um "zero-length edge"
its docstrings describe.

A contact patch narrower than 3.16 mm therefore loses its width. For a thin or finely tessellated
round hull lying on a flat face (marker, pen, bottle on its side) the surviving points form one
segment along the body. Its end points come from the tilted queries, so they sit on the flank the
first query leans towards (-tangent_a), not under the body: on the twin marker the mean lever arm of
the manifold is -0.26 mm against +0.07 mm for the exact lowest vertices. That offset is a constant
rolling torque. The marker accelerates at 0.14 m/s^2 on a level counter, and regular 48- to 128-gon
prisms of the same size put down at rest all roll away. A segment also reports parallel projector
planes (:224-234), for which the SDK drops the exact MPR/GJK witness (:39, :937); retaining that
witness alone leaves the biased end points in place (48-gon: 17 of 64 still roll more than 5 cm).

:func:`install_newton_manifold_patches` makes two changes, both inside the SDK's own algorithm:

* Points are welded at :data:`MANIFOLD_WELD_DISTANCE`. The value is above the 20 um rectangle the SDK
  substitutes for a segment before clipping (:423-446), so edge contacts still collapse to two
  points, and below any collider feature the hull builders resolve.
* The weld also kept every triangle that orients a shape's support plane (:142-164) at least
  3.16 mm wide. Without it, three support points 0.5 mm apart tilt the fitted plane past the SDK's
  2 degree limit (:906) and the whole manifold is replaced by the single witness: a flat-bottomed
  hull then lands on one off-centre vertex. :func:`support_plane_tracker` restores that guard
  explicitly: only triangles at least :data:`SUPPORT_PLANE_MIN_WIDTH` wide define a face; a thinner
  support set is oriented as the SDK orients a segment (:224-234), along its longest chord from the
  first point, and keeps all its points.

Patches wider than 3.16 mm, i.e. every face contact that was already represented, are unchanged.
Geometry, margins, mass, friction and solver parameters stay unchanged. Install before the collision
pipeline exists: Warp reads both module globals when it builds the narrow-phase kernels.
```

`support_plane_tracker` (docstring), line 56 at `ad2ce4d`:

```text
SDK multicontact.py:142-164 with a width guard; ``previous_point`` is the farthest point so far.
A port of ``realm.sim.newton_math.support_plane``.
```

### `realm/sim/newton_math.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
NumPy statements of the Newton runtime patches' math, and their host-side decisions (no Warp, no Newton).

The Warp kernels and functions in realm/sim/newton_{depth_cap,convex_depth,contact_seeds,manifold,
velocity_limit}.py are direct ports of the references here; tests launch them on CPU Warp against these
functions (tests/test_newton_*.py), and test the references themselves on the host. The decisions
(:func:`velocity_limit_covered`, :func:`monitor_report`) are what the runtime modules call, on numpy arrays
read from the model.
```

comment, line 15 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# transforms (Warp's convention: position then quaternion xyzw)
# ------------------------------------------------------------------------------------------------
```

comment, line 42 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# newton_depth_cap.cap_contact_depth
# ------------------------------------------------------------------------------------------------
```

`cap_contact_depth` (docstring), line 49 at `ad2ce4d`:

```text
The depth cap: a contact whose separation along n (less the radii) is below ``-cap`` gets its second point
moved out along n to exactly ``-cap``, in body 1's frame; every other contact is untouched. Returns the new
``point1`` (a copy).
```

comment, line 66 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# newton_convex_depth (the refined MPR core)
# ------------------------------------------------------------------------------------------------
```

`face_axis_depth` (docstring), line 81 at `ad2ce4d`:

```text
The refinement for two convex vertex sets in one frame: ``(depth, axis)`` of the face normal of either shape
(both signs) with the least overlap ``max_A(u) - min_B(u)``, when MPR reported more than ``min_depth`` and
that overlap is below ``gain`` x MPR's depth; else ``(mpr_depth, None)``.
```

comment, line 94 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# newton_contact_seeds.local_box_interior
# ------------------------------------------------------------------------------------------------
```

`local_box_interior` (docstring), line 100 at `ad2ce4d`:

```text
MPR's interior seed in a box (half extents ``half``) for a partner centre ``partner`` in the box frame:
strictly inside, level with the partner except along the axis of the face nearest it, where it sits at the
box centre (half-way down when the partner is centred on that axis).
```

comment, line 116 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# newton_manifold.support_plane_tracker
# ------------------------------------------------------------------------------------------------
```

`support_plane` (docstring), line 122 at `ad2ce4d`:

```text
(normal, area^2) the tracked support plane ends at after ``points`` in order: the largest triangle
(``points[0]``, the farthest point so far, the current one) at least ``min_width`` in its smallest altitude.
A zero normal: no triangle was wide enough (a segment).
```

comment, line 144 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# newton_velocity_limit
# ------------------------------------------------------------------------------------------------
```

`velocity_targets` (docstring), line 161 at `ad2ce4d`:

```text
One world of ``newton_velocity_limit._targets``: ``(target, marked, impulse, clamped newton DOFs)``.

``eq_rows`` are the world's ACTIVE joint equalities as (follower joint, leader joint, poly coefficients c[0..4]);
``mode`` the index of the mimic mode in ``MIMIC_MODES`` (0 leader, 1 exempt, 2 group). A slide / hinge joint
that is no equality follower and is over its cap, or a leader whose group breaks a cap, gets the target
s*v, s = min(1, cap / |v|, cap_f / |g_f v|) with g_f = d poly / dx at the leader's displacement; in
``group`` mode its followers are targeted at their coupled speeds too.
```

`velocity_limit_covered` (docstring), line 213 at `ad2ce4d`:

```text
Whether the velocity-limit kernels cap a Newton joint with MuJoCo DOFs ``dofs``.

``capped_joint``: a revolute / prismatic / D6 joint with MuJoCo coordinates and a dynamic child;
``eq_rows``: the model's joint equalities (follower joint, leader joint or -1); ``dof_address[j]`` a MuJoCo
joint's first DOF; ``exempt``: mimic groups are not capped. Not covered: a DOF tied to a constant (no
leader), a follower that leads another group (chained mimics) or its followers, or a mimic member when
groups are exempt.
```

comment, line 236 at `ad2ce4d`:

```text
# ------------------------------------------------------------------------------------------------
# newton_monitor.NewtonMonitor.result
# ------------------------------------------------------------------------------------------------
```

`monitor_report` (docstring), line 246 at `ad2ce4d`:

```text
The monitor's verdict from its read-back arrays: peak object speed, DOFs clamped at their velocity limit
(and on how many ticks), bodies overlapping at the first monitored step (deepest contact each), and the
bodies that went non-finite or exceeded :data:`MONITOR_PEAK_MPS`.
```

### `realm/sim/newton_midphase.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Newton's mesh-vs-convex midphase at a block width Warp's cooperative BVH query can hold.

Newton 1.6.1 finds the triangles of a triangle-mesh shape that a convex shape (box, hull, ...) may
touch with Warp's cooperative tile query: ``narrow_phase.py narrow_phase_find_mesh_triangle_overlaps_kernel``
-> ``collision_core.py mesh_vs_convex_midphase`` -> ``wp.tile_mesh_query_aabb``, one thread block per
mesh pair, ``NarrowPhase.tile_size_mesh_convex`` lanes wide (256 on CUDA, 128 with heightfields).
The block shares one traversal stack of a fixed 2048 node slots (Warp 1.17.0 ``native/tile_mesh.h``,
``stack_capacity = 64 * BVH_QUERY_STACK_SIZE``). Each pass pops up to one node per lane and pushes
both children of every overlapping inner node; a push past the capacity is dropped but the stack
counter still advances, so the following pops read past the stack and traverse garbage node
indices: CUDA error 700 ("illegal memory access"), reported asynchronously at the next host sync.

The stack grows by about one block width per BVH level while the query box covers most of the mesh,
which happens when a dense triangle-mesh body lies on a large box or hull (a slight tilt makes the
box's AABB in the mesh frame swallow the whole body). With 256 lanes a BVH deeper than about 15 levels
below the 8-level fan-out overflows (a fully covered 327,680-triangle icosphere crashes the 256-lane
query; 32, 64 and 128 lanes return every triangle exactly once). SimReady props swapped in as raw
triangle meshes reach that size (see wiki/Known-Issues.md).

:func:`newton_bounded_mesh_queries` caps the width at :data:`realm.config.engine.MESH_CONVEX_LANES`: the stack then
grows by 64 slots per level and holds BVHs about 36 levels deep, more than the 32-entry stack of
Warp's ordinary per-thread queries. Every candidate triangle is still an exact AABB test, so the
triangle set is unchanged; only how many nodes one pass expands, and the order the triangle pairs
are written in, differ (that order is already nondeterministic without ``--deterministic``).
``REALM_NEWTON_MESH_CONVEX_LANES`` overrides the cap (``0`` keeps Newton's width, for A/B probes).
```

`newton_bounded_mesh_queries` (docstring), line 38 at `ad2ce4d`:

```text
Make every Newton ``NarrowPhase`` (``narrow_phase_cls``, default ``newton.geometry.NarrowPhase``)
built in this process use at most ``settings.newton_mesh_convex_lanes`` lanes for its mesh-vs-convex
midphase; installed once per process, before the collision pipeline exists.
```

### `realm/sim/newton_monitor.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Read-only GPU physics diagnostics, recorded inside production CUDA graphs when enabled.

Newton 1.6.1 SolverMuJoCo.step(state_in, state_out, ...), solver_mujoco.py:4157.
The monitor queues GPU reductions after each solver integration. No host read or synchronization
occurs inside capture, and no force, pose, velocity or solver parameter is changed. It also attaches
the per-DOF counter the joint velocity clamp (realm.sim.newton_velocity_limit) increments.
```

comment, line 15 at `ad2ce4d`:

```text
#: An object whose height fell this far below its spawn height [m] is off its support: its speed no
#: longer counts as a peak.
```

`_spawn_contacts` (docstring), line 53 at `ad2ce4d`:

```text
Deepest penetration of every body in the contact set of the FIRST monitored solver step.

Newton 1.6.1 geometry/differentiable_contacts.py:56,89: signed gap = dot(n, p1 - p0) - margins,
points body-local; a positive depth here is overlap. Only reads the state and the contacts.
```

comment, line 85 at `ad2ce4d`:

```text
# Robot tracking is separate from freely moving object speeds; every body's state
# still receives the finite/quaternion gate, including the robot and fixed mechanisms.
```

comment, line 96 at `ad2ce4d`:

```text
# Ticks each DOF's speed was clamped at its velocity limit (realm.sim.newton_velocity_limit);
# the solver keeps the array after close because captured graphs hold its address.
```

### `realm/sim/newton_pad_friction.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Gripper pads as contact patches on Newton: torsional and rolling friction on the finger colliders (runtime only).

MuJoCo's default contact (condim 3) is a point with sliding friction only. Two pads that each touch a held
object at one point (a teaspoon handle's hull edge between the Dex1 fingers: one contact per finger)
form a hinge about the pinch axis, and a point on a pad's lower edge (the Robotiq pads on a curved spoon's hull)
is a pivot about the axis along the pad: nothing resists either turn but the contact elsewhere. A real pad
presses a patch, which resists both, and PhysX's patch friction does (the spoon lifts without turning). The robot's two finger links (the definition's ``finger_links`` on DROID,
the first two ``hand_links`` per side on the shared engine) get MuJoCo condim 6 instead: friction about the
contact normal (torsional) and about the two tangent axes (rolling), each bounded by its coefficient x normal
force, so a coefficient is the radius of the patch it stands for.

:data:`PAD_TORSION_M` / :data:`PAD_ROLLING_M`: 5 mm, MuJoCo's default torsional coefficient, unmeasured like the
swappable grippers' ``pad_torsion`` (realm/config/robots/grippers/grippers.yaml). A collider that already
authors a higher condim keeps it (the swappable grippers' pads, parked on Newton). Nothing else changes:
geometry, masses, sliding friction, solref / solimp and every non-finger shape.

Applied to the Newton model before ``SolverMuJoCo`` converts it (``mujoco:condim`` custom attribute and
``shape_material_mu_torsional`` / ``shape_material_mu_rolling``, newton 1.6.1 solver_mujoco.py:1077, 6493-6514):
MuJoCo-Warp sizes its constraint rows from the largest condim at ``put_model`` (mujoco_warp io.py:471-481), so
the value cannot be raised on the built solver. The Robotiq colliders are USD instance proxies, so authoring
``mjc:condim`` on the stage reaches none of them. ``REALM_NEWTON_PAD_FRICTION=off`` keeps the point contacts (A/B).
```

`pad_rows` (docstring), line 61 at `ad2ce4d`:

```text
The per-shape ``condim`` / torsional / rolling rows with the pad ``shapes`` raised to at least
:data:`PAD_CONDIM` / :data:`PAD_TORSION_M` / :data:`PAD_ROLLING_M` (new arrays; a higher value is kept).
```

`apply_pad_friction` (docstring), line 73 at `ad2ce4d`:

```text
Author condim 6 and the pad coefficients (:func:`pad_rows`) on ``links``' shapes of a finalized Newton
model; returns the count.
```

`install_newton_pad_friction` (docstring), line 89 at `ad2ce4d`:

```text
Wrap ``SolverMuJoCo.__init__`` once per process to apply :func:`apply_pad_friction` to the registered links;
``settings`` None reads ``REALM_NEWTON_PAD_FRICTION`` at each solver build.
```

comment, line 112 at `ad2ce4d`:

```text
#: MuJoCo impedance of a pad contact (solimp). MuJoCo's soft contact settles at a penetration of about
#: F (1 - d) / (d k m): proportional to the squeeze over the held body's mass (k = 1 / timeconst^2, the
#: timeconst held at two solver steps by refsafe). The global (0.95, 0.99, 1 mm) can leave a light held body a
#: thin hull's whole flank deep in each finger, where a finger edge on the hull's top corner flips the
#: separating normal and ejects the body. dmax 0.999 with a 0.2 mm width settles at about 0.19 mm. A pad pair
#: takes the pad's values through MuJoCo's solmix (:data:`PAD_SOLMIX` against the default 1): friction and condim
#: still follow the pair's usual rules.
#: Off by default: at this stiffness a pad that reaches a heavier object 1-2 mm deep between two contact refreshes
#: pushes back with kilonewtons for a step, and with material-density masses the pinch already sits well under a
#: millimetre at the global values. ``REALM_NEWTON_PAD_SOLIMP=on`` applies it (A/B).
```

`apply_pad_impedance` (docstring), line 134 at `ad2ce4d`:

```text
Write :data:`PAD_SOLIMP` / :data:`PAD_SOLMIX` on the pad geoms of the built solver (after the global contact
tuning, which writes every geom's solimp) when ``REALM_NEWTON_PAD_SOLIMP=on`` (default
:data:`PAD_IMPEDANCE_DEFAULT`). Returns the number of pad geoms.
```

### `realm/sim/newton_setup.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Newton (MuJoCo-Warp) model setup around ``sim.reset()``: one sequence for both builders.

``before_reset(pad_links)`` names the finger links whose colliders become pad patches
(:mod:`realm.sim.newton_pad_friction`, read when ``sim.reset()`` builds the solver). ``after_reset(tuning)``
then writes, in order, on the built solver: the equality rows (the Robotiq / Dex1 mimic linkages), every geom's
contact solref / solimp with the pads' impedance on top (:func:`realm.sim.presets.tune_newton_contacts`), a mounted
gripper's pad contacts, and the contact detection gap (:func:`realm.sim.presets.set_newton_contact_gap`).

What to write is decided by the pure :func:`droid_tuning` (DROID: ``REALM_NEWTON_EQ_SOLREF`` /
``REALM_NEWTON_GEOM_SOLREF``) and :func:`shared_tuning` (the shared engine: its knobs and mounted gripper), each
returning a :class:`NewtonTuning`; the adapters only write it. Host-importable: isaaclab_newton is imported inside
the adapters.
```

comment, line 25 at `ad2ce4d`:

```text
#: MuJoCo time constant (s) of the Robotiq 2F-85 mimic equality rows on DROID Newton; ``REALM_NEWTON_EQ_SOLREF``
#: overrides it (``off`` keeps MuJoCo's default 0.02 s). At 0.02 s the coupled knuckles and inner fingers lag
#: finger_joint by over 0.1 rad while closing; at 0.004 s they track within a few times PhysX's mimic error.
#: The shared engine's Dex1 rows take ``BimanualKnobs.newton_eq_solref`` (also 0.004 s).
```

comment, line 30 at `ad2ce4d`:

```text
#: MuJoCo contact time constant (s) for every geom on Newton, both engines (DROID: ``REALM_NEWTON_GEOM_SOLREF``
#: overrides, ``off`` keeps MuJoCo's default 0.02 s). With softer contacts gripper pads sink into held objects
#: and squeeze them out, so grasps that lift on PhysX never lift. Needs >= 2 solver steps per time constant
#: (refsafe: presets.DROID_NEWTON_SUBSTEPS, bimanual.backend.NEWTON_SUBSTEPS) and the slewed gripper targets,
#: or a released object is flung off the plate. ``realm.sim.newton_cfg.NEWTON_LIMIT_SOLREF`` uses the same value.
```

`shared_tuning` (docstring), line 72 at `ad2ce4d`:

```text
The shared engine's tuning: every geom at :data:`NEWTON_GEOM_SOLREF`; with ``knobs.newton_finger_mimic`` the
Dex1 equality rows at ``knobs.newton_eq_solref``; a mounted ``gripper``'s pad contacts at its own
``pad_solref`` (none set leaves them), ``REALM_GRIPPER_PAD_SOLREF`` / ``REALM_GRIPPER_PAD_FRICTION`` overriding.
```

`gripper_pad_column` (docstring), line 100 at `ad2ce4d`:

```text
``rows`` (every world's per-geom rows of ``width`` values) with column 0 set to ``value`` on the ``pads``
(one world's geom mask, tiled over the worlds); written in place and returned.
```

### `realm/sim/newton_velocity_limit.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Enforce every joint's velocity limit on Newton the way PhysX enforces ``maxJointVelocity``.

PhysX (omni.physx 110.4, PhysxSchema ``physxJoint:maxJointVelocity``): "The solver will apply
appropriate joint-space impulses in order to enforce the per-axis joint-velocity limit", for every
DOF of an articulation. Isaac Lab writes the same per-DOF value on both engines
(``write_joint_velocity_limit_to_sim_index``: PhysX ``set_dof_max_velocities``, Newton
``model.joint_velocity_limit``): the authored USD cap (Newton's importer converts deg/s to rad/s),
an actuator cfg's ``joint_velocity_limit``, or B-HOBJ's scaled value. SolverMuJoCo ignores it
(Newton 1.6.1 solver_mujoco.py:396; MuJoCo has no velocity-limit constraint).

Here, after every MuJoCo-Warp integration and before Newton reads the state back, every scalar DOF
(revolute, prismatic, D6 axis) faster than its limit gets a target speed: its limit. A MuJoCo
joint-equality (mimic) group is capped through its leader: with leader speed v and each follower's
coupled speed g_f*v (g_f = d poly / dx at the leader's position, the equality's own gearing), the
leader's target is s*v with s = min(1, cap_L/|v|, cap_f/|g_f v|), so no member's coupled speed breaks
its cap; the followers follow through the equality itself. The change is applied as a joint-space
impulse, PhysX's semantics: generalized impulses f_i = (target_i - v_i) / invweight0_i, dv = M^-1 f
with MuJoCo-Warp's factor of M from this step (smooth.solve_m), so the parent chain takes the reaction; one Jacobi pass
rescales f by each DOF's effective inverse inertia dv_i / f_i and solves again; the targeted DOFs are
then set exactly. Every changed DOF's position is advanced with its new speed (MuJoCo's semi-implicit
``qpos += h*qvel``). Clamping leader and followers separately makes the equality fight the clamp and
drags the arm off its pose; a leader-only impulse does not, at the price of a follower exceeding its own
cap transiently through the equality's softness. With no DOF over its limit the impulse is zero and the state is untouched
(bit-identical); the solves and the apply sit behind a conditional graph node (``wp.capture_if``) and
run only on ticks where some DOF is over its cap. Graph-safe, no host read.

Install before the solver is built / before the first CUDA capture (realm.sim.launcher).
```

comment, line 48 at `ad2ce4d`:

```text
#: Jacobi passes after the first M^-1 solve (each one more solve_m); the remaining residual on the
#: targeted DOFs is set without reaction.
```

`_targets` (docstring), line 72 at `ad2ce4d`:

```text
One thread per (world, MuJoCo joint): an independent slide/hinge joint over its cap, or the
leader of a joint-equality group (follower y = obj1, leader x = obj2, y - y0 = poly(x - x0), as
mujoco_warp constraint._equality_joint) whose group breaks a cap. Only the leader is targeted, at
s*v with s from every member's cap on its coupled speed; the followers follow through the equality.
A port of ``realm.sim.newton_math.velocity_targets`` (one world).
```

`_apply` (docstring), line 142 at `ad2ce4d`:

```text
qvel += M^-1 f, then the targeted DOFs exactly at their targets; slide/hinge positions advanced
with the new speed. A DOF with no change is never written.
```

`_refine` (docstring), line 164 at `ad2ce4d`:

```text
One Jacobi pass on the targeted DOFs: the residual target - (v + dv), divided by each DOF's
effective inverse inertia dv/f from the last solve (cross-coupling between targeted DOFs left to
the next pass).
```

comment, line 188 at `ad2ce4d`:

```text
#: How a joint-equality (mimic) group is capped (``REALM_NEWTON_VLIMIT_MIMIC`` overrides, A/B; the modes and
#: the default live in realm/config/engine.py, ``EngineSettings.newton_vlimit_mimic``):
#:
#:   leader  the leader alone takes the impulse, the followers follow through the equality (the default). The
#:           impulse slows only the leader's own subtree, so a Robotiq closes slightly lopsided and a pinched
#:           thin object can turn as the late pad lands.
#:   exempt  groups not capped here (the env still slews the leader's target at its cap): mirrored close.
#:   group   leader and followers targeted at their coupled speeds: mirrored, but the followers' impulses push
#:           the arm off its pose.
```

`limit_joint_velocities` (docstring), line 205 at `ad2ce4d`:

```text
Targets, M^-1 impulse and apply over MuJoCo-Warp's post-integration ``qpos`` / ``qvel`` (all worlds).

``solver.realm_velocity_clamps`` (int32, one per Newton DOF), when a diagnostic attached it,
counts the ticks each DOF was capped; production passes none.
```

`install_newton_velocity_limits` (docstring), line 245 at `ad2ce4d`:

```text
Wrap ``SolverMuJoCo._mujoco_warp_step`` (solver_mujoco.py:4152; called by ``step`` between the
MuJoCo-Warp step and ``_update_newton_state``) once per process. Only the GPU (MuJoCo-Warp) path.
```

`covered` (docstring), line 277 at `ad2ce4d`:

```text
Whether the kernels' rules cap Newton joint ``joint`` (host read; never inside capture): a revolute,
prismatic or D6 joint with MuJoCo coordinates and a dynamic child, either on its own or as the leader
or a follower of a joint-equality group (unless groups are exempt, :data:`MIMIC_MODE`). Not covered: a DOF
tied to a constant (no leader), or a follower that leads another group (chained mimics). The rules:
``newton_math.velocity_limit_covered``.
```

### `realm/sim/newton_world_layout.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The shape layout that makes a slot's Newton variants structurally identical (:mod:`realm.sim.newton_worlds`), on
plain values: shape categories, the common layout, each variant's padding and order.
```

comment, line 7 at `ad2ce4d`:

```text
#: Edge of the padding shapes (m). A colliding mesh dummy in the template world becomes a MuJoCo
#: mesh geom, which MuJoCo refuses below ~1e-15 m^3; a 1 cm tetrahedron is 1.7e-7 m^3.
```

comment, line 12 at `ad2ce4d`:

```text
#: Per-shape list attributes of ``newton.ModelBuilder`` (Newton 1.6.1 builder.py __init__); any other
#: ``shape_*`` list of shape-count length fails the reorder loudly rather than going out of sync.
```

`uniform_layout` (docstring), line 33 at `ad2ce4d`:

```text
[(category, count)]: every category in order of first appearance over the variants
(``categories``: one list of shape categories per variant), each as often as in the variant
with the most.
```

`layout_order` (docstring), line 42 at `ad2ce4d`:

```text
New-to-old shape order of one variant once it holds every shape of ``layout`` (its own
``categories`` plus the padding appended after them): its shapes of each category in their
original order, the category's padding after them.
```

`variant_plan` (docstring), line 66 at `ad2ce4d`:

```text
``{source: (padding categories, new-to-old shape order)}`` for the variants of one slot (``categories``:
``{source: [shape category, ...]}``) whose shapes are not already in the common layout; a variant already in
layout order is left out (untouched).
```

### `realm/sim/newton_world_shapes.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Newton builder edits that give a slot's variants one shape layout (:mod:`realm.sim.newton_worlds`): padding
shapes added and shapes reordered in each variant's source builder (Newton and Warp, no Isaac Lab).
```

`uniform_variant_shapes` (docstring), line 66 at `ad2ce4d`:

```text
Give the source builders of one slot's variants (``{source path: ModelBuilder}``) the same
shape layout, in place; ``{source path: old -> new shape index}`` for the builders reordered.
Each variant must be one rigid body (a slot holds RigidObjects).
```

### `realm/sim/newton_worlds.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Structurally identical Newton worlds for waves whose envs hold different object variants.

A heterogeneous DROID wave puts the per-env variants of its movable objects into shared slot
entities (:func:`realm.sim.layout.merge_view_variants`), so every world has the same bodies. Their
colliders still differ: each variant's convex decomposition has its own number of pieces, and
SimReady assets mix triangle meshes, hulls and visual meshes. Newton needs more than equal bodies:

- ``newton/_src/utils/selection.py`` (``ArticulationView``) requires equal shape counts per
  articulation and uniform shape strides between worlds ("Articulations are not identical",
  "Non-uniform strides between worlds are not supported");
- ``SolverMuJoCo._validate_model_for_separate_worlds`` requires equal shape counts AND equal shape
  types at every position, because MuJoCo-Warp runs one MuJoCo model for all worlds;
- the MuJoCo model is built from the template world's colliding shapes, and world ``w``'s shape at
  position ``k`` is mapped to the template's geom ``k`` (kernels.py ``update_shape_mappings_kernel``),
  so a shape that collides in world ``w`` must collide at the same position in the template, or its
  Newton contacts have no MuJoCo geom to land on.

:func:`realm.sim.newton_world_shapes.uniform_variant_shapes` therefore gives every variant of a slot the same shape layout: per
category (geometry type, collides, site), in a fixed order, as many shapes as the variant with the
most. Missing shapes are padded with 1 cm massless dummies at the body origin in ``collision_group``
0, which Newton's broad phase never pairs (broad_phase_common.py ``test_group_pair``); a padded
colliding category keeps its collide flag so the template's geom layout stays the same. Contacts come
from Newton's collision pipeline (REALM runs ``use_mujoco_contacts=False``), so the dummies never touch
anything and add no mass. Shapes are reordered into the category layout inside each variant's own
source builder before Isaac Lab replicates it; plans, RNG, the physics of homogeneous waves and PhysX
are untouched.

Installed by :func:`newton_uniform_worlds` around Isaac Lab's ``replicate_builder_mapping``
(isaaclab_newton/cloner/replicate.py), where the variants' source builders exist but are not yet
composed into worlds. The layout decisions on plain values are :mod:`realm.sim.newton_world_layout`, the
builder edits :mod:`realm.sim.newton_world_shapes` (``uniform_variant_shapes`` is there).
```

`variant_groups` (docstring), line 44 at `ad2ce4d`:

```text
Source paths that clone to the same per-env path in different world prototypes, i.e. the
variants of one slot entity; only groups of two or more built sources.
```

`newton_uniform_worlds` (docstring), line 59 at `ad2ce4d`:

```text
Wrap Isaac Lab's Newton ``replicate_builder_mapping`` so the variants of every slot share one
shape layout before they are composed into worlds; installed once per process. ``settings`` None reads
``REALM_NEWTON_UNIFORM_WORLDS`` at each replication.
```
