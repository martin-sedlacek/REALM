<!-- Archived verbatim from wiki/Status.md at a72e430 (2026-11-15). Only relative link targets were rewritten for this directory. -->

> **Archive.** Dated GPU validation log, handovers and decisions of 2026-11-07 to 2026-11-15, moved out of Status. The live page is [Status](../Status.md). This snapshot is history: commits, jobs and numbers are as recorded at the time and may be superseded.

# Status

**Newton + OVRTX validated (2026-11-15, `1f5bc21`).** Twin matrix, seed 0, all 5 profiles x 17 perturbations:
**651 PASS, 0 FAIL, 0 review** of 651 runnable cells; 3,083 objects, **0 off support, 0 sunk, 0 nonfinite**,
peak object speed 1.17 m/s (V-SC settle). Two DROID cells (`put_banana_into_box` V-SC, `rotate_mug` S-MO)
segfaulted once mid-run (numpy / Warp, no verdict) and passed on rerun; the crashed attempts are kept
in `tmp/newton_matrix_final/infra_segfaults/`. Output: `tmp/newton_matrix_final/` (scripts `prepare.sh`,
`worker.sh`). One-task Newton gallery (`put_green_block_into_bowl`, 17 kinds x 5 examples): 17/17 ok, 0 flagged
(`tmp/gallery_newton_1f5bc21/`). Newton work merges straight into `main`; `newton-integrity` is retired.

What brought Newton to this state (all on `main`, details in [Newton TODO](../Newton-TODO.md)):
manifold weld tolerance, 240 Hz contact refresh, 2 cm reset drop, 2 mm contact gap, MPR depth refinement and a
2 mm depth cap, sheared collider bake, spawn normaliser, plan rules (separate solids, robot clearance,
light bodies), rest poses, joint velocity limits (mimic groups through the leader), task-object joint-limit
solref, impratio 1000 with condim-6 finger pads (no friction creep in grasps), one material-density **mass rule
for both engines** (`realm/assets/mass_rule.py`; PhysX masses changed by maintainer decision, not
GPU-revalidated on PhysX), a **10 mm** Newton hull/decomposition threshold (PhysX stays at 15 mm; the
teaspoon's collider now follows its shape, pinch excess 21.5 -> 2.4 mm), clear-glass build-time material rule,
V-BG room work lights. Grippers (YUBI / Specialist) stay parked on Newton; experts are parked.

V-AUG (2026-11-15, `42b4c25`, maintainer decision): magnitudes no longer near "no change": |sigma| 1.0-2.5 px
(blur or sharpen), brightness gain 1.2-1.6x up or down; directions stay a coin flip; RNG order unchanged.

Speed (2026-11-15, `1f5bc21`, one L40S each, 16 envs x 800 steps, second run of two so the render cache is
warm; `tmp/profile/l40s_1f5bc21/`), env-steps/s whole run / excluding build and reset:

| profile | PhysX + Kit | Newton + OVRTX | Newton / PhysX (excl.) |
|---|---|---|---|
| DROID | 134.6 / 171.8 | 106.6 / 176.2 | 1.03x |
| G1D | 182.3 / 220.4 | 182.0 / 413.7 | 1.88x |
| YAM crank bimanual | 196.8 / 242.7 | 174.6 / 387.3 | 1.60x |

Newton steps faster (G1D physics+render 16 s vs 47 s) but builds slower (33-37 s vs 11-15 s). DROID on Newton is
held back by its control phase: 48 s (3.5 ms per call) vs PhysX 8.8 s, physics itself 14 vs 52 s.

Current handover: 2026-11-12, the `verification-takeover` work integrated into `main`, including the
shipped-category split, sampling rules, semantic caches and drawer execution gate. Historical GPU
sections retain their original source states.
Update this page when an item changes state; acceptance needs printed verdicts and complete evidence
([Verification](../Verification-Protocol.md)). Original REALM parity remains open
([Benchmark parity](../Benchmark-Parity.md)).

## V-BG room work light — 2026-11-14

Maintainer request: add lights to V-BG rooms where metal renders black (branch `room-lights`,
`b98287b`). **Cause:** all four rooms have a ceiling over the table, so no dome or distant light
reaches it on either engine. This covers the room domes, DROID's stage dome, and the shared engine's
studio dome and key light. What the table receives from each room's switched-on local lights (direct
irradiance, `backgrounds.room_irradiance`):

| room | value |
|---|---|
| simple_room | 2179 |
| warehouse | 5920 |
| office | 0.15 |
| hospital | 0.000003 |

The office's 113 ceiling lights are authored invisible, and the hospital's four lights sit in vending
machines more than 20 m away. Office and hospital were therefore lit by the ambient term alone (Kit
`ambientLightIntensity`, OVRTX `rt:ambientLight`). Metal does not reflect that term.

**Rule:** a room below 2000 gets one local disk light that makes up the difference: radius 1 m, 1.6 m
over the work centre, facing down. The work centre is DROID's spawn-box centre or the shared engine's
table centre. Code spawns the light at scene build on both engines from the same cfg; no asset file
changes. With the target at 2000, simple_room and the warehouse get no light, and office and hospital
get radiance 2287. V-LIGHT scales the light's intensity and sets its colour. Details:
[Tasks and perturbations](../Tasks-and-Perturbations.md).

**Before/after** (`d2da38a` vs `b98287b`): the same seed-0 saved V-BG plans with the room replaced,
4 rooms x 6 cells (DROID pick_spoon, pick_water_bottle, put_green_block_into_bowl; G1D pick_spoon,
pick_water_bottle; YAM pick_spoon), PhysX + Kit and Newton + OVRTX, 96 renders, all ok. Each entry
is the mean scene luma of the fixed camera / the luma of the metal objects' projected boxes:

| room | Kit before | Kit after | OVRTX before | OVRTX after |
|---|---|---|---|---|
| office | 93.5 / 52.5 | 124.5 / 111.1 | 95.3 / 57.4 | 124.2 / 109.8 |
| hospital | 74.9 / 50.6 | 112.1 / 114.1 | 74.8 / 54.0 | 109.6 / 111.5 |
| warehouse | 122.3 / 160.5 | 122.3 / 160.1 | 119.6 / 157.6 | 119.6 / 157.6 |
| simple_room | 139.4 / 120.3 | 139.4 / 120.3 | 143.6 / 123.1 | 143.5 / 122.9 |

- **Soda can:** DROID 12-17 rose to 73-78, about simple_room's 78-84. On G1D and YAM, 38-81 rose to
  135-151.
- **Rooms with no work light:** these images match the old ones to within renderer noise.
- **Render cost:** no measurable change. The median OVRTX render step in office and hospital was
  111-116 ms before and 111-113 ms after; paired differences are within +-25 ms of noise.

V-LIGHT draws of x0.25 (warm) and x2 (cool) were injected into the office plans. The work light
follows the draw:

- DROID scene luma: before 51-126 on Kit and 53-127 on OVRTX; after 59-144 and 60-145.
- G1D on Kit: no visible change across the draw before (100.6 at x0.25, x1 and x2). The shared
  engine's studio lights are blocked by the ceiling, and its Kit ambient term is not scaled. After:
  113-161.

The warehouse's own authored lights do not follow the draw: x0.25 to x2 gives 106-120. This is
unchanged and is a known limit.

Not verified:

- Seeds other than 0.
- Other twins.
- The remaining YAM profiles.
- The cost of a whole V-BG cell.

Evidence and contact sheets: `tmp/room_lights/` in the `room-lights` worktree (`README.txt`).

## Same-plan PhysX reference for the Newton matrix — partial (2026-11-14)

The twin cell runs a saved plan on either preset with the same checks (`tooling/physics/twin_engines.py`;
no change under `realm/`). PhysX + Kit executed the Newton matrix's own seed-0 plans for seven kinds:
DROID 54 of 54 cells, G1D 41 of 49. Per object against Newton (553 objects): 0 off support and 0
nonfinite on both; displacement from plan p90 1.4 cm on both; the VB-MOBJ slab tips on both, and
diagnostics show the reset drop tips it (2 mm: Newton stands 4 of 4, PhysX 2 of 4). One PhysX cell
exceeds the 1.5 m/s near-spawn gate (1.62 m/s, the object stays); on G1D PhysX the same swapped-in
object leaves its pan, on Newton it does not. 15 G1D PhysX `fail` verdicts are a read-back defect of
the first run, fixed in `e17c7dd`, not rerun. Seeds 1234 / 2026, eight G1D cells, YAM and ten kinds
were not run on PhysX. Numbers, limits and evidence: [Newton matrix](Newton-Matrix-2026.md#same-plan-physx-reference-2026-11-14-partial).

## G1D / Chiral policy comparison — investigated (2026-11-13)

Reported `collect_eggs` SR 68% → 39%, `find_green_blocks` 16% → 23%. Both transferred task YAMLs
and referenced registry entries match Chiral. Current G1D's identified drive values match Chiral
on the host and in native PhysX readbacks; a direct same-command probe differs by at most
0.000624 rad on the arms. The largest measured control difference is the gripper: REALM caps
0.14 m/s versus Chiral 0.1875, closes/reopens one 30 Hz policy step later, and differs by up to
0.218 normalized opening. Receiver collider processing, default waist constraint, egg placement
scoring and default camera resolution also differ. Four probes and all eight camera-view pairs
reviewed; no policy checkpoint SR was reproduced and no controller/asset changes were made.
Details, sources, evidence and causal limits: [Chiral G1D parity](../Chiral-G1D-Parity.md).

Development preference updated: reuse a persistent L40S allocation for sequential interactive
debugging instead of many one-off batches. Allocation and replay progress are tracked below.
Georgy's branch remains separate and was inspected read-only.

## Newton perturbation matrix — active (2026-11-13)

Maintainer expanded acceptance to all settings on the eight active twins for DROID, G1D and YAM.
VERSION **2.5.9** extends shared twin transfers beyond Default/VB-POSE, preserving DROID's sampled
objects, prompts and draw order. V-AUG/B-HOBJ payloads, head-rig V-VIEW, authored V-LIGHT and drawn
V-BG rooms are wired for verification. The matrix includes all three active YAM profiles, 17 settings
and three seeds: **2040 requested, 1995 runnable, 30 declared incompatible and 15 verb opt-outs**.
Physics monitoring runs inside the production CUDA graph; sensor images, cooked collision-support
bounds and native readbacks accompany each saved plan. No full pass is claimed.

Prototype GPU checks at `230049d`: Default, V-AUG, V-VIEW, V-LIGHT and B-HOBJ **5/5 PASS per profile**
(DROID, G1D and three YAM profiles). A warehouse V-BG diagnostic completed its physics and image
checks but caught a native OVRTX interpreter-exit cleanup hang. Frozen worker source **`6e053bf`**
publishes durable verdicts inside the launcher and exits the isolated process, following the shared
launcher's existing lifecycle. This fixes evidence loss; it does not claim to fix OVRTX shutdown.
Its DROID warehouse check **PASS**, production CUDA graph enabled, solver timestep 1/480 s, 56.51 s
wall time. Other profile checks and the full current-source matrix are in progress.

Persistent H200 allocations **284293** (one GPU) and **284672** (four GPUs) reuse node-local caches;
H200-06 had idle capacity while L40S 284249 was queued, so that request was cancelled. Each profile
has a separate worker/report directory. Full manifest: `tmp/newton_matrix_6e053bf/` (exact input
plans from `230049d`, guarded by runtime and plan-builder hashes; execution evidence is fresh).
Focused lifecycle/report tests: **23 PASS**; earlier transfer tests **117 PASS**; actual Warp CPU
monitor/cooked-bounds checks **2 PASS**. Scope, commands and evidence: [Newton matrix](../Newton-Matrix.md).

Sequential 2.5.8 G1D/crank YAM contact checks passed, eight environments each. The mixed sponge
context still fails, about 7.3 m/s; an exact-model native MuJoCo replay from a contact-free state
before impact also ejects at 7.274 m/s. The context remains unqualified, with no source asset edits
or bespoke physics patch.

### Expanded native verification — `eb927e9`

Frozen **`eb927e9`** corrects fixed-object verification using physical root topology and checks
articulated B-HOBJ in MuJoCo-Warp's own arrays. All five switch probes report zero anchor error and
no physics failures; their verdict was **partial** (enforced since 2026-11-15, `newton-velocity-limits`), because SolverMuJoCo does not enforce joint
velocity limits. Matching the Lab/model property buffer alone no longer counts as full support.
The switch inherits a 1,000,000 rad/s default; no authored asset cap or source asset was changed.
Native gains/friction/effort readbacks and two-reset stability are confirmed. Full fidelity remains
open ([Newton TODO](Newton-TODO-2026.md#read-backs-and-checks-that-stopped-at-isaac-labs-buffers)).

The current matrix is **`tmp/newton_matrix_eb927e9/`**, running on the same persistent allocations.
Its worker order checks Default across all eight scenes, then physical/structural settings, seed 0
before the other seeds. Earlier `6e053bf` campaigns remain preserved as pilot evidence; no older
execution verdict is relabelled under the new verification fingerprint. Runtime and plan-builder
hashes are unchanged. The interrupted cold DROID startup and two successful exact-plan diagnostic
reruns are retained in `default_stall_6e/` and `default_stall_worker_cache_6e/`; no causal renderer
fix was established. Every cell now has a periodic traceback watchdog. Host focused checks:
**141 PASS** (117 transfer + 24 verifier); full host check at `6e053bf`: **73 groups PASS**.

**Newly exposed scene failures:** `rotate_marker` Default loses its main object off the counter on
all five profiles, below the old 1.5 m/s speed-only gate. Shared `pick_spoon` Default also loses the
half-apple distractor. These are review failures, not passes; generic contact/placement investigation
is active, with no asset-specific pose, mass or collider edits. Existing PhysX gallery is inspected
read-only. Geometry fingerprints for the matrix's 129 resolved USD paths were captured using the
existing collider-gate hash under `tmp/newton_integrity_20261113/matrix_asset_fingerprints/`.

## Newton physics integrity — 2.5.8 checkpoint (2026-11-13)

Newton branch VERSION **2.5.8** adds a generalized convex interior-seed fix. GPU cup regression
**PASS** (`283079`, eight environments, 72 tracked objects, no failures, peak 1.141 m/s).
Mixed sponge and shared-embodiment acceptance remain **pending**: the runner mistakenly used the
isolated sponge list, its four-asset guard stopped execution, and the allocation later expired.
That isolated replay passes but does not exercise the failing contact pair. The list is corrected;
one replacement persistent L40S allocation `284249` is requested for the remaining sequential checks.
Evidence: `tmp/newton_integrity_20261113/convex_2_5_8/` and `convex_2_5_8_remaining/`.
The SDK's AABB centre can
lie outside an asymmetric hull: its actual CPU collision pipeline reports four penetrating
contacts for convex shapes separated by 126 mm. Vertex-mean seeds correct the signed separation.
Both cached and uncached MPR paths had 812 false overlaps in a 30,000-position exact-SAT sweep
(29,996 samples outside the tolerance band); the fix has zero, and removes 110 excessive shallow
penetration estimates. Actual CPU manifolds, transformed/reversed pairs, cached centres and
triangle policy: **16 tests PASS**. This does not establish that the mixed sponge failure is fixed.
Host `make check`: **72 groups PASS**; complete logs and native JUnit are in the evidence directory.
Details, evidence and owed GPU commands: [Newton TODO](Newton-TODO-2026.md#convex-interior-seeds--258-candidate).

The accepted **2.5.7** GPU baseline contains three general fixes, with no object-name or scene
exceptions and no edits to source asset files:

- Local interior box/convex contact seeds remove the reproduced 84.7 m/s cup launch caused by a
  false 128.6 mm sideways penetration at a shallow tabletop impact.
- Standalone free-body gyroscopic integration now follows native MuJoCo 3.12's local unsymmetric
  solve. The installed Warp path's contact-free energy runaway is removed; articulated trees keep
  their existing solve. Native-reference tests cover centred/offset COM, rotated inertia and damping.
- Shared Newton buffers are now 4096 constraint rows / 2048 contacts per world. The catalogue
  reset reached 2406 rows / 1315 contacts and corrupted states at the old 1200/800 limits.
  Contact laws, mass, friction, geometry, object choices, poses and RNG are unchanged; VERSION advances.

Current GPU evidence:

| Check | Result |
|---|---|
| Catalogue, fixed protocol v7, source `bfc077b`, jobs `282984`–`282991` | **316 / 317 PASS**, 80 mixed waves, no NaNs, crashes, buffer exhaustion or final support penetration |
| All eight non-drawer Default twins, eight environments each, `283043`–`283050` | **64 / 64 environment-cases PASS**, peaks ≤ 1.172 m/s |
| Spoon clutter, 16 environments, `282979` | PASS, peak 1.201 m/s |
| G1D / crank YAM shared contact checks, eight environments each, `282980`–`282981` | PASS |
| GPU versus native integration, three cases × four worlds × 480 steps, `283038` | PASS, maximum relative velocity error 0.000119 |
| Deliberately exhausted probe buffers, `282983` | Correctly stops and marks all four candidates **inconclusive**, not incompatible |

The corpus comprises **216 movable SimReady packages and 101 registry assets**, not the full
2677-package inventory. Canonical per-asset JSON/CSV, geometry hashes, companions, settings,
source manifest and raw evidence are in `tmp/newton_integrity_20261113/qualification_bfc077b/`.
The reproducible report command is recorded in [Newton TODO](../Newton-TODO.md).
Reports reject mixed settings, missing chunks and silently overwritten failures. Gate caches bind
physics version and test settings and are reused only for isolated tests.

**Remaining physics limits:** `cleaning_sponge_f01` passes alone but ejects at 13.14 m/s when the
3.6845 kg spray can lands on it in the mixed push. It remains unqualified for that contact context;
no asset edit or special-case physics patch has been added. The archived plate-in-pan plan still
exceeds the conservative 1.5 m/s gate (~3.1 m/s); the historical 97 m/s failure is not reproduced.
No contact hardening or mass tuning was adopted. Compatibility is bounded by the recorded tests,
not a universal claim that Newton is issue-free. Sampling does not yet consume the gate.

Host checks: `make check` **71 groups PASS**, followed by focused qualification/report checks
**16 PASS, 2 optional skips**, native USD cache tests **3 PASS**, and full Ruff PASS; the report group is registered in the suite.
Details and exact sources are in [Newton TODO](../Newton-TODO.md). The PhysX frozen tag and runtime
remain unchanged. Newton work is merged into `main`; the `newton-integrity` branch is retired.

## PhysX + Kit frozen: camera review and profile complete (2026-11-13)

2.5.4 replaces relative render scaling with fixed small sensor dimensions and `--full-res`:
DROID external/wrist and YAM head 320 × 180; YAM wrists and G1D head/wrists 320 × 240.
Native sizes remain in source calibration; full-res restores DROID/YAM head 1280 × 720,
YAM wrists 960 × 720 and G1D 640 × 480. Relative CLI scaling is removed and the old environment
variable is explicitly refused. Plans intentionally change camera dimensions and VERSION;
poses, geometry, RNG consumption, control and policy-adapter resizing remain unchanged.
Each shared camera starts from its own native dimensions before transforming all four pixel
intrinsics. This also prevents a resized earlier camera from contaminating a later view.
Kit retains native DLAA; OVRTX uses native AA for the small presets. Gallery overview sizes
remain explicitly authored; native sensor examples can be requested with `--full-res`.

Host checks: **293 passed, 1 skipped** (camera projection, planner and evaluation CLI); Ruff PASS.

PhysX + Kit camera review PASS, source `ede63bf`, jobs `282496`–`282501` on H200-02:
two scenes (green block and thin spoon), DROID/G1D/crank YAM, small and native captures.
All **22 paired views** reviewed (18 policy sensors plus four unchanged task-scene views).
Framing and visible object identities are preserved. At 224 × 224 with the policy's bilinear
resize/padding, sensor PSNR is 35.6–40.9 dB and mean absolute error 1.12–2.11 / 255.
These JPEG-based comparisons include compression/render noise and do not establish trained-policy
success equivalence. Kit warns that DLAA raises its internal input size for 320 × 180; delivered
images have the requested dimensions. Evidence: `tmp/gallery/camera_presets_20261113/`, with
`index.html`, six comparison sheets, native/small verdicts/plans, `comparison.json`, `review.json`
and `source.json`. Existing supported-gallery images remain the full-resolution captures.

PhysX + Kit profiles complete, source `ede63bf`, jobs `282542` / `282549` / `282550`:
16 environments × 800 control steps, horizon 16, two on-demand capture passes per query, no video.
DROID green-block twin: **170.8 env-steps/s** excluding build/reset/artifacts (122.4 whole).
G1D fruit-on-plate: **185.3** (146.0 whole); crank YAM fruit-on-plate: **113.7** (94.7 whole).
All 48 episodes reached 800 steps; `realm check-run --repeats 16` PASS for all three artifact sets.
Evidence: `tmp/profile/physx_kit_20261113/`; full settings, scene differences and phase timing in
[Profile](../Profile.md#frozen-physx--kit-baseline-2026-11-13). Cold process startup is outside those
elapsed timers; unsynchronized phase buckets are not isolated GPU timings.

**Maintainer freeze:** PhysX + Kit is done for the current scope, excluding parked drawers,
scripted experts, G1 and trained-policy acceptance. Preserve this accepted behavior during Newton
fixes. Active priority is Newton physics integrity: collider geometry, mass/inertia, contacts,
penetration, ejections and NaNs; perturbation compatibility is not the current focus.

## DROID overhead task light removed — complete (2026-11-13)

Maintainer requested removing the extra `light_over_table` disk. Removed from all ten generated
twin stage configs and from the generator, preserving all other YAML fields and the existing dome.
All eight active DROID overview images and three green-block native camera examples were
rerendered and visually reviewed for both `index.html` and `index_compact.html`. Shared embodiment
images are reused. All nine saved DROID plans differ only by removal of the disk; every index
image link resolves. Source `470851d`, frozen `REALM_v2_wt_droid_panorama_light`, H200 jobs
`282291`–`282295`, all complete. Evidence: gallery verdicts, plans, `source.json`, `review.json`
and `review/DROID_panorama_only.jpg` in `tmp/gallery/supported_default_20261112/`.
Planner checks: **235 passed, 1 skipped**; Ruff PASS. No gallery jobs remain running.
This intentionally changes lighting/serialized light specs; geometry, cameras and control are
unchanged. VERSION remains parked per maintainer direction. No broad physics or solver sweep.

## Compact gallery and DROID desk orientation — complete (2026-11-12)

Maintainer requested rotating the mounting desk 90° with the arm at the short edge near a T-leg.
The source asset dimensions remain unchanged; the desk centre is now 0.4 m behind the mount and
its front edge remains 0.10 m ahead. The calibrated arm pose is unchanged. 10 focused host checks PASS.

`index_compact.html` is alongside `index.html` in `tmp/gallery/supported_default_20261112/`,
showing only DROID, G1D and YAM_crank_bimanual. Existing shared overview images are reused.
All eight DROID overviews refreshed and visually reviewed. The compact page contains **24 task
overviews plus 11 original camera examples** from the green-block task: DROID external_0,
external_1 and wrist (1280 × 720); G1D head/left wrist/right wrist/task scene (640 × 480);
crank YAM head (1280 × 720), wrists (960 × 720) and task scene (640 × 480).
Camera examples retain original configured poses and resolutions; original camera plans were
checked against fresh Default plans, and every HTML image link resolves. DROID's eight overview
plans are unchanged. All updated overviews and camera images visually reviewed.

Source `d448a9d`, frozen `REALM_v2_wt_gallery_native_views`, H200 overview jobs `282245`–`282248`
and camera jobs `282249`–`282251`, all complete. Reused shared overview images retain source
`340edb7`; manifests record the revisions. Evidence: `camera_views/*.json`, native plans and JPEGs,
`review.json`, and `review/{DROID_rotated,camera_*}.jpg` in the gallery.
No additional physics/controller sweep was run for this desk pose and gallery-only change.
The maintainer accepts floor/furniture clipping; no related TODO remains.

## Fresh supported Default gallery complete (2026-11-12)

**40/40 new images rendered and visually reviewed**: eight active tasks × DROID, G1D,
YAM, YAM_bimanual and YAM_crank_bimanual. No G1 profiles, drawers, perturbation sweep or expert
execution. Gallery: `tmp/gallery/supported_default_20261112/index.html`; 1280 × 960 JPEGs,
per-cell plans/verdicts, `source.json` and `review.json`. DROID includes the separate black desk.

Sources: DROID `ec57a4a` (banana job `282171`, other tasks array `282173_0–6`); G1D and YAM
`340edb7` (jobs `282167`–`282170`, whose code is unaffected by the DROID-only desk fix).
All sources remain in their frozen worktrees. Available H200 capacity was used. No gallery jobs
remain running. The maintainer accepts the existing floor/furniture clipping; it is not a TODO.
This is scene-image acceptance, not trained-policy or solver validation.

Sync the new gallery:

```sh
rsync -avz --partial --progress \
  sedlam56@login01.clara.ciirc.cvut.cz:/mnt/home_lustre/sedlam56/projects/REALM_v2/tmp/gallery/supported_default_20261112/ \
  ./realm-gallery/
```

## DROID mounting desk — complete (2026-11-12)

Maintainer requested a black table below DROID as separate scene furniture. The scene builder
now always spawns installed SimReady `desk_a01` with a black material, replacing the legacy
column and honoring twin stages that disabled that column. Its 0.65 × 1.0 m footprint is offset
0.4 m behind the base, rotated 90° so the mount is at the short edge near a T-leg support, supporting the full measured Franka mounting foot. Height is fitted
between the visible floor and the existing arm mount; the banana panorama's raised floor is
accounted for. Robot poses, source USDs, serialized plans, seeded sampling and task objects are
unchanged. This is deterministic scene infrastructure, excluded from perturbation sampling.
The desk uses static asset colliders with rigid-body simulation disabled. VERSION remains parked.

10 focused host checks PASS. PhysX **3 tasks × 2 environments PASS**, source `ec57a4a`, job
`282172`, including the banana raised-floor scene, static-body flags in every clone, mount-height
agreement, reset/step/teardown/rebuild. Evidence:
`tmp/gallery/droid_mounting_desk/smoke-fixed-282172.out`. The first desk trials fell through the
raised visual floor because rigid-body fragments skipped instanced geometry. The final spawner
makes the mesh editable for its black material and disables body dynamics before cloning;
source USD bytes are preserved, with static geometry using the normal scene collider rules. All eight Default DROID desk images reviewed.
The scene change consumes no RNG; all eight DROID plans equal the earlier gallery plans.
Newton remains unchecked; owed: `python -u tests/test_env_smoke.py --sim_preset newton --viz none
--num_envs 2 --no_render --steps 5` through the standard container wrapper.
Source asset: `nvidia/simready-assets`, package `desk_a01`, CC-BY-4.0, already catalogued with
extent `[0.802, 1.802, 0.7592]` m measured by `realm.assets.usd_inspect`.

## Supported embodiments and parked G1 work (2026-11-12)

Current supported embodiment families: **DROID, YAM and G1D**. Custom `G1`, `G1_unitree` and
`G1_unitree_native` are parked after the asset/profile consolidation. Keep their original assets,
code and existing evidence, but do not start new tuning, solver, render or validation sweeps
without explicit reopening. Controller/gravity/calibration differences and proper task-level
acceptance are future work in [Long-term TODOs](../Long-Term-TODO.md). G1D remains supported with
its identified dynamics; this parking does not include G1D. Registry entries are retained for
compatibility, while CLI help, validator metadata and the current gallery distinguish support scope.

## Expert solvers parked; Default embodiment gallery complete (2026-11-12)

The maintainer parked scripted expert grasping/motion planning as long-term work. Jobs 282025–282030
were stopped; partial results and all frozen sources remain preserved. Do not resume expert sweeps
without an explicit request. See [Long-term TODOs](../Long-Term-TODO.md) and the expert history (`wiki/Expert-Solvers.md` on branch `wip-experts`).

Earlier supported gallery (before the mounting desk refresh above): eight active twins × DROID, G1D, YAM, YAM_bimanual and
YAM_crank_bimanual (**40/40 Default images**). The original 48-image collection also contained
now-parked G1; those eight images remain historical evidence and are excluded from the current view.
No expert actions, perturbation sweep or drawer execution is part of this render.

**Original 48/48 images rendered and visually reviewed**, initial source `6682bc6`, PhysX + Kit, jobs
282099–282104. Gallery: `tmp/gallery/embodiments_default_overview/index.html`; each image
is a 1280 × 960 settled overview with its recorded plan. Experts remain parked in
[Long-term TODOs](../Long-Term-TODO.md). These jobs used available H200 capacity after the earlier
L40S queue wait. Maintainer scheduling preference: use available H200 capacity rather than wait;
if both H200 and L40S require queueing, prefer L40S. No gallery jobs remain running.

## One active G1D asset across profiles (2026-11-12)

Maintainer requested one asset per robot. All G1D profiles now load the unchanged, pinned
`g1d_waist.usd` articulated asset. `G1D` and `G1D_g1dsort` retain 16 policy actions and servo-hold
`torso_Joint` at zero using the existing waist drive (KP 200, KD 10, 30 N m limit). `G1D_waist`
retains its 17th policy-controlled waist action and the same drive. Reset explicitly sets held
waists to zero; subsequent targets preserve that default without adding a policy action.
The base remains fixed. Provenance records the shared asset and waist mode. The original fixed
USD is retained only as pinned upstream source; it is no longer selected by any runtime profile.

Arm and hand frames at zero waist are identical between the two original USDs. No USD bytes,
arm sys-ID values, payloads or calibrations were changed. A servo-held waist is compliant and
can yield at its torque limit, unlike a fixed constraint. A single extra simulated DOF is present
in the 16-action profiles. This intentionally changes their dynamics; VERSION remains parked.
159 focused host tests PASS (including the support-scope regression); 22 CPU USD structure/topology
tests PASS. **All three PhysX step-response and readback checks PASS**, source `adba4de`, H200
jobs `282154`–`282156`. The held-waist maximum during arm step probes was **0.746° for G1D**
and **0.554° for G1D_g1dsort**, both under the 1° gate; the 17-action waist tracks its command.
Readback verifies the unchanged identified arm parameters and both payload bodies for each profile,
plus waist gains/effort limit. Evidence: `tmp/g1d_unified/{source,readback}.json`, per-profile
`G1D*.json` and `slurm-28215{4,5,6}.out`. Command per profile: `python -u
tooling/bimanual/controller_response.py step --robot PROFILE --sim_preset physx --viz none
--out /logs/PROFILE.json`. No verification jobs remain running. Newton held-waist response remains
unchecked; owed command: the same G1D step command with `--sim_preset newton`.
This does not establish task-level success or real-hardware agreement.

## G1D identified dynamics enabled (2026-11-12)

Maintainer corrected the target to **G1D**. Custom G1 is restored to its previous nominal dynamics;
`G1_unitree` and `G1_unitree_native` remain unchanged. All G1D profiles now use Chiral `554fb5e`'s
full seven-joint armature and static/dynamic/viscous friction fit on both arms. The associated
wrist-camera payload adds 0.5022 kg per Dex1 base link, accounting for the gripper mass correction
already in the asset. COM and inertia are combined using the parallel-axis theorem, with right
payload y mirrored. Mass edits are authored on the spawn prototype before cloning; pinned USD
bytes, gains, finger settings, delay and fixed-base/gravity settings are unchanged.

G1D plan/journal provenance records the fit, joint indices and payload; RNG, poses and candidate
selection are unchanged. VERSION remains parked per maintainer direction. Existing gallery images
predate this dynamics change; expert sweeps remain parked. Earlier G1 probe jobs were stopped
(one startup device-loss failure, one stopped on the maintainer correction).

159 focused host tests PASS. CPU USD payload check PASS: only the two Dex1 base-link physics
prims change, with expected mass, COM and full inertia (`tmp/g1d_sysid/payload_usd.json`).
G1D PhysX step-response **PASS**, source `8057fb2`, H200 job `282134`, printed
`PASSED -- G1D step response recorded`. Readback **PASS** on all 14 arm joints (gains,
armature, static/dynamic/viscous friction) and both payload bodies (mass, COM, full link-frame
inertia). Evidence: `tmp/g1d_sysid/{source,response,readback}.json` and `slurm-282134.out`.
Command: `python -u tooling/bimanual/controller_response.py step --robot G1D --sim_preset physx
--viz none --out /logs/response.json` through the standard container wrapper. This is simulator
application/response evidence; hardware fit validation and Newton response remain open.
No verification jobs remain running.

## G1 identity and original appearance (2026-11-12)

Maintainer requested removing the temporary fake-leg implementation. G1 again loads the original
Chiral `g1s.usd` appearance, including its stand. The overlay modules and leg-specific tests were
removed; no source USD bytes were modified. The historical G1 gallery images were restored from the original `6682bc6` renders before
parking; G1 is now excluded from the supported gallery. Earlier leg renders remain ignored
historical evidence, not active code. For a full-body robot with legs select `G1_unitree` or
`G1_unitree_native`. Both remain fixed-base.

G1 is Chiral's hybrid of G1D body/base and native G1 arm chains, from pinned Unitree ROS sources;
its nominal dynamics are retained. A fresh Chiral clone at `554fb5e` confirmed 119 shared asset
files byte-identical. See [provenance](../Shared-Robots.md#chiral-provenance-and-dynamics-gap-2026-11-12).

## Accepted: PhysX + Kit non-drawer DROID twins (2026-11-12)

**Maintainer decision: close the current PhysX + Kit phase and merge to main, without additional
validation runs.** The eight non-drawer REALM10 twins are accepted for this phase using the earlier
PhysX/shipped-asset evidence, existing controller/render acceptance, the completed host checks and
the targeted sampling/gallery checks below. Category filters do not require repeating unaffected
physics, controller, rendering or perturbation validation. Receiver selection/posture was checked
where it changed. This is acceptance of the current scope, not a claim that every seed/asset/checkpoint
combination has been exercised.

The two DROID drawer tasks remain parked and execution-gated. Newton work, catalogue expansion,
shared-task language curation, trained-policy evaluation and original-paper parity are separate
future scope and do not block closure of this PhysX + Kit phase. Do not launch additional validation
for this merge; future checks should follow the scope of a new requested change.

## DROID drawer execution parked (2026-11-12)

`open_drawer` / `close_drawer` (task IDs 8 / 9) are explicitly disabled with `NotImplementedError`
on every preset. `realm/environments/availability.py` contains the gate and the TODO for a future
accepted, explicit unpark. Both evaluation CLIs and the Python API reject normal drawer selections
before simulator startup/import; `RealmEnv` construction and scene reuse also reject drawer task types,
including renamed/serialized plans. There is no runtime opt-in bypass. The other embodiments' drawer
and cabinet tasks are unaffected. Configs, task IDs, offline plans and semantic caches are retained;
planning-matrix readiness is not permission to execute these tasks. Gallery lists them as parked.

Verification: 41 focused CLI/controller tests PASS; `uv run make check` **68/68 host groups PASS**,
with a fresh strict report PASS (`tmp/drawer-gate-tests.log`, `tmp/drawer-gate-check.log`,
`tmp/drawer-gate-strict.log`, `tmp/suite/results.{json,xml}`). This guard is tested before simulator work;
no simulator calls or physics parameters changed.

The drawers are the two DROID tasks intentionally blocked from execution. The non-drawer PhysX + Kit
phase is accepted above; earlier drawer layout/expert notes below are historical. Evidence descriptions
below retain their actual coverage and do not imply an exhaustive matrix or trained-policy result.

## Current maintainer direction (2026-11-12)

**PhysX + Kit is the default engine and the validated configuration for the DROID twins** (maintainer
decision, 2026-11-11): Isaac Sim PhysX with the Kit RTX renderer, the twins spawning the SimReady
packages with their shipped colliders. The current non-drawer physics/scene phase is accepted above.
**Newton + OVRTX stays fully selectable (`--sim_preset newton`) and unchanged; it is priority 2 and has
its own open list, [Newton TODO](../Newton-TODO.md).** Until 2026-11-11 Newton + OVRTX was the default for
every embodiment, so most performance, alignment and shared-engine evidence on this page was taken on
Newton; each item names its engine.

Preserve the already accepted alignment and controller gains, with cameras rendering at policy chunk
queries. Trained-policy evaluation is deferred; policy use is limited to short DROID debugging
sessions and is not a completion gate for this phase.

The accepted scope is the eight executable REALM10 twins (`REALM_DROID10_TWIN`, the only DROID suite),
including the completed scene, placement/contact/reset work and reviewed perturbation behavior. Drawers
remain excluded. This scope does not expand to archived DROID100 or reproduction of published scores.

Scene inventory, physical hold commands and visual acceptance: [REALM10 completion](../REALM10-Completion.md).

## Shipped category and semantic handover (2026-11-12)

The full NVIDIA inventory is now snapshotted: **2,677 packages / 615 used shipped Wikidata categories**.
`simready_droid_split.yaml` maps the original DROID in-domain list to these codes plus explicit neighbours:
1,104 familiar packages, 1,447 OOD, 126 unresolved/broad identities. The measured DROID OOD pool is 15;
the full inventory does not expand the measured 227-package spawn catalogue. Embedding-to-1.x-category assignments
are removed. V-SC now protects mains/receivers behind USD wrappers too; SB-VRB uses suitable containment
or stacking receivers, with no arbitrary fallback. Shared NVIDIA stand-ins use the same category rules.

All ten DROID twins' cached S-* lists were reviewed against gallery/reset images: 150 prompts following
properties / synonyms without articles / spatial relations / human uses / world knowledge. Their canonical
source is `realm/config/twins/semantic_variants.yaml`; rebuilding twins preserves the review. The separate
shared task language review is still open. Details, reproducible inventory/review commands and limitations:
[Tasks and perturbations](../Tasks-and-Perturbations.md#shipped-categories-droid-domains-and-object-sampling-2026-11-12).

Verification: **68/68 strict host groups PASS**, fresh strict report PASS; matrix valid with no errors
(162 ready DROID cells / 8 gates, 12,740 ready shared cells / 1,098 refusals). Evidence:
`tmp/suite/results.{json,xml}`, `tmp/simready_inventory/strict-final.log`, `matrix-final.json`.

Targeted PhysX + Kit reset/render checks: **5/5 cells completed**, job 281277 on L40S, seed 1234,
8-env waves, two rendered examples per cell: rotate_mug V-SC / VSB-NOBJ, pick_water_bottle VSB-NOBJ,
pick_spoon / put_banana_into_box SB-VRB. Ten selected examples / 52 measured object observations:
0 off-support, one >3 cm settling movement (a V-SC distractor moved 9 cm). The first run (281271)
found cutting boards authored on edge: the receiver toppled and moved 6 / 23 cm. Stacking supports
are now rotated onto their broad face before placement; both receiver cells have 0 movement flags
in the rerun. This is a targeted scene check, not full matrix, policy or expert acceptance.

GPU artifacts: `tmp/simready_inventory/gpu-flat-accepted/`; frozen dirty source based on `cfc6bf4`
at `REALM_v2_wt_cfc6bf4_sampling_fd0bc5ea5c73` (source/patch hashes in `source.json`). Final changes after
that freeze only tightened semantic wording; all five full GPU-probe plans are byte-identical
(`final-language-plan-parity.json`). `verification.json` records both source identities and the scope.
Job 281276 failed before simulation while copying the node-local shader cache; 281277 used shared-memory
scratch and completed. Frozen worktrees and shared evidence are retained. The maintainer accepted the
current non-drawer PhysX scope without further reruns; Newton/shared-engine follow-up remains separate.

## Defaults

| Setting | Default | Alternative |
|---|---|---|
| Physics, every embodiment | Isaac Sim PhysX (`--sim_preset physx`, `realm.sim.presets.DEFAULT_PRESET`; since 2026-11-11) | `--sim_preset newton`: Newton (MuJoCo-Warp), the default until 2026-11-11, unchanged; open list in [Newton TODO](../Newton-TODO.md) |
| Renderer | Isaac Sim (Kit) RTX | OVRTX (with Newton); Warp rasterizer for plumbing only |
| DROID twin objects | On PhysX: the SimReady package behind each registry stand-in, shipped SDF collider, mass and material (`realm/assets/shipped.py`), collider rules `auto`. On Newton: the registry wrappers (REALM convex hulls). One task YAML, one plan for both | `REALM_SHIPPED_ASSETS=off`: wrappers on PhysX too; `REALM_COLLIDER_RULES=off`: no REALM collider rule |
| Camera cadence | Render on demand: cameras render when a policy or debug policy requests an action chunk (the chunk length comes from the model) and for recorded video frames; the scripted expert builds cameras only to record and then renders every step | `--no-render_on_demand` renders every step |
| Controllers | Unchanged from the port: DROID impedance law with zero implicit arm PD; G1/G1D/YAM joint PD | None. Do not retune for alignment (see below) |

Control/physics rates follow the preset selected: DROID 15/120 Hz on PhysX (15/240 Hz on Newton); G1,
G1D, YAM and G1_unitree 30/120 Hz; G1_unitree_native 100/200 Hz.

## Validated on GPU (L40S)

Engine labels: the throughput, max-env and profile numbers in this section and under Profile were
measured on **Newton + OVRTX** (the default at the time) unless an entry names PhysX; they are not
measurements of the current default engine. PhysX + Kit runs about 1.7x slower with about twice the
GPU memory (PhysX capability check, runbook stream); the PhysX-shipped twin evidence is under Open
("Done (2026-11-11), PhysX + Kit physics validity of the shipped twins") and in the In progress table.

- **Newton across embodiments.** Single-env profiles, grasp/replay holds, the G1D scripted expert
  on put_fruit_on_plate, the shared bimanual suite (15/15 cells), the Unitree and YAM
  suites and end-to-end cells pass on Newton. PhysX selections remain bit-identical to their
  pre-Newton behavior.
- **Real-trajectory control alignment.** Replaying recorded joint commands from real datasets
  (DROID 1.0.1, ABC YAM, public Unitree G1 data; arms and torso only) and comparing to the
  recorded states. Mean absolute error, sim vs real:

  | Robot | Joint | EE position |
  |---|---|---|
  | DROID | 0.027 rad | 16.6 mm |
  | G1 | 0.017 rad | 15.0 mm |
  | G1D | 0.018 rad | 14.3 mm |
  | YAM (aligned) | 0.018 rad | 9.6 mm |
  | G1_unitree | 0.045 rad | 60 mm (upstream kp=25 gravity sag) |

  The remaining gap is mostly real-robot actuation lag (3-5 control steps vs 1 in sim). Newton and
  PhysX agree. No gain, delay or physics parameter was changed to obtain these, and the
  controllers stay as they are. DROID's recorded `cartesian_position` matches REALM's EE frame
  exactly (0.00 mm, 0.000 deg).
- **DROID EE control on real episodes** (DROID 1.0.1 episodes 0/1/3/7, Newton; PhysX within 0.5 mm).
  The EE command is re-solved at the 1.x rate (120 Hz) and the `ee_absolute` rotation error is
  DROID's `angle_diff`. Mean absolute error, sim vs real:

  | Control | EE position | Joint |
  |---|---|---|
  | joint (baseline) | 12.5-24.8 mm | 0.021-0.034 rad |
  | `ee_absolute` (recorded `cartesian_position`) | 14.5-26.1 mm | 0.025-0.041 rad |
  | `ee_delta`, closed loop (recorded target composed against the sim pose) | 15.8-30.1 mm | 0.027-0.046 rad |

  The test feeds the commanded EE targets the real robot received and compares the achieved EE
  pose and joints. Before the `angle_diff` fix, `ee_absolute` episode 0 (yaw up to 110 deg) was 41-47 mm / 0.17 rad.
  The 120 Hz re-solve adds about 10-20 ms per single-env DROID step (noisy wall-clock) and moves `ee_absolute`
  by under 0.5 mm.
- **Throughput without cameras** (env-steps/s, Newton / PhysX): G1D 66/20, 249/80, 900/292 and
  YAM 64/22, 241/82, 876/298 at 1/4/16 envs.
- **Max envs on one 48 GB L40S, rendering**: DROID 96 (Newton+OVRTX; 211 env-steps/s rendering
  on demand every 32 steps, 49 rendering every step); G1D 128 on Newton (64 PhysX); YAM 48 on
  Newton (16-24 PhysX). The REALM 1.x OmniGibson stack peaked at 4 DROID envs (26 env-steps/s).
- **Foam-ball pours.** All four pour tasks use rigid 3 mm foam balls (`rubric.n_foam_balls`), not
  PBD liquid, so they run on Newton. A 150-step hold keeps every ball in the source vessel on both
  engines (bottle g1_yellow and g1_garden 8/8, goblet 15/15, pills 6/6), and the bottle and goblet
  smoke cells pass on Newton+OVRTX. Newton pours simulate on the GPU; PhysX pours keep the
  historical CPU device (bit-identical). A foam-ball pour succeeds when at least one ball lands in
  the target (`SolidPour.min_in_target`); PBD liquid keeps max(15 particles, 10%). The balls render red.
- **DROID Newton waves with per-env objects, partly.** Movable per-env variants share slot
  entities so every Newton world holds the same bodies: `put_banana_into_box` VB-MOBJ at 4 envs
  runs on Newton (it failed before with "Varying articulation counts per world"). PhysX object
  poses are identical to before for SB-VRB, V-SC and VB-MOBJ at 4 envs.
- **Blank frames fail loudly.** Both engines raise `BlankFrameError` when a camera returns a
  single-valued frame (strided check on every read). YAM on PhysX at 32 envs, whose RTX renderer
  runs out of device memory, now stops at the first observation instead of recording black frames
  and exiting 0; normal DROID PhysX and G1D Newton renders pass the check. With several cameras the
  failure is an env whose every view is blank; one flat view while the others render (a wrist camera
  against a thin object, e.g. twin pick_spoon) is logged and fatal only after `MAX_BLANK_STREAK`
  consecutive captures.
- **Render on demand for every embodiment** (`realm/sim/render_schedule.py`). Cameras render only
  on the step whose observation feeds the next chunk query, whatever its length, plus the recorder's
  frames while recording. A query step makes 2 render passes; each pass is a real capture of every
  camera, batched. Debug policies honour `--horizon`, and `--perf render_passes` was removed: its
  extra passes never re-rendered, which caused the stale frames. Results at 16 envs, debug policy,
  no recording, in env-steps/s:

  | | Chunk 8, before / after | Chunk 32, before / after | Every step |
  |---|---|---|---|
  | DROID Newton+OVRTX | 98 / 93 (16 renders in 128 steps both) | 96 / 108 (16 / 4 renders) | 62 |
  | G1D Newton+OVRTX | 161 / 505 (48 / 16 renders) | 496 / 621 (12 / 4 renders) | 194 |

  G1D gains from batching all views into one OVRTX submission (render step 215 ms to 121 ms) and
  from no longer rendering 2 warm-up steps before each query. DROID's step time is dominated by
  physics. Its old schedule also rendered every 8 steps, so the change only shows at chunk 32.
  Image fidelity at query steps, compared with every-step rendering (moving arms, mean absolute
  difference in 8-bit levels):

  | | Every-step repeat (noise floor) | Previous every-step code path | On demand, 1 / 2 / 3 / 4 passes |
  |---|---|---|---|
  | DROID Newton+OVRTX | 0.29 | 0.73 | 0.79 / 0.71 / 0.66 / 0.66 |
  | G1D Newton+OVRTX | 0.59 | 1.48 | 2.27 / 1.72 / 1.69 / 1.64 |
  | G1D PhysX+RTX | 0.00 | 0.71 | 1.80 / 1.56 / 1.53 / - |

  Geometry is identical, with no ghosting or lag; the residual is denoiser texture on moving
  surfaces. It is about the size of the difference between the previous and the current
  every-step capture paths, except on PhysX+RTX, where it is about twice that. Passes 2 to 4 agree
  with one another to within about the noise floor. 2 passes is the default: a third improves the
  difference by under 3% and adds roughly 10-50 ms per query. The resume identity records the
  schedule (`render_schedule`).
- **`reuse_scene` on Newton.** A reused DROID scene now restarts every wave from the state it was
  built in (the desk and back wall are dynamic bodies the plan never wrote). With `--deterministic`,
  2 waves of 2 envs, VB-POSE and a moving arm, robot and object states, contact forces and
  progression are bit-identical to fresh builds for 40 steps. Images are not (renderer history).
- **DROID flange coupler** (1.x gripper adapter, 75 x 18 mm, collider, no mass): on Newton+OVRTX and
  PhysX+RTX the render closes the flange/gripper gap, the wrist view is unobstructed, and hold
  drift, contacts and masses are identical with and without it.
- **One set of task predicates** (2026-11-10): DROID and the shared engine score through
  `realm/environments/predicates.py`. DROID is unchanged (old vs new: 20k random snapshots, 2.1k ladder
  rollouts, no mismatch). Shared-engine changes: ROTATED is the heading change; default PLACE_INTO /
  PLACE_ONTO are DROID's tests; drawer TOUCH_AND_MOVE_JOINT follows 1.x. G1D expert still reaches PLACE_ONTO
  (G1_ST/stack_green_on_red) and PLACE_INTO (DROID10/put_green_block_into_bowl), job 277183. See
  [Tasks and perturbations](../Tasks-and-Perturbations.md).
- **Engine de-duplication batch 2** (2026-11-10, `5c1a297`..`7d673e0`): one room/studio/HDRI builder,
  plan record per rollout, chunk client, video tiler, episode metrics, render schedule and backend
  settings for both engines; plan hashes unchanged (1666 cells). Debug-policy A/B against `fa8533d`
  (jobs 277313/277314/277324/277325, `REALM_v2_wt_{fa8533d,816df80}/logs/b2/`): shared G1D VB-POSE
  reports and trajectories identical; DROID VB-POSE within its own run-to-run spread (3.6e-7 rad
  across commits, 4.8e-7 between two runs of the same commit with `--deterministic`). Background
  renders match within renderer noise (0.13-0.4 mean abs levels) except DROID `room:simple_room`,
  which now drops the room's own table and ground plane like the shared engine. Rooms carry dome /
  distant lights that light every env of a wave, so V-BG and `room:` backgrounds run one env per wave
  in both engines (jobs 277278, 277283); shared V-BG on Newton showed simple_room for every episode
  until `d39cb21` (job 277284) and now shows the drawn room.

- **Swappable grippers** (2026-11-10, branch `georgy/umi-grippers`; [Grippers](../Grippers.md)). The
  Specialist and YUBI grippers mount on single and bimanual YAM, G1D, G1 and DROID. On Newton+OVRTX
  all eight shared-engine profiles hold the arm at its start pose (drift under 0.001 rad), follow
  opening commands of 1, 0.5 and 0 with mirrored jaws and stop with the jaws on each other
  (`tests/test_gripper_smoke.py`); `G1D_specialist` and `YAM_bimanual_yubi` do the same on PhysX
  with the mimic coupling. On Newton the shut Specialist jaws settle at 0.10 of the opening range
  against 0.12 from the geometry, 0.03 rad apart; PhysX gives 0.12 and 0.007 rad. Since 2026-11-14 both PhysX jaws
  are driven and coupled by a mimic: uncoupled, a saturated Specialist grip let the jaw pair swing
  0.13 rad while carrying (now 0.000; `REALM_GRIPPER_PHYSX=free` restores it). PhysX steps a robot carrying
  either gripper at 480 Hz: at 120 Hz the jaws sank into a held object a step late and sprang back
  0.04 rad (now 0.0006); the Specialist's frictions follow the source (1.0, larger wins). A
  pick-and-place episode takes 116 s against about 85 s ([Grippers](../Grippers.md)). `DROID_yubi`
  and `DROID_specialist` pass the env smoke with joint motion on Newton, `DROID_specialist` also
  on PhysX. Both wrist cameras are traced beyond a hemisphere (X3 208 degrees, ELP 187). The
  Specialist's AprilTags are detected in all seven simulated wrist views with the ids of each
  hand, within 1.1 px of the gripper model's prediction in the rectified 960 px view
  (`tooling/bimanual/grippers/tag_check.py`); the same model puts the base tag within 4 px (of
  281) of its place in the makers' real wide frames. The Specialist's wrist stream runs on the
  camera's own 29.97 Hz clock and reaches the policy 0.12 s late (`realm/sim/camera_stream.py`):
  on `YAM_bimanual_specialist` and `G1D_specialist` every delivered frame is bit-for-bit the
  render of four control steps earlier (0.133 s) while the jaws close, and `DROID_specialist`
  passes its env smoke with the stream on. The pads carry the sources' torsional contact
  (MuJoCo condim 4; coefficient 0.01 m Specialist, 0.05 m YUBI), which reaches MuJoCo-Warp on 56
  and 20 pad geoms. A 30 mm cube carried by the Specialist on bimanual YAM turned 25.5 and 28.0
  degrees in the hand without the torsional contact (`stack_cubes`, `put_green_block_into_bowl`),
  3.2 and 3.8 with the source's coefficient (0.005 m, MuJoCo's default) and 1.0 and 1.1 with
  0.01 m (YUBI 0.4 and 1.5). The makers' solver setting (elliptic cones, impratio 100, 1200 Hz,
  pad priority 1) was tried in place of the larger coefficient: 0.2 degrees in 7 of 10 bowl
  carries, 7-8 degrees with the cube sliding 32 mm in the other 3, where the engine's pyramidal
  cones repeat run to run; the engine's solver is unchanged.
  `tooling/bimanual/grippers/demo.py` picks and places with both grippers on both tasks (4/4). Engine priority since 2026-11-13: PhysX first. On PhysX both grippers
  lift, hold and shake 6/6 `GRASP_BENCH` objects and a 200 g cube (0.01 / 0.22 mm slide); on Newton the
  pad contacts drop out while the arm accelerates and held objects slide out, so the Newton gripper work
  (DC-motor jaws, jaw equality, pad-contact knobs) is parked unvalidated ([Grippers](../Grippers.md#newton)).
  AIRoA-0 runs on `YAM_bimanual_yubi` through AIRoA's server (`--policy airoa0`): 0/8 on Newton, 0/16 on
  PhysX. Post-training on simulated demonstrations is paused until AIRoA's datasets are public.
  YUBI against a real unit (OmakaseAI, 187 episodes; [Grippers](../Grippers.md)): the wrist camera's image
  circle, stream latency, lens falloff and auto-exposure are modelled from its frames; its faster jaws
  are `REALM_GRIPPER_SERVO=omakase_v5`, the default stays the Toyota design (XM430-W350). YUBI sits on
  yubi-hw's real flanges on G1 / G1-D (`UNITREE_G1_FLANGE`) and DROID (`FRANKA_FLANGE` +
  `YUBI_ATTACHMENT`). The Specialist makers' two tasks are `SPECIALIST/pick_place` (solved by the
  YAM expert and the gripper demo) and `SPECIALIST/sort_lego`, scored with REALM's protocol. Parameters are datasheet and CAD values, not
  identified; the policy's zoom view is fitted to a public video; no expert or trained policy
  drives these embodiments.

## In progress (`verification-takeover`, 2026-11-07)

Branch `verification-takeover` integrates the three saved branches (`7403340`) and raises the DROID
MuJoCo-Warp constraint capacity (`424765f`). Host `make check` is 41/41 on both. GPU evidence below comes
from frozen detached checkouts `REALM_v2_wt_7403340` and `REALM_v2_wt_424765f` on dedicated L40S
allocations; raw logs, artifacts and the exact commands are in those checkouts' `tmp/` directories and
in the runbook stream `realm_v2_isaaclab`. Nothing here is pushed or merged to `main` yet.

| Item | State and evidence |
|---|---|
| DROID control batching (`bcaec57`, `4591611`) | **Accepted on Newton + OVRTX.** Signed-motion gates 6/6: DROID and DROID_realm_usd for joint, ee_absolute and ee_delta (28 or 24 probes each, two scenes, two envs). Non-deterministic camera A/B (ee_absolute, h32, 128 steps, identical plans, complete artifacts): whole-run env-steps/s base/new 21.7/22.9 at 16 envs, 52.5/63.5 at 64, 61.0/72.0 at 96 (+6%, +21%, +18%). qpos differ by at most 2.4e-5 rad and actions by 3.8e-6 (float reordering in the batched IK; the deterministic 16-env joint A/B is identical). Evidence: `agent-a3fadba32dee9da81/tmp/droid_speed/verify-20261107/`. |
| Newton mesh-contact capacity (`97e1d0c`) | **Accepted.** Default vs scaled reducer buffer: physics bit-identical at 4 envs deterministic with cameras (2352 arrays; images differ by 0.14-0.17 levels, renderer noise), throughput neutral at 64 and 96 envs with cameras (173/173 and 195/194 env-steps/s reset-excluded). 128 envs without cameras complete 96 steps on `7403340` at 250 env-steps/s reset-excluded; the control phase (59.5 s) dominates physics (3.5 s) there. Rendered 128 envs still exhaust OVRTX memory on a 48 GB L40S. |
| DROID constraint capacity (`424765f`) | **Fixed and verified for the hold.** The ten-scene 60-step hold overflowed `njmax=600` on rotate_marker (658 rows) and pick_water_bottle (906 rows, then NaN quaternions at reset). With `njmax=1200` the hold passes 10/10 with no overflow; no object moves more than 2.3 mm between warmup and the end of the hold and the drawer and switch joints stay put (`REALM_v2_wt_424765f/tmp/verify/logs/realm10-scenes-424765f/`, PNGs and measured geometry per task; visual review still open). On the new capacity: 4-env deterministic camera run passes; 96-env camera run passes at 202 env-steps/s reset-excluded (195 before) with a 45.0 GB peak on the 46 GB L40S, so it must not overlap another Kit process on the card (a run started during the previous container's teardown hit OVRTX out-of-memory); determinism level 4/4 (DROID, G1D, YAM_bimanual, G1_unitree; the G1_unitree cell needed one rerun after a `/dev/shm` name collision killed a Kit process at start, see Known issues). |
| Newton static-obstacle contacts (`90f017c`) | **Accepted for the bimanual rig.** Probes: baseline 0/30 false flags, injected intended-object contact 0/120 flags, raised table 120/120 detected (residual 101-107 N). Scripted expert put_fruit_on_plate on G1 and G1D: success, 534 / 764 control steps with intended apple contact up to 42 N, 0 environment flags, residual 0.0 N (`REALM_v2_wt_7403340/tmp/static_contacts/`). |
| Newton gripper coupling (2026-11-08) | **Fixed, validation below.** On Newton the Dex1 fingers were two independent PD drives that both saturate at 40 N on any object, leaving the pair with no lateral stiffness: in expert replays the apple slid 22 mm (G1) and 43 mm (G1D) sideways in the hand frame, 0 mm on PhysX whose mimic joint keeps the fingers mirrored. The mimic joints are now kept on Newton with their MuJoCo equality rows stiffened to 0.004 s and the follower passive as on PhysX (object motion 0.2 mm laterally, 0.06 mm per step; same lift). The remaining 0.06 mm per step was friction-cone noise, not the coupling: under pyramidal cones 37 % of steps changed the contact count. Elliptic cones with impratio 10 (now the Newton default on both engines) take it to 0.0006 mm per step on G1 and 0.001 on G1D, below PhysX's 0.004, with the same lift, 7 of 8 experts solved (the G1D yellow-bottle pour is flaky under every setting) and no throughput change. The DROID Robotiq mimic rows had the same soft default: follower lag up to 127 mrad and 215 mrad inner-finger asymmetry while closing, 15 / 29 mrad after stiffening (PhysX 6 / 9). YAM's fingers are two unsaturated 2000 N/m drives (100 N cap) and need no coupling. Probe scripts and data: `tmp/grip_probe/`. |
| Newton default-engine e2e gaps (`be1b698`, `89e3389`) | **36/36 affected cells pass** once the two integration defects below are fixed: 31 on `7403340` (`REALM_v2_wt_7403340/tmp/ne2e/integrated-20261107/results_*.json`), the YAM / YAM_base_pd_control close_drawer cells on `bf4f9f5` (74 V-BG 985 s, 68 and 85 Default 74-76 s), and the Hospital-room V-BG cells on `ef03f04`/`ae0c834` (162 G1_unitree cap_the_pen 797 s, 91 YAM_base_pd close_drawer 897 s, 179 G1_unitree_native cap_the_pen 808-880 s; 162 and 91 also with every episode forced into the Hospital room, 953 s cold and 180 s warm). Each cell is `check-run --repeats 3` PASS (`REALM_v2_wt_{bf4f9f5,ef03f04,ae0c834}/tmp/fix/`). |
| REALM10 twins with pi0.5 (2026-11-09) | **Eight non-drawer twins evaluated** (16 envs x 16, horizon 8): green cube 14/16, pick_spoon 8/16, water bottle 9/16, banana 16/16, rotate_marker 5/16, rotate_mug 16/16, stack 15/16, push_switch 16/16, each from the run after its own fix (different commits; not one table). ~44 env-steps/s at 16 envs, inference ~40 % of wall time. Defects found and fixed: inverted DROID openpi gripper (`6470abc`; DreamZero / GR00T / molmoact `6b1263c`), single-hull manipulated objects (`6ddb58b`, spawn-time collider rules `9e8f27a`), container placement (`65ae4ae`), blank-frame check too strict (`381e0ce`). Scripted expert for the twins in progress. Table, costs and launcher (`sbatch_eval_twins_pi05.sh`): [REALM10 twins](../REALM10-Twins.md). |

| Instruction nouns describe the spawned asset (2026-11-11, branch `nouns-match-objects`, `3b4051d`..`6a06509`) | **Fixed on the host; SB-NOUN / SB-VRB / VSB-NOBJ re-rendered on PhysX + Kit (jobs 280273, 280274 on `f3b251c`, 280290 on `6a06509`; `tmp/gallery/nouns_f3b251c`, `nouns_6a06509`).** The twin builder named every object by the 1.x category of the 1.x object its slot stood for, so SB-NOUN asked for "the tea bag" (a white cube), "the bag of cookies" (a chips bag), "the beaker" (a paper cup), "the half apple" (a lemon half). `semantic_class` is now derived from the spawned asset (`realm/assets/nouns.py`; primitives by colour and shape), the 1.x category kept as the 1.x category field (since removed). A noun must name one object: SB-NOUN skips distractors whose noun another object shares (the dice) or that already stand in the target (put_banana_into_box's orange), and SB-VRB / VSB-NOBJ redraw a catalogue object whose noun the scene carries. Plans: SB-NOUN instructions of five tasks, promoted objects of put_banana_into_box and stack_cubes, 14 SB-VRB / VSB-NOBJ cells; no pose changes elsewhere; VERSION not bumped. Open: put_banana_into_box's "box" is a tray; V-SC can still add a second mug / bowl; SB-VRB draws non-container receivers ("put the mug into the tomato"). Not merged. |
| Desk suite removed (2026-11-11) | **Done on the host; PhysX smoke in the runbook stream.** `realm/config/tasks/REALM_DROID10/` (the ten synthetic desk tasks and put_apple_on_plate) and `realm/config/stages/desk.yaml` are gone: twins only, no duplicated bench (maintainer decision). `--task_id` 0-9, `check-run`, `validate`, the audit and the suite groups select `REALM_DROID10_TWIN`; the drawer ids stay in the table and fail at config lookup until their twins are built. The 2.x language, cameras, reset poses and REALM-authored objects the twin builder copied from the desk configs live on in `realm/config/twins/source_2x/`. Twin plan hashes are identical before and after (408 cells: 8 tasks x 17 settings x 3 seeds, 8 envs); host suite 60/60. The desk-suite GPU evidence on this page and in Known issues (reuse_scene, per-env VB-MOBJ waves, props leaving the desk, the 41-cell wave checks 277130 / 277275) is historical and cannot be re-run on this tree. |
| put_banana_into_box: a box for the "box" (2026-11-11, branch `banana-box`, `19c6f2c`, `bfb75f2`; merged `6e5b1ef`) | **Fixed; validated on PhysX shipped and Newton (jobs 280377, 280388, 280404, 280411), rendered (280403, `tmp/gallery/box_bfb75f2`).** The target was a navy tray (as in 1.x) under the instruction "put the banana in the box". It is now `box_cardboard_open_a01`, the catalogue's open corrugated box, at 0.45 (0.286 x 0.230 x 0.136 m, inside 0.270 x 0.212 m, front wall 6.4 cm), spawned as a catalogue package (`catalogue:` / `scale:` / `yaw_deg:` in `realm10_twins.yaml`); noun `box` from the catalogue, the `KNOWN_BASE_MISMATCH` waiver removed. Square to the table it fits the round top: the planner moves it 14 cm from the 1.x spot onto the disc with its orange (the tray overhung the rim). 1368 objects on PhysX and 1080 on Newton over Default / VB-POSE / V-SC / SB-VRB / SB-NOUN / VSB-NOBJ x 3 seeds x 8 envs: 0 ejections, 0 NaN, 0 off the table, the box within 2 mm, the orange in it 120 / 120 on each engine where it is planned there. Found on the way: an SB-VRB rider planned on a bowl's rim was thrown at 1.6-2.4 m/s in 3 of 7 envs with `kitchenware_bowl_h01` once the bowls stood square to the table; a rider the new support cannot hold now stands beside it (`EnvSpec.replace_object`), 0 of 432 after. Plans: the 51 put_banana_into_box cells, no other twin; no VERSION bump; YAML only. Details: [REALM10 twins](../REALM10-Twins.md#the-banana-twins-box-2026-11-11). Open: S-* lists (parked) still say "tray" / "wooden"; the expert; `kitchenware_bowl_b01` has no measured top. |
| Round supports: the usable top is the inscribed disc (2026-11-11, VERSION 2.5.3) | **Fixed; validated on PhysX shipped and Newton (job 279460, tree `4069cd6`).** put_banana_into_box's `toy_dice2` was planned on a corner of the round coffee table's bounding box (the turned box's AABB, 1.03 m across a 0.75 m top) and lay on the floor in every env of every cell. One footprint definition (`realm.placement.Top`) now serves the sampler, the nearest free spot, the planner / perturbation checks, the twin builder and `support_probe`: a rectangular top is its box as before, draw for draw; a round top, declared by the stage entry (`surface.top_shape: disc`, measured by the twin builder from the furniture piece), is the disc inscribed in the surface's own extent with the 5 cm inset off its radius. The round table collides as drawn (each cylinder part as the convex hull of a 24-sided prism; its bounding box before). Plans changed: all 17 put_banana_into_box settings (toy_dice2 in its Default, now at (0.7302, 0.2957)); every other twin cell is byte-identical (459 of 510 cells over 3 seeds, 8 envs). Support probe, 8 envs, objects off the table at hold, before (`ac8f65f`) -> after: PhysX shipped Default 10 -> 1, VB-POSE 10 -> 1, V-SC 7 -> 8; Newton Default 8 -> 0, VB-POSE 8 -> 0, V-SC 5 -> 1; toy_dice2 on the table 0/8 -> 8/8 on both. The one left on PhysX Default is the orange thrown by the shipped tray (open, restitution 0.4); PhysX V-SC is the open shipped-prop float / eject item, the same on the box and the prism collider with identical plans (279467). Control pick_spoon Default / V-SC / VB-POSE: identical counts. Debug-policy evals `check-run --video` PASS for Default / V-SC / VB-POSE on both engines. Kept, with a note on the plan: the tray (turned 45 deg, 1.4-5.7 cm over the rim at its 1.x spot, centre on the top). **Install pending:** the rebuilt `twins/put_banana_into_box/coffee_table_mtchfd_0.usda`; until then the shared root's table collides as its box (plans are valid on both). [Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10), [Known issues](../Known-Issues.md). |
| Plan-level overlaps: turned, swapped and rescaled mains (2026-11-11, VERSION 2.5.2) | **Fixed on the host, GPU before/after in the runbook stream.** VB-POSE draws the yaw before the position and places the turned footprint (no room in the spawn bbox: on the support within one footprint of it); a main / target swapped (VSB-NOBJ, SB-VRB) or rescaled (VB-MOBJ) at its authored spot that grows into a neighbour or past the edge moves to the nearest free spot on the usable top at the layout gap, its riders with it (`realm.placement.nearest_spot`, exact, no draw); the rotate_marker twin's plate (2.6 cm over the counter's edge) is moved in by the same rule, the only Default that changed. Plans changed: every VB-POSE cell of both suites, the put_green_block twin's VSB-NOBJ, every rotate_marker twin cell. The twin support test has no exemptions any more (every task x perturbation x 3 seeds). push_switch V-SC's PhysX roll-off was traced to the shipped SDF colliders resting / spawning the catalogue props 2-5 cm off their AABB (Newton: 0 off), not to the plan: no placement rule, collider item. Details: [Known issues](Known-Issues-2026.md#plan-level-overlaps-after-a-swap-a-rescale-or-a-turn-fixed-2026-11-11-version-252). |
| Drawer twins unparked (2026-11-11) | **Layout fixed and validated; scripted expert in progress.** The twin builder had stood the drawer cabinet on the full-height table, 0.18 m above its 1.x height (1.x set the cabinet root at z 0.5, AABB centre 0.84, sunk into its table), into the 1.x camera poses. A `from_2x` object now keeps its 1.x root pose and the support table is cut to the cabinet's bottom (`support_from_object.top_under`). `REALM_DROID10_TWIN` has all ten tasks; 34 plan cells added, none changed (no VERSION bump). PhysX shipped (279309): reset sheets clean, Default / VB-POSE / SB-NOUN / V-SC debug cells `check-run --video` PASS on both tasks, probe clean except the known V-SC roll-off; Newton (279310/279384): Default cells PASS, probe clean, sheets clean. DROID expert: front pinch of the handle bar holds on both engines but slips under the drawer's 1000 N s/m damping; force-limited tracked pull / push in the runbook stream. [REALM10 twins](../REALM10-Twins.md#drawer-twins-unparked-2026-11-11). |
| Twin placement and layout (2026-11-10, `70d112c`, `ff693db`) | **Fixed on the host, GPU validation in the runbook stream.** Every object a perturbation places now stands entirely on the support (the spawn bbox clipped to the surface top with a 5 cm margin; a spawn bbox off the top, push_switch's at the wall switch, is replaced by the top) and an exhausted sampler raises `PlacementError` instead of parking the object above a random point. The twin builder gives two 1.x objects dropped on one spot (banana dice, stack_cubes dice / cubes) separate spots and collides every furniture part as its box (PhysX SDF props ignored the round coffee table's `UsdGeom.Cylinder` top). Plans changed: all put_banana_into_box and stack_cubes cells (their Default layouts), pick_spoon / rotate_marker / rotate_mug V-SC, SB-VRB, VB-POSE, push_switch V-SC, every VB-POSE cell; the other six Default plans are unchanged. Pinned for every twin task x perturbation x 3 seeds in `tests/test_placement_sampling.py`, builder rules in `tests/test_twin_layout.py`. Details: [Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10), [REALM10 twins](../REALM10-Twins.md#placement-rules). |
| Default engine: PhysX + Kit (2026-11-11, branch `physx-default`, `8a95a23`..`e88a42f`) | **Switched for both engines, validated on GPU; plans unchanged; merged `d6ecec3`.** One default, `realm.sim.presets.DEFAULT_PRESET = "physx"`: the evaluation CLI, `evaluate()`, examples, experts, tooling and the shared engine resolve an absent `--sim_preset` through it; launch-script literals are pinned by a host test. `--sim_preset newton` is unchanged. On PhysX the DROID engine spawns each registry stand-in as the SimReady package it wraps (`realm/assets/shipped.py`, applied in `RealmEnv` and before the wave rules), so `python examples/02_evaluate.py --task_id N` runs the validated shipped-collider configuration with no suite copy; Newton keeps the wrappers under the same YAML; `REALM_SHIPPED_ASSETS=off` keeps them on PhysX. Evidence (L40S, debug policy; logs under `agent-a97c41964b465aff9/tmp/physx_default/`): (1) no preset flag, job 281003 on `8a95a23`: DROID rotate_mug, G1D, G1, G1_unitree and YAM_bimanual put_fruit_on_plate, 2 envs x 2 rollouts, all `check-run --video` PASS on PhysX + RTX; the same DROID, G1D and YAM_bimanual cells with `--sim_preset newton` PASS on Newton + OVRTX. (2) shared-engine suite levels on the default, job 281004: bimanual 17/17, yam 8/8, unitree 5/6 (the failure, `test_unitree_usd` profile geometry, is a USD-vs-profile check that fails the same way on `6a355eb`; no simulator). (3) shipped mapping against the generated suite copy, jobs 281018 (`4d9a147`) and 281029 (`e88a42f`): the spawned specs are byte-identical to the copy's plans in 146 of 162 planned cells (10 twins x 17 kinds, seed 1234, 8 envs), equal to rounding (1e-7) in 11, and differ in 5 where the copy itself departs from the registered plan (the wrapper rotation leaks into the perturbation: pick_spoon / put_banana_into_box VB-MOBJ scale other axes and their VSB-NOBJ replacement is turned 90 deg, rotate_mug V-SC places a turned distractor; the engine now runs the registered plan, the same world as Newton). Support probe, 8 envs: rotate_mug Default / VB-POSE, pick_water_bottle Default, pick_spoon Default give the same counts and settled centres (0.0 mm over 128 objects) as the copy; rotate_mug V-SC, pick_spoon V-SC / VB-MOBJ / VSB-NOBJ the same counts; rotate_mug debug evaluation: joint trajectories bit-identical to the copy; DROID expert rotate_mug and pick_spoon succeed in the same number of steps (225, 138) on both paths. `REALM_SHIPPED_ASSETS=off` reproduces the old `--sim_preset physx` on the wrappers exactly (0.0 mm, job 281030 on `6a355eb`). Newton, same probe with `--sim_preset newton` (281018 on `4d9a147` against 281030 on `6a355eb`, plain non-deterministic runs): all five cells complete, 0 / 0 / 0 / 0 / 2 objects off the support on both, `sunk` and `moved` within one object of each other; the code path is untouched (the mapping returns the plan itself on Newton). `--deterministic` A/B of the two commits (job 281036): rotate_mug Default and VB-POSE are identical (0.0 mm, 64 objects); pick_water_bottle Default / V-SC and pick_spoon Default cannot run deterministically on either commit (`Dense is unsupported for nv > 60`). For those, plain repeats: base against base differs by up to 42 mm per object (p95 6-36 mm), base against head by up to 95 mm (p95 7-34 mm; one rolling orange), same counts within one object: within Newton's own run-to-run spread. Plan hashes: 510 cells identical to `6a355eb`; host suite 67/67. Found, not caused by this change (same on the copy at `6a355eb`, job 281030): the 8-env PhysX wave of pick_water_bottle V-SC at seed 1234 fails at scene build (`lid__v7: instances resolve to envs [4], expected [7]`), and a second heterogeneous cell built in one probe process fails to create its variant bodies (run one cell per process). Not re-validated on the new default: the full e2e / determinism / controls levels, scripted-expert sweeps of the shared engine, pi0.5 on PhysX, throughput. |

### Last merged-tree acceptance (historical source states)

Saved strict suite JSON records preflight 9/9, bimanual Newton 16/16, bimanual PhysX 16/16,
YAM 7/7, Unitree 6/6 and the corrected determinism rerun 4/4. Controls are 22/23;
the PhysX DROID realm-USD ee_delta drawer reset failure also reproduces before the merge.
These reports span earlier source states and are not fresh acceptance for subsequent patches.

The first Newton-default e2e run reports **241/289 cells**, with 48 failures: V-BG room
zero-size collision geometry, beaker/teaspoon contact-sensor initialization, and the documented
multi-env DROID variant refusals. The two fix commits above are still unmerged. Saved expert
IK comparison reports all 792 x 16 actions identical before/after the cleanup merge.

Takeover order: review Newton correctness fixes and rerun affected cells; establish control
batching equivalence; review capacity evidence; summarize camera performance and remaining
bottlenecks. Preserve controllers, gains and policy-driven render cadence. Performance work
focuses on Newton + OVRTX with cameras; PhysX remains a correctness reference. (Historical, superseded
2026-11-11: PhysX + Kit is the default engine, Newton + OVRTX the selectable second priority.)

## Profile (Newton + OVRTX)

Throughput, per-step cost split and 128 x 1000-step wall-clock estimates for every embodiment:
[Profile](../Profile.md). Headline (2026-11-07, reset-excluded env-steps/s, cameras on, render on
demand): G1D 296-371, G1_unitree_native 308, YAM 286, YAM_bimanual 229, DROID 83 at 16 envs and
213 at 96 envs; DROID's 16-env cell is 77 with the two-substep Robotiq fix (84 at one substep, re-measured 2026-11-08 on an idle L40S). GPU memory is camera memory (~240 B per rendered pixel); the historical `--render_scale 0.5` experiment fit 128 DROID or YAM envs on one L40S.
That relative option was replaced by fixed presets in 2.5.4; those older results do not validate the new defaults.

## Open

Newton-specific open work is collected in [Newton TODO](../Newton-TODO.md).

- **Accepted for the current PhysX phase (2026-11-12): shipped-category DROID split, sampling constraints
  and reviewed twin S-* caches.** See the handover above. Separate future work: measured catalogue expansion
  beyond 227 packages, ambiguous upstream categories and shared-task language. No blanket PhysX rerun is owed.
- **Fixed on `verification-takeover`: `90f017c` broke every bimanual-family cabinet task at Newton scene init** (the monitor's intended-object columns made the cabinet's `base_link` collide with the robot's; `isaaclab_newton` reports partners by last path element). `bf4f9f5` matches partner columns by full body path from the Newton contact view (`contacts.partner_order`, host test `test_newton_partner_order_matches_duplicate_body_names_by_path`). Verified in the container: close_drawer cells 74/68/85 pass, the G1D open_drawer / close_drawer expert probes run through init (the expert still cannot complete those tasks, 0 environment flags), the static-contact probes reproduce the accepted numbers (baseline 0/120, injected intended contact 0/120, raised table 120/120 with 101-107 N residual, G1D put_fruit 509 intended-contact steps at 41.9 N with 0 flags), and `run_suite --level bimanual --strict` is 16/16 (`REALM_v2_wt_bf4f9f5/tmp/fix/bimanual.json`).
- **Fixed on `verification-takeover` (`ef03f04`, `ae0c834`)**: the kitless OVRTX renderer's derived-data cache lived inside the ovrtx wheel on the container's 64 MiB tmpfs root, so it had no disk budget and V-BG Hospital-room cells looped on texture rebuilds until they timed out. The launcher now persists that cache under the Kit cache bind (`/isaac-sim/kit/cache/ovrtx_datastore`), Slurm-job containers get a node-local directory overlay as root and a per-job node-local Kit cache (see Known issues). Hospital-room V-BG cell: 880 s cold, 177 s warm, 209 s for a fresh per-job cache seeded from the shared store. The suite runner also reruns a test once after the `/dev/shm` Kit start collision.
- **Done (2026-11-07):** the synchronized re-profile with correct reset exclusion is in
  [Profile](../Profile.md): G1D scoring is under 0.1 ms per
  env-step, DROID's cost is the Newton substep call (7 ms each at 16 envs), not control.
- Scripted-expert pours (Newton, foam-ball rule, 2026-11-09): the pour bottle's collider had a 3.4 mm lip
  that trapped balls; with a stepped shoulder G1D succeeds on all four pours and G1 on three (G1
  pour_pills' side grasp tips the bottle in 1 of 2 runs). Some balls still miss or bounce out of the
  target. The fixed bottle is installed in the shared data (2026-11-10; backup `registry.yaml.bak-20261110`).
- `reuse_scene` on PhysX still differs from a fresh scene (PhysX contact/friction caches survive
  a rebind; objects up to 3 mm after reset), and on both engines reused waves keep renderer history
  (images 0.1-0.2 8-bit levels apart on average). See [Performance](../Performance.md).
- On-demand query frames on PhysX+RTX differ from every-step frames by about twice the
  difference between the two every-step capture paths (denoiser texture, not geometry). Before
  calling it equivalent, check that trained-policy success is unchanged.
- The scripted expert renders every step when it records video or demonstrations; demonstrations
  consume every frame, but expert video alone could follow the recorder cadence.
- **Done (2026-11-09):** G1_unitree / G1_unitree_native / G1D re-profiled on Newton + OVRTX up to 128 envs
  ([Profile](../Profile.md)). At 128 envs ~30 % of G1_unitree worlds went NaN on the shared 146 m ground box;
  each env now gets its own floor collider on Newton (`d7bab23`, 16-env trajectories unchanged within run
  noise), and a non-finite trajectory no longer crashes report writing (`2b85c08`).
- Future end-to-end/policy or throughput work requires a new request; no full DROID rerun or sweep is a
  completion gate for the accepted PhysX phase (maintainer, 2026-11-12).
- PhysX heterogeneous waves (2026-11-11): every per-env variant of a movable object is one body at its prim
  in both engines (`layout.variant_body_at_prim`), so the twin SB-VRB cells and rotate_mug VSB-NOBJ that
  PhysX refused for per-env body counts build as 8-env waves there; what a layout still refuses runs as
  one-env waves of the same plan automatically (`waves.wave_plans`, logged). `main_out_of_scene` takes the
  lower of the surface top and the object's initial centre as its floor (twin push_switch VB-POSE read 2 of 8
  envs as fallen with the switch on the wall, 277809). GPU evidence: see the hand-back / runbook entry.
- PhysX single-env variants were two bodies (fixed 2026-11-11, `realm/sim/physx_worlds.py`): Isaac Lab 3.0.0
  replicates a source whose only env is its own onto itself whenever the wave also clones something else, so
  every per-env variant living in one env (V-SC distractors, SB-VRB / VSB-NOBJ mains) existed twice in PhysX:
  the body the view reads and an unread dynamic twin at the planned pose. With the 5 cm reset drop the object
  landed on its twin: this was the "shipped SDF props rest 1.6-4.9 cm above the furniture / eject at spawn"
  item, not the SDF margin, offsets or the box colliders (none of those moved it, 279389). Such sources are
  now parsed from USD and only real copies go to the replicator (`REALM_PHYSX_SELF_COPY=1` restores Isaac
  Lab's call for A/B). push_switch V-SC, shipped twins, 8 envs: PhysX dynamic bodies 206 -> 184, rest error
  median 3.1 cm -> 0.01 cm, off the support 5 -> 0 of 24, spawn ejections 4 -> 0; every shipped twin V-SC cell
  and the SB-VRB / VSB-NOBJ cells before / after in the runbook stream (279449, 279454, 279455). Homogeneous
  waves, plans and Newton are untouched. Not GPU-checked: the drawer twins (assets not installed).
- Heterogeneous DROID waves (V-SC, VSB-NOBJ, SB-VRB, VB-MOBJ) run as one wave on Newton since 2026-11-10:
  collision shapes are padded per slot with massless group-0 dummies and every slot variant is one body
  (`realm/sim/newton_worlds.py`; probe 276527, 11/11 cells, physics +10 % at most). Only per-env fixed-base or
  articulated variants (open_drawer VB-POSE, push_switch VB-MOBJ) still need `--num_envs 1` on Newton.
- Bodies off the asset root, fixed 2026-11-10: SimReady bodies (`Geometry/<package>_obj_NN`) off the root frame
  (34 of 173 fetched single-body packages, e.g. the mug +3.7 cm) were reset into the desk and read off by the
  offset; the DROID engine now composes the measured body offset into the reset pose and inverts it on read-out.
  The PhysX mug ejections (24/32 Default envs) were this, now 0; Newton mug AABB bottom -5.8 cm -> -0.2 cm. Open
  (pre-existing): Newton rotate_mug:V-SC crashes in about 1 run in 3, before and after, when env 7's lime (raw
  mesh) goes non-finite. See Known issues, "Bodies off the asset root".
- Props leaving the desk (2026-11-09): the placement causes are fixed (`dc71f42`: swaps and rescales keep the
  object's footing, V-SC places the swapped models, a full desk falls back to a gap / the rest of the desk
  instead of a blind drop, VB-POSE blocks real footprints; host audit 0 sunk / floating / overlapping /
  dropped). The PhysX `dishware_mug_a01` ejections were the body offset (fixed 2026-11-10).
  Per-asset colliders are replaced by one collider default for every object (2026-11-10, Known issues,
  "Collider default"): sphere / box, else hull, else capped convex pieces, measured from the mesh on both
  engines, `REALM_COLLIDER_RULES=legacy|off` for A/B. Newton: catalogue gate 234 -> 285 of 317 assets
  pass, settle / push probe 111 -> 70 bad props of 216 and step time ~2x faster; the twin matrix still
  crashes 2 of 37 cells (pick_spoon V-SC: a sponge planned on the table edge is kicked to 5.5 m/s on
  landing; pick_spoon SB-VRB with the reset drop). The DROID reset now drops every movable object from
  5 cm (`SPAWN_DROP_M`). Open on Newton: the edge kick, thin-object NaNs, bimanual GPU check owed.
  PhysX + Kit on the shipped colliders (`REALM_COLLIDER_RULES=off`) is the primary engine meanwhile.
- close_toolbox (2026-11-09): on Newton the expert now backs off and re-targets nearer the hinge when its
  push meets free air or loses IK; G1D 3/3, G1 2/3 (one seed ends in a physics NaN after a re-targeted
  push). On PhysX the toolbox still goes NaN once the hand pushes the lid (not addressed).
- Scripted experts: `realm.expert.expert` drives G1/G1D across the task catalogue; `realm.expert.yam`
  (YAM, YAM_bimanual, crank) scripts pick / put / put_all / stack / rotate / push on both arms (2026-11-10):
  21 of 28 task-robot runs succeed (job 275863); push switches, the lamp button, the banana (tray tips), pens /
  pencils and sort_cubes still fail. Its IK uses the robot USD, cross-checked against the i2rt MJCF. `realm.expert.droid` solves all 8 non-drawer
  REALM10 twins on Newton (2026-11-10, job 276186). pick_water_bottle had overflowed MuJoCo-Warp's contact
  buffer (a hollow bottle shell decomposed into ~115 slivers); main / target hulls are now decomposed only
  where they are >15 mm concave (`concavity_depth`), and DROID `nconmax` is 800.
  G1_unitree has no expert; the YAM and DROID experts have no reach map or grasp frames beyond the apple.
- Real liquid and cloth (2026-11-09, prototypes in `tooling/newton_fluids/`, `tooling/newton_cloth/`): standalone Newton 1.6.1 couples MuJoCo-Warp with MPM liquid / VBD cloth through `SolverCoupledProxy`; a joint-tilted bottle pours 92 % of 12k MPM particles into a bowl and a MuJoCo gripper lifts a VBD towel by friction, rendered with OVRTX. Not benchmark-ready: Isaac Lab 3.0 runs one solver per scene (no MuJoCo-Warp + MPM/VBD manager, coupled solvers refuse contact sensors), 20-27x slower than real time (graph capture blocked), MPM loses 20-70 % volume at tabletop scale, loose rigid bodies under coupled cloth are launched. The foam-ball pour proxy stays.
- **Newton upgrade and the Steel solver (2026-11-09).** Steel (Skild's reduced-coordinate PGS solver,
  <https://github.com/skild-ai/steel>) ships inside Newton from v1.8.0rc1 (`newton/_src/solvers/steel`,
  experimental). The container has Newton 1.6.1, MuJoCo / MuJoCo-Warp 3.12 and `isaaclab_newton` 9.1.4;
  Isaac Lab main is moving to Newton 1.9 + MuJoCo 3.17 (IsaacLab#8953, merged) with a breaking solver-layer
  redesign (`isaaclab_newton` 17.0.0), and the Steel solver cfg / presets are open in IsaacLab#8940. Plan:
  new container on that Isaac Lab, port `realm/sim/presets.py` (and the 3.0 workarounds there), add a Steel
  preset, then re-run the DROID alignment bar (EE < 1 cm, joint < 1 deg), the Robotiq mimic coupling and the
  apple / twin experts side by side with MuJoCo-Warp. Steel has no tendons (check G1 / YAM), uses its own
  contact and drive model (our solref / solimp tuning does not carry over), and IsaacLab#8940 measures 1.31x
  over MuJoCo-Warp (geomean, 16k envs); physics is ~7 % of a 16-env pi0.5 chunk here, so the upgrade is for
  currency and scale, not current eval wall time.
- **Done (2026-11-11), PhysX + Kit physics validity of the shipped twins** (runbook stream, jobs 279468-279470,
  279525 on `3ae4d8a`; 279501 on `899d292`): the 8 non-drawer twins x 17 perturbation kinds (134 cells; the
  planner refuses push_switch SB-NOUN / VSB-NOBJ), 8 envs, seed 1234, support probe with a per-substep ejection
  count (speed above 1.5 m/s within 10 cm below the spawn height, which a 5 cm drop cannot reach). 0 NaN, 0
  crashes. Seven twins: 1 of 4008 objects off its support, 0 ejections, rules `auto`; V-SC with rules `off`
  3 of 328. put_banana_into_box at `3ae4d8a` was 17-21 % off (toy_dice2 beside the round table); with the round
  support (2.5.3) merged it is Default 1 / 48, V-SC 0 / 72, VB-POSE 1 / 48, SB-VRB 0 / 48, VSB-NOBJ 1 / 48.
  Acceptance bar (maintainer): a low off-support rate is expected from object geometry; collision-driven
  ejections, NaN and crashes are defects. The ejection count reads the body-origin speed, so one substep of a
  body pivoting at landing can trip it: pick_water_bottle VSB-NOBJ counts the swapped-in garlic
  (`food_produce_garlic_a01`) at 1.69 m/s in 2 of 96 envs; the trace (job 281025, `515a680`) shows a 1.06 m/s
  landing from the reset drop, one substep at 1.69 m/s with 25 rad/s as the bulb pivots on its round base,
  then under 0.15 m/s while it tips 30-40 deg and stays in the pan 2.5 cm from its plan: a topple, not an
  ejection. The one remaining ejection, the tray orange, is fixed (branch
  `rider-on-floor`, `b56b5f1`): it was planned on the top plane of the tray's box, 5 cm above the tray floor,
  and fell 10 cm. Cause measured on `c034c53` (job 279862, 3 seeds x 8 envs, 3 mm of xy jitter on the orange,
  rules `off` and `auto`): at the box top 5 of 48 ejected and 8 of 48 off the tray; the same plan lowered to
  the floor 0 of 48 and 0 of 48, peak 0.98 m/s. An object planned on an open container now rests on the
  measured surface under its own footprint ([Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10));
  restitution was not the cause. Validated on `b56b5f1` (279957 PhysX shipped rules `auto` and `off`, 279958
  Newton; put_banana_into_box Default / VB-POSE / SB-VRB / VSB-NOBJ / V-SC x 3 seeds x 8 envs per arm): 0
  ejections in all 54 cells (2808 objects; one V-SC distractor off the table on Newton), the orange never off
  its support and inside the tray 8 of 8 wherever the plan puts it there; pick_spoon's half apple, planned 1.4 cm lower into its plate, rest-pose p95 19 -> 5 mm. Plans
  changed: put_banana_into_box (all kinds but V-SC and SB-VRB), pick_spoon (all but V-SC), pick_water_bottle
  VSB-NOBJ. Open: (1) the DROID scripted expert fails put_banana_into_box on PhysX shipped since the round
  table, before and after this change alike (279991 on `c034c53`, 279957): the banana ends 24 cm from its spot,
  past the rim of the disc, before the grasp (it moved 30 cm in the last passing run, 279455, and stayed on
  the then square collider); (2) SB-VRB keeps the orange's xy, so on a 15-18 cm bowl it is planned on the rim
  and drops 3-6 cm into or beside the bowl (0 ejections, 0 off the table); (3) Newton pick_water_bottle
  VSB-NOBJ still ejects swapped mains in the pan (1 of 8 on `c034c53`, 2 of 8 on `b56b5f1`, one seed; PhysX
  0 of 8 on both). Not covered: drawer twins (parked), policy / expert rollouts per perturbation, one seed per
  cell outside put_banana_into_box.
- **Done (2026-11-11), shipped SDF props under the Robotiq on PhysX** (Known issues): the convex Robotiq
  pads get no contact from a 0.9 mm SDF teaspoon and point contacts that slide off a 3.4 mm SDF mug wall;
  two measured rules in the collider ladder fix it: thin grasped props take the convex rung on PhysX
  (`THIN_GRASP_FEATURE_M`), and authored masses above the asset's own density x closed collider volume are
  replaced on both engines (`PLAUSIBLE_MASS_RATIO`; the mug was 2.24 kg, 5.6x; 97 catalogue packages
  change, list in `~/runbook/streams/realm_v2_isaaclab_mass_rule_audit.txt`). Supported objects (a bottle
  in a pan) now take their support's reset lift instead of adding their own (pick_water_bottle Default
  4 -> 0 of 32 off the desk). DROID expert on the shipped twins, PhysX + Kit: 5 of 8 -> 8 of 8 (jobs
  277872 -> 279287 / 279298); Default stability unchanged with the rules on and off.
- **Done (2026-11-11), B-HOBJ order vs the mass rule** ([Tasks and perturbations](../Tasks-and-Perturbations.md)):
  recompute-then-scale, one implementation for both engines (`realm/sim/hidden_physics.py`). Read back
  from the simulator (`tooling/physics/hobj_readback.py`, shipped twins rotate_mug / pick_water_bottle /
  stack_cubes / push_switch, PhysX + Kit and Newton, rules `auto` and `off`): the mass order was already
  right (0.365 kg rule-replaced mug x factor; 2.242 kg authored x factor clipped at 2 kg under `off`; no
  mass compounding), but on the DROID engine the inertia stayed at the Default's on both engines and the
  articulated main's joint stiffness / damping / limits were scaled again on every reset (jobs 279490 -
  279492). Fixed: inertia ratio == mass ratio and reset 2 == reset 1 in all 32 cells (279493, 279495).
  Plans unchanged (194 hashes identical); B-HOBJ rollouts of rigid mains change physically on the DROID
  engine (rotational inertia now scales with the mass).
- Parked by the maintainer (do not raise): drawer pose, VERSION bump, DROID studio default.
- Original parity scope: [Benchmark parity](../Benchmark-Parity.md).

## Working on top of this state

Areas still being edited for the in-progress rows above; coordinate before changing them, or
expect to rebase:

- Render on demand: `realm/sim/render_schedule.py`, `realm/rollout.py`, `realm/eval.py`,
  `realm/bimanual_eval.py`, `realm/sim/cameras.py`, `realm/inference/client.py`,
  `realm/config/perf.py`, `tooling/bimanual/eval_policy.py`, `wiki/Performance.md`.
- Correctness: `realm/sim/scene_builder.py`, `realm/sim/layout.py`, `realm/environments/env.py`,
  `realm/sim/bimanual/env.py`, `realm/expert/expert.py`, `realm/sim/bimanual/prims_artic.py`.
- Pours and coupler: `realm/sim/bimanual/physics.py`, `realm/sim/articulation.py`,
  `tests/run_suite.py`, `wiki/Bimanual.md`, `wiki/Architecture.md`, `wiki/Running-Evaluations.md`.

Free to pick up in parallel: the items under Open (scoring vectorisation, DROID 128-env `nefc`
capacity, G1_unitree Newton profiling), and parity work.

- Branch from `main`; run `uv run make check` before pushing. GPU claims need container evidence.
- Keep the defaults above (named once, `realm.sim.presets.DEFAULT_PRESET`). New engine/renderer work must
  keep Newton selectable (`--sim_preset newton`) and its behaviour unchanged, and must key rates, wave
  rules and render cadence on the preset selected, never on "the default".
- Do not change controllers, gains or delays for sim-to-real alignment. The maintainer accepted
  the measured alignment above as is (target: EE about 1 cm, joint under 1 deg mean).
- Do not hardcode a render interval; render cadence follows policy chunk queries.
- Record corrections here when a claimed result turns out wrong.
