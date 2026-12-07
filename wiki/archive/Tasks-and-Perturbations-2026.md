# Tasks and perturbations: history (2026)

Moved verbatim from [Tasks and perturbations](../Tasks-and-Perturbations.md) on 2026-11-15: the dated
investigation notes behind the parallel-wave table, the placement rules, the object-sampling rules and the
semantic caches. The live page states the current rules; job ids, before/after counts and retractions are
kept here as evidence. Relative links below point at the live wiki pages.

### Parallel waves (`--num_envs > 1`)

Which cells run as one wave of N envs on Newton (2026-11-10, `63ef95b`). `✓` one wave; `X` one env per
wave (`--num_envs 1`, or PhysX); `—` gated cell (above); `·` accepted no-op. Rows 8 and 9 are the drawer
twins (unparked 2026-11-11, [REALM10 twins](../REALM10-Twins.md#drawer-twins-unparked-2026-11-11)): PhysX runs
their SB-NOUN / VB-POSE as one wave, Newton one env per wave. The `REALM_DROID10_TWIN` suite's heterogeneous
waves crashed with CUDA error 700 (277131): a Warp
BVH query overflow on dense raw-mesh props, fixed in `19c0c48` ([Known issues](../Known-Issues.md)). With
the fix, one process per cell, 36 of its 37 cells run as 8-env waves (277274). The exception is
pick_spoon SB-VRB, whose `accessory_eyeglasses_a01` receiver goes NaN on Newton even as a single env
(a collider problem of that asset, not of the wave). **Retracted (2026-11-10):** an earlier note here read the
twin `off_desk` counts of put_banana_into_box (16) and stack_cubes (8) in Default as "props the Default layouts
already place off the table". They were not layout: two dice (and two cubes) were planned at one pose, as 1.x
had dropped them, and thrown 1-2 m apart at reset; the builder now gives the second its own spot
([REALM10 twins](../REALM10-Twins.md#placement-rules)).

### Placement on the support (2026-11-10)

Every object a perturbation places (V-SC distractors, the VB-POSE main, the SB-VRB receiver) is sampled in
the spawn bbox clipped to the usable top of the stage's surface object (its footprint inset by
`SUPPORT_EDGE_MARGIN`, 5 cm), with its AABB bottom on that top (`realm.placement.support_region`). A spawn
bbox that is not on the top (the push_switch twin's, at the wall switch 30 cm above the cabinet) is replaced by
the whole usable top, with a note on the plan. An exhausted sampler raises `PlacementError` naming the task,
perturbation, env and object: nothing is placed blind any more (the 1.x "park it above a random point" last
resort is gone; `tests/test_placement_sampling.py` pins this for every twin task x perturbation x 3 seeds).
Plans changed only where the spawn bbox overhung the support (pick_spoon, rotate_marker, rotate_mug: V-SC,
VB-POSE, SB-VRB) or was off it (push_switch V-SC).

Since 2.5.2 (2026-11-11) the same support rule covers what already has a spot: VB-POSE draws the main's yaw
BEFORE its position and places the turned footprint (no room in the spawn bbox: on the support within one
footprint of it; a fixed-base main is not dropped, so no edge margin for it); a main or target swapped
(VSB-NOBJ, SB-VRB) or rescaled (VB-MOBJ) at its authored spot that grows into a neighbour or past the edge,
and an authored object past the edge (the rotate_marker twin's plate), move to the nearest free spot on the
usable top at the layout gap of 1 cm, with whatever stands on them (`_helpers.keep_on_support`,
`realm.placement.nearest_spot`: exact, no draw). Plans changed: every VB-POSE cell of both suites (RNG order),
the put_green_block twin's VSB-NOBJ and the rotate_marker twin's Default (hence all its cells); the other
Defaults are unchanged. The test has no exemptions any more. Details and the measured push_switch V-SC
roll-off (a PhysX shipped-collider matter, not a plan one): [Known issues](Known-Issues-2026.md#plan-level-overlaps-after-a-swap-a-rescale-or-a-turn-fixed-2026-11-11-version-252).

Since 2.5.3 (2026-11-11) the usable top has one definition, `realm.placement.Top`, shared by the sampler, the
nearest free spot, the planner's and the perturbations' checks (`_helpers.surface_top`), the twin builder and
`tooling/placement/support_probe.py`. A rectangular top along the env axes is the surface's env-frame box, as
before, draw for draw (one turned off them: next paragraph). A round top, declared by the stage entry (`surface.top_shape: disc`; the twin builder measures it from
the furniture piece), is the disc inscribed in the surface's own extent with the 5 cm inset taken off its
radius: a footprint is on it when all four corners are. The sampler spends a draw on a footprint past the
rim as it does on a colliding one; `nearest_spot` searches the disc. An authored object that reaches past
the edge with its centre on the top moves only when it can go straight in (the nearest free spot is within
the 1 cm layout gap of the nearest spot with no neighbour in the way: the rotate_marker plate, unchanged);
when its neighbours would force a detour or nothing holds its whole footprint (the banana twin's tray, until
its box replaced it on 2026-11-11: square to the table, the box goes straight in, 14 cm) it
keeps its 1.x spot and the plan notes it. Plans changed: every put_banana_into_box cell (toy_dice2 in its
Default; receivers swapped in at the tray's spot move onto the disc); no other task.

Since 2026-11-11 (branch `yawed-tops`) a rectangular top turned off the env axes is the table's own rectangle,
not its env-frame bounding box. pick_water_bottle's table is turned 133.7 deg: its box is 2.09 x 2.12 m around
a 1.86 x 1.12 m top, 2.13 times the table, and V-SC planned distractors on the box's corners, up to 0.7 m past
the table's edge. The stage entry declares it (`surface.top_rectangle: {extent: [x, y], yaw_deg}`; the twin
builder measures the extent from the furniture piece's top part and takes the piece's yaw, and writes the
entry only for a support more than `SUPPORT_AXIS_TOLERANCE_DEG` = 1 deg off 0 / 90 / 180 / 270 deg), the
planner checks it against the surface's orientation and carries it in `EnvSpec.extras["surface_top"]`, and
`Top` then holds the rectangle of that extent at the surface's centre turned by that yaw, the 5 cm inset
taken off each of its own sides. A footprint (the object's env-frame box, as everywhere) is on it when all
four corners are; the sampler draws in the rectangle's bounding box cut to the spawn bbox and spends a draw
on a footprint past a turned edge as it does on a colliding one; `nearest_spot` is exact on it (an object
past an edge moves straight in, perpendicular to that edge). A support along the env axes carries no entry
and keeps its arithmetic exactly: the other nine twins' plans are byte-identical (459 of 510 cells over 3
seeds, 8 envs). Plans changed: every pick_water_bottle cell carries the new `extras` entry and two notes;
object poses changed only in V-SC (7 distractors over the three seeds, all of them overflow placements that
had landed in the box's corners or within 5 cm of a turned edge). Two objects of its 1.x layout, the lid and
the frying pan, have env-frame footprints that cross the true edge by 5.5 cm (both objects and the table are
turned about 45 deg to the env axes, so the footprint of each is twice its real width along the table; the
objects themselves are on the table): by the authored-object rule above they keep their 1.x spots, the
chairs under the table leave no way straight in, and the plan notes it. No layout had to be redrawn and no
cell fails (25 seeds x 8 envs of V-SC, SB-VRB, VSB-NOBJ, VB-POSE: 0 redraws before and after).

Since 2026-11-11 "standing on another object" has one definition too, `realm.environments.resting.rest_height`,
shared by the twin builder (authored layouts), `EnvSpec.riders` (what moves with an object) and
`EnvSpec.replace_object` (swapped supports and swapped riders): an object planned on a support rests on the
surface under its own footprint. For an ordinary support that is the top of its bounding box, as before, to
the bit. For an open container (a tray, a bowl, a pan) it is the highest point of the container's measured top
surface under the object's footprint plus a 2 mm clearance (`CONTAINER_REST_CLEARANCE`): the inner floor when
the footprint fits between the walls, the rim when it reaches over one. The footprint is the object's own
rectangle turned by its yaw, or the inscribed ellipse for a sphere, an upright cylinder and an asset measured
round in plan view (an orange). The planner measures nothing (it has no USD): `tooling/placement/top_profiles.py`
records the surface offline in `realm/config/objects/top_profiles.yaml` for every catalogue package and
registry stand-in -- a 24 x 24 height map of the render mesh and of every collider the asset can spawn with (a
part the collider ladder may close with one convex hull counts as that hull, so the plan never puts an object
inside a collider on either engine), kept only for assets whose top holds a basin. An asset without an entry
is not a container, and a container scaled down to where the ladder closes it (`open_above_scale`) is treated
as closed. Why: the put_banana_into_box twin planned its orange on the top plane of the tray's box, 5 cm
above the tray floor; with the 5 cm reset drop it fell 10 cm and left the tray in 1-2 of 8 envs on PhysX.
The scoring predicates agree without a change: an object on the inner floor is `INSIDE` (centre over the
target's footprint, bottom below its top), one on the rim plane is `ON TOP`, and `PLACE_INTO` accepts either.
A rider keeps its xy when its support is swapped, and follows the new support only where that one holds it:
on its box top, or on the floor of an open container. One the new support cannot hold -- it does not reach
under the rider's centre (the 10 cm bowl), or the rider's footprint reaches over its rim (the orange, 5 cm
from the centre of the 15-18 cm SB-VRB bowls) -- stands where the old support stood, on the table, and the
new support moves clear of it to the nearest free spot (`EnvSpec.replace_object`, `keep_on_support`;
2026-11-11). Until then such a rider was planned on the rim: it tumbled off it in every env (3-7 cm), and
with the bowls square to the table (the banana twin's box, where the tray had turned them 45 degrees) it left
`kitchenware_bowl_h01` at 1.6-2.4 m/s in 3 of 7 envs on PhysX. Not covered: `kitchenware_bowl_b01` has no
measured top (the profiler skips it), so a rider on it is planned on its box top and drops 5 cm into it.

| Task | 0 Default | 1 V-AUG | 2 V-VIEW | 3 V-SC | 4 V-LIGHT | 5-9 S-* | 10 B-HOBJ | 11 SB-NOUN | 12 SB-VRB | 13 VB-POSE | 14 VB-MOBJ | 15 VSB-NOBJ | 16 V-BG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 put_green_block_into_bowl | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 1 put_banana_into_box | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 2 rotate_marker | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 3 rotate_mug | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 4 pick_spoon | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 5 pick_water_bottle | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 6 stack_cubes | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | X |
| 7 push_switch | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | — | · | X | X | — | X |
| 8 open_drawer | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | X | — | X | — | — | X |
| 9 close_drawer | ✓ | ✓ | ✓ | ✓ | X | ✓ | ✓ | X | — | X | — | — | X |

Why X:

- V-BG room lighting: a work light where the room's own lights fall short (2026-11-14, branch
  `room-lights`). Every room has a ceiling over the table (3.0 m above the floor in office and hospital,
  4.2 m in simple_room, 9 m in the warehouse), so no dome or distant light reaches the table: not the
  room's dome, not DROID's stage dome, not the shared engine's studio dome and key light. Office and
  hospital have no local light that is switched on near the table (the office's 113 ceiling lights are
  authored invisible; the hospital has four small lights in vending machines more than 20 m away), so
  they were lit by the renderer's ambient term alone. Metal does not reflect that term, so cans,
  cutlery, metal pans and lids rendered almost black on both engines. The rule
  (`backgrounds.WORK_LIGHT`, `work_light_entity`): the scene builder sums the direct irradiance that the
  room's switched-on local lights give its work area, reading the room USD read-only. A room below 2000
  gets one downward disk light (radius 1 m, 1.6 m above the work surface; one per env, local) that makes
  up the difference. simple_room (2179) and the warehouse (5920) are above the target and get no light.
  Office and hospital (0) get the full light. It is spawned by code at scene build on both engines, and
  no asset file changes. The light follows the V-LIGHT draw: intensity times the scale, colour set to the
  draw's colour. The rooms' own authored lights still do not follow the draw (they never did).
  Before/after numbers are in [Status](Status-2026.md#v-bg-room-work-light--2026-11-14).
- V-BG, and any `--background room:NAME`: one env per wave in both engines
  (`realm.environments.waves.serial_required`, logged as a warning). Every Isaac Sim room carries
  infinite lights (simple_room, office and hospital a DomeLight, warehouse two DistantLights) and each
  env's copy lights every env of the wave: a 4-env V-BG wave showed each env its own room but lit by the
  others' (job 277278), and even one room in every env brightens the wave (2-env `room:office` mean 145
  vs 116 alone, `room:hospital` 196 vs 92 in DROID; 140 vs 107 and 208 vs 85 in the shared engine; jobs
  277283). Studio, `room` (walls) and HDRI backgrounds keep N-env waves (2-env studio: 0.4-0.5 mean
  absolute difference, render noise). The room work light is a local light under each env, but nothing
  limits it to that env. One env per wave still applies, and the work light does not change it.
- V-LIGHT: one env per wave on DROID too (`serial_required`, 2026-11-11). Under a twin's default
  background (its room panorama, `hdri:twin__<task>`) the panorama's dome light replaces the stage dome and
  carries most of the light; with only the stage's disk light following the draw, a 6.7x range of scales
  rendered almost the same image (gallery job 280221). The draw now scales and tints that dome
  (`backgrounds.dome_light_cfg`) and Kit RTX's ambient term (`lights.apply_ambient_light`:
  `/rtx/sceneDb/ambientLightIntensity` x `ambientLightColor`, a third to a half of the image on the twins),
  and both are global: RTX renders one dome, and a second one is ignored even when each is light-linked to
  its own env (job 280262). The room the cameras see needs nothing else: the panorama sphere / room proxy
  is drawn by its diffuse term under those lights, its emission is not visible (job 280272). There is no
  auto-exposure to undo the draw (`/rtx/post/histogram/enabled` false; tone mapping is the fixed ACES
  curve). A wave whose envs drew different lights by any other route is split into one-env scenes of the
  same plan (`layout.check_global_lights`). Cost: a V-LIGHT cell builds one scene per rollout instead of one
  per 8 and runs its rollouts one at a time, like V-BG (gallery: 11-14 s per extra one-env scene, a 5-example
  cell 130-180 s against 65 s as one wave). The range was tuned on fresh one-env scenes of four twins (job
  280301; `config/shared.py` has the numbers): 0.25x is the darkest scale at which every object still reads
  on the dark wood table of rotate_mug, 2x the brightest at which the white dice still separate from the
  white table of put_banana_into_box. Not wired: OVRTX's ambient term, the shared engine's.
- push_switch VB-POSE / VB-MOBJ, drawer SB-NOUN / VB-POSE: each env gets its own variant of a fixed-base
  or articulated object (switch, cabinet), which a Newton slot cannot hold
  (`layout.merge_view_variants`). PhysX runs them as one wave. On Newton the wave's plan runs one env at
  a time by itself (`realm.environments.waves.wave_plans`, logged like the room override, 2026-11-11): the
  plan, its RNG draws and run ids are those of the N-env wave, only the scenes are built one by one.

The ✓ cells where envs differ structurally (V-SC, SB-VRB, VB-MOBJ, VSB-NOBJ; the rest give every
env the same scene) rely on Newton shape padding ([Known issues](../Known-Issues.md)); probe 276527 built 11
of them as 8-env waves. On PhysX they are 8-env waves too: every per-env variant of a movable object is
one rigid body at its own prim in both engines (`layout.variant_body_at_prim`, 2026-11-11), so a wave whose
swapped receivers / main objects mix one-body packages and welded assemblies (twin pick_spoon,
pick_water_bottle, rotate_marker, stack_cubes SB-VRB; rotate_mug VSB-NOBJ) has one contact-filter form per
env and is no longer refused there. What a layout still refuses (per-env fixed-base / articulated variants
on Newton, articulated variants with different link counts anywhere) falls back to one-env waves of the
same plan automatically. Different tasks never share a wave: run one job per task.

The shared engine (G1, G1D, G1_unitree, YAM) runs V-BG, V-LIGHT and the structural settings (SB-NOUN,
SB-VRB, VB-MOBJ, VSB-NOBJ) one env per wave for every task (`realm.environments.waves`); its other
settings run as N-env waves. Its V-LIGHT rescales and turns the global studio dome and the distant key
light (its ambient term is not scaled). A shared V-BG
wave spawns only the room its episode drew: until `d39cb21` all four rooms were spawned and the others
hidden per env, which the OVRTX renderer on Newton never saw, so every shared V-BG episode showed
simple_room (jobs 277278 and 277284 on `fa8533d`).

### Shipped categories, DROID domains and object sampling (2026-11-12)

`realm/config/objects/simready_semantics.yaml` inventories all **2,677 NVIDIA packages**, using their
shipped Wikidata Q-codes, not an embedding assignment to 1.x category names. It records the Central export run,
repository listing revision, source hashes and per-package provenance. Central supplied the existing
assignments; missing/unindexed packages were supplemented from their root USD metadata. Local measured
packages retain their authored metadata and file hashes. Conflicting old/new codes are preserved;
any in-domain interpretation wins. There are 615 used Q-codes. The 227-entry measured geometry catalogue
remains the executable pool: an inventory entry alone is not permission to spawn an unmeasured asset.

`simready_droid_split.yaml` is the category-level crosswalk from the 267 REALM 1.x DROID in-domain
categories to shipped Q-codes. Direct matches and accepted neighbours are explicit, with reasons
(e.g. tangerines alongside oranges, sweet potatoes alongside potatoes, drinking glasses alongside cups).
The 15 source categories with no selected counterpart are listed rather than forced into a nearby code.
This conservatively approximates the historical familiarity split; it does not establish checkpoint
training exposure or original benchmark parity. No WordNet taxonomy or per-package reclassification is used.

Package membership: **1,104 in domain, 1,447 OOD, 126 unresolved/broad**. Every package has source metadata;
unresolved here means its code is too broad or unsuitable for this domain decision, not a failed download.
Unknown packages and ambiguous codes are excluded from OOD sampling. The embedding assignment files and
assignment tool have been removed. Recreate the inventory and counts offline/online as follows:

```sh
# Needs OpenUSD and network; cache USD metadata only, not textures/geometry dependencies.
python tooling/catalog/import_simready_semantics.py --cache tmp/simready_inventory/import \
  --local-root /path/to/realm_assets/simready
uv run python tooling/catalog/report_semantics.py --out tmp/simready_inventory/review
```

- **VSB-NOBJ:** draw only outside the expanded in-domain set, with known geometry and largest extent
  <= 0.15 m; exclude the original category and ambiguous instruction nouns. The measured DROID pool is
  15 packages. Never top up from in-domain/unknown objects; fewer than five candidates fails explicitly.
  Shared-engine NVIDIA stand-ins use the same shipped rule, rather than their 1.x slot names. Exact
  non-NVIDIA matches and REALM-authored props retain their declared categories, with familiar external
  category names excluded too (seven eligible registry models). CLOSE external stand-ins without shipped
  category evidence are excluded. This is an explicit mixed-source boundary, not an NVIDIA assignment.
- **V-SC:** exclude the main's and receiver's shipped categories and matching noun kinds, including objects
  expressed as registry USD wrappers. The shared engine also filters by the actual NVIDIA stand-in identity.
  Candidate ordering is sorted and all draws remain in the seeded planner.
- **SB-VRB:** `put` samples semantic containers with a measured
  basin that stays open under the planned rescale; `stack` samples plates, trays or cutting boards.
  Closed boxes, forks, tomatoes and arbitrary fallback draws are excluded. The receiver cannot share the
  main's shipped category or an ambiguous scene noun. Stacking supports are placed on their broad face
  (shipped cutting boards stand on edge). Pick/rotate alternatives retain an unused support
  slot to keep DROID wave topology uniform. The shared engine only offers a placement verb
  when its existing target has a suitable category. These rules establish semantic suitability and an
  authored opening, not successful grasping, fit of every main object, or full rollout solvability.

### Reviewed DROID semantic caches (2026-11-12)

`realm/config/twins/semantic_variants.yaml` is the canonical cache for all ten twins: three reviewed
alternatives per kind, **150 prompts**. `build_twins.py` uses this file instead of the removed desk
scenes' language. The active task YAMLs contain the same lists. Drawer S-LANG now uses those lists,
including the correct opening/closing verb, instead of the old synonym branch that retained articles.

| Kind | What it tests |
|---|---|
| S-PROP | Identify the referent by visible colour, material or shape |
| S-LANG | Similar action verbs; remove articles |
| S-MO | Identify the referent through spatial relationships in the actual scene |
| S-AFF | Human needs and uses, such as drinking to quench thirst or eating soup |
| S-INT | World knowledge, such as H2O, chlorophyll, emeralds or electrical circuits |

Reviewed images: eight Default tasks in `tmp/gallery/full_992d308`, plus the drawer reset sheets under
`tmp/twins/renders`. The caches remove stale tray/wooden-box language, absent-object anchors and category
claims about white blocks that merely stand in for old food assets. Relations avoid camera-dependent
left/right claims. Primitive blocks retain colour qualifiers where a generic use alone cannot identify
one of several otherwise equivalent pieces. S-* changes language only; task geometry and scoring stay put.

```sh
uv run python tooling/gallery/semantic_review.py --gallery tmp/gallery/full_992d308 --out tmp/semantic_review
```

The review page pairs current prompts with existing images and records image hashes; it does not relabel
historical images as fresh GPU evidence. The separate shared task catalogue retains its own scenes/caches
and still needs an independent visual language review. Targeted PhysX sampling checks completed 5/5 cells
(job 281277; see Status), including the cutting-board posture correction. The maintainer accepted the
current non-drawer PhysX + Kit phase on 2026-11-12 without additional validation runs. A category-filter
change does not require rerunning unaffected perturbations or simulator/controller/render checks.
Newton, shared-task language and catalogue expansion remain separate future work. The commands below
are reference examples for a future requested diagnostic, not work owed for this merge:

```sh
# Example targeted diagnostic: one affected cell per GPU-container process; drawers remain disabled.
python tooling/gallery/render.py --sim_preset physx --viz none --cell pick_spoon:SB-VRB \
  --out /logs/sampling-next --seed 1234 --examples 5
# Select a cell/preset appropriate to the future change; do not launch a blanket rerun.
# Shared-engine physical smoke acceptance, from the host on a dedicated GPU allocation:
uv run python tests/run_suite.py --level e2e --jobid JOB_ID --strict \
  --out tmp/verification/shipped-sampling-e2e.json --junit-xml tmp/verification/shipped-sampling-e2e.xml
```

```sh
uv run python -m realm validate --matrix --out tmp/verification/matrix.json
```

The matrix compiles plans and executable rubrics; ready does not mean physically solvable.
Use [Verification](../Verification-Protocol.md) for execution and positive/negative scoring checks.

### DROID perturbations: differences from REALM 1.x (moved from the module docstrings, 2026-11-16)

Moved verbatim from `realm/environments/perturbations/*.py`; the docstrings keep what each perturbation
mutates and its draw order.

- **V-SC** (`v_sc.py`). Draw order: the initial distractor draw (1.x: build time), one draw per distractor
  for the swap, then the placement pass. Deliberate differences from 1.x: the distractors are placed AFTER
  the swap, with the footprints and heights of the models that are actually spawned (1.x re-added the new
  model at the PRE-placement pose, which silently discarded the placement draws; placing the old models and
  keeping their centres put swapped models up to 4 cm into the desk, in mid-air or overlapping their
  neighbours); the "other category" rule excludes the distractor's own catalogue category (1.x excluded its
  whole 1.x asset-set theme, a table that no longer exists); sampling prefers entries that already fit
  DISTRACTOR_MAX_DIM (see object_sampling); a distractor that does not fit in the spawn bbox goes elsewhere
  on the support top (`placement` fallback) instead of being dropped onto whatever is under a random point;
  the sampling rectangle is the spawn bbox clipped to the support top (`footprints.placement_region`: no
  overhang, and a spawn bbox off the support -- the push_switch twin's, at the switch -- puts the
  distractors on the support instead of in mid-air).
- **VSB-NOBJ** (`vsb_nobj.py`). 1.x drew from any non-DROID 1.x category and shrank the model to 0.15 m;
  here only models that already fit are drawn. A draw whose noun another object of the scene already
  carries (a cup beside pick_spoon's paper cup) is drawn again: the instruction must name one object. Push
  and the drawer tasks are refused: 1.x drew a replacement switch / cabinet model from the 1.x asset set, and
  SimReady has no articulated alternates (see UNSUPPORTED_BY_PERTURBATION).
- **VB-MOBJ** (`vb_mobj.py`). Deliberate differences from 1.x: a rescaled fixed-base object (the switch)
  stays fixed; 1.x re-added it as a free body. A free object keeps its AABB bottom (`ObjectSpec.resize`):
  1.x dropped the rescaled object and let it settle, keeping only the centre would sink a taller object
  into the desk or hang a shorter one above it.
- **VB-POSE** (`vb_pose.py`). The switch's lateral axis is env y (in 1.x's scene the robot faced +y so "x"
  was lateral). Deliberate differences from 1.x: the yaw is drawn before the position, so the sampler tests
  the turned footprint that is spawned (one rule for clearance and edges alike); the drawer yaw clip
  (DRAWER_YAW_CLIP_*) is applied to the yaw OFFSET from the authored orientation rather than to the
  absolute scene yaw (the authored yaw in the 1.x scene was ~0.17 rad, inside the absolute clip window; in
  2.0 the cabinet faces the robot at yaw pi, where an absolute clip to [0, 0.57] would be meaningless);
  DRAWER_Z_OFFSET is not applied (positions are AABB centres on the surface); objects are not dropped and
  settled; the kept objects block their real footprints (1.x shrank them to DISTRACTOR_MAX_DIM for the
  collision test only, the switch panel included).
- **Object sampling** (`object_sampling.py`). Deliberate difference from 1.x: 1.x drew from every
  installed 1.x asset-set model and shrank an oversize draw afterwards. 2.0 first draws among entries whose
  extent already fits `max_dim` and only tops up (then shrinks) from the unfiltered pool when that leaves
  fewer than requested.
- **B-HOBJ** (`b_hobj.py`): the six factors are drawn in the 1.x order and clipped at MASS_CLIP_KG as 1.x
  did. **SB-NOUN** (`sb_noun.py`): re-pointing the drawer joint is a no-op for "top", as in 1.x.

### DROID perturbations: full docstrings and comments (moved from the code, 2026-11-16, T8 round 2)

The code keeps one-line docstrings and the draw-order constraints; the full text each one replaced is kept here
verbatim (whitespace joined), per file and function. The live rules are in [Tasks and perturbations](../Tasks-and-Perturbations.md#settings).

- **`realm/environments/perturbations/_context.py`**
  - `(module)`: PlanContext: everything a perturbation may read besides the EnvSpec it mutates and the rng. Built once per ``build_plan`` call by ``realm/environments/planner.py`` and shared by every env of the wave. Perturbations treat it as read-only.
  - comments: the task YAML, as loaded / the stage YAML, as loaded / config/env/cameras.yaml / base_height, wrist_camera, ... / cameras at their native resolution (--full-res)
- **`realm/environments/perturbations/b_hobj.py`**
  - `(module)`: B-HOBJ: hidden physical properties of the main object. Mutates ``spec.main_object().physics``: six log-uniform factors from ONE ``rng.uniform(-1, 1, size=6)`` draw, in this order -- mass, joint max velocity, joint max effort, joint stiffness, joint damping, joint friction -- plus ``mass_clip_kg`` so the builder clips the scaled link masses at MASS_CLIP_KG. Rigid bodies only use ``mass_scale``; the joint factors apply to articulated main objects (the cabinet, the switch).
- **`realm/environments/perturbations/object_sampling.py`**
  - `(module)`: Drawing objects out of the SimReady catalogue for the perturbations that change WHICH objects a scene contains: V-SC (distractors), VSB-NOBJ (the main object), SB-VRB (the receiver). The draw is ``rng.choice`` without replacement over the SORTED candidate list, so a plan is a pure function of the rng state and the catalogue content. Production catalogues provide indexed ``candidates``; tiny fakes can retain only ``categories`` / ``by_category`` and entry fields. Entries whose extent already fits ``max_dim`` are drawn first; the unfiltered pool only tops up (then shrinks) when that leaves fewer than requested.
  - `sample_objects`: ``n`` catalogue entries for new scene objects. ``categories`` (several) wins over ``category`` (one). Draw 1: among entries that fit ``max_dim``; draw 2 (only if short): among the rest, which the caller shrinks. May return fewer than ``n``, including [] -- callers that index the result must guard for it.
- **`realm/environments/perturbations/out_of_domain.py`**
  - `(module)`: Out-of-domain sampling shared by both planners. NVIDIA packages use shipped Wikidata identities plus the reviewed DROID category crosswalk. Unknown/broad identities are excluded. Non-NVIDIA exact matches and REALM-authored registry models retain their declared 1.x category identities, with the expanded familiar-category rule applied. Only measured rigid assets that fit the caller's size cap can enter a pool; it is never widened.
  - the retired 1.x category-split lookup: 1.x category -> ``in_domain`` | ``out_of_domain`` | ``unlisted``. A category on both 1.x lists is in domain: DROID contains it.
  - `catalog_pool`: Catalogue entries (sorted by package) VSB-NOBJ may draw: out of domain, largest extent at most ``max_dim``, not of the excluded catalogue categories / packages. The out-of-domain set is the assignment file's (``records`` to override), or the catalogue's own ``out_of_domain_packages`` attribute for an in-memory catalogue that is not the SimReady one.
  - `registry_pool`: Sorted 1.x ``<category>/<model>`` registry keys VSB-NOBJ may draw: rigid models of an out-of-domain category, largest extent at most ``max_dim``, not of ``exclude_category``.
  - comments: test fakes carry their own set / External exact matches and REALM-authored props retain their declared category. / A NVIDIA stand-in always uses NVIDIA semantics, even if its registry slot says otherwise.
- **`realm/environments/perturbations/receivers.py`**
  - `support_orientation`: Lay a stacking support on its broad face; source cutting boards often stand on edge. Extents remain in the native asset frame. Only the ObjectSpec quaternion changes, so normal env-frame footprint/height placement accounts for the rotation before any simulator is built.
  - `allowed`: No unrestricted fallback. NVIDIA uses its Q-codes; other sources use declared categories. A newly drawn NVIDIA containment receiver also needs a measured basin that survives the planner's scale cap. This excludes sealed boxes and colliders that close a small cavity.
- **`realm/environments/perturbations/registry.py`**
  - `(module)`: Name -> implementation table for REALM's perturbations. A run applies the perturbation its command line names: ``realm/eval.py`` indexes ``SUPPORTED_PERTURBATIONS`` by id and hands the name to ``planner.build_plan``, which calls ``PERTURBATION_FNS[name](env_spec, rng, ctx)`` once per env. Every entry is a pure function of (EnvSpec, numpy Generator, PlanContext) that mutates the EnvSpec in place; the draw order inside it is the specification of that perturbation. REALM does not implement V-OBJ, VB-ISC, VS-PROP, SB-ADV or SB-SMO.
- **`realm/environments/perturbations/sb_noun.py`**
  - `(module)`: SB-NOUN: point the task at a different object that is already in the scene. Drawer tasks: ``rng.choice(DRAWER_LOCATION_ADJECTIVES)`` picks "middle" or "top"; the instruction's "top" becomes that adjective and ``main.articulation["joint"]`` is re-pointed through the config's ``joints_by_location`` table (a no-op for "top"). Every other task: one ``rng.integers(len(candidates))`` draw promotes that distractor to the main role -- the old main object becomes a distractor, nothing moves -- and the instruction's ``instruction_obj_to_replace`` is replaced by the promoted object's noun. The noun describes the rendered asset (``realm.assets.nouns``: the stand-in's own label, a primitive's colour and shape), and the candidates are the distractors whose noun no other object of the scene carries ("the white block" beside a second white block names nothing) and that do not already stand in or on the task's target. The push task has no distractor to promote: refused via UNSUPPORTED_BY_PERTURBATION. Re-targeting an object the policy can already see (not a catalogue draw) is what makes SB-NOUN a semantic+behavioural perturbation distinct from VSB-NOBJ.
  - `promotable`: The distractors an instruction can ask for: those whose noun no other object of the scene shares, and that do not already stand in or on the task's target (the orange in put_banana_into_box's box: "put the orange in the box" would be done at reset).
- **`realm/environments/perturbations/sb_vrb.py`**
  - `(module)`: SB-VRB: swap the verb -- a compatible task type with its own rubric, and a receiver object. Mutates ``spec.task_type``, ``spec.instruction`` and (for tasks without a target) ``spec.objects``, in this order: 1. refuse the gated task types (drawers); a task type with an empty COMPATIBILITY_MATRIX entry (push) is a deliberate no-op; 2. draw the new task type: ``rng.integers(len(candidates))``; 3. for a new put/stack task, draw a receiver permitted by its shipped category and relation; containment draws also require a measured basin that remains open at the planned scale; 4. spawn or replace the target, avoiding ambiguous nouns and the main's category. Non-placement verbs keep an unused support slot for uniform wave topology. There is no arbitrary fallback; 5. rebuild the instruction from VERB_PHRASE, ``instruction_obj_to_replace`` and the receiver's noun.
  - comments: Every env in the wave keeps a receiver slot, including pick/rotate alternatives, so / Newton sees identical object topology. An unused receiver still takes a sensible support. / a larger receiver may grow into a neighbour
- **`realm/environments/perturbations/semantic.py`**
  - `(module)`: S-PROP / S-MO / S-AFF / S-INT / S-LANG: instruction rewrites from the task's cached lists. Each mutates ``spec.instruction`` only. The cached variants: one ``rng.integers`` draw. S-LANG with a ``synonyms`` table (the drawer tasks): with probability n_cached / (n_synonym_combinations + n_cached) use a cached sentence (one ``rng.random`` draw), otherwise draw which synonym slots to replace (``rng.integers(2, size=n)``), force one slot (``rng.integers(n)``) and pick a synonym per replaced occurrence (``rng.choice``), then ``.capitalize()`` the result.
- **`realm/environments/perturbations/v_aug.py`**
  - `(module)`: V-AUG: sharpness and brightness change on every camera image. Mutates ``spec.image_aug = {"sigma", "alpha"}`` -- two uniform draws in (-1, 1), sigma then alpha, after the scene-side perturbations. The sign of a draw is the direction, its magnitude maps onto the range in ``realm.config.shared``: ``sigma`` > 0 blurs with that Gaussian sigma, ``sigma`` < 0 sharpens with an unsharp mask of |sigma|; ``alpha`` brightens or darkens by a log-uniform factor. Each direction is equally likely and no draw is near "no change". The scene is untouched; ``augment_image`` is what the environment applies to each rendered image when ``image_aug`` is set.
  - `augment_image`: One HxWx3 uint8 image blurred (``sigma`` > 0) or sharpened (``sigma`` < 0: the image plus its difference from the |sigma| blur), then scaled by ``alpha`` (cv2 imported lazily).
  - `augment_frames`: V-AUG on one camera's batch, as both engines apply it: frame ``i`` gets ``augs[i]`` (``{"sigma", "alpha"}``); frames without one, or past ``len(augs)``, are kept. ``images`` is never modified: the result is a copy, or ``images`` itself when no frame is augmented.
- **`realm/environments/perturbations/v_light.py`**
  - `(module)`: V-LIGHT: one random brightness and one colour temperature on the stage lights. ``draw_light`` is the draw both engines record: ``scale`` log-uniform in LIGHT_SCALE_RANGE (as likely to halve as to double, leaning dark), then a colour temperature uniform in mired over LIGHT_TEMPERATURE_RANGE_K (warm lamp to blue sky, a third of the draws cooler than white), two draws. DROID multiplies the authored intensity of every ``LightSpec`` -- dome included, so a dark draw darkens the whole scene rather than only the key light -- and sets the colour on all of them so the scene reads as one illuminant. The draw is also recorded as ``extras["light"]``: a background that brings its own dome and backdrop (``hdri:``, the twins' room panoramas) replaces the stage dome, and the scene builder scales and tints that dome (``realm.sim.backgrounds.dome_light_cfg``) and the renderer's ambient term (``realm.sim.lights.apply_ambient_light``) by the same draw, so the table, the objects, the robot and the room behind them darken, brighten and change colour together. Raises if the stage has no light at all rather than silently duplicating Default.
  - `blackbody_rgb`: Linear-ish RGB of a blackbody at ``kelvin`` (1000-40000 K), the largest channel at 1 (Tanner Helland's fit to the CIE 1964 10-degree colour matching functions): 2700 K reads warm orange, 6600 K white, 9000 K pale blue.
- **`realm/environments/perturbations/v_sc.py`**
  - `(module)`: V-SC: a cluttered scene -- extra distractors, re-placed, every distractor a random model. Mutates ``spec.objects``: appends V_SC_NUM_DISTRACTORS catalogue draws as distractors, swaps each distractor's asset for a draw from another catalogue category (not the main's or target's either), capped at DISTRACTOR_MAX_DIM, then re-places every distractor, with the footprint of the model that is spawned, by ``placement.place_within`` in the spawn bbox clipped to the support top (``footprints.placement_region``); main and target keep their authored poses. Draw order: the extra distractors, one draw per distractor for the swap, then the placement pass.
  - comments: Authored twins are USD registry wrappers rather than catalogue ObjectSpecs. Their rendered / category must be protected too; filtering only kind='simready' misses every such main. / extra distractors / translation: the swapped distractors placed, main / target kept / the switch panel; anything else on the support top
- **`realm/environments/perturbations/v_view.py`**
  - `(module)`: V-VIEW: the external cameras take the poses of one real DROID episode. Mutates the external ``CameraSpec``s (position / orientation) of ``spec``; nothing else. The pool is the ``droid_realm_ep_<episode>_cam1|cam2`` entries of ``config/env/camera_extrinsics.yaml``: the two external cameras of every DROID episode whose calibrated pair passes the converter's validity checks (tooling/task_authoring/convert_droid_extrinsics.py) and whose cameras are level to within V_VIEW_MAX_ROLL_DEG (a strongly rolled view is almost always a bad calibration). One ``rng.integers(len(pool))`` draw picks an episode; ``external_0`` takes its ``cam1`` and ``external_1`` (multi-view) its ``cam2``, so the two views are a pair that was really mounted together. No jitter: every drawn view is a camera placement that exists in DROID. The named poses of the table (``default``, ``CP*``, the ``ep_*`` picks) are task defaults and are never drawn. A drawn placement must show the task to whoever looks (:func:`admissible`): the camera clear of the robot and of solid scenery, the main object in the frame with a free line of sight, the robot not filling the image (``realm.environments.view_rules``). The viewer is ``ctx.view_rig``: DROID's external optics and arm by default, another embodiment's head camera and body when its transfer plans the scene (``realm.environments.bimanual.twins``); the rule is the same code for both. An inadmissible draw is redrawn from the same stream, so an admissible first draw consumes exactly the one draw it always did and the result is uniform over the admissible placements. V_VIEW_TRIES inadmissible draws in a row refuse the cell: under 5 % of DROID's placements can then show it. Drawer tasks stay pinned to ``DRAWER_V_VIEW_KEYS`` (no draw).
  - `camera_roll_deg`: Roll about the optical axis (degrees) of cameras with ``rot_xyzw`` (N, 4) in a frame whose z is up (the robot base): the angle of the image's horizontal axis out of the horizontal plane. USD camera axes: -Z forward, +Y up, +X right. A camera looking straight up or down has no defined roll: 0.
  - `droid_pool`: Episode stems (``droid_realm_ep_000123``) that have both cameras and neither rolled by more than V_VIEW_MAX_ROLL_DEG, in table order; cached per table (the shared, never-mutated dict of ``load_pose_table``).
  - `admissible`: Why the camera ``poses`` [(position, orientation xyzw OpenGL), ...] cannot be this plan's views for the viewer ``rig`` (``view_setup.droid_rig`` / ``shared_rig``); empty when they can.
  - comments: Draws before a cell is refused. 64 misses in a row put the admissible share of the pool under / 4.6 % at 95 % confidence.
- **`realm/environments/perturbations/vb_mobj.py`**
  - `(module)`: VB-MOBJ: rescale the main object by a random per-axis factor. Mutates ``spec.main_object().bounding_box`` (asset-frame extent) by :func:`draw_scale_factors` (RESCALE_MAX_TRIES attempts; the last is used as-is if none qualifies). Primitives take the raw factors; catalogue / USD objects are clipped to TABLETOP_BBOX_CLIP (DRAWER_BBOX_CLIP for cabinets, gated). The anchor is the authored extent, never a rescaled one. A fixed-base object (the switch) scales about its centre and stays fixed; a free one keeps its AABB bottom (``ObjectSpec.resize``) and, grown into a neighbour or past the edge, moves to the nearest free spot (``legalize.keep_on_support``, no draw).
  - comments: free on its support: keep the AABB bottom on it / grown into a neighbour: nearest free spot
- **`realm/environments/perturbations/vb_pose.py`**
  - `(module)`: VB-POSE: re-sample where the main object sits (and the switch's height / lateral offset). Mutates object positions / orientations on ``spec``. Draw order: push (switch): ``rng.uniform(-SWITCH_DZ_RANGE, +)`` on z, then ``rng.uniform(-SWITCH_DXY_RANGE, +)`` on the lateral axis (env y). everything else: yaw noise on the main object first: drawers N(DRAWER_YAW_NOISE_MEAN, _STD) with DRAWER_YAW_CLIP_* applied to the offset from the authored yaw, tabletop N(0, TABLETOP_YAW_NOISE_STD) -- three normal draws either way; then ``placement.place_within`` in the spawn bbox clipped to the support top (``footprints.placement_region``): the main re-placed with its turned footprint, the target, distractors and immutables kept at their full footprints.
  - comments: The yaw first: the sampler then keeps the turned footprint clear of the neighbours and the edges. / The spawn bbox on the support top; when the turned footprint has no room there, the support within / one footprint of the spawn bbox, still within reach. / A fixed-base main (the desk cabinet) is not dropped, so the edge margin does not apply to it. / Clip every sampling rung, including the whole-support fallbacks. The / shape still rejects the corners of a disc or turned rectangle.
- **`realm/environments/perturbations/vsb_nobj.py`**
  - `(module)`: VSB-NOBJ: replace the main object with one from a category the DROID data does not contain. Mutates the main ObjectSpec (same name, role, position and, for tabletop tasks, orientation; new asset, native extent, label) and ``spec.instruction`` (``instruction_obj_to_replace`` -> the new noun). One draw from ``out_of_domain.catalog_pool`` without the main's own category, capped at GRASPABLE_MAX_DIM; a pool smaller than VSB_NOBJ_MIN_POOL is a plan-time error, never widened. A draw whose noun another object of the scene carries is drawn again, once, among the free nouns; an unambiguous first draw costs no extra rng call. A replacement grown into a neighbour or past the edge moves to the nearest free spot (``legalize.keep_on_support``, no draw). Push and drawer tasks are refused: SimReady has no articulated alternates.
  - comments: "put the box in the box" names nothing either / a second cup beside the scene's cup: "the cup" names neither / a larger model may grow into a neighbour

### Plan, layout and scoring docstrings and comments (moved from `realm/environments/*.py`, 2026-11-16, T8 round 2)

The code keeps one-line docstrings and the unit, frame, quaternion-order, draw-order and bit-identity statements;
the full text each one replaced is kept here verbatim (whitespace joined), per file and function. `env.py` was
not part of this round. The live rules are on [Tasks and perturbations](../Tasks-and-Perturbations.md) and
[Architecture](../Architecture.md).

- **`realm/environments/availability.py`**
  - `require_gripper_engine`: Swappable grippers run on PhysX + Kit only; Newton is parked until it is stable. ``gripper``: its name or None for the stock hand.
- **`realm/environments/env_logic.py`**
  - `(module)`: What ``RealmEnv`` (realm/environments/env.py) decides without the simulator: binding a plan to its scorer, assembling the wave's states and :class:`Snapshot` from host arrays, scoring, the stage matrix, the per-env :class:`EnvView`, the EE re-solve schedule and the gripper target write. Host-importable: numpy and scipy only.
  - `ee_resolve_substeps`: The physics substeps of a control step at which the EE modes re-solve the held command from the current state: at the 1.x rate (every 2nd Newton 240 Hz substep, every PhysX 120 Hz substep), never substep 0.
  - `DroidWaveLogic`: The host half of ``RealmEnv``: the plan's scorer and views, and the states it scores. The env sets ``h`` (``SceneHandles``), ``num_envs``, ``definition``, ``_origins``, ``_progress_values`` and ``timings``.
  - `DroidWaveLogic._assemble_states`: The wave's states from one host ``snapshot`` of the scene (``realm.sim.arrays.snapshot_tensors`` of ``body_pos`` / ``body_quat`` / ``joint_pos`` and ``("pose" | "joints", object key)``) and the contact scalars ``(finger, main, target, env contact, self contact)``: one :class:`EnvState` per env and the :class:`Snapshot` the scorer observes.
  - `DroidWaveLogic.stage_flags`: (stage names, (N, K) bool): the stages each env has passed, from the ladders of the wave scorer's task-type groups. Names in first-seen order across the groups; False where an env's task has no such stage.
  - `EnvView.is_placed_on_target`: 1.x ``rollout.is_placed_on_target``: main object Inside or OnTop of the target (no grasp test; ``rollout.py`` gates it on PLACEMENT_TASK_TYPES).
  - comments: REALM 1.x re-solved the DROID EE command on every OmniGibson physics step (120 Hz default, / simulator.py _on_physics_step -> controller.step), from the current pose and joints. / The contact sensors filter env 0's object names (EnvState keys the forces by them): an env whose / main object has another name (SB-NOUN) reads no main-object force, or the target's. / The target body's rows (an env without a target repeats its main object; its group reads no target).
- **`realm/environments/footprints.py`**
  - `fixed_obstacles`: Immutable stage / task objects whose footprint overlaps ``region`` (default: the spawn bbox; e.g. the switch's mounting panel). They are kept in place and only block the sampled positions; scenery outside the region (the back wall) does not take part at all. ``region`` is a spawn-bbox-like dict or an ``(x_min, x_max, y_min, y_max)`` tuple.
  - `placement_region`: ``(region, support)`` for ``realm.placement.place_within``: the spawn bbox clipped to the usable top of the stage's surface object (its env-frame footprint -- the inscribed disc of a round top, the table's own rectangle of one turned off the env axes -- inset by ``margin``, at the top's height) and that usable top itself (a ``realm.placement.Top``), where an object that does not fit in the spawn bbox may stand (``realm.placement.support_region``). A spawn bbox that is not on the surface top (the push_switch twin's, at the wall-mounted switch) is replaced by the whole usable top, with a note on the spec. ``grow`` (metres) limits the support to the spawn bbox grown by that much on every side, for objects that must stay within reach. Raises ``PlacementError`` when the stage has no surface of known size: nothing can be verified to stand on it.
  - `round_top`: Whether the stage surface's top is round (``extras["surface_top"] == "disc"``, from the stage entry's ``top_shape``): its usable top is the inscribed disc, not the bounding square.
  - `turned_top`: The stage's declaration of a rectangular top turned off the env axes (``extras["surface_top"]`` ``{"shape": "rectangle", "extent": [x, y], "yaw_deg": d}``, from the stage entry's ``top_rectangle``, which the twin builder measures): the usable top is that rectangle in the table's own frame, not its env-frame bounding box. None for a top along the env axes (no entry: its arithmetic is the bounding box's, unchanged) and for a round one.
  - `top_extent`: Extent of the surface's top as ``realm.placement.support_top`` takes it: the turned box's env-frame AABB; for a round top the surface's own extent (a disc's AABB does not grow with the yaw; the coffee table's turned box reads 1.03 m across, its top is 0.75 m); for a rectangular top turned off the env axes its measured own-frame extent (``turned_top``).
  - `surface_top`: The top of the stage's surface object inset by ``margin`` (a ``realm.placement.Top``: the one footprint definition of the sampler, the nearest free spot and the validity checks), or None when the stage has no surface of known size.
  - `_neighbours`: What ``obj`` must keep clear of: every other object of known size but itself, its riders, the surface, and the fixed scenery whose footprint does not reach the surface's (the sampler's ``fixed_obstacles`` over the support: the switch panel and the wall count, a chair pushed under the table counts, the back wall does not).
  - `crossing`: Names of the neighbours (``_neighbours``) whose env-frame footprint ``obj``'s overlaps by more than CROSSING_MIN_OVERLAP_M: a partial overlap of the authored layout, a container and its content.
  - `leaves_support`: Whether ``obj``'s footprint reaches past the top of the stage's surface object (``surface_top``: past the disc of a round one, past the table's own rectangle of a turned one).
  - `footprints`: ``(x, y, half_width, half_depth)`` env-frame footprints of ``objects`` as ``realm.placement.nearest_spot`` reserves them; ``grow`` ({name: metres}) widens a footprint by that much on every side.
- **`realm/environments/layout_rules.py`**
  - `(module)`: The plan's layout rules, in the one order the planner applies them (``legalize``). No draw: the plan RNG is untouched, and the order of the rules is part of the plan (tests/test_plan_golden.py, tests/test_layout_rules.py). ``authored`` runs on the task's own layout (``planner.build_env_spec``), ``perturbed`` on every env's final layout after its perturbation (``planner.build_plan``). Each rule moves objects with ``legalize.move_to_nearest_free`` and notes what it did on the spec.
  - `legalize`: Apply the ``LAYOUT_RULES`` of ``stage`` (``authored`` / ``perturbed``) to ``spec`` in order; ``{rule name: its result}``. ``PlacementError`` from a rule propagates (the planner redraws the layout).
  - comments: An authored object past the support's edge (the rotate_marker twin's plate) stands on the usable top; the / layout's own overlaps stay, and so does one that stands and could only come in by rearranging neighbours. / Every free object on a stable rest of its own shape at its own size, once, on the final layout: a swap / inherits the AUTHORED orientation of the object it replaces, never a turn made for that object's shape. / Two solids planned inside one another are a spawn in contact: the lower-ranked one moves. On the perturbed / layout too: a swapped or rescaled object keeps the box crossings of the one it replaced. / No movable object inside the robot that will stand there (``robot_boxes``; None: the plan's DROID arm).
- **`realm/environments/legalize.py`**
  - `(module)`: The layout rules' moves (``layout_rules.LAYOUT_RULES``): objects to the nearest free spot on the usable top. No draw: the plan RNG is untouched.
  - `move_to_nearest_free`: The one move every layout rule makes: ``obj`` with its riders to the free spot nearest to where it stands on the usable top, at the layout gap (``realm.placement.nearest_spot``; no draw, the plan RNG is untouched). ``placed``: the footprints to keep clear of (default: ``footprints`` of its ``_neighbours``); ``support``: the usable top (default: ``placement_region``'s, which may note on the spec that the spawn bbox is off the top). The move is noted ``placement: <obj> <why> at <was>; moved to the nearest free spot <to>`` (``why`` None: no note, the caller writes its own). With no free spot, ``kept`` None raises ``PlacementError``; else the plan's notes say ``placement: <kept> at <was>; no free spot, kept``. Returns ``(was, to)`` rounded to the mm, or None when kept.
  - `keep_on_support`: The support rule for an object that stands at an authored spot with a footprint the layout did not plan for: a main swapped for another model (VSB-NOBJ, SB-VRB) or rescaled (VB-MOBJ), an object authored past the support's edge (the rotate_marker twin's plate). When its footprint leaves the top of the surface or crosses a neighbour not in ``allowed_crossings`` (``crossing`` of the object it replaced: the layout's own overlaps stay), it moves to the free spot nearest to where it stands on the usable top, at the layout gap (``move_to_nearest_free``), with its riders. Fixed-base objects (the switch, the cabinets) never move. Returns whether it moved; raises ``PlacementError`` when there is no such spot. ``authored`` (the planner, on the task's own layout): an object whose centre is on the top stands where the 1.x layout put it, so it only moves when it can go straight in -- the nearest free spot is, within the layout gap, as near as the nearest spot with no neighbour in the way (the plate: 7.6 cm). When the neighbours would force a detour, or no spot holds its whole footprint (the banana twin's tray, turned 45 deg, has a 40 cm footprint on the 75 cm round table), rearranging the layout is the larger change: it stays and the plan's notes say so. One whose centre is off the top always moves.
  - `authored_detour`: How much farther (metres) the nearest free spot from ``at`` is than the nearest spot on ``support`` with nothing placed (``keep_on_support(authored=True)``: the neighbours' detour); None when either has no spot.
  - `keep_authored_on_support`: ``keep_on_support(authored=True)`` for every free object of the task's own layout whose footprint leaves the support (its own crossings are the layout's and stay); the names moved.
  - `replace_on_support`: Put ``new`` in the slot of the object of its name (``EnvSpec.replace_object``) and keep it on the support with the crossings of the one it replaced (``keep_on_support``); whether it moved.
  - `separate_solids`: Give an object planned inside another solid its own spot; the names moved. The planner applies it to the authored layout and again to the perturbed one: an object swapped or rescaled at an authored spot keeps the box crossings of the one it replaced (``keep_on_support``), and a rectangular tray in the place of a round bowl turns the bowl's crossing with a knife into 2.9 mm of solid overlap. A layout's partial overlaps stay where they are overlaps of boxes only (a knife across the box of a round bowl, anything in or across an open container). Two solids whose footprints interpenetrate (``realm.environments.resting.solid_overlap``) are a spawn in contact: the lower-ranked one (a distractor before an immutable, a target, the main; the later one among equals) moves with its riders to the free spot nearest to where it stands, at the layout gap (``realm.placement.nearest_spot``; no draw, the plan RNG is untouched). Fixed-base objects never move. When no spot is free the pair stays and the plan's notes say so.
  - `pinch_pairs`: ``(heavy, light)`` pairs of movable objects of known mass where ``light`` weighs under ``1/ratio`` of ``heavy`` and ``heavy`` stands on it (a rider of it) or can fall onto it: ``heavy`` is taller than its narrowest footprint side (it can topple) and ``light``'s footprint lies within ``heavy``'s height of ``heavy``'s footprint centre. Mass only, no names: on Newton a light body struck by a heavy one is launched (wiki/Newton-TODO.md, "A light body under a heavy one"). Masses are the ones the objects spawn with (``realm.environments.masses.plan_mass``: the measured asset masses at the planned scale).
  - `separate_light_bodies`: Move the lower-ranked object of every :func:`pinch_pairs` pair (``_SOLID_RANK``; the heavy one when ranks are equal) to the nearest free spot at the layout gap where the pair no longer qualifies: the other object's footprint is reserved grown by the heavy object's height. No draw, the plan RNG is untouched. When no spot is free the pair stays and the plan's notes say so. The names moved.
  - `_robot_points`: Env-frame sample points of one robot box: the centres of a measured link's occupied cubes, else a ROBOT_BOX_SAMPLES^3 grid.
  - `robot_overlap`: Names of the robot boxes ``obj`` is written into at reset: a sample of the robot at its reset posture (``{name: (n, 3) env-frame points}``, each the centre of an occupied cube ``cell`` wide) reaches into the object's footprint (``resting.footprint_points``' shape: the turned rectangle, the ellipse of a round asset) within the heights the object passes at reset -- from where the plan rests it up to the reset drop above (``SPAWN_DROP_M``, the larger of the two engines': the plan is the same for both).
  - `clear_robot`: Give a movable object planned inside the robot its own spot; the names moved. ``robot_boxes`` is the robot's measured occupancy at its reset posture in the plan's frame (``view_setup.droid_robot_boxes`` / ``shared_robot_boxes``). The solid-overlap rule tests object against object only; a twin transferred to another embodiment keeps DROID's layout under a robot that stands elsewhere, where a sampled distractor can land inside a finger. An object that holds a sample point of the robot (:func:`robot_overlap`), itself or through a rider, moves with its riders to the free spot nearest to where it stands, at the layout gap, clear of its neighbours and of the robot's footprint at its height (``realm.placement.nearest_spot``; no draw, the plan RNG is untouched). Fixed-base objects never move. When no spot is free it stays and the plan's notes say so. The heights tested reach the reset drop above the planned rest: the reset writes every movable object there.
  - `robot_footprints`: ``(x, y, half_width, half_depth)`` of each robot box's sample points (``{name: (n, 3)}``) between heights ``bottom`` and ``top``: the robot's footprint at an object's height, grown by half a cube ``cell``.
- **`realm/environments/masses.py`**
  - `(module)`: The mass an object will spawn with, at plan time (host-only: numpy, yaml). Both engines spawn every movable object with REALM's one mass rule (``realm.assets.mass_rule``; applied at spawn by ``realm.sim.mass.apply_mass_rule``). ``realm/config/objects/plan_masses.yaml`` (written offline by ``tooling/placement/plan_masses.py``) holds, per asset at scale 1, the facts that rule weighs, measured by the same function the spawn step calls; :func:`plan_mass` runs the rule's decision on them with the object's semantic hint (``mass_rule.object_hint``) and the product of its per-axis spawn scale, as the spawn step does. A primitive spawns with its ``mass_kg`` or ``DEFAULT_PRIMITIVE_MASS``. Used by the light-body plan rule (``legalize.pinch_pairs``).
  - `entry_mass`: kg of one plan_masses.yaml entry for an object with semantic ``hints`` at ``volume_scale`` (the product of the per-axis spawn scale): ``mass_rule.decide`` over its bodies.
  - comments: ``realm.sim.layout.DEFAULT_PRIMITIVE_MASS`` (that module imports simulator code; mirrored here and / checked by tests/test_light_body_plan.py).
- **`realm/environments/object_snapshot.py`**
  - `ObjectRows`: Every (env, object) of a plan, one row each in ``ObjectStateReader.records`` order: env-frame AABB centre (R, 3), xyzw quaternion (R, 4), AABB corners (R, 3) and the task joint's position (R,), read where ``has_joint``.
  - comments: the view's body is off the prim (articulation root / link, SimReady Geometry/<package>_obj_NN)
- **`realm/environments/object_specs.py`**
  - `fit_extent`: Shrink ``extent`` uniformly so its largest dimension is at most ``maximum_dim``. Returns (new extent, shrunk?). An extent already small enough is returned unchanged.
  - `spec_from_entry`: An ObjectSpec for catalogue ``entry`` at ``position``/``orientation``. ``bounding_box`` is set only when the entry's extent exceeds ``maximum_dim``: an oversize draw is shrunk, the rest keep their native size.
  - comments: Authored USD assets are built at the extent the config names.
- **`realm/environments/planner.py`**
  - `(module)`: build_plan(): task YAML + stage YAML + robot settings + camera configs + catalogue -> ScenePlan. The planner is the only producer of ``EnvSpec``s. It is pure Python (yaml, numpy, scipy), owns no simulator, and is deterministic given the ``numpy.random.Generator`` it is handed: the same seed, task, perturbation and catalogue produce byte-identical plan JSON. Perturbations are applied here, one call per env, through ``perturbations.registry.PERTURBATION_FNS``. (The task and stage YAML schema that followed moved to the live page [Adding a task](../Adding-a-Task.md#task-and-stage-yaml-schema).)
  - `planner_robot_settings`: What the planner needs of a robot: definition name, column height, wrist-camera mount, control mode and actuator overrides. Resolves ``--robot`` through :func:`realm.robots.definition.resolve_robot` (settings YAML under ``realm/config/robots/`` -> definition YAML under ``realm/robots/definitions/``). When neither file exists -- a bare host with a trimmed checkout -- falls back to DROID_BASE_HEIGHT and WRIST_CAMERA_FALLBACK so plans still build; ``source`` says which path was taken.
  - `default_catalog`: The curated catalogue at its default path, parsed once per version of the file and shared read-only by the plans that do not pass one (as ``eval`` shares one across its waves).
  - `_camera_size`: ``{width, height}`` a camera renders at: ``realm.sim.cameras.observation_size`` of the configured one (focal length and aperture keep the FOV; ``full_res``: --full-res), or the configured one itself when ``native``.
  - `build_cameras`: external_0 (+ external_1 with multi_view) from the task's extrinsics keys, plus the wrist camera, at the observation sizes (native with ``full_res``).
  - `build_env_spec`: The unperturbed EnvSpec for one env: the loaded configs and catalogue of ``ctx``, ``request``'s camera count and control mode. Pure function of its inputs.
  - `_turned_top`: ``extras["surface_top"]`` for a stage whose surface declares ``top_rectangle``: the measured extent of its top in the table's own frame and the yaw it is turned by. Checked against the surface entry, so a hand edit of one cannot leave the two apart: the yaw is the surface orientation's (a rectangle reads the same turned by 180 deg) and the top is no larger than the piece.
  - `PlanRequest`: One ``build_plan`` call: ``num_envs`` EnvSpecs of the task at ``task_cfg_path``, each perturbed by ``perturbation`` with draws from ``rng``. ``run_ids`` are the rollout ids this wave covers (default ``range(num_envs)``); ``seed`` is recorded on the plan for provenance only (the caller seeded ``rng``). ``catalog`` defaults to ``default_catalog()``. ``robot_occupancy`` is the measured boxes of the robot that will stand at this scene at its reset posture, in the plan's frame (``view_setup.shared_robot_boxes`` of a transferred twin, moved into DROID's frame); None: the plan's own DROID arm. ``full_res``: cameras at their native resolution (--full-res) instead of the observation sizes.
  - `build_plan`: One EnvSpec per env, each perturbed with its own draws: a ``PlanRequest``, or its fields as arguments. Each env draws from its own stream keyed on the task's ``task_uuid`` (:mod:`realm.environments.seeding`), one ``rng`` draw per env. No movable object is planned inside the robot (``layout_rules.legalize``).
  - comments: A path given as the three trailing components of a longer one. / the global task id the random streams are keyed on (realm/environments/seeding.py); a copy of a / suite elsewhere on disk (tooling/twins/shipped_colliders.py) keeps the id its YAML carries / only then, so a pinhole robot's settings are unchanged / a fisheye wrist camera (a mounted gripper's) keeps its native size: its f-theta polynomial and / optical centre are in the pixels of that frame / Twin stages (realm/config/stages/twin_*.yaml): room furniture stays visible under room backgrounds, / the stage names the panorama it was captured with and a room proxy to project it on. / legacy column flag; the separate DROID mounting desk is unconditional / a round top: the usable top is the inscribed disc (footprints.surface_top) / a rectangular top off the env axes: the table's own rectangle, not its env-frame bounding box / The authored layout's rules (layout_rules.LAYOUT_RULES): an object past the support's edge (the / rotate_marker twin's plate) onto the usable top, solids planned inside one another apart; no draw. / this rollout's stream (seeding.py) / The final layout's rules (layout_rules.LAYOUT_RULES; no draw): rest poses, solids and light / bodies apart, nothing inside the robot. Rest poses run once, here, on the final layout: a / swap inherits the slot of the object it replaced, never a turn made for that object's shape. / nothing is placed blind: redraw, then the cell fails, naming the object
- **`realm/environments/predicates.py`**
  - `(module)`: The task predicates of both engines: pure numpy, no simulator. Every primitive works on plain arrays and broadcasts over leading axes, so the DROID ladder (``task_progression.TaskProgression``, one env per ``spec.EnvState``) and the shared G1/YAM rubric (``bimanual.rubric.Rubric``, whole waves of N envs) call the same code. Scalar inputs return Python ``bool`` / ``float``. The ``EnvState`` / ``ObjectState`` wrappers below each primitive are the DROID entry points; DROID object positions are AABB centres. Quaternions are xyzw here (the shared engine converts its wxyz poses at the call). Thresholds live in ``realm/config/shared.py``. Tested on the host by tests/test_predicates.py (both engines).
  - `contact`: Contact flags: force magnitude(s) above ``eps`` (DROID: CONTACT_FORCE_EPS on filtered per-object forces; shared engine: SHARED_CONTACT_FORCE_EPS on per-link force norms).
  - `grasping`: GRASP for one hand: every finger (last axis of ``finger_contact``) touching the object, some robot link touching it, and -- when the hand reports a drive-joint ``closure`` fraction (:func:`finger_closure`) -- closed by more than ``closure_factor``. The shared engine's hands report no closure (``closure=None``), so there grasping is the contact test alone; a finger is a group of links and touches when any of its links does.
  - `reach`: REACH: touching, or (unless ``touch_only``) any finger point (``(..., K, 3)``) within ``distance`` of the object position.
  - `reached`: REACH on a DROID snapshot: drawer tasks need touch; otherwise either finger within REACH_DISTANCE, or touch.
  - `heading_delta`: Signed change (rad) of the object's heading on the table, from two xyzw quaternions alone. The heading is the table-plane direction of a body axis that lies flat at ``initial_quat``: of the two body axes closest to horizontal there, the one that stays most horizontal now. A roll about a marker's long axis turns its transverse axis upright, so the long axis is used and the roll does not count; an upright mug keeps both, which agree. Unlike :func:`yaw_delta` (1.x), a turn is not hidden when the object also rolls or tips: 90 deg of turn plus half a roll about the long axis is a rotation about a horizontal axis whose rotation vector has no z component. 0 when no candidate axis keeps a horizontal direction (the object stands on end). Broadcasts over leading axes of ``(..., 4)`` inputs.
  - `rotated`: ROTATED: the heading (:func:`heading_delta`) moved by more than ``threshold``. The z component of the rotation vector (:func:`yaw_delta`) misses turns that come with a roll or tilt.
  - `in_footprint`: ``point``'s xy inside the target's xy extent shrunk by ``margin`` (m, per side; scalar or (..., 2)).
  - `on_top_aabb`: ON TOP: the object's bottom within ``z_tol`` of the target's top and its centre over the target's footprint (shrunk by ``margin``).
  - `inside_aabb`: INSIDE: the centre inside the target's footprint shrunk by ``xy_shrink`` of its size, the object's bottom below the target's top and its centre above the target's bottom.
  - `sunk_into`: Stricter containment (`place_check: inside`): centre ``wall`` inside the target's walls, bottom not below its floor (``floor_tol``), centre ``rim`` below its top.
  - `seated_in`: Seated containment (`place_check: seated_strict`): centre ``wall`` inside the target's walls and the object's bottom between its floor (``floor_tol``) and ``rim`` below its top.
  - `joint_fraction`: ``(q - zero) / (one - zero)``: openness with ``zero`` closed and ``one`` open (DROID: the joint limits; shared engine: the asset's declared closed/open positions).
  - `touched_and_moved_joint`: TOUCH_AND_MOVE_JOINT (1.x): touching and, with ``delta = init - openness``, open_drawer: ``delta < threshold`` (not closed further; no motion required); close_drawer: ``delta > threshold`` (closed by more than ``threshold``).
  - `toggled`: TOGGLED_ON: the switch state past ``threshold`` (below it for a button pressed toward its lower limit).
  - comments: Copies: a broadcast view is read-only, which the container's scipy from_quat rejects (ValueError). / body axes flattest at the start
- **`realm/environments/rest_poses.py`**
  - `(module)`: Which orientations of a free object stay where the plan puts them: its measured rest poses. Host-only. A free object is planned standing on its support and the reset drops it there. When the planned orientation is not a rest of its collision shape the body rolls to one (typically ovoid produce planned in its authored upright pose, turning 110-170 deg on its way to a rest), on both engines. A rest of a rigid body on a horizontal plane is a face of the convex hull of its colliders on which the vertical through the centre of mass falls inside the face (quasi-static stability). Every collider an engine can make of a mesh -- one hull, convex pieces, an SDF or the raw triangles -- rests on the same hull, so one hull serves both engines; where the engines put the centre of mass differently (a hull's centroid on one, the closed mesh's on the other) a face is a rest only if it is one for every such centre (the union rule). The hull and the centres are measured offline from each asset's collision geometry and mass properties (``tooling/placement/rest_poses.py`` -> ``realm/config/objects/rest_poses.yaml``); the planner keeps no USD. Per face, for each centre of mass: ``tip`` the angle the body must lean before the vertical through its centre of mass leaves the face (distance from the projected centre to the face boundary over the centre's height); the ``basin``, the share of all orientations (solid angle about the centre of mass) from which the body rolls onto the face, rolling quasi-statically over the edge the projected centre lies beyond; and the ``barrier``, how far the centre of mass must rise before the body can tumble into a rest whose centre of mass is lower (LOWER_REST_M): the lowest pass, over the edges it rolls across, to any face that drains to such a rest (infinite for the lowest rests). Every facet of a smooth ovoid, and a garlic bulb's flat root, holds its centre with a fraction of a millimetre of barrier above a rest centimetres lower: the reset drop knocks it over. A face is a stable rest (``Rest.firm``) when it is a rest for each centre of mass and holds it firmly (tip >= MIN_TIP_DEG and barrier >= MIN_BARRIER_M), or when that centre stands below LOW_COM_M or above HIGH_COM_M over it: the reset drop does not knock over a lying spoon, bar or banana nor an upright bottle, cup or can, however weakly their faces hold them, while every weak rest in between (produce 25-45 mm high) is left. The thresholds are calibrated on the twin matrix. A planned orientation holds (``holds``) when the body, set down on the face nearest its planned down direction, rolls quasi-statically less than MAX_TRAVEL_M (centre-of-mass travel) onto a stable rest. The planner (``settle_rests``) stands every free object whose planned orientation does not hold on the nearest rest that holds by its own geometry and catches a share of orientations (``Rest.target``: no height or depth exemption, which a sliver of a round body can pass): the smallest tilt that puts that face down, so the planned yaw about the vertical is kept, at the size it is planned at (VB-MOBJ's rescale changes what stands). An object whose orientation holds is not touched, so assets that rest where they are authored produce no plan change; one with no stable rest at all (a ball) is left as planned. No random draw.
  - `Rest`: One hull face as a rest. ``down`` is its outward normal in the object's frame (the direction that points down when the object stands on it); ``tip_deg`` / ``barrier_m`` / ``basin`` the worst over the centres of mass (``basin`` a fraction of all orientations); ``rest`` whether it holds every centre of mass.
  - `_faces`: (normals (F, 3), offsets (F,), triangles per face [(T, 3)], boundary edges per face [[(a, b, face)]]) of the convex hull of ``points`` with near-coplanar facets merged (MERGE_M). Triangles and boundary edges run counter-clockwise seen from outside; ``n . x + offset <= 0`` inside.
  - `_travel`: (centre-of-mass travel m, the face it stops on or -1) of a body set down on face ``start`` that rolls quasi-statically over the edge its projected centre lies beyond until its centre is inside a face. Each roll from face g to face k turns it about their edge by the angle between their normals; its centre travels about height(g) x that angle.
  - `settles`: How a body with hull faces ``faces`` (``rests``) settles when set down with ``down`` (its own frame) pointing down: ``(standing face, the stable rest it ends on or None, centre-of-mass travel m, angle deg between ``down`` and where it ends)``. It touches first on the face whose outward normal is nearest ``down`` (``_travel``).
  - `holds`: Whether a body with hull faces ``faces`` stays where it is set down with ``down`` pointing down: it rolls onto a stable rest (``Rest.firm``) after less than MAX_TRAVEL_M of travel.
  - `load_rest_poses`: ``{key: (extent (3,), hull points (n, 3), centres of mass (k, 3))}`` from rest_poses.yaml, metres, in the asset's frame about the centre of its bounding box at scale 1 (the frame ``ObjectSpec.extent`` is in).
  - `_shape`: (hull points, centres of mass) of ``obj`` at its planned size about its box centre, its own frame; None when nothing is known (no extent, no measurement, a sphere: it rests in every orientation).
  - `at_rest`: Whether ``obj``'s planned orientation is a stable rest (``holds``). None when nothing is known (no measurement, a sphere).
  - `rest_orientation`: The xyzw orientation of the target rest (``Rest.target``) nearest ``obj``'s planned one, or None when the planned one holds, nothing is known, or no face is a target (a ball, an egg lying on its side: the hull holds the body nowhere better than where it is planned). Nearest: the face whose outward normal is nearest the planned down direction; ties go to the larger basin. The object is tilted by the smallest rotation that puts that face down, about a horizontal axis, so its yaw about the vertical is the planned one.
  - `settle_rests`: Stand every free object of ``spec`` whose planned orientation is not a stable rest on the nearest one (``rest_orientation``); the names turned. It stays where it rests: the AABB bottom on its support (an object in an open container finds its level under its new footprint, what stands on it follows: ``EnvSpec.replace_object``), and a footprint that now leaves the support's top or crosses a neighbour it did not cross before moves to the nearest free spot (``keep_on_support``; no draw). The overlap and robot clearance rules run after this in the planner. An object planned in an open container is left as it is: the walls hold it, wherever it rolls inside (the banana twin's orange in its tray), and a turned footprint would lift it onto the rim (``resting.rest_height``).
  - comments: Hull facets within this distance (m) of coplanar are one face (Qhull centrum pre-merge, ``C-``): the mesh's / own tessellation is not a set of faces a body can stand on. / The reset drop does not knock over a body whose centre of mass stands lower than LOW_COM_M or higher than / HIGH_COM_M above its face, however weakly the face holds it: a lying spoon or bar is not lifted onto an edge, / an upright bottle or cup is not tipped. / A rest the centre of mass must rise this far (m) to leave toward a lower one holds whatever its tip: the reset / drop does not lift a body by 2 cm (a lying bag of cookies on a pillowed side, 34 mm). A lowest rest (no lower one / to fall into) does not count here: its neighbours are as low, and a weak one rolls on along them (a lemon). / What an object is turned ONTO must hold it by its own geometry (MIN_TIP_DEG and MIN_BARRIER_M for every centre of / mass, no height or depth exemption) and take at least this share of all orientations: an exemption only spares a / planned pose that the drop leaves alone, while a sliver of a round body passes it and rolls (an orange turned / onto a 0.2 % sliver 45 mm up rolls). / ... and, unless it takes MIN_TARGET_BASIN_WIDE of all orientations, tips at least this far (deg): on PhysX's 5 cm / drop a lemon turned onto a 9.9 deg rest of 2.5 % rolls 50-97 mm, while an apple on a 9.8 deg rest of 4.3 % stays / within 3.3 mm. / A planned orientation holds when the body rolls onto a stable rest after less than this travel of its centre / of mass (m): a lying knife that settles 17 deg onto its blade's flat moves 2 mm. / Points per rim of the hull of a cylinder primitive. / a stable rest: a rest for every centre of mass that holds it firmly (MIN_TIP_DEG and MIN_BARRIER_M) or that / the reset drop cannot knock over (centre of mass below LOW_COM_M or above HIGH_COM_M) / per centre of mass, the index of the face the body rolls onto from this one (itself for a rest; -1: none) / how far (m, the worst centre of mass) the body travels from this face before it stops on a stable rest / (``_travel``), and the index of that rest (-1: it never stops, a ball) / --- the hull and its faces --- / faces in a fixed order: by the first simplex of each group, so the result does not depend on np.unique's sort / the edge opposite vertex j, counter-clockwise / the centre of mass above each face's plane / projected onto the face's plane / centre of mass to the edge's line / the edge the projected centre is nearest / beyond / follow the roll to the face it ends on / the lowest pass (minimax over the edges rolled over) from f to a face that drains to a rest at least / LOWER_REST_M lower: what it takes to tumble into a lower rest; none: f is (about) the lowest rest / per centre of mass: a firm rest / ... held by its tip and barrier alone / where it stops: the face of the longest walk, and only if each centre of mass stops on a face that holds / it firmly (the engines' centres differ: each engine's body ends where its own centre puts it) / --- the measured data --- / its axis is the longest side, its radius half the mean of the other two / (sim.scene_builder.cylinder_dims) / the planned size over the measured one, to 0.1 %: a catalogue extent rounded to 0.1 mm is not a rescale / that face's normal in the env frame / it stood clear of the edge margin the samplers keep and its new footprint does not: back in / no room for the turned footprint: it keeps its planned orientation and spot (the plan as before)
- **`realm/environments/resting.py`**
  - `(module)`: What an object planned on another object rests on: the surface under its footprint. Host-only (numpy, yaml). An object planned on a support stands on the top of the support's bounding box -- unless the support is an open container (a tray, a bowl, a pan), whose box top is the rim. Then it rests on the highest point of the container's measured top surface under its own footprint: the inner floor when it fits between the walls, the rim when it does not. An object planned on the top plane of a tray's box falls the basin's depth plus the reset drop and can bounce out of the tray. The surface is not measured at plan time (the planner has no USD): ``tooling/placement/top_profiles.py`` measures it offline from each asset's render mesh and records, in ``realm/config/objects/top_profiles.yaml``, a height map of the top of every asset that holds a basin (``containers``) and which assets are round in plan view (``round``). An asset that is not listed there is not a container: objects on it rest on its box top, exactly as before, so only plans with an object on a container change. One definition for the twin builder (authored layouts), ``EnvSpec.riders`` (what stands on an object) and ``EnvSpec.replace_object`` (swapped supports and swapped riders), on both engines: the plan carries the rest pose, the engines only drop the object onto it.
  - `load_profiles`: ``{"containers": {key: (heights, open_above_scale)}, "round": frozenset(keys)}`` from top_profiles.yaml; ``heights`` is the (grid, grid) top map as a fraction of the asset's height.
  - `profile_key`: The key of an object's asset in top_profiles.yaml: the SimReady package, or for a ``usd`` object the registry stand-in's directory (``.../assets/objects/<key>/model.usda``) or the package its path names (``.../<package>/simready_usd/sm_<package>_01.usd``: the shipped-collider copies). None otherwise.
  - `container_top`: The measured top map of ``obj`` when it is an upright container of known size, else None. A container scaled down to where the collider ladder closes it with one convex hull (``open_above_scale``, with CONTAINER_SCALE_MARGIN to spare) is not one: objects rest on its box top, where that hull is.
  - `is_round`: Whether the object's footprint is the ellipse inscribed in its bounding rectangle: a sphere or an upright cylinder primitive, or an asset measured round in plan view standing upright.
  - `footprint_points`: (n, 2) env-frame lattice over the object's footprint: its own rectangle turned by its yaw when it stands upright (the inscribed ellipse when it is round), else its env-frame bounding rectangle.
  - `solid_overlap`: How deep (m) two objects are planned inside one another side by side, 0.0 when they are not. Both footprints as ``footprint_points`` draws them (the turned rectangle, the ellipse of a round asset) overlap by more than ``tol`` and their height ranges overlap: the reset writes both where the plan has them, the engine finds them interpenetrating and throws the lighter one out (a block authored 10 mm inside its neighbour leaves at almost 1 m/s on both engines). A pair with an open container (``container_top``) is not judged here: what stands in or across a basin is the rest-height rule's. Riders are told apart by the caller (``EnvSpec.riders``).
  - `rest_height`: Height above ``under``'s AABB bottom at which ``rider``'s AABB bottom rests on it. ``under.height`` (the box top) unless ``under`` is a container (``container_top``). On a container: the highest point of its top map under the rider's footprint (``footprint_points``; the part of the footprint beside the container counts as nothing), plus CONTAINER_REST_CLEARANCE when that is below the rim, never above the rim. Both are ``ObjectSpec``-like: position (AABB centre), orientation, extent.
  - comments: A container counts as open only this factor above the scale at which the collider ladder would close it / (the ladder's concavity depth is a sampled 99th percentile: the margin keeps the two decisions apart). / the deepest draw-in at which they still overlap
- **`realm/environments/scoring.py`**
  - `(module)`: Scoring for N envs at once: the stage ladder both engines use, and DROID's snapshot and stage table. A ladder walks a task's stages in order for N envs at once. An env evaluates stage ``k`` only while stages ``0..k-1`` are done; a stage is done once its predicate has held for ``holds[k]`` consecutive updates and stays done until ``reset``. LIFT_* stages can additionally require the grasp. The predicates live in ``realm/environments/predicates.py``; the ladder never sees them. DROID scores a :class:`Snapshot` (struct of arrays over N envs) with :data:`DROID_STAGES`, one entry per stage name, each ``fn(snapshot, reference, options, pending) -> (N,) bool``. A snapshot of one env gives one-row arrays, so the per-env ``TaskProgression`` runs the same code. Positions are env-frame AABB centres and quaternions xyzw; every threshold is in ``realm/config/shared.py``.
  - `StageLadder.advance`: One update: evaluate each env's pending stages in order; returns a copy of the done matrix. ``grasped() -> (N,) bool`` gates the LIFT_* stages when the ladder requires the grasp.
  - `Body`: One task object across N envs: AABB centre (N, 3), xyzw quaternion (N, 4), AABB corners, and the task joint's position (N,) and limits (N, 2) for articulated objects.
  - `Snapshot`: One DROID control step of N envs: the task's main and target objects and the robot, env frame. Forces are filtered normal-force magnitudes on the main object: per finger (N, F) and summed over every robot link (N,). ``finger_points`` (N, K, 3) are the definition's per-finger points.
  - `Reference`: Per-env memory of a DROID ladder: the main object's pose (and joint openness, NaN when unknown) at the reference capture, and whether PUSH has seen the object lifted.
  - `DroidScorer`: The DROID ladder of one task type for N envs: :class:`StageLadder` (every hold 1, LIFT without the grasp gate), :data:`DROID_STAGES` and each env's :class:`Reference`. ``observe`` binds the current snapshot (and the EnvStates it was built from, if any); ``values`` then evaluates a stage once for the whole wave and keeps it until the next snapshot.
  - `DroidScorer.reset`: Clear the ladder, the memory and the rewards of ``rows`` (default: every env); capture their reference from ``snapshot`` if given.
  - `DroidScorer.capture_reference`: The main object's pose (and measured joint openness) at ``rows`` becomes their baseline. A one-env snapshot of a wider scorer is the source for every row in ``rows``.
  - `DroidScorer.update`: Advance every env on ``snapshot``; (N,) completed fraction in [0, 1]. Envs without a reference capture it from this snapshot first.
  - `DroidWaveScorer`: DROID scoring of a wave whose envs may differ in task type (SB-VRB) or in having a target: one :class:`DroidScorer` per (task type, target) group of rows, fixed at construction, results in env order. A wave of one group scores its snapshot directly.
  - comments: ``check(stage, pending) -> (N,) bool``: the stage's predicate for the whole wave; only the / ``pending`` rows are read. / stages every env has done / Stage name -> check. MOVE_JOINT_FULL is deliberately the _LARGE pair (pre-port behaviour, pinned / by tests/test_task_progression_rubrics.py); tightening it is a scoring change.
- **`realm/environments/seeding.py`**
  - `(module)`: Per-task random streams: the same seed gives different draws for different tasks. Every task has a global ``task_uuid`` (``<suite>/<task>``, e.g. ``REALM_DROID10_TWIN/rotate_mug`` or ``G1_B/hang_mug_on_tree``), so task 1 of one suite never shares its draws with task 1 of another. The evaluation hands the planners ONE generator seeded from ``--seed``; a planner calls :func:`task_stream` once per rollout and draws that rollout's perturbation from the result. The child is seeded from the task's id and one 63-bit draw of the parent, so * two tasks planned from the same seed draw different objects, poses, views and lights; * rollout ``k`` of a task gets the same draws whatever the wave size (one parent draw per rollout); * a seed still reproduces a run exactly.
- **`realm/environments/shared_plan.py`**
  - `(module)`: The shared engine's plan as types: a ``SharedPlan`` holds the ``TaskSpec`` (its ``SharedObject`` s), the V-SC pool and one ``EpisodePlan`` per rollout. Dicts exist at the JSON edge: ``from_dict`` / ``to_dict`` convert, and ``to_dict`` gives back the dict ``bimanual.planner.build_plan`` returns, key for key (the journal and the plan hash serialise it with sorted keys). Keys a record does not name (an episode's ``image_aug`` / ``physics``, a twin plan's ``robot_start`` / ``droid_source``, an object's ``fixed_base``) are kept in ``extra`` and written back as they came.
  - `_Items`: ``record["key"]``, ``record.get("key")`` and ``"key" in record`` for readers of the plan dict that have not moved to attributes.
  - `SharedObject`: One object of a shared-engine task, torso frame: ``xy_torso`` its centre, ``centre_z_above_table`` its height over the table top, ``bounding_box`` its full size, ``orientation_torso_xyzw`` xyzw.
  - `EpisodePlan`: One rollout's draws: ``poses`` {object: {xy, yaw, table} or {xy, floor}}, and the V-VIEW ``camera``, V-LIGHT ``light`` and V-BG ``room`` (None when not drawn).
- **`realm/environments/spec.py`**
  - `(module)`: The scene-plan contract between the planner, the scene builder, the environment and the scorer. Everything in this module is pure Python: no isaaclab, torch, warp or pxr imports, so the planner, the perturbations, the predicates and the tier-1 tests run on a laptop. See wiki/Architecture.md. Conventions ----------- * Poses are in the **env frame** (metres, Z up). The scene builder adds the Isaac Lab env origin. * Quaternions are **xyzw** everywhere (Isaac Lab 3.0 convention). * ``bounding_box`` / ``native_extent`` are **extents** (full size per axis), never half-sizes. * Camera orientations use the USD-camera ("opengl") convention: -Z forward, +Y up. That is what ``config/env/camera_extrinsics.yaml`` has always stored.
  - `ObjectSpec.resize`: Set ``bounding_box`` keeping the AABB bottom where it was, so an object resting on a support stays on it at its new size (the AABB centre alone would sink or lift it).
  - `EnvSpec.replace_object`: Put ``new`` in ``old_name``'s slot, standing where the old object stood. Positions are AABB centres, so a replacement of another height at the old centre would sink into the support or hang above it (V-SC / VSB-NOBJ / SB-VRB swaps: up to 4 cm into the desk, ejected at the first physics step). ``new`` keeps its xy and is moved vertically to the old object's AABB bottom whenever both heights are known. Objects standing on the old one (``riders``: the orange in put_banana_into_box's box) follow the new one, so a taller receiver does not swallow them nor a shorter one leave them in mid-air. One the new object cannot hold -- it does not reach under the rider's centre, or it is an open container whose rim the rider's footprint reaches over (the 9 cm orange, 5 cm from the centre of the 10-18 cm bowls SB-VRB draws for the box) -- stands where the old one stood, beside the new one: planned on a rim it tumbles and leaves the bowl at up to 2.4 m/s. "Standing on" is one rule throughout (``realm.environments.resting.rest_height``): the top of the support's box, or -- on an open container -- the measured surface under the object's own footprint (the inner floor when it fits between the walls, else the rim). So a rider follows a swapped container onto its floor, and a replacement for an object that stood in a container rests where ITS footprint meets that container.
  - `EnvSpec.riders`: The free objects standing on ``name``: centre over its env-frame footprint, AABB bottom (within RIDER_TOL_M) where ``name`` holds it -- its box top, or on an open container the measured surface under the object's footprint (``realm.environments.resting.rest_height``). They follow it when it is swapped (``replace_object``) or moved (``move_object``).
  - `Observation`: One control step's batched observation, numpy on host. ``base_im`` / ``base_im_second`` / ``wrist_im`` are ``[N, H, W, 3]`` uint8 (``base_im_second`` is None without --multi-view; images are zeros when rendering is disabled). ``gripper`` is in ``[0, 1]`` with 0 open, as the policies expect. With the optional sensors, ``depth`` is ``{camera name: [N, H, W] float32 metres}`` and ``masks`` ``{camera name: [N, H, W] uint8}`` indexing ``mask_labels`` (0 background, the scene's objects by name, then "robot"); None otherwise. Camera names are "external_0", "external_1", "wrist".
  - comments: simready package id, e.g. "food_produce_banana_a01" / {"joint": str, "init_pos": float, "lower": float, "upper": float, / "stiffness": float, "damping": float} / the old one stood in a container: the new footprint finds its own level / rollout ids this wave covers / Runtime snapshots. The environment fills these once per control step; the predicates and the / task-progression ladder read them. Arrays are numpy, host side. One EnvState per env.
- **`realm/environments/task_progression.py`**
  - `(module)`: The DROID stage ladder of one env, evaluated from an EnvState. ``TaskProgression``: the stage names of ``realm/config/tasks/task_progressions.yaml``, the "first incomplete stage stops the ladder" rule and the fraction-of-stages reward, with the per-env memory (the reference pose captured after warmup, ``was_lifted`` for PUSH, the drawer's initial openness). It is either a one-env :class:`realm.environments.scoring.DroidScorer` of its own or (``TaskProgression.row``) a read-only view of one env of the wave's scorer, which the environment advances; the stages are ``scoring.DROID_STAGES``, the calls into ``realm/environments/predicates.py`` the shared rubric makes.
  - `TaskProgression.capture_reference`: Record the main object's pose (and the drawer's measured openness) as the baseline. The environment calls it after warmup; ``update`` captures it on its first call if nothing did.
  - `TaskProgression.update`: Advance the ladder on ``state``; returns the completed fraction in [0, 1]. A row view returns its env's fraction from the wave's last update instead.
  - `TaskProgression._check`: The stage for ``state``: read from the scorer's wave values when ``state`` is the one it last observed for this env, else evaluated on ``state`` alone.
  - comments: ---- articulated main object ---- / Deliberately the _large pair (pre-port behaviour, pinned by / tests/test_task_progression_rubrics.py); tightening it is a scoring change.
- **`realm/environments/view_rules.py`**
  - `(module)`: Plan-time rules for what a policy camera can see. One implementation for every embodiment. A camera is a pose (OpenGL axes: x right, y up, looking along -z), pixel intrinsics of the sensor image and the ``crop`` window (top, left, height, width) that is delivered to the policy. Geometry is boxes: task objects as world AABBs ``dict(role, lower, upper)``, everything that can stand in the way as oriented boxes ``dict(name, pose 4x4, lower, upper)`` (the robot's links from ``realm.robots.occupancy``; scenery and other objects as boxes with an identity rotation). :func:`view_report` measures; :func:`view_problems` applies the thresholds below. Nothing names a task, an object, a scene or a robot, and nothing is sampled: the callers decide what to do with a view that fails (V-VIEW redraws, the shared transfer refuses the cell). numpy only.
  - `camera_pixels`: Project world points with an OpenGL camera pose (x right, y up, looking along -z). Returns (pixels (N, 2) in the sensor image, depth (N,) along the view axis).
  - `box_visibility`: Frustum coverage of an axis-aligned box in one camera's delivered (cropped) image. The box is sampled on a 3x3x3 grid; ``centre_in_view`` and ``fraction`` ignore occlusion (:func:`view_report` adds it).
  - `depth_visibility`: Occlusion of an axis-aligned box as the camera rendered it. ``depth_image`` is the sensor's distance-to-image-plane buffer (H, W; metres, non-finite or <= 0 where nothing was hit). A sample point is unoccluded when it is in the delivered frame and the rendered surface along its ray is not nearer than the box itself: the box's own front face may be up to its half diagonal in front of an interior point, anything nearer than that is something else. ``own``: world (lower, upper) boxes of the viewing robot's bodies. A hidden point whose rendered surface lies in one of them is hidden by the robot itself (``own_fraction``, ``centre_behind_own``): an arm in front of the object at reset moves away, scenery does not.
  - `near_field_fraction`: Share of the delivered image whose rendered surface is closer than ``distance``: a camera inside or flush against a body.
  - `task_visibility`: Per task object and policy camera frustum coverage, and the cell rule: the main object's centre lies inside at least one policy camera. ``boxes``: {name: dict(role, lower, upper)}.
  - `box_distance`: Distance from a point to an oriented box, or to the nearest occupied cube of a measured link (0 inside).
  - `ray_entry`: Where the segments origin -> targets[i] enter an oriented box, as a fraction of each segment (inf: the segment misses it; 0: the origin is inside). May exceed 1: the box lies beyond the target. A measured link is entered where the segment meets its first occupied cube.
  - `line_of_sight`: (free (N,) bool, {obstacle name: points it hides}). An obstacle that contains a point (the pan a bottle stands in, the table a block rests on) cannot hide that point; boxes cannot tell.
  - `view_report`: Measure one camera against the planned scene. ``task``: {name: dict(role, lower, upper)} world AABBs of the task objects; ``robot`` / ``scene``: oriented boxes. A scene box named like a task object is that object and never hides it. Returns ``dict(objects={name: ...}, clearance_m, nearest, robot_fraction)``.
  - comments: A camera body cannot be inside or flush against the robot or solid scenery. Transferred views that / rendered a near-clipped body over part of the frame had their optical centre 0 - 0.02 m from a / measured link surface; mounted cameras sit 0.13 m or more from the links they are not fixed to. / At least this share of the main object's 3x3x3 sample points must be inside the delivered frame / with a free line of sight, and its centre must be one of them. / The robot may not be the first surface on more than this share of the image. The mounted default / cameras of the five matrix profiles show 0.00 - 0.23 robot (DROID external 0.23, crank YAM head / 0.22); the transferred views reviewed as "mostly the robot's own arm" measured 0.33 - 0.47. / Padding (m) of a robot body's collision box when a rendered surface is attributed to it (visual / meshes extend slightly past colliders).
- **`realm/environments/view_setup.py`**
  - `(module)`: Describe a planned scene and its viewer to ``view_rules``: boxes and camera models, on the host. DROID plans (``EnvSpec``, env frame) and shared-embodiment plans (the same scene translated in front of another robot) are turned into the same three things: task boxes, obstacle boxes, cameras.
  - `planned_aabb`: (lower, upper) of an object's planned env-frame AABB: its extent (bounding_box, else the catalogue / native extent) rotated by its planned orientation about its planned AABB centre.
  - `scene_boxes`: (task, scene) of an EnvSpec, shifted by ``offset``: {name: dict(role, lower, upper)} for the main / target objects, and the obstacles that really are boxes: primitives and the support surface. A catalogue asset's AABB is a hull (a chair's is mostly air) and hides nothing here; what such an asset occludes is measured from the rendered depth by the verifier.
  - `droid_link_poses`: ({link: 4x4 env-frame pose}, occupancy model, robot definition) of a ``RobotSpec`` at its reset posture.
  - `shared_link_poses`: ({link: 4x4 pose in the robot's world frame}, occupancy model) at the reset posture (``start``: canonical vector, default the profile's).
  - `shared_rig`: Who looks at a transferred twin: the head camera's optics and the robot's boxes, expressed in the DROID plan's frame (the scene is drawn there; ``translation`` carries it to the robot).
  - comments: --- DROID --- / --- shared embodiments --- / view_rules projects pinhole cameras only; a gripper's f-theta wrist lens is not judged at plan time.
- **`realm/environments/waves.py`**
  - `(module)`: Which cells need one env per wave, per engine (wiki/Tasks-and-Perturbations.md "Parallel waves"). Plans never depend on the wave size: both planners draw episode by episode from one generator, so a cell planned in waves of one equals the same cell planned in waves of N. A serial cell therefore only changes how many scenes are built; the override is logged, never silent. Two decisions: - by kind, before planning (:func:`serial_required` / :func:`wave_size`): global room lights, the shared engine's structural settings, V-LIGHT (its draw scales global light terms in both engines); - by plan, after planning a DROID wave (:func:`plan_serial_required` / :func:`one_env_plans`): what the engine's scene layout would refuse to build as one scene (envs that draw different dome lights, per-env variants of fixed-base or articulated objects on Newton, per-env body counts a contact filter cannot name). The wave's plan is then run one env at a time, spec by spec: the plan, its RNG draws and its run ids are unchanged, and a refusal becomes a wave-size decision instead of a crash. Host-importable.
  - `serial_required`: Why a ``kind`` cell under ``background`` runs one env per wave on ``engine`` (``droid`` | ``shared``), or None. Cells Newton cannot hold in one wave are refused there, not serialised.
  - `plan_serial_required`: Why a planned DROID wave cannot be built as one scene on ``physics`` (``newton`` | ``physx``), or None: the layout refusal (NotImplementedError) its scene build would raise -- envs that draw different lights (``realm.sim.layout.check_global_lights``; V-LIGHT is already serial by kind, this catches a wave planned around :func:`wave_size`), Newton's slot packing (``realm.sim.layout.merge_view_variants``: per-env variants of fixed-base / articulated objects) and the contact filters' uniform body count per env for the main / target object (``check_uniform_body_counts``; ``body_count(spec) -> int`` is the builder's catalogue / pxr lookup). One-env plans are never refused.
  - `one_env_plans`: The wave's plan as one one-env plan per env, in order: the same specs and run ids, so running them one scene at a time gives the rollouts the wave would have (plans do not depend on the wave size).
  - comments: Every Isaac Sim room (realm.sim.bimanual.rooms) carries infinite lights -- simple_room, office and / hospital a DomeLight, warehouse two DistantLights -- and each env's copy lights every env of the / wave (a 2-env room:office wave renders env 0 visibly brighter than alone). / DROID V-LIGHT: the draw scales and tints every light of the scene, and two of them are global. Under an / ``hdri:`` background (the twins' room panoramas) the background's dome replaces the stage dome and / carries most of the light, and RTX renders one dome: a second one is ignored even when each is / light-linked to its own env. Kit RTX's ambient term is one render setting (a third to a half of a / twin's image). Only the stage's disk lights are per env, and scaling those alone changes almost nothing.
- **`realm/environments/workspace.py`**
  - `(module)`: Conservative hand workspaces for the current twin expert experiments. Bounds constrain the full object footprint, not just its centre. These are sampling envelopes, not a collision-free motion certificate. The resulting plans record the envelope and still require successful physical execution.
## Module docstring moved out of `realm/assets/catalog.py` (2026-11-16)

Verbatim; the code keeps a short summary of the constraints.

```text
The REALM object catalogue: REALM categories -> NVIDIA SimReady packages (+ extents, mass).

Host-importable: yaml + numpy only. The catalogue is ``realm/config/objects/simready_catalog.yaml``,
generated by ``realm.assets.usd_inspect`` from the composed USD of every package it lists, so every
``extent`` / ``origin_offset`` here was measured, never typed in.

Conventions
-----------
* ``extent`` is the world-aligned AABB SIZE (full size per axis, metres) of the package's root prim
  at scale 1, computed over the ``default`` + ``render`` purposes (collision/guide geometry excluded).
* ``origin_offset`` is the AABB CENTRE in the asset frame at scale 1. The scene builder places an
  ``ObjectSpec`` by its AABB centre, so the prim origin is ``position - origin_offset * scale``.
* ``mass_kg`` is only set when the package authors ``physics:mass``; most SimReady packages author a
  material ``density`` instead (kept in ``density``) and let the solver derive the mass.
* Tags (see ``TAGS``) are how perturbations pick objects: ``distractor`` entries are what V-SC draws
  from (they are rescaled to ``DISTRACTOR_MAX_DIM`` by the planner), ``receiver`` entries are what
  SB-VRB puts things into (rescaled to ``RECEIVER_MAX_DIM``), ``surface`` entries are stages.

Sampling is deterministic given the caller's ``numpy.random.Generator``: candidates are the entries
sorted by package name that pass the filters, drawn without replacement with a single
``rng.choice(len(candidates), size=k, replace=False)``. Changing the catalogue changes the draws --
that is the benchmark rule from 1.x and the reason the catalogue is versioned with the code.
```

## Module docstring moved out of `realm/assets/nouns.py` (2026-11-16)

Verbatim; the code keeps a short summary of the constraints.

```text
The noun an instruction uses for an object describes the asset that is rendered.

One rule, applied where the asset is chosen (``tooling/twins/build_twins.py`` writes the result as the
object's ``semantic_class``; catalogue draws already carry ``CatalogEntry.noun``):

* a primitive is named by what it shows -- its colour and shape (``primitive_noun``): "green block",
  "white block", "yellow card" -- never by the object it stands in for;
* a stand-in model is named by its own asset (``standin_noun``): a hand-curated noun checked against the
  render, else the catalogue noun of the SimReady package it is made from, else the category of the registry
  entry when the registry records the model as an EXACT match of that category. Anything else must be curated.

The category of the object a twin slot stood for in REALM 1.x is provenance (the 1.x category field in the task
YAML, since removed), not a noun: a chips bag in the 1.x "bag of cookies" slot is a bag of chips.

A noun names one object only when no other object of the scene carries it or its bare kind (``clash``:
"white block" twice, "cup" beside "white cup"); SB-NOUN does not promote such an object, and SB-VRB / VSB-NOBJ
do not draw one.
```

## Placement rule (moved out of code, 2026-11-16)

Verbatim docstrings; the code keeps the constraints in a line or two.

### `realm/placement.py` module

```text
Collision-free placement of object footprints inside a spawn rectangle (pure numpy).

Operates on plain config dicts carrying ``name``, ``position`` and ``bounding_box`` (an env-frame AABB
EXTENT, never half-sizes) so it runs on the host and is unit-testable. Randomness comes from the
``numpy.random.Generator`` the caller passes; the draw order is the specification:

    1. ``rng.shuffle`` of the list of objects to place (in input order),
    2. per object, per attempt: ``rng.uniform`` for x, then for y,
    3. on exhaustion, in order until one fits: the spawn rectangle again with only
       PLACEMENT_FALLBACK_SEPARATION between footprints, then (when the caller passes ``support``,
       the support's usable top) the whole support with the normal separation and last with the
       fallback separation, each with up to ``max_attempts_per_object`` x/y pairs;
    4. if none fits the placement FAILS (``PlacementError`` naming the object): nothing is ever
       placed blind, since a blind draw on a crowded desk lands inside a container or another object.

``position[2]`` is the AABB centre resting on the surface (``z + extent_z / 2``): objects spawn at
their AABB centre.

``nearest_spot`` is the rule for an object that already has a spot but a footprint the layout did not
plan for (a main swapped for another model or rescaled, an authored object past the support's edge):
the free position closest to where it stands, through the same rectangles and gaps as the sampler,
without a draw.

``Top`` is the usable top all of these share. A round top (stage entry ``top_shape: disc``) exposes the
inscribed disc, a rectangular top turned off the env axes (stage entry ``top_rectangle: {extent,
yaw_deg}``) the rectangle in the table's own frame; in both cases the corners of the env-frame bounding
box are air, so every footprint is kept on the disc / all four corners on the turned rectangle. A top
along the env axes is its bounds.
```

### `realm/placement.py` `Top`

```text
The usable top of a support in the env frame: the one footprint definition the sampler, the nearest
free spot and the validity checks share.

``bounds`` is ``(x_min, x_max, y_min, y_max)``. A rectangular top along the env axes IS its bounds.
A round top (``radius`` set) is the disc of that radius at ``centre``, and ``bounds`` its bounding
square or a part of it (clipped to a spawn rectangle): the square's corners are not table. A rectangular top turned off the env axes (``half`` set) is the rectangle of
those half sides at ``centre`` turned by ``yaw`` (radians), and ``bounds`` its env-frame bounding
box or a part of it: again the box's corners are not table. ``tuple(top)`` / ``top[i]`` give the bounds, so a Top reads as the 4-tuple it replaces.
```

### `realm/placement.py` `support_region`

```text
Where objects may be sampled so that they stand entirely on the support: ``(region, support)``.

``spawn_bbox`` is the task's ``{x_min, x_max, y_min, y_max, z}``; ``surface_centre`` /
``surface_extent`` the support's env-frame AABB centre and the full extent of its top, ``disc``
whether that top is round, ``yaw`` its turn when it is a rectangle off the env axes (the extent is
then the table's own; ``support_top``). ``support`` is the usable top, a ``Top``: the top
inset by ``margin`` on every side (``grow`` limits its bounds to the spawn bbox grown by that
much, for objects that must stay within reach). ``region`` is the spawn bbox clipped to the
bounds of that usable top, at the top's height; on a round or turned top the sampler also keeps
every footprint on the disc / the turned rectangle (pass ``support`` to ``place_within``). When the
spawn bbox does not lie on the top at all -- its height is off by more than ``z_tol`` (a spawn
height at a wall-mounted switch above the support) or it misses the footprint -- the region is
the whole usable top, so nothing is ever planned in mid-air or past an edge. Returns
``(None, None)`` when the usable top is empty (a support narrower than twice the margin).
```

### `realm/placement.py` `get_non_colliding_positions_for_objects`

```text
Write a free ``position`` into every cfg that is neither a main object nor skipped.

``z`` is the SURFACE height; each placed object's position z is ``z + extent_z / 2`` (AABB
centre resting on the surface). ``support`` (optional ``Top`` or ``(xmin, xmax, ymin, ymax)``, the
usable top of the surface under the spawn rectangle) is where an object goes when the spawn
rectangle has no room for it; a round or turned ``Top`` also rejects every drawn footprint that is
not entirely on its disc / its turned rectangle, in the spawn rectangle as on the support (the
rejected draws are spent, as the colliding ones are). Returns ``obj_cfg`` (mutated in place); a cfg placed outside the spawn
rectangle gets ``"overflow": True``, one placed with only the fallback gap ``"tight": True``.
Raises ``PlacementError`` when an object fits nowhere.
```

### `realm/placement.py` `nearest_free_position`

```text
The free centre closest to ``at`` for a ``2 * half_width x 2 * half_depth`` footprint inside the
rectangle, ``min_separation`` from every placed footprint (``_sample_free_position``'s test), or None.

Exact and deterministic, no draws: the free set is the inset rectangle minus every placed footprint
grown by the footprint and the gap -- a union of axis-aligned rectangles whose edges lie on the grown
footprints' faces and the inset rectangle's sides -- and the point of such a set closest to ``at``
has each coordinate equal to ``at``'s (clipped) or to one of those edges, so every such pair is tried.
Ties go to the smaller (x, y). On a round ``top`` (``Top``) the footprint must also lie on the disc
(``_nearest_on_disc``), on a turned one on the turned rectangle (``_nearest_on_turned``).
```

### `realm/placement.py` `_nearest_on_disc`

```text
``nearest_free_position`` for a round ``top``: the free centre closest to ``at`` whose footprint lies
in the rectangle and on the disc. Deterministic, no draws. A footprint is on the disc when its corner
farthest from the centre is, so the allowed centres are the intersection of four discs of the top's
radius, each shifted by one half-footprint diagonal. Tried: ``at`` itself, its projection onto each of
those four discs (exact wherever only the rim is in the way: an object past the edge moves straight
in), the rectangle / grown-footprint edge coordinates of the rectangular rule, where those lines meet
the rim, and a ``DISC_SEARCH_GRID_M`` grid, which bounds the error where a neighbour and the rim
constrain the spot together. Ties go to the smaller (x, y).
```

### `realm/placement.py` `_nearest_on_turned`

```text
``nearest_free_position`` for a turned rectangular ``top``: the free centre closest to ``at`` whose
footprint lies in the rectangle and has all four corners on the turned top. Exact and deterministic,
no draws. The allowed centres are a convex polygon -- the rectangle inset by the footprint, cut by the
turned rectangle of centres (``Top.centre_half``) -- minus the grown footprints, so the closest free
point is ``at`` itself, its projection onto one of the bounding lines (the four turned sides; the
rectangle's sides and the grown footprints' faces, as in the rectangular rule) or a point where two of
those lines meet: all are tried. An object past a turned edge with nothing in the way moves straight
in, perpendicular to that edge. Ties go to the smaller (x, y).
```

### `realm/placement.py` `nearest_spot`

```text
``nearest_free_position`` on ``support`` (a ``Top`` or ``(xmin, xmax, ymin, ymax)``, the usable top) at
``separation``, the layout gap: the authored layouts stand their objects about 1 cm apart, and at the
sampler's wider gap (or confined to the spawn bbox first) an object travels far from its authored
neighbourhood. Returns ``(x, y)`` or raises ``PlacementError``.
```
