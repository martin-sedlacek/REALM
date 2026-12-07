<!-- Archived verbatim from wiki/Known-Issues.md at a72e430 (2026-11-15). Only relative link targets were rewritten for this directory. -->

> **Archive.** Dated defect investigations of 2026-11-09 to 2026-11-11 (mesh query crash, twin layout, overlaps, contact buffer, collider default, reset drop, collider gate, body offsets), moved out of Known issues. The live page is [Known-Issues](../Known-Issues.md). This snapshot is history: commits, jobs and numbers are as recorded at the time and may be superseded.

# Known issues

Host checks do not establish simulator behavior.
Follow [Verification](../Verification-Protocol.md) for current-source Linux CPU and GPU acceptance;
`VERIFY-IN-CONTAINER` marks source assumptions still awaiting it.

## Benchmark limitations

| Area | Limitation |
|---|---|
| Original parity | Language grounding, generated semantic difficulty, replacement object distributions, archived DROID100 and legacy policy integrations remain open; see [Benchmark parity](../Benchmark-Parity.md) |
| Cross-version results | Simulator, assets, controllers, stage and scoring differ from 1.x and earlier 2.x releases; keep results separate |
| G1 realism | Calibration-specific hybrid and official Unitree profiles are fixed-base; neither walks, and no shipped fit establishes sys-ID fidelity |
| Authored props | Measured/hash-pinned approximations need visual and physical suitability review |
| Capability refusals | Unsupported task/profile/setting cells are explicit refusals, not successful evaluations |
| Interrupted runs | Planning resumes reproducibly; interrupted simulator/policy state restarts rather than being restored |
| Smoke rendering | Warp rasterizer images are for plumbing, not vision-policy results |
| Bimanual pour expert (Newton) | With the stepped-shoulder bottle every foam ball leaves at the 125 deg tilt, but some miss or bounce out of the target, roll off the table and keep rolling along the ground plane (r3/r5, 2026-11-09); success needs one ball in the target. G1 pour_pills_into_box: the side grasp at yaw +40 can tip the light bottle (1 of 2 runs, eef error 1.3 cm, bottle 90 deg in the hand) |
| Bimanual close_toolbox expert (Newton) | 5 of 6 (G1D 3/3, G1 2/3, seeds 0-2, `728b4d2`); G1 seed 0 went NaN after a re-targeted push; the lid hinge damping (1.0 N m s) makes a lid past vertical close slowly by itself |
| REALM10 twin drawers | Unparked 2026-11-11: the builder had stood the cabinet on the full-height table, 0.18 m above its 1.x height, into the 1.x camera poses; it now keeps the 1.x cabinet pose on a table cut to its bottom. What stays as in 1.x: close_drawer's cam2 (`ep_001042_cam2`, multi-view only) sits 2 cm above the cabinet top and looks across the open drawer from 5 cm. PhysX shipped V-SC distractors (round produce) roll on the 1 m table during the reset drop and settle, one of 12 off it per cell (the known PhysX roll-off item, not drawer-specific). See [REALM10 twins](../REALM10-Twins.md#drawer-twins-unparked-2026-11-11) |

DROID's eight declared cell refusals and SB-VRB/push no-op are listed in
[Tasks and perturbations](../Tasks-and-Perturbations.md#droid-gated-cells).
Catalogue, predicate, scene or random-draw corrections can change benchmark numbers; review and
version them rather than folding them into a cleanup.

## Simulator questions still open

| Component | Required review |
|---|---|
| DROID robot/control | Nucleus link/mount names, reference-vs-live mass/frame mismatch, signed joint/EE responses, reset hold and effort clipping on Newton and PhysX |
| Shared robots | Every action column, gripper travel/sign, camera mounts, gravity sag, gains/friction/delay and native-rate stage/video timing |
| Official G1 fingers | Whether Isaac Sim 6.2 interprets legacy `physxJoint:jointFriction=200` as intended; see [Bimanual](../Shared-Robots.md#official-unitree-g1) |
| Contacts | Force-column order, adjacent-link masks, intentional arm/table and arm/torso onsets, no resting false positives; DROID filtered sensing of merged multi-body objects especially needs review |
| Scene construction | Heterogeneous cloning, articulated drawer orientation/root, fluid/pill motion and repeated context teardown |
| RGB/depth/masks | Camera freshness, label inheritance, raw ID mapping, mounts/crops and every supported renderer |
| Lighting/scenery | Back wall, switch panel, room/HDRI appearance, reachability and Default/V-LIGHT exposure |
| Optimizations | Reset isolation, images, stochastic policies, decoded video cadence and performance equivalence; see [Performance](../Performance.md) |

The DROID Newton solver is MuJoCo-Warp (`njmax=1200`, `nconmax=400`, elliptic friction cones with impratio 1000 (`presets.NEWTON_IMPRATIO`, was 10),
`implicitfast`) with Newton's own collision pipeline (`use_mujoco_contacts=False`) and the
SimReady `Newton` physics variant. MuJoCo-Warp's built-in collision reduces each mesh to one convex
hull with one contact, under which resting props crept and spun (a fork moved 97 mm in a 10 s
hold); with Newton's pipeline untouched props stay within 0.1 mm at the PhysX rest height. Grasp
stability under manipulation still needs measurement. PhysX is a separate comparison condition,
not proof that Newton is equivalent.

Contact capacity. `njmax` and `nconmax` are per world in the pinned MuJoCo-Warp, so they do not
grow with `--num_envs`. put_green_block_into_bowl peaks at 511 constraint rows and 137 contacts
during the reset settle (about 300 rows while stepping), measured at 16-192 envs, but the ten
default scenes differ: in a one-env 60-step hold (2026-11-07) pick_water_bottle reaches 906 rows /
230 contacts and rotate_marker 658 / 170. With the earlier `njmax=600` both printed MuJoCo-Warp
`nefc overflow` and pick_water_bottle diverged to NaN quaternions at reset; `njmax` is now 1200
(the shared bimanual backend's value) and the hold passes all ten scenes. The limit that does
depend on `--num_envs` is Newton's mesh-contact reducer: `max_triangle_pairs` sizes one buffer
(and its hashtable) shared by all worlds, 1,000,000 by default, and a DROID world fills about
9,500 slots at rest because the desk and props are meshes. At 96 envs that is 91% full; at 128
it overflows, failed inserts probe the whole hashtable for minutes, the corrupted contacts show up
as MuJoCo-Warp `nefc overflow`, and the run dies with CUDA error 700. `realm.sim.presets` now
sizes the buffer at 16,384 slots per world once that exceeds the default (62 envs and up) and
leaves Newton's default configuration untouched below that. Saved 128/192-env probes completed
96 steps with no constraint overflow; these are physics capacity checks, not rendered-capacity
claims. On a 48 GB L40S the 128-env OVRTX run exhausted renderer memory, and the 192-env run
timed out. A later 96-env retry has complete artifacts but its log includes older renderer OOM
messages, so a clean-node rerun is needed to resolve camera acceptance (VERIFY-IN-CONTAINER).

`--deterministic` sets Isaac Lab's `PhysicsCfg.deterministic`: on Newton both the collision
pipeline and MuJoCo-Warp run in Warp's run-to-run mode, and on PhysX enhanced determinism is on.
Without it neither Newton part is reproducible on GPU (same-seed DROID runs differed by up to
3e-5 rad from step 0). Deterministic Newton uses MuJoCo-Warp's dense Jacobian: the sparse path's
sort buffer exceeds Warp's int32 array limit, which an estimate puts at about 19-20 DROID worlds
per wave (16 ran). Results are same-GPU only, and not bit-comparable with non-deterministic runs.

DROID setup choices that differ from the Nucleus asset as shipped, measured against REALM 1.x/2.5:
the Robotiq is re-mounted on an 18.2 mm adapter with the 1.x finger layout (the asset fixes it
directly on the hand frame, inside `panda_link7`), and the adapter itself is drawn and collides as
the 1.x 75 x 18 mm cylinder on the hand (`flange_coupler`, no mass of its own); the wrist camera is the original
`gripper_link_camera` pose on the flange; gripper and flange bodies are collision-filtered as one
rigid hand (REALM 2.5 disabled the same internal pairs: linkage self-contact defeats the mimic
coupling); on Newton the Robotiq mimic joints are MuJoCo equality rows whose default 0.02 s solref
let the follower knuckle lag the driven one by up to 127 mrad and the inner fingers open 215 mrad
apart while closing, so every equality row is stiffened to 0.004 s after `sim.reset()`
(`REALM_NEWTON_EQ_SOLREF`, `off` keeps MuJoCo's default; measured 15 / 29 mrad, PhysX mimic
6 / 9 mrad). The Robotiq asset carries no mimic API at all: those rows are the parallelogram's
loop joints, rigid on PhysX. With MuJoCo's default contacts the pads also squeezed a 7 cm apple out
(closure 0.8 rad against PhysX's 0.27), so DROID Newton runs every geom at solref 0.004 s
(`REALM_NEWTON_GEOM_SOLREF`), two MuJoCo-Warp substeps per 240 Hz step (`DROID_NEWTON_SUBSTEPS`,
`REALM_NEWTON_SUBSTEPS`; one step went NaN once under the pinch and, in later runs, never NaN but dropped the apple in 1 of 3 under pyramidal cones) and a gripper target slewed at the
drive's velocity limit (MuJoCo-Warp enforces none, and an instant open flung the apple off the
plate). The apple-on-plate expert then pinches at 0.33 rad in 3/3 trials; the n16 h8 debug cell
runs at 77 reset-excluded env-steps/s against 84 at one substep (idle L40S; an earlier 83 -> 48 was measured on a shared node). franka.usd authors every Robotiq link frame at the
gripper base (the joints carry the offsets), so on both engines the raw inner-finger link positions
are the base, 12 cm above the pads; `EnvState.finger_positions` therefore adds the definition's
`finger_offsets` in each finger link frame (droid.yaml: droid.usd's inner_finger origins, the 1.x
REACH point; before 2026-11-09 REACH's finger distance was measured from the gripper base); robot
colliders use OmniGibson's 1 mm contact offset; arm joint friction is 0 N m,
because the 1.x values are PhysX load-proportional coefficients, and read as absolute efforts they
stalled `ee_delta` steps in a ~1 deg stiction band; and `panda_joint7` gets armature (0.01 on
Newton, 0.03 on PhysX), because the 1.x value of 0 diverges or chatters under the explicitly
applied impedance torque once that friction is gone.

V-LIGHT draws one scale (0.25x-2x) and one colour temperature for all lights
([Tasks and perturbations](../Tasks-and-Perturbations.md)); the ambient term follows the draw only under Kit
RTX (`realm.sim.lights.apply_ambient_light`), OVRTX is unchecked. The desk's default lights are a
400 dome and a 0.08 m disk at 15,000: with the earlier 3,000 dome and 1 m disk, Isaac Sim RTX
clipped about half of each DROID view to white. Newton+OVRTX and PhysX+Isaac Sim RTX render the
same V-LIGHT draws within 0.3 grey levels, with at most 1% clipped. Shared-scene V-LIGHT scales the
studio lights by 0.3-3x; draws above about 1.5x wash out bright surfaces (up to 23% clipped). Both
lighting setups change policy inputs and need benchmark review before comparing scores.

The Warp smoke renderer draws the white desk dark grey and omits the robot from semantic masks.
Use OVRTX or Isaac Sim RTX for any image-dependent result.

Render-on-demand assumes explicit camera updates produce fresh frames. If frames lag, inspect
sensor update semantics and `--n_pre_obs_renders`; do not infer freshness from a nonzero image.
Videos are sparse in DROID by default; shared recording can force additional renders.

A per-env variant of a movable object (a swapped receiver, a replaced main object, a rescaled or swapped
distractor) is spawned as one rigid body at its own prim in both engines (`layout.variant_body_at_prim`,
2026-11-11): on Newton the variants share slot entities and each is one body at the slot prim (below); on
PhysX each variant is its own entity, and its body at the prim gives every env the same contact-filter
form, which PhysX's contact view needs. Until 2026-11-11 PhysX waves whose main / target variants mixed
one-body packages (body at `Geometry/<package>_obj_NN`) and welded assemblies (body at the prim) were
refused for their per-env body counts. A movable multi-body SimReady object (bottle + cap, jar + lid,
welded by fixed joints) is spawned as one compound rigid body at its prim, with the fixed joints
deactivated, and is sensed as that one body. What a layout still refuses as one scene runs as one-env
waves of the same plan, logged (`realm.environments.waves.wave_plans`).
On Newton, a DROID wave whose envs hold different clone variants (SB-VRB, V-SC, VSB-NOBJ, VB-MOBJ)
runs as one wave since 2026-11-10 (`realm/sim/newton_worlds.py`, `layout.slot_body_at_prim`): every
slot variant is welded onto the slot prim (Isaac Lab's Newton view pattern comes from env 0's body
path) and padded with massless, never-colliding shapes (collision group 0) to one shape layout,
because Newton and MuJoCo-Warp need the same shape count and type at every position in every world.
Probe job 276527: 11 previously refused or crashing cells, 8 envs each, all build as one wave;
`REALM_NEWTON_UNIFORM_WORLDS=0` restores the old refusal. Per-world masses reach MuJoCo-Warp
(`body_mass` / `body_invweight0` match Newton in every world, job 277409). Desk: all 41 heterogeneous
cells as 8-env waves (277130, again 277275 after the midphase fix below). Twin: 36 of 37 (277274; the
twin crash of 277131 was the Newton mesh query below, not the padding). Still refused as one scene: per-env
fixed-base or articulated variants (open_drawer VB-POSE, push_switch VB-POSE / VB-MOBJ); since 2026-11-11
such a wave's plan runs one env per wave by itself on Newton (logged), as one wave on PhysX.
Structural/shared global-light/background settings also require serial
waves; [Cluster runs](../Cluster-and-Parallel-Runs.md) describes the supported modes.

## Newton mesh query crash, CUDA error 700 (2026-11-10)

Symptom: a Newton run dies with `CUDA error 700: an illegal memory access`, reported at some later
host sync (the 277131 traceback points at `droid_control.py`; the kernel is elsewhere), and every
later wave in the same process fails because the CUDA context is lost. With `CUDA_LAUNCH_BLOCKING=1`
and `wp.config.verify_cuda` (graphs off) the failing launch is Newton's
`narrow_phase_find_mesh_triangle_overlaps_kernel`, the midphase for mesh-vs-convex pairs (here a
twin table's box top or a plate/tray hull against a prop's triangle mesh).

Cause: that kernel runs Warp's cooperative `wp.tile_mesh_query_aabb`, one 256-lane block per pair,
with a fixed 2048-slot traversal stack in shared memory (Warp 1.17.0 `native/tile_mesh.h`). A push
past the capacity is dropped but the stack counter still advances, so later pops read past the stack
and walk garbage BVH nodes. A box whose AABB covers a dense mesh (any tilt makes a table-sized box
swallow a prop) pushes about one block width per BVH level. Warp alone, an AABB covering the whole
mesh: a 327,680-triangle mesh crashes at 256 lanes and returns every triangle exactly once at 32, 64
and 128 (job 277271); in the twin pick_spoon V-SC scene the cupcake (`food_prepared_cupcake_a01`,
126,874 triangles) and a 118,456-triangle prop crash at 256 lanes; the other props (2-47k triangles)
pass at every width (277280). V-SC, SB-VRB and the object swaps put such raw triangle-mesh SimReady
props on the twin tables; it is not a padding problem: the cupcake env alone, as a one-env wave,
crashed too (277290). Before the fix 13 of 23 pick_spoon V-SC 8-env runs crashed (277197, 277232,
277265, 277273, 277290); after it none of 51 did (43 at 64 lanes, 8 at 128).

Fix (`19c0c48`, `realm/sim/newton_midphase.py`): both launchers cap `NarrowPhase.tile_size_mesh_convex`
at 64 lanes for every Newton run. The stack then grows by 64 slots per level (BVHs ~36 levels deep fit,
deeper than Warp's own 32-entry per-thread queries); the candidate triangle set is unchanged.
`REALM_NEWTON_MESH_CONVEX_LANES` overrides (`0` keeps Newton's 256 for A/B). Cost, twin pick_spoon,
8 envs, physics time per 240 Hz step of a 60-step hold (`--perf sync_profile`): Default 2.00 ms
(Newton width 2.08 ms), 16 envs 2.35 ms (2.30); V-SC 4.6-4.8 ms at 64 lanes, 3.9 ms at 128, 3.6 ms at
256 when it survives.
If Warp fixes the counter in `tile_mesh.h`, drop the cap.

Still open on the twin heterogeneous cells (not the crash above, not the padding):

- pick_spoon SB-VRB: the receiver variant `accessory_eyeglasses_a01` (4-piece raw mesh) jumps from
  0.25 to 108 m/s at step 37 while resting on the plate and table, and the world goes NaN ("Found zero
  norm quaternions"), in all 9 runs, also as a one-env wave and at Newton's own lane width (277285). An
  asset/collider problem, untested on PhysX; leave the asset out of Newton SB-VRB until its collider is fixed.
- pick_spoon V-SC: 5 of 43 8-env runs at 64 lanes and 1 of 8 at 128 ended in "Found zero norm
  quaternions" (277273, 277290, 277315, 277412). Every located case is env 4 (cupcake, lime, tomato,
  strawberry, a paper cup, the shared tray); its world goes NaN within one step from rest (body speeds
  < 0.2 m/s, every contact of the previous step finite), at a random step of the hold. Ten one-env runs
  of env 4 stayed finite, and so did the 10 runs that survived at 256 lanes, so a part of the narrower
  query (it writes triangle pairs in another order, which may change which mesh contacts the reducer
  keeps) is not excluded. Open.
- **Retracted (2026-11-10):** "Default twin layouts already put some props on the floor" (put_banana_into_box
  16, stack_cubes 8 off the desk in Default, 277291) was wrong: those were the dice / cube pairs planned at
  one pose and thrown apart at reset, fixed in the twin builder (see below). push_switch V-SC put 17 of the
  swapped-in distractors on the floor because the spawn bbox sits at the wall switch, 30 cm above the
  cabinet: they were planned in mid-air (one at the gripper's reset position, others behind the wall). Fixed
  in the planner: they now stand on the cabinet top ([Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10)).

## Twin layout defects fixed in the planner and the builder (2026-11-10)

- pick_spoon V-SC seed 1234 env 6 planned `cleaning_sponge_e01` with its AABB at x 0.308, the breakfast
  table's edge: the twin spawn bbox starts at x 0.300, 8 mm past the table. Dropped from the 5 cm reset
  height (collider branch `2717a7b`) it landed on the edge and the world went NaN in 5 of 5 runs (277994).
  The sampling rectangle is now the spawn bbox clipped to the support top with a 5 cm margin.
- put_banana_into_box `toy_dice1` / `toy_dice2`, stack_cubes `toy_dice2` on the immutable `toy_dice1` and
  `cube4` on `cube3` were planned at exactly one pose (1.x dropped the second onto the first; the builder
  stacks only on a larger footprint). Newton threw them 1-2 m at reset. The builder now moves the
  lower-ranked one to its own spot ([REALM10 twins](../REALM10-Twins.md#placement-rules)); the two Default
  plans changed.
- put_banana_into_box's coffee table (the only `table_round` twin piece) collided as `UsdGeom.Cylinder`
  gprims, which PhysX SDF props ignore (the banana ended at z 0.55 under the 0.78 m top; 277952 on the PhysX
  branch measured Default off_desk 14 -> 1 and V-SC 38 -> 3 with a box top). Every furniture part then
  collided as its bounding box, the visual staying a cylinder; since 2.5.3 a cylinder part collides as the
  convex hull of the 24-sided prism around it (below).
- put_banana_into_box `toy_dice2` stood at (0.2975, -0.1076), on the floor in every env of every cell: the
  support rule took the round coffee table's top for its bounding box, and that box turned 32 deg reads
  1.03 m across a 0.75 m table. Since 2.5.3 a round support's usable top is the inscribed disc
  ([Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10)), and the
  table collides as it is drawn, so the box's corners no longer hold objects up beside the top. The tray
  (turned 45 deg, a 40 cm footprint, 1.4 cm over the rim at its 1.x spot, 5.7 cm at a corner) stands with its centre on the
  top and is kept there, with a note on the plan: no spot on the disc holds its whole footprint.
  Since 2026-11-11 the target is an open cardboard box square to the table (0.286 x 0.230 m,
  [REALM10 twins](../REALM10-Twins.md#the-banana-twins-box-2026-11-11)): the planner moves it 14 cm onto the
  disc with its orange, nothing overhangs.
- pick_water_bottle's table is turned 133.7 deg and the support rule took its top for the env-frame bounding
  box, 2.13 times the table: V-SC distractors that did not fit in the spawn bbox were planned anywhere in
  that box, some on its corners in the air (5 of the 3 seeds x 8 envs x 6 objects, up to 0.7 m past the edge).
  Since 2026-11-11 (branch `yawed-tops`) a rectangular top turned off the env axes is the table's own
  rectangle ([Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10)).
  What stays: the lid and the frying pan keep their 1.x spots with a note on the plan. Their env-frame
  footprints cross the true edge by 5.5 cm while the objects themselves stand on the table (objects and
  table are both turned about 45 deg to the env axes, which doubles each footprint along the table), and the
  chairs under the table leave no way straight in. The same doubling keeps every sampled object on this
  twin farther from the edges than it needs to be.
- rotate_marker's immutable plate (0.15 m) overhung the counter's near edge by 2.6 cm at its 1.x pose
  (centre x 0.40, edge 0.351). Since 2.5.2 the planner moves an authored object that leaves the support to
  the nearest free spot on the usable top (x 0.476, 7.6 cm in); the only Default plan that changed.

## Plan-level overlaps after a swap, a rescale or a turn (fixed 2026-11-11, VERSION 2.5.2)

Three defects the 2.5.1 host test exempted, now pinned strictly (`tests/test_placement_sampling.py`, every
twin task x perturbation x 3 seeds, no exemptions: every free object stands entirely on its support and
interpenetrates nothing the layout did not author):

- VB-POSE drew the main's yaw AFTER its position (1.x order), so the sampler kept 5 cm from the unturned
  footprint and the turned AABB crossed a neighbour: at seed 1234 the desk banana over the apple (6 of 8
  envs), the marker over the book / bowl, the twin teaspoon over the beaker and the soda can. The yaw is now
  drawn first and the sampler places the turned footprint (one rule for neighbours and edges; the any-yaw
  inset is gone). When the turned footprint has no room in the spawn bbox (the twin / desk teaspoon across
  a 34-40 cm bbox), it goes on the support within one footprint of the bbox, as the SB-VRB receiver does;
  a fixed-base main (the desk cabinet) is not dropped, so the 5 cm edge margin does not apply to it. Every
  VB-POSE cell's RNG order changed.
- A main or target swapped (VSB-NOBJ, SB-VRB) or rescaled (VB-MOBJ) at its authored spot grew into a 1.x
  neighbour: the put_green_block twin's 3 cm cube became a 15 cm cup across the knife (7 of 8 envs at seed
  1234), the banana twin's 1.5x banana into the lemon (seed 7). After the swap / rescale the object is
  checked against its neighbours and the support's edge; when it crosses one it did not cross before, or
  leaves the top, it moves to the nearest free spot on the usable top at the layout gap (1 cm), what stands
  on it with it (`_helpers.keep_on_support`, `realm.placement.nearest_spot`: exact, no draw, so only the
  cells where something moved changed). No spot at all raises `PlacementError`.
- push_switch V-SC on PhysX with shipped colliders, 5 of 24 distractors on the floor (278616): NOT a
  rolling-radius or drop problem, so no placement rule was added. Traced (278649, `REALM_TRACE_SPEED=0.3`):
  three of the five (can, tea cup, bell pepper) left the cabinet top at 1.4-1.6 m/s UPWARDS at physics
  substep 2, i.e. they spawned intersecting the cabinet's countertop box although their planned AABB bottom
  was lifted 5 cm; 19 of the 24 catalogue distractors came to rest 1.6-4.9 cm ABOVE the planned height (the
  same wave on Newton: 0 off, dz 0.000), and the tomato / tangerine then rolled at a steady 0.35 m/s across
  the flat top to the near edge (the tomato's height varied by 5 cm on the way). The same offsets show in
  every PhysX-shipped V-SC cell (dz_p95 0.043-0.073 m vs 0.006-0.031 on Newton): the shipped SimReady PhysX
  payload (`physics:approximation = "sdf"`, no authored offsets, Isaac Lab defaults) rests and collides
  the catalogue props off their catalogue AABB. A collider item (realm/sim/colliders.py), not a plan one.
  **Retracted and fixed 2026-11-11:** neither the SDF payload nor the countertop box. Each distractor living
  in one env existed twice in PhysX (Isaac Lab replicated it onto itself); the dropped body landed on, or
  spawned inside, its unread twin at the planned pose. `realm/sim/physx_worlds.py`; after the fix 0 of 24 off,
  rest error 0.01 cm, no spawn ejection (279449). See [Status](../Status.md).

## Contact-buffer overflow (2026-11-09)

`Number of Newton contacts (N) exceeded MJWarp limit (M). Increase nconmax.` means the physics of that step
is wrong: Newton hands MuJoCo-Warp its contacts in buffer order and everything past `nconmax x worlds` is
dropped, whichever pair it belongs to. Every twin pick_water_bottle run after the spawn-time collider rules
(`9e8f27a`) printed it (530-960 contacts per world against 400) and the Robotiq / bottle state went NaN
("Found zero norm quaternions") or the bottle was knocked out of the pan. Cause: the rule decomposed the
bottle's single hull, but the SimReady bottle is a hollow 1 mm shell, and CoACD cut it into ~115 slivers
(a ~10 g bottle); with the lid's 118 hulls resting on the table (213 contacts) the buffer was full. Fixed
twice: the rule now decomposes only hulls that overfill their mesh by more than 15 mm
(`realm/sim/colliders.py concavity_depth`; bananas, hat, two pens, a lamp in the registry), and the DROID
`nconmax` is 800 (`realm/sim/presets.py`). Peaks per world under the scripted expert, all eight twins
solved: 19-357 (`tooling/physics/contact_census.py` prints the peak and the body pairs that fill it). If the
message appears again, census the scene before raising the capacity: a many-piece collider is the usual cause.

## Props that leave the desk (2026-11-09; desk suite removed 2026-11-11)

The synthetic desk suite (`REALM_DROID10`, `stages/desk.yaml`) was removed on 2026-11-11 (twins only, no
duplicated bench), so the support-probe tables that stood here (jobs 275893 / 275945 / 276042, PhysX 8-env and
Newton 4-env off-desk counts before and after the placement fixes) cannot be re-run. What they established
still holds for the twins: the placement causes are fixed in the planner and pinned on the host
(`tests/test_placement_sampling.py`), and what was left were per-asset collider defects, handled under
"Collider default" and "Bodies off the asset root" below (the PhysX `dishware_mug_a01` ejections were the body
offset, not its SDF; Newton limes and cans were raw-mesh colliders). Twin measurements: "Twin matrix".

## Collider default (2026-11-10)

REALM owns the collider of every object: `realm.sim.colliders.apply_collider_rules`, called by the DROID
scene builder (`collider_rules_spawner`, surfaces and slot variants included) and the shared engine
(`object_spawn_cfg`), ignores the approximation an asset authors and puts each mesh collider on one
ladder measured from the mesh. No rule names an asset: every branch depends on a measurement of the
mesh or body. Measurements and CoACD results are cached by geometry hash (`$REALM_COLLIDER_CACHE`,
default `~/.cache/realm/colliders`); `tooling/physics/collider_audit.py` runs the same decision offline
over the catalogue and the bimanual registry and writes a per-asset table.

| Rung | When | Why |
|---|---|---|
| bounding sphere / box | it lies within 2 mm of the surface on both engines' fits | exact, native contact pairs |
| one convex hull | the hull lies within 15 mm of the surface (99th percentile); for a part of a multi-part body, measured against the whole body's surface | a Robotiq finger cannot reach into the gap |
| convex pieces | otherwise | Newton: CoACD merged to 32 per component (it ran with `merge=False`, which ignores the cap: the mug was 179 pieces), halved to 16 / 8 / 4 until no piece is thinner than 3 mm (an object at 1.5 m/s crosses 3 mm in one 480 Hz substep; 1.4-2.5 mm pieces of thin-walled cups and caps took worlds to NaN on impact), each component its own hull where that fits, slivers below 1 mm^3 dropped |

- **Newton gets exactly the ladder, scenery included.** 211 of 226 SimReady Newton payloads author no
  approximation, and Newton then imports the collider as a raw triangle mesh (`GeoType.MESH`), dynamic
  bodies included. In bare Newton 1.6.1 + MuJoCo-Warp (`tooling/physics/newton_rest_probe.py`, CPU) a
  lime's convex hull, its CoACD pieces and a 64-vertex hull all fell through a static triangle-mesh
  slab (the DROID desk top is one) and rested within 0.1 mm on a box or convex slab; raw lime meshes
  were flung when struck. So the desk is convex pieces on Newton too (70 of its 84 parts are hulls).
- **PhysX keeps an authored SDF for the hull / pieces rungs, and its scenery as authored.** PhysX's GPU
  hulls are 64-vertex subsets of the mesh: round props sat 4-7 mm into the desk and rolled off it in
  V-SC (165 of 520 props moved > 3 cm against 36 with SDFs, jobs 277370 / 277434); V-HACD's pieces of
  the desk stood 3 cm proud of its top and launched props placed on it (277289). Primitives still
  replace the SDF. On PhysX the rules therefore change 14 of 227 catalogue packages (primitives and
  mass fixes); on Newton 147.
- **Articulated objects** (live revolute / prismatic / spherical joints: toolbox, cabinets) keep the
  earlier rules. Multi-part SimReady props that DROID spawns as one body are not articulated.
- **Mass properties:** authored inertia above m r_max^2 or breaking I1 + I2 >= I3, and a centre of mass
  outside the collider's hull, are recomputed from the collider at the authored mass (15 + 6 catalogue
  packages, among them `dishware_mug_a01`: 0.1 kg with 0.0028-0.0031 kg m^2, 4x the possible maximum).
  Authored masses are not changed; the audit lists 80 packages whose density over their closed volume
  is outside 30-3000 kg/m^3 (cardboard boxes at 5 kg/m^3, a can of beans at 941,843) for review.
- `REALM_COLLIDER_RULES=legacy` restores the earlier rules (main / target hull upgrade, Newton full
  hulls); `REALM_COLLIDER_RULES=off` applies no REALM rule at all, every asset collides as shipped and the
  rules are only logged (`off, as shipped; auto would: ...`). "Shipped" for a twin object means the
  bimanual registry wrapper's collider, which `tooling/bimanual/normalize_assets.py` already replaced
  (a SimReady SDF becomes a REALM convex hull). Since 2026-11-11 the DROID engine on PhysX spawns the
  SimReady package behind each wrapper instead (`realm/assets/shipped.py`, `REALM_SHIPPED_ASSETS=off`
  keeps the wrapper), so on the default engine "shipped" is the dataset's own SDF, mass and material;
  `tooling/twins/shipped_colliders.py` writes the same mapping as a suite copy (the only way before).

### Shipped SDF props under the Robotiq (2026-11-11)

PhysX + Kit on the shipped SimReady colliders (`REALM_COLLIDER_RULES=off`, suite from
`tooling/twins/shipped_colliders.py`): the DROID scripted expert solved 5 of the 8 twins (job 277872);
pick_spoon and rotate_mug failed, put_banana_into_box is the twin table defect. With the registry
wrappers (REALM convex pieces, friction 1.0 / 0.8, no authored mass) both succeed on PhysX, so that
comparison mixed collider and material effects. Separated with one-env expert runs, per-step finger
forces (`REALM_EXPERT_TRACE=1`, Isaac Lab filtered finger-vs-object normal force) and videos, jobs
278241 / 278602 / 278613 (the last on the 5 cm reset drop, identical outcome):

- **The expert and the descent are right.** The teaspoon lies on the table, not the tray; the fingertips
  stop 3 mm above the table top (`THIN_CLEARANCE`) with the spoon between the pads in xy, the same
  pose as the successful hull run. The "3 cm above" reading is the pad centre (13.9 cm below the
  flange) against the fingertip (16.9 cm).
- **Teaspoon (SDF, 0.9 mm sheet): no contact at all.** Both fingers read 0.0 N through the whole close
  (closure 0.11 -> 0.74, gap 10.5 -> 3.6 cm) until the pads meet each other (3.14 cm, 0.783 = full
  close); only then 0.5-0.9 N as the closed pads rest on it. As REALM convex pieces the pads stop at
  3.55 cm (0.749) with a steady 5.4 / 5.5 N per finger and the spoon lifts 12 cm. The SDF spoon also
  jitters +-3 mm at rest on the table; the convex one is still.
- **Mug (SDF, 3.4 mm wall): point contacts that do not carry.** The rim pinch is real, 11-16 N per
  finger (24-30 N) at closure 0.712, then in the lift the forces fall 12.7 / 12.7 -> 7.3 / 9.3 ->
  7.0 / 0 -> 0 / 0 N within five control steps while the pads slide up to full close; the mug never
  moves. With the mug at 0.1 kg (with or without REALM friction) the closing pads push it 2.2 cm
  sideways, perpendicular to the pinch, and close on nothing. As REALM convex pieces: 29 N peak,
  5-7 N per finger held through the lift, rotated.
- **What does not change the outcome** (one cell each, both tasks): REALM friction 1.0 / 0.8 on the
  prop, mass 0.1 kg / 0.02 kg, both together, `physxSDFMeshCollision` resolution 1024 + margin 3 mm,
  contact / rest offset 5 mm / 0, and the Robotiq pads themselves cooked as SDF triangle meshes
  (`REALM_ROBOT_PAD_SDF=256`, PhysX accepts SDF on the articulation links; the pad meshes are not
  watertight; still 0 N on the spoon). PhysX samples SDF-vs-convex contacts at the convex shape's
  vertices: a sheet between the pad corners is never seen, and a thin curved wall is seen at a few
  points whose normals do not carry a lift.
- **The shipped authored masses are a second defect, and the one left once the contact is fixed:**
  mass over the asset's own authored density x its closed collider-mesh volume is 10x (teaspoon, 191 g),
  5.6x (mug, 2.24 kg), 3.2x (a bowl), 5.2x (a wine glass), 17x (bottled water, 170 g), 0.26x (a chips
  bag); 6 of 10 measured twin stand-ins (`~/runbook/streams/realm_v2_isaaclab_measure_shipped.json`).
  With the mug as convex pieces (the rule below) the pinch is 11-14 N per finger and still slides off
  the 2.24 kg; at 0.40 kg (its density x volume) it lifts and rotates, with the shipped friction 0.35
  (job 278646: mass alone succeeds, REALM friction alone does not).

**Two rules**, measured from the mesh, no asset named:

1. **Thin grasped props take the convex rung on PhysX** (`choose_collider`, `THIN_GRASP_FEATURE_M` =
   5 mm in `realm/config/shared.py`): the main object, when its closed collider mesh has a mean
   thickness 2V/A below 5 mm, collides as the ladder's hull / pieces (`thin_hull` /
   `thin_decomposition`) instead of its authored SDF; targets, distractors, scenery, open meshes and
   everything thicker stay shipped (the 5.9 mm bowl, the 14 mm banana, the 3.5 mm tray the banana goes
   into). Measured thicknesses of the twin stand-ins: teaspoon 0.9, mug 3.4, bottled water 0.3 (+ cap
   1.2), tray 3.5, paper cup 0.9, wine glass 2.1, bowls 3.1 / 5.9 / 11.8, banana 14, lemon 21, orange
   28, chips 18 mm.
2. **Masses above solid material are replaced** (superseded 2026-11-15 by REALM's one material-aware mass
   rule, `realm/assets/mass_rule.py`: [Newton TODO](Newton-TODO-2026.md#one-mass-rule-for-both-engines-2026-11-15-branch-mass-unify)).
   As first shipped (2026-11-11): an authored mass above 1.5x the asset's own density x the closed collider
   volume was set to that value (inertia recomputed), below 0.5x kept, beyond 10x (`MASS_RULE_MAX_FACTOR`, now
   removed) kept as shipped because the asset's density / mesh volume pair was itself suspect. That left the
   twin teaspoon (10.2x, 191 g) and, at the twin's smaller scale, the wine glass (0.91 kg) as shipped on PhysX,
   while Newton weighed the wrappers at 1000 kg/m^3 (2.4 g, 0.025 kg). Audit of the first version:
   `~/runbook/streams/realm_v2_isaaclab_mass_rule_audit.txt`.

**Verification** (DROID scripted expert, PhysX + Kit, one env, the shipped twin suite regenerated on the
tree, `REALM_COLLIDER_RULES=auto`; job 279287 on `a561cab`, the guard re-check 279298 on the final code):

| Twin | before: shipped, no rule (277872) | after: both rules |
|---|---|---|
| pick_spoon | fail (pads close through the SDF handle) | success, `thin_hull`, 191 g kept (10x, guard), 138 steps |
| rotate_mug | fail (pinch slides off the SDF wall) | success, `thin_decomposition` + mass 2.242 -> 0.365 kg, lifted 11.6 cm, rotated, 225 steps |
| put_green_block_into_bowl | success | success (the 5.9 mm bowl stays SDF; mass rule on the bowl) |
| put_banana_into_box | fail (twin table, fixed in `d325f82`) | success, 315 steps (banana 14 mm stays SDF, 0.24 -> 0.07 kg) |
| rotate_marker | success | success |
| pick_water_bottle | success | success, 170 g kept (18x, guard) |
| stack_cubes | success | success |
| push_switch | success | success |

5 of 8 -> 8 of 8. Stability on the same tree, 8-env support probe, Default cells identical with the
rules on and off: pick_spoon 0 off / 8 sunk (a Palatial half apple), rotate_mug 0 / 3, pick_water_bottle
0 / 2; the Default debug evals of pick_spoon and rotate_mug (8 envs x 8 repeats, 48 steps) pass
`check-run` under the rules (278642, 279287). V-SC on the same tree (279383, rules off -> on, hold phase,
56 objects): rotate_mug 4 -> 4 off the desk, 12 -> 16 sunk; pick_spoon 2 -> 7 off, 16 -> 12 sunk: the five
more are swapped-in fruit (an apple at 0.16 -> 0.089 kg, a tomato at 0.12 -> 0.063 kg) that the known V-SC
edge kick now launches off the table at their lighter, plausible mass. Nothing changes on the Default
cells; the V-SC edge kick stays the placement agent's open item.

### Reset drop (2026-11-10)

The twin plans stand every prop exactly on its support (pick_spoon V-SC env 4: every AABB bottom at the
table top, 0.7987 m, the teaspoon 0.1 mm into it) and the DROID reset wrote those poses as they are;
`DROP_HEIGHT` (0.1) is only the planner's fallback for an object it could not place, and the 2 s
`SETTLE_S` ran with the objects already in contact. Now `scene_builder.write_object_poses` lifts every
movable, non-articulated object so that its planned AABB bottom is `SPAWN_DROP_M` (5 cm, at least
`SPAWN_DROP_MIN_M` = 2 cm, `realm/config/shared.py`) above where the plan rests it and lets it fall in
the settle; an object resting on or in another movable object (the upper cube of a stack, the bottle
in the pan) is lifted by that object's lift plus the drop (`spawn_lifts`, `tests/test_spawn_drop.py`).
A 5 cm fall lasts 0.1 s; the 2 s settle is the same on both engines. The plan (x / y / yaw and the
planned rest z that the journal and the scoring use) is unchanged; the run's simulation record carries
`reset.spawn_drop_m` and `reset.settle_s`. `support_probe` now reports the rest-pose error (settled
minus planned AABB-centre z): median 0.0-1.5 mm per twin cell, 95th percentile 4-6 mm on most cells,
19 mm on pick_spoon (the teaspoon, 13 mm tall, read through a loose AABB), 31 mm on pick_water_bottle
(the bottle standing in the pan drops onto the pan after it) and 51 mm on put_banana_into_box (props
that leave the tray; a placement defect, below).

**Supported objects (2026-11-11).** An object resting on or in another movable object (a bottle in a pan,
the upper cube of a stack, the tray's contents) used to get its support's lift plus its own 5 cm, so it
reached the support only after the support had landed and bounced: on PhysX with the shipped colliders
twin pick_water_bottle Default went 0 -> 4 of 32 bottles off the desk with an unchanged plan (placement
job 278614; reproduced 278652: off_desk 4, rest-pose p95 58 mm). It now takes its support's lift and no
lift of its own (`spawn_lifts`): the planned gap is kept and the two fall together. PhysX shipped, 8 envs
(`support_probe`, hold phase): twin pick_water_bottle Default off desk 4 of 32 -> 0, sunk 6 -> 2,
rest-pose p95 58 -> 4 mm (278652 -> 279287, rules off in both). put_banana_into_box Default on the
`d325f82` table: 10 of 48 off the desk with the rules on and off alike, 8 of them `toy_dice2` in every
env, planned at x = 0.297 m by the placement merge and landing on the floor (bottom -0.78 m) -- a
placement defect, not the drop -- and the orange 2 of 8 off the tray it falls with (restitution 0.4 on
the shipped tray; 0 off before the table change, 278652).

### Collider gate (2026-11-10)

New assets go through the gate once; failures are excluded by measurement, never patched by hand:

```sh
./scripts/run_apptainer.sh python -u tooling/physics/settle_probe.py --sim_preset newton \
    --packages all --registry --isolate --drop 0.3 --verdicts realm/config/objects/collider_gate.json
```

drops every movable catalogue package and bimanual registry asset (317) onto the DROID desk under the
collider default, holds it, pushes it into a neighbour at 0.8 m/s, reruns the assets of a NaN wave one
per wave, and merges `pass` / `fail` with causes (`nan`, `flung`, `*_sunk`) into the gate file, keyed by
the asset's geometry hash and the collider-rules version (`realm/assets/collider_gate.py`,
`realm.sim.colliders.asset_geometry_hash`); an unchanged asset is skipped next time.
`realm.assets.collider_gate.failing_assets(engine)` is what scene and placement sampling should skip.
**Follow-up:** the samplers (`realm/placement.py`, the perturbations' catalogue draws, the twin builder)
do not read the gate yet, and `realm/config/objects/collider_gate.json` is not committed: the runs below
wrote `tmp/collider_gpu/logs/gate_*.verdicts.json` in the collider worktree.

Newton, commit `9bd9d4d` (jobs 277950 default, 277951 legacy), 317 assets:

| Rules | Pass | NaN alone | Flung | Sunk at rest / after the push |
|---|---|---|---|---|
| default | 285 (89.9 %) | 15 (8 registry) | 10 | 4 / 3 |
| legacy | 234 (73.8 %) | 13 (7 registry) | 9 | 56 / 5 |

Default-rule NaNs: thin / flat objects (a wrinkled towel, a sugar packet, a chocolate bar, a cutting
board, a table knife, a tablespoon, a pen, a flower, a tray, a wicker basket, hand tools) and the
toy box; flung: eyeglasses, cups and glasses, a soap dispenser, a candle, a teapot, the pour bottle.

### Twin matrix (2026-11-10)

`tooling/placement/support_probe.py`, 8-env Newton waves, one process per cell, commit `2717a7b`
(5 cm drop), jobs 277943-277948; the same cells before the drop at `1997a12` (277552 / 277553,
repeats 277696 / 277697). Crashes are `Found zero norm quaternions` (a world went NaN).

| | legacy, no drop | default, no drop | legacy, drop | default, drop |
|---|---|---|---|---|
| 37 twin cells, crashed | 2 (pick_spoon SB-VRB, pick_water_bottle V-SC) | 2 (push_switch V-SC, stack_cubes SB-VRB) | 3 (pick_spoon V-SC, pick_spoon SB-VRB, put_banana V-SC) | 2 (pick_spoon V-SC, pick_spoon SB-VRB) |
| 8 Default controls, crashed | 0 | 0 | 0 | 0 |
| repeats (4 x 6 cells), crashed | pick_spoon SB-VRB 4/4, stack_cubes SB-VRB 1/4 | push_switch V-SC 4/4 | pick_spoon SB-VRB 4/4, pick_spoon V-SC 4/4 | pick_spoon SB-VRB 4/4, pick_spoon V-SC 4/4 |
| off desk / sunk at warm-up, completed cells (objects) | 128 / 243 (1,488) | 97 / 258 (1,528) | 98 / 235 (1,416) | 110 / 246 (1,488) |

Default controls (8 cells, 272 objects), off desk / sunk at warm-up: legacy 26 / 54 before the drop
and 19 / 49 with it; default 24 / 51 and 23 / 47 (put_banana_into_box 19-21 off in every run, rotate_marker
2 under the default with the drop, the rest 0 off).

**PhysX + Kit, shipped colliders (`REALM_COLLIDER_RULES=off`), with the 5 cm drop** (commit `d6dead3`,
jobs 278233 / 278234): the 8 Default controls complete with 0 off the desk and no crash (rest-pose
error median 0.0-2.4 mm per cell, 95th percentile 2-18 mm, put_banana_into_box 50 mm from its tray
contents); the 37-cell matrix completes 33 cells (the 4 SB-VRB refusals are PhysX's declared
contact-sensor refusal for per-env body counts, not physics) with 111 off the desk / 298 sunk of
1,424 objects at warm-up and no NaN: put_banana_into_box V-SC 38 off (its tray tips), push_switch V-SC
22 (mid-air distractors), put_green_block V-SC 11, pick_spoon V-SC 5. The drop is one shared rule and
does not misbehave on PhysX; the "sunk" column is the probe's loose AABB indicator (8 per cell is the
main object's rotated box) and `off_desk` is the reliable count. put_banana_into_box's 16-21
off-desk props in every cell are the tray's contents leaving it and are the same under both rule sets.

What the matrix says about Newton, in order of weight:

- **Edge kick.** With the 5 cm drop, twin pick_spoon V-SC env 6 crashes under both rule sets, 6 of
  6 runs (277943 / 277944 / 277947 / 277948, traced in 277963 with `REALM_TRACE_SPEED`): the planned
  AABB of distractor `cleaning_sponge_e01` (13.7 g) starts at x = 0.308, the breakfast table's edge,
  so it hangs over it. It reaches the edge at 1.0 m/s and one 480 Hz substep later leaves at 5.5 m/s
  toward the robot, passes through the arm and the world goes NaN. Without the drop it started at rest
  on the edge. On PhysX with the same colliders (278002) the same landing is 0.6 m/s with no kick; the
  sponge then slides off the edge and falls to the floor (off desk, no NaN). The overhang is a
  placement defect (an object planned at the support's edge), owned by the placement work; the kick
  itself, a contact impulse on a convex edge that the arm does not stop, is a Newton observation to
  track even with valid placement.
- **pick_spoon SB-VRB** crashed 5 of 5 under legacy before the drop (env 7's receiver
  `accessory_eyeglasses_a01`, a 4-part raw mesh, jumped to 108 m/s), passed 5 of 5 under the default
  before the drop (the parts become convex pieces with the centre of mass inside each), and crashes
  5 of 5 under both rule sets with the drop: the same edge kick, env 5's receiver `cleaning_barSoap_b01`
  planned with its AABB at the table edge (x = 0.336) leaves at 5.8-7.1 m/s one substep after landing
  (278235). Both pick_spoon failures with the drop are the overhang, not the colliders.
- **push_switch V-SC** is a placement defect: the seed-1234 plan puts the V-SC distractors at
  z = 1.23 m, in mid-air above the cabinet (top 0.89 m), one inside the robot's reset pose and others
  behind the wall. Under the default rules without the drop the orange / pear convex hulls are pushed
  out of the robot at 10 m/s at the first substep and the world goes NaN (277909); legacy raw meshes
  passed through the arm; with the drop the distractors fall 30 cm and 20-22 of 24 end off the
  cabinet under both rule sets. Not a collider case.
- **Cupcake (pick_spoon V-SC env 4, `food_prepared_cupcake_a01`, 126,874 triangles):** 1 in 8 runs
  went NaN under legacy; under the default it is one 5.5 mm-deep hull and did not NaN in 6 runs of
  the cell (the cell now fails on the sponge instead).

Settle / push probe over the catalogue (216 movable packages, 21 per wave, `tooling/physics/settle_probe.py`,
commit `1997a12`, jobs 277556-277559; L40S nodes shared, step times indicative):

| Probe | Newton legacy | Newton default | PhysX legacy | PhysX default |
|---|---|---|---|---|
| bad props (NaN wave, > 5 mm into the desk by their collider, flung) | 111, 4 of 11 waves NaN | 70, 2 of 11 waves NaN | 34 | 32 |
| step time hold / push (ms) | 211 / 266 | 111 / 150 | 111 / 115 | 111 / 112 |
| Newton contacts per world, peak hold / push | 585 / 558 | 232 / 227 | | |
| Twin pick_water_bottle expert, contact peak per world | 301 | 298 | | |

Open on Newton after this work: the edge kick; NaNs of thin / flat objects under both rule sets (the
gate lists them); toppled bottles that rest 5-20 mm into the desk after a push; the REALM10 twin lid
(`lid/gerjlh`, 118 authored hull parts) holding 213 of the ~300 contacts of the water-bottle twin.
PhysX + Kit on the shipped colliders is the default engine since 2026-11-11; the Newton items are
tracked in [Newton TODO](../Newton-TODO.md).

## Bodies off the asset root (fixed 2026-11-10)

A SimReady package authors its rigid body at `Geometry/<package>_obj_NN`, and in 34 of the 173
fetched single-body packages that prim is not at the asset root frame (`dishware_mug_a01` +3.7 cm z,
`cleaning_towel_a01` +24 cm, `food_egg_chicken_a01` turned 90 deg; the PhysX and Newton variants
agree). An Isaac Lab `RigidObject` view is that body, so its root pose is the body's. The DROID
engine wrote the prim pose as the body pose (the asset moved by minus the offset, e.g. the mug 3.7 cm
into the desk) and read the body pose back as the prim's (its AABB then reads off by the offset).
Newton slot variants and merged assemblies were not affected: their body is the prim (`713651e`).

The fix measures the body's pose in the prim frame once per asset from the USD
(`scene_builder.body_offset_of`, preset variants selected in a session layer) for every movable,
non-articulated object whose body is not its prim (`layout.body_at_prim`), composes it into the reset
pose (`view_root_pose`) and inverts it on read-out (`articulation_prim_pose`, as for articulation root
links). Plans, RNG and zero-offset assets are unchanged. `support_probe` hold counts (off desk / AABB
bottom > 1 cm under the desk top / moved > 3 cm), 8 envs:

| Cells | Newton before | Newton after | PhysX before | PhysX after |
|---|---|---|---|---|
| 8 DROID10 cells (4 V-SC / SB-VRB, 4 Default) | 3 / 79 / 40 of 352 | 2 / 33 / 11 of 296 * | 31 / 58 / 59 of 312 | 0 / 47 / 18 of 312 |
| offset assets only | 0 / 38 / 27 of 113 | 0 / 3 / 5 of 95 * | 28 / 19 / 42 of 89 | 0 / 8 / 3 of 89 |
| 3 twin Default cells (control, no offset asset) | 16 / 29 / 24 of 112 | 16 / 26 / 24 of 112 | 0 / 16 / 0 of 112 | 0 / 16 / 0 of 112 |

`dishware_mug_a01` now reads its AABB bottom 1.6 mm under the desk top on both engines (before:
-5.8 cm on Newton, thrown off the desk on PhysX). The remaining "sunk" rows are loose AABBs of round
produce and V-SC slot variants. \* rotate_mug:V-SC (Newton) is missing from that run: env 7's
`food_produce_lime_b01` (raw triangle mesh, above) is flung hundreds of metres in every run before and
after the fix, and in some runs it goes non-finite and takes the world's robot with it ("Found zero
norm quaternions"): 4 of 12 runs before the fix, 4 of 15 after (pre-existing, not addressed). Jobs 277172-277175 (first fix), 277199-277201 (final), 277233-277235 and
277255-277256 (rotate_mug:V-SC repeats); logs under `.claude/worktrees/agent-a323da0f8da52b96e/tmp/body_offset/`.

The shared / bimanual engine is not affected for rigid objects: every rigid registry object (101 of
110) is a normalized wrapper whose default prim carries the rigid body; the other 9 are articulations,
read through their links.

## Troubleshooting

The kitless OVRTX renderer keeps its own UJITSO derived-data cache (compiled materials and textures of every
scene it has drawn), and its default path is **inside the ovrtx wheel** under the venv, i.e. on the container's
writable root (`$REALM_TMP_DIR/ovrtx_renderer.log`: `Started new bucket file .../ovrtx/bin/cache/DerivedDataCache/...`).
Under Apptainer's `--writable-tmpfs` that root is a 64 MiB fuse-overlayfs, so the store logged `current max cache
size: 0.000 GB`, ran a 30-second garbage-collection loop, refused every derived chunk above its 1 GiB safety margin
(`Not enough space on disk to write data (Needed: ~1.2e9, available: 0 - 1073741824 safety)` -> `Should not store
into a bucket that has been deleted`) and the renderer looped on `Failed to load OVTex ... rebuilding` until the cell
timed out; scenes whose chunks fit (the V-BG Office room) only paid the compile, the V-BG Hospital room never
finished. Kit's own `/isaac-sim/kit/cache/DerivedDataCache` is not involved. Fixed on three levels:
`realm/sim/launcher.py ensure_ovrtx_datastore_cache()` points the renderer at
`/isaac-sim/kit/cache/ovrtx_datastore` (`RendererConfig.datastore_cache=local://...`, set before Isaac Lab's
`redirect_shader_cache` initialises the native library; `OVRTX_DATASTORE_CACHE_PATH` overrides), so the cache lives
on the persistent Kit cache bind next to the driver shader cache; `scripts/run_apptainer.sh` gives Slurm-job
containers a node-local directory overlay as writable root (`/tmp/<user>-overlay-<jobid>/<pid>`, removed on exit;
`REALM_OVERLAY_DIR`, `=tmpfs` restores the old root) and a per-job node-local Kit cache seeded from the shared one
(`REALM_KIT_CACHE`, `=shared` binds the Lustre cache directly). Measured on a Hospital-room V-BG cell: cold 880 s,
warm 177 s, 5.9 GB of derived data for that one scene; a fresh per-job cache seeded from the shared store runs it in
209 s including the copy. Nothing writes to the shared store unless `REALM_KIT_CACHE=shared`: to warm it for a new
room or asset set, run the V-BG cells once with that setting on a single allocation, rooms in sequence. The shared store
is warm for all four V-BG rooms as of 2026-11-07 (5.9 GB; office 502 s, warehouse 179 s, simple_room 178 s when warmed). The first V-BG render of a cold cache is a CPU-bound
material compile of 13-15 minutes that stretches past a 2,400 s cell limit when the node is oversubscribed, so keep
the V-BG cells of a sweep inside one allocation (warm per-job cache) and do not run two cold compiles on one node.

| Symptom | Check / action |
|---|---|
| V-BG cell sits in its first render for 30+ minutes, log full of `[carb.datastore.plugin] Should not store into a bucket that has been deleted` and `Failed to load OVTex ... rebuilding (try: N)`, then `StreamingStatusManager: Streaming client omni.rtx.MaterialDb timed out` | The OVRTX datastore has no disk budget: launcher older than `ae0c834`, `REALM_OVERLAY_DIR=tmpfs` without the datastore redirect, or `OVRTX_DATASTORE_CACHE_PATH` on a full disk; see the paragraph above. Not a simulator result |
| V-BG cell silent for 15-40 minutes after `CUDA graph took`, 13 cores busy, GPU idle, no datastore messages | Cold material compile in OVRTX's first render (main thread in `ovrtx ... wait_op`); 13-15 min alone, longer on an oversubscribed node. Warm the per-job cache first or raise the cell limit; `tmp/fix/stack_cell.py` in the verification worktrees dumps stacks every 300 s |
| Kit dies at start with `Failed to create shared memory named carb-RStringInternals-<pid>` | A stale `/dev/shm/carb-RStringInternals-<pid>` from another user's earlier process on that node collides with a reused pid (l40s-01 holds thousands of such segments). Infrastructure flake, not a simulator result; `tests/run_suite.py` reruns such a test once and records `infrastructure_retry` in the result |
| Job COMPLETED but missing output | Kit can exit 0 after exceptions; require printed verdicts, complete artifacts and strict JSON/JUnit evidence |
| Segfault after a verdict | Inspect artifacts and logs; teardown status alone establishes neither pass nor failure |
| Missing `isaaclab` | Use the runtime wrapper and direct Python/`bash -c`; `bash -lc` may select host Python |
| Old image/data paths | Select the new Isaac Lab image and a data parent containing `realm_assets/`; old 1.x datasets are insufficient |
| Headless startup failure | Pass `--viz none` |
| Apptainer temporary-space failure | Bind a real per-job `REALM_TMP_DIR`; writable overlays can be only 64 MiB |
| Fakeroot build fails on Lustre | Build on local disk, then copy the validated SIF |
| Asset download HTTP 429 | Export a Hugging Face read token as `HF_TOKEN` and rerun the idempotent fetch |
| Policy connection/inference timeout | Check server process, host/port, metadata, batch size and checkpoint contract |
| Policy server log: `Errno 98 ... address already in use`, eval still runs | Two jobs on one node started servers on the same port; the eval is talking to the other job's server and dies when that job ends. Use a per-job port (`8000 + job id % 1000`, as both `scripts/clara/interactive/sbatch_*` launchers do) |
| Boolean YAML ignored | Remove trailing commas: `false,` is a truthy string |
| Short-run throughput looks poor | Separate runtime/scene startup from stepping; compare several waves per process |

Do not bypass the wrappers with bare `apptainer exec ... python`: runtime activation is part
of the launch contract. See [Installation](../Installation.md) for paths and asset preparation.

## Evidence rules

A new suite invocation clears old JUnit and writes incomplete JSON before children run.
Strict report checks require the requested selection, current source/test fingerprint, completed
JSON and matching successful JUnit cases. Missing verdicts, stale files and partial prior runs
cannot satisfy a gate. Record manual image/physics reviews alongside automated evidence.
See [Verification](../Verification-Protocol.md) for exact commands and required records.

## Module docstring moved out of `realm/assets/shipped.py` (2026-11-16)

Verbatim; the code keeps a short summary of the constraints.

```text
Registry stand-ins as the SimReady packages they wrap, colliders and materials as shipped.

Masses are not: both engines weigh a stand-in and its package with REALM's one mass rule at spawn
(``realm.assets.mass_rule``; the same hint, the same authored mass, the same mesh: the same mass).

The REALM10 twin objects come from the shared-engine registry, whose normalised wrappers
(``bimanual/assets/objects/<key>/model.usda``, tooling/bimanual/normalize_assets.py) reference a
SimReady package and replace its shipped collider (an SDF in the PhysX payload) with a REALM-authored
convex hull / decomposition, its mass and its physics material. Newton is validated on those wrappers;
PhysX + Kit is validated on the packages as shipped (wiki/Status.md). This module maps one to the
other without touching the plan's world geometry:

* :func:`shipped_fields` -- the ``usd``-kind fields of the package behind one wrapper: the same AABB
  centre, the same world orientation of the geometry and the same per-axis size. The wrapper turned
  its source by a 90-degree-multiple rotation (``/obj/src_frame``) before centring it, so the package
  is spawned at ``orientation * that rotation`` with its bounding box permuted back.
* :func:`engine_plan` -- the plan an engine spawns: on PhysX every registry stand-in that names a
  SimReady package on disk becomes that package; on Newton, and for every other object (primitives,
  catalogue packages, stand-ins without a package), the plan is returned as it is. The planner, the
  plan journal and the plan hashes never see the difference: this is applied where a scene is built
  (``RealmEnv``, and before the wave rules count bodies in ``realm.eval``).
* ``tooling/twins/shipped_colliders.py`` writes the same mapping out as a suite copy.

``REALM_SHIPPED_ASSETS=off`` keeps the registry wrappers on PhysX too (A/B). Container only below
:func:`use_shipped` (pxr).
```

## Module docstring moved out of `realm/assets/collider_gate.py` (2026-11-16)

Verbatim; the code keeps a short summary of the constraints.

```text
The collider gate: which movable assets passed REALM's drop / settle / push probe, per engine.

The gate is a measurement, not a list of hand fixes. ``tooling/physics/settle_probe.py --verdicts``
drops every catalogue package (and, with ``--registry``, every movable bimanual registry asset) onto
the DROID desk under REALM's collider default, holds it, pushes it into a neighbour, and records per
asset and engine ``pass``, ``fail`` or ``inconclusive`` with the causes (``nan``: the world went non-finite with the asset
alone; ``*_sunk``: it ended more than 5 mm below the desk top by its own collider; ``flung``: more than
25 cm up or faster than 4 m/s). Entries carry the geometry hash of the asset's USD
(:func:`realm.sim.colliders.asset_geometry_hash`, which includes the collider rules' version), so a new
or changed asset is probed once and an unchanged one is skipped::

    ./scripts/run_apptainer.sh python -u tooling/physics/settle_probe.py --sim_preset newton \
        --packages all --registry --isolate --verdicts realm/config/objects/collider_gate.json

Buffer exhaustion is ``inconclusive``: no asset is blamed for an invalid engine budget. Consumers
requiring compatibility must require a current, matching ``pass``; absence from a blacklist does
not establish compatibility. The probe records protocol, physics version and test settings.

Scene and placement sampling are meant to skip :func:`failing_assets` (follow-up: the samplers do not
read it yet). Host-safe: JSON only.
```
