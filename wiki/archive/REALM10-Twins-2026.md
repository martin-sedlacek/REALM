# REALM10 twins: history (2026)

Moved verbatim from [REALM10 twins](../REALM10-Twins.md) on 2026-11-15: the dated verification rounds,
the pi0.5 runs and the fixes they found, the drawer-unpark investigation, the banana-box validation, the
embodiment gallery and the panorama audit. The live page keeps the current construction and rules.
Paths such as `realm/sim/colliders.py` are as they were at the time (now `realm/sim/colliders/`).

## Verification (2026-11-09, Newton + OVRTX, one env, 60-step hold)

All ten build, render and hold with finite states. See the runbook stream `realm_v2_isaaclab` for the
render sheets and drift numbers of each round. Open items:

- Materials: tiles come from the full SimReady Central copy (`/mnt/datasets/simready_central`, 583 GB, 186
  `t_*_tile` materials). Light woods use `t_wood_recycled_a01`, the orange pine chairs `t_wood_oak_a02`, darker
  woods `t_wood_walnutPanelling_a02`.
- Glass (2026-11-14): registry wrappers built before then frost every glass material and force partly
  transparent `UsdPreviewSurface` opacity to 1 (`made_opaque` in the registry). The asset files stay as built;
  at spawn `realm.sim.materials.restore_source_materials` (both engines) restores the source binding and
  opacity on the runtime stage's own layer, so the water glass, wine bottle and wine glass render as glass on
  Newton + OVRTX and PhysX + Kit alike, on the default render settings. `normalize_assets.py` no longer
  writes the override. Render cost per policy query on OVRTX: about +2-3 ms on DROID, within noise on YAM.
- The 1.x carpets are left out (they belonged to the 1.x rooms). push_switch has a white wall panel where the
  1.x wall stood (`wall_ahead`).
- The drawer tasks were parked from 2026-11-09 to 2026-11-11 (the cabinet stood 0.18 m above its 1.x height,
  in the camera poses); see [Drawer twins](../REALM10-Twins.md#drawer-twins-unparked-2026-11-11) below.
- Lighting: the task-overhead disk light was removed by maintainer request (2026-11-13).
  Twin panoramas use their background dome lighting; no extra ceiling disk is spawned.
- Dice, ticket and tea bag are primitives: no SimReady, Palatial or ALLSIDES collection has a model of them.
  They are named by what they show, not by what they stand in for: the builder writes each object's
  instruction noun (`semantic_class`) from the spawned asset (`realm/assets/nouns.py`) — a primitive's
  colour and shape (dice and tea bag: "white block", ticket: "yellow card", the cubes: "green / yellow /
  blue / orange block"), a registry model's catalogue noun (the chips bag in the 1.x bag-of-cookies slot:
  "bag of chips"; the paper cup in the beaker slot: "cup") or its registry category when the registry
  grades it EXACT (the water glass: "water glass"), else the `noun:` curated in `realm10_twins.yaml` (lemon
  half in the half-apple slot; "wine bottle" for the empty Palatial wine bottle, whose EXACT category would
  read "bottle of wine"). Until 2026-11-14 the water glass and wine bottle were "white cup" / "white bottle",
  named for the opaque white the wrappers' glass override rendered; see Glass above.
  `noun_source` records which; the 1.x category was kept as the 1.x category field (provenance only; since removed).
  put_banana_into_box's "box" was a tray (as in 1.x) until 2026-11-11; see
  [The banana twin's box](../REALM10-Twins.md#the-banana-twins-box-2026-11-11).
  The frying pan is the Palatial pan (`frying_pan/aewpzn`).
- The twins have not been run through the perturbation matrix yet. Scripted expert: see below.

## pi0.5 on the twins (2026-11-09, Newton + OVRTX, L40S)

`pi05_droid_jointpos` (openpi server at `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25`, 11.8 GB, same GPU), 16 envs x 16
repeats, horizon 8 (the checkpoint's chunk), 500 steps, render on demand, `--perf profile`, default room per
twin. Launch with `scripts/clara/interactive/sbatch_eval_twins_pi05.sh` from a frozen worktree. **The rows come
from different commits**: each task was last run after the fix that concerned it, not as one table on one tree.
Artifacts: `tmp/twin_pi05/logs/twin_pi05_<run>/pi05_droid_jointpos/<task>/` in the main checkout.

| Task | Success (CI95) | Progress | Run / tree | Job |
|---|---|---|---|---|
| put_green_block_into_bowl | 14/16 (0.64-0.96) | 0.95 | gripfix / `6470abc` | 274738 |
| pick_spoon | 8/16 (0.28-0.72) | 0.77 | blankfix / `381e0ce` | 275150 |
| pick_water_bottle | 9/16 (0.33-0.77) | 0.79 | bottlefix2 / `65ae4ae` | 274827 |
| put_banana_into_box | 16/16 (0.80-1.00) | 1.00 | bananafix / `6ddb58b` | 274787 |
| rotate_marker | 5/16 (0.14-0.56) | 0.75 | gripfix / `6470abc` | 274745 |
| rotate_mug | 16/16 (0.80-1.00) | 1.00 | gripfix / `6470abc` | 274745 |
| stack_cubes | 15/16 (0.71-0.99) | 0.99 | gripfix / `6470abc` | 274745 |
| push_switch | 16/16 (0.80-1.00) | 1.00 | gripfix / `6470abc` | 274745 |

The gripfix rows predate the spawn-time collider rules (`9e8f27a`). These rotate rows were scored with
the 1.x rule, |z component of the rotation vector| > 1.1 rad (an earlier note here that 1.x accepted any
axis was wrong); it misses a heading change when the object also rolls or tilts. ROTATED now measures the
table-plane heading of a flat-lying body axis (`predicates.heading_delta`), so rotate_marker may score
higher on the next run.
REACH is credited late on Newton until the finger-position fix lands (success is unaffected). Not re-run on one tree on purpose: the scenes are still changing.

**Throughput** (job 274551, 16 envs): about 44 env-steps/s while every env is active, about 2.8 s per 8-step
chunk wave = serial inference ~1.7 s (16 x ~105 ms) + render ~0.4 s + physics and control ~0.2 s. Over the
seven-task job 274745, inference took about 40 % of the wall time and scene build plus reset about 30 %
(build 25-59 s and reset ~20 s per task).

**Fixes these runs found** (all on `verification-takeover`):

| Commit | Defect | Effect |
|---|---|---|
| `6470abc` | DROID openpi gripper read as opening; pi0.5 writes the DROID position, 1 = closed. The warmup also ended closed | green cube 0/16 -> 14/16 |
| `6b1263c` | The same swap for DreamZero / GR00T / GR00T_N16 (and molmoact the other way) against the 1.x mapping | not re-run (DreamZero); GR00T / molmoact unported |
| `6ddb58b` | `banana/verqwv` collided as one convex hull filling its curve: the open finger "lifted" it | banana 2/16 -> 16/16 |
| `9e8f27a` | Spawn-time collider rules (`realm/sim/colliders.py`): main / target objects whose collider is one convexHull / boundingCube / boundingSphere become convexDecomposition, on both engines; Newton full hulls + CoACD sliver filter now also on DROID | CoACD ~0.45 s per object at load (shared by all envs); banana physics 1.17 -> 1.47 ms per call at 16 envs, an upper bound since the successful episodes also make more contact |
| `b6c7d4d`, `65ae4ae` | The bottle stood on the pan's bbox centre (its bowl wall), then 8 mm into the floor collider (15.8 mm high): thrown out at reset / zero-quaternion crash. The builder now stands `in_container` objects on the container's collider floor, read from its USD | water bottle 1/16 -> 9/16 |
| `381e0ce` | `BlankFrameError` killed pick_spoon on one flat wrist view in one env (no device-memory error). Now fatal only when every view of an env is blank, or one view stays flat for 25 captures | pick_spoon runs; the flat view did not recur in 275150 |

**Scripted expert** (`realm/expert/droid.py`): on `65ae4ae` (job 274850) it solved only pick_spoon; the TCP
probe misread in cluttered twins and stack / rotate / push had no script. Fixes and the three scripts are on
branch `worktree-agent-af443362e661833f5` (in progress, GPU job 275349); results land here once merged.

## Drawer twins (unparked 2026-11-11)

`open_drawer` / `close_drawer` were parked on 2026-11-09 because the second external view rendered the inside
of the cabinet and the wrist view grazed its top. The cause was the cabinet's height, not the cameras, the
near plane or the asset: 1.x set the cabinet's USD root prim at the task position (z 0.5 env; OmniGibson
`set_position_orientation`), which puts the asset's AABB centre 0.341 m higher, at z 0.841 (top 1.116) --
sunk 0.28 m into its 1.x support table. The twin builder instead stood the cabinet on the full-height
(0.75 m) table, AABB centre 1.025 and top 1.30, into the 1.x camera poses: `default` (cam2 of open_drawer)
sits at z 1.31 over the cabinet's footprint, `ep_001042_cam2` (close_drawer) at 1.19, and the wrist camera
at the reset pose 6 cm above the cabinet top.

The builder now keeps a `from_2x` object's 1.x root pose in all three axes (AABB centre = root pose + the
rotated root-to-AABB-centre offset read from the USD, `tooling/twins/build_twins.py::root_to_aabb_centre`)
and `support_from_object.top_under: drawer` cuts the support table to the cabinet's bottom instead of sinking
the cabinet into it: the table is 0.566 m (open_drawer) / 0.616 m (close_drawer) tall and the cabinet stands
on it at its 1.x height. Resulting layout (env frame): cabinet AABB centre (0.340, -0.675, 0.841) /
(0.340, -0.815, 0.891), front facing +y turned 10 deg toward the robot, drawer axis (-0.16, 0.99, 0);
external cameras 0.20-0.22 m (open) and 0.02-0.03 m (close, over the open drawer about 0.05 m) above the
cabinet top, which is the 1.x geometry (1.x evaluated open_drawer single-view, cam1 = `CP3`). The top
drawer's handle bar sits 0.48 m (open) / 0.60 m (close, drawer out) from the base, 0.18 / 0.23 m above the
arm base; numeric IK on `panda_arm.urdf` reaches the whole 0.3 m pull both top-down and from the front
(`tmp/drawer_twins/reach_check.py` in the agent worktree). V-SC distractors stand on the cut table (spawn
bbox z = its top). Desk `REALM_DROID10` drawer cells are untouched (their cabinet pose stays parked by the
maintainer).

`realm.expert.droid` gained the two scripts: `open_drawer` turns the fingers horizontal along the drawer axis
and pinches the handle bar from the front (the pads close on it from above and below: a top-down pinch would
put the rear finger on the drawer's top edge, the slot behind the bar being 1.7 cm), then pulls along the axis
at 4 mm per step until OPEN_JOINT_FULL; `close_drawer` pushes the bar top-down with the closed fingertips.
The bar and the travel direction are read from the cabinet USD (`Cylinder*` meshes of the driven drawer body;
the prismatic joint's axis), so SB-NOUN's middle drawer is found the same way.

Validation (PhysX + Kit shipped colliders first, then Newton): results in the table below once the GPU jobs
land (runbook stream `realm_v2_isaaclab`, 2026-11-11, jobs 279309 PhysX / 279310 Newton).

## The banana twin's box (2026-11-11)

The instruction says "put the banana in the box"; the 1.x target was a tray from the 1.x object dataset and so was its twin
stand-in (`kitchenware_tray_a01`, navy). The target is now `box_cardboard_open_a01`, the open corrugated box of
the SimReady catalogue (the box the 2.x desk task used), spawned as a catalogue package (`kind: simready`) at
0.45 of its size and square to the robot, its low front wall toward the banana:

| | m |
|---|---|
| Outside | 0.286 x 0.230 x 0.136 (front wall 0.064, side walls rising to the 0.136 back wall) |
| Inside | 0.270 x 0.212 floor, 2 mm above the table |
| Banana (bounding box, lying) | 0.150 x 0.107 x 0.029 |
| Orange (in the box, as in 1.x: 5 cm from its centre toward the front wall) | 0.090 across |

The catalogue has no other open box: `box_cardboard_open_a02` / `_a03` are the same box with another print,
every other `box` package is a closed carton (no basin in `top_profiles.yaml`) and `bin_waste_a01` is a lidded
bin. The 1.x spot (0.425, 0.31) is 9 cm from the rim of the round table, so no box that holds a banana stands
there whole; square to the table this one fits the disc, and the planner's authored-layout rule moves it, with
the orange, 14 cm to (0.527, 0.211) (plan note; 3.2 cm from the banana, 3.5 cm from toy_dice2, 0.57 m from the
base). The tray, turned 45 degrees, had no such spot and overhung the rim. Noun: `box`, from the catalogue.
The 1.x category field (since removed) stayed `tray` (provenance). The parked S-* lists still say "tray" / "wooden" in places.

Validation (2026-11-11; support probe with the per-substep ejection count, 8 envs, seeds 1234 / 2234 / 3234,
Default also with 3 mm of jitter on the orange; Default / VB-POSE / V-SC / SB-NOUN / VSB-NOBJ on `19c6f2c`,
whose plans for these kinds are those of `bfb75f2`, SB-VRB on `bfb75f2`):

| Engine | Objects | Ejected | NaN / crash | Off the table | Box moved / tilted | Orange in the box |
|---|---|---|---|---|---|---|
| PhysX + Kit, shipped colliders, rules `auto` (280377; SB-VRB 9 seeds, 280404) | 936 + 432 | 0 | 0 | 0 | 0.1 mm / 0.0 deg | 120 / 120 where it is planned there |
| Newton (280388; SB-VRB 280411) | 936 + 144 | 0 | 0 | 0 | 1.8 mm / 0.0 deg | 120 / 120 |

The debug-policy eval of Default (8 envs x 4) passes `realm check-run` on both engines. V-SC puts the orange
on the table (its own rule). Moved more than 3 cm at hold: on PhysX only V-SC objects placed at the 1 cm
fallback gap (18 of 216, 20 of 216 with the tray); on Newton the lemon rolls from its 1.x spot in most envs
(as with the tray). SB-VRB swaps the box for a bowl: no catalogue bowl holds the orange 5 cm off its centre,
so the orange stands on the table and the bowl beside it
([Tasks and perturbations](../Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10)). Solvable by
geometry: the banana (0.150 x 0.107 m lying, 0.184 m diagonal) lies along the box with 12 x 10.5 cm to spare
and across it with 16 x 6 cm; beside the orange a 0.113 x 0.270 m strip stays free; `INSIDE` needs only its
centre over the middle 0.257 x 0.207 m with its bottom below the 0.916 m box top. The opening is wider than
the open Robotiq (0.085 m stroke, about 0.15 m across the knuckles) in every heading, the front wall is 6.4 cm
and the back wall 13.6 cm above the table, 5 cm above the arm base and 27 cm below the reset fingertip; the far
inner corner is 0.73 m from the base, the centre 0.57 m. The scripted expert still fails this task before the
grasp (it pushes the banana off the round table, as with the tray); no trained-policy run on the box yet.

## Default scenes across embodiments (2026-11-12)

`tmp/gallery/embodiments_default_overview/index.html` contains 48 stills: eight active tasks ×
DROID, G1, G1D, YAM, YAM_bimanual and YAM_crank_bimanual. Each cell is one settled Default
overview, without expert actions. Click for 1280 × 960 resolution. Source `6682bc6`, PhysX + Kit;
plans and source identity accompany the images. Drawers remain excluded.

Render one cell with `scripts/run_apptainer.sh python tooling/gallery/embodiments.py --robot G1D
--task pick_spoon --out /logs --sim_preset physx --viz none` (one line). Rebuild the HTML with
`uv run python tooling/gallery/embodiments.py --out tmp/gallery/embodiments_default_overview --build`.
For gallery submissions, use available H200 capacity rather than wait; if both H200 and L40S
require queueing, prefer L40S. Expert solver work is parked in
[Long-term TODOs](../Long-Term-TODO.md).

## Panorama inventory (2026-11-13)

The ten twin configs select nine unique Poly Haven interiors (eight for the active non-drawer
set; both parked drawers share `photo_studio_london_hall`). The builder downloads CC0 tonemapped
JPGs, makes 4096 × 2048 task copies with configured yaw, and projects them onto room geometry.
These are LDR derivatives of the HDRIs, not full HDR radiance files. The prepared data contains
nine source JPGs in `assets/third_party/polyhaven_ldr`, ten derived `twin__*.jpg` files plus
20 older base/wrist panoramas in `droid_hdri`, and five full `.hdr` files in `polyhaven`.
The public [Poly Haven API](https://api.polyhaven.com/assets?type=hdris) returned 997 HDRIs at
this audit; that upstream count can change. Assets are [CC0](https://polyhaven.com/license).
The downloaded API snapshot is in `tmp/gallery/camera_presets_20261113/polyhaven_inventory.json`.
