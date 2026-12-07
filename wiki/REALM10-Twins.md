# REALM10 SimReady twins

`REALM_DROID10_TWIN` rebuilds the ten REALM 1.x (OmniGibson) DROID scenes on the 2.x stack from
redistributable assets: the same objects at their 1.x poses, the furniture that stood around the robot, and a
photographed interior (Poly Haven, CC0) projected on a generic room around it. It is the only DROID suite.
The default engine is PhysX + Kit RTX, where each registry stand-in spawns as the SimReady package it wraps
with its shipped collider, mass and material (`realm/assets/shipped.py`); on Newton + OVRTX
(`--sim_preset newton`) the stand-ins spawn as registered. The eight runnable twins passed the seed-0 Newton
matrix on 2026-11-15 ([Status](Status.md)).

`open_drawer` and `close_drawer` run on DROID (R1.7, `realm/config/robot_tasks.yaml`); for every other robot
selecting IDs 8 / 9 or their config paths raises `NotImplementedError`, and direct environment construction and
scene reuse are guarded too, on both engines.

```sh
python -u examples/02_evaluate.py --task_cfg_path REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml \
    --model_type debug --model_name debug --port 0 --viz none --log_dir /logs --num_envs 1
```

Without `--background` a twin runs in its own room (`hdri:twin__<task>`); `--background studio` or a
V-BG room replaces it. The arm floats at its base height (no column) until a robot table is added.
History (verification rounds, pi0.5 runs, the drawer and banana-box investigations, galleries):
[archive](archive/REALM10-Twins-2026.md).

## What a twin contains

| Part | Source |
|---|---|
| Task objects, roles, sizes, poses | the 1.x task YAML (`REALM/realm/config/tasks/REALM_DROID10/<task>/`), placed with the 1.x rule (spawn-bbox origin, dx mirrored for robot yaw 90-270, dropped onto the support) |
| Object assets | rows of the object list (`realm/config/objects/objects.yaml`, wrappers built by `realm/sim/wrapper_usd.py`): curated SimReady / Palatial / ForgeCAD stand-ins for the 1.x objects (`registry: <row key>`), at their own proportions (uniformly scaled so the longest side matches the 1.x object's, within 0.67-1.5x of real size), in the axes the wrapper rule gives them at the 1.x box or a curated `axes:`; primitives for the 1.x cubes, dice, ticket and tea bag; or a package of the SimReady catalogue spawned as itself at a stated scale (`catalogue:` / `scale:`, the box of put_banana_into_box) |
| Furniture (support table / counter / desk, chairs, carpet, cabinets) | rebuilt parametrically (`tooling/twins/furniture.py`) at the 1.x scene instance's bbox and pose, dressed in SimReady tileable PBR materials; a box part collides as its box, a cylinder part as the convex hull of the 24-sided prism around it; a round top is declared in the stage entry (`top_shape: disc`), a rectangular support turned off the env axes too (`top_rectangle: {extent, yaw_deg}`) |
| Room | a Poly Haven interior per task (`hdri: {name, yaw_deg}` in the spec; tonemapped JPG, turned by `yaw_deg`, written to `droid_hdri/twin__<task>.jpg`), projected on a generic room: floor 1.5 m below the capture point, walls at 4 m, ceiling 2.8 m. Without `hdri` the builder falls back to the 1.x panorama (`base__<task>.png`) on the 1.x floor-plan outline, which looked warped |
| Robot pose, cameras, reset joints | the 1.x location (`scenes.yaml`) and task YAML; same camera extrinsic keys |
| Language | the 2.x task's instruction and cached semantic perturbations (the S-MO prompts name the 1.x knife, bottle and chairs, which the twins now contain) |

No 1.x scene or object mesh is used: the twins read only the categories, positions, sizes and floor plans
recorded in `realm10_inventory.yaml`.

## Files

| File | Role |
|---|---|
| `realm/config/twins/realm10_inventory.yaml` | 1.x objects and furniture within 3 m of each robot, room wall distances and ceiling height, in the env frame (extracted once from the 1.x configs; the extractor is retired, the file is the record) |
| `realm/config/twins/realm10_twins.yaml` | hand-curated: which furniture to rebuild and how, materials, object stand-ins |
| `realm/config/twins/source_2x/<task>.yaml` | the 2.x language, cameras, reset pose and REALM-authored objects (`from_2x`: the switch, the drawer cabinet) the builder copies verbatim |
| `realm/config/twins/semantic_variants.yaml` | the reviewed S-* prompts the builder copies into each task YAML |
| `tooling/twins/build_twins.py` | writes `realm/config/stages/twin_<task>.yaml`, `realm/config/tasks/REALM_DROID10_TWIN/<task>/default.yaml`, `tooling/twins/recipe.yaml` and `$REALM_ASSET_ROOT/twins/<task>/` (furniture USDs, textures, `room_proxy.usda`) |
| `tooling/twins/furniture.py` | parametric tables, chairs, counters, cabinets, carpets |
| `tooling/twins/recipe.yaml` | generated: every piece's builder, full-precision size, options and materials, and each panorama's room |
| `tooling/twins/sources.yaml` | the public sources, pinned by SHA-256: the Poly Haven panoramas and, per tile material, the one SimReady package its textures come from (several packages ship a tile of one name with other pixels) |
| `tooling/twins/prepare.py` | builds the twins' assets from the recipe and the pinned sources into any asset root, and checks each file against `realm/config/twins/derived_assets.json` (the SHA-256 and, for USD, the content hash of the files this commit builds; the run-start guard reads it too) |

Rebuild after editing the spec (needs `pxr`; `uv run --locked --with usd-core==26.11` provides it). The builder writes the
assets through `tooling/twins/prepare.py`, so a user's prepare step builds the same bytes; after a rebuild, record the
new digests from the rebuilt root (`python -m tooling.twins.prepare --record --reference <root>`):

```sh
uv run --locked --with usd-core==26.11 python tooling/twins/build_twins.py [--tasks <task> ...]
uv run --locked --with usd-core==26.11 python tooling/twins/build_twins.py --recipe-only   # recipe.yaml only
```

Users build the twin assets with the prepare step ([Installation](Installation.md#assets)).

## Stage extensions

Twin stages use three optional stage keys (`realm/environments/planner.py`):

- `robot_column: false` leaves out the column box under the arm (the arm stays at `base_height`).
- `room_scenery: true` keeps the stage backdrop (the furniture) visible under room backgrounds.
- `panorama: {background, proxy, centre}` names the panorama the stage was captured with (the run's default
  background when `--background` is not given) and the room proxy it is projected on, spawned per env at the
  capture point.
- The 1.x office location lowered the robot 0.325 m; the twin keeps the robot foot at the origin and puts
  the floor at +0.325 m.

## Scene notes

- Materials: tiles come from the full SimReady Central copy (`/mnt/datasets/simready_central`, 186
  `t_*_tile` materials). Light woods use `t_wood_recycled_a01`, the orange pine chairs `t_wood_oak_a02`, darker
  woods `t_wood_walnutPanelling_a02`.
- Glass: registry wrappers keep the source's glass materials (they are built from the object list since
  2026-11-21; the installed files built before 2026-11-14 frosted them and are no longer read, so the
  spawn-time undo `realm.sim.materials` is removed).
- The 1.x carpets are left out. push_switch has a white wall panel where the 1.x wall stood (`wall_ahead`).
- Lighting: twin panoramas light the scene through their background dome; there is no task-overhead disk.
- Dice, ticket and tea bag are primitives (no SimReady, Palatial or ALLSIDES model exists). Every object's
  instruction noun (`semantic_class`) comes from the spawned asset (`realm/assets/nouns.py`): a primitive's
  colour and shape ("white block", "yellow card", "green / yellow / blue / orange block"), an object-list
  row's catalogue noun ("bag of chips", "cup") or its own `noun`, else the `noun:` curated in
  `realm10_twins.yaml` ("wine bottle"). `noun_source` records which (`catalogue:<package>`, `registry:<row key>`
  or `curated`). The frying pan is the Palatial pan (`palatial_d00329_frying_pan_pot`).
- Panoramas: the ten configs select nine Poly Haven interiors (both drawers share `photo_studio_london_hall`),
  downloaded as CC0 tonemapped JPGs (LDR, not HDR radiance) and turned by `yaw_deg` into
  `droid_hdri/twin__<task>.jpg`.
- The scripted DROID expert is parked, on branch `wip-experts` ([Long-term TODOs](Long-Term-TODO.md)).

## Placement rules

The builder stands every object on the support top at its 1.x xy (`spawn z + rest_above_support`), stacks it
on a larger object whose footprint it lands on, and puts `in_container` objects on the container's collider
floor. On an open container an object stands on the measured surface under its own footprint
(`realm.environments.resting.rest_height`, from `realm/config/objects/top_profiles.yaml`), the planner's rule
([Tasks and perturbations](Tasks-and-Perturbations.md#placement-on-the-support-2026-11-10)).

- Two 1.x objects of one size dropped on one point (the dice of put_banana_into_box, the dice and blue /
  orange cubes of stack_cubes): `separate_duplicates` moves the lower-ranked one (a distractor before an
  immutable, the later one among equals) to its own spot with the planner's sampler
  (`realm.placement.place_within`, seed 0, the spawn bbox clipped to the support top, 5 cm from every other
  footprint); a scored object on another's spot fails the build. Partial overlaps of different objects are
  1.x layout and stay.
- A round table's top is its inscribed disc (`furniture.top_shape`; stage entry `top_shape: disc`); a
  rectangular table turned more than 1 deg off the env axes gets `top_rectangle: {extent, yaw_deg}`
  (`furniture.top_extent`), and the support top is that rectangle. Both serve this rule, the reach rule and
  the planner.
- A `from_2x` object (switch, drawer cabinet) keeps its 1.x root pose in all three axes
  (`build_twins.py::root_to_aabb_centre`), and `support_from_object.top_under` cuts its support table to the
  object's bottom instead of sinking it in.

## Reach

The builder keeps every main / target object within `REACH_MAX_M` = 0.68 m (horizontal, from the robot
base; `tooling/twins/build_twins.py`). A scored object beyond it is moved, with its container and whatever
the container holds, by the smallest offset that brings it in while every moved footprint stays on the
support top and 1 cm clear of the other objects; with no such offset the build fails. Only
pick_water_bottle needed it: the 1.x layout put the bottle 0.79 m out in the pan, at the edge of a top-down
grasp (the scripted expert's low descents went NaN, stable ones reached only the cap). The pan and bottle
now sit (-0.12, +0.08) m from the 1.x spot, bottle 0.676 m out; the other objects keep their 1.x places.

## The banana twin's box
<a id="the-banana-twins-box-2026-11-11"></a>

The target of "put the banana in the box" is `box_cardboard_open_a01`, the catalogue's open corrugated box
(the 1.x target was a tray), spawned as a catalogue package (`catalogue:` / `scale: 0.45` / `yaw_deg` in
`realm10_twins.yaml`), square to the robot with its low front wall toward the banana. Noun `box`.

| | m |
|---|---|
| Outside | 0.286 x 0.230 x 0.136 (front wall 0.064, side walls rising to the 0.136 back wall) |
| Inside | 0.270 x 0.212 floor, 2 mm above the table |
| Banana (bounding box, lying) | 0.150 x 0.107 x 0.029 |
| Orange (in the box, 5 cm from its centre toward the front wall) | 0.090 across |

The 1.x spot is 9 cm from the round table's rim, so the authored-layout rule moves the box, with the orange,
14 cm onto the disc (a plan note). Open: the parked S-* lists still say "tray" / "wooden" in places; no other
open box exists in the catalogue. Validation numbers: [archive](archive/REALM10-Twins-2026.md#the-banana-twins-box-2026-11-11).

## Drawer twins
<a id="drawer-twins-unparked-2026-11-11"></a>

The drawer cabinet stands at its 1.x height on a support table cut to its bottom (above), so the 1.x camera
poses see it as in 1.x. Execution stays parked (`NotImplementedError` on every preset). The layout
investigation: [archive](archive/REALM10-Twins-2026.md#drawer-twins-unparked-2026-11-11).
