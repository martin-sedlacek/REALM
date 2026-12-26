# Scenes and perturbations

This page covers how a (task, setting) cell is selected, what each of the 17 settings changes, which cells are
refused, the backgrounds, how stages are scored, and the placement and sampling rules behind every plan. The tasks
themselves are in the [task catalogue](Tasks.md).

## Select a cell

`--perturbation` overrides `--perturbation_id`; `--task_cfg_path` (relative to `realm/config/tasks/` or absolute)
overrides `--task_id`. The ordered lists `SUPPORTED_TASKS` and `SUPPORTED_PERTURBATIONS` in `realm/run/eval.py` define
the IDs. One setting applies per cell.

## Settings

IDs 0-15 follow the paper's order; `V-BG` was added as 16.

![The 16 perturbations at step 0, one task each](../images/readme_perturbations.jpg)

| ID | Name | Category | Change |
| ---: | --- | --- | --- |
| 0 | `Default` | - | Unperturbed scene and instruction; no perturbation draws |
| 1 | `V-AUG` | Visual | Rendered views blurred or sharpened (`|\sigma|` in 1.0–2.5 px) and scaled by a log-uniform gain (1.2–1.6x); scene untouched |
| 2 | `V-VIEW` | Visual | The external cameras take the calibrated camera pair of one real DROID episode (episodes in `config/env/camera_extrinsics.yaml` whose two cameras are level to within 21 deg of roll). Under `--multi-view` both views must show the task, so the cell may draw a different episode than its single-view plan (1 of 10 twins at seed 1234) |
| 3 | `V-SC` | Visual | Add 3 distractors, swap every distractor's model across categories (0.12 m cap), place them collision-free on the support; main and target stay fixed |
| 4 | `V-LIGHT` | Visual | One log-uniform scale (0.25-2x) and one colour temperature (3500-12000 K) on every light of the scene, including the background dome and Kit RTX's ambient term |
| 5 | `S-PROP` | Semantic | Refer to objects by visible properties |
| 6 | `S-LANG` | Semantic | Similar verbs, articles removed |
| 7 | `S-MO` | Semantic | Refer to objects by spatial relations in the scene |
| 8 | `S-AFF` | Semantic | Refer to objects by human needs and uses |
| 9 | `S-INT` | Semantic | Refer to objects through world knowledge |
| 10 | `B-HOBJ` | Behavioural | Log-uniform factors on the main object's mass (clipped to 2 kg) and, for an articulated main, joint velocity, effort, stiffness, damping and friction |
| 11 | `SB-NOUN` | Semantic + behavioural | Promote a distractor with an unambiguous noun to be the main object and rewrite the noun |
| 12 | `SB-VRB` | Semantic + behavioural | Change the skill to a compatible one; update the ladder and receiver and rewrite the instruction |
| 13 | `VB-POSE` | Visual + behavioural | Collision-free main-object position and yaw |
| 14 | `VB-MOBJ` | Visual + behavioural | Anisotropic main-object scaling with volume and axis caps |
| 15 | `VSB-NOBJ` | Visual + semantic + behavioural | Replace the main object with one of a category the DROID data does not contain (largest extent <= 0.15 m) and rewrite its noun |
| 16 | `V-BG` | Visual | One of four Isaac Sim rooms; a room that leaves the table dim gets a work light over it |

**Random streams.** One generator is seeded from `--seed`. Every rollout draws from its own stream, derived from
that generator and the task's `task_uuid` (`<suite>/<task>`; `realm/environments/seeding.py`), so the same seed
gives different scenes for different tasks, and rollout *k* is the same whatever the wave size. A drawn layout that
cannot be placed is drawn again from the same stream (`PLACEMENT_TRIES`, noted in the plan) before the cell fails.

**B-HOBJ.** The plan records one draw of six factors (`exp(U(-1, 1))`). After the build, the main object's mass,
inertia, and joint properties are read once as the baseline; every reset writes `mass = min(baseline * mass_scale, 2 kg)`
per link, `inertia = baseline inertia * (mass / baseline mass)`, and joint stiffness, damping, friction, effort, and
velocity limits as `baseline * factor` (`realm/sim/hidden_physics.py`, both backends). The centre of mass, collider,
and surface friction are not changed.

**VB-POSE on the drawers.** The yaw is clipped to REALM 1.x's window; `open_drawer` under VB-POSE requires
reorienting the wrist to match the rotated cabinet.

**Nouns.** The noun SB-NOUN, SB-VRB and VSB-NOBJ write into an instruction describes the rendered asset
(`realm/assets/nouns.py`): a primitive's colour and shape ("white block"), a stand-in's catalogue noun, or a noun
curated against a rendered frame. Two objects whose nouns are equal, or where one is the other's bare kind ("cup"
beside "white cup"), clash; SB-NOUN promotes only distractors without a clash that do not stand in or on the target,
and a clashing VSB-NOBJ replacement or SB-VRB receiver is drawn again once. V-SC can still add a distractor that
shares the main or target noun.

**Single-variant settings, in line with 1.x.** Two DROID cells draw one variant on purpose:
- `SB-NOUN` on `put_banana_into_box` and `stack_cubes` is one layout: each scene has one promotable distractor (the
  orange stands in the box; the two dice share "white block", ambiguous under the noun rule), so the setting always
  promotes the same object. Adding a candidate would need a twin edit or another noun rule; 1.x behaves the same.
- `V-VIEW` on the drawers (`open_drawer`, `close_drawer`) is pinned to one camera pair, `DRAWER_V_VIEW_KEYS`, as
  1.x `v_view.py` did: the drawers' cameras are not drawn from the episode pool. `close_drawer` V-VIEW uses the pinned
  drawer camera pair and is the Default view at every seed, so the cell is declared `not_applicable`, never a pass.
- `SB-NOUN` on the drawers keeps the 1.x draw: the task's own drawer can be drawn (48 of 100
  seeds for `open_drawer`, 46 of 100 for `close_drawer`). A cell whose draw is the task's own drawer reproduces Default
  and is declared `not_applicable`, never a pass.

`V-OBJ`, `VB-ISC`, `VS-PROP`, `SB-ADV` and `SB-SMO` are taxonomy labels without implementations or IDs.

## Refused cells
<a id="droid-gated-cells"></a>

`UNSUPPORTED_BY_PERTURBATION` in `realm/config/shared.py` declares the DROID refusals by task type:

| Setting | Refused DROID tasks | Reason |
| --- | --- | --- |
| `SB-NOUN` | 7 `push_switch` | No distractor to promote |
| `SB-VRB` | 7 `push_switch` | No compatible skill for push (the cell would be Default under another name) |
| `SB-VRB` | 8, 9 (drawers) | No placeable receiver on the cabinet tasks |
| `VB-MOBJ` | 8, 9 | Cabinet resize not supported |
| `VSB-NOBJ` | 7, 8, 9 | No alternative switch or cabinet asset |

## Backgrounds

| `--background` | Effect |
| --- | --- |
| `room:NAME` | An Isaac Sim room: `simple_room`, `warehouse`, `office`, `hospital` (V-BG draws among these) |
| `hdri:NAME` | A Poly Haven map or an installed panorama on a dome light |

`python -m realm.assets.install_hdri hdri.zip` installs the per-task kitchen panoramas as `base__<task>` and `wrist__<task>`
(e.g. `--background hdri:base__stack_cubes`). Under `hdri:` and `room:` the stage floor and desk backdrop are
hidden. An 8-bit panorama is drawn on a 4 m sphere around the table, so the room has parallax; HDR files light the
dome only. A background changes the policy's images: record it and do not compare runs across backgrounds.

## DROID stages

Each twin has its own stage, `realm/config/stages/twin_<task>.yaml`: the 1.x support, the furniture around the
robot, and a photographed room.

| ID | Task | Support (top height) | Main object / target |
| ---: | --- | --- | --- |
| 0 | `put_green_block_into_bowl` | breakfast table (0.797 m) | green cube / bowl |
| 1 | `put_banana_into_box` | coffee table (0.780 m) | banana / open cardboard box |
| 2 | `rotate_marker` | kitchen counter (0.899 m) | marker laid flat |
| 3 | `rotate_mug` | office countertop (0.745 m) | mug |
| 4 | `pick_spoon` | breakfast table (0.799 m) | teaspoon |
| 5 | `pick_water_bottle` | dining table (0.736 m) | water bottle standing in a frying pan |
| 6 | `stack_cubes` | breakfast table (0.756 m) | green cube / yellow cube |
| 7 | `push_switch` | cabinet top (1.200 m) | REALM rocker switch on the wall ahead |
| 8 | `open_drawer` | breakfast table (0.566 m) | REALM cabinet, top drawer closed |
| 9 | `close_drawer` | breakfast table (0.566 m) | the same cabinet, top drawer open |

## Scoring

`realm/config/tasks/task_progressions.yaml` defines one ordered ladder per task type
([catalogue](Tasks.md#stage-ladders)). The first unmet stage stops progression; the score is the fraction of
stages reached. Thresholds live in `realm/config/shared.py` and `realm/environments/ladder.py`.

### One set of predicates for both engines

| Stage | Predicate |
| --- | --- |
| REACH | A finger point within 0.10 m of the object, or touching it (touch only for drawers and lids) |
| TOUCH / GRASP | Every finger touching; GRASP also needs normalised closure >= 0.25 |
| LIFT_* | The lowest point risen and the object moved: LIFT_SLIGHT 1 cm / 5 cm, LIFT_LARGE 3 cm / 10 cm; with the grasp held |
| ROTATED | Table-plane heading change > 1.1 rad, the object not tipped more than 20 deg from its reset attitude and released |
| MOVE_CLOSE | Within 0.125 m of the target centre; for `put`, of the target's box |
| PLACE_INTO / PLACE_ONTO | Released, inside / on top of the target's box; PLACE_ONTO onto a target the plan lays on its side or a measured target (a `containers` row in `top_profiles.yaml`, planned at 1.1x its `open_above_scale` or more) reads its surface in the target's rest frame |
| Joint stages, TOUCH_AND_MOVE_JOINT, TOGGLED_ON | Openness from the asset's declared closed and open positions; switches use a per-asset threshold |
| `OPEN_JOINT_*` / `CLOSE_JOINT_*` (`SMALL` / `LARGE` / `FULL`) | Openness moved from its reset value by more than 0.125 / 0.65 / 0.95 of the range |

## Parallel waves (`--num_envs > 1`)

Most cells run as one wave of N environments. These run one environment per wave instead, with the same plan,
logged when `--num_envs` asked for more (`realm.environments.waves`):

| Cells | Engines | Why |
| --- | --- | --- |
| V-BG and any `--background room:NAME` | both | Every Isaac Sim room carries infinite lights that would light every environment of the wave |
| V-LIGHT | both | The draw scales global lights (the dome, Kit RTX's ambient term, the studio key light) |
| Per-env fixed-base or articulated variants (`push_switch` VB-POSE / VB-MOBJ, drawer SB-NOUN / VB-POSE) | DROID on Newton | A Newton world cannot hold them |

The other structural DROID cells (V-SC, SB-VRB, VB-MOBJ, VSB-NOBJ) run as one wave because every per-env variant of
a movable object is one rigid body at its own prim on both backends (`layout.variant_body_at_prim`). Different tasks
never share a wave.

## Placement on the support

Layout legality is one ordered pipeline without random draws (`realm/environments/layout_rules.py`).

- **Usable top.** The support's footprint inset by 5 cm (`SUPPORT_EDGE_MARGIN`; `realm.common.placement.Top`). A round
  top (`surface.top_shape: disc`) is its inscribed disc; a top turned more than 1 deg off the env axes is its own
  rectangle (`surface.top_rectangle`). A footprint is on the top when all four corners are.
- **Sampling.** Objects a setting places (V-SC distractors, the VB-POSE main, the SB-VRB receiver) are drawn in the
  spawn box clipped to the usable top, bottom on the top. VB-POSE draws the yaw first. An exhausted sampler raises
  `PlacementError` and the planner redraws the layout (`tests/test_placement_sampling.py`).
- **Nearest free spot.** A swapped or rescaled main or target that collides or overhangs moves to the nearest free
  spot at a 1 cm gap, with whatever stands on it, without a draw (`realm.common.placement.nearest_spot`).
- **Resting on another object.** An object rests on the highest surface under its footprint; on an open container
  that is the container's measured floor plus 2 mm (`realm/config/objects/top_profiles.yaml`).
- **Spawn height (the delivered collider).** What rests is the delivered collider, not the extent box:
  a planned box's bottom and top use the measured hull of the colliders both engines spawn
  (`realm/config/objects/rest_poses.yaml`, scaled to the planned size) wherever that differs from the
  rotated extent box by more than 1 mm (`realm/environments/collider_hull.py`). An unmeasured object keeps
  its extent box with a counted warning.

## Object sampling

Object draws use the measured, pinned SimReady catalogue (`realm/config/objects/simready_catalog.yaml`, 227
entries); an asset without measured geometry is never spawned. `simready_semantics.yaml` maps all 2,677 NVIDIA
packages to Wikidata categories, and `simready_droid_split.yaml` maps the 1.x DROID in-domain categories onto them:
1,104 packages in domain, 1,447 out of domain, 126 unresolved and excluded.

- **VSB-NOBJ** draws only out-of-domain packages with known geometry, largest extent <= 0.15 m, excluding the
  original category and ambiguous nouns. Fewer than five candidates fails the cell.
- **V-SC** excludes the main's and receiver's categories and noun kinds.
- **SB-VRB**: `put` samples containers with a measured open basin; `stack` samples plates, trays or cutting boards.
  The receiver may not share the main's category or an ambiguous noun.

Adding a package or correcting an extent changes later draws and needs benchmark review.

## Validate the matrix

```sh
uv run python -m realm validate --out tmp/verification/validate.json
```
