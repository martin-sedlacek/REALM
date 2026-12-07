# Adding tasks and robots

This page shows how to add a shared-engine task (scene YAML, objects, ladder, validation), how DROID tasks are
generated, and where a new robot is registered. Adding a task or an object changes the benchmark: it needs review
before its results are pooled with existing ones, and a statement of which plans change
([Reproducibility](Reproducibility.md#version-boundaries)).

## 1. Describe the scene

Shared tasks are YAML files under `realm/config/tasks/<SUITE>/<name>.yaml`, selected with
`--task SUITE/name`. This is `G1/put_fruit_on_plate.yaml`, trimmed:

```yaml
name: put_fruit_on_plate
suite: G1
task_type: put                        # must have a ladder in config/tasks/task_progressions.yaml
prompt: Pick up the fruit and place it on the plate.
nouns: {object: fruit, target: plate, verb: place}   # what semantic settings rewrite
rubric:
  place_check: 'on'                   # on | inside | seated_strict  (put tasks)
  move_close_to: aabb
  lift_requires_grasp: true
  stage_hold_steps: {PLACE_INTO: 15}  # control steps the final stage must hold
objects:
- name: apple
  role: main                          # exactly one main; at most one target; any distractors
  asset: {source: registry, key: food_produce_apple_b01, category: apple}   # a row of the object list
  bounding_box: [0.052, 0.051, 0.052] # spawn extent, metres
  xy_torso: [0.28, 0.1196]            # position in the robot's torso frame
  orientation_torso_xyzw: [0, 0, -1, 0]
  centre_z_above_table: 0.036
- name: plate
  role: target
  asset: {source: registry, key: palatial_d00623_plate, category: plate}
  ...
prompt_variants:                      # cached language for S-LANG, S-PROP, S-MO, S-AFF, S-INT
  S-LANG: [Put the fruit onto the dish., ...]
```

Positions are torso-frame metres with Z up ([How an episode runs](Simulation-101.md#frames-units-and-conventions)).
Articulated props add `rubric.articulated_joint` and `open_state`; pour tasks add `n_foam_balls`;
multi-object tasks list `placements`. Copy the closest existing task of the same type and keep the
field names: `realm/environments/task_specs.py` normalizes the spec and the planner reads it.

Semantic settings use `prompt_variants` when present and generated templates otherwise. Write the
variants yourself and check every referent against the scene: an instruction that mentions an object
that is not there is a benchmark defect ([Benchmark parity](Benchmark-Parity.md)).

## 2. Register the objects

Objects resolve through the object list `realm/config/objects/objects.yaml` (`REGISTRY_FILE` in
`realm/assets/wrappers.py`): one row per source mesh, keyed by a neutral name from the source. A SimReady
package keeps its folder name (`food_produce_apple_b01`), Palatial meshes are `palatial_<id>_<name>`
(`palatial_d00623_plate`), ForgeCAD meshes `forgecad_<name>`, and REALM's own and procedural props
`realm_<name>` (`realm_ticket`, `realm_small_klt`):

```yaml
food_produce_apple_b01:
  source: https://huggingface.co/datasets/nvidia/simready-assets/tree/main/food_produce_apple_b01
  category: apple                        # labels: category, noun, package, domain, vessel, license, note
  package: food_produce_apple_b01        # the SimReady package the row wraps whole
  domain: in_domain                      # in_domain | out_of_domain | unlisted, read by VSB-NOBJ
  license: CC-BY-4.0
  native_extent: [0.07, 0.06677, 0.06827]   # measured, source axes (never hand-typed)
  colliders: 1                           # measured
  approximation: [convexHull]            # measured
```

A row is data only and carries no size. The inputs are `source` (HF URL or path), `container` (the object
holds things: convex-decomposition default colliders, lids dropped), `joints` (articulation data: `openable` /
`toggle` / `lock` roles, `limits`, `merge`, `start_fraction`), `turn` (an articulated row's fixed orientation,
rows of a rotation matrix), `hollow` (the REALM bottle's box-collider profile) and `procedural` (`size` and a
primitive `parts` list for a REALM prop). The measured fields (`native_extent`, `colliders`, `approximation`,
`articulated`, `centre_offset`) are written in source axes by
`uv run --with usd-core python -m tooling.assets.record_wrappers [KEY ...]`; `tests/test_wrappers.py` fails while
one disagrees with its wrapper.

The task object supplies the rest: an object spawns at its `bounding_box`, and the asset may add `rgb: [r, g, b]`
(render colour) and `mass` (kg). `realm/sim/wrapper_usd.py` builds the wrapper of (row, size, colour) when a scene
first spawns it and caches it under `<REALM_BIMANUAL_ROOT>/tmp/wrappers/<input hash>/<key>/model.usda`; the source
axes are permuted by one rule (`realm.assets.wrappers.axes`: the best match of the native extent to the size), so
one row builds at several sizes. No wrapper file is checked in. Plans and tables name a row by its logical path
`assets/objects/<key>/model.usda`. Shared rules replace per-object edits: the runtime collider ladder picks
colliders; a source that welds a body to the world loses its wall parts (children named wall / skirting /
edge_trim / feet / foot_pads) and the weld; a container whose source welds two bodies loses the higher one (its
lid); a recolour recolours the material of the largest render mesh. `BIMAN_ASSET_SWAP=old_key=new_key` swaps rows.

To add an object, write the row's inputs and labels, fetch the source
(`python -m realm.assets.registry_fetch --only KEY`), then record the measured fields with `record_wrappers KEY`.
The list is loaded by `realm/assets/registry.py`; an object it does not cover spawns as a stand-in primitive
chosen by category (`realm/config/objects/stand_in_shapes.yaml`: containers an open box, flat and round objects a
cylinder, anything else a cube) and is reported as a placeholder. Whether a put target counts as "inside" or "on"
is the task's `rubric.place_check`.

Pools draw a row at its native extent shrunk uniformly to `POOL_MAX_DIM` (0.12 m, V-SC) or `GRASPABLE_MAX_DIM`
(0.15 m, VSB-NOBJ). On the shared engine `VSB-NOBJ` swaps the main object for a rigid row whose `domain` is
`out_of_domain` (DROID tasks draw out-of-domain catalogue packages), so a new such row joins every shared task's
pool and changes those plans.

## 3. Give it a ladder

`task_type` selects the stage ladder from `realm/config/tasks/task_progressions.yaml` and
the checks of the one ladder both engines score with (`realm/environments/ladder.py::STAGE_CHECKS`), which call the
predicates in `realm/environments/predicates.py`. Reuse an existing type whenever the success condition is the
same; the [catalogue](Tasks.md#stage-ladders) lists them. A new type needs a ladder entry, one check per new stage
in `ladder.py` with the inputs it reads in `STAGE_INPUTS` (a generic geometric test goes into `predicates.py`) and
host tests with a positive and a negative example.

A task scored by another benchmark's own success test declares it as `rubric.success`
(`realm/environments/ladder.py::TaskSuccess`): `all` lists one entry per object, and the task succeeds at the first
control step at which every entry holds at once (no release, no hold), which completes the whole ladder. The
ladder's earlier stages still give `task_progression`; `placed_fraction` becomes the fraction of entries that hold.
An entry tests the object's `point` (its own frame) and orientation:

```yaml
rubric:
  success:
    source: abc_sim task_eval put_bottles_in_bin   # provenance
    all:
    - object: bottle_0_bottle_12
      point: [0.0, 0.0, 0.000143]                 # in the object's frame (REALM's root frame), m
      inside:                                     # a region of the target, in its frame (moved by `frame`)
        target: bin_container
        frame: {position: [0, 0, 0], orientation_xyzw: [0, 0, 0, 1]}   # optional
        frustum: {axis: 1, bottom: -0.111, top: 0.156, radius: [0.091, 0.116], above_top: 0.095}
        # or box: [[lo], [hi]], or cylinder: {axis: [x, y, z], radius: r, z: [lo, hi]} (vertical, z above the target)
      tilt: {axis: [0, 0, 1], min: 0.95}          # world-up component of the body axis: min, or abs_max
      rise: 0.03                                  # at most this above the point's height at reset
      target_contact: true                        # its own contact sensor touches the target
      no_finger_contact: true                     # no finger link touches it
```

`target_contact` gives the object its own contact sensor on the target (the main object reads `contact_main`).
Write the geometry from the other benchmark's model at build time, as `scripts/build_abc_scene.py` does.

The planner's capability checks (`realm/environments/capabilities.py`) decide which settings a
task refuses and why; a refusal is a printed reason, not a failure.

## 4. Validate on the host

```sh
uv run python -m realm validate --matrix --out tmp/verification/matrix.json
uv run make check
uv run python tooling/docs/task_catalogue.py      # refresh the catalogue page
```

The matrix compiles every task, setting and profile with its rubric and reports `ready`, `refused`
or `error`; an error is a bug in the spec. Then, on a GPU node, hold the scene:

```sh
python -u examples/02_evaluate.py --viz none --robot G1D --task SUITE/name \
  --model_type debug --model_name debug --port 0 --experiment_name hold --repeats 1 --max_steps 60
```

Watch the video: objects must rest where the YAML put them and nothing may fall during warm-up. The ladder's
host tests (above) show that it reaches its last stage on a solved scene and stops early on a failed one.
Record the evidence as described in the [verification protocol](Verification-Protocol.md#4-review-scoring-visuals-and-trained-policies).

## DROID tasks

DROID tasks are the REALM10 twins: schema-2 YAMLs under `realm/config/tasks/REALM_DROID10_TWIN/<task>/default.yaml`
generated by `tooling/twins/build_twins.py` from `realm/config/twins/realm10_twins.yaml` and
`realm/config/twins/source_2x/<task>.yaml` (language, cameras, reset pose; see [REALM10 twins](REALM10-Twins.md)).
Edit those and rebuild rather than the generated file. An example (hand-written; the twins give
explicit `position`s; every field is in [the schema](#task-and-stage-yaml-schema) below):

```yaml
schema: 2
task_type: put                        # put | pick | rotate | push | stack | open_drawer | close_drawer
instruction: put the green block in the bowl
instruction_obj_to_replace: green block
instruction_target_to_replace: bowl
instruction_verb_to_replace: put
stage: twin_put_green_block_into_bowl # realm/config/stages/<stage>.yaml (required)
camera_extrinsics: {cam1: ep_000697_cam2, cam2: ep_000697_cam1}
objects:
- {name: cube, role: main, kind: primitive, primitive: {shape: cube, rgba: [0, 1, 0, 1], label: green block},
   bounding_box: [0.05, 0.05, 0.05], relative_bbox_position: [0.2, 0.3, 0.0]}
- {name: bowl, role: target, kind: simready, asset: kitchenware_bowl_b01, relative_bbox_position: [0.4, 0.3, 0.0]}
cached_semantic_perturbations: {S-LANG: [...], S-AFF: [...], S-INT: [...], S-PROP: [...], S-MO: [...]}
```

`relative_bbox_position` is metres from the stage's spawn-box origin with `dz = 0` resting on the
surface; `kind: simready` objects take their extent, mass and label from the pinned catalogue,
`kind: usd` from `custom_assets/`, `kind: primitive` from the YAML. Append the task to
`SUPPORTED_TASKS` in `realm/eval.py` (its index is the `--task_id`; never reorder), check the
stage/ladder predicates in `realm/config/tasks/task_progressions.yaml` (a new DROID task type also goes into
`DROID_TASK_TYPES` in `realm/environments/scoring.py`), and add it to
`UNSUPPORTED_BY_PERTURBATION` in `realm/config/shared.py` when a setting cannot apply.
Twin objects come from the bimanual object registry, perturbation draws from the pinned SimReady catalogue;
adding a package changes later random draws and needs benchmark review. The shipped scenes and their
acceptance checks are in [REALM10 completion](REALM10-Completion.md).

### Task and stage YAML schema

Task YAML schema 2, `realm/config/tasks/REALM_DROID10_TWIN/<task>/default.yaml`:

```yaml
schema: 2
task_type: put | pick | rotate | push | stack | open_drawer | close_drawer
instruction: "put the green block in the bowl"
instruction_obj_to_replace: "green block"      # substring of `instruction` (SB-NOUN, VSB-NOBJ, SB-VRB)
instruction_target_to_replace: "bowl"          # "" when the task has no target
instruction_verb_to_replace: "put"
stage: twin_pick_spoon                         # realm/config/stages/<stage>.yaml (required)
spawn_bbox: {x_min, x_max, y_min, y_max, z}    # OPTIONAL override of the stage's spawn bbox
camera_extrinsics: {cam1: <key>, cam2: <key>}  # keys of realm/config/env/camera_extrinsics.yaml
reset_joint_pos: [7 floats]                    # optional; DEFAULT_RESET_JOINTPOS otherwise
objects:                                       # exactly one role main, at most one target
  - name: <unique>
    role: main | target | distractor | immutable
    kind: simready | usd | primitive
    asset: <simready package>                  # kind simready; extent/offset/label/mass from the catalogue
    usd_path: "${REALM_REPO}/custom_assets/..."# kind usd
    primitive: {shape: cube|cylinder|sphere, rgba: [4], label: "<noun>"}   # kind primitive
    relative_bbox_position: [dx, dy, dz]       # metres from the spawn bbox origin (x_min, y_min, z);
                                               # dz is measured to the object's AABB BOTTOM, i.e. 0 = resting
    position: [x, y, z]                        # alternative: explicit env-frame AABB centre
    orientation: [x, y, z, w]                  # optional, identity by default
    bounding_box: [3]                          # optional desired extent (asset frame); primitives need it
    native_extent: [3]                         # kind usd only: the authored extent (bounding_box is
                                               # assumed when omitted, so author usd assets at that size)
    fixed_base: false
    articulation:                              # articulated objects only
      joint: drawer_joint_00
      init_openness: 0.0                       # fraction of [lower, upper] the joint starts at
      lower: 0.0 / null                        # null -> read from the asset at build time
      upper: 0.3 / null
      stiffness: 0.0  damping: 1000.0  max_effort: 1.0e8      # optional drive overrides
      joints_by_location: {top: drawer_joint_00, middle: drawer_joint_01}   # SB-NOUN on drawers
cached_semantic_perturbations: {S-LANG: [..], S-AFF: [..], S-INT: [..], S-PROP: [..], S-MO: [..]}
synonyms: {word: [synonym, ...]}               # optional (S-LANG)
```

Stage YAML (realm/config/stages/<stage>.yaml): `surface` (one object entry with an explicit `position`;
`top_shape: disc` when its top is round, so objects are kept on the inscribed disc; `top_rectangle:
{extent: [x, y], yaw_deg}` when its rectangular top is turned off the env axes, so objects are kept on the
table's own rectangle instead of its env-frame bounding box), `backdrop` (object entries, may be empty),
`lights` (LightSpec fields), `robot` ({position, yaw_deg, base_height}) and `spawn_bbox`. All positions
are env-frame AABB centres; the robot's position is the foot of its column.

Position convention: `relative_bbox_position` is the offset from the spawn bbox origin in the canonical env
frame -- the robot at the origin facing +x, so dx grows away from the robot and dy grows to the robot's left.
No mirror for a robot facing -x: the stage frame is canonical.

## Adding a robot

| Engine | Register | Check |
|---|---|---|
| DROID | A settings YAML `realm/config/robots/<NAME>.yaml` (selected with `--robot <NAME>`) naming a definition in `realm/robots/definitions/` (USD, joints, support, finger offsets, cameras) | `tests/test_droid_*.py`; add the name to `DROID_ROBOTS` in `realm/validate.py` so `python -m realm validate` loads it |
| Shared | A profile in `realm/robots/manipulators.py` (`ROBOTS`, from the G1, YAM, Unitree and gripper registries), its calibration under `realm/config/robots/` | Named joints, camera mounts, start state; `python -m realm validate` builds every profile's canonical start state |
| Gripper | `realm/config/robots/grippers/grippers.yaml`, `tooling/assets/build_gripper_usds.py`, `realm/robots/grippers.py` | `tests/test_grippers.py`, `tests/test_gripper_usd.py`; see [Grippers](Grippers.md) |
| Policy adapter | `realm/inference/client.py` (DROID `ADAPTERS`) or `realm/inference/policy.py` (`POLICIES`), units in `realm/policy_conventions.py` | Request and action regression tests, then a live checkpoint |

Use a measured asset with its provenance and map joints by name. Never edit asset files; apply fixes in build-time
code. The module map and the remaining extension points are in [Architecture](Architecture.md#extension-points).
