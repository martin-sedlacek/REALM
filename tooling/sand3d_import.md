# sand3d props for REALM

[sand3d](https://github.com/Sandflow-ai/sand3d) (Sandflow, Apache-2.0, v1.6.3) writes 3D objects as
short Python programs over Blender's `bpy` and exports them to GLB, URDF, OBJ/STL and OpenUSD
(`.usda`, metres, Z up, UsdPreviewSurface colours, one `PhysicsRigidBodyAPI` Xform per moving
part, joints as UsdPhysics). It has no neural generator: "generation" means writing (or having an
LLM write, with `docs/api.md` in its prompt) a program. Its library is five CC-BY-4.0 Hugging Face
datasets of programs, each row with the exported `.usda` and a render:

| Dataset | Objects | Notes |
|---|---:|---|
| `Sandflow/sand3d-objaverse` | 66,887 | everyday objects, arbitrary source scale, 183 GB with USDAs |
| `Sandflow/sand3d-simready` | 2,194 train (+ val) | NVIDIA SimReady props rewritten as programs; 189 match REALM catalogue packages |
| `Sandflow/sand3d-cad` | ~24k | mechanical parts |
| `Sandflow/sand3d-articraft` | ~9k | articulated objects |
| `Sandflow/sand3d-automate` | ~3k | assemblies and their parts |

Rows carry `id`, `program`, `entry`, `usda_path`, `family`, `f_score` (the pipeline's own surface
F-score against the source object), `n_joints` and per-object `attribution` / `source_license`
(CC-BY-4.0 or CC0; keep the attribution). No account or API key is needed.

The exports are *not* simulation-ready: no colliders, mass or physics material, untextured
colours only, and the object frame is wherever the program put it.

## Environment (outside the repo and the container)

```sh
uv venv --python 3.13 /mnt/home_lustre/sedlam56/projects/REALM_v2_shared/sand3d/.venv
uv pip install --python .../sand3d/.venv/bin/python sand3d huggingface_hub pyarrow usd-core scipy coacd
```

`sand3d` pulls `bpy` 5.2 (Python 3.13 only; 3.11 needs bpy 4.5). Importing `bpy` and `coacd` in
one process segfaults, so building and importing are separate scripts.

## Pipeline

1. **Fetch** a row: `hf_hub_download(repo, row["usda_path"], repo_type="dataset")` plus the row's
   program and metadata, into `$REALM_DATA_PATH/realm_assets/sand3d/raw/<id>/` as `source.usda`,
   `program.py`, `row.json`. Downloaded files are data; never commit them.
2. **Or build** a program (a dataset row or a new one, e.g. `tooling/sand3d_programs/*.py`):
   `<venv>/bin/python -I tooling/sand3d_build.py PROGRAM.py OUT_DIR [--row row.json]`.
   Dataset programs rebuild under 1.6.3 to the same geometry as the published USDA.
3. **Import**: `python -I tooling/sand3d_import.py SRC.usda OUT_DIR [--category C] [--density D]`,
   or many at once with `--manifest tooling/sand3d_assets.yaml` (Clara host paths). Needs `pxr`,
   numpy, scipy and `coacd`: the sand3d venv or the container's `/opt/isaaclab-venv/bin/python`.
   Output `OUT_DIR/model.usda` is self-contained:
   - `/obj`: the only rigid body; mass, centre of mass and principal inertia integrated over the
     closed visual meshes (density from `--density`, else from the sand3d material kinds, e.g.
     ceramic 2400, glass 2500, plastic 950, default 600 kg/m^3; `--mass` overrides);
   - `/obj/visual`: the flattened source, recentred so the AABB bottom centre is the origin (Y-up /
     non-metre stages are converted; `--scale` / `--target-max-dim` rescale uniformly, needed for
     Objaverse rows);
   - `/obj/collision`: guide-purpose explicit convex meshes, chosen per part by
     hull-volume / mesh-volume ratio (`--collision auto`, the default; `hull` / `decompose` force one):

     | Ratio | Collider |
     |---|---|
     | < 1.15 | one hull, at most 128 farthest-point-sampled vertices (the inset is reported) |
     | 1.15 - 1.5 | one hull, unless the prop is a receiver |
     | 1.5 - 3, or any concave part of a receiver | CoACD (`--threshold`, default 0.1), each piece resampled to at most 64 vertices |
     | > 3 (non-receiver) | a thin shell (hollow bottle, can lid, wire bail): its hull, i.e. the sealed product |

     Receivers are `--category` values in `RECEIVER_TAG_CATEGORIES` (bowl, box, tray, plate, cup,
     mug, glass, wineglass, jug, basket, bin): their cavity must stay open. Thin shells are not
     decomposed because wall-thin CoACD slabs let the gripper tunnel into a hollow bottle and blow
     up the simulation. Pieces under 1 mm^3 or 0.5 mm thick are dropped so MuJoCo never sees
     degenerate meshes; the 64-vertex resampling exists because large CoACD pieces (up to 1,600
     vertices) rested 8-17 mm deep. Pieces are authored `physics:approximation = none` with
     `newton:contactGap = 0`, as SimReady's Newton variant does: authored `convexHull`
     (`--newton-collider hull`) made every prop rest 36.5 mm *inside* the SimReady desk on Newton.
     PhysX cooks a dynamic `none` mesh as its hull, the same shape;
   - `/obj/PhysicsMaterial`: static 1.0 / dynamic 0.8 / restitution 0 (the bimanual wrappers').

   `OUT_DIR/SOURCE.json` holds provenance (dataset row, attribution, source sha256) and the
   measured extent, mass, per-mesh collision decisions and warnings. The last printed line is a
   DROID task `objects:` entry (`kind: usd`, `usd_path: ${REALM_ASSET_ROOT}/sand3d/<name>/model.usda`,
   `native_extent`, `native_origin_offset`; `--asset-root` / `REALM_ASSET_ROOT_HOST` maps host paths).
4. **Verify on GPU**: `scripts/run_apptainer.sh python -u tooling/sand3d_verify.py --out
   /app/tmp/sand3d_verify --grasp <names> simready:<package>` (props from `--root`, default
   `/data/realm_assets/sand3d`; references from `--reference`, default `food_produce_apple_b01`).
   It spawns every prop on the desk of the `pick_water_bottle` twin stage with the SimReady
   references, checks settling (drift, tilt, residual motion, desk penetration, NaN), saves camera
   images, and lifts `--grasp` props with an `ee_absolute` fingertip servo (pass: rose >= 8 cm).
   It ends with `PASSED` or `FAILED -- N problem(s)` and writes `<out>/results.json`. It runs the
   default preset (PhysX + Kit); add `--sim_preset newton` for Newton + OVRTX.

Single rigid bodies only; articulated rows (`n_joints > 0`) are refused by the importer.

## Evaluation

Last measured 2026-11-08 on Newton MuJoCo-Warp + OVRTX on the pre-twin DROID desk (L40S job
273992); not rerun since `sand3d_verify.py` moved to the twin stage or on PhysX + Kit.

Eleven props under `$REALM_DATA_PATH/realm_assets/sand3d/<name>/`, built by
`tooling/sand3d_assets.yaml`: seven `sand3d-simready` rows (apple, banana, coffee mug, glass
drink bottle, can, Phillips screwdriver, food box), two `sand3d-objaverse` rows (coffee cup with
saucer, steel water bottle) and two generated programs (`tooling/sand3d_programs/`: pill bottle,
serving bowl). Extents of the SimReady rows match REALM's catalogue within 1 mm, but the mug and
screwdriver are yawed 90 degrees relative to the SimReady originals. Results from
`tmp/sand3d_verify_final/`, with SimReady references in the same scenes:

| Prop | Colliders | Mass (kg) | 10 s rest | Scripted lift |
|---|---:|---:|---|---|
| apple_b01 | 2 | 0.151 | still (0.01 mm) | 133 mm (SimReady apple 129 mm) |
| banana_a01 | 3 | 0.130 | still | - |
| bottled_drink_b01 | 1 | 0.123 | still | 197 mm (SimReady bottle 132 mm) |
| can_c01 | 4 | 0.338 | still | 126 mm |
| screwdriver_ph2_a01 | 2 | 0.225 | 0.3 mm creep | - |
| boxed_food_b01 | 1 | 0.250 | 0.08 mm, 0.1 deg | - |
| mug_coffee_a01 | 15 | 0.164 | crept with the 3-receiver scene | 120 mm (lifted by the rim) |
| objaverse_coffee_cup | 18 | 0.226 | crept with the 3-receiver scene | - |
| objaverse_water_bottle | 4 | 0.970 | still | 148 mm |
| gen_pill_bottle | 2 | 0.071 | still | 136 mm |
| gen_serving_bowl | 21 | 0.383 | crept with the 3-receiver scene | - |

Every prop renders in OVRTX with its program colours. There are no textures, so the props look
plainer than SimReady's; metallic "aluminium" renders near-black under the studio light, and a
program without `s3d.material` (the food box) renders plain grey. The settle scene with three
decomposed receivers (54 pieces) overflowed MJWarp's 400-contact DROID buffer, and every prop in
it, the SimReady ones included, crept about 0.2 mm per step. One such receiver per scene stayed
still. In run 4, before the threshold was raised to 0.1, two receivers at CoACD 0.05 (bowl 40 +
mug 28 pieces) drove the scene to NaN. The verifier's `penetration_mm` reads 8-16 mm for every
prop lying on its side, SimReady banana and screwdriver included, while the images show them on
the desk: it is a limitation of the state AABB, not sinking.
