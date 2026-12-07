# The cabinet carcass collider (Newton had none; PhysX builds 32 pieces)

Host check asked for in the 2026-11-27 review, three ways, before any GPU time goes to R1.2-R1.4. Read only: no asset file and
nothing under the asset root written. Tool: `tooling/physics/collider_authoring.py` (tests
`tests/test_collider_authoring.py`, with pxr `tests/test_collider_authoring_usd.py`).

```sh
uv run --with usd-core==26.11 python -m tooling.physics.collider_authoring usd custom_assets/impact_drawer/usd/cabinet.usd
REALM_ASSET_ROOT=<host asset root> uv run --with usd-core==26.11 python -m tooling.physics.collider_authoring scan --out tmp/r15/collider_authoring
# (b): newton + warp from the release image's site-packages (unsquashfs, nothing run in a container), Warp CPU device
PYTHONPATH=<image site-packages>:. uv run --no-project --python 3.12 --with usd-core==25.11 --with numpy --with scipy \
    --with trimesh --with pyyaml python -m tooling.physics.collider_authoring newton custom_assets/impact_drawer/usd/cabinet.usd
```

## Verdict (corrected 2026-11-27 by the GPU)

**Retraction.** This page first said, "from source", that PhysX builds no carcass shape either. That was wrong. The
PhysX delivery census on the H200 (main `70c2a81`, open_drawer Default, seed 1234;
`tmp/code-quality/r15/laneA/h200probe/r1_2_physx/dumps/`) reads **32 engine shapes on
`/World/envs/env_0/drawer/base_link`**: the first paired with `Geometry_01/Object_Geometry_02` (collider
`convexDecomposition`, 10995 vertices), then `base_link#shape1..31`. omni.physx applies the Xform's CollisionAPI /
MeshCollisionAPI to the mesh under it; OpenUSD's generic parser, which Newton builds from, does not. The binary-strings
argument in (c) below showed that omni.physx uses the parser, not that it uses only the parser's shape list.

So: **on Newton the carcass has no collider (measured on the host) and the arm passes through the cabinet body; on
PhysX it has 32 convex pieces.** The rule below is a Newton-parity fix. The five drawers keep seven box colliders on
both engines, the handle bar included (as its guide box). Every other USD the ten twins load is free of the pattern.

## (a) Authoring, pxr

| part | prim | type | collision API | approximation | collisionEnabled | purpose | gprims under (with API) |
|---|---|---|---|---|---|---|---|
| carcass | `/cabinet/base_link` | Xform (rigid body, MassAPI mass 0) | CollisionAPI, MeshCollisionAPI | convexDecomposition | true (fallback) | default | 1 (0): `Geometry_01/Object_Geometry_02`, Mesh, 10995 points, no API |
| drawer shell (x5) | `drawer_blender_cut_0N/.../Mesh` | Mesh | CollisionAPI, MeshCollisionAPI | convexHull | **false** | default | 12836 points, visual |
| handle bar + 2 posts (x5) | `.../Cylinder`, `Cylinder_01`, `Cylinder_02` | Mesh | CollisionAPI, MeshCollisionAPI (MassAPI 0) | convexHull | **false** | render | 66 points each, visual |
| drawer front plate (x5) | `.../Cube` | Mesh | CollisionAPI, MeshCollisionAPI | convexHull | true | guide | 8 points, 0.39 x 0.005 x 0.09 m |
| handle bar collider (x5) | `.../collider_guide` | Mesh | CollisionAPI, MeshCollisionAPI | convexHull | true | guide | 8 points, 0.15 x 0.02 x 0.02 m (encloses the 0.15 x 0.015 x 0.015 m bar) |
| handle posts (x5) | `.../collider_guide_01`, `_02` | Mesh | CollisionAPI, MeshCollisionAPI | convexHull | true | guide | 8 points, 0.01 x 0.02 x 0.02 m |
| drawer sides, bottom (x5) | `.../Cube_06`, `Cube_08`, `Cube_07` | Mesh | CollisionAPI, MeshCollisionAPI | convexHull | true | default | 8 points |

The drawers author no mass (`MassAPI` absent on the five bodies) and no drive gains (`drive:linear` only
`maxForce inf`); `physxJoint:maxJointVelocity 0.1`, `jointFriction 1.0`, `armature 0.1`, limits 0-0.3 m.

OpenUSD's physics parser on this file (usd-core 25.11, the version Kit's omni.physx links, and 26.11): warning
`CollisionAPI applied to an unknown UsdGeomGPrim type, prim /cabinet/base_link`; shapes per body: base_link **0**,
each drawer 11 (7 enabled).

**Scan of the ten twins** (every object of every plan, all ready settings, seeds 1234 and 2026; the declared file, for
a registry stand-in its source, its cached wrapper and the SimReady package PhysX spawns): 88 files, all opened, **1**
with a collision API on a non-gprim whose gprims carry none: the cabinet. The eight released twins and push_switch
have none.

## (b) Newton, Warp CPU device

Newton 1.9.0.dev0 and warp 1.17.0 taken from the release image (`realm.sif`, `a57b989`), `ModelBuilder.add_usd` with
Isaac Lab's schema resolvers (isaaclab_newton `physics/newton_builder.py:95`), finalised on `cpu`:

| body | shapes | colliding |
|---|---|---|
| `base_link` (carcass) | 1 (the visual mesh) | **0** |
| `drawer_blender_cut_00` .. `_04` | 11 each | 7 each: Cube, collider_guide, collider_guide_01, collider_guide_02, Cube_06, Cube_07, Cube_08 (CONVEX_MESH, 8 vertices) |

Why this is the spawn's answer and not the full REALM builder: `realm/sim/scene_builder.py` needs Isaac Lab, torch and
the cloner (container only); the host build references the cabinet under an env prim of a Z-up stage as the spawner
does. REALM's articulated spawn (`realm/sim/objects.py` `usd_spawner`: fixed root joint, the declared material on
every collider, the spawn normaliser, the Newton joint-limit solref) authors no collider, so the shape list is the
same.

## (c) PhysX, from source (superseded: see the retraction above)

- omni.physx 110.4.4 in the release image loads USD physics through OpenUSD's parser: `libomni.physx.plugin.so`
  carries `UsdPhysics:loadFromRange` and `UsdPhysics:reportObjectDesc:shape` (a `LoadUsdPhysicsListener`) and links
  pxr 25.11 (`pxrInternal_v0_25_11`). From the binary's strings, not from a run.
- OpenUSD v25.11 `pxr/usd/usdPhysics/parseUtils.cpp`: `_GetCollisionType` (lines 101-194) gives a shape type only to a
  `UsdGeomGprim` (line 150: Mesh, Cube, Sphere, Capsule, Cylinder, Cone, Plane, Points) or to a registered custom-shape
  API; anything else stays `Undefined` (line 104), and `Undefined` emits the warning above and builds no shape
  (lines 3034-3040). That is the generic parser's rule (and Newton's). **Wrong for PhysX**: omni.physx handles the
  prim itself and builds the mesh under it (GPU census above).
- REALM's wrapper / collider ladder does not touch this asset: articulated objects take `normalizer_spawner`, not
  `collider_rules_spawner` (`realm/sim/objects.py:138-147`), so nothing re-authors colliders on the carcass meshes and
  the authored placement decides.

## The rule, and the bays it leaves open (host)

The rule approved on review (2026-11-27) is on `r15-r17-prep`: `realm.sim.mass.resolve_collision_api_prims`, run at build
time on the spawned prim (never the asset) by both spawn paths, `finish_spawn` (rigid, before the collider ladder)
and `normalizer_spawner` (articulated). Its result is the same on both engines: the gprims under a non-gprim
carrying `CollisionAPI` (in its rigid body, none with an API of their own) collide, with the holder's approximation
and REALM's declared material.

- **Newton** (its importer builds nothing for the holder): the collision moves to the gprims (CollisionAPI +
  MeshCollisionAPI with the holder's approximation and `collisionEnabled`; the holder's APIs removed), and REALM's
  CoACD route decomposes them (installed for articulated spawns too).
- **PhysX** (omni.physx already builds the gprims from the authored holder): **the stage is left as authored.** The
  first version moved the API on PhysX too; R1.2-after (3febbc3, `laneA/r1_2a/physx`) read 16 carcass shapes
  instead of 32: omni.physx decomposes the mesh differently when the API sits on it. Since then the rule authors
  nothing on PhysX, so the shapes are as before (the PhysX no-op gate; VERIFY with the next R1.2-after).
- **Material**, both engines: `realm.sim.materials.bind_material` also binds the declared material on the gprims under
  such a holder (PhysX reads the mesh's own binding): the carcass steps with wood's 0.4 (`max`) instead of the
  asset's 0.5. R1.2-after at 3febbc3 already read 0.4 / `max` on all 16 shapes.
- **Mass**: on PhysX the carcass has no collider prim for the mass rule to weigh (the gprim carries no API), so its
  mass stays PhysX's (13.7 kg; fixed base, no effect); at 3febbc3 the rule weighed it at 4.63 kg. The drawers read
  0.3216 kg on PhysX at 3febbc3 (was 17.83).

Tests: on Newton the pattern resolves and the parser then reports the shape; on PhysX the stage is byte-identical;
gprims with their own API are left alone; the material reaches the mesh under a holder; the 88-file scan flags only
the cabinet.

```sh
PYTHONPATH=<image site-packages>:. uv run --no-project --python 3.12 --with usd-core==25.11 --with numpy --with scipy \
    --with trimesh --with pyyaml --with coacd --with matplotlib \
    python -m tooling.physics.collider_authoring newton --resolve custom_assets/impact_drawer/usd/cabinet.usd \
    --json tmp/r15/cabinet_newton_resolved.json
uv run --no-project --with numpy --with scipy --with matplotlib --with pyyaml \
    python -m tooling.physics.collider_authoring bays tmp/r15/cabinet_newton_resolved.json --png tmp/r15/carcass_bays_section.png
```

**Newton** (Warp CPU, REALM's CoACD route, merged and capped as for every concave body): the carcass mesh becomes **42
convex pieces** on `base_link` (2 components; 0 before the rule). Intersection of those pieces with each drawer's 7
colliders swept over the whole 0.3 m stroke, and with the handle approach volume (the bar collider's span +-5 cm,
+-6 cm above / below it, from the drawer's front face out to 12 cm beyond the bar):

| drawer | stroke overlap (cm^3) | deepest (mm) | piece-collider pairs | approach overlap (cm^3) | deepest (mm) |
|---|---|---|---|---|---|
| `drawer_blender_cut_00` (top, the task's) | 16.2 | 4.7 | 6 | 0.39 | 0.7 |
| `drawer_blender_cut_01` | 0.4 | 1.1 | 1 | 0 | 0 |
| `drawer_blender_cut_02` (middle, SB-NOUN) | 0.05 | 1.0 | 2 | 0 | 0 |
| `drawer_blender_cut_03` | 0 | 0 | 0 | 0 | 0 |
| `drawer_blender_cut_04` | 0 | 0 | 0 | 0 | 0 |

**PhysX** today (32 pieces): PhysX's own cooked hulls are not readable on the host and the census dump records shape
names, materials and offsets but no geometry. Host approximation: V-HACD 4 (`vhacdx`, the decomposition library PhysX
cooks a `convexDecomposition` with) at PhysX's schema defaults (`physxConvexDecompositionCollision`: 32 hulls, 64
vertices, 500000 voxels, 10 % error, no shrink-wrap; omni.usd.schema.physx 110.4.4 `generatedSchema.usda`; the cabinet
authors none) gives 32 pieces, matching the census count:

```sh
uv run --no-project --python 3.12 --with vhacdx --with numpy --with scipy --with matplotlib --with pyyaml --with usd-core==25.11 \
    python -m tooling.physics.collider_authoring bays tmp/r15/cabinet_newton_resolved.json \
    --physx-approx custom_assets/impact_drawer/usd/cabinet.usd:/cabinet/base_link/Geometry_01/Object_Geometry_02 \
    --png tmp/r15/carcass_bays_section_physx_approx.png
```

| drawer | stroke overlap (cm^3) | deepest (mm) | piece-collider pairs | approach overlap (cm^3) | deepest (mm) |
|---|---|---|---|---|---|
| `drawer_blender_cut_00` (top, the task's) | 26.9 | 3.5 | 11 | 3.35 | 1.8 |
| `drawer_blender_cut_01` | 5.6 | 2.4 | 6 | 0 | 0 |
| `drawer_blender_cut_02` (middle, SB-NOUN) | 7.9 | 2.4 | 4 | 0 | 0 |
| `drawer_blender_cut_03` | 20.7 | 2.4 | 4 | 0 | 0 |
| `drawer_blender_cut_04` | 5.7 | 2.4 | 4 | 0 | 0 |

To measure PhysX's own pieces the GPU dump has to record, per shape of `base_link`, its convex mesh's hull vertices in
the body frame (the cooked `PxConvexMesh` vertices with the shape's local pose); then
`collider_authoring bays` runs on them unchanged.

Section pictures (generated by the commands above, not committed): `tmp/r15/carcass_bays_section.png` (Newton) and
`tmp/r15/carcass_bays_section_physx_approx.png` (PhysX's settings), through the top and the middle drawer's bar. In
both, the carcass pieces are the thin side walls, the back and the front lips; the bays are open (the PhysX-settings
run also leaves two small slivers in the top bay, under 3.5 mm of overlap).

**Verdict: bays open on both engines** (Newton measured, PhysX by its algorithm and settings on the host). The deepest
overlap with a drawer over its stroke is 4.7 mm on Newton and 3.5 mm with PhysX's settings (the drawers' sides against
the side walls and lips). The approach volume is clear to 0.7 mm (Newton) / 1.8 mm (PhysX settings), at the face plane
on the carcass's front lip. The overlaps are inside the drawer-carcass pair, a parent-child joint
pair that both engines filter (PhysX articulation links joined by a joint do not collide; Newton
`collision_filter_parent=True`, `_src/sim/builder.py:1210`). No Known-Issues row is needed. Owed on the GPU: R1.2 after
the rule reads back the carcass shapes on both presets (PhysX 32 as before, Newton > 0), and R1.3 shows the drawer
travelling its full stroke with zero carcass contact force. The hull-vertex record above would also turn the PhysX
row into a measurement.

## Question draft (approved on review 2026-11-27, implemented above)

Rule, one for both engines, at build time in the shared spawn path (the in-memory stage, never the asset): a prim
carrying `UsdPhysics.CollisionAPI` that is not a gprim and whose gprims carry none has its collision resolved to
those gprims (CollisionAPI + MeshCollisionAPI with the prim's approximation, `convexDecomposition` here, through the
collider ladder's existing decomposition: PhysX cooking, Newton REALM's CoACD cache), within the same rigid body;
the prim's own API is left as authored. Applied to articulated spawns as well as rigid ones.

Effect: the cabinet carcass gains its collider on both engines (drawer plans unchanged; drawer physics changes: the
arm and V-SC distractors meet the carcass). The scan finds the pattern in no other file the ten twins load, so the
eight released twins' and push_switch's declared tables and PhysX results do not move. Open for the maintainer:
whether a decomposition of the 10995-point carcass is acceptable (the drawers are joint children of the carcass, so
the carcass-drawer pair stays filtered on both engines; a decomposition that fills the bays changes only what the
hand meets inside an open bay), and that the R1.2 read-back then counts carcass shapes > 0 on both presets.
