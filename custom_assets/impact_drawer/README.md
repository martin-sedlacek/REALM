# impact_drawer -- REALM's articulated cabinet (open_drawer / close_drawer)

`usd/cabinet.usd` is the drawer cabinet REALM has used since 1.x (IMPACT project asset, Blender
export; `usd/drawer_blender_cut.usdc` is the source drawer mesh, `usd/textures/` its textures).
It is NOT a SimReady package: it has no `.metadata/` BOM, no variant sets and no semantics
attributes. Facts below were measured with `realm.assets.usd_inspect` (OpenUSD 26.x) and are what
`realm/config/objects/simready_catalog.yaml` records under `custom.impact_drawer`.

It is used by the `open_drawer` / `close_drawer` REALM10 twins
(`realm/config/tasks/REALM_DROID10_TWIN/`), which are parked: their execution raises
`NotImplementedError` on every preset.

## Stage

| | |
|---|---|
| `upAxis` | **Y** (the only Y-up asset REALM loads; everything SimReady is Z-up) |
| `metersPerUnit` | 1.0 |
| default prim | `/cabinet` -- `Xform` with `PhysicsArticulationRootAPI` (not a rigid body) |
| bodies | `/cabinet/base_link` (rigid body, authored `physics:mass = 0`, i.e. computed) + `/cabinet/drawer_blender_cut_00 .. _04` (5 drawers, rigid bodies) |
| world fixed joint | none authored. Isaac Lab 3.0's `fix_root_link` / `PhysicsManager.fix_articulation_root` raise on a non-rigid root, so `fixed_base: true` spawns through `realm.sim.articulation.fixed_root_spawner`, which authors the world joint on the root link |

## Joints

Five `PhysicsPrismaticJoint`s `drawer_joint_00 .. drawer_joint_04`, each `base_link -> drawer_blender_cut_NN`,
axis **X**, range **0.0 .. 0.3 m**, `PhysicsDriveAPI:linear` with stiffness 0, damping 0, maxForce inf
(the task writes its own gains through its `articulation:` block).

**`drawer_joint_00` is the TOP drawer** (its body spans y = 1.296 .. 1.395 in the asset's Y-up frame,
the highest of the five; `_04` is the bottom one at y = 0.890 .. 0.988). The open/close tasks drive
`drawer_joint_00`; the task's `articulation.init_openness` (`ObjectSpec.init_joint_openness`) is the
fraction of the 0.3 m range the drawer starts at.

| joint | body | y-span (asset frame, Y up) |
|---|---|---|
| drawer_joint_00 | drawer_blender_cut_00 | 1.296 .. 1.395 (top) |
| drawer_joint_01 | drawer_blender_cut_01 | 1.193 .. 1.291 |
| drawer_joint_02 | drawer_blender_cut_02 | 1.089 .. 1.187 |
| drawer_joint_03 | drawer_blender_cut_03 | 0.989 .. 1.087 |
| drawer_joint_04 | drawer_blender_cut_04 | 0.890 .. 0.988 (bottom) |

## Extent

World-aligned AABB of `/cabinet` in its own (Y-up) frame, drawers closed, over the default+render
purposes: **extent [0.4347, 0.5508, 0.6195] m**, AABB centre **[0.0199, 1.1508, -0.0088]**.
So the asset is NOT origin-centred: the cabinet floats ~0.88 m above its origin along +Y (its "up").
In the Z-up scene the extent becomes x 0.435 (drawer travel axis), y 0.620, z 0.551, matching the
1.x `bounding_box: [0.40, 0.61, 0.54]` (the 1.x value was a rounded eyeball, the measured one is
authoritative; `ObjectSpec.native_extent` takes the measured Z-up extent).

The planner carries exactly these as `ObjectSpec.native_extent = [0.4347, 0.5508, 0.6195]` and
`ObjectSpec.native_origin_offset = [0.0199, 1.1508, -0.0088]` (asset frame, Y up, measured with pxr on the
opened file, i.e. INCLUDING the default prim's own authored `xformOp:transform` translate (0, 0.8098, 0)).
Isaac Lab's spawner replaces that root transform with the spawn pose, so the scene builder subtracts it
(`realm/sim/objects.py::effective_origin_offset`) before using the offset; keep measuring on the
opened file.
The asset is used AS IS -- it is not re-authored to Z-up.

## Z-up correction

The pure Y-up -> Z-up correction is `[0.7071068, 0, 0, 0.7071068]` (xyzw; catalogue `up_axis_fix`,
informational only). The 1.x REALM_DROID10 drawer config placed the cabinet at
`[0.704416, 0.0616284, 0.0616284, 0.704416]` (catalogue `legacy_orientation_1x`): that correction
composed with a small +10 deg yaw so the drawer front faces the robot. In 2.x each drawer task YAML
authors the full orientation (Y->Z correction and the scene's yaw) in its object `orientation`
(e.g. `REALM_DROID10_TWIN/open_drawer`: `[0.061628, -0.704416, -0.704416, 0.061628]`); VB-POSE's
drawer yaw rules operate on that yaw.

## Position convention

`ObjectSpec.position` is the AABB centre in the env frame. With the correction applied the
catalogue's `origin_offset` (AABB centre in the asset frame, Y up) must be rotated into Z-up too:
`[0.0199, 1.1508, -0.0088]` (Y up) -> `[0.0199, 0.0088, 1.1508]` (Z up). The scene builder does this
through `ObjectSpec.native_origin_offset` after rotating by the orientation.
