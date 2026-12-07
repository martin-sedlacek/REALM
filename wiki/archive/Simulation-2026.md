# Simulation layer: docstrings and comments (2026)

Moved verbatim out of code comments and docstrings of `realm/sim/` (outside `realm/sim/bimanual/`) on
2026-11-16 (comment diet, rule 7 of [Code-Quality-Plan](../Code-Quality-Plan.md)). The code keeps the constraint
in one line; this page keeps the full text it replaced, with the line it stood at in `ad2ce4d`. Newton-only
modules (`realm/sim/newton_*.py`) are in [Newton-TODO-2026](Newton-TODO-2026.md#comments-and-docstrings-moved-out-of-realmsimnewton_py-2026-11-16).
The live page is [Simulation 101](../Simulation-101.md).

## Colliders (`realm/sim/colliders/`)

### `realm/sim/colliders/author.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The collider rules on the USD stage: read colliders, plan them with the ladder, author the result.

Thin adapters over :mod:`realm.sim.colliders.ladder` (decisions) and :mod:`realm.sim.colliders.geometry`
(measurements): :func:`plan_colliders` reads every enabled mesh collider below a prim and asks
:func:`~realm.sim.colliders.ladder.choose_collider`; :func:`auto_colliders` authors the plan and REALM's mass
rule (:mod:`realm.sim.mass`); :func:`apply_collider_rules` is the one spawn entry point of both scene builders.
Instanced parts are made editable in the in-memory stage first (:func:`_editable`); asset files are never edited.
```

`ColliderPlanRow` (docstring), line 33 at `ad2ce4d`:

```text
One mesh collider in :func:`plan_colliders`: its path, its authored approximation ("none" when unset),
the approximation to author (None: already at its rung), the ladder rule and the metrics it weighed.
```

`local_geometry` (docstring), line 60 at `ad2ce4d`:

```text
Points and triangles of a ``UsdGeom.Mesh`` in its own frame, scaled to metres by its world scale:
the frame both engines fit bounding primitives in.
```

`part_metrics` (docstring), line 74 at `ad2ce4d`:

```text
:func:`mesh_metrics` of a mesh collider in its own frame and metres (:func:`local_geometry`),
memoised by geometry within the process and on disk (:func:`collider_cache_dir`).
```

`plan_colliders` (docstring), line 153 at `ad2ce4d`:

```text
[:class:`ColliderPlanRow`] for every enabled mesh collider below ``prim`` (:func:`choose_collider`). ``movable`` None reads it off each
collider's rigid body; True / False overrides (the audit: how an asset spawns as a prop / as scenery).
``grasped``: the main object, what the gripper pinches (the thin-feature rule on PhysX).
```

`body_depth` (docstring), line 179 at `ad2ce4d`:

```text
How far ``part``'s convex hull lies from the surface of all ``parts`` of its body (m, 99th
percentile; world frame): :func:`concavity_depth` with the body's other parts counted as surface.
```

`precise_manipulated_colliders` (docstring), line 196 at `ad2ce4d`:

```text
Replace single-hull / bounding-shape mesh colliders below ``prim`` that overfill their mesh by
more than ``PRECISE_MIN_DEPTH_M`` with a convex decomposition; their count. Instanced parts are made
editable in this stage first (the asset file is unchanged).
```

`newton_full_hulls` (docstring), line 235 at `ad2ce4d`:

```text
Lift Newton's 64-vertex limit on every ``convexHull`` collider below ``prim`` (capped at ``limit``
when given); their count.

Newton clips a hull with Qhull ``TA`` (vertices added after the initial simplex), a subset hull
that cuts millimetres into the mesh, and round props roll on the clipped facets; PhysX's limited hull
still encloses the mesh. With the limit at the mesh's vertex count Newton uses the full hull.
```

`asset_geometry_hash` (docstring), line 259 at `ad2ce4d`:

```text
Collider-gate identity of composed geometry, transforms, physics properties and rules.

Mass/inertia, material bindings or scale can change compatibility without changing vertices.
Traverse the composed stage (including instance proxies), not just mesh topology.
```

`auto_colliders` (docstring), line 289 at `ad2ce4d`:

```text
Apply :func:`plan_colliders`, the mass rule (:func:`~realm.sim.mass.apply_mass_rule`, with the object's
semantic ``hints``) and :func:`~realm.sim.mass.apply_mass_fixes` below ``prim``; {rule: count} of the colliders
and mass properties it changed (a collider already at its rung, a body already at its mass are not counted).
``notes`` (a list) receives one line per weighed body (authored -> spawned).
```

`_articulated` (docstring), line 320 at `ad2ce4d`:

```text
An active moving joint (revolute / prismatic / spherical) below ``prim``. DROID's one-body spawner
deactivates the joints of a multi-part SimReady prop, which then counts as one rigid object.
```

`apply_collider_rules` (docstring), line 333 at `ad2ce4d`:

```text
REALM's collider default for the object spawned at ``prim``; the one entry point of the DROID
scene builder (``scene_builder.collider_rules_spawner``) and the shared engine
(``bimanual.backend.object_spawn_cfg``). Returns a log line, empty when nothing changed.

``auto`` (default): :func:`auto_colliders` (the :func:`choose_collider` ladder for every mesh
collider, whatever the object's role; impossible authored inertia recomputed), then Newton full
hulls; REALM's mass rule on every movable body (:func:`apply_mass_rule`, ``hints``: the object's
semantic hint, ``realm.assets.mass_rule.object_hint``). Articulated objects (link colliders and masses
tuned with their joints) keep the legacy rules. ``legacy`` (``REALM_COLLIDER_RULES=legacy``): the earlier rules,
the hull upgrade of main / target objects (``precise``) and Newton full hulls. ``static`` True / False
says whether the object is fixed scenery (:func:`is_static_spawn`); None reads each body's schema.
``grasped``: the main object, what the gripper pinches (PhysX thin-feature rule, :func:`choose_collider`).
``mode``: ``auto`` / ``legacy`` / ``off``, default :func:`collider_rules_mode`.
```

### `realm/sim/colliders/geometry.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Mesh geometry the collider ladder and the mass rule measure (pure numpy / scipy, no pxr).

Points ``(N, 3)`` and triangle faces ``(M, 3)`` in metres in, numbers out: how far a coarse collider lies
from the surface it stands for (:func:`concavity_depth`, :func:`surface_gap`), closed-surface checks
(:func:`weld`, :func:`mesh_topology`), solid volume / centroid / inertia (:func:`solid_properties`), the convex
hull (:func:`hull_mesh`), the per-collider quality record the ladder reads (:func:`mesh_metrics`) and a convex
piece's thinnest extent (:func:`piece_thickness`).
```

`concavity_depth` (docstring), line 58 at `ad2ce4d`:

```text
How far a coarse collider's surface lies from the mesh it stands for (m, 99th percentile).

``points`` (N, 3) and triangle ``faces`` (M, 3) in metres. The collider is the convex hull, the
axis-aligned box (``boundingCube``), the bounding sphere (``boundingSphere``) or the tightest
axis-aligned cylinder (``cylinder``, best of the three axes) of the points.
Points sampled on the collider's surface are matched to points sampled on the mesh; a hollow
shell whose hull hugs its outside scores the hull's small overfill, not its empty inside, and a
banana scores the depth of its curve.
```

`surface_gap` (docstring), line 98 at `ad2ce4d`:

```text
How far the surface (``points``, ``faces``) strays from a reference surface (m, ``percentile``).

Explicit collision geometry against what is drawn: a collider ledge that is not in the render
mesh (the pour bottle's 3.4 mm lip that trapped foam balls) scores its height.
```

`mesh_topology` (docstring), line 125 at `ad2ce4d`:

```text
Closed-surface check after welding: ``watertight`` (every edge in exactly two triangles),
``open_edges`` (in one), ``nonmanifold_edges`` (in three or more) and connected ``components``.
```

`solid_properties` (docstring), line 139 at `ad2ce4d`:

```text
(volume, centroid, inertia tensor about the centroid at unit density) of a closed triangle
surface; a consistently inward-wound surface gives the same result.
```

`mesh_metrics` (docstring), line 177 at `ad2ce4d`:

```text
Geometric quality of one mesh collider (metres); :func:`choose_collider` reads it.

``concavity_depth``: how far the convex hull lies from the surface (99th percentile);
``solidity``: mesh / hull volume (closed meshes only); ``thickness``: 2 x volume / area, a shell's
wall thickness and 2/3 of a ball's radius (closed meshes only); ``cylinder_overfill`` /
``box_overfill`` / ``sphere_overfill``: how far the tightest axis-aligned cylinder / box, and both
engines' bounding spheres (about the AABB centre, about the vertex mean), lie from the surface.
```

### `realm/sim/colliders/__init__.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Collider rules applied at spawn, shared by the DROID and bimanual engines.

Asset libraries ship whatever collider their builder chose (SimReady's Newton variant mostly none, so
raw triangle meshes; its PhysX variant an SDF; the bimanual registry one convex hull, which fills
concave shapes). REALM therefore owns the collider: :func:`apply_collider_rules` derives every mesh
collider of every object from the mesh at spawn, on both engines and from both scene builders, with
one ladder (:func:`choose_collider`): bounding sphere / box where it fits within 2 mm, else one convex
hull where the hull lies within 15 mm (Newton 10 mm) of the surface, else convex pieces (Newton: merged
to 32 per component, slivers dropped, cached on disk). On PhysX an authored SDF stands for rungs 2-3
(PhysX's GPU hulls are 64-vertex subsets that sink and roll round props) and static scenery keeps its
authored collider; on Newton scenery takes the ladder too (convex shapes fall through Newton's static
triangle meshes). Articulated objects keep the legacy rules. ``REALM_COLLIDER_RULES=legacy`` restores
the legacy rules everywhere: :func:`precise_manipulated_colliders` decomposes main/target objects whose
hull or bounding shape overfills the mesh by more than a finger could reach into
(:func:`concavity_depth`); on Newton every remaining hull is the full hull (:func:`newton_full_hulls`)
and decomposition slivers are dropped (:func:`newton_decomposition_filter`).

Layout: ``geometry`` (pure mesh measurements), ``ladder`` (pure decisions and the env switches),
``newton_coacd`` (Newton's CoACD wrapper and its disk cache), ``author`` (USD reading / authoring and the
spawn entry point); the mass rule's stage side is :mod:`realm.sim.mass`, re-exported here.
```

### `realm/sim/colliders/ladder.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The collider ladder: which approximation each mesh collider gets (pure decisions, no pxr).

One collider default for every object. REALM ignores the collider approximation an asset authors
(PhysX "sdf", Newton's raw triangle mesh, hulls, bounding boxes) and derives every mesh collider of every
object from the mesh itself with one ladder (:func:`choose_collider`, the ordered table :data:`LADDER`), on both
engines and from both scene builders (``author.apply_collider_rules``). ``tooling/physics/collider_audit.py``
runs the same decision over the catalogue and the bimanual registry offline. ``REALM_COLLIDER_RULES=legacy``
restores the earlier rules (``author.precise_manipulated_colliders``, ``author.newton_full_hulls``).

The switches (:class:`~realm.config.engine.ColliderSettings`) are taken as arguments by :func:`precise_min_depth`,
:func:`collider_rules_mode`, :func:`newton_hull_vertex_limit` and :func:`collider_cache_dir`, read from the environment at
the call when none are given; the decisions take their results as arguments.
```

comment, line 34 at `ad2ce4d`:

```text
#: A coarse collider is decomposed only where it lies further than this from the mesh surface (m, the
#: 99th percentile of :func:`concavity_depth`): about a Robotiq finger's thickness. Bananas and hats
#: exceed it (decomposed); bottles, tape rolls and fruit stay well under it (kept).
```

comment, line 39 at `ad2ce4d`:

```text
#: The same switch on Newton (m): ladder rung 2 (one hull) vs rung 3 (convex pieces), for each collider
#: and for each connected component inside Newton's decomposition (:func:`newton_decomposition_filter`).
#: Tighter than PhysX's: at 15 mm a teaspoon's single hull made a pinch about 2 cm wider than the drawn
#: spoon and grasps slipped; at 7 mm the water bottle splits too (measurements: wiki/Newton-TODO.md).
```

comment, line 54 at `ad2ce4d`:

```text
#: Convex pieces per connected component of a decomposition: PhysX V-HACD's default ``maxConvexHulls``.
#: Each resting piece can hold four contacts; 32 pieces stay well inside DROID's ``nconmax`` of 800.
```

comment, line 58 at `ad2ce4d`:

```text
#: A bounding sphere / box replaces a mesh whose surface it follows this closely everywhere (m, 99th
#: percentile overfill on both engines' versions of the primitive): within a resting object's contact
#: tolerance (robot colliders use a 1 mm contact offset), a ball rolls and a box sits as on the mesh.
```

`precise_min_depth` (docstring), line 68 at `ad2ce4d`:

```text
The hull / decomposition switch of :func:`choose_collider` on ``engine`` (m): PhysX
:data:`PRECISE_MIN_DEPTH_M`; Newton :data:`NEWTON_PRECISE_MIN_DEPTH_M` or ``$REALM_NEWTON_PRECISE_MIN_DEPTH_M``.
```

`needs_precise_collider` (docstring), line 77 at `ad2ce4d`:

```text
True when an object of ``role`` with a mesh collider of ``approximation`` that overfills its mesh
by ``depth`` (m, :func:`concavity_depth`) is upgraded.
```

`collider_rules_mode` (docstring), line 83 at `ad2ce4d`:

```text
``REALM_COLLIDER_RULES``: ``auto`` (default), ``legacy`` (the earlier rules) or ``off`` / ``0``
(no REALM collider rule at all: every asset collides as shipped; the rules are only logged).
```

`ColliderCase` (docstring), line 109 at `ad2ce4d`:

```text
What :func:`choose_collider` decides on for one mesh collider: its authored ``approximation`` ("none"
when unset), its :func:`~realm.sim.colliders.geometry.mesh_metrics`, the engine, whether its body moves and
whether the gripper pinches it (the main object). ``depth`` None: :func:`precise_min_depth` of ``engine``.
```

comment, line 143 at `ad2ce4d`:

```text
#: The ladder as ordered rows (rule, predicate on a :class:`ColliderCase`, approximation or :data:`KEEP`); the
#: first row that applies decides (:func:`choose_collider`). PhysX's exceptions are rows of their own.
```

`choose_collider` (docstring), line 160 at `ad2ce4d`:

```text
(approximation to author or None when it already is that, rule) for one mesh collider: the first
:data:`LADDER` row whose predicate holds. ``depth``: the hull / decomposition switch (m), default
:func:`precise_min_depth` of ``engine``.

The ladder, the same for every object and role, whatever the asset authors:

1. ``sphere`` / ``box``: a bounding sphere or box when it lies within ``PRIMITIVE_TOLERANCE_M`` of
   the surface (``sphere_overfill`` / ``box_overfill``, :func:`mesh_metrics`): exact, cheapest,
   and the shapes every contact pair of both engines handles natively;
2. ``hull``: one convex hull when the hull lies within :func:`precise_min_depth` of the surface
   everywhere (``concavity_depth``; PhysX ``PRECISE_MIN_DEPTH_M``, 15 mm, a Robotiq finger; Newton
   ``NEWTON_PRECISE_MIN_DEPTH_M``, 10 mm);
3. ``decomposition``: convex pieces otherwise (Newton: merged to 32 per component, slivers dropped,
   cached: each connected component that its hull follows within the same depth is its hull, so the DROID
   desk is mostly its boards and legs). Static scenery (no rigid body, or a kinematic / fixed-base
   one: desks, shelves) takes the same ladder (``scenery_decomposition``).

How each engine represents rungs 2-3 differs where measurement says it must:

- Newton gets exactly the ladder. Without an approximation it imports a mesh collider as a raw
  triangle mesh (``GeoType.MESH``), dynamic bodies included, and in bare Newton 1.6.1 + MuJoCo-Warp
  (``tooling/physics/newton_rest_probe.py``) convex hulls and pieces fall through a static triangle-mesh
  slab (the DROID desk top is one) and rest within 0.1 mm on a box or convex slab; raw meshes are flung
  when struck.
- PhysX keeps an authored SDF on those rungs (``physx_sdf``), and keeps static scenery as authored
  (``static_kept``): PhysX's GPU hulls are capped at 64 vertices, a subset hull that cut round props
  by millimetres, so they sat in the desk and rolled off it, and V-HACD's voxel pieces of the desk stood
  centimetres proud of its top. The SDF is PhysX's exact representation of the same mesh -- except under
  a gripper: PhysX samples SDF-vs-convex contacts at the convex shape's vertices, so a ``grasped``
  (main) object thinner than ``THIN_GRASP_FEATURE_M`` (mean thickness 2V/A of a closed mesh:
  a 0.9 mm teaspoon handle, a 3.4 mm mug wall) takes rungs 2-3 on PhysX too (``thin_hull`` /
  ``thin_decomposition``): the Robotiq pads closed through the SDF handle and slid off the SDF mug
  wall, and hold both as convex pieces.
```

`effective_depth` (docstring), line 203 at `ad2ce4d`:

```text
The ``concavity_depth`` the ladder weighs for one part (m). A part whose hull reaches into its own body
(a spray can's cap over the can) is measured against the whole body's surface, what the hull fills there
being solid anyway: when the part's own ``part_depth`` exceeds ``threshold`` and its body has other colliders
(``n_siblings`` > 1, the part included), the smaller of it and ``body_depth`` (a value, or a callable
evaluated only then: it is expensive).
```

`is_static_spawn` (docstring), line 214 at `ad2ce4d`:

```text
A spawn config that makes the object kinematic (fixed-base props, desks): the spawners read it
off the config, since Isaac Lab authors ``kinematicEnabled`` after the spawn function (and not at
all on instanced bodies such as the DROID desk's).
```

### `realm/sim/colliders/mass_properties.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Mass properties on plain arrays (:mod:`realm.sim.mass` reads and authors them on the stage): the physically
impossible authored inertia / centre of mass, a solid's geometric mass properties, what the mass rule weighs of
each collider and how a body's mass is split over its colliders, and a link's mass properties with a point load added.
```

comment, line 13 at `ad2ce4d`:

```text
#: An authored principal moment may exceed m r_max^2 (all mass at the farthest collider point from the
#: centre of mass, the largest moment any body can have) or break I1 + I2 >= I3 by this factor at most.
```

`inertia_problems` (docstring), line 28 at `ad2ce4d`:

```text
What is physically impossible about authored mass properties, given the collider ``points``
in the same frame: ``inertia_bound`` (a moment above m r_max^2), ``inertia_triangle`` (I1 + I2 < I3),
``com_outside`` (the centre of mass outside the collider's hull).
```

`geometric_mass_properties` (docstring), line 54 at `ad2ce4d`:

```text
(centre of mass, principal moments, principal axes as a (w, x, y, z) quaternion) of a solid of
``mass`` with the closed mesh's shape, or its hull's where the mesh is open; about ``com`` when given.
```

`part_mass_geometry` (docstring), line 93 at `ad2ce4d`:

```text
What the mass rule weighs of one collider (m^2, m^3): ``closed_m3`` / ``closed_area_m2`` (a closed
mesh), ``open_area_m2`` (an open one), ``solid_m3`` (the closed mesh where it fills
``mass_rule.SOLID_MIN_FILL`` of its hull, else the hull) and ``hull_m3``.
```

`summarise_body` (docstring), line 110 at `ad2ce4d`:

```text
The facts ``mass_rule.decide_body`` weighs for one body, from its colliders ``parts`` [(group key,
:func:`part_mass_geometry`, points (N, 3) in the asset frame, authored density or None, mass carrier: (id, kg)
of the prim carrying the collider's ``physics:mass``, or None)]:

``groups`` {group key: the summed geometry}; ``hull_m3`` (the hull of all colliders together);
``authored_kg`` (the body's own ``authored_kg``, else the sum over the distinct carriers when every collider
has one); ``authored_density`` (the first collider's, else ``body_density``); ``convex_pieces`` (four or
more colliders, each closed and its own hull: a convex decomposition) and the sorted ``materials`` names.
```

`mass_shares` (docstring), line 148 at `ad2ce4d`:

```text
kg of each collider of one body: ``decision`` (``mass_rule.decide_body``) split over ``parts`` [(group key,
:func:`part_mass_geometry`)] by their share of the estimate (:func:`part_weight`; by hull volume when none
weighs anything).
```

### `realm/sim/colliders/newton_coacd.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Newton's convex decomposition: CoACD pieces capped, slivers dropped, cached on disk.

:func:`newton_decomposition_filter` wraps ``coacd.run_coacd`` once per Newton process (the only effect);
the decisions are :func:`merge_pieces` (the ladder per connected component, then the fewest merges that leave
no piece thinner than :data:`MIN_PIECE_THICKNESS_M`, with CoACD injected as ``run``) and :func:`piece_volume`.
```

comment, line 20 at `ad2ce4d`:

```text
#: Thinnest convex piece a decomposition may keep (m). An object moving 1.5 m/s crosses 3 mm in one
#: 480 Hz Newton substep; thinner pieces of thin-walled props (cups, mugs, caps) took Newton worlds to NaN
#: on impact.
```

`newton_decomposition_filter` (docstring), line 39 at `ad2ce4d`:

```text
Drop the zero-volume pieces Newton's CoACD decomposition makes of open surface shells.

Newton decomposes each connected component of a ``convexDecomposition`` collider separately
(newton builder.py ``approximate_meshes``, ``split_mesh_components``); decal shells are cut into
slivers MuJoCo refuses to compile ("mesh volume is too small"). PhysX's V-HACD voxelizes the whole
mesh and has no such pieces. Pieces below ``NEWTON_MIN_PIECE_VOLUME`` carry no mass or contact
surface and are dropped; installed once per Newton process, before the scene is built.

Newton calls CoACD with ``merge=False``, under which CoACD ignores ``max_convex_hull``: the
piece count is unbounded (100+ pieces for a mug). Unless
``REALM_COLLIDER_RULES=legacy``, the pieces of each connected component are merged down to
``MAX_DECOMPOSITION_PIECES``, the cap PhysX's V-HACD applies by default, and the result is cached
on disk by mesh and settings (:func:`collider_cache_dir`): Newton re-decomposes every scene build.
```

comment, line 74 at `ad2ce4d`:

```text
# A flat component (a decal or label shell) kept as its own hull has no volume either and MuJoCo
# refuses it. Applied after the cache, so cached entries need no rebuild.
```

`merge_pieces` (docstring), line 98 at `ad2ce4d`:

```text
[(vertices, faces)] Newton collides one connected component ``mesh`` (``.vertices``, flat ``.indices``) as.

The ladder per component: one whose hull follows it within ``depth`` (m, :func:`concavity_depth`) is its hull
(boards, legs) and never reaches CoACD. Otherwise ``run(mesh, cap)`` (CoACD
at a piece cap, injected) with the fewest merges first: the cap is halved from ``cap`` until no piece above
``min_volume`` is thinner than ``min_thickness`` (:func:`piece_thickness`) or the cap reaches ``min_pieces``.
```

### `realm/sim/colliders/report.py`

`off_log` (docstring), line 6 at `ad2ce4d`:

```text
The log line of ``REALM_COLLIDER_RULES=off``: what ``auto`` would change. ``collider_rows``: [(new
approximation or None, rule)] (:func:`plan_colliders`); ``mass_decisions``: ``mass_rule.decide_body``
results. Empty when ``auto`` would change nothing.
```

`auto_log` (docstring), line 26 at `ad2ce4d`:

```text
The log line of the ``auto`` rules: {rule: count} (:func:`auto_colliders`), Newton full hulls and the
per-body mass notes; empty when nothing changed.
```

## Scene build, objects, spawning, mass and backgrounds (`realm/sim/`)

### `realm/sim/scene_builder.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
ScenePlan -> Isaac Lab InteractiveScene (container only).

Implements wiki/Architecture.md "Scene building" on Isaac Lab 3.0.0:

1. one ``SimulationContext`` per wave on a fresh in-memory stage (``make_simulation_context``);
2. an ``InteractiveSceneCfg`` subclass generated from the plan: ground plane, dome light, per-env
   lights, the robot ``ArticulationCfg``, its mounting desk, every object prototype, the cameras
   and the contact sensors -- entity order follows the Isaac Lab recommendation (physics assets,
   then sensors, then lights are fine anywhere; interactive_scene_cfg.py docstring);
3. heterogeneity through ``CloneCfg.clone_combinations`` + a fixed ``clone_strategy``
   (:mod:`realm.sim.layout`), never ``replicate_physics=False`` (unsupported on Newton,
   interactive_scene_cfg.py:106). Every prototype is spawned once by Isaac Lab at the first env
   that uses it and replicated by the clone plan (cloner/replicate_session.py:_prepare_cloning,
   clone_plan.py:get_asset_prototype_paths); there is no manual per-env pre-spawn.
4. after ``sim.reset()``: resolve joint / body ids, map asset instances to envs (nearest env
   origin, so the backend's instance order is never assumed), and ``apply_initial_state`` writes
   the plan's poses, joint positions and physics overrides.

Verified-in-source API (3.0.0, SCRATCH/refs/IsaacLab/source) is cited next to each call.
```

comment, line 91 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# scene cfg assembly
# ----------------------------------------------------------------------------------------------
```

`_make_scene_cfg_class` (docstring), line 96 at `ad2ce4d`:

```text
A configclass subclass of InteractiveSceneCfg with one field per entity, in order --
the pattern every Isaac Lab scene uses (tutorials/02_scene/create_scene.py), built at runtime.
```

`slot_cfg` (docstring), line 104 at `ad2ce4d`:

```text
One RigidObject entity holding a Newton slot's variants (``layout.merge_view_variants``):
a ``MultiAssetSpawnerCfg`` with every variant's own spawner, each env picking one.
```

comment, line 113 at `ad2ce4d`:

```text
# wrappers.py:86-98 copies a non-None value onto every variant; False would switch the
# variants' contact reporting off.
```

`realm_scene_class` (docstring), line 120 at `ad2ce4d`:

```text
``InteractiveScene``, or for a Newton wave with slots a subclass whose clone plan lists each
env's composition explicitly: which variant of every slot, which per-env entity is present.

Isaac Lab 3.0.0 plans a multi-variant entity as the product of all its variants
(scene/interactive_scene.py:_collect_asset_cfgs -> cloner/replicate_session.py), which
explodes with a dozen slots; the wave only needs its own compositions.
```

comment, line 160 at `ad2ce4d`:

```text
# ground + dome light (shared, collide with every env: collision_group -1)
# The checker ground plane keeps colliding under every background but is drawn only for the studio
# look: under a room or panorama only the table, the objects and the robot should be visible.
```

`_clone_cfg` (docstring), line 235 at `ad2ce4d`:

```text
The wave's ``CloneCfg``: each env's composition planned explicitly (Newton slots), the env layout of a
heterogeneous wave, or the default.
```

comment, line 246 at `ad2ce4d`:

```text
# cloner_cfg.py:46 clone_strategy(weights, num_clones) -> world-prototype index per env;
# one InclusionSet with single-variant assets is exactly one world prototype
# (replicate_session.py:make_valid_clone_combinations), so this is the env layout.
```

`build_scene_cfg` (docstring), line 256 at `ad2ce4d`:

```text
(scene cfg instance, ContactLayout | None, camera names). Pure cfg assembly, no stage. Entity order:
ground and stage lights, backdrop, robot and its support, objects, slots and per-env lights, cameras,
contact sensors.
```

comment, line 283 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------
```

`build_scene` (docstring), line 305 at `ad2ce4d`:

```text
Build the wave's scene. Returns handles with the simulation reset and data buffers ready;
the caller (RealmEnv.reset) applies the plan's state with :func:`apply_initial_state`. ``full_res``:
the cameras' renderer keeps DLSS's own mode (``--full-res``, :func:`build_renderer_cfg`).
```

`_edit_cloned_stage` (docstring), line 335 at `ad2ce4d`:

```text
(robot adjacent link pairs, robot body paths) after the stage edits made before the physics reset: a room's
own table / ground dropped, the segmentation labels, the robot self-contact sensor's partner patterns.
```

comment, line 351 at `ad2ce4d`:

```text
# Isaac Lab 3.0.0: contact_sensor_cfg.py:79; PhysX contact_sensor.py:395.
# Explicit single-body partner patterns avoid aggregating the whole robot into one column.
# VERIFY-IN-CONTAINER: reported force columns follow these exact patterns.
```

`_reset_physics` (docstring), line 360 at `ad2ce4d`:

```text
The physics reset (assets and sensors initialise) with Newton's tuning around it and the ambient light, then
one scene update.
```

`_object_handles` (docstring), line 390 at `ad2ce4d`:

```text
({entity key: asset} of the viewed entities, per env {object name: ObjectHandle}); each viewed entity's
instance env ids are added to ``instance_env_ids``.
```

comment, line 466 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# initial state
# ----------------------------------------------------------------------------------------------
```

`write_object_poses` (docstring), line 500 at `ad2ce4d`:

```text
Root poses of every dynamic object from its env spec (fixed objects are authored in place);
movable, non-articulated objects are lifted by :func:`spawn_lifts` and fall in the reset settle.
```

`zero_object_velocities` (docstring), line 521 at `ad2ce4d`:

```text
Zero the root velocity of every movable object. Fixed-base articulations are skipped too: their
root is welded to the world (write_object_joints zeroes their joint velocities).
```

`write_object_joints` (docstring), line 530 at `ad2ce4d`:

```text
Articulated objects: the task joint at ``init_pos`` (from ``init_openness`` and the live
limits when the plan left it None), every other joint at 0, zero velocity, targets held.
```

`capture_physics_baseline` (docstring), line 547 at `ad2ce4d`:

```text
{entity key: built mass / joint properties} of every object the plan gives ``ObjectSpec.physics``
(B-HOBJ), read once after the physics build: what the collider ladder's rules left on the body,
before any reset writes to it (:mod:`realm.sim.hidden_physics`).
```

`apply_physics_overrides` (docstring), line 559 at `ad2ce4d`:

```text
``ObjectSpec.physics`` (B-HOBJ), recompute-then-scale (:func:`realm.sim.hidden_physics.apply`, the
one the shared engine calls too): absolute values from the baseline captured at build, so the mass
factor multiplies the mass the collider ladder left (clipped at mass_clip_kg), the inertia follows
the mass, the joint factors scale the articulated object's task joint, and resets do not compound.
```

`authored_body_globs` (docstring), line 610 at `ad2ce4d`:

```text
Glob paths (every env) of the dynamic rigid bodies no runtime view resets: bodies authored in
place, outside the robot and the objects ``apply_initial_state`` writes (the SimReady desk, the
studio back wall).
```

`snapshot_built_state` (docstring), line 628 at `ad2ce4d`:

```text
The state the scene was built in, for ``restore_built_state`` (`reuse_scene`).

``apply_initial_state`` writes only what the plan describes: the robot and the objects with a
view. Bodies authored in place keep whatever the last wave left. The SimReady desk and the studio
back wall are dynamic rigid bodies; the desk settles into the floor and is
pushed by the arm, so a reused scene started the next wave from the previous wave's desk pose
and the settle diverged from a fresh build. Newton: copies of every ``State`` array. PhysX: the
poses / velocities of the authored bodies (``authored_body_globs``) through a tensor view.
```

`restore_built_state` (docstring), line 656 at `ad2ce4d`:

```text
Put the bodies back where ``snapshot_built_state`` found them, before ``apply_initial_state``.

Newton: copied into the existing arrays, so captured CUDA graphs keep their pointers;
``invalidate_fk`` without arguments flags every world, so forward kinematics is re-evaluated and
MuJoCo-Warp's per-world solver buffers (``qacc_warmstart``, applied forces) are cleared at the
next step boundary (isaaclab_newton newton_manager.py ``invalidate_fk`` /
``_reset_solver_internals``), as for a fresh scene's first reset. PhysX: pose and velocity
writes as ``RigidObject.write_root_*_to_sim`` makes them (rigid_object.py:373/567).
```

`close_scene` (docstring), line 684 at `ad2ce4d`:

```text
Tear the wave down so the next ``build_scene`` starts from a clean stage.

``SimulationContext.clear_instance`` (simulation_context.py:961) closes the physics manager,
the camera renderers, the visualizers, every backend and the USD stage, clears the name cache
and the singleton; ``build_simulation_context`` (line 1044) is the in-tree precedent for
stop -> clear_instance -> new stage -> new context in one process.
```

### `realm/sim/layout.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Pure planning of the Isaac Lab scene layout from a ScenePlan (host-importable, no isaaclab).

Isaac Lab 3.0 replicates every scene entity from ONE prototype prim into the envs through a clone
plan (isaaclab/cloner/replicate_session.py). Heterogeneous waves -- a different main object, a
differently scaled object, a different light intensity per env -- are expressed with
``CloneCfg.clone_combinations`` (isaaclab/cloner/cloner_cfg.py:40-70): every distinct per-env
variant becomes its own scene entity (``<name>__v<k>``), an ``InclusionSet`` names the entities
active in one env layout, and ``clone_strategy`` returns the env -> layout assignment. Entities
no InclusionSet names (robot, column, cameras) are active in every env. ``replicate_physics``
stays True (required on Newton, interactive_scene_cfg.py:106).

This module turns the plan into that layout: prototypes, per-env leaf names, inclusion sets and
the env layout. Everything here is deterministic and testable on a host.
```

`object_signature` (docstring), line 58 at `ad2ce4d`:

```text
What must be identical for two envs to share one spawned prototype.

Scale, kind/asset, fixed-base-ness, articulation gains and mass are spawn-time properties;
a dynamic object's pose is written at reset and is NOT part of the signature. A fixed-base
object's pose IS (its prim is authored in place; no root-pose write on a kinematic / fixed
articulation is needed, which keeps Newton and PhysX on the same path).
```

comment, line 116 at `ad2ce4d`:

```text
#: Newton only (:func:`merge_view_variants`): slot entity key -> [Prototype] variants; one
#: entity holds the variants and each env picks one, so every world has the same bodies.
```

`prototype` (docstring), line 127 at `ad2ce4d`:

```text
The prototype of a scene entity; a slot answers with its first variant (same kind,
fixed-base-ness and articulation as every other variant), active in every env.
```

`leaf_expr` (docstring), line 147 at `ad2ce4d`:

```text
Segment-safe prim-path expression matching the object's leaf in EVERY env.

``<leaf>`` when the wave shares one prototype, ``<leaf>__v[^/]*`` otherwise; both are
regexes that ``isaaclab.sim.utils.path_expr_to_glob`` turns into a PhysX glob.
```

`global_lights` (docstring), line 209 at `ad2ce4d`:

```text
What one env asks of the lights a scene holds once for all its envs: the stage dome, and the light
draw (``extras["light"]``, V-LIGHT) that a background's own dome (``hdri:``) and the renderer's ambient
term take.
```

`scene_light_draw` (docstring), line 230 at `ad2ce4d`:

```text
The light draw (``extras["light"]``) of the plan's scene, or None: what the scene's global light
terms (a background's dome, the renderer's ambient light) follow. Every env shares it
(:func:`check_global_lights`).
```

`reusable` (docstring), line 257 at `ad2ce4d`:

```text
Whether a scene built for ``previous`` can be rebound to ``plan`` (the `reuse_scene` switch).

True when the waves have the same size and, env by env, the same spawn-time signature: robot,
object prototypes (asset, scale, fixed pose, articulation gains, mass) and physics overrides,
lights (the light draw a background's dome and backdrop take included), camera intrinsics / mounts and
spacing. Object and robot poses, articulation initial joints, camera poses, instructions, image
augmentation and notes may differ: ``RealmEnv.reset`` writes those from the plan every time.
```

`merge_view_variants` (docstring), line 299 at `ad2ce4d`:

```text
Newton: put the per-env variants of the wave's movable objects into shared slot entities.

A heterogeneous wave spawns each distinct variant as its own entity active in some envs only
(``bowl__v0`` in env 0, ``bowl__v1`` in env 1, ...). PhysX views accept that; Newton's
selection refuses a view whose count differs between worlds ("Varying articulation counts
per world are not supported"). Every env holds the same number of movable objects, so the
variants that are not in every env are grouped into slots -- one entity per slot, each env
choosing one variant (``MultiAssetSpawnerCfg``) -- and every world gets the same bodies.
Plans, names and RNG are untouched: only which entity a variant is spawned in changes.

Slots are assigned greedily: a variant takes the lowest slot no co-occurring variant holds.
Raises NotImplementedError when the variants cannot be packed (an env would miss a slot) or a
variant is fixed-base / articulated (the slot entity is a RigidObject).
```

comment, line 329 at `ad2ce4d`:

```text
# Task objects first, then first-seen order; a name keeps one slot where it can, so a task
# object's variants fill a slot of their own (its leaf_expr / contact filters match it).
```

`world_compositions` (docstring), line 365 at `ad2ce4d`:

```text
(claimed entity keys, per-env {entity key -> variant index}, env -> composition index,
compositions) for an explicitly planned clone: an entity no composition claims is in every env.
```

comment, line 379 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# contact-filter expressions
# ----------------------------------------------------------------------------------------------
```

comment, line 383 at `ad2ce4d`:

```text
#: SimReady packages author their rigid bodies at ``/RootNode/Geometry/<name>_obj_NN`` whatever
#: the physics variant. Isaac Lab spawns a USD file by REFERENCING its default prim
#: (sim/utils/prims.py:create_prim -> add_usd_reference), so ``/RootNode`` maps onto the object's
#: own prim and its children appear directly under ``{ENV_REGEX_NS}/<leaf>`` -- the same reason the
#: cabinet's ``/cabinet/base_link`` is filtered as ``{ENV_REGEX_NS}/<leaf>/base_link``.
```

`variant_body_at_prim` (docstring), line 392 at `ad2ce4d`:

```text
Whether ``proto`` (a ``layout.objects`` prototype) is a per-env variant of a movable object,
spawned as ONE rigid body at its own prim in both engines: a non-primitive, non-articulated,
movable asset that is not in every env of the wave (``mug__v3`` in env 3 only).

Isaac Lab's Newton ``RigidObject`` resolves its view pattern from env 0's prototype (the prim
below the entity path carrying ``RigidBodyAPI``, rigid_object.py ``_initialize_impl``), and
SimReady packages put their body at ``Geometry/<package>_obj_NN``: a world whose slot holds a
different package would match nothing ("Varying articulation counts per world"). PhysX contact
sensors need every filter pattern to match the same number of bodies in every env, so a wave
whose per-env receivers mix one-body packages (body below the prim) and welded assemblies (body at
the prim) has no uniform pattern -- unless each variant is the one body at its prim. Every such
variant is therefore welded onto its prim as the merged assemblies are (:func:`merged_body`);
its colliders and their authored mass (SimReady: ``PhysicsMassAPI`` on the collision mesh) are
unchanged. On Newton these variants are exactly the slot variants (:func:`merge_view_variants`).
```

`merged_body` (docstring), line 419 at `ad2ce4d`:

```text
Whether the builder spawns ``spec`` as ONE compound rigid body at its prim although the
asset authors several (``body_count(spec) -> int``, the catalogue's ``bodies`` for SimReady).

SimReady assemblies (bottle + cap, jar + lid, bulb + glass) are rigid bodies welded by
PhysicsFixedJoints, with no articulation root. A free-standing object is a ``RigidObject``,
which needs exactly one rigid body below its prim (Isaac Lab 3.0.0
isaaclab_physx/assets/rigid_object/rigid_object.py:1006, expected_num_matches=1), and Newton
rejects joints outside an articulation (newton ModelBuilder._validate_joints). Welding the
parts into one body is what the fixed joints express. Fixed (authored-only) objects and
articulations keep their authored bodies.
```

`body_at_prim` (docstring), line 435 at `ad2ce4d`:

```text
Whether the builder spawns ``proto`` (a ``layout.objects`` prototype) with its rigid body AT
its prim: primitives, per-env variants of movable objects (:func:`variant_body_at_prim`; Newton
slot variants among them) and merged assemblies (:func:`merged_body`). Any other movable asset
keeps its authored body prim (SimReady: ``Geometry/<package>_obj_NN``), whose offset from the
prim the runtime view's pose carries (object_usd.body_offset_of).
```

`contact_filter_exprs` (docstring), line 445 at `ad2ce4d`:

```text
Filter expressions (one per distinct prim-path form) matching the object's rigid bodies in
EVERY env of the wave, as ``{ENV_REGEX_NS}/...`` regexes that convert to PhysX globs.

``usd_body_paths(spec) -> list[str]`` gives a ``usd``-kind object's rigid bodies below its prim
(read off the file with pxr in the container; a host test passes a stub). They are named
exactly: PhysX requires every filter pattern to match the same body count in each env, and a
depth wildcard also matches non-body children such as the cabinet's materials and joints.
``body_count`` (as for :func:`merged_body`) selects the prim itself for a merged object.
```

`check_uniform_body_counts` (docstring), line 474 at `ad2ce4d`:

```text
Isaac Lab contact sensors need the same number of filter bodies in every env; raise a
clear NotImplementedError otherwise (``body_count(spec) -> int``). Movable per-env variants
and merged assemblies are one body at their prim (:func:`body_at_prim`), so only fixed-base
or articulated objects whose per-env variants author different body counts remain.
```

### `realm/sim/scene_plan.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The DROID scene builder's decisions on plain values (:mod:`realm.sim.scene_builder` applies them): the robot
definition of a plan, which env each asset instance belongs to, the wave's world strategy per engine, the Newton
world refusal, the spawn lifts, the objects' target root poses and the mounting desk below the DROID arm.
```

comment, line 20 at `ad2ce4d`:

```text
# Turn the long axis behind the arm: mount near the short edge and a T-leg support.
# The forward edge stays 0.10 m ahead of the mount; native panda_link0 reaches 0.07155 m.
```

`resolve_definition` (docstring), line 31 at `ad2ce4d`:

```text
``RobotSpec.definition`` names a definition (``droid``) or, when the planner passed the
``--robot`` settings name through, a settings file (``DROID_ee_control``).
```

`nearest_env_ids` (docstring), line 41 at `ad2ce4d`:

```text
Env id of every instance from its root position (``(n, 2+)``, world): the nearest env origin in x/y.

The backend's instance order is NOT assumed: Newton and PhysX views order instances their own
way. Raises when the instances do not cover ``expected_env_ids`` one-to-one.
```

`world_strategy` (docstring), line 65 at `ad2ce4d`:

```text
``(layout, (module, function) | None)``: the wave's layout for ``family`` and the runtime patch to install.

Newton merges per-env variants of one view into slots (``layout.merge_view_variants``) and, with slots, pads
their variants to one shape layout (realm/sim/newton_worlds.py); PhysX keeps a single-env variant one body
(realm/sim/physx_worlds.py) when the envs hold different objects.
```

`split_self_copies` (docstring), line 77 at `ad2ce4d`:

```text
(copied, own) of ``copies`` = ``((source path, destination template with one "{}"), world indices)``
pairs, as Isaac Lab passes them to ``_replicate_instances``: ``own`` are the sources whose single
target env is the env they are authored in (``destination.format(env) == source``), ``copied``
everything else, order kept. ``env_ids[world index]`` is the env id of a target (-1: none).
```

comment, line 91 at `ad2ce4d`:

```text
#: Newton selection errors (newton/_src/utils/selection.py) for worlds that are not structurally alike;
#: which check fires first depends on the wave.
```

`newton_world_error` (docstring), line 98 at `ad2ce4d`:

```text
A clear refusal for a heterogeneous Newton wave whose worlds differ structurally; ``exc`` otherwise.

Newton views need every world to hold the same bodies, joints AND collision shapes. The slots of
:func:`realm.sim.layout.merge_view_variants` equalise bodies and
:mod:`realm.sim.newton_worlds` pads their variants' shapes to one layout; what still differs
(variants that are not one rigid body, shape types it cannot pad) is refused here.
```

`spawn_lifts` (docstring), line 119 at `ad2ce4d`:

```text
{name: lift (m)} that writes each movable, non-articulated object ``drop`` above where the plan
rests it. An object resting on (or in) another movable object -- their planned AABBs overlap in x/y
and its bottom is not below the other's -- takes that object's lift and no lift of its own: the
upper cube of a stack or a bottle in a pan keeps its planned gap to its support and the two fall
together, so the upper one meets its support where the plan put it (with a lift of its own it would
reach the support only after the support had landed and bounced). Fixed and articulated objects are
not lifted.
```

`target_root_poses` (docstring), line 139 at `ad2ce4d`:

```text
World root poses (n, 7) float32 of one entity's instances, ``instances`` being ``[(env_id, spec,
origin_offset, root_link_offset, lift)]`` in instance order: the view body where the plan puts the asset
(:func:`realm.sim.frames.view_root_pose`), raised by ``lift``, plus the env origin.
```

### `realm/sim/scene_handles.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The records a built DROID scene is handled through (:func:`realm.sim.scene_builder.build_scene` fills them):
the contact-sensor layout, one handle per object and env, and the scene's handles.
```

comment, line 38 at `ad2ce4d`:

```text
#: AABB centre in the SPAWNED prim's frame at scale 1 (:func:`effective_origin_offset`); None
#: falls back to ``spec.native_origin_offset``.
```

comment, line 41 at `ad2ce4d`:

```text
#: (translation, quat xyzw) of the body the runtime view reports -- an Articulation's root LINK,
#: a RigidObject's one rigid body (SimReady: ``Geometry/<package>_obj_NN``) -- in the spawned
#: prim's frame at scale 1; None when that body is the prim itself. ``data.root_pos_w`` /
#: ``root_quat_w`` are that body's pose, not the prim origin's: :func:`view_root_pose` writes and
#: :func:`articulation_prim_pose` reads through it.
```

### `realm/sim/objects.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
DROID ``ObjectSpec`` -> Isaac Lab asset cfg (container only).

The one object path of both builders: the DROID scene builder (``realm.sim.scene_builder``) and the shared
engine's twin objects (``realm.sim.bimanual.twins``) spawn a planned object through :func:`object_cfg`, which
finishes every USD spawn through :func:`realm.sim.spawn_normalize.finish_spawn`. The pxr readers of the asset
file the spawn references are :mod:`realm.sim.object_usd`.
```

`view_body_offset` (docstring), line 33 at `ad2ce4d`:

```text
:func:`body_offset_of` the asset of a movable, non-articulated ``spec`` whose view body is not
its prim (``layout.body_at_prim`` False), with the preset's SimReady variants selected.
```

comment, line 39 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# object cfgs
# ----------------------------------------------------------------------------------------------
```

comment, line 45 at `ad2ce4d`:

```text
# schemas_cfg.py:123 UsdPhysicsRigidBodyCfg(kinematic_enabled) -- a bare fragment is applied to
# every RigidBodyAPI carrier in the subtree (from_files.py:_body_family_targeting).
```

`spawn_usd_as_one_body` (docstring), line 82 at `ad2ce4d`:

```text
``spawn_from_usd_file``, then move the rigid body onto the spawned prim: the parts' body
schemas are removed, the prim gets ``RigidBodyAPI`` (their colliders and mass now compose one
body) and the joints welding the parts are deactivated. The asset file itself is unchanged.

Contact reporting is left to the outer ``clone`` wrapper (sim/utils/prims.py:742), which
applies it to the prim once it is the body. Rigid-body attributes authored on the parts are
dropped with their schemas (none on the SimReady assemblies checked).
```

`spawn_usd_with_material` (docstring), line 106 at `ad2ce4d`:

```text
``spawn_from_usd`` with ``cfg.visual_material`` on every mesh and face subset of the asset.

Isaac Lab 3.0.0 skips a USD file's visual material without Kit (from_files.py:748-750), which
is the OVRTX path, and a root binding does not reach a SimReady asset's instanced meshes,
whose materials are bound per face subset. The asset's instances are therefore made editable
in this stage and every mesh / subset is bound directly (prims.py:766); the file is unchanged.
```

`source_materials_spawner` (docstring), line 176 at `ad2ce4d`:

```text
``base`` (a ``UsdFileCfg.func``), then :func:`realm.sim.materials.restore_source_materials` on the
spawned prim and, with ``engine``, the spawn normaliser (:func:`realm.sim.spawn_normalize.normalize_spawned`).
For spawns no other REALM post-spawn hook wraps (DROID's articulated objects); the collider-rule spawner of
both builders (:func:`realm.sim.spawn_normalize.finish_spawn`) calls both itself.
```

`collider_rules_spawner` (docstring), line 192 at `ad2ce4d`:

```text
``base`` (a ``UsdFileCfg.func``), then REALM's collider default
(:func:`realm.sim.colliders.apply_collider_rules`) and the spawn normaliser, through the wrapper the
shared engine uses too (:func:`realm.sim.spawn_normalize.finish_spawn`): every mesh
collider of every object and role, surfaces included, gets the collider its measured geometry calls
for (bounding sphere / box, else hull, else capped convex pieces), whatever the asset authors.
Articulated objects keep their spawners; ``with_visual_material`` restyles a surface and keeps these
rules (``precise`` matters only under ``REALM_COLLIDER_RULES=legacy``; ``grasped``, the main object,
is what the PhysX thin-feature rule applies to; ``hints``, the object's semantic hint, is what the mass
rule reads besides the asset, ``realm.assets.mass_rule.object_hint``).
```

`object_cfg` (docstring), line 242 at `ad2ce4d`:

```text
(cfg, has_view): RigidObjectCfg / ArticulationCfg with a runtime view, or an authored-only
AssetBaseCfg for fixed, non-articulated objects (the desk). ``one_body`` forces (or, None, leaves
to :func:`merged_body`) spawning the asset as one rigid body at its prim.
```

### `realm/sim/object_rules.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The object cfg's decisions on plain values (:mod:`realm.sim.objects` builds the cfgs): primitive cylinder
dimensions, the task joint's start, the asset path of a spec and the collider-rule spawner record.
```

`cylinder_dims` (docstring), line 24 at `ad2ce4d`:

```text
(axis, radius, height) for a primitive cylinder whose native extent is ``extent``: the long
axis is the cylinder axis (the 1.x marker: [0.17, 0.02, 0.02] -> X, r 0.01, h 0.17).
```

`init_joint_q` (docstring), line 33 at `ad2ce4d`:

```text
An articulated object's task-joint start: the plan's ``init_pos``, else ``init_openness`` (default 0) of the
way from the lower to the upper limit (in the limits' unit).
```

### `realm/sim/object_usd.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
pxr readers of the USD file an object spawn references (container pxr, or OpenUSD from usd-core: no Isaac Lab):
its rigid bodies and joints (:func:`inspect_usd`), the offset of its one body (:func:`body_offset_of`) and the
transform authored on its default prim (:func:`root_xform_of`). Frame conversions on their results are
:mod:`realm.sim.frames`; the object cfgs that spawn the file are :mod:`realm.sim.objects`.
```

`inspect_usd` (docstring), line 34 at `ad2ce4d`:

```text
Rigid-body sub-paths and joints of a USD asset, read with pxr (container only).

Returns ``{"bodies": [relative paths], "joints": [(name, type, lower, upper)],
"root_link": (translation, quat xyzw) | None}`` relative to the file's default prim. The root
link is the first rigid body that is not the child (body1) of a revolute / prismatic joint;
its transform is the asset-frame pose of what the Articulation view reports as the root. Joint
limits are the raw USD values (degrees for revolute joints). Used for ``usd``-kind objects
(REALM's cabinet / switch) only; SimReady packages have a known layout
(layout.SIMREADY_BODY_SUFFIX).
```

`body_offset_of` (docstring), line 70 at `ad2ce4d`:

```text
``((tx, ty, tz), (qx, qy, qz, qw))`` of the one rigid body below a USD file's default prim, in
that prim's frame at scale 1 (its own authored transform excluded, :func:`root_xform_of`), with
``variants`` (``((set, choice), ...)``) selected on the default prim; None when the default prim is
itself the body, there is no single body below it, or the body sits exactly at its frame.

A ``RigidObject``'s view is that body (Isaac Lab 3.0.0 isaaclab_physx rigid_object.py:1004-1009,
isaaclab_newton rigid_object.py:1066-1076: the prim below the entity path carrying RigidBodyAPI),
so its root pose is the body's, not the spawned prim's. SimReady packages put the body at
``Geometry/<package>_obj_NN``, in about a fifth of the single-body packages off the root frame (by
centimetres or a quarter turn); the PhysX and Newton variants agree.
```

comment, line 85 at `ad2ce4d`:

```text
# In the session layer: the file's root layer is the same SdfLayer the live scene references, and
# authoring on it recomposes the scene (PhysX: "Failed to get rigid body transforms from backend").
```

`root_xform_of` (docstring), line 120 at `ad2ce4d`:

```text
((tx, ty, tz), (qx, qy, qz, qw)) authored on a USD file's default prim itself.

Isaac Lab spawns a file by referencing its default prim and then ``standardize_xform_ops``
(sim/utils/transforms.py:41) REPLACES that prim's local translate / orient with the spawn pose
and drops ``xformOp:transform``. An authored root transform (REALM's cabinet: /cabinet carries
translate (0, 0.81, 0)) therefore never reaches the scene, while the catalogue / task-YAML
``native_origin_offset`` values are measured on the opened file WITH it.
```

`effective_origin_offset` (docstring), line 136 at `ad2ce4d`:

```text
``spec.native_origin_offset`` (file / stage frame) -> the spawned prim's frame at scale 1.

``c_prim = R_root^-1 (c_file - t_root)`` undoes the default prim's own transform
that :func:`root_xform_of` documents Isaac Lab discarding; a no-op for primitives, for files
whose default prim carries no transform (every SimReady package checked) and for None.
```

### `realm/sim/spawn_normalize.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
One spawn-time normaliser: every spawned object's physics USD made unambiguous before an engine imports it.

PhysX (omni.physx, ``usdparser::LoadUsdPhysicsListener``) and Newton 1.6.1 (``utils/import_usd.py``) both read
the stage through OpenUSD's ``UsdPhysics`` parser, so most constructs reach them as the same descriptor
(collider ownership by the nearest body ancestor, nested bodies, colliders without a body, physics-purpose
material bindings, MassAPI precedence, joint frames). Where the two importers still diverge, the reading PhysX
(the accepted reference) gives is authored explicitly here, so that Newton can only read it that way:

* ``physics:rigidBodyEnabled = false``: PhysX creates a static actor; Newton imports a body anyway
  (import_usd.py:1679, ``only_load_enabled_rigid_bodies`` is off in Isaac Lab) and it is free unless it is
  kinematic (import_usd.py:1689). Authored form: ``kinematicEnabled = true`` beside the disabled flag (static
  on PhysX either way). Bodies under an articulation are left alone (PhysX refuses both flags there).
* A collider whose body-relative transform carries shear or a reflection (a per-axis spawn scale over a
  rotated part): the parser's descriptor is a rigid pose plus one scale per axis (``meshScale`` /
  ``halfExtents`` / ``radius``) and drops the rest. Newton reads exactly that descriptor, and so does PhysX
  (scene-query rays on sheared colliders measure the descriptor's extent, not the authored one). Authored
  form, Newton only: the map baked into the mesh points (:func:`bake_sheared_colliders`); a sheared
  primitive collider (cube / sphere / capsule / cylinder / cone) first becomes the convex mesh of its own
  surface in place (:func:`mesh_sheared_primitives`). Newton then holds the rendered geometry and PhysX the
  descriptor's; baking on PhysX too would make both exact but changes the frozen reference: a maintainer
  decision, not taken here.

The geometric rewrites run on Newton only; PhysX's cooked colliders are the frozen reference. Instances that
hold a prim a rule must edit are made editable in this stage (``colliders._editable``); no asset file is ever
written. The DROID scene builder and the shared engine both
call :func:`normalize_spawned` through :func:`realm.sim.spawn_normalize.finish_spawn`.
```

`body_relative` (docstring), line 44 at `ad2ce4d`:

```text
``(rel, rigid, parent)``: ``part``'s transform in its body's rigid frame (scale and shear included),
the body's rigid world frame and ``part``'s parent-to-world transform; numpy 4x4, row vectors.
```

`disabled_bodies_kinematic` (docstring), line 65 at `ad2ce4d`:

```text
Author ``kinematicEnabled = true`` on every body below ``prim`` that is disabled and not kinematic,
outside articulations; their count (see the module docstring).
```

`mesh_sheared_primitives` (docstring), line 94 at `ad2ce4d`:

```text
Newton only: a primitive collider whose body-relative transform needs a bake (:func:`needs_bake`)
becomes, in place and at the same path, a ``Mesh`` of its own surface points with a ``convexHull``
approximation (bindings, collision groups, mass and contact attributes stay on the prim). The parser's
primitive descriptor cannot carry the shear (a box under a per-axis scale over a rotated part comes out
square). Returns the count; the meshes are baked by :func:`bake_sheared_colliders` next.
```

`bake_sheared_colliders` (docstring), line 122 at `ad2ce4d`:

```text
Newton only: bake a collision mesh's body-frame linear map into its points when it holds shear or a
reflection (:func:`needs_bake`).

Newton's USD import represents a collider as a rigid transform plus one scale per axis of the collider's
own frame. A non-uniform scale above a rotated child (a registry asset spawned at a per-axis size, whose
source parts sit under a rotated frame) composes to a shear, which that form cannot hold: the descriptor
keeps a permuted diagonal and drops the rest, so the collider differs from the drawn geometry by tens of
percent and the drawn mesh sinks into its support. Here the full transform is written into the points, and the prim's local transform becomes
``M_body_rigid M_parent^-1``, so the world geometry is unchanged and the body-relative transform Newton
reads is rigid with unit scale; a reflection also reverses each face's winding. Returns the count.
```

`newton_lock_zero_range_joints` (docstring), line 196 at `ad2ce4d`:

```text
Author the zero-range revolute / prismatic joints below ``prim`` as fixed joints; their names.

SimReady toolboxes hinge their handle and lock on ``[0, 0]`` revolute joints, the lock with a damping
drive. PhysX holds them at first, then the toolbox articulation goes NaN within ten steps of a reset;
MuJoCo refuses to compile them ("range[0] should be smaller than range[1]"). A fixed joint is the same
constraint and keeps it finite on both engines. Only the articulated object's registered joints
(``articulated.joints``) are driven or read, never these.
```

`finish_spawn` (docstring), line 230 at `ad2ce4d`:

```text
``base`` (a ``UsdFileCfg.func``), then what every spawned object gets on either builder, in order:
source materials restored, REALM's collider and mass rules (:func:`realm.sim.colliders.apply_collider_rules`;
``hints``: the object's semantic hint for the mass rule, ``realm.assets.mass_rule.object_hint``),
SimReady physics variants of ``variants`` selected below the root (shared engine), zero-range joints fixed
(shared engine), Newton joint limits at the contact solref (``limit_solref``, shared engine on Newton;
:func:`realm.sim.articulation_usd.newton_limit_solref`) and :func:`normalize_spawned`. The one wrapper of the DROID scene builder
(``scene_builder.collider_rules_spawner``) and the shared engine (``bimanual.backend.object_spawn_cfg``).
``log_prefix`` None prints DROID's ``colliders:`` line; ``"newton"`` / ``"physx"`` the shared engine's.
```

### `realm/sim/spawn_rules.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The spawn normaliser's decisions on plain values (:mod:`realm.sim.spawn_normalize` applies them on the stage):
SimReady variant selections, the shear test, primitive surfaces, zero-range joints and the spawn log lines.
```

comment, line 18 at `ad2ce4d`:

```text
#: Segments around a tessellated round primitive (sphere, capsule, cylinder, cone): at 32 the polygon's
#: sagitta is 0.5 % of the radius (0.05 mm on a 1 cm pen barrel).
```

`needs_bake` (docstring), line 30 at `ad2ce4d`:

```text
Whether a collider's body-frame 3x3 map (row vectors) is outside "rotation times a positive per-axis
scale": its rows are not orthogonal (shear) or it mirrors (negative determinant).
```

`primitive_points` (docstring), line 39 at `ad2ce4d`:

```text
Points of a UsdGeom primitive's surface in its own frame (a convex set: its hull is the primitive, up
to the tessellation of round faces).
```

`spawn_log_lines` (docstring), line 80 at `ad2ce4d`:

```text
The run-log lines of one :func:`finish_spawn`: ``log_prefix`` None is DROID's ``colliders:`` line,
``"physx"`` / ``"newton"`` the shared engine's (``changed``: the collider-rule line, ``locked``: fixed
zero-range joints, ``limited``: joints at the contact solref, ``selected``: SimReady variant prims).
```

### `realm/sim/articulation.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Fixed-base articulation spawning shared by both engines (container only); the USD it authors on the spawned
prims is :mod:`realm.sim.articulation_usd`.
```

`fixed_root_spawner` (docstring), line 16 at `ad2ce4d`:

```text
``UsdFileCfg.func`` that fixes an articulation whose root prim may be a plain Xform.

Isaac Lab 3.0.0 fixes only a rigid root: ``PhysicsManager.fix_articulation_root``
(physics/physics_manager.py:103) and the legacy ``modify_articulation_root_properties``
(sim/schemas/schemas.py:533) raise otherwise, as for the impact cabinet and the YAM arms.
Leave the cfg's ``fix_root_link`` unset when using this.
```

`spawn_usd_fixed_at_root_link` (docstring), line 27 at `ad2ce4d`:

```text
``spawn_from_usd``, then enable the asset's world joint or author one on the root link:
the one rigid body that is no joint's child. The asset file itself is unchanged.
```

`_rigid_body_path` (docstring), line 50 at `ad2ce4d`:

```text
Path of the rigid body a joint target belongs to: the target itself or its nearest
RigidBodyAPI ancestor, as the UsdPhysics parser resolves body0/body1 (SimReady joints
target the link's collision mesh). None if no body.
```

`robot_spawner` (docstring), line 59 at `ad2ce4d`:

```text
``UsdFileCfg.func`` that spawns the asset, then (1) authors each overridden joint's body0
frame (``{joint path relative to the robot prim: {"pos", "rot" xyzw}}``), (2) adds the flange
coupler cylinder (``RobotDefinition.flange_coupler``) and (3) filters collisions between every
pair of the named bodies (``physics:filteredPairs``, honoured by PhysX and Newton). Used for
DROID: the Robotiq mounted as on the real robot, and the gripper + flange treated as one rigid
hand. ``mimic`` (``{follower joint: leader joint}``, PhysX) couples mirrored revolute jaws:
follower angle = -leader angle. The asset file itself is unchanged.
```

### `realm/sim/articulation_usd.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The USD the articulation spawners author on spawned prims (container pxr, or OpenUSD from usd-core: no Isaac
Lab): the jaw mimic coupling, the Newton joint-limit solref of task objects and the DROID flange coupler.
```

`author_jaw_mimic` (docstring), line 18 at `ad2ce4d`:

```text
Couple jaw joint ``follower`` to ``leader``: ``PhysxMimicJointAPI:rotX`` with ``gearing`` and zero offset,
the one jaw coupling REALM authors on either engine (PhysX's mimic joint; Newton 1.6.1's importer reads the
same schema as a MuJoCo joint equality). ``typed`` None uses ``PhysxSchema`` when it imports (Kit) and the
attribute names otherwise (kitless Newton); ``axis_attr`` False leaves ``referenceJointAxis`` unauthored
(the mounted grippers' Newton path, which never authored it). Gearing +1 couples opposed jaws
(q_follower + q_leader = 0), -1 mirrored ones (q_follower - q_leader = 0).
```

`newton_limit_solref` (docstring), line 50 at `ad2ce4d`:

```text
Author the MuJoCo limit ``solref`` / ``solimp`` on every limited revolute / prismatic joint below
``prim`` (a spawned task object, Newton only); returns the joint names.

Newton 1.6.1 maps its force-space ``joint_limit_ke`` / ``kd`` (1e4 / 10 by default) to a MuJoCo
(timeconst, dampratio) scaled by the joint's ``dof_invweight0`` (kernels.py
``update_jnt_solref_from_invweight0_kernel``). For a light joint the time constant lands far below
MuJoCo's refsafe floor of two solver steps; MuJoCo raises the time constant to the floor but keeps the
inflated dampratio, so the limit is orders of magnitude softer than intended and a light joint (the DROID
rocker) is pushed far past its stop where PhysX holds it. An authored ``mjc:solreflimit`` is forwarded raw (SOLREF_MODE_RAW) on every
model update, so the limit is the stiffest critically damped one the step allows, as contacts are.
The asset file is unchanged; robot joints keep Newton's mapping. ``settings`` (default: the environment's)
gives the time constant (``REALM_NEWTON_LIMIT_SOLREF``; None keeps Newton's mapping).
```

`add_flange_coupler` (docstring), line 82 at `ad2ce4d`:

```text
Author the tool-flange adapter on ``body`` (the flange link): a cylinder of ``radius`` from
the link origin to ``length`` along its +z (the tool axis), with a collider. It is a child of an
existing rigid body, so it adds no body or DOF, and the body's authored mass, centre of mass and
inertia stay the arm's (REALM 1.x droid.usd: ``panda_link8/gripper_adapter``, a 75 x 18 mm
collider with no mass of its own). Its collider gets the collision properties the spawner gave
the asset's own colliders (contact offsets, physics material).
```

### `realm/sim/mass.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
REALM's mass rule on the USD stage, and the mass-property checks (both engines, both scene builders).

The decision is :mod:`realm.assets.mass_rule` (host, pure); this module measures what it weighs and authors
the result: :func:`body_mass_facts` reads each movable rigid body's colliders (geometry in the asset frame at
scale 1, material bindings, authored mass and density) and :func:`summarise_body` reduces them to the facts
``mass_rule.decide_body`` takes; :func:`plan_mass_rule` decides and splits each body's mass over its colliders
(:func:`mass_shares`); :func:`apply_mass_rule` authors it. :func:`inertia_problems` and
:func:`geometric_mass_properties` (pure numpy) check and recompute authored inertia (:func:`plan_mass_fixes`).
Re-exported by :mod:`realm.sim.colliders`, whose ``auto_colliders`` applies it at spawn.
```

`_author_shape_inertia` (docstring), line 26 at `ad2ce4d`:

```text
Author the centre of mass, principal moments and axes of a solid of ``mass`` with the mesh ``part``'s
shape (:func:`geometric_mass_properties`, about ``com`` when given) through its MassAPI ``api``.
```

`plan_mass_fixes` (docstring), line 37 at `ad2ce4d`:

```text
[(prim path, problems)] for MassAPI meshes of movable bodies below ``prim`` whose authored inertia or
centre of mass is impossible for their collider (:func:`inertia_problems`, in the prim's own frame).
```

`apply_mass_fixes` (docstring), line 57 at `ad2ce4d`:

```text
Recompute the impossible authored mass properties :func:`plan_mass_fixes` finds below ``prim`` (the bodies
the mass rule could not weigh: no closed volume) from the collider's shape, keeping the mass (and the centre
of mass where :func:`kept_com`); {problem: count}.
```

`_bound_material_names` (docstring), line 90 at `ad2ce4d`:

```text
[(material name, weight)] of what ``part`` is made of: the materials bound to its face subsets (weight:
their face count) and to the rest of its faces; its physics-purpose material only when it has no other
(a registry wrapper rebinds physics to its own unnamed material, the package it wraps keeps a named one:
both then read the same render materials).
```

`_part_geometry` (docstring), line 138 at `ad2ce4d`:

```text
(points, triangles, closed or None) of one collider in the asset frame (``inverse``: :func:`_root_frame`):
a mesh as authored, a UsdGeom primitive as the hull of its tessellated surface (closed).
```

`body_mass_facts` (docstring), line 179 at `ad2ce4d`:

```text
[(body prim, facts, [(part, group key, part geometry)])] for every movable rigid body below ``prim``:
what :func:`realm.assets.mass_rule.decide_body` weighs, in ``prim``'s frame at scale 1 (:func:`summarise_body`
of each collider's :func:`part_mass_geometry`, the material class its bindings name
(``mass_rule.material_class``), :func:`material_density` and the prim carrying its authored mass).
``movable`` None reads each body's schema; True / False overrides.
```

`plan_mass_rule` (docstring), line 217 at `ad2ce4d`:

```text
[(body, decision, [(part, kg)])]: REALM's mass rule (:mod:`realm.assets.mass_rule`) for every movable
body below ``prim`` at the spawn's scale (the volume scale of ``prim``'s transform), each body's mass
split over its colliders (:func:`mass_shares`). ``hints``: the object's semantic hint
(``mass_rule.object_hint`` / ``shared_object_hint``).
```

comment, line 232 at `ad2ce4d`:

```text
#: Engines whose USD importer composes a collider's authored ``physics:diagonalInertia`` with its
#: ``physics:principalAxes`` (UsdPhysics ``RigidBodyAPI.ComputeMassProperties``; Newton's ``import_usd``). PhysX
#: (omni.physx 110.4) keeps a collider's authored diagonal but drops its principal axes: a marker's smallest
#: moment (its long axis) lands on a transverse axis and the body spins off its pose at reset (GPU readback of
#: the built inertia). There each collider carries its mass share only, any authored collider inertia / centre
#: of mass is cleared, and PhysX integrates its cooked collision geometry at that share.
```

`_clear_mass_frame` (docstring), line 242 at `ad2ce4d`:

```text
Unset the inertia and centre of mass ``api`` (a MassAPI) authors: UsdPhysics reads a zero diagonal and a
-inf centre of mass as unset, so the engine composes them from the colliders' geometry.
```

`apply_mass_rule` (docstring), line 252 at `ad2ce4d`:

```text
Author REALM's mass rule (:func:`plan_mass_rule`) below ``prim`` on the in-memory stage: each body's mass
on the body and each collider's share on the collider, the body's own authored inertia / centre of mass
cleared (:func:`_clear_mass_frame`) so the engine composes them from the colliders. On an ``engine`` of
:data:`SHAPE_INERTIA_ENGINES` each mesh collider also carries the centre of mass and inertia of its closed
mesh (its hull where open; a UsdGeom primitive: the mass only, the engine integrates the shape); on PhysX the
collider's own are cleared too and PhysX integrates its collision geometry at the share. Returns how many
bodies changed mass; ``notes`` receives one line per body (:func:`mass_note`).
```

### `realm/sim/materials.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Source materials back on spawned registry wrappers, in the runtime stage only (container pxr).

Older registry wrappers built by ``tooling/bimanual/normalize_assets.py`` bind every glass
gprim of their source to ``/obj/Looks/frosted_glass`` (an opaque grey ``UsdPreviewSurface``) and author
``inputs:opacity = 1`` over partly transparent ``UsdPreviewSurface`` shaders, written for an RTX mode
without translucency. Kit RTX and OVRTX both render the source glass (MDL OmniGlass / ForgeCAD glass,
translucent bottle plastic) on REALM's settings, and the same saved plan then looks alike on both engines.
The asset files stay as they are; after a spawn,
:func:`restore_source_materials` authors on the runtime stage's own anonymous layer:

* where a prim's ``material:binding`` is the wrapper's binding to ``/obj/Looks/frosted_glass``, the binding
  the weaker layers of that prim author (the source's material, mapped into the stage's namespace, with its
  binding strength), or no target when no weaker layer binds the prim (it inherits its parent's binding);
* where a ``UsdPreviewSurface`` ``inputs:opacity`` is authored 1 by the wrapper's ``over`` and a weaker
  layer authors a value below 1, that value.

Nothing keyed to an object: the rule reads the wrapper's own opinions. Both engines' spawners call it
(``realm.sim.spawn_normalize.finish_spawn`` and ``realm.sim.objects.source_materials_spawner``).
```

`_runtime_layer` (docstring), line 29 at `ad2ce4d`:

```text
The layer the rule authors on: the stage's edit target, which must be the runtime stage's own
in-memory layer (anonymous root or session layer), never an asset file.
```

`_source_binding` (docstring), line 56 at `ad2ce4d`:

```text
(targets in the stage's namespace, binding strength or None) the layers weaker than the wrapper
author on ``rel``; ([], None) when none does.
```

`restore_source_materials` (docstring), line 84 at `ad2ce4d`:

```text
Undo a registry wrapper's frosted-glass bindings and opacity-1 overrides below ``root`` (a spawned
prim) in the runtime stage (module docstring). ``{"bindings": n, "opacity": n}`` restored.
```

### `realm/sim/backgrounds.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Visual room/HDRI backgrounds shared with the DROID scene builder (container only): the light and backdrop
cfgs and the work-light balance. Their plain-value decisions are :mod:`realm.sim.background_plan`, the USD
written for a panorama and the room lights read :mod:`realm.sim.background_usd`.
```

`dome_light_cfg` (docstring), line 47 at `ad2ce4d`:

```text
The background's dome: its nominal :func:`hdri_intensity`, times the plan's light draw ``light``
(``extras["light"]``, V-LIGHT: scale on the intensity, colour on the colour, which multiplies the
texture). Without a draw the cfg is the nominal one, field for field.

The panorama sphere / room proxy the cameras see needs nothing of its own: its picture is drawn by its
diffuse term under this dome, the stage lights and the renderer's ambient term
(:func:`realm.sim.lights.apply_ambient_light`), which all follow the draw; its emission (the same
texture at radiance <= 1 against a dome of ~1400) is not visible.
```

comment, line 62 at `ad2ce4d`:

```text
# LightSpec -> Isaac Lab light spawners. 3.0.0: isaaclab/sim/spawners/lights/lights_cfg.py -- DomeLightCfg /
# DiskLightCfg(radius) / SphereLightCfg(radius) / DistantLightCfg(angle), all with ``intensity`` and ``color``;
# wrapped in an ``AssetBaseCfg`` (isaaclab/assets/asset_base_cfg.py) whose ``init_state`` places the prim.
```

`panorama_entities` (docstring), line 95 at `ad2ce4d`:

```text
Dome light (lighting only) plus the panorama sphere centred at ``centre`` (world, metres), or the
room proxy USD ``proxy`` (written by :func:`panorama_sphere_usd` with ``room``) placed there instead.
``light`` is the plan's light draw on the dome (:func:`dome_light_cfg`).
```

`hdri_entities` (docstring), line 111 at `ad2ce4d`:

```text
``hdri:<key>``: an HDR dome seen by the cameras, or, for an 8-bit room panorama with a ``centre``,
the dome (lighting only) plus the panorama sphere / room ``proxy`` at ``centre``. ``light`` is the
plan's light draw (``extras["light"]``): the dome's intensity and colour follow it.
```

`studio_lights` (docstring), line 126 at `ad2ce4d`:

```text
The studio dome and key light (entity keys ``light`` / ``key_light``). ``scale`` is a room's
``light_scale``; ``real`` (BIMAN_LOOK=real) drops their colour tints.
```

comment, line 142 at `ad2ce4d`:

```text
# Isaac Lab 3.0.0: shapes_cfg.py:75 CuboidCfg without collision_props spawns no collider.
# The floor is visual only, hiding the ground plane's checker.
```

`room_entity` (docstring), line 168 at `ad2ce4d`:

```text
Isaac Sim room ``name`` (realm.sim.bimanual.rooms) around one env at ``{ENV_REGEX_NS}/Room_<name>``,
visual only: the room's ``robot_xy`` / ``robot_yaw`` lands on the env frame's robot base and its floor
on ``floor_z``. ``newton`` keeps the payload out of Newton's model. ``disabled_body`` (DROID) also
authors a disabled rigid body on the room prim, as DROID always has; the shared engine never did.
```

comment, line 177 at `ad2ce4d`:

```text
# Isaac Lab 3.0.0: spawners/from_files/from_files_cfg.py:31; from_files.py:340 _body_family_targeting
# CREATES RigidBodyAPI on the spawn prim for a bare rigid_props fragment, so it is not a no-op and
# stays per engine. Colliders are disabled; on Newton the payload is not imported (newton_visual_only).
```

`light_irradiance` (docstring), line 196 at `ad2ce4d`:

```text
Direct irradiance at ``point`` (on an upward-facing surface) from one local light, occlusion ignored.

``radiance`` is the light's ``intensity * 2**exposure`` (per unit area when the light is normalized,
see :func:`room_local_lights`); ``axis`` is the world direction a rect / disk light emits along
(its local -z). Rect and disk lights are integrated over a 16 x 16 grid and emit on one side only;
sphere and cylinder lights are taken as their projected area at their centre.
```

`room_irradiance` (docstring), line 241 at `ad2ce4d`:

```text
Direct irradiance at :func:`room_work_point` from room ``name``'s local lights that are on
(:func:`room_local_lights`, :func:`light_irradiance`), read from the room USD once per process.
```

`work_light_radiance` (docstring), line 251 at `ad2ce4d`:

```text
Radiance of the work light: what a downward disk of ``radius`` at ``above`` metres over the work
centre must add to ``room_irradiance`` there to reach ``irradiance``; 0 when the room has enough.
```

`work_light_entity` (docstring), line 261 at `ad2ce4d`:

```text
The work light of room ``name`` at ``{ENV_REGEX_NS}/RoomWorkLight`` (local, one per env), or None when
the room needs none. ``work_centre`` (env frame, metres) is the middle of the work surface: the light
hangs ``above`` metres over it, facing down. The plan's light draw ``light`` (V-LIGHT, ``extras["light"]``)
scales its intensity and sets its colour, like every other light of the scene.
```

`drop_room_prims` (docstring), line 279 at `ad2ce4d`:

```text
Deactivate each room's own table / ground plane (``ROOMS[name]["drop"]``) in every env's copy,
after cloning. An env without the room's prim (another room, or Newton's replicated worlds) is skipped.
```

`entities` (docstring), line 294 at `ad2ce4d`:

```text
DROID's background entities for the wave's background. ``newton`` keeps a room payload out of Newton's
model (visual only).
``centre`` (world xyz) is where a panorama sphere is centred, the table for a room captured at a robot.
``proxy`` is a room-proxy USD for the panorama (a twin stage's ``panorama.proxy``), spawned at ``centre``
under ``prim_path`` (per env with ``{ENV_REGEX_NS}``). A ``light`` entry replaces the stage dome, so
the plan's light draw ``light`` (V-LIGHT, ``extras["light"]``) is applied to it instead. A ``room:``
background also gets the room's work light (:func:`work_light_entity`) over ``work_centre`` (env frame).
```

### `realm/sim/background_plan.py`

comment, line 12 at `ad2ce4d`:

```text
#: DROID only, opt-in: the shared engine's studio look around the unchanged DROID scene. Its dome
#: and key light replace the stage lights, a flat floor covers the checker ground plane and the
#: surface (desk) takes the studio table material. Collision geometry, poses and plans are unchanged.
```

comment, line 45 at `ad2ce4d`:

```text
#: Dome intensity for a dome texture: HDR files carry their own range; an 8-bit panorama is a plain
#: colour map and needs more light to expose the scene like the studio.
```

comment, line 60 at `ad2ce4d`:

```text
#: Radius (m) of the sphere a panorama is drawn on. A dome light sits at infinity, so the room it shows
#: never moves with the camera; drawing the same picture on a sphere centred on the table gives the
#: parallax of a room of about this size around the table. The dome light keeps lighting the scene.
```

`room_ray_depth` (docstring), line 67 at `ad2ce4d`:

```text
Distance from the panorama's capture point along unit ``direction`` (capture frame: x ahead, y left,
z up) to the proxy of the room it was captured in: the floor ``capture_height`` below, the ceiling at
``ceiling_height`` above the floor, and the walls at ``wall_distance[k]`` (horizontal metres at azimuth
``k * azimuth_step_deg``), capped at ``max_range``.
```

comment, line 88 at `ad2ce4d`:

```text
#: The background's dome and the studio key light, in both engines. The shared engine's V-LIGHT rescales
#: these two prims (realm.sim.bimanual.perturb); in DROID a background's dome replaces the stage dome.
```

comment, line 97 at `ad2ce4d`:

```text
#: The plain ``room`` backdrop per engine: front wall x, side walls' centre x (both metres ahead of the
#: robot base) and the wall surface. Each engine keeps its measured framing and colour.
```

`room_pose` (docstring), line 122 at `ad2ce4d`:

```text
(position, xyzw quaternion) of room ``name`` in the env frame: its ``robot_xy`` / ``robot_yaw``
land on the robot base at the origin and its floor on ``floor_z``.
```

comment, line 132 at `ad2ce4d`:

```text
#: The work light of a drawn room. Every room has a ceiling over the robot's table (3.0 m above the floor
#: in two rooms, 4.2 m and 9 m in the others), so no dome or distant light reaches the table there:
#: what lights it are the room's own local lights that are on, and the renderer's ambient term, which a
#: metallic surface does not reflect. A room whose local lights give the work area less direct light than
#: ``irradiance`` (:func:`room_irradiance`) gets a downward disk light ``above`` metres over the work
#: surface making up the difference; one at or above it gets none. ``irradiance`` is just below what the
#: rooms lit by their own lights give their work areas (2179 and 5920; two rooms give 0), so those
#: rooms are unchanged.
```

### `realm/sim/background_usd.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
The USD of the visual backgrounds (container pxr, or OpenUSD from usd-core: no Isaac Lab): the panorama sphere /
room proxy a panorama is drawn on (written once next to its texture) and a room stage's own local lights, read for
the work-light balance (:func:`realm.sim.backgrounds.room_irradiance`).
```

`panorama_sphere_usd` (docstring), line 17 at `ad2ce4d`:

```text
Write (once) and return a USD next to ``texture``: an inward-facing UV sphere carrying the panorama as
an unlit (emissive + diffuse) UsdPreviewSurface texture, invisible to secondary rays and casting no
shadow, so the dome light still lights the scene through it.

With ``room`` (see :func:`room_ray_depth`) each vertex is pushed out along its viewing direction only
as far as the captured room's floor, ceiling or walls, so the panorama lands on a proxy of the room it
was rendered in and floor and walls keep their parallax for cameras away from the capture point.
```

comment, line 45 at `ad2ce4d`:

```text
# equirectangular: u around z, v from the top. The room panoramas look ahead (+x) at u = 0.5 and
# u falls as the view turns left (+y); the sphere keeps its original seam for other panoramas.
```

`room_local_lights` (docstring), line 89 at `ad2ce4d`:

```text
Every local light of a room stage that is on (not invisible): dicts of :func:`light_irradiance`'s
keyword arguments in stage metres. Dome and distant lights are not local and are left out.
```

### `realm/sim/hidden_physics.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
B-HOBJ on the simulator, one implementation for both engines: recompute, then scale.

Order. The collider ladder (:mod:`realm.sim.colliders`) edits the spawned USD before the physics build,
so the built body already carries whatever the ladder's rules decided: the mass rule's recomputed mass
and inertia under ``REALM_COLLIDER_RULES=auto``, the authored values under ``off`` / ``legacy``.
:func:`capture` reads that built state once, right after the build and before any reset. Every reset
then calls :func:`apply`, which writes ABSOLUTE values computed from the captured baseline:

    mass     = min(baseline mass x mass_scale, mass_clip_kg)      per link (the 1.x clip, after the scale)
    inertia  = baseline inertia x (mass / baseline mass)          the same shape, heavier or lighter
    joint    = baseline x factor                                  stiffness, damping, friction, limits

so the plan's factor multiplies the mass the object actually has, exactly once, however many resets
follow, and the inertia follows the mass on both engines. The centre of mass, the collider and the
contact material are not touched (B-HOBJ's ``friction_scale`` is the JOINT friction of an articulated
main object, as in 1.x).

Array-agnostic (torch tensors in the simulator, numpy in the host tests): only operators and the
``clip`` / indexing both share.
```

`capture` (docstring), line 52 at `ad2ce4d`:

```text
The built mass properties of ``asset`` (and the joint properties of an articulated one), copied:
the baseline every :func:`apply` scales. Call once, after the physics build and before any write.
```

`scaled_mass_properties` (docstring), line 63 at `ad2ce4d`:

```text
(mass, inertia) of bodies with ``base_mass`` (instances, bodies) and ``base_inertia``
(instances, bodies, 9) under per-instance ``mass_scale`` and ``mass_clip_kg``: the scaled mass
clipped per body, the inertia scaled by the mass ratio that survived the clip.
```

`apply` (docstring), line 72 at `ad2ce4d`:

```text
Write the B-HOBJ ``factors`` (one plan dict per instance in ``ids``) to ``asset`` as absolute
values from ``baseline`` (:func:`capture`). ``joint_ids``: the joints the joint factors scale
(None: all). A factor a dict does not carry leaves that property at its current value.
```

### `realm/sim/contacts.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Contact-sensor layout for the scoring predicates (container only).

Isaac Lab contact sensors (3.0.0: isaaclab/sensors/contact_sensor/contact_sensor_cfg.py) report,
per env, a net normal force per sensing body (``net_normal_forces_w`` (E, S, 3)) and, with
``filter_prim_paths_expr``, a force per (sensing body, filter body) pair
(``normal_force_matrix_w`` (E, S, F, 3)). ``_num_envs`` comes from the clone plan
(sensor_base.py:259), so every sensor must match the same S bodies and the same F filter bodies in
every env -- which is why :mod:`realm.sim.layout` builds filter expressions that match in every env
and checks the body counts.

Four sensors cover the EnvState contract (spec.EnvState):

  contact_finger_<k>  prim {ENV_REGEX_NS}/Robot/<finger_link_k>, filter = main object bodies
                      -> finger_contact_force[main][k]
  contact_robot_main  prim {ENV_REGEX_NS}/Robot/.* (all links), filter = main bodies
                      -> robot_contact_force[main]; explains part of each link's net force
  contact_robot_target  same with the target object (when the env has one)
  contact_robot_self  prim {ENV_REGEX_NS}/Robot/.*, filter {ENV_REGEX_NS}/Robot/.*
                      -> robot_self_contact (adjacent-link pairs and the diagonal masked)

robot_env_contact = any non-root link whose net normal force exceeds what the three filtered
matrices explain by more than CONTACT_FORCE_EPS (1.x: contacts with anything but main/target).

PhysX needs ``activate_contact_sensors=True`` on the sensed asset (PhysxContactReportAPI,
isaaclab_physx/sensors/contact_sensor/contact_sensor.py:383); Newton resolves bodies by regex
against the model (isaaclab_newton/sensors/contact_sensor/contact_sensor.py:309).
```

`contact_sensor_cfgs` (docstring), line 50 at `ad2ce4d`:

```text
(ContactLayout, {scene key: ContactSensorCfg}) for the wave.

``usd_body_paths(spec) -> list[str]`` / ``body_count(spec) -> int`` are the builder's pxr /
catalogue lookups; ``link_path(name)`` is the finger link's path below the robot prim. Raises when the
body counts differ between envs.
```

### `realm/sim/droid_support.py`

comment, line 28 at `ad2ce4d`:

```text
# Material rebinding first makes the SimReady geometry instance editable. Applying the
# rigid-body fragment earlier skips that instance and leaves the desk free to fall.
```

comment, line 33 at `ad2ce4d`:

```text
# Static on PhysX. Newton reads a disabled body as a free one; the spawn normaliser that wraps
# this spawner (realm.sim.spawn_normalize.disabled_bodies_kinematic) authors the kinematic flag.
```

### `realm/sim/physx_worlds.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
PhysX: an object that lives in ONE env of a heterogeneous wave is one rigid body, not two.

A heterogeneous wave (V-SC distractors, SB-VRB / VSB-NOBJ variants) spawns every per-env variant at its
own env (``/World/envs/env_3/distractor_2__v3``) and Isaac Lab 3.0.0 hands each source and the envs it
is copied to to the PhysX replicator (isaaclab_physx/cloner/replicate.py ``_replicate_instances``). A
source is dropped from its own targets, ``or worlds`` -- so a variant whose ONLY env is its own keeps
itself as a target and is replicated onto its own path: PhysX then holds the body twice, the parsed
source and a native copy under the same name. Isaac Lab skips the replicator only when EVERY source is
of that kind; a wave that also clones the robot is not.

The tensor view binds one of the two. The other stays where the USD authors the prim -- the planned
rest pose -- as a second dynamic body nobody reads or resets. Written exactly at the planned pose the
two coincide and rest as one; written ``SPAWN_DROP_M`` higher, the viewed body falls onto its twin and
rests a body height above the support, wedges, or is ejected. No SDF, contact-offset or support change
fixes it; this rule does (measurements: wiki/Known-Issues.md).

Rule: a source whose only target is itself is not given to the replicator; PhysX parses it from USD
like any other prim. For that the replicator must exclude only the paths it creates (the sources it
does copy and their destinations) instead of the whole env namespace, which is the mode Isaac Lab
itself uses when a scene mixes native and USD-only assets (``has_usd_only_sources``). Homogeneous waves
have no such source and take Isaac Lab's call unchanged; Newton builds its worlds elsewhere
(:mod:`realm.sim.newton_worlds`).

Installed by :func:`physx_single_env_sources` around ``_replicate_instances``; which sources are their own only
target is :func:`realm.sim.scene_plan.split_self_copies`.
``REALM_PHYSX_SELF_COPY=1`` restores Isaac Lab's behaviour (A/B probes).
```

`physx_single_env_sources` (docstring), line 38 at `ad2ce4d`:

```text
Wrap Isaac Lab's PhysX ``_replicate_instances`` so single-env sources are parsed from USD instead
of being replicated onto themselves; installed once per process. ``settings`` None reads
``REALM_PHYSX_SELF_COPY`` at each replication.
```

### `realm/sim/frames.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
DROID object frames on numpy (host): plan AABB centre <-> spawned prim origin <-> the runtime view's body.

``ObjectSpec`` poses are env-frame AABB centres (xyzw); the spawned prim's origin sits at the scaled,
rotated native origin offset from it, and a runtime view reports its rigid body, which may be off that prim
(:attr:`realm.sim.scene_handles.ObjectHandle.root_link_offset`). Used by the scene builder, the host object
snapshot (``realm.environments.object_snapshot``) and the shared engine's twin objects.
```

`prim_origin` (docstring), line 21 at `ad2ce4d`:

```text
Env-frame prim origin: the spec's AABB centre minus the rotated, scaled native offset.

``origin_offset`` (the builder's :func:`realm.sim.objects.effective_origin_offset`) replaces
``spec.native_origin_offset`` when given.
```

`articulation_prim_pose` (docstring), line 50 at `ad2ce4d`:

```text
Prim-origin pose of an object from the live pose of its view's body (an articulation's root
LINK, a rigid object's one body; :attr:`realm.sim.scene_handles.ObjectHandle.root_link_offset`).

``root_link_offset`` is ``(t, q)`` of that body in the asset frame at scale 1 (from
:func:`realm.sim.object_usd.inspect_usd` / :func:`realm.sim.object_usd.body_offset_of`); ``prim = body * inv(local)``.
```

`view_root_pose` (docstring), line 67 at `ad2ce4d`:

```text
(position, quat xyzw), env frame, that puts the object's view body where the plan puts the asset.

The inverse of :func:`articulation_prim_pose`: the prim origin :func:`prim_origin` derives from the
plan's AABB centre, composed with the body's ``(t, q)`` in the prim's frame at scale 1
(``body = prim * local``). ``body_offset`` None (the body is the prim) returns the prim pose itself.
```

### `realm/sim/arrays.py`

`slew_step` (docstring), line 41 at `ad2ce4d`:

```text
One physics substep of a rate-limited joint target: ``cmd`` moves toward ``goal`` by at most
``rate``. Newton targets are slewed with it because MuJoCo-Warp enforces no joint velocity limit.
```

### `realm/sim/__init__.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Isaac Lab 3.0 bindings: presets, launcher, scene builder. Container-only except ``presets``
(importable on a host; only its ``build_*`` functions touch isaaclab).
```

## Launch, presets, cameras and render (`realm/sim/`)

### `realm/sim/launcher.py`

comment, line 47 at `ad2ce4d`:

```text
#: ``--deterministic`` of the active :func:`launch`; every wave's SimulationContext requests
#: deterministic physics from it (:func:`make_simulation_context`).
```

`add_realm_launcher_args` (docstring), line 53 at `ad2ce4d`:

```text
Isaac Lab's launcher flags (``--device``, ``--viz/--visualizer``, ``--livestream``,
``--experience``, ``--kit_args``, ``--deterministic``, ``--verbose``, ``--info``, ...).

REALM's own ``--sim_preset`` / ``--physics`` / ``--renderer`` / ``--seed`` are added by the
REALM parser (realm/evaluation_cli.py), not here; :func:`launch` reads them from the namespace
with defaults when they are absent.
```

`launch_probe` (docstring), line 72 at `ad2ce4d`:

```text
What both engines hand ``launch_simulation``: the physics cfg and, when cameras are needed, one
16 px probe camera carrying the renderer, so an RTX camera boots Kit and OVRTX stays kitless.
```

`install_newton_patches` (docstring), line 92 at `ad2ce4d`:

```text
REALM's Newton runtime patches, installed once the app is up, by both launchers (DROID's
:func:`launch` and the shared engine's ``bimanual.launcher.launch``): one contact pipeline. The order is
pinned by tests/test_step_order.py.
```

`engine_settings_line` (docstring), line 115 at `ad2ce4d`:

```text
The run-log line that records the engine probe knobs in effect (``EngineSettings.record``): every
non-default field and any other set engine variable; a benchmark run prints ``defaults``.
```

`ensure_runtime_dir` (docstring), line 138 at `ad2ce4d`:

```text
Point ``XDG_RUNTIME_DIR`` at an existing private directory when it names a missing one.

NVIDIA NGX (loaded by every RTX renderer while creating the Vulkan device) takes a lock file in
``$XDG_RUNTIME_DIR`` and retries forever when the directory does not exist. Batch steps and
containers inherit ``/run/user/<uid>`` from the login session without having it, which hung the
kitless OVRTX renderer in ``NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements``.
```

`ensure_ovrtx_shader_cache` (docstring), line 160 at `ad2ce4d`:

```text
Give OVRTX a persistent driver shader cache unless ``OVRTX_SHADER_CACHE_PATH`` is set.

By default the driver caches inside the ovrtx wheel, i.e. the container's small writable
overlay, so every run starts empty and recompiles for minutes. Isaac Lab's
``redirect_shader_cache`` reads the variable when the renderer is created.
```

comment, line 176 at `ad2ce4d`:

```text
#: OVRTX (UJITSO) derived-data cache: compiled materials and textures of every scene the kitless
#: renderer has drawn. Its default lives inside the ovrtx wheel, i.e. on the container's writable
#: root, so it is cold on every start and, under a 64 MiB tmpfs root, has no disk budget at all.
```

`ensure_ovrtx_datastore_cache` (docstring), line 183 at `ad2ce4d`:

```text
Point OVRTX's derived-data cache at the persistent Kit cache bind.

``OVRTX_DATASTORE_CACHE_PATH`` names the directory explicitly; otherwise
:data:`OVRTX_DATASTORE_CACHE_DIR` is used when its parent is writable. The path reaches the
renderer as ``RendererConfig.datastore_cache = "local://<dir>"``, set on the config Isaac Lab
hands to ``redirect_shader_cache`` -- that call initializes the native library with the config,
so the entry has to be present before it and cannot be applied later. Returns the directory, or
``None`` when nothing was redirected.
```

`launch` (docstring), line 238 at `ad2ce4d`:

```text
Start the runtime(s) the preset needs; yields the resolved ``SimulationCfg``.

``args`` is the parsed namespace (or a dict) from a parser prepared with
:func:`add_realm_launcher_args` (``seed``, ``physics``, ``renderer`` are read from it when
present); it is forwarded to Isaac Lab's launcher, which also writes
back into it (``enable_cameras``, ``headless``, ``kit_visualizer``). ``cameras=False`` omits
the probe camera (``--no_render`` runs): for ``newton`` that skips the OVRTX runtime. The
``physx`` preset pins ``isaacsim_physx`` so blind and rendering runs use the same solver; only
an explicit ``--physics physx`` (``PhysxAutoCfg``) falls to kitless OvPhysX when nothing asks
for Kit (sim_launcher.py:434, ``_get_kit_runtime_sources``). ``full_res`` (--full-res) reaches the probe camera's
renderer cfg (:func:`~realm.sim.render_cfg.build_renderer_cfg`).
```

comment, line 253 at `ad2ce4d`:

```text
# --physics / --renderer in the namespace win over the preset's parts (the CLI normally
# resolved them into `preset` already, in which case this is a no-op).
```

comment, line 264 at `ad2ce4d`:

```text
# The preset already applied --physics; a `physics` key in the namespace would make the scan
# replace the physics cfg with a default one (scan, line 364).
```

`make_simulation_context` (docstring), line 288 at `ad2ce4d`:

```text
A fresh in-memory stage + ``SimulationContext`` for one wave (3.0.0 simulation_context.py).

DROID passes its ``preset``; the shared engine passes its own ``sim_cfg`` (``preset`` None).

``SimulationContext.__init__`` (line 104) raises when an instance exists, so the previous
wave's context must have been cleared (``RealmEnv.close`` -> ``clear_instance``, line 961,
which closes physics, renderers, visualizers and the stage). The in-memory stage is created
the way ``build_simulation_context`` (line 1044) does it, so the second and later waves see a
clean stage; with Kit the context attaches it to Kit's USD context itself. ``num_envs`` sizes
the Newton collision buffers that all worlds share (``presets.newton_triangle_pairs``).
```

### `realm/sim/presets.py`

`validate_combination` (docstring), line 133 at `ad2ce4d`:

```text
The process-boundary rules of sim_launcher._validate_runtime (3.0.0, lines 503-538), for both
engines' physics + renderer selections.
```

comment, line 145 at `ad2ce4d`:

```text
# Pinned to Isaac Sim PhysX (not the "physx" auto backend): a --no_render run has no Kit
# camera, and PhysxAutoCfg would then resolve to kitless OvPhysX -- a different solver than the
# rendering runs. A benchmark preset must name one solver; pass --physics physx for auto.
```

comment, line 153 at `ad2ce4d`:

```text
#: The preset every entry point runs without ``--sim_preset`` (PhysX + Kit RTX, the configuration
#: validated on the DROID twins; ``newton`` stays selectable and unchanged). The one
#: source of the default: the evaluation CLI, ``realm.eval.evaluate``, the examples, the experts,
#: the tooling and the shared engine (``realm.sim.bimanual.backend.DEFAULT``) all resolve ``None``
#: through it; the launch scripts' literals are pinned to it by tests/test_cluster_launchers.py.
```

`resolve_preset` (docstring), line 163 at `ad2ce4d`:

```text
``--sim_preset`` (+ ``--physics`` / ``--renderer`` overrides) -> SimPreset.

A physics override from the other family re-derives ``physics_dt`` / ``decimation`` from
``FAMILY_TIMING`` so the 15 Hz control rate holds. ``name`` may already be a SimPreset;
``None`` is ``DEFAULT_PRESET``.
```

`resolve_preset_from_args` (docstring), line 199 at `ad2ce4d`:

```text
``resolve_preset`` from a parsed namespace: ``sim_preset`` (default ``DEFAULT_PRESET``), optional
``physics`` / ``renderer`` overrides and ``rendering_mode`` (the 1.x ``rt | pt | r`` flag).
```

comment, line 207 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# The shared engine's selection (realm.sim.bimanual.backend.resolve builds its Backend from these parts)
# ----------------------------------------------------------------------------------------------
```

comment, line 211 at `ad2ce4d`:

```text
#: The shared engine's selector aliases: the PhysX names all mean Isaac Sim PhysX there (the shared engine uses
#: Kit and omni.physx particles, never kitless OvPhysX).
```

`resolve_shared` (docstring), line 228 at `ad2ce4d`:

```text
The shared engine's ``--sim_preset`` (+ ``--physics`` / ``--renderer``) -> (physics, renderer); nothing
given -> :data:`DEFAULT_PRESET`'s parts. The preset names mean the same parts as for DROID; a Newton
``--physics`` without ``--renderer`` renders with OVRTX, a PhysX one with Isaac Sim RTX.
```

comment, line 238 at `ad2ce4d`:

```text
# PhysX needs Kit: an explicit --physics isaacsim_physx keeps RTX whatever the base renders
# with. Newton without a Newton preset renders with kitless OVRTX (SHARED_NEWTON_RENDERER).
```

comment, line 245 at `ad2ce4d`:

```text
# ----------------------------------------------------------------------------------------------
# isaaclab cfg builders (container only): Newton in newton_cfg.py, renderers in render_cfg.py
# ----------------------------------------------------------------------------------------------
```

comment, line 249 at `ad2ce4d`:

```text
#: Isaac Sim PhysX scene settings per engine (Isaac Lab 3.0.0 isaaclab_physx/physics/physx_manager_cfg.py:33).
#: The shared engine's come from its robot knobs (``shared_physx``); DROID's are fixed here.
```

`physx_cfg` (docstring), line 261 at `ad2ce4d`:

```text
``PhysxCfg`` from one engine's settings; ``deterministic`` is Isaac Lab's PhysicsCfg flag
(physics_manager_cfg.py:40, default False; enhanced determinism, physx_manager.py:860).
```

`build_physics_cfg` (docstring), line 270 at `ad2ce4d`:

```text
The ``PhysicsCfg`` for the preset's backend (isaaclab_* imported lazily).

``deterministic`` (the ``--deterministic`` flag) sets Isaac Lab's backend-agnostic
``PhysicsCfg.deterministic``: Newton runs MuJoCo-Warp and its collision pipeline in Warp's
``RUN_TO_RUN`` mode (contacts sorted after the narrow phase, newton_manager.py:1359/1483),
PhysX enables enhanced determinism (physx_manager.py:860). Isaac Lab's launcher flag alone only
asks for deterministic rendering (kit_launcher.py:628), and only on the Kit path.
``settings`` (default: the environment's) holds the Newton probe knobs.
```

`build_simulation_cfg` (docstring), line 308 at `ad2ce4d`:

```text
``isaaclab.sim.SimulationCfg`` for the preset: dt, device, physics; render_interval = decimation.
``num_envs`` sizes the world-shared Newton collision buffers (``newton_triangle_pairs``).
```

### `realm/sim/render_cfg.py`

comment, line 20 at `ad2ce4d`:

```text
#: Extra OVRTX RenderProduct settings, authored on every camera's render product (probe knob, default
#: none): ``REALM_OVRTX_SETTINGS="token omni:rtx:post:dlss:execMode=rtxaa;uint omni:rtx:rt:directLighting:samples=4"``.
#: Names and types: ovrtx/bin/usd_plugins/rtx_settings/generatedSchema.usda.
```

comment, line 40 at `ad2ce4d`:

```text
#: isaaclab_ov authors this on every RenderProduct (isaaclab_ov/renderers/ovrtx_usd.py:265,
#: build_render_scope_usd): OVRTX's constant ambient term at intensity 1, colour left at the runtime
#: default, which renders as (0.1, 0.1, 0.1): the same nominal term as Kit RTX (``realm.sim.lights``).
```

`ovrtx_ambient` (docstring), line 50 at `ad2ce4d`:

```text
The render-scope USD ``text`` with OVRTX's ambient term scaled and tinted by the light draw
``light`` (``scale``, ``color``); unchanged without a draw.

The ambient term is light that no light prim carries (a twin with its dome at scale 0 still renders
at most of its nominal brightness). A draw owns all scene light, so it owns this term too, exactly as
on Kit RTX (:func:`realm.sim.lights.apply_ambient_light`).
```

`install_ovrtx_product_settings` (docstring), line 76 at `ad2ce4d`:

```text
Hook the RenderProduct that isaaclab_ov writes per camera (isaaclab_ov/renderers/ovrtx_usd.py
build_render_scope_usd, which has no settings hook): append ``REALM_OVRTX_SETTINGS`` and make the
ambient term follow the scene's light draw ``light`` (:func:`ovrtx_ambient`). ``full_res`` (--full-res)
keeps DLSS's own execution mode.
```

comment, line 84 at `ad2ce4d`:

```text
# DLSS "auto" upscales from a fraction of the output size, so a reduced output resolution
# loses detail twice; native AA keeps reduced-resolution images within the default's own noise.
```

comment, line 103 at `ad2ce4d`:

```text
#: Kit RTX global settings per 1.x render mode (``IsaacRtxRendererGlobalSettingsCfg`` fields); ``quality`` is the
#: shared engine's camera preset and is built there.
```

`build_renderer_cfg` (docstring), line 138 at `ad2ce4d`:

```text
The camera ``RendererCfg`` for the preset (shared by every REALM camera). ``light`` is the
scene's light draw (``realm.sim.layout.scene_light_draw``): OVRTX's ambient term follows it. ``full_res``:
:func:`install_ovrtx_product_settings`.
```

comment, line 146 at `ad2ce4d`:

```text
# render_mode "r" (1.x performance mode) drops shadows; rt / pt / quality keep them -- OVRTX
# has no path-tracing, GI or reflection switch in 3.0.0 (ovrtx_renderer_cfg.py:21-61).
```

comment, line 156 at `ad2ce4d`:

```text
# The shared engine's "quality" camera settings (translucency, reflections, GI, AO,
# shadows, DLAA), without its BIMAN_* environment overrides.
```

### `realm/sim/render_schedule.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Render on demand, the same for every embodiment.

A control step renders the cameras only when its observation is consumed:

- the action source is queried next: a VLA/policy call, a debug policy's chunk or a scripted
  expert that reads images. The chunk length is the source's own (``steps_to_query`` / an empty
  action buffer), never a fixed interval;
- a recorder wants a frame (``record_every``: every k-th step while recording; recording is the
  only thing that renders between queries);
- every step, when on-demand rendering is switched off (``--no-render_on_demand``).

A query step renders ``passes`` times on the same physics state before the cameras are read.
RTX and OVRTX accumulate temporally (DLAA/DLSS, real-time path tracing): one frame after a run
of blind steps blends history from the previous render, and ghosts what moved. Each pass is a
real render of every camera (:func:`refresh_cameras`), so the history converges on the current
state. A recorder-only step renders once.

``RENDER_SCHEDULE`` names this contract in the resume identity, so a cell recorded under another
schedule (images the policy saw differ) never resumes into this one.
```

`render_decision` (docstring), line 29 at `ad2ce4d`:

```text
(render, passes) for one control step.

``query_next``: the observation this step returns feeds the next action-source query.
``film``: a recorder takes this step's frame. ``every_step``: on-demand rendering is off.
Steps that render only for a recorder make one pass; a query step makes ``passes``.
```

`RenderSchedule` (docstring), line 51 at `ad2ce4d`:

```text
Which control steps render, for both engines (:func:`render_decision` on the rules above).

``record_every`` (None: not recording) is the video frame interval. DROID bounds the blind steps
between two renders (a query render restarts the count) and its videos take every fresh frame;
the shared engine films every ``record_every``-th step (``fixed_cadence``, :func:`films`) and
records exactly those (``film``). ``every_step``: on-demand rendering is off. ``cameras`` False:
nothing renders. ``n_pre_obs_renders`` is how many passes a query step makes; a step that renders
only for the video makes one.

``obs_is_fresh`` says whether the latest step's observation carries a new frame; it starts True
because the reset / warm-up renders the first observation.
```

`schedule` (docstring), line 75 at `ad2ce4d`:

```text
Advance one control step (``query_next``: its observation feeds the next action-source
query); returns (render, passes).
```

`refresh_cameras` (docstring), line 90 at `ad2ce4d`:

```text
Render ``passes`` times and capture every camera on each pass.

One pass is ``sim.render()`` (Kit RTX advances its frame; a no-op for kitless OVRTX) followed
by one forced capture of all cameras together. ``Camera.update(dt, force_recompute=True)`` per
camera would submit every render product once per camera (OVRTX renders all registered
products on each submission), so the batch update is used whenever the sensors support it.
The first pass advances the sensor clock by ``dt``; later passes by 0, which still marks every
env outdated (``update_period`` 0), so each pass is a real render. Reading ``camera.data``
afterwards does not render again. ``kit_rendered``: the physics step already rendered a Kit
frame (``sim.step(render=True)``), so the first pass only captures.
```

### `realm/sim/camera_rules.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Camera decisions and frame processing on plain values (:mod:`realm.sim.cameras` builds the cfgs): observation
sizes, prim paths, the fisheye image circle and photometry, segmentation label images and the blank-frame check.
```

`observation_size` (docstring), line 38 at `ad2ce4d`:

```text
Fixed sensor resolution, or the calibrated native resolution with ``full_res`` (``--full-res``,
``RunConfig.render.full_res``).

Unknown sizes (including explicitly authored gallery overview cameras) retain their size.
This changes pixel sampling only; callers preserve optics or transform pixel intrinsics.
```

`fisheye_outside` (docstring), line 54 at `ad2ce4d`:

```text
(height, width) bool: the pixels of an f-theta fisheye frame outside its image circle, where
the lens sends no light. ``ftheta`` gives the angle from the axis [rad] as a polynomial of the
pixel radius; past half of ``max_fov_rad`` a real sensor records nothing, so these pixels are
black. Kit RTX fills them with the background, OVRTX with black; blanking them makes both match.
```

`FisheyePhotometry` (docstring), line 77 at `ad2ce4d`:

```text
What a real fisheye module does to the light a renderer delivers: its lens's falloff
(vignetting) and its auto-exposure, which clips what is much brighter than the frame's mean.

``spec`` (a gripper camera's `photometry`): ``vignetting: {theta_deg: [...], gain: [...]}``, the
relative illumination at angles from the axis (interpolated; 1 on the axis), and
``exposure: {target_srgb_mean, contrast, flare}``, the mean sRGB level (0-255) inside the image
circle the auto-exposure holds, the tone curve's power in linear light (1: none) and the veiling
glare, a share of the frame's mean light added inside the circle (0: none). Per frame, in linear
light: multiply by the falloff, raise the luminance to `contrast` about the frame's mean (each
pixel's colour scaled with it), add the glare, multiply by one gain that brings the frame's mean
to the target, then clip at full scale and encode to sRGB. No state between frames (the exposure
settles instantly) and no randomness. The renderer's frame is taken as linear-light-correct sRGB.
```

`jpeg_roundtrip` (docstring), line 147 at `ad2ce4d`:

```text
One uint8 RGB frame through a JPEG encoder and back at `quality` (1-95): the block and ringing
artefacts of a camera that streams compressed (YUBI's ELP: MJPEG; the Insta360: H.264, whose
artefacts this only approximates).
```

`fisheye_photometry` (docstring), line 156 at `ad2ce4d`:

```text
A :class:`FisheyePhotometry` for a gripper camera's `photometry`, or None. REALM_CAMERA_PHOTOMETRY=0
turns the falloff and exposure off; REALM_CAMERA_JPEG=<quality> adds a JPEG round trip to every
gripper fisheye (off by default: neither camera's stream quality is published). ``settings`` default:
the environment's.
```

`fisheye_post` (docstring), line 170 at `ad2ce4d`:

```text
What both engines do to an f-theta fisheye frame after the render: ``(outside, photometry)``,
the :func:`fisheye_outside` mask of its image circle and its :func:`fisheye_photometry` (or None).
```

`_segment_key` (docstring), line 186 at `ad2ce4d`:

```text
``idToLabels`` key -> the value it takes in the id image: an integer id, or a colour string
``"(r, g, b, a)"`` packed little-endian into one 32-bit word, as Kit RTX returns colourised
segmentation (seen in Isaac Lab 3.0.0 even with ``colorize_semantic_segmentation=False``).
```

`blank_envs` (docstring), line 225 at `ad2ce4d`:

```text
Indices of the envs whose frame is a single value on every sampled pixel and channel.

RTX and OVRTX that run out of device memory (``ERROR_OUT_OF_DEVICE_MEMORY``, "Hydra failed to
produce results", ~31 s render timeouts) hand back all-zero buffers and the run carries on, so
a policy sees black frames and the report looks valid. A rendered scene is never one value.
```

comment, line 234 at `ad2ce4d`:

```text
#: Consecutive captures one view of one env may stay a single value while the env's other views
#: render. A wrist camera closing on a thin object or a Warp-rasterized wrist view legitimately sees
#: one surface for a while; a camera that never recovers is a broken env.
```

`check_blank` (docstring), line 255 at `ad2ce4d`:

```text
Raise :class:`BlankFrameError` from ``blank`` (camera -> :func:`blank_envs` of its frame).

A failed render (RTX / OVRTX out of device memory hands back all-zero buffers) blanks every view
of an env, so that is fatal at once. With a single camera there is nothing to compare, and any
blank frame is fatal. A view that is one value while the env's other views render is logged and
counted in ``streaks`` ((camera, env) -> consecutive blank captures, owned by the caller across
captures); it is fatal after :data:`MAX_BLANK_STREAK` captures in a row. ``renderer`` only
labels the log line.
```

### `realm/sim/cameras.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
CameraSpec -> Isaac Lab ``CameraCfg`` (container only).

3.0.0 references:
  isaaclab/sensors/camera/camera_cfg.py   CameraCfg(prim_path, update_period, height, width, data_types,
                                            spawn=PinholeCameraCfg, offset=OffsetCfg(pos, rot, convention),
                                            renderer_cfg, update_latest_camera_pose)
  isaaclab/sim/spawners/sensors/sensors_cfg.py:96  PinholeCameraCfg(focal_length, horizontal_aperture, clipping_range)
  isaaclab/sensors/camera/camera.py:199   the spawn uses offset.pos / offset.rot (converted to opengl)
  isaaclab/sensors/camera/camera.py:498   set_world_poses(positions, orientations, env_ids, convention)

Render-on-demand contract (sensor_base.py:197-212, 421-438): ``update_period=0`` marks every env
outdated after each ``scene.update(dt)``; a camera renders only when ``camera.update(dt,
force_recompute=True)`` is called, or when ``camera.data`` is read while dirty. RealmEnv therefore
reads ``camera.data`` ONLY right after a forced update, so no hidden render happens.

Optional ground-truth outputs (both engines): ``DEPTH`` is Isaac Lab's ``distance_to_image_plane``
(metres along the camera axis, float32); ``SEGMENTATION`` is ``semantic_segmentation`` with
``colorize_*=False`` on the renderer cfg, so the buffer is int32 ids and
``camera.data.info["semantic_segmentation"]["idToLabels"]`` maps each id to ``{"class": label}``
(isaaclab_ov/renderers/ovrtx_renderer_cfg.py:98-119, isaaclab_physx/renderers/isaac_rtx_renderer_cfg.py,
isaaclab_newton/renderers/newton_warp_renderer_cfg.py:91). The labels are the object names REALM
writes with :func:`label_prims` after the scene is built (``UsdSemantics.LabelsAPI`` through
``isaaclab.sim.utils.semantics.add_labels``; the 3.0.0 shape spawners apply no ``semantic_tags``,
only ``from_files.py:328`` does) and :func:`object_masks` turns the ids into REALM's label image.
VERIFY-IN-CONTAINER: label inheritance down the clone hierarchy on every renderer.
```

`label_prims` (docstring), line 39 at `ad2ce4d`:

```text
Write ``{prim_path: label}`` as the ``class`` semantic label of each prim (overwriting).

Paths without a prim are skipped: with physics replication on Newton only the prototype env
(``required_prefix``, env_0) exists in USD and the other worlds are copies inside the solver.
Every path under ``required_prefix`` must exist.
```

`camera_cfg` (docstring), line 54 at `ad2ce4d`:

```text
``fisheye`` (``WristCamera.fisheye``) renders the camera through an f-theta fisheye lens
given at the camera's resolution instead of its focal length and aperture.
```

`fisheye_spawn` (docstring), line 85 at `ad2ce4d`:

```text
The spawn cfg of an f-theta fisheye lens at ``width`` x ``height``: ``ftheta`` (a..f) is the angle
from the axis [rad] as a polynomial of the pixel radius about (``cx``, ``cy``). OVRTX and RTX trace it
beyond 180 degrees, where the OpenCV fisheye distortion stops.
```

### `realm/sim/camera_stream.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
A camera that streams on its own clock and reaches the policy late.

`Stream` stands between an engine's renders and the observation. The camera exposes at `rate_hz`
from a phase each episode sets, and a frame takes `latency` seconds from its shutter to the
policy, so an observation holds the newest frame whose shutter fell at least `latency` before it:
its age is `latency` plus the time since that shutter, up to one frame period more. This is the
shutter of specialist_sim (camera/shutter.py), with one difference: that simulator traces each
exposure at its own physics step, this one delivers the engine's render nearest the shutter, so
the age is exact to half a control step when every step renders (`age` reports what was
delivered). Steps without a render leave gaps; the nearest render still held is delivered.
```

`deliver` (docstring), line 52 at `ad2ce4d`:

```text
File this step's renders (each `(num_envs, ...)`) and return, per name, what the policy
holds at `step`. Step 0 opens an episode: the camera is taken to have been running on
the opening view.
```

### `realm/sim/image_post.py`

`post_process` (docstring), line 18 at `ad2ce4d`:

```text
One camera's (N, H, W, 3) frames -> ``(delivered uint8, raw)``. ``outside`` (H, W) bool is black (no light
outside a fisheye's image circle), ``photometry`` the module's falloff and auto-exposure, ``gain`` a per-channel
exposure / white balance (``BIMAN_LOOK=real``), ``augs`` V-AUG's per-frame ``{sigma, alpha}``. ``raw`` is the
frame before ``gain`` and ``augs``: the one the blank-frame check reads. ``frames`` is never written.
```

### `realm/sim/lights.py`

`module` (docstring), line 1 at `ad2ce4d`:

```text
Scene lights on plain values: the plan's light draw and Kit RTX's ambient term that follows it. The light
spawners are :func:`realm.sim.backgrounds.light_asset_cfg`.
```

`light_draw` (docstring), line 10 at `ad2ce4d`:

```text
(intensity scale, colour tint) of a plan's light draw ``light`` (``extras["light"]``, V-LIGHT:
``{"scale", "color"}``; :func:`realm.sim.layout.scene_light_draw`), or (1, white) without one.
```

comment, line 17 at `ad2ce4d`:

```text
#: Kit RTX adds a constant ambient term to every surface: ``ambientLightIntensity`` x ``ambientLightColor``.
#: On the twins it is a large share of the image, so a light draw that left it alone could barely darken
#: a scene: the draw scales it too.
```

`apply_ambient_light` (docstring), line 27 at `ad2ce4d`:

```text
Scale and tint Kit RTX's ambient term by the scene's light draw ``light``
(``realm.sim.layout.scene_light_draw``: ``scale``, ``color``), or restore it when the scene has none.

The setting is global and outlives the scene, so once a draw has changed it every later scene writes
it; a process that never builds a drawn scene never touches it (Default stays as Kit renders it).
This is Kit RTX's half. OVRTX has the same term (isaaclab_ov authors it on every RenderProduct) and
takes the draw when the render product is built: ``realm.sim.presets.ovrtx_ambient``.
```

## File heads cut once the ratchet stopped citing line numbers (2026-11-16)

The DEFERRED reasons of `tests/test_quality_ratchet.py` cited import lines by number, which froze these
module docstrings in place; they now cite the import chain by module. The docstrings as they stood at `cd6df87`
(line 1 of each file), moved verbatim:

### `realm/sim/launcher.py`

`module` (docstring), line 1 at `cd6df87`:

```text
Opening the Isaac Lab 3.0 runtime for a REALM preset.

``launch_simulation(cfg, args)`` (3.0.0: isaaclab/app/sim_launcher.py:595) walks ``cfg`` once
(``scan``, line 321: every attribute of every node via ``vars(node)``, lists are not walked) and
starts the runtimes the configs name: Kit for ``PhysxCfg`` / an ``isaac_rtx`` camera renderer,
the OVRTX launcher for an ``ovrtx`` renderer, nothing for Newton + the Warp rasterizer. A camera
renderer only counts when it sits on a ``CameraCfg`` (``_is_kit_camera``, line 144), so
:func:`launch` scans a small tree holding the preset's ``SimulationCfg`` AND a probe ``CameraCfg``
carrying the preset's renderer: that is what makes the ``physx`` preset boot Kit and the
``newton`` preset stay kitless. Also read from ``args`` by the launcher: ``physics`` (would REPLACE
every physics cfg -- cleared for the scan because the preset already applied it), ``seed`` (ours),
``enable_cameras`` (auto-set for Kit cameras, line 659), ``device``, ``visualizer``, ``headless``.

Usage (what realm/evaluation_cli.py and examples/01_pi0_eval.py do)::

    parser = argparse.ArgumentParser(); add_realm_launcher_args(parser); args = parser.parse_args()
    preset = resolve_preset(args.sim_preset, physics=args.physics, renderer=args.renderer)
    with launch(preset, args):
        ...  # isaaclab.sim etc. may be imported from here on

Importing this module needs isaaclab (``isaaclab.app``); the CLI imports it after parsing.
```

### `realm/sim/presets.py`

`module` (docstring), line 1 at `cd6df87`:

```text
Simulation presets: physics backend + renderer + physics dt + decimation, as one object.

Host-importable: ``SimPreset``, ``PRESETS``, ``resolve_preset`` (DROID) and ``resolve_shared`` (the shared
engine's parts) need nothing but the standard library; only the ``build_*`` functions import isaaclab (lazily).
The Newton + MuJoCo-Warp configuration lives in ``realm.sim.newton_cfg``, the camera renderers in
``realm.sim.render_cfg``; both are re-exported here. Probe knobs come from ``realm.config.engine.EngineSettings``.

| preset   | physics        | dt    | decimation | renderer      |
|----------|----------------|-------|------------|---------------|
| newton   | newton_mjwarp  | 1/240 | 16         | ovrtx         |
| physx    | physx          | 1/120 | 8          | isaacsim_rtx  |
| smoke    | newton_mjwarp  | 1/240 | 16         | newton_warp   |

``decimation * physics_dt == 1 / CONTROL_HZ`` (15 Hz) for every preset; ``resolve_preset``
re-derives dt / decimation from the physics family when ``--physics`` overrides the backend.

``DEFAULT_PRESET`` (``physx``: Isaac Sim PhysX + the Kit RTX renderer) is what every entry point of
both engines runs without ``--sim_preset``; it is the only place the default is named.

Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab/app/sim_launcher.py:108   _make_physics_cfg -- the physics selector names
  isaaclab/sim/simulation_cfg.py:37  SimulationCfg(dt, device, render_interval, physics, ...)
  isaaclab_physx/physics/physx_manager_cfg.py:33 PhysxCfg(bounce_threshold_velocity, friction_correlation_distance)
  isaaclab/physics/physics_manager_cfg.py:38     PhysxAutoCfg(isaacsim_physx=, ovphysx=)
  isaaclab_ov/physics/ovphysx_manager_cfg.py     OvPhysxCfg
```

### `realm/sim/newton_cfg.py`

`module` (docstring), line 1 at `cd6df87`:

```text
Newton + MuJoCo-Warp configuration of both engines: solver fields, capacities, substeps, contact refresh,
detection gap and the post-reset contact tuning.

Host-importable: the decisions (:func:`mjwarp_solver_fields`, :func:`droid_newton_fields`,
:func:`newton_collision_decimation`, :func:`newton_triangle_pairs`, :func:`newton_substeps`) are pure
functions of numbers and an :class:`~realm.config.engine.EngineSettings`; only the adapters
(:func:`newton_mjwarp_cfg`, :func:`set_mjwarp_model_rows`, :func:`tune_newton_contacts`,
:func:`set_newton_contact_gap`) import isaaclab_newton, lazily. ``realm.sim.presets`` re-exports every name.

Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab_newton/physics/newton_manager_cfg.py  NewtonCfg(solver_cfg, num_substeps, ...)
  isaaclab_newton/physics/mjwarp_manager_cfg.py  MJWarpSolverCfg(njmax, nconmax, cone, integrator, impratio)
```

### `realm/sim/render_cfg.py`

`module` (docstring), line 1 at `cd6df87`:

```text
Camera renderer configuration of both engines: the preset's ``RendererCfg``, the Kit RTX render-mode settings
and the OVRTX render-product hook (``REALM_OVRTX_SETTINGS``, the light draw's ambient term).

Host-importable: :func:`rtx_render_mode_settings`, :func:`ovrtx_product_settings` and :func:`ovrtx_ambient` are
pure; :func:`build_renderer_cfg` / :func:`install_ovrtx_product_settings` import the renderers lazily.
``realm.sim.presets`` re-exports every name.

Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab_physx/renderers/isaac_rtx_renderer_cfg.py:50  IsaacRtxRendererCfg(global_settings=IsaacRtxRendererGlobalSettingsCfg(...))
  isaaclab_ov/renderers/ovrtx_renderer_cfg.py:21          OVRTXRendererCfg(enable_shadows=...)
  isaaclab_newton/renderers/newton_warp_renderer_cfg.py:10 NewtonWarpRendererCfg(enable_shadows=..., enable_textures=...)
```

### `realm/sim/background_plan.py`

`module` (docstring), line 1 at `cd6df87`:

```text
Visual room / HDRI backgrounds as plain values (:mod:`realm.sim.backgrounds` builds the cfgs): background names,
dome intensities, the room-proxy depth, wall layout, room poses and the work light's irradiance balance.
```
