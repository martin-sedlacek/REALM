# Simulation truth

What REALM simulates and scores, checked against the real thing and rule by rule rather than object by object
(plan P8 in [Code-Quality-Plan-2](Code-Quality-Plan-2.md), after "What does RoboDojo really simulate?"). The
standard is plausible, not exact: a row is a finding when a value is one no real object has, when a stage can be
met without doing the task, or when a declared value differs from what the engine steps with. Each section states
the commit it was checked on and the tool that regenerates it. Host checks only read plans and code; GPU checks
are marked as owed.

## Findings, ranked (found on `b1bd7c2`)

Ranked by effect on stage outcomes. The scoring fixes are merged (`93610e6`, geom-score `499e80a`, 2026-11-22). The GPU census (P8.1), computation (P8.3), credit (P8.4.1) and
hand (P8.5) probes ran on 2026-11-20 on `6dd09bf` (results under [Delivery](#delivery-p81-gpu-census-2026-11-20));
rows they confirmed or added say so.

| # | Finding | Status |
|---|---|---|
| S1 | PLACE_INTO tests the container's world box: a block on the table in a corner of a round bowl's box, or the bowl upside down over it, is credited; a 45-degree bowl's box is 1.41x larger | **fixed**, merged `93610e6` ([Scoring package](#scoring-package-s1-s4-s8-merged-93610e6-2026-11-22)): PLACE_INTO reads the target's measured interior in its own frame, upright |
| S2 | No placement stage requires support: PLACE_ONTO credits a cube 1.9 cm above its target; "released" means only "not grasped" | **fixed**, merged `93610e6` ([Scoring package](#scoring-package-s1-s4-s8-merged-93610e6-2026-11-22)): support by the target, at rest relative to it, and a release (no robot link in contact) |
| S3 | GRASP is not "held": pads pressed on top with > 25 % closure count on DROID; the shared engine has no closure term | **confirmed on GPU** (P8.4.1); **fixed**, merged `93610e6` ([Scoring package](#scoring-package-s1-s4-s8-merged-93610e6-2026-11-22)): the shared hands' GRASP needs closure past 25 % (pads pressed on top while closed still count) |
| S4 | LIFT_LARGE measures the box centre: a teaspoon stood on end is "lifted" 8.8 cm | **fixed**, merged `93610e6` ([Scoring package](#scoring-package-s1-s4-s8-merged-93610e6-2026-11-22)): LIFT_* measures the box bottom above its reset height |
| S5 | B-HOBJ changes only mass on 7 of 8 twins; its friction factor is joint friction, never contact friction | **mass side confirmed on GPU** (P8.1): the declared mass and inertia are what both engines step with, built and after reset, on every twin (e.g. marker x2.260, cube x1.264 / x1.768, switch base and rocker x1.586), and the switch's joint stiffness and damping factors are delivered; the friction side stands; for the maintainer |
| S6 | 13 of 17 kinds start all 25 rollouts from one main-object pose | found, for the maintainer |
| S7 | G1D put_banana_into_box VB-POSE cannot plan rollout 9 (PlacementError); the matrix plans rollout 0 only | handled (A46.2): both drivers plan the whole stream first; the cell is "cannot plan 25 rollouts at seed 1234" before any scene, a third outcome; root cause with the maintainer |
| S9 | Planned reset geometry: 69 of 161 shared V-SC cells (seed 1234, 25 rollouts, G1D / YAM / YAM_bimanual) planned an object inside another body by more than 1 mm (conveyor_klt 27 mm into the belt on every rollout; slot fallbacks at a new yaw up to 102 mm; a tilted slot 17 mm into the table). The P8 reset audit (P8.4.2) missed it: it checks stage predicates at reset, not geometry | **fixed** (A51, `vsc-plan-fix`): placement rules plus the reset-geometry audit (`tooling/physics/reset_geometry.py`) at 0 violations over every robot x task x kind (re-checked on the one repo registry after `wrapper-builder`); confirmed on GPU (R4, 2026-11-21: conveyor_klt and stand_mug_upright V-SC on G1D / YAM_bimanual, Newton x5 + PhysX x1, 0 diverged / ejected / off-table, peak object speed <= 0.32 m/s vs 21 m/s before) |
| S8 | The two scorers read different geometry (origin vs box centre) and contact thresholds (0.05 N vs 1 mN) | **fixed**, merged `93610e6` ([Scoring package](#scoring-package-s1-s4-s8-merged-93610e6-2026-11-22)): box centres on both engines, one `CONTACT_FORCE_EPS` = 0.05 N; **remainder fixed**, merged `499e80a` (GPU readout PASS 2026-11-22, `tmp/code-quality/geom-score/readout.md`): both scorers' main / target boxes are the world boxes of the object's own geometry (DROID read the planned extent turned with the body), so support reads the real lowest point and the half-height allowance is gone |
| S10 | DROID's Robotiq 2F-85 linkage folds under fingertip load: franka.usd leaves the inner finger / knuckle joints unlimited, so ~50 N on the open fingertips drove the finger joint to -0.83 rad (limit 0) and the PhysX solver blew the linkage apart (links at 100-630 m/s, nearby objects thrown at 13-73 m/s, the arm parked for joint speed; push probe, 10 / 16 envs on put_banana_into_box). These were A48 row 1's "D launches": they happen with the material table off (72.7 / 46.9 m/s) and the table only moved which env's blow-up hit an object (retracted: "the launches come from the values") | **fixed** (lane `dbisect`): `gripper_linkage_limits` in droid.yaml, authored at spawn. GPU 2026-11-21, push probe 16 envs: PhysX 0 / 16 parked on both tasks (was 10 / 16, 6 / 16), max object speed 3.6 / 0.6 m/s (was 72.7 / 46.9); free open / close stroke unchanged (0..0.787 rad, objects bit-equal); Newton never folds (0 envs, base or fix): its push-probe "ejections" (Status: 25 of 640) are pushed objects at 1.5-4.3 m/s, unchanged by the fix (8 twins x 2 runs: base 24 / 24, fix 22 / 21 of 640; 0 PHYSICS_NAN; banana 1 NaN in 3 base runs, 0 in 3 fix runs, not separable). `droid_realm_usd` (droid.usd, 0..45 deg) folded in 16 / 16 envs on PhysX; with its limits 0 / 16, stroke unchanged. DROID PhysX twin matrix (Default, B-HOBJ, VB-POSE, seed 1234) 24 / 24 pass |
| V1 | One twin object, different friction and restitution per engine; twin furniture and DROID primitives declare none | **confirmed on GPU with the engine values** (P8.1): PhysX / Newton per object below ([Delivery](#delivery-p81-gpu-census-2026-11-20)); effective green block on the breakfast table 0.50 / 1.0, mug on the countertop 0.40 / 1.0 (PhysX averages a pair, MuJoCo takes the larger); bag_of_cookies restitution 0.4 on PhysX, 0 on Newton. **fixed** (maintainer decision 2026-11-22): one material per material class, bound at spawn on every engine, one combine rule `max` ([Object materials](#object-materials-one-rule-every-engine)); GPU 2026-11-22: every twin object, its scenery and the shared table deliver the declared material on both engines (census, 0 material rows), cube and mug incline onsets match across engines |
| V8 | Shared-robot twins: the twin's surface replaces the shared table and binds no material, so the table's declared `TABLE_MATERIAL_PAD_COMBINE` (0.9 / 0.7, combine `min`) never reaches the engine: PhysX steps the scene default 0.5 / 0.5 `average`, Newton 1.0 (G1D, YAM, YAM_bimanual, YAM_crank_bimanual, both presets; 96-102 mismatch rows per robot, preset and field) | **new** (P8.1, 2026-11-20); the builder is wrong, not the declaration: a twin-builder fix is prepared as a package row (it moves shared-robot twin results) |
| V2 | Twin primitive cubes all 50 g (`DEFAULT_PRIMITIVE_MASS`), bypassing the mass rule | **fixed** (2026-11-22, branch `declared-values`): every primitive goes through the mass rule (class from `primitive.material`, its hint, else plastic; solid volume); green blocks 50 -> 18.9 g, ticket 4.9 g, dice 87.5 g ([masses](#fixed-2026-11-22-v2-v4)); GPU: engines deliver 18.9 g on both presets (delivery census), twin slice DROID / G1D x 4 primitive tasks pass both engines |
| V3 | YAM gripper 100 N per finger against the SDK's 50 N | **fixed** (2026-11-22, `declared-values`): `finger_effort` 50; delivered 50 N on every YAM finger joint, both engines (delivery census). Squeeze not measured: `hand_probe.py` drives DROID only; with finger kp 2000 the PD force reaches the cap only on objects wider than ~5 cm |
| V4 | part_to_blue_container's main object 2.66 kg (default-class fallback); foam balls at 2,650 kg/m^3 | **fixed** (2026-11-22, `declared-values`): the default class is 3 mm walls at 1000 kg/m^3, never a solid (part 0.53 kg, gym shoe 0.16 kg; nothing above `MASS_CLIP_KG`); balls weighed by the rule, plastic 0.124 g. Every mass that moved: [table](#fixed-2026-11-22-v2-v4) |
| V5 | YAM joint3 range, joints 4-6 torque, no velocity limit authored | **fixed** (2026-11-22, `declared-values`): joint3 [0, 3.142] authored at spawn, joints 4-6 7 N m, joints 1-3 5.4 rad/s (joints 4-6: no source, engine default); delivered on both engines (census); YAM / YAM_bimanual / YAM_crank_bimanual twin slice (48/48) and `tests/test_yam_smoke.py` (every joint column moves) pass both engines. **Correction to the prepared package `c6769e0`:** its single arm actuator with a partial `joint_velocity_limit` dict delivered **0 rad/s on joints 4-6** on both engines (census; the smoke fails on joint4, the hold-only twin matrix passes); joints 4-6 now sit in a group that passes no velocity limit |
| V6 | ~~Planner has no mass for 11 native assets~~ **retracted** (2026-11-20): 10 of the 11 were stored under `realm_procedural/<name>`, the census looked them up by the bare directory name; `orange/wholec01` is not installed (Status). The switch was not stored, and articulated objects kept authored mass while the planner assumed the rule | retracted in part; the rest fixed (A42.4: planner reads the authored masses the spawn keeps, custom repo assets stored; no plan hash moves) |
| V7 | 14-15 of 1,000 DROID episodes (FR3 labs) exceed the simulated Panda's joint 6 | found, for the maintainer |

## Values (P8.2)

Checked on `b1bd7c2` (main) with the census tool at `P8host-a`; host only, nothing simulated. Tool:
`tooling/physics/value_census.py` (`objects`, `robots`, `replay`), rules under `tests/test_value_census.py`.
Full outputs and the read-only evidence scripts: `tmp/code-quality/p8/p8_2_*` in the main checkout.

### Object masses and densities

Scope: every active twin task x 17 kinds x seeds 0 / 1234 / 2026 on the DROID planner, 8 rollouts per wave (the
shared robots spawn the same twin objects through the same object path), and every native shared task (76) x 17
kinds x the same seeds, planned for `YAM_bimanual`; V-SC pools, distractors and pour balls included; static scenery
has no mass and is left out. 3,372 distinct (body, preset, scale, hint) rows. Masses are what the spawn gives:
the mass rule (`realm/assets/mass_rule.py`) on the facts `realm/config/objects/plan_masses.yaml` stores per asset,
with PhysX's SimReady package in place of a registry stand-in where one ships (the `catalogue/` entries of
`tests/golden/collider_snapshot.json`), or the constant a spawn path authors instead. Density is mass over the
volume the rule weighs (an open mesh's walls at the class wall thickness, a closed mesh, the hull of filled goods,
a primitive's solid); the envelope density (mass over the hull) is listed beside it in the full table, because an
empty carton is 18 kg/m^3 over its hull and 700 over its walls.

| Flag (unique rows) | Count | What |
|---|---|---|
| density outside 30-12,000 kg/m^3 | 0 | By material volume. Over the envelope, 51 rows are under 30: open cartons, a basket, a cup lid; all hollow |
| mass above `MASS_CLIP_KG` (2 kg) | 1 | Native `BIMANUAL/part_to_blue_container` main `part` (flanged stand-in): 2.66 kg, the rule's default class (1000 kg/m^3) over a solid 2.7 L body; its authored `OPEN_BOX_MASS` 0.25 kg is outside the band and dropped |
| mass below 2 g | 64 | Foam balls 0.3 g (all pour tasks); welded sub-bodies (water-bottle cap 1.5 g, coffee-cup lid 1.9 g) that spawn as part of one body; sugar packet 1.0 g; pen cap 1.5 g; cork 1.1 g. B-HOBJ takes the cork to 0.43-3.1 g |
| fallback constant | 85 | Table below |
| unmeasured on the host | 230 | 11 native registry assets `plan_masses.yaml` does not store (`realm_procedural/*`, `orange/wholec01`, `table_lamp/bhdxug`) and the articulated `realm_switch`; their spawn masses come from the stage. Measured once with usd-core for this page: `p8_2_unmeasured_masses.json` |

Masses from a constant instead of the rule (`fallback`), by constant:

| Constant | Where it is authored | Bodies | Examples (mass, density) |
|---|---|---|---|
| `DEFAULT_PRIMITIVE_MASS` = 0.05 kg | `realm/sim/layout.py` (DROID primitive spawner, both engines) | 8 twin objects | `put_green_block_into_bowl` **main** cube and `stack_cubes` cube2-4 (0.05 kg, 1,852 kg/m^3); `rotate_marker` ticket (0.05 kg, **6,250 kg/m^3**); `rotate_mug` tea bag (0.05 kg; a real one is 2-3 g); `put_banana_into_box` toy dice (400 kg/m^3) |
| `DENSITY` = 450 kg/m^3 | `realm/sim/assets.py` (shared stand-in cylinders, spheres, cubes without a mass) | 39 native objects | plates (95 g), blocks, GRASP_BENCH cubes / cylinder / sphere, coins (4.5 g), mats |
| a primitive's own `mass` | task YAML (`asset.mass`) | 12 | SPECIALIST lego bricks 2.3 g (401 kg/m^3) |
| `OPEN_BOX_MASS` = 0.25 kg | `realm/sim/assets.py`, kept by the rule within its band | 2 | `G1D_DATA/sort_cubes_cylinders` cardboard box, `BIMANUAL/store_coins` piggy bank |
| registry `mass` | the registry row then; the task object's `asset.mass` since 2026-11-21 | 1 asset | `klt/green` (now `realm_small_klt`) crate 0.4 kg |
| `BALL_MASS` = 0.3 g | `realm/sim/solids.py` | pour tasks | foam ball, radius 3 mm: **2,650 kg/m^3**, the density of glass; foam is 30-100 |
| rule default class (1000 kg/m^3) | `mass_rule.DEFAULT_CLASS` (no material word, no hint class) | 3 assets | `part` 2.66 kg (above), `digital_camera/nikon` 59 g, `pitcher/bbewjo` 0.41 kg |
| asset's authored mass (articulated) | the asset; `colliders.author.apply_collider_rules` skips the rule for an active joint | 1 | `realm_switch` (push_switch): base 0.25 kg, rocker 20 g |

**Correction (2026-11-20, branch `p8-values`, A42.4).** The 230 unmeasured rows above overstated the planner's
gap. Ten of the eleven native registry assets (the nine `realm_procedural/*` and `table_lamp/bhdxug`) are stored in
`plan_masses.yaml` under their profile key (`realm_procedural/<name>`); the census looked them up by the bare
directory name. `orange/wholec01` is not under the shared asset root (an install gap, see Status), and
`realm_switch` was not stored (the catalogue's `custom` repo assets were not measured; `plan_masses.py` now
measures them). With the lookup fixed, 16 rows stay unmeasured: `orange/wholec01` (14) and `table_lamp/bhdxug`
(2; articulated with no authored mass, so each engine's default density applies). The planner now reads an
articulated object's authored masses, as the spawn keeps them (`masses.plan_mass` / `authored_mass`):
`realm_switch` plans 0.27 kg (base 0.25 + rocker 0.02), not the rule's 0.115. No plan hash moves (2,040 cells,
three seeds). Default-class rows rise from 9 to 23 once the procedural assets are weighed (dental floss, ticket,
gym shoe, beside the camera, pitcher and `part`).

**Update (2026-11-21, branch `wrapper-builder`).** Registry wrappers are now built from their registry entry
(Status, "Registry wrappers are built"), so `orange/wholec01` is measured: 0.59 kg in `plan_masses.yaml`. The
same regeneration corrected the three pens' plan masses (glass -> plastic, 0.097 / 0.062 -> 0.039 / 0.020 kg), which
had been measured on a frosted-glass override that spawn removes before weighing.

Same plan, two engines: a twin stand-in weighs the same on both presets within the rule (the hint is shared, the
facts differ by package), so no twin main or target object differs by more than 10 % between PhysX and Newton.

#### Fixed 2026-11-22 (V2, V4)

**Branch `declared-values`.** No spawn path authors a mass constant any more except
an object's own data (`asset.mass`, a primitive's `mass_kg`, kept by the rule within its band). A DROID primitive
is weighed by the rule as a closed solid of the class its task entry (`primitive.material`) or its hint names,
else the declared `PRIMITIVE_DEFAULT_CLASS` (plastic); the pour balls by `rubric.ball_material`, else
`BALL_DEFAULT_CLASS` (plastic, 0.12 g; foam at 50 kg/m^3 would give 6 mg). The rule's default class (no material
binding, no hint class) is now 3 mm walls at 1000 kg/m^3 (`sheet`), never a solid at water density, so it cannot
weigh an unclassified closed body at kilograms. Every spawned mass that moves (value census at seed 1234, both
presets, `e76f79e` -> `declared-values`, `tmp/code-quality/declared-values/mass_moves.txt`; plans unchanged):

| Object | Before | After |
|---|---|---|
| twin `put_green_block_into_bowl` cube, `stack_cubes` cube2-4 (3 cm green blocks) | 50 g | 18.9 g (wood) |
| twin `put_banana_into_box` toy dice x2 | 50 g | 87.5 g (wood: "block") |
| twin `rotate_marker` ticket | 50 g | 4.9 g (paper) |
| twin `rotate_mug` tea bag (a 5 x 4 x 3 cm "white block") | 50 g | 42 g (wood) |
| pour balls (4 pour tasks) | 0.3 g (2,650 kg/m^3) | 0.124 g (plastic) |
| `BIMANUAL/part_to_blue_container` part | 2.66 kg | 0.53 kg (default class, walls) |
| `G1_ST/flower_in_vase` gym shoe | 0.70 kg | 0.16 kg (default class, walls) |
| registry `realm_ticket` wherever it spawns (ticket, V-SC stand-ins) | 3.2-25 g by hint | 1.44 g (paper, authored kept) |
| registry camera (`realm_camera_compact_nikon`) | 44-87 g | 33-64 g (plastic) |
| registry pitcher (`palatial_d00618_pitcher`) | 0.15-0.62 kg by hint | 0.24 kg (plastic) |
| registry dental floss | 30-32 g | 35 g (plastic) |

Default-class rows 14 -> 2 (part, gym shoe); rows above `MASS_CLIP_KG` 1 -> 0. A V-SC stand-in now weighs what
its asset's category says, not the substituted name (a "table knife" drawn as the ticket is paper, 1.44 g).
Side effect: `computation_probe --as_box` authors the object's plan mass on a solid box of its extent, and the rule
keeps it only within its band, so a hollow object's box spawns at the solid's mass; the probe now reports the mass
the box spawns with.

### Object materials: one rule, every engine

Branch `material-unify` (maintainer decision 2026-11-22: unify object materials across PhysX, Newton and Steel,
no object-specific code or values). `realm/assets/contact_material.py`:

- **Class by rule**, on the host, from data in `realm/config/objects/`, the same classification as the mass rule:
  (0) a contact override noun (`contact_classes.yaml` `override_classes`, nouns only, checked first: `block` wood,
  so a colour word is not read as a fruit; toy `brick` and `test tube rack` plastic; `mug tree` wood; `soccer ball` /
  `golf ball` rubber; the mass rule never reads that file, so no mass moves), (1) the material the asset's bindings name (`plan_masses.yaml` groups; the group with the most collider
  surface; a family word such as `metal` refined by the hint), (2) else the class the hint names
  (`mass_rule.hint_class`: material word, then category noun; the contents override is skipped, a can's surface is
  its can), (3) else a contact noun (`realm/config/objects/contact_classes.yaml`: furniture, and nouns the mass rule
  weighs by their contents), (4) else `unknown`. Every object-list row, catalogue package, twin stage object and
  task object resolves (`tests/test_contact_material.py`); only task primitives named by shape alone (`cube`,
  `obj`, ...) take `unknown`. A registry stand-in and the SimReady package PhysX spawns in its place resolve to
  the same class (41 / 41 rows with both facts).
- **Applied at spawn the same way on every engine**: `realm.sim.materials.bind_material` binds the class material
  on every enabled collider (`physics` purpose, `strongerThanDescendants`) after the collider rules, in the runtime
  stage only (the support path of D10): DROID objects and fixed scenery (`objects.object_cfg`, articulated objects
  too), the DROID desk, shared-engine objects (`shared_scene.object_spawn_cfg`) and primitive stand-ins. It
  replaces the wrappers' blanket 1.0 / 0.8 and the SimReady packages' own bindings; neither file is edited.
- **One coefficient, restitution 0, combine `max`** on friction and restitution: MuJoCo has one sliding coefficient
  and Newton's USD import reads the dynamic one, so static = dynamic; MuJoCo(-Warp) combines a pair by the larger
  coefficient and has no per-pair average, so PhysX is set to `max` (`physxMaterial:frictionCombineMode`; PhysX
  resolves mixed modes by priority, and `max` is the highest); MuJoCo steps no restitution coefficient, so any
  other restitution would bounce on PhysX only. Under `max` a pair steps with the larger coefficient: an object on
  a wooden table steps with at least the table's 0.4.
- **Supports keep their declared coefficient** under the same rule: the shared table `TABLE_MATERIAL_PAD_COMBINE`
  0.7 (was 0.9 / 0.7 `min`; 0.7 is the dynamic value Newton already stepped), `TABLE_MATERIAL` 0.6, the conveyor
  0.9. DROID twin furniture, which declared none, takes its class (tables, counters, cabinets, chairs: wood).
- **Shared gripper pads** (robot material, moved because the combine rule changed): one coefficient
  `step_rules.pad_mu(pad_combine)` = 2.0 on both engines with `max` (PhysX stepped 3.0 averaged with the prop,
  Newton 2.0); against the table both now step 2.0 (PhysX was `min` 0.9).

| Class | mu | Source |
|---|---|---|
| steel, aluminium | 0.4 | wood on clean metal 0.2-0.6 ([Engineering ToolBox](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html)) |
| glass | 0.5 | glass on metal 0.5-0.7 (Engineering ToolBox; no glass-on-wood row) |
| ceramic | 0.5 | no row: a glazed surface takes the glass value |
| plastic | 0.35 | polystyrene on steel 0.3-0.35 (Engineering ToolBox) |
| rubber | 0.7 | rubber on cardboard 0.5-0.8, on dry concrete 0.6-0.85 (Engineering ToolBox) |
| foam | 0.7 | no row: the rubber value |
| wood | 0.4 | wood on clean wood 0.25-0.5 (Engineering ToolBox) |
| cork | 0.4 | no row: the wood value |
| paper | 0.2 | paper on cast iron 0.20 (Engineering ToolBox) |
| fabric | 0.35 | leather on wood 0.3-0.4 (Engineering ToolBox) |
| produce | 0.3 | fruit on plywood 0.28-0.33 ([Ghasemi et al., Table 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC3550880/table/Tab6)) |
| baked, food | 0.3 | no row: the produce value |
| wax | 0.35 | no row: the plastic value |
| stone | 0.6 | wood on brick 0.6, on concrete 0.62 (Engineering ToolBox) |
| unknown | 0.4 | no material known |

Twin examples (effective pair on the twin table, both engines): teaspoon steel 0.4 (was PhysX 0.31 / Newton 1.0),
mug ceramic 0.5, banana produce 0.3 -> table 0.4, bag_of_cookies plastic -> 0.4 with restitution 0 (was 0.4 on
PhysX).

GPU check (holder 313167, tree `cc8bbd5`, `tmp/code-quality/lanes/material-unify/runs_cc8bbd5/`):

- Delivery census, DROID and G1D x 8 twins x both presets (30 dumps, plans equal to the twin matrix's): no
  friction, restitution or combine row on either engine; every object, its scenery, the DROID desk and the shared
  table step what is declared (PhysX tensor material equals the binding on 925 object shapes; Newton's model and
  MuJoCo-Warp `geom_friction` the same), shared pads 2.0 / `max` on both.
- Incline (`computation_probe` tiltramp 0 -> 45 deg in 6 s, 16 envs, 2 mm onset; expected tan = the pair's
  larger coefficient): cube 0.43 / 0.42 (PhysX / Newton; both twins, declared 0.4), mug 0.53 / 0.53 (0.5), banana
  0.25 / 0.42 (0.4) and 0.42 on PhysX with the wrapper's hulls (`REALM_SHIPPED_ASSETS=off`): the shipped SDF
  collider, not the material; teaspoon 0.32 / 0.44 (0.4), 0.31 on PhysX with the wrapper's hulls too, and 0.31
  on main with a different material: a PhysX contact effect on the thin 18 g spoon, open.
- Twin matrix DROID + G1D x {pick_spoon, rotate_mug, put_banana_into_box, stack_cubes}, Default, seed 1234, same
  plans: PhysX 8 / 8, Newton 8 / 8 pass.

Engine-specific exceptions (the only place one is recorded):

| Engine | What differs | Why |
|---|---|---|
| PhysX | `physxMaterial:frictionCombineMode` / `restitutionCombineMode` = `max` authored on every REALM material | PhysX's default is `average`; `max` is MuJoCo's rule |
| Newton / MuJoCo-Warp | reads one coefficient (`dynamicFriction`) and no combine mode; restitution unused | the solver's model; REALM declares static = dynamic and restitution 0 so nothing is lost |
| Steel (`steel-port`) | combine modes are solver options (`friction_combine`, `restitution_combine`, default `average`), not read from USD | must be passed as `max` in `STEEL_OPTIONS` (owed on `steel-port`) |

**Every other shape: one declared default** (branch `material-defaults`): `contact_material.DEFAULT_MU` 1.0
(Newton's default shape coefficient, which Newton already stepped on these), restitution 0, `max`, on every
collider that has no declared material: robot links and the DROID Robotiq pads (REALM declares no DROID pad
friction; the shared robots' pads keep `pad_mu` 2.0), bound at the robot spawn on both engines
(`realm.sim.materials.bind_default_material`, `articulation.robot_spawner`, `shared_backend.with_default_material`);
and the ground planes (DROID `GroundPlaneCfg`, the shared floor and its per-env box), through their
`physics_material`. Disabled colliders, colliders with only a render binding (`ComputeBoundMaterial("physics")`
falls back to it: the Robotiq knuckles, the flange coupler, G1D's arm meshes) and a collection holder's meshes
(PhysX reads the meshes' own binding) are bound too. Before: PhysX stepped its scene default 0.5 `average` on
all of them, Newton 1.0 (DROID ground 0.5).

GPU (holder 313167, `tmp/code-quality/lanes/material-unify/`): hand probe (DROID, 4 envs, close then carry), pads'
normal force / object height after the lift:

| cell | main `c8f6ef4` | `material-unify` `e76f79e` | defaults `dfed165` |
|---|---|---|---|
| cube, PhysX | - | 64 N, carried | 66 N, carried |
| cube, Newton | - | 62 N, carried | 62 N, carried |
| water bottle, PhysX | 62 N, **dropped at the lift** | 65 N, **dropped** | 115 N, carried (11-13 cm up, held 5 s) |
| water bottle, Newton | 70 N, carried | 70 N, carried | 70 N, carried |

The PhysX bottle drop is older than the material work (main drops it); the default pad coefficient 1.0 fixes it.
The PhysX squeeze on the bottle reaches 115 N (Newton 70 N). **Corrected 2026-11-22 (from
the same runs):** "the gripper closes further once the pads hold" is wrong; `finger_joint` ends at 0.371 rad on PhysX
and 0.369 on Newton. Pads per N m of drive torque are 16-17.5 in every unsaturated or Newton row (cube 3.5 N m both
engines, bottle 4 N m Newton) and 16.3 for the PhysX bottle only against the unclamped PD law (17 x (0.785 - 0.371) =
7.0 N m): the blocked PhysX drive delivered the PD law past the declared 4 N m it reads back (`probe_summary hand`'s
"drive at end" line; the hand probe's `gripper_torque` is Isaac Lab's clipped telemetry, 4.0 on both). Maintainer decision 2026-11-22: DROID keeps this drive (17 N m/rad, 4 N m in `droid.yaml`) and the engines may
deliver different squeezes. Tried and reverted the same day (GPU 313983, `tmp/code-quality/bigbatch/contact-force/`):
the asset's own drive (171.9 N m/rad, 26 N m) with the target held within effort / stiffness gave bottle 403 / 435 N
(PhysX / Newton) but cube 139 / 328 N; asking the full 26 N m on every blocked close gave bottle 433 / 435 N, but
PhysX squeezed the 19 g cube out of the fingers and Newton's free close went 0.021 rad past the joint limit.
Delivered (8ab926d, pad total): bottle PhysX 115 N / Newton 70 N, cube PhysX 61 N / Newton 59 N (64 / 62 N on e76f79e). The
final tree (`8ab926d`, after main's primitive masses) repeats every row (cube 18.9 g now: 61 / 59 N, carried).
Census on `8ab926d`, DROID and G1D x 8 twins x both engines (30 dumps): no friction, restitution or combine row;
robot links, pads and ground step 1.0 `max` on both engines (G1D pads 2.0), DROID's 20 robot shapes included.

A primitive takes the class its mass is weighed with (`primitive.material` in the task entry, else its hint, else
`mass_rule.PRIMITIVE_DEFAULT_CLASS`), so no task object lands in `unknown`.

### Friction pairs in use (before `material-unify`)

Authored on the assets (read with usd-core, before REALM's spawn rules; P8.1 reads back what each engine steps with):

| What | Static / dynamic / restitution | Source |
|---|---|---|
| Registry wrappers (Newton spawns these for every twin object; native registry objects on both) | 1.0 / 0.8 / 0.0 on every collider (99 assets) | wrapper `PhysicsMaterial` |
| Shared stand-ins and generated open boxes | 1.0 / 0.8 / 0.0 | `realm.sim.assets.MATERIAL` |
| SimReady packages (PhysX spawns these for twin stand-ins and catalogue objects) | per material class, below | the package's materials |
| Twin furniture (tables, counters, cabinets) and the DROID desk column | none authored on the furniture (engine default); desk `desk_a01` 0.4 / 0.4 / 0.4 | asset |
| Shared table | 0.9 / 0.7, combine `min` (with `pad_combine` > 0, the default) else 0.8 / 0.6 | `realm/sim/shared_scene.py` |
| Shared gripper pads | 3.0 averaged with the prop (PhysX `average`); Newton `0.5 x (3.0 + 1.0)` = 2.0 | `PlanKnobs.pad_combine`, `step_rules.newton_pad_mu` |

SimReady materials by class (static / dynamic / restitution: number of packages):

| Class | Values in use |
|---|---|
| plastic | 0.4 / 0.4 / 0.4: 67; 0.5 / 0.45 / 0.12: 3; 0.7 / 0.7 / 0.4: 1 |
| metal (steel, aluminium, family) | 0.3 / 0.3 / 0.1: 36; 0.61 / 0.47 / 0.1: 13; 0.5 / 0.4 / 0.15: 9 |
| glass | 0.4 / 0.4 / 0.05: 18 |
| ceramic | 0.35 / 0.3 / 0.05: 18; 0.6 / 0.5 / 0.05: 4 |
| wood | 0.5 / 0.5 / 0.4: 8 |
| paper / cardboard | 0.7 / 0.7 / 0.4: 14; 0.5 / 0.45 / 0.12: 7 |
| rubber | 0.8 / 0.8 / 0.8: 3 |
| foam | 0.7 / 0.6 / 0.7: 4 |
| food | 0.45 / 0.4 / 0.4: 25; 0.55 / 0.5 / 0.1: 7; 0.4 / 0.35 / 0.5: 6; 0.65 / 0.6 / 0.2: 6 |

Proposal only (not applied): one static coefficient per class for an object on a dry wooden or laminate table.

| Class | Proposed mu_s | Source |
|---|---|---|
| plastic | 0.35 | polystyrene on steel 0.3-0.35, polystyrene on polystyrene 0.5 ([Engineering ToolBox](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html)); the RoboDojo post argues about 0.3 |
| wood | 0.4 | wood on clean wood 0.25-0.5 (Engineering ToolBox) |
| metal | 0.4 | wood on clean metal 0.2-0.6 (Engineering ToolBox) |
| glass | 0.5 | glass on metal 0.5-0.7 (Engineering ToolBox; no glass-on-wood row) |
| rubber | 0.7 | rubber on cardboard 0.5-0.8, on dry concrete 0.6-0.85 (Engineering ToolBox) |
| ceramic | open | no published ceramic-on-wood value found |
| cardboard | open | no cardboard-on-wood value found (rubber on cardboard 0.5-0.8 is the other surface) |
| paper | 0.2 | paper on cast iron 0.20 (Engineering ToolBox) |
| food | 0.3 | fruit on plywood 0.28-0.33 ([Ghasemi et al., myrtle, Table 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC3550880/table/Tab6)) |

### Robot joint limits against the published numbers

Simulated: the robot asset's USD joints (read with usd-core, `p8_2_robot_usd_limits.json`) overridden by the actuator
configuration the spawn applies. Flagged: a simulated range or limit wider than the published one (position: any;
effort and velocity: by more than 10 %).

| Robot | Joint | Simulated | Published | Source | Wider? |
|---|---|---|---|---|---|
| DROID (Franka Panda) | q1-q7 position, velocity, effort | [-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973] rad; 2.175 / 2.61 rad/s; 87 / 12 N m | identical | [Franka FER limits](https://raw.githubusercontent.com/frankaemika/docs/master/source/control-parameters-joint-fer.csv) | no |
| YAM | joint1 | [-2.618, 3.054] rad, 28 N m | [-2.618, 3.142] rad; DM4340 peak 27 N m | [i2rt yam.xml](https://raw.githubusercontent.com/i2rt-robotics/i2rt/main/i2rt/robot_models/arm/yam/v1/yam.xml), [motors](https://raw.githubusercontent.com/i2rt-robotics/i2rt/main/i2rt/robots/config/yam_v1.yml), [DM-J4340](https://openelab.com/products/damiao-brushless-servo-dm-j4340) | no (narrower) |
| YAM | joint2 | [0, 3.665] rad, 28 N m | [0, 3.665] rad, 27 N m | same | no |
| YAM | joint3 | [0, 3.142] rad (`profiles.yaml joint_limits`, authored at spawn; the USDs keep [0, 3.665]), 28 N m | [0, 3.142] rad, 27 N m | same | no (V5 fixed; was +0.52 rad) |
| YAM | joint4 | [-1.571, 1.571] rad, 7 N m (V5 fixed; was 10) | [-1.693, 1.571] rad; DM4310 peak 7 N m | same, [DM-J4310](https://aifitlab.com/collections/damiao/products/damiao-dm-j4310-2ec-v1-1-servo-motor) | no (narrower) |
| YAM | joint5, joint6 | [-1.571, 1.571], [-2.094, 2.094] rad, 7 N m (V5 fixed; was 10) | same ranges, 7 N m | same | no |
| YAM | all arm joints, velocity | joints 1-3 5.4 rad/s (`profiles.yaml arm_velocity`); joints 4-6 not authored (no DM4310 speed in the sources: the engine's default) | not published; DM4340 no-load 52 rpm at 24 V (5.4 rad/s), 100 rpm at 48 V | DM-J4340 listing | joints 1-3 no; joints 4-6 unbounded (no source) |
| G1D | shoulders, elbow, wrist roll | ranges as below; 37 rad/s, 25 N m | Unitree's G1 URDF: same | [unitree_ros g1_29dof.urdf](https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/g1_description/g1_29dof.urdf) | no |
| G1D | wrist pitch / yaw | [-1.614, 1.614] rad, 22 rad/s, 5 N m | +-92.5 deg = +-1.614 rad; URDF 22 rad/s, 5 N m | [unitree.com/g1](https://www.unitree.com/g1), URDF | no |
| G1D | torso (waist) yaw | [-2.705, 2.705] rad | Z +-155 deg = +-2.705 rad | unitree.com/g1 | no |
| G1 (`g1s.usd`, parked) | wrist pitch / yaw | 27 rad/s, **13.4 N m** | 22 rad/s, 5 N m | URDF | **effort 2.7x, velocity 1.23x** |
| G1_unitree (parked) | arms | USD ranges x `soft_limits` 0.9 | URDF | URDF | no (narrower) |
| G1_unitree (parked) | waist yaw | +-2.356 rad, **1000 N m** (`waist_effort`, a held joint) | 88 N m | URDF | **effort 11x** (holds the waist still) |

Grippers:

| Gripper | Simulated stroke / speed / force | Published | Source | Wider? |
|---|---|---|---|---|
| Robotiq 2F-85 (DROID) | `finger_joint` 0-0.7854 rad commanded (asset limit 0.8203); 1.6 rad/s (full stroke 0.49 s); 4 N m at the knuckle, about 40 N at the pads (`droid.yaml`) | 85 mm; 20-150 mm/s (full stroke 0.57-4.3 s); 20-235 N | [Robotiq product sheet](https://blog.robotiq.com/hubfs/Product-sheets/Adaptive%20Grippers/Product-sheet-Adaptive-Grippers-EN.pdf) | speed 1.16x the fastest close; force inside the range; measured free close (R2.4, 2026-11-28, both presets): 166-170 mm/s over 10-90 % of the stroke, peak 179-183 mm/s, 81-83 mm in 0.47 s to 95 %, i.e. 1.11-1.13x the sheet's fastest; stated, the drive is kept |
| Unitree Dex1-1 (G1D, G1) | per finger -0.020-0.0245 m (89 mm total); 0.14 m/s per finger; 40 N per finger (`PlanKnobs.finger_effort`) | 90 mm; 50-375 mm/s; 5-120 N; full stroke 0.24 s | [unitree.com/Dex1-1](https://www.unitree.com/Dex1-1/) (force and speed as resellers list them) | no |
| Unitree Dex1-1 (G1_unitree, parked) | same stroke; 0.22 m/s; **200 N per finger** (USD drive, not overridden) | 5-120 N | same | **force 1.7x** |
| i2rt YAM linear | per finger 0-0.0475 m; 0.16 m/s; 50 N per finger (`profiles.yaml finger_effort`; V3 fixed, was 100) | 0.04695 m per finger; the SDK limits the gripper to 50 N | [i2rt yam.xml](https://raw.githubusercontent.com/i2rt-robotics/i2rt/main/i2rt/robot_models/arm/yam/v1/yam.xml), [get_robot.py `limit_gripper_force=50.0`](https://raw.githubusercontent.com/i2rt-robotics/i2rt/main/i2rt/robots/get_robot.py) | no (was 2x) |

### Depenetration cap on twin objects (R2.7, measured 2026-11-28; not applied)

Spawned twin objects carry no `max_depenetration_velocity` (only REALM's own bodies do, `realm/sim/assets.py:43`);
the 2026-11-21 decision keeps it so. Its measured cost, with the probe's cap of 1 m/s on every twin object
(`rest_credit_probe.py --probe_depen_cap 1.0`, PhysX, same-cell repeats bit-identical without it):

| Cell | Without cap | With cap |
|---|---|---|
| push, Default, put_banana_into_box, 16 envs (6a992e6c / 0ebec0e8) | reference | object paths move 3-90 cm in every env, arm joints up to 0.72 rad, 1/16 stage flips (env 9 loses a GRASP the push probe should not earn) |
| hold, SB-VRB, seed 2026, put_banana_into_box, 16 envs | env 9: orange and tray ejected at the warm-up (the orange, planned 19.9 mm above the tray, fell into the tray's SDF floor in the drop settle; the earlier "spawned 13 mm into the tray" reading is retracted, R2.3) | no ejection; 0 stage flips; 11/16 envs within 0.5 mm, 4 others 1.8 mm-0.11 m |

So the cap is not neutral on contact-rich cells. The step-0 ejection is fixed by the rider-placement rule (R2.3),
not by the cap.

### Thin-floor placement receivers

PhysX only; applied 2026-11-29, maintainer: "Yes, X = 7 mm". Evidence: the 2026-11-29 drop series, `tooling/physics/drop_probe.py`, summarised in `tmp/code-quality/r15/lane_tables/drop/qr_ar43.md`.

**What it fixes.** On PhysX, an object released over a placement target whose floor or wall is a few millimetres thick can end below the floor or be flung, at about 4 m/s.
- It happens in bands set by the landing phase: where in the 1/120 s physics step the object first enters the contact shell. Its rate rises as (thickness + shell) / (impact speed × dt) falls below about 1.4.
- **put_banana_into_box's own box:** 91/264 severe over releases at 5–135 mm, at rest, in 1 mm steps.
- **The R5.3 reference** releases about 150 mm above that floor.
- Newton is clean on the same cells.

**Rule** (`realm/sim/colliders/thin_floor.py`; at spawn, `realm.sim.spawn_normalize.apply_thin_floor_rule`):
- A placement target (role "target") whose spawned collider measures thinner than **X = 7 mm** gets receiver contact offset = V_REF × dt − thickness + **2.5 mm**, never lowered.
- **Thickness:** the thinner of the central floor's median and the walls at mid height.
- **V_REF:** √(2 g · 0.15 m) = **1.716 m/s**.
- **dt:** the scene's physics step.
- No cap and no per-receiver value. The box (1.76 mm) gets 15.04 mm.
- Only the receiver is written. PhysX contacts at the sum of both shapes' offsets, so no object changes.
- Newton measures the same and writes nothing.
- Plans are unchanged. The Default cells that change are put_banana_into_box (box) and put_green_block_into_bowl (bowl, 6.49 mm).

**Effect** (PhysX, severe over 5–135 mm, shipped → rule):

| target | shipped | rule |
|---|---|---|
| box (1.76 mm) | 91/264 | 0/262 (spawn path) |
| SB-VRB big plate (0.71 mm) | 34/262 | 0 |
| bowl_f01 (2.49 mm) | 6/393 | 0 |
| bowl_g01 (2.77 mm) | 48/393 | 0 |
| mug_c01 (2.42 mm) | 0 | 0 |
| bowl_i01 (4.24 mm) | 23/393 | 0 |
| plate (4.78 mm) | 5/393 | 0 |
| bowl_d01 (6.49 mm) | 8/393 | 0 |

The remainders are in [Known issues](Known-Issues.md): the SB-VRB plastic tray (50/262), the pick_spoon tray with the banana (4/131), and the 7.8 / 8.0 mm receivers above X.

**Wall slides** (the object thrown along the floor into the wall, 0.25–1.0 m/s, 4 s): never worse than shipped on the box (131 envs per row), the big plate, bowl_g01 and bowl_d01. Nothing goes through a floor or wall.
- A 5 mm margin (box 17.5 mm) failed the box slide in 7/16 envs, with the banana at rest and the box thrown at the same step; the cause is open. That is why the margin is 2.5 mm.

**Scoring:** the larger shell carries no force and fires no predicate. Held 5 / 10 mm over the floor and beside the wall, and a hand hovering 5.6 mm over the wall: TOUCH, GRASP and sensor support never fire, and forces read 0 N, identical to shipped.

**Cost:**
- no measurable step time: put_banana V-SC, 10 objects per env, 0.195 s vs 0.183 s per control step;
- fewer contacts under the rule: at most 994 vs 1,681, patches 206 vs 750;
- no buffer or overflow warning;
- builds take a few seconds longer for the collider read.

**Rejected:** 240 Hz substeps, the box as convex decomposition, SDF resolution 512 / 1024, SDF margin, depenetration cap 5.0, and CCD (bit-identical to shipped). None clears the failures, and 240 Hz costs 41 % in step time.

### Real DROID episodes against the simulated limits

The EE-control replay uses DROID 1.0.1 episodes 0, 1, 3 and 7, read from `/mnt/datasets/lerobot/droid_1.0.1`
(LeRobot v2.1 parquet; `tmp/replay_real/datasets.py` in the main checkout). Simulated limits: the Franka FER limits
above. `action.joint_velocity` in this dataset is normalised (max 1.0), not rad/s, so velocity is not compared.

| Episodes | Channel | Frames outside a limit | Smallest margin |
|---|---|---|---|
| 0, 1, 3, 7 (the replay) | recorded state and commanded position | 0 of 988 | q4 lower: 0.43 rad commanded (0.47 recorded); q6 upper 0.81 rad |
| 0-999 (chunk-000, context) | recorded state | 1,801 frames in 14 episodes, all q6 above 3.7525 (up to 4.25 rad) | other joints: q7 lower, 0.15 rad |
| 0-999 | commanded position | 1,844 frames in 15 episodes, q6 up to 4.38 rad | other joints: q7 lower, 0.009 rad |

Q6 up to 4.38 rad is inside the Franka Research 3's q6 range [0.4398, 4.6216] rad
([FR3 limits](https://raw.githubusercontent.com/frankaemika/docs/master/source/control-parameters-joint-fr3.csv)): some
DROID labs ran FR3 arms, which the Panda model REALM simulates cannot reach.

**Which arm the twin claims (A42.6, report only).** The DROID robot is a Franka **Panda** (FER):
`realm/robots/definitions/droid.yaml` ("Franka Panda + Robotiq 2F-85", Isaac Sim `FrankaPanda/franka.usd`,
`panda_joint1-7`), with the FER limits exactly. The dataset does not record the arm model (`info.json`
`robot_type: Franka`, no per-episode arm column), so the FR3 share can only be bounded from the joints: over the
20,555 episodes of DROID 1.0.1 present on Clara (of 95,600), 429 (2.1 %) leave the Panda's range and stay inside
the FR3's (FR3 for certain), 26 (0.1 %) leave the FR3's and stay inside the Panda's (Panda for certain), 20,100
fit both. By lab (`building`; no building has both kinds): labs with a certain FR3 episode hold 51.0 % of the
episodes, labs with a certain Panda episode 21.3 %, the other 27.7 % are undecided. So the FR3 share is between
2.1 % and 79 %, and about half if each lab used one arm. FR3 limits from Franka's sheet
(`p8_2_franka_fr3_joint_limits.csv`). Script: `tmp/code-quality/p8/p8_6_fr3_share.py`
(tolerance 0.02 rad on every limit). The limits are the maintainer's call.

## Scoring (P8.4, host)

Checked on `b1bd7c2` (plans, predicates and thresholds as on `main`; the audit changes none of them), every cell
of the twin matrix: 5 robots (DROID, G1D, YAM, YAM_bimanual, YAM_crank_bimanual) x 8 twin tasks x 17 kinds x
seeds 0, 1234, 2026 = 2,040 cells, of which 1,953 plan (72 declared refusals, 15 not applicable).

### Reset audit (P8.4.2)

`uv run python -m tooling.physics.reset_audit --out tmp/p8/reset_audit` (tests: `tests/test_reset_audit.py`).
The episode starts after the warm-up: the ladder is cleared and the reference (main pose, openness) captured
there (`env_logic._start_episode`). For every plan the tool rebuilds what the plan decides of that state
(planned AABBs and prim origins, the robot's reset posture from its measured occupancy model: finger points and
link surface cells) and evaluates every stage of the task's ladder, with the margin still to go (m, or the
stage's unit; `<= 0` would be satisfied).

**Result: no plan satisfies any stage at reset; no stage is credited by doing nothing, as far as the plan decides.**
Smallest margin per task and stage, over all robots, kinds and seeds:

| task | stage | decided | cells | satisfied | min margin | binding term | cell |
|---|---|---|---|---|---|---|---|
| put_green_block_into_bowl | REACH | plan | 255 | 0 | 0.034 | touch | `YAM/put_green_block_into_bowl/SB-NOUN/seed_1234` |
| put_green_block_into_bowl | GRASP | plan-conservative | 255 | 0 | 0.119 | finger contact | `YAM/put_green_block_into_bowl/SB-NOUN/seed_1234` |
| put_green_block_into_bowl | MOVE_CLOSE | plan | 245 | 0 | 0.032 | distance | `YAM/put_green_block_into_bowl/SB-NOUN/seed_1234` |
| put_green_block_into_bowl | PLACE_INTO | plan | 240 | 0 | 0.051 | on-top level | `DROID/put_green_block_into_bowl/SB-NOUN/seed_0` |
| put_banana_into_box | REACH | plan | 255 | 0 | 0.078 | touch | `YAM/put_banana_into_box/VSB-NOBJ/seed_2026` |
| put_banana_into_box | MOVE_CLOSE | plan | 250 | 0 | 0.089 | distance | `G1D/put_banana_into_box/VSB-NOBJ/seed_0` |
| put_banana_into_box | PLACE_INTO | plan | 240 | 0 | 0.097 | inside footprint | `DROID/put_banana_into_box/Default/seed_0` |
| rotate_marker | REACH | plan | 255 | 0 | 0.056 | touch | `YAM/rotate_marker/SB-NOUN/seed_1234` |
| rotate_mug | REACH | plan | 255 | 0 | 0.116 | touch | `G1D/rotate_mug/VB-MOBJ/seed_2026` |
| pick_spoon | REACH | plan | 255 | 0 | 0.060 | touch | `G1D/pick_spoon/VSB-NOBJ/seed_1234` |
| pick_water_bottle | REACH | plan | 255 | 0 | 0.063 | touch | `YAM_crank_bimanual/pick_water_bottle/VB-POSE/seed_0` |
| stack_cubes | REACH | plan | 255 | 0 | 0.200 | touch | `G1D/stack_cubes/VB-POSE/seed_0` |
| stack_cubes | MOVE_CLOSE | plan | 250 | 0 | 0.042 | distance | `G1D/stack_cubes/SB-VRB/seed_1234` |
| stack_cubes | PLACE_ONTO | plan | 240 | 0 | 0.126 | on-top footprint | `G1D/stack_cubes/VB-POSE/seed_1234` |
| push_switch | REACH | plan | 168 | 0 | 0.094 | finger distance | `DROID/push_switch/VB-POSE/seed_2026` |
| push_switch | TOUCH | plan-conservative | 168 | 0 | 0.132 | panda_link7 | `DROID/push_switch/VB-POSE/seed_0` |
| push_switch | TOGGLED_ON | settle | 168 | 0 | 0.500 | openness | planned openness 0 |
| every task | LIFT_SLIGHT / LIFT_LARGE / ROTATED | construction | all | 0 | 0.010 / 0.075 m, 1.1 rad | reference | captured at the episode start |

The full table (per robot x task x stage, plus SB-VRB's other ladders) and every cell's rows:
`tmp/code-quality/p8/reset_audit.{md,json}`. How each stage is decided, and what needs a simulated settle:

| decided | stages | what the host cannot decide |
|---|---|---|
| plan | REACH (finger distance), MOVE_CLOSE, PLACE_INTO, PLACE_ONTO | the settle: objects are dropped `SPAWN_DROP_M` and settle `SETTLE_S`; a body that rolls, tips or slides is not modelled. The shared engine reads prim origins, which the tool takes from the plan's `native_origin_offset` (AABB centre where none is planned) |
| plan-conservative | TOUCH, GRASP (shared), REACH's touch branch | contact: the robot is its occupancy cells (`cell_m` cubes); a positive clearance proves no contact, the actual force needs the simulator |
| construction | LIFT_*, ROTATED, GRASP (DROID: the warm-up ends on an open command) | that the gripper is actually open after the warm-up |
| settle | TOGGLED_ON | the rocker's settled angle under its drive (stiffness 1e-4) and gravity |

### Predicate audit (P8.4.3)

The drawer stages, the cheapest state per stage kind and every threshold with its source are on the R5.2 page,
[r15/predicates](r15/predicates.md) (`--release`); the tables below are the five tabletop task types.

`uv run python -m tooling.physics.predicate_audit` prints these tables; every row is a synthetic one-env snapshot
scored by the one ladder through an engine's real input adapter (`DroidInputs`, `LinkContactInputs`), and
`tests/test_predicate_audit.py` asserts every row. "credited" includes the ladder's LIFT grasp gate. Sizes are
the twin suite's (3 cm green block and stack cubes, 20 cm bowl, the teaspoon, bottle and mug); frames are the
DROID env frame with the table top at z = 0. Stages are credited in ladder order, so a row says what satisfies
the stage once the earlier stages are done.

#### REACH

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | a finger point 9 cm from the main object's centre, nothing touching | yes |
| contact required? | DROID | a finger point 11 cm from the centre, nothing touching | no |
| contact required? | DROID | no finger near, any robot link touching (60 mN) | yes |
| contact required? | DROID | no finger near, a robot link at 1.1 mN (under CONTACT_FORCE_EPS 0.05 N, the one threshold of both engines) | no |

#### TOUCH

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | any robot link at 60 mN on the main object (CONTACT_FORCE_EPS 0.05 N) | yes |
| contact required? | DROID | nothing touching | no |

#### GRASP

| question | engine | state | credited |
|---|---|---|---|
| gripper must close? | DROID | both pads touching, gripper open (closure 0) | no |
| object must be held? | DROID | gripper closed past 25 %, both pads pressing on the object from above, object still on the table | yes |
| both fingers? | DROID | gripper closed, one pad touching | no |
| gripper must close? | shared | shared engine: both finger links touching, hand open (closure 0) | no |
| gripper must close? | shared | shared engine: both finger links touching, hand closed past 25 % (0.5) | yes |

#### LIFT_SLIGHT

| question | engine | state | credited |
|---|---|---|---|
| how little lift? | DROID | grasped, raised 1.1 cm and dragged 4.9 cm (displacement > 5 cm, dz > 1 cm) | yes |
| grasp required? | DROID | not grasped, raised 3 cm and moved 6 cm (resting on the robot) | no |

#### LIFT_LARGE

| question | engine | state | credited |
|---|---|---|---|
| met by tipping the object? | DROID | grasped teaspoon stood on its end where it lay: AABB centre up 8.8 cm and over 8.8 cm, its bottom still on the table | no |
| how much lift? | DROID | grasped teaspoon carried 11 cm up and 5 cm over (bottom off the table) | yes |
| met by tipping the object? | DROID | grasped standing bottle laid down (centre drops) | no |

#### ROTATED

| question | engine | state | credited |
|---|---|---|---|
| grasp required at the time? | DROID | not touched now: yawed 64 deg (pushed round) | yes |
| met by tipping the object? | DROID | mug tipped 90 deg about its x axis, no yaw | no |
| met by tipping the object? | DROID | mug tipped 90 deg about the horizontal diagonal (1, 1, 0) | no |

#### MOVE_CLOSE

| question | engine | state | credited |
|---|---|---|---|
| contact or lift required? | DROID | main pushed along the table to 12 cm from the target's centre, nothing touching | yes |
| into the target required? | DROID | main held 12 cm straight above the bowl's centre | yes |

#### PLACE_INTO

| question | engine | state | credited |
|---|---|---|---|
| inside the container required? | DROID | block on the table outside the round bowl, diagonally next to it (its nearest edge 10.5 cm from the bowl axis, rim radius 10 cm): inside the bowl's square box | no |
| inside the container required? | DROID | bowl yawed 45 deg (its box grows to 28 cm), block on the table 12 cm from the bowl axis | no |
| inside the container required? | DROID | block resting on the bowl's floor, centred, released | yes |
| inside the container required? | DROID | bowl yawed 45 deg, block on its floor 5 cm off its axis | yes |
| supported by the target? | DROID | block hovering 1.5 cm above the bowl's rim height, centred, not grasped | no |
| supported by the target? | DROID | block hovering 1.5 cm above the bowl's floor, centred | no |
| released required? | DROID | block on the bowl's floor pinned by a closed finger (one pad touching) | no |
| released required? | DROID | block on the bowl's floor resting against the hand (a robot link at 1 N, no pad), gripper open | no |
| released required? | DROID | block squeezed against the bowl's wall by one pad, gripper open | no |
| gripper open at placement? | DROID | block on the bowl's floor, nothing touching it, gripper still closed (slipped out of a closed hand) | yes |
| released required? | DROID | block on the bowl's floor, held by both pads, closed | no |
| met by tipping the target? | DROID | bowl turned upside down over the block on the table | no |
| inside the container required? | DROID | block on the table beside the bowl, outside its box | no |

#### PLACE_ONTO

| question | engine | state | credited |
|---|---|---|---|
| supported by the target? | DROID | 3 cm cube hovering 1.9 cm above the 3 cm target cube, not grasped (within ON_TOP_Z_TOL 2 cm, outside the support tolerance 6 mm) | no |
| supported by the target? | DROID | cube resting on the target, released | yes |
| centred required? | DROID | cube on the target with its centre 1.4 cm off (overhanging by 47 %) | yes |
| supported by the target? | DROID | cube 2.1 cm above the target | no |
| released required? | DROID | cube resting on the target, a robot link touching it (1 N) | no |
| gripper open at placement? | DROID | cube resting on the target, nothing touching it, gripper closed | yes |
| a target laid on its side? | DROID | cube resting on a cutting board the plan lays flat (authored standing), released | yes |
| a target laid on its side? | DROID | cube on the table 5 cm beyond the laid board's edge | no |

#### TOGGLED_ON

| question | engine | state | credited |
|---|---|---|---|
| contact required? | DROID | rocker at 51 % of its range, nothing touching | yes |
| contact required? | DROID | rocker at 49 %, touching | no |

What the tables say (scoring package `93610e6`, S1-S4 and S8; before it, on `b1bd7c2`: no placement needed support,
PLACE_INTO's inside test was the target's world box, so the block in the corner of the round bowl's square box, the
bowl turned over the block and a block 12 cm from a yawed bowl's axis counted; "released" meant "not grasped"; the
shared hands' GRASP had no closure term; LIFT_LARGE read the box centre, so the teaspoon stood on its end counted;
the shared engine read prim origins and 0.05 N where DROID read box centres and 1 mN): PLACE_INTO tests the target's
measured interior (`realm/environments/interior.py`, the top maps `resting` plans with; an unmeasured target is its
own box) in the target's own frame (its rest frame when the plan lays it on its side, `interior.rest_rotation`), upright within `UPRIGHT_MAX_TILT_DEG`. PLACE_ONTO (shipped in 1.5, both engines, both scorers): a target the plan lays on its side, or a measured target, is read in its rest frame with PLACE_INTO's on-surface clause (the whole footprint over its surface); every other target keeps the box-top rule, so upright targets score bit-identically and stack_cubes keeps its overhang credit. A target is measured when its profile key has a `containers` row in `realm/config/objects/top_profiles.yaml` (written by `tooling/placement/top_profiles.py`: a basin at least `min_basin_depth_m` deep over `min_basin_area` of the footprint) and it is planned at a scale of at least 1.1x that row's `open_above_scale`; data decides, no object list. The rule moves no plan; it can change 61 of 5,152 planned DROID twin envs (SB-VRB stack onto a laid board or a deep plate, seeds 1234 and 2026, 16 envs), no Default cell and no other task type ([release ledger](REALM-1.5-Release.md), R5.3 stack rule); PLACE_INTO and PLACE_ONTO need support by
the target (the main object's contact sensor on the target where an engine reads it, or its lowest point within
20 % of its height, 5 mm to 2 cm, of the target's surface under it; geom-score `499e80a`: both scorers' boxes are made of
the object's geometry, so the box bottom is the real lowest point; on `scoring-package` DROID's box was the planned
extent turned with the body and could read up to half its height below the surface), the object at rest on it (centre slower than
0.05 m/s relative to the target between control steps, `REST_SPEED_MPS`: REALM's own threshold, decided by the
maintainer 2026-11-22 as `POUR_MIN_TILT_DEG` was; no external source exists for either) and a release: no robot link in contact with it (`CONTACT_FORCE_EPS`), whatever the hand's shape.
Placement credit now requires the object to be free of the robot and supported by the target, for the whole final
hold (the hold counts consecutive such steps, so the 0.5 s run from the release). PLACE_INTO's on-top branch needs the whole footprint over the target's plan view and a flat surface under it
(a block hanging over the bowl's rim is refused). GRASP needs closure past 25 % on both engines (pads pressed on top while closed
still count: closure is not "held"). LIFT_* measures the object's bottom above its reset height. Both scorers read
box centres (the shared engine carries its root pose by the box's centre offset) and one contact threshold,
`CONTACT_FORCE_EPS` = 0.05 N (`COLLISION_FORCE_EPS` 1 mN stays for the collision flags). ROTATED and MOVE_CLOSE
need no grasp at the time; tipping does not credit ROTATED; PLACE_ONTO still credits a 47 % overhang.

Not audited: stages no twin task scores (UPRIGHT, ON_TARGET, HUNG, PYRAMID, PLACE_ALL, CAPPED, POUR, joint stages).

### Scoring package (S1-S4, S8; merged `93610e6`, 2026-11-22)

Rules: [Predicate audit](#predicate-audit-p843) (its
tables are the branch's). GPU method: the P8.4.1 credit-table probe on the branch tree with a shadow ladder of the base
rules (`e76f79e`'s scoring modules) fed the live scorer's own snapshot every step, so a base-vs-branch flip is the rules,
never physics; early end off. Gate: the base tree's own live ladder equals the branch's shadow per step on 4 PhysX
cells. Same tree, same holder, PhysX replay is bit-identical run to run (1,008 / 1,008 replay queries); between trees
the physics differ where main changed them (declared-values V2: the twin cube's mass), so "before" and "after" columns
from two runs are compared only where the base shadow is identical. Probe, runner, readouts, term tables:
`tmp/code-quality/scoring-package/` (`p8b_probe.py`, `p8b_run.sh`, `p8b_readout.py`, `p8b_compare.py`,
`run7_terms.py`).

**Run 1** (branch `2f6f8b9`: release = no pad touching and the hand open to <= 25 % closure; holders 313167 / 313332).
Scope: 96 cells, 1,536 episodes: G1D noise both engines x Default / VB-POSE, DROID PhysX noise / sweep / push x Default /
VB-POSE, the pi0.5 replay of 7 tasks on both engines, YAM_bimanual 1 cell. Not run: DROID Newton sweep / push, the
shared robots' replay, most hold cells (they credited nothing in P8.4.1). Gate: 4 pass, 0 fail

Flipped episodes (5 credit flips, success flips: 1; plus 23 successes on both rule sets reached at another step, branch - base in steps: {2: 1, 3: 20, 4: 2})

| cell | run | top stage base -> branch | success base -> branch | first success step | stages lost | stages gained |
|---|---|---|---|---|---|---|
| replay/physx/put_banana_into_box | 7 | PLACE_INTO -> MOVE_CLOSE | True -> False | 165 -> -1 | PLACE_INTO | - |
| shared/physx/G1D/noise/Default/pick_spoon | 8 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |
| shared/physx/G1D/noise/Default/put_banana_into_box | 1 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |
| shared/physx/G1D/noise/VB-POSE/pick_spoon | 8 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |
| shared/physx/G1D/noise/VB-POSE/put_banana_into_box | 1 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |

Stages lost, by stage: GRASP 4, PLACE_INTO 1
Stages gained, by stage: none

**After the review** (branch `8d1fa94`: release = no robot link in contact, the object at rest relative to the target,
on-top needs a flat surface under the whole footprint, a turned body's box bottom may read up to half its height below
the surface). Placement credit now requires the object to be free of the robot and supported by the target. Rerun:
every placement task (put_green_block_into_bowl, put_banana_into_box, stack_cubes) under the replay (both engines),
DROID PhysX hold / noise / push / sweep, G1D PhysX noise / hold, G1D Newton noise and DROID Newton noise / push;
non-placement cells are untouched by the change and stand from run 1. Within-run base vs branch:

Success

| robot | preset | policy | kind | cells | eps | success base | success branch |
|---|---|---|---|---|---|---|---|
| DROID | newton | noise | Default | 3 | 48 | 0 | 0 |
| DROID | newton | noise | VB-POSE | 3 | 48 | 0 | 0 |
| DROID | newton | push | Default | 3 | 48 | 0 | 0 |
| DROID | newton | push | VB-POSE | 3 | 48 | 0 | 0 |
| DROID | newton | replay | Default | 3 | 48 | 10 | 10 |
| DROID | physx | hold | Default | 3 | 48 | 0 | 0 |
| DROID | physx | hold | VB-POSE | 3 | 48 | 0 | 0 |
| DROID | physx | noise | Default | 3 | 48 | 0 | 0 |
| DROID | physx | noise | VB-POSE | 3 | 48 | 0 | 0 |
| DROID | physx | push | Default | 3 | 48 | 0 | 0 |
| DROID | physx | push | VB-POSE | 3 | 48 | 0 | 0 |
| DROID | physx | replay | Default | 3 | 48 | 9 | 8 |
| DROID | physx | sweep | Default | 3 | 48 | 0 | 0 |
| DROID | physx | sweep | VB-POSE | 3 | 48 | 0 | 0 |
| G1D | newton | noise | Default | 3 | 48 | 0 | 0 |
| G1D | newton | noise | VB-POSE | 3 | 48 | 0 | 0 |
| G1D | physx | hold | Default | 3 | 48 | 0 | 0 |
| G1D | physx | hold | VB-POSE | 3 | 48 | 0 | 0 |
| G1D | physx | noise | Default | 3 | 48 | 0 | 0 |
| G1D | physx | noise | VB-POSE | 3 | 48 | 0 | 0 |

Flipped episodes (4 credit flips, success flips: 1; plus 15 successes on both rule sets reached at another step, branch - base in steps: {1: 4, 2: 4, 3: 4, 4: 1, 5: 1, 6: 1})

| cell | run | top stage base -> branch | success base -> branch | first success step | stages lost | stages gained |
|---|---|---|---|---|---|---|
| replay/physx/put_banana_into_box | 7 | PLACE_INTO -> MOVE_CLOSE | True -> False | 165 -> -1 | PLACE_INTO | - |
| shared/newton/G1D/noise/Default/put_banana_into_box | 5 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |
| shared/physx/G1D/noise/Default/put_banana_into_box | 1 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |
| shared/physx/G1D/noise/VB-POSE/put_banana_into_box | 1 | GRASP -> REACH | False -> False | -1 -> -1 | GRASP | - |

Stages lost, by stage: GRASP 3, PLACE_INTO 1
Stages gained, by stage: none

Run 1 against the final rules on the same episodes:

| cell | run | top base | top (a) | top (final) | success base / (a) / (final) | first success step base / (a) / (final) |
|---|---|---|---|---|---|---|
| replay/newton/put_green_block_into_bowl | 3 | PLACE_INTO | - | PLACE_INTO | True / None / True | 185 / None / 191 |
| replay/newton/stack_cubes | 6 | PLACE_ONTO | - | PLACE_ONTO | True / None / True | 161 / None / 163 |
| replay/newton/stack_cubes | 7 | PLACE_ONTO | - | PLACE_ONTO | True / None / True | 138 / None / 139 |
| replay/newton/stack_cubes | 14 | PLACE_ONTO | - | PLACE_ONTO | True / None / True | 145 / None / 146 |
| replay/physx/put_banana_into_box | 7 | PLACE_INTO | MOVE_CLOSE | MOVE_CLOSE | True / False / False | 165 / -1 / -1 |
| shared/newton/G1D/noise/Default/put_banana_into_box | 5 | GRASP | - | REACH | False / None / False | -1 / None / -1 |
| shared/physx/G1D/noise/Default/put_banana_into_box | 1 | GRASP | REACH | REACH | False / False / False | -1 / -1 / -1 |
| shared/physx/G1D/noise/VB-POSE/put_banana_into_box | 1 | GRASP | REACH | REACH | False / False / False | -1 / -1 / -1 |

Successes on all rule sets at another step, (b - base, a - base) in steps: {(0, 3): 2, (1, 3): 2, (2, 3): 3, (3, 3): 4, (4, 3): 1, (5, 3): 1}

Successes whose first success step is within the last 5 steps of the horizon: base 0, (final) 0

Branch (final) placement successes: steps from the release (after the last robot contact) to the success, per engine (the final hold is 8 steps at 15 Hz, 0.5 s):
  newton: {8: 3, 9: 3, 10: 1, 11: 2, 14: 1}
  physx: {8: 1, 10: 2, 11: 3, 12: 1, 13: 1}

Retraction: run 1's note on replay put_banana_into_box run 7 ("the banana slipped from a still-closed gripper onto the
box floor; the release closure term refuses it") came from `fef3c34`-era physics. On the current tree the banana is
free of the robot from step 158 but is shoved with the box by the arm (box tilt 10.6 deg at 174, 33 deg at 194) and
ends on the floor (step 250); base credited it at step 165 on 8 steps of the world-box test. Diagnostic path:
`PROBE_DIAG=1` replay (`runs_diag/`), `run7_terms.py 7 156 200 runs_diag` recomputes each term with the branch
predicates. It also exposed a defect, fixed here: the support level refused the banana's turned box bottom 3 cm under
the box floor while the box stood upright (steps 159-167). Final rules, run 7 (refused by at-rest; speeds relative to
the box):

| step | hold | contact N (eps 0.05) | where | bottom | surface under (lo..hi) | tol | support | box tilt deg (max 20) | speed rel. target m/s (max 0.05) | failing |
|---|---|---|---|---|---|---|---|---|---|---|
| 156 | 0 | 46.276 | True | 0.7915 | 0.7839..0.7839 | 0.0200 | True | 0.0 | nan | contact |
| 157 | 0 | 13.729 | True | 0.7839 | 0.7839..0.7839 | 0.0200 | True | 0.0 | 0.16 | contact at rest |
| 158 | 1 | 0.000 | True | 0.7797 | 0.7839..0.8465 | 0.0200 | True | 0.0 | 0.36 | at rest |
| 159 | 0 | 0.000 | True | 0.7627 | 0.7841..0.7853 | 0.0200 | True | 0.6 | 0.30 | at rest |
| 160 | 0 | 0.000 | True | 0.7618 | 0.7895..0.7979 | 0.0200 | True | 2.7 | 0.63 | at rest |
| 161 | 0 | 0.000 | True | 0.7534 | 0.7838..0.9151 | 0.0200 | True | 0.3 | 0.08 | at rest |
| 162 | 0 | 0.000 | True | 0.7528 | 0.7851..0.9167 | 0.0200 | True | 0.5 | 0.30 | at rest |
| 163 | 0 | 0.000 | True | 0.7544 | 0.7839..0.9145 | 0.0200 | True | 0.0 | 0.13 | at rest |
| 164 | 0 | 0.000 | True | 0.7531 | 0.7839..0.9146 | 0.0200 | True | 0.0 | 0.06 | at rest |
| 165 | 0 | 0.000 | True | 0.7635 | 0.7839..0.9176 | 0.0200 | True | 0.1 | 0.37 | at rest |
| 166 | 0 | 0.000 | False | 0.7588 | 0.7839..0.9146 | 0.0200 | True | 0.0 | 0.31 | where at rest |
| 167 | 0 | 0.000 | True | 0.7593 | 0.7839..0.8929 | 0.0200 | True | 0.1 | 0.12 | at rest |
| 168 | 1 | 0.000 | True | 0.7691 | 0.7870..0.9223 | 0.0200 | True | 1.9 | 0.10 | at rest |
| 169 | 2 | 0.000 | True | 0.8010 | 0.7839..0.9146 | 0.0200 | True | 0.0 | 0.38 | at rest |
| 170 | 3 | 0.000 | True | 0.8068 | 0.7839..0.9173 | 0.0200 | True | 0.0 | 0.53 | at rest |
| 171 | 4 | 0.000 | True | 0.8066 | 0.7840..0.9148 | 0.0200 | True | 0.2 | 0.29 | at rest |
| 172 | 0 | 0.000 | True | 0.7496 | 0.7865..0.7901 | 0.0200 | True | 1.3 | 1.02 | at rest |
| 173 | 1 | 0.000 | True | 0.7807 | 0.7979..0.9604 | 0.0200 | True | 11.5 | 0.56 | at rest |
| 174 | 2 | 0.000 | True | 0.7771 | 0.7869..0.9282 | 0.0103 | True | 10.6 | 0.19 | at rest |
| 175 | 0 | 0.000 | True | 0.7702 | 0.7867..0.9193 | 0.0087 | True | 1.9 | 0.01 | - |
| 176 | 0 | 0.000 | True | 0.7652 | 0.7897..0.9290 | 0.0120 | True | 2.9 | 0.04 | - |
| 177 | 0 | 0.000 | False | 0.7593 | 0.7900..0.9279 | 0.0132 | True | 2.2 | 0.06 | where at rest |
| 178 | 0 | 0.000 | False | 0.7569 | 0.7887..0.9277 | 0.0140 | True | 2.8 | 0.05 | where |
| 179 | 0 | 0.000 | True | 0.7532 | 0.7876..0.9244 | 0.0165 | True | 2.0 | 0.15 | at rest |
| 180 | 0 | 0.000 | False | 0.7515 | 0.7896..0.9320 | 0.0169 | True | 3.7 | 0.13 | where at rest |

A replay success under the same columns (put_green_block_into_bowl run 14: released at 113, falls in, still from 116,
credited at 123 after the 8-step hold):

| step | hold | contact N (eps 0.05) | where | bottom | surface under (lo..hi) | tol | support | box tilt deg (max 20) | speed rel. target m/s (max 0.05) | failing |
|---|---|---|---|---|---|---|---|---|---|---|
| 110 | 0 | 61.699 | False | 0.8679 | 0.8080..0.8273 | 0.0063 | False | 0.0 | nan | contact where support |
| 111 | 0 | 61.691 | False | 0.8662 | 0.8080..0.8301 | 0.0063 | False | 0.0 | 0.04 | contact where support |
| 112 | 0 | 61.676 | False | 0.8642 | 0.8080..0.8301 | 0.0063 | False | 0.0 | 0.03 | contact where support |
| 113 | 0 | 0.000 | False | 0.8540 | 0.8080..0.8223 | 0.0062 | False | 0.0 | 0.16 | where support at rest |
| 114 | 0 | 0.000 | True | 0.8033 | 0.8080..0.8258 | 0.0085 | True | 0.0 | 0.69 | at rest |
| 115 | 0 | 0.000 | True | 0.8076 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.07 | at rest |
| 116 | 1 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 117 | 2 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 118 | 3 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 119 | 4 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 120 | 5 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 121 | 6 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 122 | 7 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 123 | 8 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |
| 124 | 8 | 0.000 | True | 0.8075 | 0.8080..0.8258 | 0.0079 | True | 0.0 | 0.00 | - |

G1D noise GRASP rate (closure is not "held"; kept, the chance floor of that stage): PhysX 12 / 256 (pick_spoon 6 / 32,
put_green_block_into_bowl 3 / 32, put_banana_into_box 2 / 32, rotate_marker 1 / 32, others 0 / 32), Newton 1 / 256
(put_banana_into_box).

Twin matrix slice on the branch (hold policy; DROID, G1D, YAM_bimanual x put_green_block_into_bowl,
put_banana_into_box, pick_spoon, stack_cubes x Default, seed 1234): PhysX 12 / 12, Newton
12 / 12 pass.

Follow-up (`geom-score`, merged `499e80a`, 2026-11-22; GPU readout PASS, 24 cells, twin slice 12 / 12 per engine,
`tmp/code-quality/geom-score/readout.md`): both scorers' main and target boxes are the
world boxes of the object's own geometry points (`realm.sim.object_poses.geometry_points`, the shared engine's read;
DROID reads it once per env prim at bind, `ObjectStateReader` turns it with the pose), and the half-height allowance is
deleted (a banana leaning 45 degrees on its tip in an upright box: the turned planned box reads 2.8 cm under the floor,
its points 0; `tests/test_scoring_package.py`). `REST_SPEED_MPS` (0.05 m/s) is REALM's own
threshold, decided 2026-11-22 (no external source exists).

### Layout diversity (P8.4.4)

`uv run python -m tooling.physics.layout_diversity --out tmp/p8/layout_diversity` (tests:
`tests/test_layout_diversity.py`). Per robot x task x kind, two samples: the matrix's three seeds (run 0 each) and
one evaluation stream as the drivers plan it (one generator seeded with `DEFAULT_SEED` 1234, rollouts 0-24 in
order; planning one env per call equals a wave of any width, tested). A layout is the env spec without its run id
and notes; a main pose is the main object's position (1 mm) and orientation. 654 groups plan, 26 refuse.
Per kind, over the 8 twins (DROID) and the 4 shared robots' 31 groups:

| kind | engine | groups | distinct layouts in 25 rollouts (min / median / max) | distinct main poses (min / max) | matrix layouts over 3 seeds (min / max) |
|---|---|---|---|---|---|
| Default | DROID / shared | 8 / 31 | 1 / 1 / 1 | 1 / 1 | 1 / 1 |
| V-AUG, V-VIEW, V-SC, V-LIGHT, B-HOBJ | both | 8 / 31 each | 25 / 25 / 25 | 1 / 1 | 3 / 3 |
| S-PROP, S-LANG, S-MO, S-AFF, S-INT | both | 8 / 31 each | 3 / 3 / 3 (the three cached instructions) | 1 / 1 | 2 / 3 |
| V-BG | both | 8 / 31 | 4 / 4 / 4 | 1 / 1 | 2 / 3 |
| SB-VRB | both | 8 / 31 | 1 / 25 / 25 | 1 / 1 | 0 / 3 |
| SB-NOUN | both | 7 / 28 | 1 / 3 / 5 | 1 / 5 | 1 / 3 |
| VSB-NOBJ | both | 7 / 28 | 12 / 12 / 15 | 10 / 14 | 2 / 3 |
| VB-MOBJ | both | 8 / 31 | 24 / 25 / 25 | 1 / 22 | 3 / 3 |
| VB-POSE | both | 8 / 30 | 25 / 25 / 25 | 25 / 25 | 3 / 3 |

The main object starts at one pose in every rollout of 13 of the 17 kinds (all but VB-POSE, VB-MOBJ, VSB-NOBJ and
SB-NOUN): the twins reproduce one real scene, and those kinds change the image, the instruction or a hidden
property, not where things are. A Default cell's 25 rollouts start from one identical state. VB-POSE gives 25
distinct main poses everywhere; its closest pair is under 1 cm apart only with a large turn between them, except
`YAM/put_green_block_into_bowl` (4.2 mm and 5.7 deg) and push_switch (2 mm, the switch does not turn).
`G1D/put_banana_into_box/VB-POSE` does not plan rollout 9 of the evaluation stream (`PlacementError`: no free spot
for the banana); the matrix, which plans run 0 only, does not see it. Per-group numbers:
`tmp/code-quality/p8/layout_diversity.{md,json}`.

### Evaluation-stream census (A41.5)

`uv run python -m tooling.physics.stream_census --out tmp/p8/stream_census --jobs 16` (rules:
`tests/test_stream_census.py`, in make check; the full census is a tier-2 row, about 5 min wall / 51 CPU-min on
16 processes on login01; on 2026-11-20 login01's kernel page compaction (`kcompactd` at 100 %, transparent huge pages
`always`) slowed the V-VIEW view rule's large arrays about 50x and the census past 50 min: run it with THP off for
the process, `prctl(PR_SET_THP_DISABLE)`, then 2.4 min on 12). Every cell plans its evaluation stream as the drivers do: 25 rollouts from one generator
seeded with `DEFAULT_SEED`. Twin suite: the twin matrix's 5 robots x 8 twins x 17 kinds; native suite: the 4 shared
robots x 76 native tasks x 17 kinds. Checked on `p8-values` (main `ce5306e` + the P8 audits) and again on `p8-values-merge` (main `dd182ca`): the same
class for every cell.

| suite | cells | all 25 rollouts plan | declared refusal | cannot plan all 25 (`unplannable` since A46.2) |
|---|---|---|---|---|
| twin | 680 | 650 | 29 | **1** |
| native | 5,168 | 4,741 | 427 | 0 |

The one cell is `G1D/put_banana_into_box/VB-POSE`: rollout 9 raises `PlacementError` (no free spot for the
banana after 8 layouts x 25,000 draws per rung). One failure class, structural to the cell: on a shared robot
VB-POSE clips the main object's region to the robot's recorded hand workspace (`workspace.shared_workspace`; G1D:
x 0.364-0.624 m, 26 cm deep), while the box target (28.6 x 23 cm), the orange in it and three distractors keep
their places inside it; the banana's turned footprint (up to 17.8 x 15.2 cm) then finds no spot in about one
layout in ten. Over 12 evaluation seeds (1234-1245) 11 streams fail within 25 rollouts (first failing rollout
0-18), so a different `DEFAULT_SEED` would not help.

**Handling (A46.2).** Both evaluation drivers now plan a cell's whole stream before any scene is built
(`realm.environments.stream_preflight.plan_stream`: `realm.eval` on a copy of its generator, `realm.shared_eval`
on its own up-front plan). A rollout whose layout cannot be drawn makes the cell `UnplannableCell`, "cannot plan
N rollouts at seed S" with the first failing rollout and the placement text: a third outcome next to "runs" and
`UnsupportedCell`, counted like a refusal (census status `unplannable`). No threshold; the run's own stream
decides, so a resumed run reaches the same verdict, and at another seed the cell runs if its stream plans. Plans
are unchanged (plan golden, `tests/test_stream_preflight.py`). Cost on DROID (the shared driver planned up front
already): median 0.5 CPU-s per cell over the 133 DROID twin cells, three V-SC cells above 5 s (pick_water_bottle
7.5 s, put_green_block_into_bowl 5.9 s, put_banana_into_box 5.1 s). Census after: this cell moves from "cannot" to
`unplannable`, no other cell changes class. The root cause (should a workspace-clipped VB-POSE place the kept
objects after the main?) is a package question for the maintainer.

## Delivery (P8.1, declared side and comparison rule, host)

Checked on `b1bd7c2`. `tooling/physics/delivery_compare.py` (tests: `tests/test_delivery_compare.py`) is the
host half of P8.1: `declared_cell(plan, preset)` lists what REALM intends for a cell and `compare(declared, dump)`
applies the comparison rule to an engine dump. The dump itself (P8.1.1) is the GPU census's; its format,
`realm-delivery-dump/1` (sections `scene`, `actors`, `bodies`, `shapes`, `joints`, `authored`), is specified in
the module docstring.

What the declared side reads, per field:

| field | declared from (where it is declared) |
|---|---|
| robot joint stiffness, damping, effort and velocity limits, armature, friction (DROID) | `realm/robots/definitions/<definition>.yaml` actuator groups through `robot_cfg.physics_actuators` (per engine, then the plan's `actuator_overrides`) |
| PhysX solver iterations (DROID robot) | `realm/robots/robot_cfg.py` `PHYSX_POSITION_ITERATIONS` / `PHYSX_VELOCITY_ITERATIONS` (16 / 1) |
| shared robot gains, armature, joint friction | G1D: the plan's `transfer.provenance.dynamics`, the Dex1 mimic followers (`dex1_finger_joint_2`) undriven, 0 / 0, under the plan's `finger_mimic` knobs; YAM: `realm/config/robots/yam/profiles.yaml` (the profile's gain set, `arm_effort`, the stock fingers' gains, `finger_effort`, `finger_velocity`; a gripper module's fingers are not read on the host) |
| object mass | the mass rule (`realm/environments/masses.plan_mass`); primitives: the rule on their solid (`masses.primitive_mass`; their own `mass_kg` kept within the band); B-HOBJ: `mass_scale` clipped at `mass_clip_kg` |
| primitive inertia | solid uniform box / sphere of the planned extent and declared mass (scales with B-HOBJ's mass) |
| object friction, restitution, combine | `realm/assets/contact_material.py`: the object's class material (one coefficient, restitution 0, `max`), the same on every engine, fixed scenery included (since `material-unify`; before: none declared, listed as `undeclared`) |
| shared table material | `realm/sim/shared_scene.py` `TABLE_MATERIAL_PAD_COMBINE` (0.7, combine `max`) when `pad_combine` > 0, else `TABLE_MATERIAL` (0.6); read with `ast` |
| collider | `tests/golden/collider_snapshot.json` (the ladder's decision per asset and engine); primitives: their shape; shipped packages: authored |
| articulated main joint | the task config's `articulation` (stiffness, damping, limits) x B-HOBJ factors |
| time step, decimation, substeps | `realm/sim/presets.py` (DROID), the profile's `physics_hz` (shared), `NEWTON_SUBSTEPS` |

The comparison rule: per declared field and matching engine record, equal within the field's tolerance (relative
1e-4 for masses, limits and gains, 1e-3 for inertia, 1e-5 for friction; exact for counts) or one row
`declared, engine, ratio, where it is declared`; a declared field the dump lacks is `not_reported`; a field
REALM declares nowhere is listed with the engine's value as `undeclared`; every attribute the census found
authored on the stage is compared with the engine value it maps to (`authored_not_in_effect`, the "64/1 not in
effect" class, or `authored_not_reported`). Counts per status and field come with every comparison.

The three planted-defect shapes of P8.1.5 are reported on dummy dumps (host tests): friction bound after spawn
(the shared table at 0.5 / 0.5 `average`: three mismatch rows naming `TABLE_MATERIAL_PAD_COMBINE`), mass set after
inertia (a cube 3.5x heavier with the lighter body's inertia: one `inertia_diag` row, ratio 1/3.5), and a joint
limit not delivered (`panda_joint4` velocity limit 2.62 against the definition's 2.175: one row naming
`droid.yaml actuators.panda_shoulder`); the Robotiq's authored 64 position iterations against 16 in effect is
one `authored_not_in_effect` row.

## Delivery (P8.1, GPU census, 2026-11-20)

Checked on `6dd09bf` (H200, holders 310827 / 310829). `tooling/physics/delivery_census.py` (GPU) dumped 5 robots x
8 twins x {Default, B-HOBJ} x both presets, seed 0 (DROID 2 envs, shared robots 1): 156 dumps, built and after
reset; G1D push_switch refuses (no camera sees the switch). `uv run python -m tooling.physics.delivery_summary
<out root>` compares every dump with its declared side (tests: `tests/test_audit_summaries.py`). Env 0 of every
census plan equals `twin_matrix.plan_cell` (156 / 156). The planted defects of P8.1.5 (DROID
put_green_block_into_bowl, PhysX, `--plant`) are all reported: a friction bound after spawn (USD 0.123 against the
engine's 0.5), a mass set after inertia (ratio 3.500, inertia unchanged), a joint limit not delivered
(`panda_joint4` 2.62 against 2.175).

What each engine steps with, per twin object (PhysX static / dynamic / restitution, combine; Newton mu, restitution;
MuJoCo takes the larger mu of a pair). Newton's model mu equals MuJoCo-Warp's `geom_friction` on every shape; PhysX's
tensor material equals the USD binding on every dynamic shape (11,672).

| object | PhysX | Newton |
|---|---|---|
| green block, stack cubes (primitives) | 0.5 / 0.5 / 0, no binding (default) | 1.0, 0 |
| registry wrappers (chocolate_bar, corkscrew, water_glass, ...) | 1.0 / 0.8 / 0, `average` (wrapper material) | 0.8 (the dynamic value), 0 |
| SimReady mug, bowl | 0.35 / 0.30 / 0.05, `average` | (wrapper) 0.8, 0 |
| SimReady bag_of_cookies | 0.4 / 0.4 / 0.4 | 0.8, 0 |
| twin furniture (breakfast_table, countertop, cabinets) | 0.5 / 0.5 / 0, no binding (default) | 1.0, 0 |
| DROID mounting desk | 0.4 / 0.4 / 0.4, `average` | 0.4, 0.4 (MuJoCo uses no restitution) |
| robot links and pads | 0.5 / 0.5 / 0 (DROID, default) | 1.0 (DROID); G1D pads 2.0 |
| shared-robot twin surface (V8) | 0.5 / 0.5 / 0, `average` (scene default), declared 0.9 / 0.7 `min` | 1.0, declared 0.9 / 0.7 |

Delivered as declared: B-HOBJ masses and inertia on both presets (S5); primitive inertia; SimReady masses within
0.12 % of the rule (20 rows per robot, PhysX, listed); the A43.3 twin switch's joint stiffness and damping factors;
the robots' joint limits, gains, effort and velocity limits as the definitions and profiles declare them, YAM's
included (declared from `realm/config/robots/yam/profiles.yaml` since this census) and G1D's Dex1 fingers
(`dex1_finger_joint_2` is the undriven mimic follower, 0 / 0 on both engines; it was declared with the leader's
9,400 / 94).

Not delivered (package rows, prepared, not merged): the shared-robot twin surface material (V8); the push_switch
rocker drive's authored effort limit, 1 N m on the stage, 1e8 on both engines (B-HOBJ scales the 1e8: 7.6e7); the
YAM_crank_bimanual finger joints' authored armature 0.1, 0 on PhysX (64 rows; Newton 0.1; YAM and YAM_bimanual
deliver 0.1 on both). Not readable: PhysX's solver iterations in effect (the tensor API does not report them; the
stage authors 16 / 1 on the DROID root and 64 / 1 on the Robotiq, A33 stands).

**Not reproduced: "PhysX drops `physics:principalAxes`".** Every authored `physics:diagonalInertia` on a robot link
(432 link rows, both engines) equals the engine inertia's eigenvalues in a rotated frame: the principal axes are
delivered. No dropped-axes case remains in the census (objects: the mass rule authors no per-collider inertia on
PhysX since `SHAPE_INERTIA_ENGINES`, Status).

**Retracted (the census tools' own errors, 2026-11-20), not engine findings:**

- ~~PhysX joint friction 0 on every joint~~: read through `get_dof_friction_coefficients`, which returns 0 on PhysX 5
  (Isaac Lab's own table shows G1D's 0.026-0.447 delivered). The census reads `get_dof_friction_properties` and
  records the getter (`friction_source`); the summary drops friction read without one.
- ~~782 Newton collider mismatches per robot~~: naming only (a cube is Newton's `BOX`, a hull or decomposition piece
  `CONVEX_MESH`); the comparison now maps Newton's names to the approximations they stand for
  (`delivery_compare.NEWTON_COLLIDERS`), and no collider row remains.
- ~~Newton 3-cube stack drifts 0.20 / 0.27 m~~ (P8.3): the stack is written as a teleport and Newton applies it at the
  next step; the probe read the pose before that. The stack is stable on both engines (PhysX top cube 2 mm).

Computation (P8.3, `tooling/physics/computation_probe.py`, GPU; `uv run python -m tooling.physics.probe_summary
computation <out>`): slides match the closed form v^2 / (2 mu g) within 3 % (PhysX cube 0.503 / 0.502 / 0.501 at
dt / 1, 2, 4 against 0.50; PhysX mug 0.405 against 0.40; Newton cube 1.02 against 1.0; 1, 16 and 64 envs equal to
1e-5 m) except **the Newton mug: mu_eff 1.94 (1.84 at dt / 4) against the model's 1.0** (stops in 6.6 mm, closed
form 12.7 mm), open (A48: one-at-a-time toggles owed). Drops of 5-50 cm gain no energy anywhere; PhysX
bag_of_cookies (restitution 0.4) rebounds 8-19 % of 20 cm, Newton under 0.5 %. At rest for 10 s PhysX tips one
wineglass in 16 by 10.5 degrees and creeps bag_of_cookies 0.7-2.1 mm. Incline and toggles not run.

Hand (P8.5, `tooling/physics/hand_probe.py`, GPU; `probe_summary hand`), DROID: the Robotiq squeezes a 3 cm cube with
62 N on both engines (the 4 N m drive effort is the cap; the 2F-85's sheet gives 20-235 N), a 0.40 kg bottle with
110 N (PhysX) / 70 N (Newton); no restart at each gripper command (force spread over the last second <= 0.08 N). A
cube is carried 15 cm up, held 5 s and moved 20 cm in 0.4 s without slip on either engine; the PhysX bottle slips
8 cm in the grasp during the lift (the 0.35 / 0.30 SimReady material averaged with the pad), then holds.
stack_cubes: the probe's approach missed (no data). P8.5.3 and P8.5.4 not run.

Credit (P8.4.1, `uv run python -m tooling.physics.credit_table <out>` on the scoring probe's output, branch
`p8-scoring`): DROID 8 twins x {Default, VB-POSE} x {hold, noise, sweep, push}, G1D and YAM_bimanual x {hold, noise},
the pi0.5 replay of 7 tasks, both presets, seed 1234 (206 cells, 3,296 episodes). hold and push earn nothing; noise
earns REACH only (99 episodes) and GRASP on G1D (8: 7 on PhysX, 1 with LIFT_SLIGHT on Newton; S3); the DROID sweep turns push_switch on, the task's success, in 7 / 32
PhysX and 11 / 32 Newton episodes (the rocker's 1 N m limit is not delivered, above).

Credit extension, B-HOBJ and V-SC (A48 row 5, 2026-11-20/21, same probe and branch `p8-scoring` `fef3c34` so it stays
comparable; seed 1234, 16 episodes per cell): DROID 8 twins x {hold, noise, sweep, push}, G1D / YAM / YAM_bimanual /
YAM_crank_bimanual x {hold, noise}, both presets: 367 cells, 5,872 episodes. Same picture as Default / VB-POSE. hold
and push earn nothing anywhere; YAM, YAM_bimanual and YAM_crank_bimanual earn nothing under noise either. DROID noise
earns REACH on push_switch only (8 / 16 per kind and preset); the DROID sweep turns push_switch on in 5 + 4 PhysX and
2 + 3 Newton episodes of 16 per kind (B-HOBJ + V-SC; the rocker is accepted as is, maintainer 2026-11-21). G1D noise is
the only source of forbidden grasp-side credit (S3): GRASP 4 (Newton, B-HOBJ) and 12 + 1 LIFT_SLIGHT (PhysX), on
pick_spoon and put_banana_into_box, beside REACH in 30-39 episodes per kind. The prepared fixes: GRASP lowers 8, LIFT
1, place_into / support / geometry none; no success flips (gate base == live passes). A repeat of 28 DROID cells on the
second holder credits identically. Not run: shared V-SC push_switch (the planner refuses it, "no replaceable distractor
slots", every robot, by design) and G1D PhysX noise V-SC rotate_marker, which crashes twice in the report row:
`realm/shared_eval.py` names the failing stage as `stages[len(reached)]`, an IndexError when an episode passed every
stage at some step without the success holding (and the wrong stage when stages pass out of order); open.
