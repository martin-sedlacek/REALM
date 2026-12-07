# R2.1 delivery census, declared side (reference)

Generated; do not edit. The reference the GPU dump is compared against (`tooling/physics/delivery_compare.py`, JSON `tests/golden/r15_delivery_declared.json`; tests `tests/test_delivery_reference.py`).

```sh
uv run --locked --with usd-core==26.11 python -m tooling.physics.delivery_compare reference --json tests/golden/r15_delivery_declared.json --page wiki/r15/delivery-declared.md
```

40 cells (DROID x 10 twins x Default / B-HOBJ x physx / newton, seed 1234). Values are what REALM declares, in engine units (kg, m, rad, s, N, N m); `-`: REALM declares nothing, the engine's default applies and the comparison lists the engine's value as `undeclared`. `where` names the declaration.

## Robot, scene and ground, physx (every task and kind)

| entity | record | field | physx | where |
|---|---|---|---|---|
| scene | `scene` | physics_dt | 0.00833333 | realm/sim/presets.py (physx) |
| scene | `scene` | decimation | 8 | realm/sim/presets.py (physx) |
| robot | `panda_joint[1-4]` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | damping | 0 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | effort_limit | 87 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | velocity_limit | 2.175 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint1` | armature | 0.25 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint2` | armature | 0.5 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint3` | armature | 0.25 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint4` | armature | 0.5 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | friction | 0 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[5-7]` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | damping | 0 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | effort_limit | 12 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | velocity_limit | 2.61 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint5` | armature | 0.25 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint6` | armature | 0.15 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint7` | armature | 0.03 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | friction | 0 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `finger_joint` | stiffness | 17 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `finger_joint` | damping | 0.02 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `finger_joint` | effort_limit | 4 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `finger_joint` | velocity_limit | 1.6 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `.*_inner_finger_joint` | stiffness | 0.2 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_joint` | damping | 0.001 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_joint` | effort_limit | 50 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_joint` | velocity_limit | 10 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_knuckle_joint` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*_inner_finger_knuckle_joint` | damping | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | damping | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*_inner_finger_knuckle_joint` | effort_limit | 1 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | effort_limit | 1 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*_inner_finger_knuckle_joint` | velocity_limit | 10 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | velocity_limit | 10 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*` | solver_position_iterations | 16 | realm/robots/robot_cfg.py PHYSX_*_ITERATIONS |
| robot | `.*` | solver_velocity_iterations | 1 | realm/robots/robot_cfg.py PHYSX_*_ITERATIONS |
| robot | `.*` | static_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| robot | `.*` | dynamic_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| robot | `.*` | restitution | 0 | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| robot | `.*` | friction_combine | max | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| support:defaultGroundPlane | `.*` | static_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |
| support:defaultGroundPlane | `.*` | dynamic_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |
| support:defaultGroundPlane | `.*` | restitution | 0 | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |
| support:defaultGroundPlane | `.*` | friction_combine | max | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |

## Robot, scene and ground, newton (every task and kind)

| entity | record | field | newton | where |
|---|---|---|---|---|
| scene | `scene` | physics_dt | 0.00833333 | realm/sim/presets.py (newton) |
| scene | `scene` | decimation | 8 | realm/sim/presets.py (newton) |
| scene | `scene` | substeps | 4 | realm/config/engine.py NEWTON_SUBSTEPS |
| robot | `panda_joint[1-4]` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | damping | 0 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | effort_limit | 87 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | velocity_limit | 2.175 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint1` | armature | 0.25 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint2` | armature | 0.5 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint3` | armature | 0.25 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint4` | armature | 0.5 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[1-4]` | friction | 0 | realm/robots/definitions/droid.yaml actuators.panda_shoulder |
| robot | `panda_joint[5-7]` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | damping | 0 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | effort_limit | 12 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | velocity_limit | 2.61 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint5` | armature | 0.25 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint6` | armature | 0.15 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint7` | armature | 0.03 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `panda_joint[5-7]` | friction | 0 | realm/robots/definitions/droid.yaml actuators.panda_forearm |
| robot | `finger_joint` | stiffness | 17 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `finger_joint` | damping | 0.02 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `finger_joint` | effort_limit | 4 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `finger_joint` | velocity_limit | 1.6 | realm/robots/definitions/droid.yaml actuators.gripper_drive |
| robot | `.*_inner_finger_joint` | stiffness | 0.2 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_joint` | damping | 0.001 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_joint` | effort_limit | 50 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_joint` | velocity_limit | 10 | realm/robots/definitions/droid.yaml actuators.gripper_finger |
| robot | `.*_inner_finger_knuckle_joint` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | stiffness | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*_inner_finger_knuckle_joint` | damping | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | damping | 0 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*_inner_finger_knuckle_joint` | effort_limit | 1 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | effort_limit | 1 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*_inner_finger_knuckle_joint` | velocity_limit | 10 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `right_outer_knuckle_joint` | velocity_limit | 10 | realm/robots/definitions/droid.yaml actuators.gripper_passive |
| robot | `.*` | static_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| robot | `.*` | dynamic_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| robot | `.*` | restitution | 0 | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| robot | `.*` | friction_combine | max | realm/assets/contact_material.py DEFAULT_MU 1, bound by realm/sim/articulation.py robot_spawner |
| support:defaultGroundPlane | `.*` | static_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |
| support:defaultGroundPlane | `.*` | dynamic_friction | 1 | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |
| support:defaultGroundPlane | `.*` | restitution | 0 | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |
| support:defaultGroundPlane | `.*` | friction_combine | max | realm/assets/contact_material.py DEFAULT_MU 1, realm/sim/scene_builder.py ground |

## put_green_block_into_bowl

Plan hashes: Default `b480fb70bf20`, B-HOBJ `db746bb2d490`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:breakfast_table_uhrsex_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:cube | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | mass_total | 0.0189 | 0.0136263 | 0.0189 | 0.0136263 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) (x B-HOBJ) |
| object:cube | `.*` | inertia_diag | [2.835e-06, 2.835e-06, 2.835e-06] | [2.04394e-06, 2.04394e-06, 2.04394e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | [2.04394e-06, 2.04394e-06, 2.04394e-06] | solid uniform primitive of the planned extent and declared mass (x B-HOBJ) |
| object:cube | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:bowl | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | mass_total | 0.589528 | 0.589528 | 0.589528 | 0.589528 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:bowl | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_green_block_into_bowl/bowl/newton (realm/sim/colliders/ladder.py LADDER) |
| object:corkscrew | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:corkscrew | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:corkscrew | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:corkscrew | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:corkscrew | `.*` | mass_total | 0.259 | 0.259 | 0.259 | 0.259 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:corkscrew | `.*` | collider | - | - | [boundingCube, convexHull] | [boundingCube, convexHull] | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_green_block_into_bowl/corkscrew/newton (realm/sim/colliders/ladder.py LADDER) |
| object:table_knife | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:table_knife | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:table_knife | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:table_knife | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:table_knife | `.*` | mass_total | 0.404015 | 0.404015 | 0.404015 | 0.404015 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:table_knife | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_green_block_into_bowl/table_knife/newton (realm/sim/colliders/ladder.py LADDER) |
| object:wineglass | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:wineglass | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:wineglass | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:wineglass | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:wineglass | `.*` | mass_total | 0.0612929 | 0.0612929 | 0.0612929 | 0.0612929 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:wineglass | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_green_block_into_bowl/wineglass/newton (realm/sim/colliders/ladder.py LADDER) |
| object:water_glass | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:water_glass | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:water_glass | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:water_glass | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class glass (material binding (glass)), bound by realm/sim/objects.py |
| object:water_glass | `.*` | mass_total | 0.302987 | 0.302987 | 0.302987 | 0.302987 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:water_glass | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_green_block_into_bowl/water_glass/newton (realm/sim/colliders/ladder.py LADDER) |
| object:bottle_of_wine | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:bottle_of_wine | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:bottle_of_wine | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:bottle_of_wine | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:bottle_of_wine | `.*` | mass_total | 0.51 | 0.51 | 0.51 | 0.51 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:bottle_of_wine | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_green_block_into_bowl/bottle_of_wine/newton (realm/sim/colliders/ladder.py LADDER) |

## pick_spoon

Plan hashes: Default `0144a12ed0d4`, B-HOBJ `2d676368fdca`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:breakfast_table_skczfi_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_skczfi_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_skczfi_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_skczfi_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_2 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_2 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_2 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_2 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_3 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_3 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_3 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:armchair_qplklw_3 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | mass_total | 0.0184219 | 0.0112029 | 0.0184219 | 0.0112029 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) (x B-HOBJ) |
| object:teaspoon | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_spoon/teaspoon/newton (realm/sim/colliders/ladder.py LADDER) |
| object:can_of_soda | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:can_of_soda | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:can_of_soda | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:can_of_soda | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class steel (material binding (family:metal)), bound by realm/sim/objects.py |
| object:can_of_soda | `.*` | mass_total | 0.901852 | 0.901852 | 0.901852 | 0.901852 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:can_of_soda | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_spoon/can_of_soda/newton (realm/sim/colliders/ladder.py LADDER) |
| object:half_apple | `.*` | static_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (hint), bound by realm/sim/objects.py |
| object:half_apple | `.*` | dynamic_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (hint), bound by realm/sim/objects.py |
| object:half_apple | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class produce (hint), bound by realm/sim/objects.py |
| object:half_apple | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class produce (hint), bound by realm/sim/objects.py |
| object:half_apple | `.*` | mass_total | 0.071 | 0.071 | 0.071 | 0.071 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:half_apple | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_spoon/half_apple/newton (realm/sim/colliders/ladder.py LADDER) |
| object:beaker | `.*` | static_friction | 0.2 | 0.2 | 0.2 | 0.2 | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:beaker | `.*` | dynamic_friction | 0.2 | 0.2 | 0.2 | 0.2 | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:beaker | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:beaker | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:beaker | `.*` | mass_total | 0.0116106 | 0.0116106 | 0.0116106 | 0.0116106 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:beaker | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_spoon/beaker/newton (realm/sim/colliders/ladder.py LADDER) |
| object:plate | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:plate | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:plate | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:plate | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:tray | `.*` | static_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:tray | `.*` | dynamic_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:tray | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:tray | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |

## pick_water_bottle

Plan hashes: Default `0d17a21b5672`, B-HOBJ `3b8ee829ea20`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:breakfast_table_zypvuv_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_zypvuv_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_zypvuv_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_zypvuv_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_2 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_2 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_2 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_2 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_3 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_3 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_3 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_eospnr_3 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:pot_plant | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:pot_plant | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:pot_plant | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:pot_plant | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:bottle_of_water | `.*` | static_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bottle_of_water | `.*` | dynamic_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bottle_of_water | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bottle_of_water | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bottle_of_water | `.*` | mass_total | 0.404023 | 1.0615 | 0.404023 | 1.0615 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) (x B-HOBJ) |
| object:bottle_of_water | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_water_bottle/bottle_of_water/newton (realm/sim/colliders/ladder.py LADDER) |
| object:lid | `.*` | static_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:lid | `.*` | dynamic_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:lid | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:lid | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:lid | `.*` | mass_total | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:lid | `.*` | collider | - | - | [boundingCube, convexHull] | [boundingCube, convexHull] | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_water_bottle/lid/newton (realm/sim/colliders/ladder.py LADDER) |
| object:orange | `.*` | static_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | dynamic_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | mass_total | 0.280746 | 0.280746 | 0.280746 | 0.280746 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:orange | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_water_bottle/orange/newton (realm/sim/colliders/ladder.py LADDER) |
| object:bowl | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | mass_total | 0.779066 | 0.779066 | 0.779066 | 0.779066 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:bowl | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/pick_water_bottle/bowl/newton (realm/sim/colliders/ladder.py LADDER) |
| object:frying_pan | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:frying_pan | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:frying_pan | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:frying_pan | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |

## put_banana_into_box

Plan hashes: Default `b4309cf80433`, B-HOBJ `8de7ab55d254`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:coffee_table_mtchfd_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:coffee_table_mtchfd_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:coffee_table_mtchfd_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:coffee_table_mtchfd_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:banana | `.*` | static_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:banana | `.*` | dynamic_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:banana | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:banana | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:banana | `.*` | mass_total | 0.101061 | 0.116294 | 0.101061 | 0.116294 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) (x B-HOBJ) |
| object:banana | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_banana_into_box/banana/newton (realm/sim/colliders/ladder.py LADDER) |
| object:box | `.*` | static_friction | 0.2 | 0.2 | 0.2 | 0.2 | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:box | `.*` | dynamic_friction | 0.2 | 0.2 | 0.2 | 0.2 | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:box | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:box | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class paper (material binding (paper)), bound by realm/sim/objects.py |
| object:box | `.*` | mass_total | 0.144374 | 0.144374 | 0.144374 | 0.144374 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass |
| object:box | `.*` | collider | - | - | - | - | no collider snapshot row registry/put_banana_into_box/box/newton; no collider snapshot row registry/put_banana_into_box/box/physx |
| object:orange | `.*` | static_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | dynamic_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:orange | `.*` | mass_total | 0.280746 | 0.280746 | 0.280746 | 0.280746 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:orange | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_banana_into_box/orange/newton (realm/sim/colliders/ladder.py LADDER) |
| object:lemon | `.*` | static_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:lemon | `.*` | dynamic_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:lemon | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:lemon | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class produce (material binding (family:food)), bound by realm/sim/objects.py |
| object:lemon | `.*` | mass_total | 0.127925 | 0.127925 | 0.127925 | 0.127925 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:lemon | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/put_banana_into_box/lemon/newton (realm/sim/colliders/ladder.py LADDER) |
| object:toy_dice1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | mass_total | 0.0875 | 0.0875 | 0.0875 | 0.0875 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:toy_dice1 | `.*` | inertia_diag | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | solid uniform primitive of the planned extent and declared mass |
| object:toy_dice1 | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:toy_dice2 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | mass_total | 0.0875 | 0.0875 | 0.0875 | 0.0875 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:toy_dice2 | `.*` | inertia_diag | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | solid uniform primitive of the planned extent and declared mass |
| object:toy_dice2 | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |

## rotate_marker

Plan hashes: Default `3ddd499d3649`, B-HOBJ `5cccd7ad1af8`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:kitchen_counter | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:kitchen_counter | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:kitchen_counter | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:kitchen_counter | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:marker | `.*` | static_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:marker | `.*` | dynamic_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:marker | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:marker | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:marker | `.*` | mass_total | 0.0446406 | 0.0167149 | 0.0446406 | 0.0167149 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) (x B-HOBJ) |
| object:marker | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_marker/marker/newton (realm/sim/colliders/ladder.py LADDER) |
| object:ticket | `.*` | static_friction | 0.2 | 0.2 | 0.2 | 0.2 | realm/assets/contact_material.py class paper (hint), bound by realm/sim/objects.py |
| object:ticket | `.*` | dynamic_friction | 0.2 | 0.2 | 0.2 | 0.2 | realm/assets/contact_material.py class paper (hint), bound by realm/sim/objects.py |
| object:ticket | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class paper (hint), bound by realm/sim/objects.py |
| object:ticket | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class paper (hint), bound by realm/sim/objects.py |
| object:ticket | `.*` | mass_total | 0.0049 | 0.0049 | 0.0049 | 0.0049 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:ticket | `.*` | inertia_diag | [6.55885e-07, 2.61589e-06, 3.26667e-06] | [6.55885e-07, 2.61589e-06, 3.26667e-06] | [6.55885e-07, 2.61589e-06, 3.26667e-06] | [6.55885e-07, 2.61589e-06, 3.26667e-06] | solid uniform primitive of the planned extent and declared mass |
| object:ticket | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:bowl | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:bowl | `.*` | mass_total | 0.211218 | 0.211218 | 0.211218 | 0.211218 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:bowl | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_marker/bowl/newton (realm/sim/colliders/ladder.py LADDER) |
| object:jar_of_puree | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:jar_of_puree | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:jar_of_puree | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:jar_of_puree | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class glass (contact noun), bound by realm/sim/objects.py |
| object:jar_of_puree | `.*` | mass_total | 0.220911 | 0.220911 | 0.220911 | 0.220911 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:jar_of_puree | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_marker/jar_of_puree/newton (realm/sim/colliders/ladder.py LADDER) |
| object:teaspoon | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class steel (hint), bound by realm/sim/objects.py |
| object:teaspoon | `.*` | mass_total | 0.053 | 0.053 | 0.053 | 0.053 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:teaspoon | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_marker/teaspoon/newton (realm/sim/colliders/ladder.py LADDER) |
| object:plate | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:plate | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:plate | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |
| object:plate | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (hint), bound by realm/sim/objects.py |

## rotate_mug

Plan hashes: Default `c11a90725576`, B-HOBJ `ec1cbb637abf`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:countertop_qfhqhy_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:countertop_qfhqhy_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:countertop_qfhqhy_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:countertop_qfhqhy_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_slgzfc_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_slgzfc_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_slgzfc_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_slgzfc_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:mug | `.*` | static_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:mug | `.*` | dynamic_friction | 0.5 | 0.5 | 0.5 | 0.5 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:mug | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:mug | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class ceramic (material binding (ceramic)), bound by realm/sim/objects.py |
| object:mug | `.*` | mass_total | 0.323251 | 0.164858 | 0.323251 | 0.164858 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) (x B-HOBJ) |
| object:mug | `.*` | collider | - | - | convexDecomposition | convexDecomposition | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_mug/mug/newton (realm/sim/colliders/ladder.py LADDER) |
| object:chocolate_bar | `.*` | static_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class food (hint), bound by realm/sim/objects.py |
| object:chocolate_bar | `.*` | dynamic_friction | 0.3 | 0.3 | 0.3 | 0.3 | realm/assets/contact_material.py class food (hint), bound by realm/sim/objects.py |
| object:chocolate_bar | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class food (hint), bound by realm/sim/objects.py |
| object:chocolate_bar | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class food (hint), bound by realm/sim/objects.py |
| object:chocolate_bar | `.*` | mass_total | 0.1 | 0.1 | 0.1 | 0.1 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:chocolate_bar | `.*` | collider | - | - | [boundingCube, convexHull] | [boundingCube, convexHull] | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_mug/chocolate_bar/newton (realm/sim/colliders/ladder.py LADDER) |
| object:tea_bag | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:tea_bag | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:tea_bag | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:tea_bag | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:tea_bag | `.*` | mass_total | 0.042 | 0.042 | 0.042 | 0.042 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:tea_bag | `.*` | inertia_diag | [8.75e-06, 1.19e-05, 1.435e-05] | [8.75e-06, 1.19e-05, 1.435e-05] | [8.75e-06, 1.19e-05, 1.435e-05] | [8.75e-06, 1.19e-05, 1.435e-05] | solid uniform primitive of the planned extent and declared mass |
| object:tea_bag | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:bag_of_cookies | `.*` | static_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bag_of_cookies | `.*` | dynamic_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bag_of_cookies | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bag_of_cookies | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class plastic (material binding (plastic)), bound by realm/sim/objects.py |
| object:bag_of_cookies | `.*` | mass_total | 0.0931629 | 0.0931629 | 0.0931629 | 0.0931629 | realm/assets/mass_rule.py via realm/environments/masses.plan_mass; realm/assets/mass_rule.py via realm/environments/masses.plan_mass (PhysX spawns the shipped SimReady package: its mass rule input is the package) |
| object:bag_of_cookies | `.*` | collider | - | - | convexHull | convexHull | shipped package (realm/assets/shipped.py); tests/golden/collider_snapshot.json registry/rotate_mug/bag_of_cookies/newton (realm/sim/colliders/ladder.py LADDER) |

## stack_cubes

Plan hashes: Default `83272556110c`, B-HOBJ `ea886178ed4a`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:breakfast_table_idnnmz_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_idnnmz_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_idnnmz_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_idnnmz_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_2 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_2 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_2 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_2 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:cube | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube | `.*` | mass_total | 0.0189 | 0.01127 | 0.0189 | 0.01127 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) (x B-HOBJ) |
| object:cube | `.*` | inertia_diag | [2.835e-06, 2.835e-06, 2.835e-06] | [1.6905e-06, 1.6905e-06, 1.6905e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | [1.6905e-06, 1.6905e-06, 1.6905e-06] | solid uniform primitive of the planned extent and declared mass (x B-HOBJ) |
| object:cube | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:cube2 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube2 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube2 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube2 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube2 | `.*` | mass_total | 0.0189 | 0.0189 | 0.0189 | 0.0189 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:cube2 | `.*` | inertia_diag | [2.835e-06, 2.835e-06, 2.835e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | solid uniform primitive of the planned extent and declared mass |
| object:cube2 | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:toy_dice2 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice2 | `.*` | mass_total | 0.0875 | 0.0875 | 0.0875 | 0.0875 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:toy_dice2 | `.*` | inertia_diag | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | [3.64583e-05, 3.64583e-05, 3.64583e-05] | solid uniform primitive of the planned extent and declared mass |
| object:toy_dice2 | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:cube4 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube4 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube4 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube4 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube4 | `.*` | mass_total | 0.0189 | 0.0189 | 0.0189 | 0.0189 | realm/sim/objects.py primitive_spawner: the mass rule on its solid (masses.primitive_mass) |
| object:cube4 | `.*` | inertia_diag | [2.835e-06, 2.835e-06, 2.835e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | [2.835e-06, 2.835e-06, 2.835e-06] | solid uniform primitive of the planned extent and declared mass |
| object:cube4 | `.*` | collider | cube | cube | cube | cube | realm/sim/objects.py primitive_spawner |
| object:toy_dice1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:toy_dice1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube3 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube3 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube3 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |
| object:cube3 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact override), bound by realm/sim/objects.py |

## push_switch

Plan hashes: Default `62a6c9bad457`, B-HOBJ `ad2cf9c717bd`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:bottom_cabinet_no_top_vdedzt_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_no_top_vdedzt_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_no_top_vdedzt_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:bottom_cabinet_no_top_vdedzt_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:wall_ahead | `.*` | static_friction | 0.6 | 0.6 | 0.6 | 0.6 | realm/assets/contact_material.py class stone (contact noun), bound by realm/sim/objects.py |
| object:wall_ahead | `.*` | dynamic_friction | 0.6 | 0.6 | 0.6 | 0.6 | realm/assets/contact_material.py class stone (contact noun), bound by realm/sim/objects.py |
| object:wall_ahead | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class stone (contact noun), bound by realm/sim/objects.py |
| object:wall_ahead | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class stone (contact noun), bound by realm/sim/objects.py |
| object:light_switch | `.*` | static_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:light_switch | `.*` | dynamic_friction | 0.35 | 0.35 | 0.35 | 0.35 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:light_switch | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:light_switch | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class plastic (hint), bound by realm/sim/objects.py |
| object:light_switch | `rocker_joint` | stiffness | 0.0001 | 0.000203586 | 0.0001 | 0.000203586 | task config articulation (plan) (x B-HOBJ) |
| object:light_switch | `rocker_joint` | damping | 0.002 | 0.00304277 | 0.002 | 0.00304277 | task config articulation (plan) (x B-HOBJ) |
| object:light_switch | `.*/base_link(/.*)?` | collider | cube | cube | cube | cube | asset authored ${REALM_REPO}/custom_assets/realm_switch/switch.usda (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:light_switch | `.*/rocker(/.*)?` | collider | cube | cube | cube | cube | asset authored ${REALM_REPO}/custom_assets/realm_switch/switch.usda (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:light_switch | `.*base_link` | mass | 0.25 | 0.238539 | 0.25 | 0.238539 | realm/config/objects/plan_masses.yaml realm_switch: authored (articulated) (x B-HOBJ) |
| object:light_switch | `.*rocker` | mass | 0.02 | 0.0190831 | 0.02 | 0.0190831 | realm/config/objects/plan_masses.yaml realm_switch: authored (articulated) (x B-HOBJ) |
| object:light_switch | `rocker_joint` | effort_limit | 1e+08 | 2.53361e+08 | 1e+08 | 2.53361e+08 | realm/sim/object_rules.py:8 DEFAULT_TASK_JOINT_EFFORT via realm/sim/objects.py articulated_object_cfg (x B-HOBJ) |
| object:light_switch | `rocker_joint` | velocity_limit | - | - | - | - | not authored on rocker_joint in ${REALM_REPO}/custom_assets/realm_switch/switch.usda: the engine's default |
| object:light_switch | `rocker_joint` | friction | - | - | - | - | not authored on rocker_joint in ${REALM_REPO}/custom_assets/realm_switch/switch.usda: the engine's default |
| object:light_switch | `rocker_joint` | armature | - | - | - | - | not authored on rocker_joint in ${REALM_REPO}/custom_assets/realm_switch/switch.usda: the engine's default |

## open_drawer

Plan hashes: Default `d7380be61ef0`, B-HOBJ `f9152b43afa5`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:breakfast_table_support | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_support | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_support | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_support | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:drawer | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `drawer_joint_00` | stiffness | 0 | 0 | 0 | 0 | task config articulation (plan) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | damping | 200 | 160.178 | 200 | 160.178 | task config articulation (plan) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | lower | 0 | 0 | 0 | 0 | task config articulation (plan) |
| object:drawer | `drawer_joint_00` | upper | 0.3 | 0.3 | 0.3 | 0.3 | task config articulation (plan) |
| object:drawer | `.*/base_link(/.*)?` | collider | convexDecomposition | convexDecomposition | convexDecomposition | convexDecomposition | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_00(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_01(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_02(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_03(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_04(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*drawer_blender_cut_00` | mass | 0.32165 | 0.25505 | 0.32165 | 0.25505 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_01` | mass | 0.32165 | 0.25505 | 0.32165 | 0.25505 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_02` | mass | 0.32165 | 0.25505 | 0.32165 | 0.25505 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_03` | mass | 0.32165 | 0.25505 | 0.32165 | 0.25505 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_04` | mass | 0.32165 | 0.25505 | 0.32165 | 0.25505 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | effort_limit | 1e+08 | 4.97871e+07 | 1e+08 | 4.97871e+07 | task config articulation (plan) max_effort via realm/sim/objects.py articulated_object_cfg (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | velocity_limit | 0.1 | 0.230723 | 0.1 | 0.230723 | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (left in effect by realm/sim/objects.py articulated_object_cfg) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | friction | 1 | 0.876206 | 1 | 0.876206 | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (left in effect by realm/sim/objects.py articulated_object_cfg) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | armature | 0.1 | 0.1 | 0.1 | 0.1 | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (left in effect by realm/sim/objects.py articulated_object_cfg) |
| object:drawer | `drawer_joint_01` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_01` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_02` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_02` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_03` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_03` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_04` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_04` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |

## close_drawer

Plan hashes: Default `e66b9239d757`, B-HOBJ `88d65c07e913`.

| entity | record | field | physx Default | physx B-HOBJ | newton Default | newton B-HOBJ | where |
|---|---|---|---|---|---|---|---|
| object:breakfast_table_support | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_support | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_support | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_support | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:breakfast_table_uhrsex_0 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:straight_chair_pmpwwi_1 | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (contact noun), bound by realm/sim/objects.py |
| object:drawer | `.*` | static_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `.*` | dynamic_friction | 0.4 | 0.4 | 0.4 | 0.4 | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `.*` | restitution | 0 | 0 | 0 | 0 | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `.*` | friction_combine | max | max | max | max | realm/assets/contact_material.py class wood (hint), bound by realm/sim/objects.py |
| object:drawer | `drawer_joint_00` | stiffness | 0 | 0 | 0 | 0 | task config articulation (plan) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | damping | 200 | 517.616 | 200 | 517.616 | task config articulation (plan) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | lower | 0 | 0 | 0 | 0 | task config articulation (plan) |
| object:drawer | `drawer_joint_00` | upper | 0.3 | 0.3 | 0.3 | 0.3 | task config articulation (plan) |
| object:drawer | `.*/base_link(/.*)?` | collider | convexDecomposition | convexDecomposition | convexDecomposition | convexDecomposition | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_00(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_01(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_02(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_03(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*/drawer_blender_cut_04(/.*)?` | collider | convexHull | convexHull | convexHull | convexHull | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (articulated: collider rules skipped, realm/sim/colliders/author.py) |
| object:drawer | `.*drawer_blender_cut_00` | mass | 0.32165 | 0.156886 | 0.32165 | 0.156886 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_01` | mass | 0.32165 | 0.156886 | 0.32165 | 0.156886 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_02` | mass | 0.32165 | 0.156886 | 0.32165 | 0.156886 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_03` | mass | 0.32165 | 0.156886 | 0.32165 | 0.156886 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `.*drawer_blender_cut_04` | mass | 0.32165 | 0.156886 | 0.32165 | 0.156886 | realm/config/objects/plan_masses.yaml impact_drawer: mass rule (articulated, no authored mass): wood 700 kg/m^3 (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | effort_limit | 1e+08 | 5.15268e+07 | 1e+08 | 5.15268e+07 | task config articulation (plan) max_effort via realm/sim/objects.py articulated_object_cfg (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | velocity_limit | 0.1 | 0.250193 | 0.1 | 0.250193 | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (left in effect by realm/sim/objects.py articulated_object_cfg) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | friction | 1 | 1.25279 | 1 | 1.25279 | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (left in effect by realm/sim/objects.py articulated_object_cfg) (x B-HOBJ) |
| object:drawer | `drawer_joint_00` | armature | 0.1 | 0.1 | 0.1 | 0.1 | asset authored ${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd (left in effect by realm/sim/objects.py articulated_object_cfg) |
| object:drawer | `drawer_joint_01` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_01` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_02` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_02` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_03` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_03` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_04` | stiffness | 2000 | 2000 | 2000 | 2000 | realm/sim/layout.py:19 LOCK_STIFFNESS via realm/sim/objects.py articulated_object_cfg (locked joint) |
| object:drawer | `drawer_joint_04` | damping | 100 | 100 | 100 | 100 | realm/sim/layout.py:20 LOCK_DAMPING via realm/sim/objects.py articulated_object_cfg (locked joint) |
