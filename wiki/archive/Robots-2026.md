# Robots: history (2026)

Moved verbatim out of code comments and docstrings of `realm/robots/` on 2026-11-16 (comment diet, rule 7 of
[Code-Quality-Plan](../Code-Quality-Plan.md)). The code keeps the constraint in one line; this page keeps the
measurements and reasoning behind it. The live page is [Robots](../Robots.md).

## Robot collider contact offset (`robot_cfg.py`, `build_articulation_cfg`)

"OmniGibson (REALM 1.x/2.5) set every collider to a 1 mm contact / 0 rest offset
(prims/rigid_prim.py DEFAULT_CONTACT_OFFSET). The 2.5 droid.usd authors 2 cm, with which
panda_link5 and panda_link7 start in contact at the reset pose (~90 kN on PhysX)."

## Gravity on Newton (`robot_cfg.py`, `build_articulation_cfg`)

"MuJoCo-Warp has no per-body gravity switch and ignores physxRigidBody:disableGravity
(measured: the DROID arm sagged 0.18 m on Newton, held on PhysX); full body gravity
compensation is its equivalent."

## DROID rotation error (`droid_control.py`, `pose_delta`)

"The absolute rotation error is DROID's ``angle_diff`` (``droid/misc/transformations.py``, also
REALM 1.x ``helpers.pose_diff``): the base-frame relative rotation ``target * current⁻¹`` as
extrinsic xyz Euler, which the effector takes as a base-frame angular velocity. Subtracting the
Euler angles component-wise is only equivalent near zero yaw; at large yaw it turns roll/pitch
errors about the wrong axes and the rotation loop diverges."

## DROID Coriolis model (`droid_control.py`, `DroidDynamics`)

"A batch of ``n`` envs runs through one MuJoCo model holding ``n`` independent copies of the
Panda, each welded to the world, so one call per MuJoCo stage serves every env. The copies share
no dof and each body's tree root is its own ``panda_link0``, so every env's RNE runs the same
operations in the same order as a single-arm model (tests check bitwise equality against
``mj_forward`` on the single-arm model)."

## IK worker sharding (`ik_worker.py`)

"Each env keeps its own native solver (measured stateless: a reused solver returns what a fresh one does). With
``shards > 1`` the envs are split into fixed contiguous slices, one worker process per slice, so env
``i`` always meets the same solver it would have met in a single worker; requests go to every shard
before any reply is read, so the slices solve concurrently."

## DROID EE solver constants (`robot_ik/robot_ik_solver.py`)

- "These two are the safety clamp on every commanded cartesian motion -- droid_ee_controller deliberately
  does NOT pre-clamp because everything passes through these on the way to the solver."
- "Only sets the effector's integration timestep; nothing checks the two agree, so a 5 Hz or 30 Hz platform
  needs this changed alongside its YAML."

## Swappable gripper drive (`grippers.py`)

- Module: "None of the parameters is identified on hardware; measurements and the A/B switches are in
  wiki/Grippers.md."
- `physx_jaw_mode`: "`split` (default): both jaws driven, half the servo each, and coupled by a mimic joint,
  as one servo's gear train couples them. `free` (A/B): the same drives without the mimic; once both drives
  saturate on a grasp the jaw pair is free to swing together. `mimic` (A/B): the right jaw carries the whole
  servo and the left follows it, which leaks torque into the arm when the jaws squeeze each other."
