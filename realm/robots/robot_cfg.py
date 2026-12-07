"""RobotDefinition + RobotSpec -> Isaac Lab ``ArticulationCfg`` (container only).

3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab/assets/articulation/articulation_cfg.py      ArticulationCfg(prim_path, spawn, init_state, actuators)
  isaaclab/assets/asset_base_cfg.py                     InitialStateCfg(pos, rot xyzw); collision_group
  isaaclab/sim/spawners/from_files/from_files_cfg.py   UsdFileCfg(usd_path, variants, scale, rigid_props,
                                                         articulation_props, activate_contact_sensors, fix_root_link)
  isaaclab_physx/sim/schemas/schemas_cfg.py:167,653    PhysxRigidBodyCfg(disable_gravity, max_depenetration_velocity),
                                                         PhysxArticulationCfg(enabled_self_collisions, solver_*_iteration_count)
  isaaclab_newton/sim/schemas/schemas_cfg.py:748       NewtonArticulationCfg(self_collision_enabled)
  isaaclab/actuators/actuator_pd_cfg.py:9              ImplicitActuatorCfg
  isaaclab/actuators/actuator_base_cfg.py              joint_names_expr, stiffness, damping, joint_effort_limit,
                                                         joint_velocity_limit, armature, friction, viscous_friction
  isaaclab_assets/robots/franka.py                     FRANKA_ROBOTIQ_GRIPPER_CFG (the template this follows)
"""
from __future__ import annotations

import functools

from realm.robots.definition import RobotDefinition, effective_actuators

#: The GPU solver runs the scene maximum (the objects' 16/1, as 8/0 did); the Robotiq's authored 64/1 is not in effect.
PHYSX_POSITION_ITERATIONS = 16
PHYSX_VELOCITY_ITERATIONS = 1
MAX_DEPENETRATION_VELOCITY = 5.0
#: ActuatorGroup fields passed on only when set, and their ImplicitActuatorCfg names.
_OPTIONAL_ACTUATOR_FIELDS = (("effort_limit", "joint_effort_limit"), ("velocity_limit", "joint_velocity_limit"),
                             ("armature", "armature"), ("friction", "friction"),
                             ("viscous_friction", "viscous_friction"))


def actuator_kwargs(group) -> dict:
    """``ImplicitActuatorCfg`` keyword arguments of one ActuatorGroup (host: plain values, tests pin them)."""
    kwargs = dict(joint_names_expr=list(group.joints), stiffness=group.stiffness, damping=group.damping)
    for field, name in _OPTIONAL_ACTUATOR_FIELDS:
        if getattr(group, field) is not None:
            kwargs[name] = getattr(group, field)
    return kwargs


def _actuator_cfg(group):
    from isaaclab.actuators import ImplicitActuatorCfg

    return ImplicitActuatorCfg(**actuator_kwargs(group))


def physics_actuators(definition: RobotDefinition, physics_family: str, spec_overrides=None) -> dict:
    "Actuator groups: the definition's, then ``actuators_by_physics[family]``, then the spec's overrides (win)."
    overrides = {group: dict(values) for group, values in
                 definition.actuators_by_physics.get(physics_family, {}).items()}
    for group, values in (spec_overrides or {}).items():
        overrides.setdefault(group, {}).update(values)
    return effective_actuators(definition, overrides)


def robot_variants(definition: RobotDefinition, physics_family: str) -> dict:
    variants = dict(definition.variants)
    variants.update(definition.variants_by_physics.get(physics_family, {}))
    return variants


@functools.lru_cache(maxsize=None)
def _rigid_body_paths(usd_path: str, variants: tuple) -> dict:
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    for name, selection in variants:
        root.GetVariantSets().GetVariantSet(name).SetVariantSelection(selection)
    paths: dict = {}
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            paths.setdefault(prim.GetName(), []).append(str(prim.GetPath().MakeRelativePath(root.GetPath())))
    return paths


def robot_link_path(definition: RobotDefinition, physics_family: str, link: str) -> str:
    "Path of ``link`` below the robot prim (the Nucleus Franka nests the Robotiq links)."
    variants = tuple(sorted(robot_variants(definition, physics_family).items()))
    matches = _rigid_body_paths(definition.expanded_usd_path(), variants).get(link, [])
    if len(matches) != 1:
        raise ValueError(f"{definition.name}: expected one rigid body named {link!r}, found {matches}")
    return matches[0]


def initial_joint_pos(definition: RobotDefinition, reset_joint_pos) -> dict:
    """``init_state.joint_pos``: the arm at ``reset_joint_pos``, the gripper open, followers at 0."""
    reset = list(reset_joint_pos) if reset_joint_pos else list(definition.reset_joint_pos)
    if len(reset) != definition.num_arm_joints:
        raise ValueError(f"reset_joint_pos has {len(reset)} entries, the definition "
                         f"{definition.num_arm_joints} arm joints")
    joint_pos = {name: float(q) for name, q in zip(definition.arm_joints, reset)}
    joint_pos.update(definition.gripper_joint_pos_dict)
    return joint_pos


#: OmniGibson's DEFAULT_CONTACT_OFFSET (m), applied to every robot collider.
ROBOT_CONTACT_OFFSET = 0.001


def build_articulation_cfg(definition: RobotDefinition, robot_spec, preset,
                           prim_path: str = "{ENV_REGEX_NS}/Robot"):
    """ArticulationCfg of the robot prototype; ``init_state.pos`` is env-frame, ``base_height`` above
    ``robot_spec.position`` (the reset adds the env origin)."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg, NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxCollisionCfg, PhysxRigidBodyCfg

    from realm.sim.articulation import robot_spawner

    base_height = float(robot_spec.base_height) if robot_spec.base_height else definition.base_height
    pos = (float(robot_spec.position[0]), float(robot_spec.position[1]),
           float(robot_spec.position[2]) + base_height)
    rot = tuple(float(v) for v in robot_spec.orientation)

    spawn = sim_utils.UsdFileCfg(
        usd_path=definition.expanded_usd_path(),
        variants=robot_variants(definition, preset.physics_family) or None,
        activate_contact_sensors=True,
        # the USD's authored 2 cm puts panda_link5 and panda_link7 in contact at the reset pose
        collision_props=PhysxCollisionCfg(contact_offset=ROBOT_CONTACT_OFFSET, rest_offset=0.0),
        **({"func": robot_spawner(definition.joint_frame_overrides, definition.self_contact_unit,
                                  definition.flange_coupler, definition.gripper_linkage_limits)}
           if definition.joint_frame_overrides or definition.self_contact_unit or definition.flange_coupler
           or definition.gripper_linkage_limits else {}),
        # MuJoCo-Warp ignores physxRigidBody:disableGravity; full gravity compensation is its equivalent
        # (isaaclab_newton/sim/schemas/schemas_cfg.py MujocoRigidBodyCfg).
        rigid_props=[PhysxRigidBodyCfg(disable_gravity=definition.disable_gravity,
                                       max_depenetration_velocity=MAX_DEPENETRATION_VELOCITY),
                     MujocoRigidBodyCfg(gravcomp=1.0 if definition.disable_gravity else None)],
        articulation_props=[
            PhysxArticulationCfg(enabled_self_collisions=definition.self_collisions,
                                 solver_position_iteration_count=PHYSX_POSITION_ITERATIONS,
                                 solver_velocity_iteration_count=PHYSX_VELOCITY_ITERATIONS),
            NewtonArticulationCfg(self_collision_enabled=definition.self_collisions),
        ],
    )
    actuators = {name: _actuator_cfg(group) for name, group in
                 physics_actuators(definition, preset.physics_family, robot_spec.actuator_overrides).items()}
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=pos, rot=rot, joint_pos=initial_joint_pos(definition, robot_spec.reset_joint_pos)),
        actuators=actuators,
        soft_joint_pos_limit_factor=1.0,
    )
