"""The handheld pair's Isaac Lab articulation config (container only): the authored USD (``realm.sim.handheld_usd``)
fixed at its root, gravity off on the hands (an operator holds them), the chain drives critically damped
(``realm.robots.handheld.controller.drive_gains``) and the fingers saturating at the jaw force limit
(``realm.robots.handheld.jaw.JawModel.drives``). One config for PhysX and Newton.
"""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from realm.robots.handheld.controller import drive_gains
from realm.sim.articulation import fixed_root_spawner
from realm.sim.handheld_usd import author_pair


def articulation_cfg(robot, prim_path="{ENV_REGEX_NS}/Robot"):
    """``robot`` (a ``HandheldRobot``) as an ``ArticulationCfg``.

    Isaac Lab 3.0.0: assets/articulation/articulation_cfg.py:21; actuators/actuator_pd_cfg.py:21;
    sim/spawners/from_files/from_files_cfg.py:238. VERIFY-IN-CONTAINER: the chain's implicit drives track the
    reference on both engines; the mimic keeps the fingers mirrored; gravity off on every hand body."""
    gains = drive_gains(robot.spec)
    chain = [j for side in robot.sides for j in robot.arm_joints[side]]
    by_axis = {j: k % 6 for k, j in enumerate(chain)}
    fingers = robot.jaw.drives(robot.solver_dt)
    finger = {j: fingers[("left", "right")[k % 2]] for k, j in
              enumerate(j for side in robot.sides for j in robot.finger_joints[side])}
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            func=fixed_root_spawner(),
            usd_path=author_pair(robot),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), joint_pos=robot.canonical_to_joint_targets(robot.start_canonical()),
            joint_vel={".*": 0.0}),
        actuators={
            "chain": ImplicitActuatorCfg(
                joint_names_expr=chain,
                stiffness={j: gains.stiffness[a] for j, a in by_axis.items()},
                damping={j: gains.damping[a] for j, a in by_axis.items()},
                joint_effort_limit={j: gains.effort_limit[a] for j, a in by_axis.items()},
                joint_velocity_limit={j: gains.velocity_limit[a] for j, a in by_axis.items()}),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=list(finger),
                stiffness={j: d.stiffness for j, d in finger.items()},
                damping={j: d.damping for j, d in finger.items()},
                joint_effort_limit={j: d.effort_limit for j, d in finger.items()},
                joint_velocity_limit={j: d.velocity_limit for j, d in finger.items()}),
        },
    )


def configure_articulation(robot, stage, robot_paths) -> None:
    "Nothing beyond the authored USD (its filters and mimic are part of the pair's own file)."
