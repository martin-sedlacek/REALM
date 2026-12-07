"""Contact-sensor layout for the scoring predicates; same bodies per env (sensor_base.py:259; contact_sensor.py:383 / :309)."""
from __future__ import annotations

from isaaclab.sensors import ContactSensorCfg

from realm.robots.definition import RobotDefinition
from realm.sim.layout import (
    SceneLayout,
    check_uniform_body_counts,
    contact_filter_exprs,
)
from realm.sim.scene_handles import ContactLayout

ROBOT_LINKS_EXPR = "{ENV_REGEX_NS}/Robot/.*"


def _sensor_cfg(prim_path: str, filters: list):
    return ContactSensorCfg(prim_path=prim_path, update_period=0.0, history_length=0,
                            filter_prim_paths_expr=list(filters), track_friction_forces=False)


def contact_sensor_cfgs(layout: SceneLayout, definition: RobotDefinition, main_names: list,
                        target_name: str | None, usd_body_paths, body_count, link_path=str) -> tuple:
    """(ContactLayout, {scene key: ContactSensorCfg}) for the wave; raises when body counts differ between envs.

    The finger and robot-main sensors filter on every name in ``main_names`` (the wave's main objects, env 0's
    first); each env reads the columns of its own object (``DroidWaveLogic._bind``).
    """
    # Isaac Lab 3.0.0 isaaclab_physx contact_sensor.py:401 passes these as one filter list per sensor body;
    # omni.physics.tensors api.py:398: every pattern matches one body per env, columns in pattern order. Newton
    # gives each world its own counterpart columns (newton sensor_contact.py:241). VERIFY-IN-CONTAINER: with
    # several names, every env's row holds every name's columns (each name is in every env of an SB-NOUN wave).
    main_filters, main_filter_names = [], []
    for name in main_names:
        check_uniform_body_counts(layout, name, body_count)
        exprs = contact_filter_exprs(layout, name, usd_body_paths, body_count)
        main_filters += exprs
        main_filter_names += [name] * len(exprs)
    target_filters = []
    if target_name is not None:
        check_uniform_body_counts(layout, target_name, body_count)
        target_filters = contact_filter_exprs(layout, target_name, usd_body_paths, body_count)

    finger_keys = [f"contact_finger_{k}" for k in range(len(definition.finger_links))]
    cfgs = {key: _sensor_cfg(f"{{ENV_REGEX_NS}}/Robot/{link_path(link)}", main_filters)
            for key, link in zip(finger_keys, definition.finger_links)}
    cfgs["contact_robot_main"] = _sensor_cfg(ROBOT_LINKS_EXPR, main_filters)
    target_key = None
    if target_filters:
        target_key = "contact_robot_target"
        cfgs[target_key] = _sensor_cfg(ROBOT_LINKS_EXPR, target_filters)
    cfgs["contact_robot_self"] = _sensor_cfg(ROBOT_LINKS_EXPR, [ROBOT_LINKS_EXPR])
    return ContactLayout(finger_keys=finger_keys, robot_main_key="contact_robot_main",
                         robot_target_key=target_key, robot_self_key="contact_robot_self",
                         main_name=main_names[0], target_name=target_name,
                         main_filters=main_filters, target_filters=target_filters,
                         main_names=list(main_names), main_filter_names=main_filter_names), cfgs
