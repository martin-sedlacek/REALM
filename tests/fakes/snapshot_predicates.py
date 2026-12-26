"""The DROID snapshot predicates only the legacy reference scorers use (``tests/test_scoring_equivalence.py``,
``tests/frozen_ladders.py``, the fakes): per-``EnvState`` wrappers over ``realm.environments.predicates``."""
from __future__ import annotations

import numpy as np

from realm.config.shared import (CONTACT_FORCE_EPS, GRIPPER_CLOSED_QPOS, GRIPPER_OPEN_QPOS, MOVE_CLOSE_DISTANCE,
                                 REACH_BY_TOUCH_TASK_TYPES, SWITCH_TOGGLE_FRACTION)
from realm.environments.predicates import _out, contact, finger_closure, grasping, joint_fraction, reach, toggled, within
from realm.environments.spec import EnvState, ObjectState


def is_touching(state: EnvState, name: str, eps: float = CONTACT_FORCE_EPS) -> bool:
    """Any robot link's filtered contact force on ``name`` exceeds ``eps``."""
    return contact(state.robot_contact_force.get(name, 0.0), eps)


def finger_contacts(state: EnvState, name: str, eps: float = CONTACT_FORCE_EPS) -> np.ndarray:
    """(2,) bool: which fingers are in contact with ``name``."""
    return contact(state.finger_contact_force.get(name, (0.0, 0.0)), eps)


def is_grasping(state: EnvState, name: str, *, gripper_open: float = GRIPPER_OPEN_QPOS,
                gripper_closed: float = GRIPPER_CLOSED_QPOS) -> bool:
    """:func:`grasping` on a DROID snapshot: both fingers, any link, closure from the gripper joint."""
    return grasping(finger_contacts(state, name), is_touching(state, name),
                    float(finger_closure(state.gripper_joint_pos, gripper_open, gripper_closed)))


def reached(state: EnvState, name: str, task_type: str) -> bool:
    """REACH on a DROID snapshot: drawer tasks need touch; otherwise a finger within REACH_DISTANCE, or touch."""
    return reach(np.asarray(state.finger_positions, float).reshape(-1, 3), state.obj(name).position,
                 is_touching(state, name), touch_only=task_type in REACH_BY_TOUCH_TASK_TYPES)


def move_close(state: EnvState, main: str, target: str,
               threshold: float = MOVE_CLOSE_DISTANCE) -> bool:
    """MOVE_CLOSE on a DROID snapshot: main and target centres within ``threshold``."""
    return within(state.obj(main).position, state.obj(target).position, threshold)


def placed_into(on, inside_, held):
    """PLACE_INTO: on top of or inside the target, and released."""
    return _out((np.asarray(on, bool) | np.asarray(inside_, bool)) & ~np.asarray(held, bool))


def joint_openness(obj: ObjectState) -> float:
    """:func:`joint_fraction` over the joint limits; requires joint_pos and joint_limits."""
    if obj.joint_pos is None or obj.joint_limits is None:
        raise ValueError(f"{obj.name}: no joint state recorded")
    lower, upper = obj.joint_limits
    if upper - lower == 0:
        raise ValueError(f"{obj.name}: degenerate joint limits {obj.joint_limits}")
    return float(joint_fraction(float(obj.joint_pos), lower, upper))


def toggled_on(obj: ObjectState, fraction: float = SWITCH_TOGGLE_FRACTION) -> bool:
    """:func:`toggled` on a DROID switch: beyond ``fraction`` of its joint range."""
    return toggled(joint_openness(obj), fraction)
