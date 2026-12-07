"""Robot profiles supported by the shared PhysX manipulation engine."""

from __future__ import annotations

from realm.robots.g1 import GRIPPER_ROBOTS as G1_GRIPPER_ROBOTS
from realm.robots.g1 import ROBOTS as G1_ROBOTS
from realm.robots.handheld.robot import ROBOTS as HANDHELD_ROBOTS
from realm.robots.unitree_g1 import ROBOTS as UNITREE_ROBOTS
from realm.robots.yam import ROBOTS as YAM_ROBOTS

# The handheld pairs: one profile per device spec in the tree (realm/config/robots/handheld/<device>/spec.yaml).
ROBOTS = {**G1_ROBOTS, **G1_GRIPPER_ROBOTS, **YAM_ROBOTS, **UNITREE_ROBOTS, **HANDHELD_ROBOTS}

# Current maintainer-supported families. Parked profiles stay registered for replay/history.
SUPPORTED_EMBODIMENTS = ("DROID", "YAM", "G1D")
PARKED_PROFILES = ("G1", "G1_unitree", "G1_unitree_native", "G1_specialist", "G1_yubi")
