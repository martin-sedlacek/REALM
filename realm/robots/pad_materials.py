"""Finger pad materials: one sliding friction per hand (``realm/config/robots/grippers/pad_materials.yaml``).

A robot's hand is its mounted gripper module, else its own: the Dex1 on G1 / G1-D, the stock fingers on YAM, the
Robotiq 2F-85 on DROID. Newton gives the hand's pad colliders the hand's coefficient on every arm; PhysX keeps its
own materials and combine modes.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from realm.config.io import load_yaml

PATH = Path(__file__).resolve().parents[1] / "config/robots/grippers/pad_materials.yaml"
#: A robot family's own hand when no gripper module is mounted.
FAMILY_HANDS = {"g1": "dex1", "yam": "yam", "droid": "robotiq_2f85"}


@lru_cache(maxsize=1)
def table() -> dict:
    """{hand: {mu, source, applied}}: this file's rows, then those a robot keeps with its own config
    (``realm/config/robots/<robot>/pad_materials.yaml``, a hand its plugin names as ``pad_hand``)."""
    rows = dict(load_yaml(PATH.read_text()))
    for path in sorted(PATH.parents[1].glob("*/pad_materials.yaml")):
        if path != PATH:
            rows.update(load_yaml(path.read_text()) or {})
    return rows


def hand(robot):
    """The hand ``robot`` carries: its plugin's own ``pad_hand``, its gripper module's name, else its family's own
    (None: no listed hand)."""
    if getattr(robot, "pad_hand", None):
        return robot.pad_hand
    gripper = getattr(robot, "gripper", None)
    if gripper is not None:
        return gripper.name
    if getattr(robot, "model", None) in table():   # a variant with fingers of its own (ABC's crank YAM)
        return robot.model
    return FAMILY_HANDS.get(getattr(robot, "family", None))


def pad_mu(name: str) -> float:
    "The pad sliding friction of hand ``name``."
    return float(table()[name]["mu"])


def pad_contact(name) -> tuple:
    "Hand ``name``'s own pad contact on Newton, (solref [s], solimp (dmin, dmax, width)); None for each it leaves."
    row = table().get(name) or {}
    solimp = row.get("solimp")
    return (None if row.get("solref") is None else float(row["solref"]),
            None if solimp is None else tuple(float(v) for v in solimp))
