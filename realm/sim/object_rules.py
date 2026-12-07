"""The object cfg's decisions on plain values (:mod:`realm.sim.objects` builds the cfgs)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_TASK_JOINT_EFFORT = 1.0e8     # 1.x cabinet drive max effort
IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)


def _pose_xyzw(translation, quat) -> tuple:
    "((tx, ty, tz), (qx, qy, qz, qw)) of a Gf translation and Gf quaternion."
    imag = quat.GetImaginary()
    return ((float(translation[0]), float(translation[1]), float(translation[2])),
            (float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())))


def cylinder_dims(extent) -> tuple:
    """(axis, radius, height) of a primitive cylinder of native ``extent``: the long axis is the cylinder axis."""
    extent = [float(v) for v in extent]
    axis_idx = int(np.argmax(extent))
    others = [extent[i] for i in range(3) if i != axis_idx]
    return "XYZ"[axis_idx], 0.5 * float(np.mean(others)), extent[axis_idx]


def init_joint_q(articulation: dict, limits) -> float:
    """An articulated object's task-joint start: ``init_pos``, else ``init_openness`` of the limit range (limits' unit)."""
    if articulation.get("init_pos") is not None:
        return float(articulation["init_pos"])
    lower, upper = limits
    return lower + float(articulation.get("init_openness", 0.0)) * (upper - lower)


@dataclass(frozen=True)
class ColliderRulesSpawn:
    "The arguments a :func:`collider_rules_spawner` was built with, kept on it so a restyle can rebuild it."
    base: object
    precise: bool
    newton: bool
    grasped: bool = False
    hints: object = ()
    material: object = None
