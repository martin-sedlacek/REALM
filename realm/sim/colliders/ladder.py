"""The collider ladder: which approximation each mesh collider gets (pure decisions, no pxr)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional, Union

from realm.config.engine import ColliderSettings, collider_settings_or_env
from realm.config.shared import THIN_GRASP_FEATURE_M


#: Collider approximations too coarse for a manipulated object (UsdPhysics.MeshCollisionAPI tokens).
COARSE_APPROXIMATIONS = frozenset({"convexHull", "boundingCube", "boundingSphere"})

#: What a coarse collider on a main / target object becomes.
PRECISE_APPROXIMATION = "convexDecomposition"

#: Object roles whose colliders are made precise.
PRECISE_ROLES = frozenset({"main", "target"})

#: Hull / decomposition switch on PhysX (m, 99th percentile concavity_depth): about a Robotiq finger.
PRECISE_MIN_DEPTH_M = 0.015

#: The same switch on Newton (m): at 15 mm a teaspoon's hull widened the pinch and grasps slipped.
NEWTON_PRECISE_MIN_DEPTH_M = 0.010

#: Environment override of :data:`NEWTON_PRECISE_MIN_DEPTH_M` (metres; A/B probes). PhysX never reads it.
NEWTON_DEPTH_ENV = "REALM_NEWTON_PRECISE_MIN_DEPTH_M"

#: Environment switch: ``auto`` (default) or ``legacy`` (main / target hull upgrade and Newton full hulls only).
RULES_ENV = "REALM_COLLIDER_RULES"
#: Probe knob capping Newton's hull vertex count; unset keeps the full hull.
HULL_VERTICES_ENV = "REALM_NEWTON_HULL_VERTICES"
CACHE_ENV, DEFAULT_CACHE_DIR = "REALM_COLLIDER_CACHE", ColliderSettings.collider_cache

#: Pieces per connected component: V-HACD's default maxConvexHulls; 32 x 4 contacts fit DROID's nconmax 800.
MAX_DECOMPOSITION_PIECES = 32

#: A bounding sphere / box replaces a mesh it follows within this everywhere (m, 99th percentile overfill).
PRIMITIVE_TOLERANCE_M = 0.002

#: Bumped whenever the ladder or its thresholds change: collider-gate verdicts of older rules go stale.
COLLIDER_RULES_VERSION = "2026-11-11"


def precise_min_depth(engine: str, settings: ColliderSettings | None = None) -> float:
    """Hull / decomposition switch of :func:`choose_collider` on ``engine`` (m)."""
    if engine != "newton":
        return PRECISE_MIN_DEPTH_M
    depth = collider_settings_or_env(settings).newton_precise_min_depth
    return NEWTON_PRECISE_MIN_DEPTH_M if depth is None else depth


def needs_precise_collider(role, approximation, depth: float = float("inf")) -> bool:
    """Whether an object of ``role`` whose ``approximation`` overfills its mesh by ``depth`` (m) is upgraded."""
    return role in PRECISE_ROLES and approximation in COARSE_APPROXIMATIONS and depth > PRECISE_MIN_DEPTH_M


def collider_rules_mode(settings: ColliderSettings | None = None) -> str:
    """``REALM_COLLIDER_RULES``: ``auto`` (default), ``legacy`` or ``off`` / ``0`` (rules only logged)."""
    return collider_settings_or_env(settings).collider_rules


def newton_hull_vertex_limit(settings: ColliderSettings | None = None):
    "``REALM_NEWTON_HULL_VERTICES`` (probe knob): cap Newton's hull vertex count; unset = the full hull."
    return collider_settings_or_env(settings).newton_hull_vertices


def collider_cache_dir(settings: ColliderSettings | None = None):
    "``$REALM_COLLIDER_CACHE``, else ``~/.cache/realm/colliders``; None when it cannot be created."
    path = os.path.expanduser(collider_settings_or_env(settings).collider_cache)
    try:
        os.makedirs(path, exist_ok=True)
        return path
    except OSError:
        return None


def coacd_workers(settings: ColliderSettings | None = None) -> int:
    """One-thread CoACD child processes at once: ``REALM_COLLIDER_COACD_WORKERS``, else the CPUs this process may run
    on (a Slurm job's cpuset); at least 1."""
    configured = collider_settings_or_env(settings).collider_coacd_workers
    if configured:
        return max(1, int(configured))
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:          # not Linux
        return max(1, os.cpu_count() or 1)


#: A :data:`LADDER` row that keeps the authored approximation.
KEEP = None


@dataclass(frozen=True)
class ColliderCase:
    """What :func:`choose_collider` decides on for one mesh collider; ``depth`` None: :func:`precise_min_depth`."""
    approximation: str
    metrics: dict
    engine: str
    movable: bool = True
    grasped: bool = False
    depth: Optional[float] = None

    @property
    def physx(self) -> bool:
        return self.engine == "physx"

    @property
    def sdf(self) -> bool:
        return self.approximation == "sdf"

    @property
    def thin(self) -> bool:
        "A grasped object thinner than ``THIN_GRASP_FEATURE_M`` on PhysX (mean thickness 2V/A, closed meshes)."
        t = self.metrics.get("thickness", float("nan"))
        return self.physx and self.grasped and t == t and t < THIN_GRASP_FEATURE_M

    def overfill_within(self, key: str, limit: float) -> bool:
        return self.metrics.get(key, float("inf")) <= limit

    @property
    def hull_fits(self) -> bool:
        "The convex hull lies within the hull / decomposition switch of the surface (``concavity_depth``)."
        return self.metrics["concavity_depth"] <= (precise_min_depth(self.engine) if self.depth is None
                                                   else self.depth)


#: The ladder as ordered (rule, predicate, approximation or KEEP) rows; the first that applies decides.
LADDER = (
    ("sphere", lambda c: c.overfill_within("sphere_overfill", PRIMITIVE_TOLERANCE_M), "boundingSphere"),
    ("box", lambda c: c.overfill_within("box_overfill", PRIMITIVE_TOLERANCE_M), "boundingCube"),
    ("static_kept", lambda c: c.physx and not c.movable, KEEP),
    ("physx_sdf", lambda c: c.physx and c.sdf and not c.thin, KEEP),
    ("thin_hull", lambda c: c.hull_fits and c.thin and c.sdf, "convexHull"),
    ("hull", lambda c: c.hull_fits, "convexHull"),
    ("thin_decomposition", lambda c: c.thin and c.sdf, PRECISE_APPROXIMATION),
    ("decomposition", lambda c: c.movable, PRECISE_APPROXIMATION),
    ("scenery_decomposition", lambda c: True, PRECISE_APPROXIMATION),
)


def choose_collider(approximation, metrics: dict, *, engine: str, movable: bool = True, grasped: bool = False,
                    depth: Optional[float] = None):
    """(approximation or None when already that, rule) for one mesh collider: the first LADDER row that holds."""
    case = ColliderCase(approximation or "none", metrics, engine, movable, grasped, depth)
    for rule, applies, new in LADDER:
        if applies(case):
            return (None if new is KEEP or case.approximation == new else new), rule
    raise AssertionError("the last LADDER row always applies")


def effective_depth(part_depth: float, body_depth: Union[float, Callable[[], float]], n_siblings: int,
                    threshold: float) -> float:
    """The ``concavity_depth`` the ladder weighs for one part (m): its whole body's when its own exceeds threshold."""
    if part_depth > threshold and n_siblings > 1:
        return min(part_depth, body_depth() if callable(body_depth) else body_depth)
    return part_depth


def is_static_spawn(spawn_cfg) -> bool:
    """A spawn config that makes the object kinematic (Isaac Lab authors ``kinematicEnabled`` only after spawn)."""
    rigid = getattr(spawn_cfg, "rigid_props", None)
    return bool(getattr(rigid, "kinematic_enabled", False))
