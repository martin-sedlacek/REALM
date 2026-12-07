"""Collider rules applied at spawn on both engines: one ladder derives every mesh collider from the mesh."""

from __future__ import annotations

from realm.sim.colliders.author import (_METRICS_CACHE, ColliderPlanRow, _articulated, _editable,  # noqa: F401
                                        apply_collider_rules, asset_geometry_hash, auto_colliders, body_depth,
                                        is_movable, local_geometry, mesh_colliders, mesh_world_geometry,
                                        newton_full_hulls, part_metrics, plan_colliders,
                                        precise_manipulated_colliders, rigid_body_of)
from realm.sim.colliders.geometry import (concavity_depth, hull_mesh, mesh_metrics, mesh_topology,  # noqa: F401
                                          piece_thickness, solid_properties, surface_gap, weld)
from realm.sim.colliders.ladder import (COARSE_APPROXIMATIONS, COLLIDER_RULES_VERSION, LADDER,  # noqa: F401
                                        MAX_DECOMPOSITION_PIECES, NEWTON_DEPTH_ENV, NEWTON_PRECISE_MIN_DEPTH_M,
                                        PRECISE_APPROXIMATION, PRECISE_MIN_DEPTH_M, PRECISE_ROLES,
                                        PRIMITIVE_TOLERANCE_M, RULES_ENV, ColliderCase, choose_collider,
                                        collider_cache_dir, collider_rules_mode, effective_depth, is_static_spawn,
                                        needs_precise_collider, newton_hull_vertex_limit, precise_min_depth)
from realm.sim.colliders.newton_coacd import (MIN_DECOMPOSITION_PIECES, MIN_PIECE_THICKNESS_M,  # noqa: F401
                                              load_support, support_frame, support_hash, support_hulls,
                                              NEWTON_MIN_PIECE_VOLUME, _cached_pieces, merge_pieces,
                                              piece_volume)
from realm.sim.colliders.mass_properties import (COM_OUTSIDE_TOLERANCE_M, INERTIA_SLACK,  # noqa: F401
                                                 geometric_mass_properties, inertia_problems, part_mass_geometry)

#: The stage side of the mass rule, :mod:`realm.sim.mass`, resolved lazily because it imports this package.
_MASS_NAMES = frozenset({"apply_mass_rule", "body_mass_facts", "material_density", "plan_mass_fixes", "plan_mass_rule"})


def __getattr__(name):
    if name in _MASS_NAMES:
        from realm.sim import mass

        return getattr(mass, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
