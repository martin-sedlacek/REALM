"""Newton's importer on REALM's CoACD route (realm/sim/colliders/newton_coacd.py), installed once per Newton process.

``coacd.run_coacd`` becomes :func:`realm.sim.colliders.newton_coacd.run_filtered` (one-thread child processes, cached),
and ``ModelBuilder.approximate_meshes(method="coacd")`` (newton 1.6.1 ``_src/sim/builder.py:8248``) first builds the
batch's components in a pool of such children (:func:`realm.sim.colliders.newton_coacd.prefetch`), so the importer's
own calls read them from the cache in its order. Each component's hull test is in metres at its shape's scale: the
batch is split by scale only when a component's test differs between its scales
(:func:`realm.sim.colliders.newton_coacd.scale_groups`).
"""
from __future__ import annotations

import coacd
import newton
from newton._src.utils.mesh import split_mesh_components

from realm.sim.colliders import newton_coacd
from realm.sim.colliders.ladder import collider_rules_mode
from realm.sim.colliders.newton_coacd import importer_requests, prefetch, run_filtered, scale_groups


def install() -> None:
    "Route Newton's CoACD calls through child processes and the pool; idempotent."
    if not getattr(coacd.run_coacd, "_realm_filtered", False):
        run_filtered._realm_filtered = True
        coacd.run_coacd = run_filtered
    approximate = newton.ModelBuilder.approximate_meshes
    if getattr(approximate, "_realm_prefetch", False):
        return

    # Newton's signature (builder.py:8248): the named options are not CoACD settings, the rest (remeshing_kwargs) are.
    def approximate_meshes(self, method="convex_hull", shape_indices=None, raise_on_failure=False,
                           keep_visual_shapes=False, **remeshing_kwargs):
        options = dict(raise_on_failure=raise_on_failure, keep_visual_shapes=keep_visual_shapes, **remeshing_kwargs)
        if method != "coacd" or shape_indices is None or collider_rules_mode() != "auto":
            return approximate(self, method, shape_indices, **options)
        requests = importer_requests(self, shape_indices, remeshing_kwargs, split_mesh_components)
        prefetch(requests)
        done = set()
        for shapes, scales in scale_groups(requests):
            newton_coacd._SCALES.clear()
            newton_coacd._SCALES.update(scales)
            try:
                done |= set(approximate(self, method, shapes, **options) or ())
            finally:
                newton_coacd._SCALES.clear()
        return done

    approximate_meshes._realm_prefetch = True
    newton.ModelBuilder.approximate_meshes = approximate_meshes
