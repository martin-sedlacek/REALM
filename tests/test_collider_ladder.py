"""The collider package's pure decisions on hand-made inputs (no pxr, no CoACD): the ladder table, the per-part
depth, Newton's per-component piece merge with CoACD injected, and the spawn log lines."""

import itertools
import os
import types

import numpy as np
import pytest

from realm.config.shared import THIN_GRASP_FEATURE_M
from realm.sim.colliders.ladder import (LADDER, PRECISE_APPROXIMATION, PRIMITIVE_TOLERANCE_M, ColliderCase,
                                        choose_collider, effective_depth, precise_min_depth)
from realm.sim.colliders.newton_coacd import (MAX_DECOMPOSITION_PIECES, MIN_DECOMPOSITION_PIECES,
                                              MIN_PIECE_THICKNESS_M, decomposition_cap, merge_pieces, piece_volume)


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return pts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


# ---- the ladder table ---------------------------------------------------------------------------------

def reference_choose(approximation, metrics, *, engine, movable=True, grasped=False, depth):
    "The if-chain choose_collider was before the table (2026-11-15), kept to pin the table to it."
    a = approximation or "none"
    thickness = metrics.get("thickness", float("nan"))
    thin = engine == "physx" and grasped and thickness == thickness and thickness < THIN_GRASP_FEATURE_M
    if metrics.get("sphere_overfill", float("inf")) <= PRIMITIVE_TOLERANCE_M:
        new, rule = "boundingSphere", "sphere"
    elif metrics.get("box_overfill", float("inf")) <= PRIMITIVE_TOLERANCE_M:
        new, rule = "boundingCube", "box"
    elif engine == "physx" and not movable:
        return None, "static_kept"
    elif engine == "physx" and a == "sdf" and not thin:
        return None, "physx_sdf"
    elif metrics["concavity_depth"] <= depth:
        new, rule = "convexHull", "thin_hull" if thin and a == "sdf" else "hull"
    elif thin and a == "sdf":
        new, rule = PRECISE_APPROXIMATION, "thin_decomposition"
    else:
        new, rule = PRECISE_APPROXIMATION, "decomposition" if movable else "scenery_decomposition"
    return (None if a == new else new), rule


def test_the_table_is_the_ladder_on_every_combination():
    approximations = (None, "none", "sdf", "convexHull", "boundingCube", "boundingSphere", "convexDecomposition")
    sphere = (None, 0.001, 0.01)
    boxes = (None, 0.0015, 0.05)
    depths = (0.004, 0.012, 0.03)
    thickness = (None, float("nan"), 0.001, 0.02)
    n = 0
    for a, s, b, d, t, engine, movable, grasped in itertools.product(
            approximations, sphere, boxes, depths, thickness, ("physx", "newton"), (True, False), (True, False)):
        metrics = dict(concavity_depth=d)
        for key, value in (("sphere_overfill", s), ("box_overfill", b), ("thickness", t)):
            if value is not None:
                metrics[key] = value
        for depth in (0.010, 0.015):
            kw = dict(engine=engine, movable=movable, grasped=grasped)
            assert choose_collider(a, metrics, depth=depth, **kw) == reference_choose(a, metrics, depth=depth, **kw)
            n += 1
    assert n > 10000


def test_ladder_rows_in_order_and_every_rule_reachable():
    assert [rule for rule, _, _ in LADDER] == ["sphere", "box", "static_kept", "physx_sdf", "thin_hull", "hull",
                                               "thin_decomposition", "decomposition", "scenery_decomposition"]
    m = dict(concavity_depth=0.03, thickness=0.001)
    cases = dict(sphere=("none", dict(m, sphere_overfill=0.001), "newton", True, False),
                 box=("none", dict(m, box_overfill=0.001), "newton", True, False),
                 static_kept=("sdf", m, "physx", False, False),
                 physx_sdf=("sdf", m, "physx", True, False),
                 thin_hull=("sdf", dict(m, concavity_depth=0.001), "physx", True, True),
                 hull=("none", dict(m, concavity_depth=0.001), "newton", True, False),
                 thin_decomposition=("sdf", m, "physx", True, True),
                 decomposition=("none", m, "newton", True, False),
                 scenery_decomposition=("none", m, "newton", False, False))
    for rule, (a, metrics, engine, movable, grasped) in cases.items():
        assert choose_collider(a, metrics, engine=engine, movable=movable, grasped=grasped)[1] == rule
    # already at its rung: nothing to author
    assert choose_collider("convexHull", dict(m, concavity_depth=0.001), engine="newton") == (None, "hull")


def test_injected_depth_replaces_the_engine_switch(monkeypatch):
    monkeypatch.setenv("REALM_NEWTON_PRECISE_MIN_DEPTH_M", "0.5")
    m = dict(concavity_depth=0.012)
    assert choose_collider("none", m, engine="newton") == ("convexHull", "hull")               # env: 0.5 m
    assert choose_collider("none", m, engine="newton", depth=0.010)[1] == "decomposition"
    assert ColliderCase("none", m, "newton", depth=0.02).hull_fits
    assert not ColliderCase("none", m, "physx", depth=0.01).hull_fits
    assert precise_min_depth("newton") == 0.5 and precise_min_depth("physx") == 0.015


def test_thin_is_physx_grasped_and_finite_only():
    thin = dict(concavity_depth=0.0, thickness=0.001)
    assert ColliderCase("sdf", thin, "physx", grasped=True).thin
    assert not ColliderCase("sdf", thin, "newton", grasped=True).thin
    assert not ColliderCase("sdf", thin, "physx", grasped=False).thin
    assert not ColliderCase("sdf", dict(thin, thickness=float("nan")), "physx", grasped=True).thin
    assert not ColliderCase("sdf", dict(concavity_depth=0.0), "physx", grasped=True).thin


# ---- the per-part depth -------------------------------------------------------------------------------

def test_effective_depth_measures_against_the_body_only_when_needed():
    never = lambda: pytest.fail("the body depth is only measured for a deep part with siblings")  # noqa: E731
    assert effective_depth(0.005, never, 3, 0.010) == 0.005          # within the switch already
    assert effective_depth(0.030, never, 1, 0.010) == 0.030          # alone on its body
    assert effective_depth(0.030, lambda: 0.004, 2, 0.010) == 0.004  # a cap whose hull reaches into its can
    assert effective_depth(0.030, lambda: 0.050, 2, 0.010) == 0.030  # never deeper than its own
    assert effective_depth(0.030, 0.004, 2, 0.010) == 0.004          # a value works too
    assert effective_depth(0.010, never, 2, 0.010) == 0.010          # at the switch: kept


# ---- Newton's per-component decomposition (CoACD injected) --------------------------------------------

def _mesh(pts, faces):
    return types.SimpleNamespace(vertices=np.asarray(pts, float), indices=np.asarray(faces).reshape(-1))


def test_piece_volume_and_cap():
    assert piece_volume(*box([0, 0, 0], [0.1, 0.2, 0.3])) == pytest.approx(0.006)
    assert piece_volume(*box([1, 1, 1], [1.1, 1.2, 1.3])) == pytest.approx(0.006)          # origin-independent
    assert piece_volume(np.eye(3), [[0, 1, 2]]) == pytest.approx(1 / 6)                      # one tetrahedron
    assert piece_volume(*box([0, 0, 0], [0.001, 0.001, 1e-8])) < 1e-9                         # a decal shell
    assert decomposition_cap(None) == decomposition_cap(0) == decomposition_cap(-1) == MAX_DECOMPOSITION_PIECES
    assert decomposition_cap(64) == MAX_DECOMPOSITION_PIECES and decomposition_cap(8) == 8


def test_a_component_its_hull_follows_never_reaches_coacd():
    run = lambda mesh, cap: pytest.fail("CoACD is not called for a box")  # noqa: E731
    pieces = merge_pieces(run, _mesh(*box([0, 0, 0], [0.02, 0.02, 0.02])), 32, depth=0.010)
    assert len(pieces) == 1 and len(pieces[0][0]) == 8


def _u_shape():
    parts = [box([0, 0, 0], [0.16, 0.03, 0.03]), box([0, 0.03, 0], [0.05, 0.13, 0.03]),
             box([0.11, 0.03, 0], [0.16, 0.13, 0.03])]
    pts = np.concatenate([p for p, _ in parts])
    faces = np.concatenate([f + 8 * i for i, (_, f) in enumerate(parts)])
    return _mesh(pts, faces)


def test_merge_halves_the_cap_until_no_piece_is_thin():
    thin, thick = box([0, 0, 0], [0.05, 0.05, 0.001]), box([0, 0, 0], [0.05, 0.05, 0.01])
    calls = []

    def run(mesh, cap):
        calls.append(cap)
        return [thick, thin] if cap > 8 else [thick]          # thin pieces merge away at 8

    assert merge_pieces(run, _u_shape(), 32, depth=0.010) == [thick]
    assert calls == [32, 16, 8]
    # never below the fewest pieces, even when still thin
    calls.clear()
    assert merge_pieces(lambda m, cap: calls.append(cap) or [thin], _u_shape(), 32, depth=0.010) == [thin]
    assert calls == [32, 16, 8, MIN_DECOMPOSITION_PIECES]
    # zero-volume slivers are dropped before the thickness check; nothing left ends the search
    flat = box([0, 0, 0], [0.05, 0.05, 0.0])
    assert merge_pieces(lambda m, cap: [flat], _u_shape(), 32, depth=0.010) == []
    # the knobs are arguments
    calls.clear()
    assert merge_pieces(lambda m, cap: calls.append(cap) or [thin], _u_shape(), 32, depth=0.010,
                        min_thickness=0.0005) == [thin] and calls == [32]
    assert MIN_PIECE_THICKNESS_M == 0.003


# ---- the spawn log lines ------------------------------------------------------------------------------

def test_log_lines():
    from realm.sim.colliders.report import auto_log, legacy_log, off_log

    assert auto_log({}, 0, []) == "" and legacy_log(0, 0) == "" and off_log([], []) == ""
    assert auto_log({"hull": 2, "box": 1, "mass": 1}, 3, ["obj 1 -> 2 kg"]) == \
        "box 1, hull 2, mass 1; 3 full hulls; mass: obj 1 -> 2 kg"
    assert auto_log({}, 2, []) == "; 2 full hulls"
    assert legacy_log(1, 0) == "1 coarse -> convexDecomposition, 0 full hulls"
    decisions = [dict(decision="estimate", authored_kg=None, mass_kg=0.25),
                 dict(decision="estimate", authored_kg=1.5, mass_kg=0.123456),
                 dict(decision="authored", authored_kg=0.3, mass_kg=0.3)]
    assert off_log([(None, "hull"), ("convexHull", "hull"), ("convexHull", "hull"), ("boundingCube", "box")],
                   decisions) == ("off, as shipped; auto would: box 1, hull 2, mass 1.5->0.123kg 1, "
                                  "mass none->0.25kg 1")


def _rounded_slab(radius=0.005, samples=6000, seed=0):
    "Points of a 1.2 x 0.6 x 0.03 m slab with rounded edges (a desk top's component hull is like it)."
    u = np.random.default_rng(seed).normal(size=(samples, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    core = np.array([0.6, 0.3, 0.015]) - radius
    return np.clip(u * 10, -1, 1) * core + u * radius


@pytest.mark.parametrize("tolerance", [0.0002, 0.0005, 0.001])
def test_reduced_hull_stays_inside_the_full_hull_within_the_tolerance(tolerance):
    from scipy.spatial import ConvexHull

    from realm.sim.colliders.geometry import hull_mesh, reduce_hull

    points = _rounded_slab()
    full_vertices, full_faces = hull_mesh(points)
    vertices, faces = reduce_hull(points, tolerance)
    reduced = ConvexHull(vertices)
    assert len(vertices) < len(np.unique(full_faces)) / 10
    # every reduced vertex is a hull vertex (so the sub-hull is inside), and no point is farther outside it than tol
    assert {tuple(v) for v in vertices} <= {tuple(p) for p in full_vertices[np.unique(full_faces)]}
    assert (points @ reduced.equations[:, :3].T + reduced.equations[:, 3]).max() <= tolerance
    assert faces.shape[1] == 3 and faces.max() < len(vertices)


def test_reduced_hull_keeps_a_hull_that_already_fits():
    from realm.sim.colliders.geometry import reduce_hull

    points, _ = box([0, 0, 0], [0.1, 0.2, 0.3])
    vertices, _ = reduce_hull(points, 0.0005)
    assert len(vertices) == 8
    assert reduce_hull(points, 0) is not None and reduce_hull(np.zeros((3, 3)), 0.001) is None


# ------------------------------------------------------------------------------------------------
# Newton's CoACD route: one-thread child processes, a pool by key, the importer's calls predicted
# ------------------------------------------------------------------------------------------------
def _route(monkeypatch, tmp_path, child):
    from realm.sim.colliders import newton_coacd

    monkeypatch.setattr(newton_coacd, "child_run", child)
    monkeypatch.setattr(newton_coacd, "_PIECES", {})
    monkeypatch.setenv("REALM_COLLIDER_CACHE", str(tmp_path))
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    return newton_coacd


def _fake_child(mesh, cap, settings):
    "Deterministic stand-in for CoACD: two thick boxes placed by the input's first vertex, whatever the cap."
    x = float(np.asarray(mesh.vertices, float).reshape(-1, 3)[0, 0])
    return [box([x, 0, 0], [x + 0.02, 0.02, 0.02]), box([x + 0.03, 0, 0], [x + 0.05, 0.02, 0.02])]


def _rows(meshes, kwargs, scale=(1.0, 1.0, 1.0)):
    "importer_requests rows: (shape, component, kwargs, scale)."
    return [(i, m, kwargs, scale) for i, m in enumerate(meshes)]


def _u_at(x):
    u = _u_shape()
    return _mesh(np.asarray(u.vertices) + [x, 0, 0], u.indices)


def test_pool_results_keep_the_given_order_whatever_finishes_first():
    import time

    from realm.sim.colliders.newton_coacd import pool_map

    def job(i):
        def run():
            time.sleep(0.02 * (5 - i))          # the first job finishes last
            return i
        return run

    assert pool_map([job(i) for i in range(5)], workers=5) == list(range(5))
    assert pool_map([job(i) for i in range(5)], workers=1) == list(range(5))
    assert pool_map([], workers=4) == []


def test_prefetch_builds_each_missing_component_once_and_the_importer_reads_it(monkeypatch, tmp_path):
    calls = []
    nc = _route(monkeypatch, tmp_path, lambda m, cap, s: calls.append(cap) or _fake_child(m, cap, s))
    kwargs = dict(threshold=0.05, mcts_nodes=20, mcts_iterations=5, mcts_max_depth=1, merge=False, max_convex_hull=64)
    meshes = [_u_at(x) for x in (0.0, 1.0, 2.0)]
    counts = nc.prefetch(_rows(meshes + meshes[:1], kwargs), workers=3)
    assert counts["built"] == 3 and counts["cached"] == 0 and len(calls) == 3
    assert len(list(tmp_path.glob("coacd_*.npz"))) == 3
    # the importer's own calls, in its order, read the pool's pieces: no further CoACD
    monkeypatch.setattr(nc, "child_run", lambda *a: pytest.fail("predicted components are not rebuilt"))
    pooled = [nc.run_filtered(m, **kwargs) for m in reversed(meshes)]
    assert [len(p) for p in pooled] == [2, 2, 2]
    # a second process (empty memory) finds them in the cache
    monkeypatch.setattr(nc, "_PIECES", {})
    assert nc.prefetch(_rows(meshes, kwargs), workers=3)["cached"] == 3


def test_pool_and_serial_children_give_identical_pieces(monkeypatch, tmp_path):
    nc = _route(monkeypatch, tmp_path / "pool", _fake_child)
    kwargs = dict(threshold=0.05, merge=False, max_convex_hull=64)
    meshes = [_u_at(x) for x in np.linspace(0, 3, 7)]
    nc.prefetch(_rows(meshes, kwargs), workers=4)
    pooled = [nc.run_filtered(m, **kwargs) for m in meshes]
    _route(monkeypatch, tmp_path / "serial", _fake_child)
    serial = [nc.run_filtered(m, **kwargs) for m in meshes]
    assert nc.support_hash([p for ps in pooled for p in ps]) == nc.support_hash([p for ps in serial for p in ps])


def test_importer_requests_predict_newtons_calls():
    from realm.sim.colliders.newton_coacd import NEWTON_COACD_SETTINGS, importer_requests

    a, b = types.SimpleNamespace(maxhullvert=64), types.SimpleNamespace(maxhullvert=16)
    builder = types.SimpleNamespace(default_mesh_approximation_cfg=types.SimpleNamespace(coacd_threshold=0.05),
                                    shape_source=[a, b, a, None], shape_scale=[(1, 1, 1), (2, 2, 2), (0.5, 1, 1), (1, 1, 1)])
    split = lambda mesh: [(np.eye(3) * k, np.array([0, 1, 2])) for k in (1, 2)]  # noqa: E731 - two components
    requests = importer_requests(builder, [0, 1, 2, 3], dict(threshold=0.1), split)
    # every shape's components with Newton's settings (remeshing kwargs on top) and the shape's scale
    assert [(shape, scale) for shape, _, _, scale in requests] == [(0, (1.0, 1.0, 1.0))] * 2 + [(1, (2.0, 2.0, 2.0))] * 2 \
        + [(2, (0.5, 1.0, 1.0))] * 2
    assert requests[0][2] == dict(NEWTON_COACD_SETTINGS, threshold=0.1, max_convex_hull=64)
    assert requests[2][2]["max_convex_hull"] == 16
    assert np.array_equal(requests[1][1].vertices, np.eye(3) * 2)


def test_the_hull_test_is_in_metres_at_the_shape_scale():
    from realm.sim.colliders.newton_coacd import component_hull

    u = _u_shape()                                    # 28 mm deep in its own units
    assert component_hull(u, 0.010) is None
    assert component_hull(u, 0.010, scale=(0.25, 0.25, 0.25)) is not None          # 7 mm in metres: its hull
    small = _mesh(np.asarray(u.vertices) * 0.3, u.indices)                           # 8.5 mm deep in mesh units
    assert component_hull(small, 0.010) is not None
    assert component_hull(small, 0.010, scale=(1.3, 1.3, 1.0)) is None               # 11 mm once scaled


def test_scale_groups_split_a_batch_only_where_a_hull_test_differs():
    from realm.sim.colliders.newton_coacd import scale_groups

    u = _u_shape()
    small = _mesh(np.asarray(u.vertices) * 0.3, u.indices)
    kw = {}
    same = [(0, u, kw, (1.0, 1.0, 1.0)), (1, u, kw, (2.0, 2.0, 2.0)), (2, small, kw, (1.0, 1.0, 1.0))]
    groups = scale_groups(same, depth=0.010)                 # u is CoACD at both scales: one call, Newton's order
    assert [g[0] for g in groups] == [[0, 1, 2]]
    differ = [(0, small, kw, (1.0, 1.0, 1.0)), (1, u, kw, (1.0, 1.0, 1.0)), (2, small, kw, (1.3, 1.3, 1.0))]
    groups = scale_groups(differ, depth=0.010)               # small: hull at 1, CoACD at 1.3 -> one call per scale
    assert [g[0] for g in groups] == [[0, 1], [2]]
    assert list(groups[1][1].values()) == [(1.3, 1.3, 1.0)]


def test_coacd_workers_follow_the_knob_then_the_job():
    from realm.config.engine import ColliderSettings
    from realm.sim.colliders.ladder import coacd_workers

    assert coacd_workers(ColliderSettings(collider_coacd_workers=3)) == 3
    assert coacd_workers(ColliderSettings()) == len(os.sched_getaffinity(0))
    assert ColliderSettings.from_env({"REALM_COLLIDER_COACD_WORKERS": "5"}).collider_coacd_workers == 5


def test_the_support_route_is_the_same_in_a_pool(monkeypatch):
    from realm.sim.colliders import newton_coacd as nc

    rule = dict(decomposition=dict(max_pieces=32, seed=0), hull_tolerance_m=0.0005, max_hull_vertices=64,
                max_hull_faces=64, max_hull_extent_ratio=50)
    parts = [_u_at(x) for x in (0.0, 0.5, 1.0)]
    mesh = _mesh(np.concatenate([p.vertices for p in parts]),
                 np.concatenate([np.asarray(p.indices).reshape(-1, 3) + 24 * i for i, p in enumerate(parts)]))
    run = lambda m, cap, settings: _fake_child(m, cap, settings)  # noqa: E731
    hashes = []
    for workers in (1, 3):
        monkeypatch.setenv("REALM_COLLIDER_COACD_WORKERS", str(workers))
        groups = nc.support_decomposition(run, mesh, rule, depth=0.010)
        hashes.append(nc.support_hash([p for _, ps in groups for p in ps]))
    assert hashes[0] == hashes[1]
