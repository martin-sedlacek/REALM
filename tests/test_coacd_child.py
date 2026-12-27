"""Newton's CoACD route on the real CoACD (simulator image: coacd, newton, pxr). Host: skips.

* one-thread child processes give bit-identical pieces run after run, and a pool of them gives the serial pieces;
* Newton's importer, with REALM's route installed, reads every component the pool predicted (none is built serially)
  and the result does not depend on the pool size.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

pytest.importorskip("coacd")


def _u_shape(x=0.0):
    "A U of three boxes (concave: CoACD's work), shifted by ``x``."
    def box(lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        pts = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return pts, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])

    parts = [box([0, 0, 0], [0.16, 0.03, 0.03]), box([0, 0.03, 0], [0.05, 0.13, 0.03]),
             box([0.11, 0.03, 0], [0.16, 0.13, 0.03])]
    pts = np.concatenate([p for p, _ in parts]) + [x, 0, 0]
    faces = np.concatenate([f + 8 * i for i, (_, f) in enumerate(parts)])
    return pts, faces


KWARGS = dict(threshold=0.05, mcts_nodes=20, mcts_iterations=5, mcts_max_depth=1, merge=False, max_convex_hull=64)


@pytest.fixture
def route(monkeypatch, tmp_path):
    from realm.sim.colliders import newton_coacd

    monkeypatch.setattr(newton_coacd, "_PIECES", {})
    monkeypatch.setenv("REALM_COLLIDER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("REALM_COLLIDER_RULES", "auto")
    return newton_coacd


def test_children_repeat_and_a_pool_gives_the_serial_pieces(route, monkeypatch, tmp_path):
    meshes = [types.SimpleNamespace(vertices=v, indices=f.reshape(-1)) for v, f in (_u_shape(x) for x in (0, 1, 2))]
    serial = [route.run_filtered(m, **KWARGS) for m in meshes]
    hashes = []
    for workers in (1, 3):
        monkeypatch.setattr(route, "_PIECES", {})
        monkeypatch.setenv("REALM_COLLIDER_CACHE", str(tmp_path / f"cache{workers}"))
        assert route.prefetch([(i, m, KWARGS, (1.0, 1.0, 1.0)) for i, m in enumerate(meshes)], workers=workers)["built"] == 3
        hashes.append(route.support_hash([p for m in meshes for p in route.run_filtered(m, **KWARGS)]))
    assert hashes[0] == hashes[1] == route.support_hash([p for ps in serial for p in ps])


def test_newton_importer_reads_every_predicted_component(route, tmp_path, capsys):
    pxr = pytest.importorskip("pxr")
    newton = pytest.importorskip("newton")
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.sim.colliders.newton_coacd import install_importer as install

    stage = Usd.Stage.CreateNew(str(tmp_path / "u.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    for i, x in enumerate((0.0, 0.5)):
        body = UsdGeom.Xform.Define(stage, f"/b{i}")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, f"/b{i}/m")
        v, f = _u_shape(x)
        mesh.CreatePointsAttr([tuple(map(float, p)) for p in v])
        mesh.CreateFaceVertexCountsAttr([3] * len(f))
        mesh.CreateFaceVertexIndicesAttr([int(k) for k in f.reshape(-1)])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexDecomposition")
    stage.Save()
    install()
    install()                                   # idempotent
    builder = newton.ModelBuilder()
    builder.add_usd(str(tmp_path / "u.usda"))
    out = capsys.readouterr().out
    assert "built by" in out and "built serially" not in out, out
    assert len(list((tmp_path / "cache").glob("coacd_*.npz"))) == 2
    assert pxr is not None
