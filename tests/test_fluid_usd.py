"""CPU USD checks for vectorized water resets and live cached point attributes."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, Vt  # noqa: E402

from realm.sim.fluid import Fluid  # noqa: E402


def test_numpy_particle_reset_matches_scalar_gf_and_cached_points_stay_live():
    fluid = Fluid.__new__(Fluid)
    fluid.env = SimpleNamespace(num_envs=2, origins=np.array([[0,0,0], [90,90,0]], float))
    fluid.stage = Usd.Stage.CreateInMemory()
    fluid.paths = [f"/World/env_{i}/water" for i in range(2)]
    fluid._points = [UsdGeom.Points.Define(fluid.stage, path).GetPointsAttr() for path in fluid.paths]
    fluid._UsdGeom, fluid._Vt = UsdGeom, Vt
    fluid.n = 1700
    fluid.local = np.random.default_rng(7).uniform(-.01, .01, (fluid.n, 3))
    fluid.p0, fluid.q0 = np.array([.2, .3, .8]), np.array([1.,0,0,0])
    pos = np.array([[.1,.2,.7], [.2,.3,.8]])
    quat = np.array([[1,0,0,0], [.5,.5,.5,.5]])
    fluid.reset(pos, quat)
    assert np.isfinite(fluid.positions()).all()
    for i in range(2):
        scalar = Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in fluid._start_points(pos[i], quat[i])])
        np.testing.assert_array_equal(np.asarray(fluid._points[i].Get()), np.asarray(scalar))
        np.testing.assert_array_equal(fluid.positions()[i], np.asarray(scalar, float)+fluid.env.origins[i])
    updated = np.full((fluid.n,3), .125, dtype=np.float32)
    UsdGeom.Points(fluid.stage.GetPrimAtPath(fluid.paths[0])).GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(updated))
    np.testing.assert_array_equal(fluid.positions()[0], updated)
