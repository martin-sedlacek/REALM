"""Author Chiral's identified G1D wrist payload before articulation creation/cloning."""
from __future__ import annotations

import numpy as np
from isaaclab.sim.utils import clone
from pxr import Gf, UsdPhysics
from scipy.spatial.transform import Rotation

from realm.robots import g1_spec
from realm.sim.colliders.mass_properties import point_payload


def attach(stage, robot_path):
    payload = g1_spec.DEX1_CAMERA_PAYLOAD
    for side in g1_spec.SIDES:
        link = g1_spec.DEX1_BASE_LINK.format(side=side)
        prim = stage.GetPrimAtPath(f"{robot_path}/{link}")
        api = UsdPhysics.MassAPI(prim)
        mass = float(api.GetMassAttr().Get())
        com = np.array(api.GetCenterOfMassAttr().Get(), dtype=float)
        moments = np.array(api.GetDiagonalInertiaAttr().Get(), dtype=float)
        q = api.GetPrincipalAxesAttr().Get()
        axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
        extra_com = np.array(payload["com_left"]) * [1, 1 if side == "left" else -1, 1]
        total, centre, tensor = point_payload(mass, com, axes @ np.diag(moments) @ axes.T,
                                              payload["mass"], extra_com)
        values, vectors = np.linalg.eigh(tensor)
        if np.linalg.det(vectors) < 0:
            vectors[:, 0] *= -1
        quat = Rotation.from_matrix(vectors).as_quat()
        api.CreateMassAttr(total)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*centre))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
        api.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
        print(f"G1D sys-ID payload: {link} mass {mass:.6f} -> {total:.6f} kg", flush=True)


def spawner(base):
    """Author the identified payload before cloning the articulation prototype."""
    raw = getattr(base, "__wrapped__", base)

    def spawn(path, cfg, *args, **kwargs):
        prim = raw(path, cfg, *args, **kwargs)
        attach(prim.GetStage(), str(prim.GetPath()))
        return prim

    # Isaac Lab 3.0.0 sim/utils/prims.py:652 (clone).
    # PhysX single-env readback checked; VERIFY-IN-CONTAINER: Newton and multi-env replication.
    return clone(spawn)
