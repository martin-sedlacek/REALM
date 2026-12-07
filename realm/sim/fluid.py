"""Real water for the pour tasks: PhysX PBD fluid particles in the main object's hollow vessel, one set per env."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

from realm.geometry import quat_to_matrix_wxyz

SPACING = 0.006  # m, particle spacing (radius = SPACING / 2); the bottle mouth is ~3.5 cm across
FILL = 0.5  # fraction of the inner height filled at reset
#: PBD water (omni.physx particleUtils.add_pbd_particle_material) and its look.
WATER = dict(cohesion=0.01, viscosity=0.0091, surface_tension=0.0074, friction=0.1, damping=0.99)
WATER_DENSITY = 1000.0  # kg/m^3: a particle's mass is this times spacing^3
WATER_RGB, WATER_ROUGHNESS = (0.55, 0.75, 0.95), 0.1
SOLVER_POSITION_ITERATIONS = 8


class Fluid:
    def __init__(self, env, source, target, vessel, spacing=SPACING, fill=FILL):
        # Kit's PhysX particle API (PBD liquid runs on PhysX only; kitless Newton has no carb / omni).
        import carb
        import omni.usd
        from omni.physx.scripts import particleUtils, physicsUtils

        self.env, self.source, self.target = env, source, target
        self.spacing = spacing
        info = env.objects[source]
        native = np.asarray(info.native_extent, float)
        scale = np.asarray(info.spec["bounding_box"], float) / native
        r_in = vessel["r_in"] * scale[:2].min()
        z0, z1 = vessel["z_floor"] * scale[2], vessel["z_lip"] * scale[2]
        r = spacing / 2
        g = np.arange(-r_in + r, r_in - r + 1e-9, spacing)
        zs = np.arange(z0 + r, z0 + fill * (z1 - z0), spacing)
        # in the source object's (scaled) frame
        self.local = np.array([[x, y, z] for x in g for y in g for z in zs if x * x + y * y <= (r_in - r) ** 2])
        cfg = getattr(env.scene.cfg, info.key).init_state
        x, y, z, w = (float(v) for v in cfg.rot)  # Isaac Lab 3 cfg: xyzw
        self.p0, self.q0 = np.asarray(cfg.pos, float), np.array([w, x, y, z])  # env-local spawn pose, wxyz

        st = carb.settings.get_settings()
        st.set_bool("/physics/suppressReadback", False)
        # particle positions back to USD: the renderer and counts() read them
        for k in ("/physics/updateToUsd", "/physics/updateParticlesToUsd"):
            st.set_bool(k, True)
        stage = omni.usd.get_context().get_stage()
        from pxr import PhysxSchema, UsdPhysics

        for scene in (p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene)):
            api = PhysxSchema.PhysxSceneAPI.Apply(scene)
            api.CreateEnableGPUDynamicsAttr().Set(True)
            api.CreateBroadphaseTypeAttr().Set("GPU")
        self.stage = stage
        ps = Sdf.Path("/World/fluid/particleSystem")
        particleUtils.add_physx_particle_system(
            stage, ps, contact_offset=r * 2.2, rest_offset=r * 2.0, particle_contact_offset=r * 2.2,
            solid_rest_offset=r * 2.0, fluid_rest_offset=r * 1.2,
            solver_position_iterations=SOLVER_POSITION_ITERATIONS, simulation_owner=Sdf.Path("/physicsScene"))
        mat = Sdf.Path("/World/fluid/water")
        particleUtils.add_pbd_particle_material(stage, mat, **WATER)
        physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(ps), mat)
        look = UsdShade.Material.Define(stage, "/World/fluid/look")
        sh = UsdShade.Shader.Define(stage, "/World/fluid/look/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*WATER_RGB))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(WATER_ROUGHNESS)
        look.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        self.paths = []
        pts = self._start_points()
        origins = env.origins
        for e in range(env.num_envs):
            holder = UsdGeom.Xform.Define(stage, f"/World/fluid/env_{e}")
            holder.AddTranslateOp().Set(Gf.Vec3d(*map(float, origins[e])))
            path = Sdf.Path(f"/World/fluid/env_{e}/water")
            particleUtils.add_physx_particleset_points(
                stage, path, Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, dtype=np.float32)),
                Vt.Vec3fArray.FromNumpy(np.zeros((len(pts), 3), dtype=np.float32)), [2 * r] * len(pts), ps,
                self_collision=True, fluid=True, particle_group=0, particle_mass=WATER_DENSITY * spacing**3,
                density=0.0)
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(look)
            self.paths.append(path)
        self._UsdGeom, self._Vt = UsdGeom, Vt
        self._points = [UsdGeom.Points(stage.GetPrimAtPath(path)).GetPointsAttr() for path in self.paths]
        self.n = len(pts)
        print(f"fluid: {self.n} particles per env in {source} (spacing {spacing * 1000:.0f} mm)", flush=True)

    def _start_points(self, p=None, q=None):
        p = self.p0 if p is None else p
        q = self.q0 if q is None else q
        return self.local @ quat_to_matrix_wxyz(q).T + p

    def reset(self, pos=None, quat=None):
        """Particles back in the source: its spawn pose, or env-local `pos` (N, 3) / `quat` wxyz (N, 4)."""
        zero = self._Vt.Vec3fArray.FromNumpy(np.zeros((self.n, 3), dtype=np.float32))
        for e, path in enumerate(self.paths):
            pe = self._start_points(None if pos is None else pos[e], None if quat is None else quat[e])
            pts = self._Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pe, dtype=np.float32))
            prim = self.stage.GetPrimAtPath(path)
            self._points[e].Set(pts)
            self._UsdGeom.Points(prim).GetVelocitiesAttr().Set(zero)
            sim_attr = prim.GetAttribute("physxParticle:simulationPoints")
            if sim_attr:
                sim_attr.Set(pts)

    def positions(self):
        "World-frame particle positions, (num_envs, n, 3)."
        origins = self.env.origins
        out = np.zeros((self.env.num_envs, self.n, 3))
        for e, points in enumerate(self._points):
            pts = points.Get()
            out[e] = np.asarray(pts, float)[: self.n] + origins[e]
        return out

    def counts(self):
        "(in target, in source) particle counts per env: inside the object's box, below its rim."
        p = self.positions()
        res = []
        for name in (self.target, self.source):
            box = self.env.object_aabb(name)
            lo, hi = box[:, None, 0], box[:, None, 1]
            res.append(np.all((p >= lo) & (p <= hi), axis=-1).sum(1))
        return res[0], res[1]
