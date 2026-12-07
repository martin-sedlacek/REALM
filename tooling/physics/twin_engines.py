"""The two physics engines behind one twin cell: what ``twin_cell`` reads from the simulator.

``twin_cell`` builds, resets, holds, renders and judges one saved plan the same way on both presets.
Everything it needs from the physics engine goes through one of the two classes here, which answer
the same questions from each engine's own state:

==================  ==========================================  ==========================================
question            NewtonEngine (``--sim_preset newton``)      PhysxEngine (``--sim_preset physx``)
==================  ==========================================  ==========================================
bodies and poses    ``model.body_label``, ``state.body_q``      one PhysX tensor rigid-body view over every
                                                                enabled rigid body on the stage
colliders, bounds   cooked collision shapes, support queries    the USD collider prims PhysX cooked (mesh
                                                                vertices, analytic primitives), posed by
                                                                the view's transforms
per-substep speeds  in-graph CUDA reduction (NewtonMonitor)     the same reduction on the host after every
                                                                ``sim.step`` (read-only tensor reads)
spawn contacts      first solver step's contact set             not measured
buffer capacity     MuJoCo-Warp overflow flags                  not measured
joint topology      ``model.joint_parent`` / ``joint_child``    USD physics joints
native mass         MuJoCo-Warp ``body_mass``                   the view's ``get_masses``
==================  ==========================================  ==========================================

Both are measurement only: no pose, velocity, force or solver parameter is written. The numpy geometry
(:func:`primitive_bounds`, :func:`tilt_deg`) is host-testable; simulator imports are inside the methods.
"""
from __future__ import annotations

from realm.sim import newton_access
import os

import numpy as np

ENV0 = "/World/envs/env_0"
#: Speed (m/s) a 5 cm reset drop cannot reach; a body faster than this near its spawn height was ejected.
EJECTION_SPEED_MPS = 1.5
NEAR_SPAWN_M = 0.10
PRESETS = ("newton", "physx")
#: Tolerance of a solver read-back against the value Isaac Lab was asked to write.
READBACK_RTOL, READBACK_ATOL = 2e-5, 1e-8
#: Initial (lower, upper) of a bounds reduction: a box nothing has been added to has lower > upper.
UNBOUNDED = 1e30
#: Newton collision geometry the support queries qualify.
SUPPORTED_GEO_TYPES = ("BOX", "SPHERE", "CAPSULE", "ELLIPSOID", "CYLINDER", "CONE", "PLANE", "MESH", "CONVEX_MESH")
#: Environment the Newton cell records with its runtime: every knob that changes what the engine runs.
NEWTON_OVERRIDES = ("REALM_COLLIDER_RULES", "REALM_MJWARP_OVERRIDES", "REALM_NEWTON_SUBSTEPS",
                    "REALM_NEWTON_GEOM_SOLREF", "REALM_NEWTON_EQ_SOLREF", "REALM_NEWTON_CONTACT_GAP",
                    "REALM_NEWTON_HULL_VERTICES", "REALM_NEWTON_COLLIDE_HZ", "REALM_OVRTX_SETTINGS",
                    "OMNICLIENT_HUB_MODE")
PHYSX_OVERRIDES = ("REALM_COLLIDER_RULES", "REALM_SHIPPED_ASSETS")


class CapacityError(RuntimeError):
    pass


def under(path, prefix) -> bool:
    """Whether the prim / body path ``path`` is ``prefix`` or lies below it."""
    return path == prefix or path.startswith(prefix + "/")


def assert_readback(actual, expected, rtol=READBACK_RTOL, atol=READBACK_ATOL):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


# ----------------------------------------------------------------------------------------------
# engine-independent geometry (numpy)
# ----------------------------------------------------------------------------------------------

def quat_matrix(q_xyzw):
    "Rotation matrix of one xyzw quaternion (normalised here)."
    x, y, z, w = np.asarray(q_xyzw, float) / np.linalg.norm(q_xyzw)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def tilt_deg(initial_xyzw, current_xyzw) -> float:
    """Angle (degrees) by which a body's authored vertical has left the vertical: the world z axis
    carried by the rotation from the authored to the current orientation. A turn about the vertical
    is no tilt; a bottle lying on its side reads 90."""
    relative = quat_matrix(current_xyzw) @ quat_matrix(initial_xyzw).T
    return float(np.degrees(np.arccos(np.clip(relative[2, 2], -1.0, 1.0))))


def _support(shape, g):
    "Largest g . p over the collider's own-frame points p."
    kind = shape["type"]
    if kind == "points":
        return float(np.max(shape["points"] @ g))
    along = float(g[shape.get("axis", 2)])
    across = float(np.sqrt(max(float(g @ g) - along*along, 0.0)))
    radius, half = shape["radius"], shape.get("height", 0.0)/2
    if kind == "sphere":
        return radius*float(np.linalg.norm(g))
    if kind == "cylinder":
        return half*abs(along) + radius*across
    if kind == "capsule":
        return half*abs(along) + radius*float(np.linalg.norm(g))
    if kind == "cone":   # base disc at -half, apex at +half
        return max(half*along, -half*along + radius*across)
    raise CapacityError(f"cannot qualify unsupported collision shape: {kind}")


def primitive_bounds(shape, rotation=None, translation=None):
    """Exact world (lower, upper) of one collider under a rigid pose of its body.

    ``shape``: ``type`` (points / sphere / cylinder / capsule / cone) with its own-frame parameters, and
    ``linear`` (3x3) / ``offset`` (3) taking own-frame points into the body frame (scale included).
    A convex hull or SDF collider has the directional extrema of its mesh vertices, so ``points`` is
    exact for every mesh approximation that keeps them."""
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, float)
    translation = np.zeros(3) if translation is None else np.asarray(translation, float)
    linear = rotation @ shape["linear"]
    centre = rotation @ shape["offset"] + translation
    lower, upper = np.empty(3), np.empty(3)
    for axis in range(3):
        upper[axis] = centre[axis] + _support(shape, linear[axis])
        lower[axis] = centre[axis] - _support(shape, -linear[axis])
    return lower, upper


def near_spawn_peaks(peaks, invalid, poses, velocities, objects, initial_z):
    """One solver step of the monitor rule both engines apply (realm.sim.newton_monitor._sample):
    a nonfinite pose / velocity or a degenerate quaternion marks the body; otherwise an object within
    ``NEAR_SPAWN_M`` below its spawn height contributes its linear speed to its peak. In place."""
    finite = np.isfinite(poses).all(1) & np.isfinite(velocities).all(1)
    with np.errstate(invalid="ignore"):
        finite &= np.einsum("ij,ij->i", poses[:, 3:], poses[:, 3:]) > 1.0e-12
    invalid |= ~finite
    near = finite & objects & (poses[:, 2] >= initial_z - NEAR_SPAWN_M)
    speed = np.linalg.norm(np.where(near[:, None], velocities[:, :3], 0.0), axis=1)
    np.maximum(peaks, speed, out=peaks)


def monitor_result(labels, peaks, invalid, ticks, spawn_contacts=None):
    "The monitor record both engines publish (the fields twin_matrix.validate_result reads)."
    bodies = [dict(body=str(name), peak_level_mps=float(peak), nonfinite=bool(bad))
              for name, peak, bad in zip(labels, peaks, invalid)]
    record = dict(ticks=int(ticks), peak_level_mps=float(np.max(peaks, initial=0.0)),
                  failures=[row for row in bodies if row["nonfinite"] or row["peak_level_mps"] > EJECTION_SPEED_MPS],
                  bodies=bodies)
    if spawn_contacts is not None:
        record["spawn_contacts"] = spawn_contacts
    return record


# ----------------------------------------------------------------------------------------------
# Newton (MuJoCo-Warp)
# ----------------------------------------------------------------------------------------------

#: :func:`shape_bounds`' Warp kernel per (shape_body, shape_type, shape_flags) dtypes.
_BOUNDS_KERNELS: dict = {}


def shape_bounds(model, body_q):
    """Per-shape world bounds of every colliding shape for the given body poses, from six support
    queries (Newton 1.6.1 support_function.py:221; convex/mesh extrema use the cooked mesh vertices).
    Unlike rotating a local AABB, this does not invent penetration below a resting banana. Static
    shapes (body -1) use their own world transform, so fixed scenery and anchored props are measured
    too. Non-colliding shapes keep lower > upper."""
    import warp as wp
    from newton import GeoType
    from newton._src.geometry.flags import ShapeFlags
    from newton._src.geometry import support_function as sf

    key = (model.shape_body.dtype, model.shape_type.dtype, model.shape_flags.dtype)
    kernel = _BOUNDS_KERNELS.get(key)
    if kernel is None:   # built once per dtype set: a probe reading bounds every physics step does not rebuild it
        def bounds(bodies, kinds, flags, scales, transforms, sources, poses, lower, upper):
            shape = wp.tid()
            if (flags[shape] & int(ShapeFlags.COLLIDE_SHAPES)) == 0:
                return
            transform = transforms[shape]
            body = bodies[shape]
            if body >= 0:
                transform = wp.transform_multiply(poses[body], transforms[shape])
            geom = sf.GenericShapeData()
            geom.shape_type = kinds[shape]
            geom.scale = scales[shape]
            if kinds[shape] == int(GeoType.MESH) or kinds[shape] == int(GeoType.CONVEX_MESH):
                # Taking a mesh's convex hull does not change any directional extremum.
                geom.shape_type = int(GeoType.CONVEX_MESH)
                geom.auxiliary = sf.pack_mesh_ptr(sources[shape])
            provider = sf.SupportMapDataProvider()
            rotation = wp.transform_get_rotation(transform)
            for axis in range(3):
                direction = wp.vec3(0.)
                direction[axis] = 1.
                local = wp.quat_rotate_inv(rotation, direction)
                high = wp.transform_point(transform, sf.support_map(geom, local, provider))
                low = wp.transform_point(transform, sf.support_map(geom, -local, provider))
                lower[shape, axis] = low[axis]
                upper[shape, axis] = high[axis]

        # The kernel's array dtypes follow the model's, so it is typed here rather than at module scope.
        bounds.__annotations__ = dict(
            bodies=wp.array(dtype=model.shape_body.dtype), kinds=wp.array(dtype=model.shape_type.dtype),
            flags=wp.array(dtype=model.shape_flags.dtype), scales=wp.array(dtype=wp.vec3),
            transforms=wp.array(dtype=wp.transform), sources=wp.array(dtype=wp.uint64),
            poses=wp.array(dtype=wp.transform), lower=wp.array2d(dtype=float), upper=wp.array2d(dtype=float))
        kernel = _BOUNDS_KERNELS[key] = wp.kernel(bounds)
    lower = wp.full((model.shape_count, 3), UNBOUNDED, dtype=float, device=model.device)
    upper = wp.full((model.shape_count, 3), -UNBOUNDED, dtype=float, device=model.device)
    wp.launch(kernel, model.shape_count,
              inputs=[model.shape_body, model.shape_type, model.shape_flags, model.shape_scale,
                      model.shape_transform, model.shape_source_ptr, body_q, lower, upper],
              device=model.device)
    return lower.numpy(), upper.numpy()


def collision_bounds(model, state):
    """Exact current collision bounds of every body: the union of its colliding shapes'
    :func:`shape_bounds`, visual-only shapes excluded. A body without one keeps lower > upper."""
    from newton import GeoType
    from newton._src.geometry.flags import ShapeFlags

    collides = (model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES)) != 0
    kinds = model.shape_type.numpy()
    unknown = collides & ~np.isin(kinds, [int(getattr(GeoType, name)) for name in SUPPORTED_GEO_TYPES])
    if unknown.any():
        raise CapacityError(f'cannot qualify unsupported collision shapes: {np.unique(kinds[unknown])}')
    shape_lower, shape_upper = shape_bounds(model, state.body_q)
    bodies = model.shape_body.numpy()
    owned = collides & (bodies >= 0)
    lower = np.full((model.body_count, 3), UNBOUNDED, dtype=shape_lower.dtype)
    upper = np.full((model.body_count, 3), -UNBOUNDED, dtype=shape_upper.dtype)
    np.minimum.at(lower, bodies[owned], shape_lower[owned])
    np.maximum.at(upper, bodies[owned], shape_upper[owned])
    return lower, upper


class NewtonEngine:
    """Newton + OVRTX. Attach after the scene is built and before the reset whose poses are checked."""

    preset, family, physics, renderer = "newton", "newton", "newton_mjwarp", "ovrtx"
    #: What this engine cannot answer (none): the record names it so a comparison never reads a gap as a pass.
    not_measured = ()

    def __init__(self, env=None, shared=False):
        from isaaclab_newton.physics import NewtonManager as manager
        from realm.sim.newton_monitor import NewtonMonitor

        self.manager = manager
        self.probe = NewtonMonitor(newton_access.model(), newton_access.solver())

    def runtime(self):
        return dict(solver_timestep_s=newton_access.solver().mjw_model.opt.timestep.numpy().tolist(),
                    cuda_graph=getattr(newton_access.physics_cfg(), 'use_cuda_graph', None),
                    overrides={key: os.environ.get(key) for key in NEWTON_OVERRIDES})

    def capacity(self):
        solver = newton_access.solver()
        flags = solver.mjw_data.overflow.numpy()
        count = int(newton_access.contacts().rigid_contact_count.numpy()[0])
        if np.any(flags) or count > solver.mjw_data.naconmax:
            raise CapacityError(f"exhausted Newton buffers: flags={flags.tolist()}, contacts={count}")

    def body_labels(self):
        return [str(label) for label in newton_access.model().body_label]

    def initial_poses(self):
        "Authored body poses (position, quaternion xyzw), world frame."
        return newton_access.model().body_q.numpy()

    def body_poses(self):
        return newton_access.state_0().body_q.numpy()

    def body_bounds(self):
        return collision_bounds(newton_access.model(), newton_access.state_0())

    def shapes(self):
        "Every colliding shape: its prim path, body (-1 static) and current world bounds."
        model = newton_access.model()
        lower, upper = shape_bounds(model, newton_access.state_0().body_q)
        keep = lower[:, 0] <= upper[:, 0]
        return dict(labels=[str(label) for label, kept in zip(model.shape_label, keep) if kept],
                    body=model.shape_body.numpy()[keep], lower=lower[keep], upper=upper[keep])

    def shape_bounds_at(self, poses):
        "(lower, upper) of the same shapes with their bodies at ``poses`` (position, quaternion xyzw)."
        import warp as wp

        model = newton_access.model()
        lower, upper = shape_bounds(model, wp.array(np.asarray(poses, np.float32), dtype=wp.transform,
                                                    device=model.device))
        keep = lower[:, 0] <= upper[:, 0]
        return lower[keep], upper[keep]

    def topology(self):
        "(parent body, child body) of every joint; -1 is the world."
        model = newton_access.model()
        return model.joint_parent.numpy(), model.joint_child.numpy()

    def masses(self, prefix):
        "Solver masses of the bodies under ``prefix`` (MuJoCo-Warp ``body_mass``, world 0)."
        model, solver = newton_access.model(), newton_access.solver()
        ids = {i for i, label in enumerate(model.body_label) if under(str(label), prefix)}
        mapping = solver.mjc_body_to_newton.numpy()[0]
        masses = solver.mjw_model.body_mass.numpy().reshape(-1, solver.mj_model.nbody)[0]
        return masses[np.array([i in ids for i in mapping])]

    def joint_evidence(self, prefix, asset, baseline, factors, joint_ids=None):
        """Check the scalar task joints against solver arrays, never just the Lab property cache.

        Newton 1.6.1 solver_mujoco.py:8302 / kernels.py:2046,2243 define these mappings.
        SolverMuJoCo itself ignores joint_velocity_limit (solver_mujoco.py:396); REALM's per-tick clamp
        (realm.sim.newton_velocity_limit) enforces model.joint_velocity_limit, read here, on every scalar
        DOF. A joint is enforced when that clamp is in the solver's step and covers the joint's MuJoCo DOF.
        Returns (records, limitation or None).
        """
        from realm.sim.arrays import N
        from realm.sim.hidden_physics import JOINT_FACTORS
        from realm.sim.newton_velocity_limit import covered, enforced

        model, solver = newton_access.model(), newton_access.solver()
        mjw_model = solver.mjw_model
        labels = [str(label) for label in model.joint_label]
        starts, dimensions = model.joint_qd_start.numpy(), model.joint_dof_dim.numpy()
        dofs = solver.mjc_dof_to_newton_dof.numpy()[0]
        joints = solver.mjc_jnt_to_newton_dof.numpy()[0]
        # MuJoCo actuator -> Newton DOF: >= 0 a position actuator, -(dof + 2) a velocity one, -1 none.
        mapping = solver.mjc_actuator_to_newton_idx.numpy()
        decoded = np.where(mapping >= 0, mapping, -mapping - 2)
        gains, biases = mjw_model.actuator_gainprm.numpy()[0], mjw_model.actuator_biasprm.numpy()[0]
        native_fields = dict(joint_stiffness='joint_target_ke', joint_damping='joint_target_kd',
                             joint_friction_coeff='joint_friction', joint_effort_limits='joint_effort_limit',
                             joint_vel_limits='joint_velocity_limit')
        records = []
        for column in (range(len(asset.joint_names)) if joint_ids is None else joint_ids):
            name = asset.joint_names[column]
            found = [i for i, label in enumerate(labels)
                     if label.startswith(prefix + '/') and label.rsplit('/', 1)[-1] == name]
            if len(found) != 1 or dimensions[found[0]].sum() != 1:
                raise CapacityError(f'cannot qualify native joint mapping for {prefix}/{name}')
            axis = int(starts[found[0]])
            expected = {}
            for attribute, factor, _, _ in JOINT_FACTORS:
                value = float(N(baseline[attribute])[0, column])*float(factors[factor])
                assert_readback(N(getattr(asset.data, attribute))[0, column], value)
                assert_readback(getattr(model, native_fields[attribute]).numpy()[axis], value)
                expected[attribute] = value
            actuators = np.flatnonzero((decoded == axis) & (mapping != -1))
            position = actuators[mapping[actuators] >= 0]
            velocity = actuators[mapping[actuators] < -1]
            native = dict(joint_stiffness=float(gains[position, 0].sum()),
                          joint_damping=float(-biases[actuators, 2].sum()),
                          joint_friction_coeff=float(mjw_model.dof_frictionloss.numpy()[0, dofs == axis][0]),
                          joint_effort_limits=float(mjw_model.jnt_actfrcrange.numpy()[0, joints == axis][0, 1]))
            for attribute, value in native.items():
                assert_readback(value, expected[attribute])
            assert_readback(biases[position, 1], -gains[position, 0], atol=0)
            if len(velocity):
                assert_readback(gains[velocity, 0], -biases[velocity, 2], atol=0)
            native['joint_vel_limits'] = float(model.joint_velocity_limit.numpy()[axis])
            clamps = getattr(solver, 'realm_velocity_clamps', None)
            native['velocity_limit_clamped_ticks'] = None if clamps is None else int(clamps.numpy()[axis])
            records.append(dict(name=name, expected=expected, native=native,
                                velocity_limit_enforced=bool(enforced(solver) and covered(solver, found[0]))))
        unenforced = [record['name'] for record in records if not record['velocity_limit_enforced']]
        if unenforced:
            return records, f'joint velocity limit of {unenforced} is not enforced on Newton; articulated B-HOBJ is partial'
        return records, None

    def result(self):
        return self.probe.result()

    def close(self):
        self.probe.close()


# ----------------------------------------------------------------------------------------------
# PhysX (Isaac Sim)
# ----------------------------------------------------------------------------------------------

def _host(array):
    "A PhysX tensor-view array (warp or torch) as a host numpy copy."
    if hasattr(array, "numpy"):
        array = array.numpy() if not hasattr(array, "detach") else array.detach().cpu().numpy()
    return np.array(array, dtype=float)


def _column(matrix):
    "A Gf.Matrix4d (row vectors) as (3x3 linear, translation) in column convention."
    rows = np.array([[matrix[i][j] for j in range(4)] for i in range(4)], float)
    return rows[:3, :3].T, rows[3, :3]


def _stage_prims(stage, root, extra_roots):
    """Every prim under ``root`` and the ``extra_roots``, once each; the extra roots skip the
    environments, which only ``root`` contributes."""
    from pxr import Usd

    seen = set()
    for top in (root, *extra_roots):
        prim = stage.GetPrimAtPath(top)
        if not prim or not prim.IsValid():
            continue
        for part in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            path = str(part.GetPath())
            if path in seen or (top != root and under(path, "/World/envs")):
                continue
            seen.add(path)
            yield path, part


def _usd_geometry(part):
    "A geometry prim as a :func:`primitive_bounds` shape in its own frame, or None."
    from pxr import UsdGeom

    if part.IsA(UsdGeom.Mesh):
        points = UsdGeom.Mesh(part).GetPointsAttr().Get()
        return None if not points else dict(type="points", points=np.asarray(points, float))
    if part.IsA(UsdGeom.Cube):
        half = float(UsdGeom.Cube(part).GetSizeAttr().Get())/2
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return dict(type="points", points=half*corners)
    if part.IsA(UsdGeom.Sphere):
        return dict(type="sphere", radius=float(UsdGeom.Sphere(part).GetRadiusAttr().Get()))
    for name, schema in (("cylinder", UsdGeom.Cylinder), ("capsule", UsdGeom.Capsule), ("cone", UsdGeom.Cone)):
        if part.IsA(schema):
            gprim = schema(part)
            return dict(type=name, radius=float(gprim.GetRadiusAttr().Get()),
                        height=float(gprim.GetHeightAttr().Get()), axis="XYZ".index(str(gprim.GetAxisAttr().Get())))
    return None


def usd_colliders(stage, root=ENV0, extra_roots=("/World",)):
    """Every enabled rigid body and collider prim PhysX is given, read from the stage.

    Returns ``(bodies, shapes, joints)``: body prim paths with their authored rigid world pose
    (rotation, translation); colliders as :func:`primitive_bounds` shapes in their body's rigid frame
    (``body`` -1: static, world frame) with their prim path; joints as (body0 path, body1 path).
    A disabled rigid body (``physics:rigidBodyEnabled = false``) is a static collider, as in PhysX.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    prims = list(_stage_prims(stage, root, extra_roots))
    bodies, poses, shapes, joints = [], [], [], []
    for path, part in prims:
        if part.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(part)
            if joint.GetJointEnabledAttr().Get() is not False:
                ends = [[str(t) for t in rel.GetTargets()] for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())]
                joints.append(tuple(end[0] if end else None for end in ends))
        if part.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(part).GetRigidBodyEnabledAttr().Get() is not False:
            linear, translation = _column(cache.GetLocalToWorldTransform(part))
            bodies.append(path)
            poses.append((linear / np.linalg.norm(linear, axis=0, keepdims=True), translation))
    index = {path: i for i, path in enumerate(bodies)}

    def owner(path):
        while path and path != "/":
            if path in index:
                return index[path]
            path = path.rsplit("/", 1)[0]
        return -1

    done = set()
    for path, part in prims:
        if not part.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is False:
            continue
        # A collider authored on a non-geometry prim collides with every geometry prim below it.
        members = [part] if part.IsA(UsdGeom.Gprim) else [
            p for p in Usd.PrimRange(part, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Gprim)]
        approximation = part.GetAttribute("physics:approximation")
        approximation = str(approximation.Get()) if approximation and approximation.Get() is not None else None
        for member in members:
            member_path = str(member.GetPath())
            shape = _usd_geometry(member)
            if shape is None or member_path in done:
                continue
            done.add(member_path)
            body = owner(member_path)
            linear, translation = _column(cache.GetLocalToWorldTransform(member))
            if body >= 0:
                rotation, origin = poses[body]
                linear, translation = rotation.T @ linear, rotation.T @ (translation - origin)
            shapes.append(dict(shape, path=member_path, body=body, linear=linear, offset=translation,
                               approximation=approximation))
    return (bodies, poses), shapes, joints


class PhysxEngine:
    """Isaac Sim PhysX + Kit RTX, read through one tensor rigid-body view and the stage's colliders.

    Attach after the scene is built (the physics views exist) and before the reset whose poses are
    checked. The monitor wraps ``sim.step``: after every physics substep it reads the view's transforms
    and velocities (PhysX reports a body's linear velocity at its centre of mass).
    isaaclab_physx rigid_object.py:1009 (view), rigid_object_data.py:269/342 (transforms, velocities).
    """

    preset, family, physics, renderer = "physx", "physx", "isaacsim_physx", "isaacsim_rtx"
    not_measured = ("spawn_contacts", "solver_buffer_capacity")

    def __init__(self, env, shared=False):
        from isaaclab_physx.physics import PhysxManager
        from scipy.spatial.transform import Rotation

        self.sim = env.sim if shared else env.h.sim
        stage = env.scene.stage if shared else env.h.scene.stage
        (bodies, authored), self.colliders, self.joints = usd_colliders(stage)
        self.view = PhysxManager.get_physics_sim_view().create_rigid_body_view(bodies) if bodies else None
        paths = [str(path) for path in getattr(self.view, "prim_paths", [])]
        missing = sorted(set(bodies) - set(paths))
        if missing or len(paths) != len(bodies):
            raise CapacityError(f"PhysX view does not hold every rigid body on the stage: missing {missing[:5]}")
        # View rows in the order the stage listed the bodies.
        self.order = np.array([paths.index(path) for path in bodies], int)
        self.labels = bodies
        # The baseline of the tilt, anchor, own-frame extent and near-spawn rules is the pose the stage
        # authors (Newton: model.body_q), never the view's pose at attach: the shared engine has already
        # stepped by then.
        attached = self._poses()
        self.initial = np.array([np.r_[translation, Rotation.from_matrix(rotation).as_quat()]
                                 for rotation, translation in authored]).reshape(-1, 7)
        self.objects = np.array(["/Robot" not in label for label in bodies])
        position = np.linalg.norm(attached[:, :3] - self.initial[:, :3], axis=1)
        rotation = np.array([np.degrees(np.arccos(np.clip((np.trace(quat_matrix(pose[3:]).T @ stage_rotation) - 1)/2, -1, 1)))
                             for pose, (stage_rotation, _) in zip(attached, authored)])
        self.authored_error = dict(
            object_position_m=float(np.max(position[self.objects], initial=0.0)),
            object_rotation_deg=float(np.max(rotation[self.objects], initial=0.0)),
            robot_position_m=float(np.max(position[~self.objects], initial=0.0)))
        self.peaks, self.invalid, self.ticks = np.zeros(len(bodies)), np.zeros(len(bodies), bool), 0
        self.original = self.sim.step

        def step(*args, **kwargs):
            result = self.original(*args, **kwargs)
            near_spawn_peaks(self.peaks, self.invalid, self._poses(), self._velocities(), self.objects, self.initial[:, 2])
            self.ticks += 1
            return result

        self.sim.step = step

    def _poses(self):
        return _host(self.view.get_transforms()).reshape(-1, 7)[self.order]

    def _velocities(self):
        return _host(self.view.get_velocities()).reshape(-1, 6)[self.order]

    def runtime(self):
        cfg = getattr(self.sim, "cfg", None)
        return dict(physics_dt_s=getattr(cfg, "dt", None), bodies=len(self.labels), colliders=len(self.colliders),
                    attach_pose_error=self.authored_error,
                    object_assets=os.environ.get("REALM_SHIPPED_ASSETS", "auto"),
                    overrides={key: os.environ.get(key) for key in PHYSX_OVERRIDES})

    def capacity(self):
        "PhysX reports GPU buffer overflow in its log only; nothing is read here."

    def body_labels(self):
        return list(self.labels)

    def initial_poses(self):
        return self.initial

    def body_poses(self):
        return self._poses()

    def shape_bounds_at(self, poses):
        "(lower, upper) of every collider with its body at ``poses`` (position, quaternion xyzw)."
        lower, upper = np.empty((len(self.colliders), 3)), np.empty((len(self.colliders), 3))
        rotations = [quat_matrix(pose[3:]) for pose in poses]
        for i, shape in enumerate(self.colliders):
            if shape["body"] < 0:
                lower[i], upper[i] = primitive_bounds(shape)
            else:
                lower[i], upper[i] = primitive_bounds(shape, rotations[shape["body"]], poses[shape["body"], :3])
        return lower, upper

    def shapes(self):
        "Every collider: its prim path, body (-1 static) and current world bounds."
        lower, upper = self.shape_bounds_at(self._poses())
        return dict(labels=[shape["path"] for shape in self.colliders],
                    body=np.array([shape["body"] for shape in self.colliders], int), lower=lower, upper=upper)

    def body_bounds(self):
        shape_lower, shape_upper = self.shape_bounds_at(self._poses())
        lower, upper = np.full((len(self.labels), 3), UNBOUNDED), np.full((len(self.labels), 3), -UNBOUNDED)
        for shape, lo, hi in zip(self.colliders, shape_lower, shape_upper):
            if shape["body"] >= 0:
                lower[shape["body"]] = np.minimum(lower[shape["body"]], lo)
                upper[shape["body"]] = np.maximum(upper[shape["body"]], hi)
        return lower, upper

    def topology(self):
        """(parent, child) body rows of every enabled USD joint; -1 is the world or a static prim.
        A joint to the world lists the world first whichever end the file names it on."""
        index = {path: i for i, path in enumerate(self.labels)}
        parents, children = [], []
        for first, second in self.joints:
            a, b = index.get(first, -1), index.get(second, -1)
            if b < 0:
                a, b = b, a
            if b >= 0:
                parents.append(a)
                children.append(b)
        return np.array(parents, int), np.array(children, int)

    def masses(self, prefix):
        "PhysX masses of the bodies under ``prefix``."
        masses = _host(self.view.get_masses()).reshape(-1)[self.order]
        return masses[[under(label, prefix) for label in self.labels]]

    def joint_evidence(self, prefix, asset, baseline, factors, joint_ids=None):
        """The scalar task joints against Isaac Lab's property cache and, where the PhysX articulation
        view exposes the property, the solver's own value. PhysX enforces the drive's velocity limit.
        Returns (records, limitation or None)."""
        from realm.sim.arrays import N
        from realm.sim.hidden_physics import JOINT_FACTORS

        getters = dict(joint_stiffness="get_dof_stiffnesses", joint_damping="get_dof_dampings",
                       joint_effort_limits="get_dof_max_forces", joint_vel_limits="get_dof_max_velocities")
        records = []
        for column in (range(len(asset.joint_names)) if joint_ids is None else joint_ids):
            expected, native = {}, {}
            for attribute, factor, _, _ in JOINT_FACTORS:
                value = float(N(baseline[attribute])[0, column])*float(factors[factor])
                assert_readback(N(getattr(asset.data, attribute))[0, column], value)
                expected[attribute] = value
                getter = getattr(asset.root_view, getters.get(attribute, ""), None)
                if getter is not None:
                    values = _host(getter())
                    native[attribute] = float(values.reshape(len(values), -1)[0, column])
                    assert_readback(native[attribute], value)
            records.append(dict(name=asset.joint_names[column], expected=expected, native=native,
                                velocity_limit_enforced=True))
        return records, None

    def result(self):
        return monitor_result(self.labels, self.peaks, self.invalid, self.ticks)

    def close(self):
        self.sim.step = self.original


class SolverEngine(NewtonEngine):
    """Newton + a solver a preset adds through the engine registry (``realm.sim.solvers``) + its renderer: the Newton
    engine with that solver's own read-backs (its host module's ``capacity_report`` and ``SOLVER_NAME``)."""

    not_measured = ("native_joint_mapping",)
    #: The solver's host module (registry ``solver``), imported when a method needs it.
    solver_module = None

    def _solver(self):
        import importlib

        return importlib.import_module(self.solver_module)

    def runtime(self):
        from isaaclab.physics import PhysicsManager

        return dict(solver_timestep_s=float(self.manager._solver_dt),
                    cuda_graph=getattr(PhysicsManager._cfg, 'use_cuda_graph', None),
                    overrides={key: os.environ.get(key) for key in NEWTON_OVERRIDES},
                    **{self.preset: self._solver().capacity_report(self.manager._solver)})

    def capacity(self):
        contacts = self.manager.get_contacts()
        count = int(contacts.rigid_contact_count.numpy()[0])
        report = self._solver().capacity_report(self.manager._solver)
        if report["overflow"] or count >= contacts.rigid_contact_max:
            raise CapacityError(f"exhausted {self._solver().SOLVER_NAME} / Newton buffers: {report}, contacts={count}")

    def masses(self, prefix):
        "Model masses of the bodies under ``prefix`` (read from ``Model.body_mass`` directly)."
        model = self.manager.get_model()
        ids = [i for i, label in enumerate(model.body_label) if under(str(label), prefix)]
        return model.body_mass.numpy()[ids]

    def joint_evidence(self, prefix, asset, baseline, factors, joint_ids=None):
        return [], f"native joint read-back is MuJoCo-Warp only; not measured on {self._solver().SOLVER_NAME}"


def _solver_engines() -> dict:
    "An engine class per solver preset of the engine registry, named after the preset."
    from realm.robots import registry

    return {name: type(f"{name.title()}Engine", (SolverEngine,), dict(
        preset=name, family="newton", physics=entry["physics"], renderer=entry["renderer"],
        solver_module=entry["solver"])) for name, entry in registry.solver_presets().items()}


ENGINES = {"newton": NewtonEngine, "physx": PhysxEngine, **_solver_engines()}
