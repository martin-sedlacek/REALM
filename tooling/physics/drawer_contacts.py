"""Per-step contact rows of ``drawer_probe --contact_rows`` (GPU, measurement only): what touches the driven drawer, and
how close every finger collider is to every drawer collider, on both engines.

Two parts, read every control step after ``env.step``:

* **Engine contacts**, per env and robot link in contact with the drawer body: the summed force on the drawer (world,
  N), its component along the drawer joint's opening axis, the force-weighted contact point (env frame), the drawer
  collider it touches and the smallest separation the engine reported.

  - PhysX: a rigid contact view over every robot link of every env, each filtered on its env's drawer body (Isaac
    Lab's own route, isaaclab_isaacsim/sensors/contact_sensor/contact_sensor.py:401 ``create_rigid_contact_view``):
    ``get_normal_contact_force_matrix`` (force on the link), ``get_friction_contact_force_matrix`` and the per-contact
    ``get_normal_contact_data`` (points, normals, separations; omni.physics.tensors 110.4.4 api.py:5035, :5123).
    PhysX names no collider in its contact data, so the drawer collider is the host hull the contact point lies on
    (``shape_by: nearest_hull``); the pair's friction force is split over its contacts by their normal force.
  - Newton: the solver's contact set (``Contacts``: ``rigid_contact_shape0/1``, ``point0/1`` in body frames,
    ``normal``, ``margin0/1``; newton/_src/sim/contacts.py:119) and its ``contact_f`` observable (the spatial force on
    shape0's body, newton/_src/solvers/mujoco/kernels.py:1466; the last substep of the control step,
    isaaclab_newton physics/newton_backend.py:769). Every contact names its two colliders (``shape_by: engine``).
    Separation as ``realm.sim.newton_depth_cap``: along the normal, less the radii.

* **Host geometry**, the same code on both engines: every finger collider (robot links matching ``--finger_links``)
  and every drawer collider, each the convex hull of its authored vertices in its body frame (read from the stage
  with ``twin_engines.usd_colliders``), posed with the simulator's body poses (Isaac Lab ``body_link_pos_w`` /
  ``body_link_quat_w``, xyzw, both engines), and their signed distance (``contact_geometry.signed_distance``; negative
  is minus the penetration depth). The engines' own hulls may differ from the authored one (PhysX cooks a hull,
  Newton caps hull vertices: ``REALM_NEWTON_HULL_VERTICES``); for the drawer's 8-vertex boxes they are the same.
  The contact margin of each pair is the engine's: PhysX the two colliders' ``physxCollision:contactOffset`` (and
  ``restOffset``) on the stage, Newton the model's ``shape_margin`` + ``shape_gap``.

VERIFY-IN-CONTAINER: the PhysX contact-view getters' names on this Isaac Sim (the deprecated ``get_contact_*``
aliases are the fallback), the sign of the per-contact normals (oriented here by the force matrix), Newton's
``contact_observables`` on the backend (``contacts.force`` is the fallback).
"""
from __future__ import annotations

import re

import numpy as np

from tooling.physics import contact_geometry as cg

#: Robot links whose colliders count as the fingers for the signed distances.
FINGER_LINKS = r"(finger|knuckle|pad)"
ENV_ROOT = "/World/envs/env_{}"


def _np(x):
    from tooling.physics.drawer_probe import _np as to_np

    return to_np(x)


def _relative(path: str, root: str) -> str:
    return path[len(root):].lstrip("/") if path.startswith(root) else path


def short_names(paths) -> list:
    "Each prim path's last component, or its whole path where two share one."
    last = [p.rsplit("/", 1)[-1] for p in paths]
    return [n if last.count(n) == 1 else p for n, p in zip(last, paths)]


def _first(view, *names):
    for name in names:
        fn = getattr(view, name, None)
        if fn is not None:
            return fn
    raise AttributeError(f"{type(view).__name__} has none of {names}")


class PhysxPairs:
    """Every robot link of every env against that env's drawer body: one PhysX rigid contact view (with friction)."""

    shape_by = "nearest_hull"

    def __init__(self, env, drawer):
        from isaaclab_physx.physics import PhysxManager

        from tooling.physics.drawer_probe import _body_prim

        stage = env.h.scene.stage
        targets = [_body_prim(stage, i, spec.main_object().name, drawer.geo[i]["body"])
                   for i, spec in enumerate(env.plan.env_specs)]
        self.sensors, self.owner = robot_links(stage, env.num_envs)
        self.targets = targets
        self.dt = float(env.h.sim.get_physics_dt())
        self.view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
            self.sensors, filter_patterns=[[targets[i]] for i, _ in self.owner],
            max_contact_data_count=32 * len(self.sensors))
        self.count = len(self.sensors)
        self.friction = hasattr(self.view, "get_friction_contact_force_matrix")

    def read(self) -> list:
        "Contacts with the drawer body: dicts (env, link, body, shape None, force on it, point, sep, n_out, fn, ft)."
        v, dt, s = self.view, self.dt, self.count
        normal_m = _np(_first(v, "get_normal_contact_force_matrix", "get_contact_force_matrix")(dt=dt)).reshape(s, -1, 3)[:, 0]
        friction = getattr(v, "get_friction_contact_force_matrix", None)
        friction_m = _np(friction(dt=dt)).reshape(s, -1, 3)[:, 0] if friction is not None else np.zeros((s, 3))
        forces, points, normals, seps, counts, starts = (
            _np(x) for x in _first(v, "get_normal_contact_data", "get_contact_data")(dt=dt))
        forces, seps = forces.reshape(-1), seps.reshape(-1)
        points, normals = points.reshape(-1, 3), normals.reshape(-1, 3)
        counts, starts = counts.reshape(s, -1)[:, 0].astype(int), starts.reshape(s, -1)[:, 0].astype(int)
        out = []
        for k in np.flatnonzero((counts > 0) | (np.linalg.norm(normal_m, axis=1) > 0)):
            env, link = self.owner[k]
            c, a = int(counts[k]), int(starts[k])
            base = dict(env=env, link=link, body=self.targets[env], shape=None)
            if c == 0:      # a force with no contact data: the pair's total, no point
                out.append(dict(base, force=-(normal_m[k] + friction_m[k]), point=None, sep=None, n_out=None,
                                fn=None, ft=float(np.linalg.norm(friction_m[k])) if self.friction else None))
                continue
            sign = 1.0 if float((forces[a:a + c, None] * normals[a:a + c]).sum(0) @ normal_m[k]) >= 0 else -1.0
            fn_link = sign * forces[a:a + c, None] * normals[a:a + c]        # normal force on the link
            w = np.linalg.norm(fn_link, axis=1)
            share = w / w.sum() if w.sum() > 0 else np.full(c, 1.0 / c)
            for j in range(c):
                fric = -friction_m[k] * share[j]                              # on the drawer
                out.append(dict(base, force=-fn_link[j] + fric, point=points[a + j], sep=float(seps[a + j]),
                                n_out=-sign * normals[a + j], fn=float(forces[a + j]),
                                ft=float(np.linalg.norm(fric)) if self.friction else None))
        return out


def robot_links(stage, n: int):
    "(prim paths, (env, link name)) of every robot rigid body of every env."
    from pxr import Usd, UsdPhysics

    paths, owner = [], []
    for i in range(n):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ENV_ROOT.format(i) + "/Robot")):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                paths.append(str(prim.GetPath()))
                owner.append((i, prim.GetName()))
    return paths, owner


class PhysxRaw:
    """Every robot link of every env against everything that is not the robot: PhysX's raw contact data (no filters;
    omni.physics.tensors 110.4.4 api.py:5224 ``get_raw_contact_data``, :5302 ``get_other_actor_paths_from_ids``).
    Normal force only: PhysX gives no friction without a filter. Contacts with ``skip`` bodies (the drawer, read with
    friction by :class:`PhysxPairs`) are left out."""

    def __init__(self, env, skip=()):
        from isaaclab_physx.physics import PhysxManager

        stage = env.h.scene.stage
        self.sensors, self.owner = robot_links(stage, env.num_envs)
        self.dt, self.count, self.skip = float(env.h.sim.get_physics_dt()), len(self.sensors), set(skip)
        self.view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
            self.sensors, max_contact_data_count=64 * len(self.sensors))
        self.paths_error = None

    def _paths(self, ids) -> list:
        try:
            import warp as wp

            return list(self.view.get_other_actor_paths_from_ids(wp.array(np.asarray(ids, np.uint64), dtype=wp.uint64,
                                                                          device="cpu")))
        except Exception as exc:  # noqa: BLE001 - the body is then the nearest host hull
            self.paths_error = self.paths_error or f"{type(exc).__name__}: {exc}"
            return [""] * len(ids)

    def read(self) -> list:
        v, dt, s = self.view, self.dt, self.count
        net = _np(_first(v, "get_net_normal_contact_forces", "get_net_contact_forces")(dt=dt)).reshape(s, 3)
        forces, points, normals, seps, counts, starts, ids = (_np(x) for x in v.get_raw_contact_data(dt=dt))
        forces, seps, ids = forces.reshape(-1), seps.reshape(-1), ids.reshape(-1)
        points, normals = points.reshape(-1, 3), normals.reshape(-1, 3)
        counts, starts = counts.reshape(-1).astype(int), starts.reshape(-1).astype(int)
        live = np.flatnonzero(counts > 0)
        if not len(live):
            return []
        sel = np.concatenate([np.arange(starts[k], starts[k] + counts[k]) for k in live])
        names = dict(zip(sel.tolist(), self._paths(ids[sel])))
        out = []
        for k in live:
            env, link = self.owner[k]
            a, c = int(starts[k]), int(counts[k])
            sign = 1.0 if float((forces[a:a + c, None] * normals[a:a + c]).sum(0) @ net[k]) >= 0 else -1.0
            for j in range(a, a + c):
                path = str(names.get(j, ""))
                if "/Robot/" in path or path in self.skip:
                    continue
                n_out = -sign * normals[j]                                   # from the link into the body
                out.append(dict(env=env, link=link, body=path or None, shape=None, force=forces[j] * n_out,
                                point=points[j], sep=float(seps[j]), n_out=n_out, fn=float(forces[j]), ft=None))
        return out


class NewtonPairs:
    """The solver's contacts between a robot shape and a drawer-body shape of the same env (``every`` True: and every
    other non-robot shape)."""

    shape_by = "engine"

    def __init__(self, env, drawer, every: bool = False):
        from realm.sim import newton_access

        self.access = newton_access
        model = newton_access.model()
        self.body_label = [str(label) for label in model.body_label]
        self.shape_body = model.shape_body.numpy()
        self.shape_label = [str(label) for label in model.shape_label]
        self.shape_margin = model.shape_margin.numpy()
        self.kind = np.zeros(len(self.shape_label), np.int8)        # 1 robot, 2 the env's drawer body, 3 other
        self.env_of = np.full(len(self.shape_label), -1, int)
        self.link_of = [""] * len(self.shape_label)
        body_role = {}
        for i, spec in enumerate(env.plan.env_specs):
            root = ENV_ROOT.format(i) + "/"
            main, body = spec.main_object().name, drawer.geo[i]["body"]
            for b, label in enumerate(self.body_label):
                if label.startswith(root + "Robot/"):
                    body_role[b] = (1, i, label.rsplit("/", 1)[-1])
                elif label.startswith(root) and label.endswith("/" + body) and f"/{main}" in label:
                    body_role[b] = (2, i, body)
                elif every and label.startswith(root):
                    body_role[b] = (3, i, label.rsplit("/", 1)[-1])
        for s, b in enumerate(self.shape_body):
            if int(b) in body_role:
                self.kind[s], self.env_of[s], self.link_of[s] = body_role[int(b)]
            elif every and int(b) < 0:
                self.kind[s] = 3                                    # static: its env is the robot's
        self.every = every

    def body_path(self, shape: int) -> str:
        b = int(self.shape_body[shape])
        return self.body_label[b] if b >= 0 else self.shape_label[shape]

    def read(self) -> list:
        "Contacts: dicts (env, link, body, shape label, force on the body, point, sep, n_out, fn, ft)."
        backend = self.access.backend()
        obs = getattr(backend, "contact_observables", None) if backend is not None else None
        contacts = getattr(obs, "contacts", None) if obs is not None else None
        if contacts is None:
            contacts = self.access.contacts()
        cf = getattr(obs, "contact_f", None) if obs is not None else None
        if cf is None:
            cf = getattr(contacts, "force", None)
        n = min(int(contacts.rigid_contact_count.numpy()[0]), int(contacts.rigid_contact_max))
        if n == 0:
            return []
        s0, s1 = contacts.rigid_contact_shape0.numpy()[:n], contacts.rigid_contact_shape1.numpy()[:n]
        ok = (s0 >= 0) & (s1 >= 0)
        k0, k1 = np.where(ok, self.kind[np.maximum(s0, 0)], 0), np.where(ok, self.kind[np.maximum(s1, 0)], 0)
        idx = np.flatnonzero(((k0 == 1) & (k1 >= 2)) | ((k0 >= 2) & (k1 == 1)))
        if not len(idx):
            return []
        f = cf.numpy()[idx, :3] if cf is not None else np.full((len(idx), 3), np.nan)
        q = self.access.state_0().body_q.numpy()
        p0, p1 = contacts.rigid_contact_point0.numpy()[idx], contacts.rigid_contact_point1.numpy()[idx]
        normal = contacts.rigid_contact_normal.numpy()[idx]
        m0, m1 = contacts.rigid_contact_margin0.numpy()[idx], contacts.rigid_contact_margin1.numpy()[idx]
        out = []
        for j, c in enumerate(idx):
            a, b = int(s0[c]), int(s1[c])
            w0, w1 = _world(q, self.shape_body[a], p0[j]), _world(q, self.shape_body[b], p1[j])
            sep = float(normal[j] @ (w1 - w0) - ((m0[j] - self.shape_margin[a]) + (m1[j] - self.shape_margin[b])))
            # contact_f is the force on shape0's body; the normal points from shape0 to shape1
            robot, other, sign = (a, b, -1.0) if k0[c] == 1 else (b, a, 1.0)
            env = int(self.env_of[robot])
            if self.env_of[other] >= 0 and self.env_of[other] != env:
                continue
            force, n_out = sign * f[j], -sign * normal[j]
            fn, ft = cg.split_force(force, n_out) if np.isfinite(force).all() else (None, None)
            out.append(dict(env=env, link=self.link_of[robot], body=self.body_path(other), shape=self.shape_label[other],
                            force=force, point=(w0 + w1) / 2, sep=sep, n_out=n_out, fn=fn, ft=ft,
                            drawer=bool(self.kind[other] == 2)))
        return out


def _world(body_q, body: int, point) -> np.ndarray:
    "A body-frame point in the world under a Newton body transform (p, q xyzw); a static shape's is world already."
    point = np.asarray(point, float)
    if body < 0:
        return point
    return cg.quat_xyzw_matrix(body_q[body][3:7]) @ point + body_q[body][:3]


# ------------------------------------------------------------------------------------------------
# every non-robot body of the env (--contact_bodies all): the engine's colliders and the bodies' poses
# ------------------------------------------------------------------------------------------------
def _env_path(path: str, env: int) -> str:
    "Env 0's prim path as env ``env``'s (a path outside the envs is unchanged)."
    return path.replace(ENV_ROOT.format(0) + "/", ENV_ROOT.format(env) + "/", 1)


def _env0_path(path: str, env: int) -> str:
    "An env's prim path as env 0's (the host colliders are env 0's)."
    return path.replace(ENV_ROOT.format(env) + "/", ENV_ROOT.format(0) + "/", 1)


def physx_cooked(stage, prim_path: str):
    """The convex pieces PhysX cooks for the collision prim (``PhysXCooking.request_convex_collision_representation``,
    omni.physx 110.4.4 bindings/_physx.pyi:1992, synchronous): a list of vertex arrays, or None (and why)."""
    try:
        import omni.usd
        from omni.physx import get_physx_cooking_interface
        from pxr import PhysicsSchemaTools

        got = {}

        def on_result(result, convexes):
            got["result"] = str(result)
            got["pieces"] = [np.array([[v.x, v.y, v.z] for v in c.vertices], float) for c in convexes]

        stage_id = omni.usd.get_context().get_stage_id()
        cooking, prim_id = get_physx_cooking_interface(), PhysicsSchemaTools.sdfPathToInt(prim_path)
        try:
            cooking.request_convex_collision_representation(stage_id, prim_id, False, on_result)
        except TypeError:
            cooking.request_convex_collision_representation(stage_id=stage_id, collision_prim_id=prim_id,
                                                            run_asynchronously=False, on_result=on_result)
        if got.get("pieces"):
            return got["pieces"], got.get("result")
        return None, f"no pieces ({got.get('result')})"
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def _collision_prim(stage, member_path: str) -> str:
    "The prim carrying CollisionAPI for a collider member (itself, or the nearest ancestor that does)."
    from pxr import UsdPhysics

    path = member_path
    while path and path != "/":
        prim = stage.GetPrimAtPath(path)
        if prim and prim.HasAPI(UsdPhysics.CollisionAPI):
            return path
        path = path.rsplit("/", 1)[0]
    return member_path


class EnvBodies:
    """Every non-robot body of env 0 (rigid or static) with its colliders as the engine has them, in its body frame
    (static: world frame), and per step the bodies' poses in every env.

    PhysX: the stage's colliders (``usd_colliders``); a ``convexDecomposition`` collider is replaced by the pieces
    PhysX cooks for it (:func:`physx_cooked`; their frame is the one of two readings, as authored or in the mesh's
    own frame, whose box matches the authored mesh's), else kept as its authored hull (``source``). Poses: one rigid
    body view over the bodies of every env (isaaclab_physx rigid_object.py:1009 route). Newton: the model's shapes
    (``shape_type`` / ``shape_scale`` / ``shape_source`` vertices / ``shape_transform``) and ``state_0.body_q``."""

    def __init__(self, env, skip_prefix: str = "/Robot/"):
        self.env, self.n, self.family = env, env.num_envs, env.preset.physics_family
        self.bodies, self.notes = [], []
        (self._build_physx if self.family == "physx" else self._build_newton)(skip_prefix)

    def _add(self, path, static, hull):
        for b in self.bodies:
            if b["path"] == path:
                b["pieces"].append(hull)
                return
        self.bodies.append(dict(path=path, static=static, pieces=[hull], rel=_relative(path, ENV_ROOT.format(0))))

    def _build_physx(self, skip):
        from tooling.physics.twin_engines import usd_colliders

        stage = self.env.h.scene.stage
        (bodies, _), shapes, _ = usd_colliders(stage, root=ENV_ROOT.format(0))
        cooked_done = {}
        for s in shapes:
            body = bodies[s["body"]] if s["body"] >= 0 else s["path"]
            if skip in body + "/":
                continue
            own = cg.primitive_points(s)
            authored = own @ np.asarray(s["linear"]).T + s["offset"]
            pieces, source = [authored], "authored"
            if s.get("approximation") == "convexDecomposition":
                holder = _collision_prim(stage, s["path"])
                if holder not in cooked_done:
                    cooked_done[holder] = physx_cooked(stage, holder)
                cooked, why = cooked_done[holder]
                if cooked:
                    readings = dict(as_cooked=cooked, mesh_frame=[c @ np.asarray(s["linear"]).T + s["offset"]
                                                                  for c in cooked])
                    name, mismatch = cg.best_frame({k: np.vstack(v) for k, v in readings.items()}, authored)
                    pieces, source = readings[name], f"physx_cooked ({len(cooked)} pieces, {name}, box mismatch " \
                        f"{mismatch * 1e3:.1f} mm)"
                else:
                    source = f"authored hull (cooked pieces unavailable: {why})"
            for k, pts in enumerate(pieces):
                try:
                    hull = cg.convex_shape(pts, path=s["path"], piece=k, source=source)
                except Exception as exc:  # noqa: BLE001
                    self.notes.append(f"{s['path']}#{k}: no hull ({type(exc).__name__}: {exc})")
                    continue
                self._add(body, s["body"] < 0, hull)
        from isaaclab_physx.physics import PhysxManager

        dynamic = [b for b in self.bodies if not b["static"]]
        paths = [_env_path(b["path"], i) for i in range(self.n) for b in dynamic]
        self.view = PhysxManager.get_physics_sim_view().create_rigid_body_view(paths) if paths else None
        order = [str(p) for p in getattr(self.view, "prim_paths", [])]
        self.rows = {(i, b["path"]): order.index(_env_path(b["path"], i)) for i in range(self.n) for b in dynamic
                     if _env_path(b["path"], i) in order}

    def _build_newton(self, skip):
        from realm.sim import newton_access

        model = newton_access.model()
        self.access = newton_access
        labels = [str(label) for label in model.body_label]
        types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
        transforms, bodies = model.shape_transform.numpy(), model.shape_body.numpy()
        flags = model.shape_flags.numpy()
        from newton import GeoType
        from newton._src.geometry.flags import ShapeFlags

        root = ENV_ROOT.format(0) + "/"
        for k, label in enumerate(str(x) for x in model.shape_label):
            if not flags[k] & int(ShapeFlags.COLLIDE_SHAPES):
                continue
            b = int(bodies[k])
            body = labels[b] if b >= 0 else label
            if not (body.startswith(root) or (b < 0 and not body.startswith("/World/envs/"))) or skip in body + "/":
                continue
            pts = newton_points(model, k, GeoType, types, scales)
            if pts is None:
                self.notes.append(f"{label}: geometry type {int(types[k])} not measured")
                continue
            r, t = cg.quat_xyzw_matrix(transforms[k][3:7]), transforms[k][:3]
            try:
                hull = cg.convex_shape(pts @ r.T + t, path=label, piece=0, source="newton_model")
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"{label}: no hull ({type(exc).__name__}: {exc})")
                continue
            self._add(body, b < 0, hull)
        self.rows = {}
        for i in range(self.n):
            for b in self.bodies:
                if not b["static"] and _env_path(b["path"], i) in labels:
                    self.rows[(i, b["path"])] = labels.index(_env_path(b["path"], i))

    def poses(self) -> dict:
        "{(env, body path): (R, t)} of every rigid body this step (static bodies are identity)."
        if self.family == "physx":
            tf = _np(self.view.get_transforms()).reshape(-1, 7) if self.view is not None else np.zeros((0, 7))
        else:
            tf = self.access.state_0().body_q.numpy()
        return {key: (cg.quat_xyzw_matrix(tf[row][3:7]), tf[row][:3]) for key, row in self.rows.items()}

    def pose(self, poses, env: int, body: dict):
        "(R, t) of the body in env ``env``; a static one of env 0 is shifted to that env's origin (a clone)."
        if body["static"]:
            under = body["path"].startswith(ENV_ROOT.format(0) + "/")
            shift = np.asarray(self.env._origins[env], float) - np.asarray(self.env._origins[0], float)
            return np.eye(3), shift if under else np.zeros(3)
        return poses.get((env, body["path"]))

    def find(self, path):
        "The body record for an engine body / shape path of any env (None if not one of the bodies)."
        if path is None:
            return None
        p = path
        for e in range(self.n):
            p = _env0_path(p, e)
        for b in self.bodies:
            if p == b["path"] or p.startswith(b["path"] + "/") or any(p == s["path"] for s in b["pieces"]):
                return b
        return None

    def header(self) -> list:
        return [dict(path=b["path"], rel=b["rel"], static=b["static"], pieces=len(b["pieces"]),
                     source=b["pieces"][0]["source"],
                     piece_boxes=[[np.round(s["points"].min(0), 4).tolist(), np.round(s["points"].max(0), 4).tolist()]
                                  for s in b["pieces"]]) for b in self.bodies]


def newton_points(model, k: int, GeoType, types, scales):
    "Own-frame vertices of Newton shape ``k`` (BOX half sizes, meshes' vertices scaled, primitives sampled)."
    kind, scale = int(types[k]), np.asarray(scales[k], float)
    if kind == int(GeoType.BOX):
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * scale
    if kind in (int(GeoType.MESH), int(GeoType.CONVEX_MESH)):
        src = model.shape_source[k]
        verts = getattr(src, "vertices", None)
        return None if verts is None else np.asarray(verts, float) * scale
    prim = {int(GeoType.SPHERE): "sphere", int(GeoType.CAPSULE): "capsule", int(GeoType.CYLINDER): "cylinder",
            int(GeoType.CONE): "cone"}.get(kind)
    if prim is None:
        return None
    return cg.primitive_points(dict(type=prim, radius=scale[0], height=2 * scale[1], axis=2))


class ContactProbe:
    """Builds the host colliders once and returns, per control step, the row fields ``contact_rows``, ``finger_sd``
    and ``finger_pose`` (per env); with ``bodies="all"`` also ``contacts`` (every robot contact with a non-robot body,
    one row per contact) and ``body_sd`` (per body, the closest finger collider)."""

    def __init__(self, env, drawer, finger_links: str = FINGER_LINKS, bodies: str = "drawer"):
        from tooling.physics.drawer_probe import _body_prim
        from tooling.physics.twin_engines import usd_colliders

        h = env.h
        self.env, self.drawer, self.n, self.family = env, drawer, env.num_envs, env.preset.physics_family
        self.error, self.notes = None, []
        specs = env.plan.env_specs
        main = specs[0].main_object()
        if any(s.main_object().usd_path != main.usd_path for s in specs):
            raise ValueError("--contact_rows: every env must drive the same main object (env 0's colliders are used)")
        stage = h.scene.stage
        root = ENV_ROOT.format(0)
        (bodies_, _), shapes, _ = usd_colliders(stage, root=root, extra_roots=())
        drawer_path = _body_prim(stage, 0, main.name, drawer.geo[0]["body"])
        self.drawer_path = drawer_path
        names = list(h.robot.body_names)
        pattern = re.compile(finger_links)
        self.fingers, self.drawer_shapes = [], []
        for s in shapes:
            body = bodies_[s["body"]] if s["body"] >= 0 else None
            if body is None or not (body == drawer_path or body.startswith(root + "/Robot/")):
                continue
            link = body.rsplit("/", 1)[-1]
            if body != drawer_path and not (pattern.search(link) and link in names):
                continue
            try:
                hull = cg.convex_shape(cg.primitive_points(s) @ np.asarray(s["linear"]).T + s["offset"],
                                       path=s["path"], rel=_relative(s["path"], root))
            except Exception as exc:  # noqa: BLE001 - a degenerate collider is recorded, not fatal
                self.notes.append(f"{s['path']}: no hull ({type(exc).__name__}: {exc})")
                continue
            if body == drawer_path:
                self.drawer_shapes.append(hull)
            else:
                hull.update(link=link, link_id=names.index(link))
                self.fingers.append(hull)
        if not self.fingers or not self.drawer_shapes:
            raise ValueError(f"--contact_rows: {len(self.fingers)} finger and {len(self.drawer_shapes)} drawer colliders "
                             f"(finger links {finger_links!r}, drawer body {drawer_path})")
        for s, name in zip(self.drawer_shapes, short_names([s["path"] for s in self.drawer_shapes])):
            s["name"] = name
        for s, name in zip(self.fingers, finger_names([s["link"] for s in self.fingers])):
            s["name"] = name
        roles = cg.handle_roles(self.drawer_shapes, drawer.geo[0]["bar"], drawer.geo[0]["bar_size"])
        for s, role in zip(self.drawer_shapes, roles):
            s["role"] = role
        self.finger_links = sorted({s["link"] for s in self.fingers}, key=names.index)
        self.margins = self._margins(stage)
        self.every = bodies == "all"
        self.env_bodies, self.raw = None, None
        try:
            if self.family == "physx":
                self.pairs = PhysxPairs(env, drawer)
            else:
                self.pairs = NewtonPairs(env, drawer, every=self.every)
        except Exception as exc:  # noqa: BLE001 - the geometry rows still run
            self.pairs, self.error = None, f"contacts: {type(exc).__name__}: {exc}"
        if self.every:
            self.env_bodies = EnvBodies(env)
            if self.family == "physx":
                try:
                    self.raw = PhysxRaw(env, skip=getattr(self.pairs, "targets", ()))
                except Exception as exc:  # noqa: BLE001
                    self.error = (self.error or "") + f" raw contacts: {type(exc).__name__}: {exc}"

    def _margins(self, stage) -> dict:
        "Per collider rel path: the engine's contact margin terms (m); None where the engine leaves it unset."
        out = {}
        everything = self.fingers + self.drawer_shapes
        if self.family == "physx":
            # unauthored on a collider: the largest offset the articulation's PhysX view reports (engine truth, no names)
            fallback = dict(robot=self._view_offsets(self.env.h.robot, 0),
                            drawer=self._view_offsets(self.drawer.handles[0].asset, self.drawer.handles[0].inst))
            for s in everything:
                prim = stage.GetPrimAtPath(s["path"])
                vals = {}
                for key, attr in (("contact_offset", "physxCollision:contactOffset"),
                                  ("rest_offset", "physxCollision:restOffset")):
                    a = prim.GetAttribute(attr) if prim else None
                    v = a.Get() if a else None
                    vals[key] = float(v) if v is not None and np.isfinite(v) and v >= 0 else None
                    if vals[key] is None:
                        vals[key] = fallback["robot" if "link" in s else "drawer"].get(key)
                        vals[f"{key}_from"] = "physx_view_max"
                out[s["rel"]] = vals
            return out
        from realm.sim import newton_access

        model = newton_access.model()
        labels = {str(label): k for k, label in enumerate(model.shape_label)}
        margin, gap = model.shape_margin.numpy(), getattr(model, "shape_gap", None)
        gap = gap.numpy() if gap is not None else None
        for s in everything:
            k = labels.get(s["path"])
            out[s["rel"]] = dict(margin=None if k is None else float(margin[k]),
                                 gap=None if k is None or gap is None else float(gap[k]))
        return out

    @staticmethod
    def _view_offsets(asset, inst: int) -> dict:
        "The largest contact / rest offset PhysX holds over one articulation instance's shapes (None if unreadable)."
        view = getattr(asset, "root_view", None) or getattr(asset, "_root_physx_view", None)
        out = {}
        for key, name in (("contact_offset", "get_contact_offsets"), ("rest_offset", "get_rest_offsets")):
            try:
                out[key] = float(np.max(_np(getattr(view, name)())[inst]))
            except Exception:  # noqa: BLE001
                out[key] = None
        return out

    def threshold(self, finger: dict, shape: dict):
        "The pair's contact margin (m): PhysX the two contact offsets, Newton the two margins and gaps; None if unset."
        a, b = self.margins.get(finger["rel"], {}), self.margins.get(shape["rel"], {})
        keys = ("contact_offset",) if self.family == "physx" else ("margin", "gap")
        vals = [m.get(k) for m in (a, b) for k in keys]
        return None if any(v is None for v in vals) else float(sum(vals))

    def header(self) -> dict:
        "What the rows mean, recorded once in the run's JSON."
        out = dict(
            engine=self.family, shape_by=getattr(self.pairs, "shape_by", None), error=self.error, notes=self.notes,
            per_shape=getattr(self.pairs, "shape_by", None) == "engine",
            friction=getattr(self.pairs, "friction", True),
            force="on the drawer, world N; axial = along the drawer's opening axis (Drawer.read 'out')",
            point="env frame m", sd="m, finger x drawer collider; < 0: minus the penetration depth",
            refine_m=cg.REFINE_M, finger_links=self.finger_links,
            fingers=[dict(name=s["name"], link=s["link"], path=s["path"], vertices=np.round(s["points"], 5).tolist())
                     for s in self.fingers],
            drawer=[dict(name=s["name"], role=s["role"], path=s["path"], vertices=np.round(s["points"], 5).tolist())
                    for s in self.drawer_shapes],
            drawer_body=self.drawer_path, drawer_axis_body=np.asarray(self.drawer.geo[0]["axis"], float).tolist(),
            margins=self.margins,
            thresholds=[[self.threshold(f, d) for d in self.drawer_shapes] for f in self.fingers])
        if self.every:
            out.update(bodies=self.env_bodies.header(), body_notes=self.env_bodies.notes,
                       contacts=("per contact: link, body (env 0 path), piece (collider path#piece), point and "
                                 "point_drawer (driven drawer body frame), normal_drawer (the body's outward surface "
                                 "normal, drawer frame), fn (N, normal force, > 0 pushes the body), ft (N, tangential; "
                                 "PhysX: drawer body only), axial (N), face (of the piece's hull, drawer-frame name)"),
                       body_sd="per env, per body (header order): [signed distance m, finger index, piece index]",
                       tangential=("engine contact force (friction included)" if self.family == "newton" else
                                   "drawer body: filtered friction matrix split by normal force; other bodies: none "
                                   "(raw contact data is normal only)"))
        return out

    def __call__(self, run) -> dict:
        "The step row's contact fields; a failed read is recorded once and leaves the fields empty."
        try:
            return self._read(run)
        except Exception as exc:  # noqa: BLE001 - a failed contact read must not end the probe
            self.error = self.error or f"read: {type(exc).__name__}: {exc}"
            empty = dict(contact_rows=None, finger_sd=None, finger_pose=None)
            if self.every:
                empty.update(contacts=None, body_sd=None)
            return empty

    def _read(self, run) -> dict:
        h, d = self.env.h, self.drawer
        origins = self.env._origins
        pos, quat = _np(h.robot.data.body_link_pos_w), _np(h.robot.data.body_link_quat_w)
        names = list(h.robot.body_names)
        sd, poses, drawer_pose, posed_f = [], [], [], []
        for i in range(self.n):
            hd, b = d.handles[i], d.body_ids[i]
            dr = cg.quat_xyzw_matrix(_np(hd.asset.data.body_link_quat_w)[hd.inst, b])
            dt = _np(hd.asset.data.body_link_pos_w)[hd.inst, b]
            drawer_pose.append((dr, dt))
            posed_d = [cg.posed(s, dr, dt) for s in self.drawer_shapes]
            fingers = [cg.posed(f, cg.quat_xyzw_matrix(quat[i, f["link_id"]]), pos[i, f["link_id"]])
                       for f in self.fingers]
            posed_f.append(fingers)
            sd.append([[round(cg.signed_distance(pf, s)[0], 5) for s in posed_d] for pf in fingers])
            poses.append({link: np.round(np.r_[pos[i, names.index(link)] - origins[i], quat[i, names.index(link)]], 5)
                          .tolist() for link in self.finger_links})
        read = list(self.pairs.read()) if self.pairs is not None else []
        if self.raw is not None:
            read += self.raw.read()
        contacts = [[] for _ in range(self.n)]
        details = [[] for _ in range(self.n)]
        by_path = {s["path"]: s["name"] for s in self.drawer_shapes}
        out_axis = np.asarray(run.state["out"], float)
        body_poses = self.env_bodies.poses() if self.every else None
        for c in read:
            env = c["env"]
            if not 0 <= env < self.n:
                continue
            point = None if c["point"] is None else np.asarray(c["point"], float)
            on_drawer = c.get("drawer", _env0_path(str(c["body"]), env) == self.drawer_path)
            if on_drawer:
                if c["shape"] is not None:
                    name = by_path.get(_env0_path(c["shape"], env), c["shape"])
                elif point is not None:
                    dr, dt = drawer_pose[env]
                    name = self.drawer_shapes[cg.nearest_shape(self.drawer_shapes, dr.T @ (point - dt))]["name"]
                else:
                    name = None
                contacts[env].append(dict(link=c["link"], shape=name, force=np.asarray(c["force"], float),
                                          point=(point - origins[env]) if point is not None else np.full(3, np.nan),
                                          sep=c["sep"]))
            if self.every:
                details[env].append(self._detail(c, env, point, drawer_pose[env], body_poses, out_axis[env]))
        out = dict(contact_rows=[cg.aggregate_contacts(c, out_axis[i]) for i, c in enumerate(contacts)],
                   finger_sd=sd, finger_pose=poses)
        if self.every:
            out.update(contacts=details, body_sd=[self._body_sd(i, posed_f[i], body_poses) for i in range(self.n)])
        return out

    def _detail(self, c, env, point, drawer_pose, body_poses, axis) -> dict:
        "One contact: body, piece, points, outward normal and forces in the drawer frame, the face it lies on."
        dr, dt = drawer_pose
        origins = self.env._origins
        body = self.env_bodies.find(c["body"]) if c["body"] is not None else None
        if body is None and point is not None:          # no actor path: the nearest hull of every body
            best = None
            for b in self.env_bodies.bodies:
                pose = self.env_bodies.pose(body_poses, env, b)
                if pose is None:
                    continue
                v = min(cg.point_plane_distance(s, pose[0].T @ (point - pose[1])) for s in b["pieces"])
                best = (v, b) if best is None or v < best[0] else best
            body = best[1] if best else None
        row = dict(link=c["link"], body=None if body is None else body["rel"], engine_body=c["body"],
                   force=np.round(np.asarray(c["force"], float), 4).tolist(),
                   axial=round(float(np.asarray(c["force"], float) @ (axis / np.linalg.norm(axis))), 4),
                   fn=None if c["fn"] is None else round(c["fn"], 4), ft=None if c["ft"] is None else round(c["ft"], 4),
                   sep=None if c["sep"] is None else round(c["sep"], 6), piece=None, face=None)
        if point is not None:
            row.update(point=np.round(point - origins[env], 5).tolist(), point_drawer=np.round(dr.T @ (point - dt), 5).tolist())
        if c["n_out"] is not None:
            row["normal_drawer"] = np.round(dr.T @ -np.asarray(c["n_out"], float), 4).tolist()
        pose = None if body is None else self.env_bodies.pose(body_poses, env, body)
        if body is not None and point is not None and pose is not None:
            local = pose[0].T @ (point - pose[1])
            pieces = body["pieces"]
            if c["shape"] is not None:
                k = next((j for j, s in enumerate(pieces) if s["path"] == _env0_path(c["shape"], env)), None)
            else:
                k = None
            k = cg.nearest_shape(pieces, local) if k is None else k
            shape = pieces[k]
            face, edge, value = cg.face_of(shape, local)
            up = dr.T @ np.array([0.0, 0.0, 1.0])
            axis_d = np.asarray(self.drawer.geo[0]["axis"], float)

            def label(f):
                return cg.face_label(dr.T @ (pose[0] @ shape["planes"][f, :3]), axis_d, up)

            row.update(piece=f"{shape['path'].rsplit('/', 1)[-1]}#{shape['piece']}", piece_index=k,
                       face=label(face) + ("" if edge is None else f"|{label(edge)} edge"),
                       face_normal_drawer=np.round(dr.T @ (pose[0] @ shape["planes"][face, :3]), 4).tolist(),
                       plane_m=round(value, 5))
        return row

    def _body_sd(self, env, fingers, body_poses) -> list:
        "Per body: [smallest signed distance of any finger collider to any piece (m), finger index, piece index]."
        out = []
        for b in self.env_bodies.bodies:
            pose = self.env_bodies.pose(body_poses, env, b)
            if pose is None:
                out.append(None)
                continue
            best = None
            for k, s in enumerate(b["pieces"]):
                ps = cg.posed(s, *pose)
                for j, pf in enumerate(fingers):
                    v = cg.signed_distance(pf, ps)[0]
                    if best is None or v < best[0]:
                        best = [round(v, 5), j, k]
            out.append(best)
        return out


def finger_names(links) -> list:
    "Each finger collider's name: its link, numbered (``link#k``) where the link has several."
    seen, out = {}, []
    for link in links:
        k = seen.get(link, 0)
        seen[link] = k + 1
        out.append((link, k))
    return [link if links.count(link) == 1 else f"{link}#{k}" for link, k in out]
