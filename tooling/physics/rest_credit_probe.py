"""R2.3 / R5.1 rest-and-credit probe (GPU, measurement only): ``examples/02_evaluate.py`` with a scripted debug policy
and per-control-step object records. Derived from the P5c validity probe; reads the solver through the tree's
own accessors only.

    PROBE_OUT=/logs/probe PROBE_POLICY=<hold|noise|sweep|push> python -u tooling/physics/rest_credit_probe.py \
        <arguments of examples/02_evaluate.py>
    python -m tooling.physics.rest_credit_summary <out root>      # host: rates per cell and the credit table

PROBE_POLICY:
  hold   REALM's debug hold (the arm holds its start pose, gripper open)
  noise  joint control: the start pose plus N(0, NOISE_RAD) per joint, redrawn every 8 steps; gripper toggled at
         random every 24 steps (the P8.4.1 noise policy)
  sweep  joint control: the arm sweeps down over the desk and toggles the gripper (P3's sweep)
  push   ee_absolute: tracked push through the main object (its live position in the robot frame), alternating x and
         y passes 12 cm either side at 2 cm above it, then a lift; the gripper stays open throughout (a close near the
         object is a grasp attempt, which push may not earn) (NOTE 88: the target is
         the live main object; the summary marks a push row invalid when the main object moved < 2 cm)

Per wave ``wave_<r0>-<rN>.npz``: per control step after the warm-up, every env's joint_err / qd (S, N, 7), the
dynamic objects' root positions ``obj_pos`` (S, M, 3, env frame), quaternions ``obj_quat`` (S, M, 4, xyzw as
Isaac Lab main holds them) and linear speed ``obj_speed`` (S, M); the reset-settle poses (``settle_pos`` / ``settle_quat``)
and ``obj_env`` / ``obj_name`` / ``obj_role``; ``run_ids``. Nothing in REALM is changed except the debug adapter's
actions (``noise`` / ``sweep`` / ``push``).

``--probe_depen_cap <m/s>`` (R2.7's one-cell before/after check, PhysX only; a diagnostic, never a default): a probe
argument, consumed here before ``examples/02_evaluate.py`` sees the command line, so no eval path and no environment
variable can set it (``tests/test_rest_credit_summary.py`` pins this). Every rigid body
under the env prims that is not the robot and not kinematic (the twin objects) is authored
``physxRigidBody:maxDepenetrationVelocity`` = the value just before ``sim.reset()``, as ``realm/sim/assets.py`` does for
REALM's own bodies.
``events.jsonl`` records how many bodies were capped. The patch is installed in the ``_import_stack`` hook, after the
app is launched: ``realm.sim.scene_builder`` imports pxr / isaaclab at module scope (``tests/test_rest_credit_summary.py``
pins that no probe flag imports a Kit module before launch).

``--probe_step0 <env,env,...>`` (A-R35.1, the step-0 ejection read; a probe argument like the cap): for the listed
envs of every wave, after the reset settle (``settle``) and after the warm-up (``warm``), ``probe/step0.json`` gets
per object its planned box (``realm.sim.frames.aabb_bounds`` of the plan's centre, extent and orientation), the box
of its delivered colliders at their live poses (PhysX: the stage's colliders under the env,
``twin_engines.usd_colliders``, carried by one rigid-body view's transforms, as ``PhysxEngine.shape_bounds_at``;
Newton: the model's shape bounds at ``state_0``), the contact / rest offsets the engine reports for its shapes (PhysX
``get_contact_offsets`` / ``get_rest_offsets``, Newton ``shape_margin`` / ``shape_thickness``), the prim's composed
references (which prototype the env got), and the overlapping pairs (``rest_credit_summary.step0_pairs``).
VERIFY-IN-CONTAINER: the view's offset getters (as delivery_census reads them), Newton's shape arrays and the
references metadata read.
"""
import json

import numpy as np
import os
import runpy
import sys
import time

OUT = os.environ["PROBE_OUT"]
os.makedirs(OUT, exist_ok=True)
POLICY = os.environ.get("PROBE_POLICY", "hold")
NOISE_RAD = float(os.environ.get("NOISE_RAD", "0.15"))
ADVANCE = int(os.environ.get("PROBE_ADVANCE", "16"))
#: PROBE_POLICY=push: per env, the main object's position in the robot frame (set every step by record()).
MAIN = {}
VIEWS = {"views": None}
EVENTS = open(os.path.join(OUT, "events.jsonl"), "a", buffering=1)
T0 = time.time()


def emit(kind, **kw):
    EVENTS.write(json.dumps(dict(kind=kind, t=round(time.time() - T0, 3), **kw)) + "\n")


def _np(value):
    value = getattr(value, "torch", value)
    return value.detach().cpu().numpy()


def _dynamic(env):
    rows = []
    for e, objects in enumerate(env.h.env_objects):
        for name, h in objects.items():
            if h.asset is not None and h.inst >= 0 and not h.spec.fixed_base:
                rows.append((e, name, h))
    return rows


def record(env):
    import numpy as np
    from scipy.spatial.transform import Rotation

    h = env.h
    if getattr(env, "_p5c_rows", None) is None:
        env._p5c_rows = _dynamic(env)
        env._p5c_steps = []
    q = _np(h.robot.data.joint_pos)[:, h.arm_joint_ids]
    qd = _np(h.robot.data.joint_vel)[:, h.arm_joint_ids]
    robot = getattr(env, "drive", env)   # d2: the one Env's drive (DroidFranka); before: RealmEnv itself
    target = robot._arm_target
    target = target.detach().cpu().numpy() if hasattr(target, "detach") else np.asarray(target)
    ee_pos_err = np.full(env.num_envs, np.nan)
    ee_rot_err = np.full(env.num_envs, np.nan)
    if robot._ee is not None and robot._ee_command is not None and robot._ee.mode == "ee_absolute":
        pos, raw = robot._ee.ee_link_pose_in_root()
        good = np.isfinite(pos).all(1) & np.isfinite(raw).all(1) & (np.linalg.norm(raw, axis=1) > 0.5)
        if not good.all():   # a blown-up env: its EE frame is not a pose (the env ends PHYSICS_NAN)
            emit("ee_nonfinite", step=len(env._p5c_steps), envs=np.flatnonzero(~good).tolist())
        cmd = np.array(robot._ee_command, float)
        goal = cmd[:, :3] + np.array([0.0, 0.0, robot._ee.height_offset])
        ee_pos_err[good] = np.linalg.norm(pos[good] - goal[good], axis=1)
        if good.any():
            quat = robot._ee.ee_quat(raw[good])
            rot = Rotation.from_euler("xyz", cmd[good, 3:6]) * Rotation.from_quat(quat).inv()
            ee_rot_err[good] = rot.magnitude()
    cache, pos, speed, quat = {}, [], [], []
    origins = env._origins
    for e, name, oh in env._p5c_rows:
        key = id(oh.asset)
        if key not in cache:
            cache[key] = (_np(oh.asset.data.root_pos_w), _np(oh.asset.data.root_lin_vel_w),
                          _np(oh.asset.data.root_quat_w))
        p, v, qq = cache[key]
        pos.append(p[oh.inst] - origins[e])
        speed.append(float(np.linalg.norm(v[oh.inst])))
        quat.append(qq[oh.inst])
    views = VIEWS["views"]
    for (e, name, oh), p in zip(env._p5c_rows, pos):
        if getattr(oh.spec, "role", "") != "main":
            continue
        if hasattr(env, "to_robot_frame"):     # d3+: env_logic.DroidWaveLogic.to_robot_frame (1.x _world2robot)
            MAIN[e] = np.asarray(env.to_robot_frame(e, np.r_[p, 0.0, 0.0, 0.0]), float)[:3]
        elif views is not None:                # before: the per-env view's world2robot
            MAIN[e] = np.asarray(views[e].world2robot(np.r_[p, 0.0, 0.0, 0.0]))[:3]
    from isaaclab.utils.math import subtract_frame_transforms

    root = h.robot.data.root_pose_w.torch
    link = h.robot.data.body_link_pose_w.torch[:, h.ee_body_id]
    ee_p, ee_q = subtract_frame_transforms(root[:, :3], root[:, 3:7], link[:, :3], link[:, 3:7])
    gripper = _np(h.robot.data.joint_pos)[:, h.gripper_joint_id]
    env._p5c_steps.append(dict(joint_err=np.abs(q - target), qd=qd, ee_pos_err=ee_pos_err, ee_rot_err=ee_rot_err,
                               obj_pos=np.asarray(pos).reshape(-1, 3), obj_speed=np.asarray(speed),
                               obj_quat=np.asarray(quat).reshape(-1, 4),
                               q=q, target=target, ee_link_pos=_np(ee_p), ee_link_quat=_np(ee_q), gripper=gripper))


def settle_poses(env):
    "Every dynamic object's root position and quaternion (env frame), in ``_dynamic`` order."
    import numpy as np

    rows, pos, quat, cache = _dynamic(env), [], [], {}
    for e, name, oh in rows:
        key = id(oh.asset)
        if key not in cache:
            cache[key] = (_np(oh.asset.data.root_pos_w), _np(oh.asset.data.root_quat_w))
        p, q = cache[key]
        pos.append(p[oh.inst] - env._origins[e])
        quat.append(q[oh.inst])
    return dict(settle_pos=np.asarray(pos).reshape(-1, 3), settle_quat=np.asarray(quat).reshape(-1, 4),
                settle_names=np.array([f"{e}:{n}" for e, n, _ in rows]))


def dump(env):
    import numpy as np

    steps = getattr(env, "_p5c_steps", None) or []
    ids = [spec.extras.get("run_id", i) for i, spec in enumerate(env.plan.env_specs)]
    out = {k: np.stack([s[k] for s in steps]) for k in steps[0]} if steps else {}
    rows = env._p5c_rows or []
    out["obj_env"] = np.array([e for e, _, _ in rows], int)
    out["obj_name"] = np.array([n for _, n, _ in rows])
    out["obj_role"] = np.array([getattr(oh.spec, "role", "") or "" for _, _, oh in rows])
    out["run_ids"] = np.asarray(ids)
    out.update(getattr(env, "_p5c_settle", None) or {})
    for name, image in (getattr(env, "_p5c_first", None) or {}).items():
        out[f"first_{name}"] = image
    np.savez_compressed(os.path.join(OUT, f"wave_{ids[0]}-{ids[-1]}.npz"), **out)
    emit("wave", run_ids=ids, steps=len(steps), objects=len(rows))
    env._p5c_rows, env._p5c_steps = None, []


def patch_depenetration_cap(cap):
    """``--probe_depen_cap``: before the physics reset, author the cap on every dynamic rigid body under the env prims
    that is not the robot (the twin objects; static supports carry no dynamic body)."""
    from realm.sim import scene_builder

    reset_physics = scene_builder._reset_physics

    def _reset_physics(sim, scene, provider):
        from pxr import PhysxSchema, Usd, UsdPhysics

        n = 0
        for env_path in scene.env_prim_paths:
            root = scene.stage.GetPrimAtPath(env_path)
            for p in Usd.PrimRange(root):
                path = str(p.GetPath())
                if "/Robot" in path or not p.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                kin = UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
                if kin:
                    continue
                PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateMaxDepenetrationVelocityAttr(float(cap))
                n += 1
        emit("depen_cap", bodies=n, cap=float(cap), envs=len(scene.env_prim_paths))
        return reset_physics(sim, scene, provider)

    scene_builder._reset_physics = _reset_physics


STEP0 = {"envs": None, "records": []}


def _shape_offsets(family, labels, views=None):
    "{shape label: (contact offset, rest offset)} the engine reports (module docstring)."
    out = {}
    if family == "newton":
        from realm.sim import newton_access

        model = newton_access.model()
        margin = getattr(model, "shape_margin", None) or getattr(model, "shape_contact_margin", None)
        thick = getattr(model, "shape_thickness", None)
        want = set(labels)
        for s, label in enumerate(str(v) for v in model.shape_label):
            if label in want:
                out[label] = (None if margin is None else float(margin.numpy()[s]),
                              None if thick is None else float(thick.numpy()[s]))
        return out
    view, bodies, shapes = views
    offsets = _np_any(view.get_contact_offsets()).reshape(len(bodies), -1)
    rests = _np_any(view.get_rest_offsets()).reshape(len(bodies), -1)
    paths = [str(p) for p in view.prim_paths]
    seen = {}
    for shape in shapes:
        if shape["body"] < 0:
            continue
        row = paths.index(bodies[shape["body"]])
        k = seen.get(row, 0)
        seen[row] = k + 1
        if k < offsets.shape[1]:
            out[shape["path"]] = (float(offsets[row, k]), float(rests[row, k]))
    return out


def _np_any(value):
    value = getattr(value, "torch", value)
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if callable(getattr(value, "numpy", None)):
        return np.asarray(value.numpy())
    return np.asarray(value)


def step0_read(env, phase):
    "``--probe_step0``: one record per listed env (module docstring); errors are recorded, never raised."
    from realm.sim.frames import aabb_bounds
    from tooling.physics.rest_credit_summary import plan_vs_delivered, step0_pairs

    family = env.preset.physics_family
    ids = [spec.extras.get("run_id", i) for i, spec in enumerate(env.plan.env_specs)]
    for e in STEP0["envs"] or []:
        if e >= env.num_envs:
            continue
        rec = dict(env=e, run_id=ids[e], phase=phase, objects=[], pairs=[])
        try:
            root = f"/World/envs/env_{e}"
            origin = np.asarray(env._origins[e], float)
            if family == "newton":
                from tooling.physics.twin_engines import NewtonEngine

                eng = NewtonEngine(env)
                try:
                    sh = eng.shapes()
                finally:
                    eng.close()
                labels, lower, upper = list(sh["labels"]), np.asarray(sh["lower"]), np.asarray(sh["upper"])
                views = None
            else:
                from isaaclab_physx.physics import PhysxManager

                from tooling.physics.twin_engines import primitive_bounds, quat_matrix, usd_colliders

                (bodies, _), shapes, _ = usd_colliders(env.h.scene.stage, root=root, extra_roots=())
                view = PhysxManager.get_physics_sim_view().create_rigid_body_view(bodies)
                paths = [str(p) for p in view.prim_paths]
                poses = _np_any(view.get_transforms()).reshape(-1, 7)[[paths.index(b) for b in bodies]]
                labels = [sh_["path"] for sh_ in shapes]
                bounds = [primitive_bounds(sh_) if sh_["body"] < 0 else
                          primitive_bounds(sh_, quat_matrix(poses[sh_["body"], 3:]), poses[sh_["body"], :3])
                          for sh_ in shapes]
                lower = np.array([b[0] for b in bounds]).reshape(-1, 3)
                upper = np.array([b[1] for b in bounds]).reshape(-1, 3)
                views = (view, bodies, shapes)
            try:
                offsets = _shape_offsets(family, labels, views)
            except Exception as exc:  # noqa: BLE001 - a side record
                offsets, rec["offsets_error"] = {}, f"{type(exc).__name__}: {exc}"
            stage = env.h.scene.stage
            boxes = []
            for name, hd in env.h.env_objects[e].items():
                spec = hd.spec
                leaf = (hd.asset.cfg.prim_path.rsplit("/", 1)[-1] if hd.asset is not None else name)
                prefix = f"{root}/{leaf}"
                rows = [k for k, lab in enumerate(labels) if lab == prefix or lab.startswith(prefix + "/")]
                o = dict(name=name, fixed=bool(spec.fixed_base))
                if spec.position is not None and spec.bounding_box is not None:
                    plo, phi = aabb_bounds(spec.position, spec.bounding_box, spec.orientation or (0, 0, 0, 1))
                    o.update(plan_lower=np.asarray(plo).tolist(), plan_upper=np.asarray(phi).tolist())
                if rows:
                    lo, hi = lower[rows].min(0) - origin, upper[rows].max(0) - origin
                    o.update(lower=lo.tolist(), upper=hi.tolist(), shapes=len(rows))
                    if "plan_lower" in o:
                        o["delivered"] = plan_vs_delivered(o["plan_lower"], o["plan_upper"], lo, hi)
                    off = [offsets[labels[k]] for k in rows if labels[k] in offsets]
                    if off:
                        o["contact_offset"] = max((c for c, _ in off if c is not None), default=None)
                        o["rest_offset"] = max((r for _, r in off if r is not None), default=None)
                    boxes.append(o)
                prim = stage.GetPrimAtPath(prefix)
                if prim and prim.IsValid():
                    refs = prim.GetMetadata("references")
                    o["reference"] = None if refs is None else str(refs)[:300]
                rec["objects"].append(o)
            rec["pairs"] = step0_pairs(boxes)
        except Exception as exc:  # noqa: BLE001 - a side record
            rec["error"] = f"{type(exc).__name__}: {exc}"
        STEP0["records"].append(rec)
    with open(os.path.join(OUT, "step0.json"), "w") as f:
        json.dump(STEP0["records"], f, default=float)


def patch_env(env_module):
    cls = getattr(env_module, "RealmEnv", None) or env_module.Env   # d2: one env class
    step, warmup = cls.step, cls.warmup

    def warmup_(self, *a, **kw):
        settle = settle_poses(self)          # after the reset settle, before the warm-up
        if STEP0["envs"]:
            step0_read(self, "settle")
        obs = warmup(self, *a, **kw)
        if STEP0["envs"]:
            step0_read(self, "warm")
        self._p5c_live = True
        self._p5c_rows, self._p5c_steps = None, []
        self._p5c_settle = settle
        self._p5c_first = {name: np.asarray(getattr(obs, name)).copy() for name in ("base_im", "wrist_im")
                           if getattr(obs, name, None) is not None}
        return obs

    def step_(self, *a, **kw):
        out = step(self, *a, **kw)
        if getattr(self, "_p5c_live", False):
            record(self)
        return out

    cls.step, cls.warmup = step_, warmup_


def patch_eval():
    from realm import eval as eval_module

    run_wave = eval_module.run_wave

    def run_wave_(wave_env, policy, config, sinks):
        views = getattr(wave_env, "views", None)
        if views is None and hasattr(wave_env.env, "view"):     # since d3 the env has no per-env views
            views = [wave_env.env.view(i) for i in range(wave_env.num_envs)]
        VIEWS["views"] = views
        MAIN.clear()
        run = run_wave(wave_env, policy, config, sinks)
        wave_env.env._p5c_live = False
        dump(wave_env.env)
        return run

    eval_module.run_wave = run_wave_


def patch_policy():
    import numpy as np

    from realm.inference import client as client_module

    adapter = client_module._DebugAdapter
    adapter._count = 0
    init = adapter.__init__

    def __init__(self, host, port):
        init(self, host, port)
        self._slot = adapter._count
        adapter._count += 1
        self._t, self._base = 0, None

    def infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state,
              use_base_im_second=False, ee_control=False, cartesian_position=None):
        if (POLICY in ("eesweep", "push")) != bool(ee_control):
            raise ValueError(f"PROBE_POLICY={POLICY} with ee_control={ee_control}")
        pose = np.asarray(cartesian_position if ee_control else robot_state, float)
        if self._base is None:
            self._base = pose.copy()
        phase = 0.7 * self._slot
        rows = []
        for k in range(adapter.CHUNK if POLICY != "noise" else ADVANCE):
            t = self._t + k
            if POLICY == "noise":
                rng = np.random.default_rng([1234, self._slot, t // 8])
                grip = np.random.default_rng([4321, self._slot, t // 24]).integers(0, 2)
                rows.append(np.r_[self._base + rng.normal(0.0, NOISE_RAD, self._base.shape), float(grip)])
                continue
            s = np.sin(2 * np.pi * t / 48.0 + phase)
            c = np.sin(2 * np.pi * t / 96.0 + phase)
            q = self._base.copy()
            if POLICY == "push":   # push through the main object, alternating x and y sweeps, then a lift; gripper open throughout
                target = MAIN.get(self._slot)
                if target is not None:
                    cycle, u = divmod(t, 120)
                    axis = cycle % 2
                    sign = 1.0 if (cycle // 2) % 2 == 0 else -1.0
                    side = np.zeros(3)
                    if u < 30:
                        side[axis], lift = -0.12 * sign, 0.12
                    elif u < 50:
                        side[axis], lift = -0.12 * sign, 0.02
                    elif u < 95:
                        side[axis], lift = sign * (-0.12 + 0.24 * (u - 50) / 45.0), 0.02
                    else:
                        side[axis], lift = 0.12 * sign, 0.02 + 0.15 * (u - 95) / 25.0
                    q[:3] = target + side + np.array([0.0, 0.0, lift])
                rows.append(np.r_[q, 1.0])   # the push never closes: a close near the object is a grasp attempt
                continue
            if ee_control:   # a 8 x 10 x 6 cm loop and a 0.3 rad yaw swing around the start pose
                q[0] += 0.04 * s
                q[1] += 0.05 * c
                q[2] += -0.03 + 0.03 * s
                q[5] += 0.15 * c
            else:
                q[1] += 0.55 + 0.35 * s
                q[3] += 0.5 + 0.4 * s
                q[0] += 0.6 * c
                q[5] += 0.3 * s
            rows.append(np.r_[q, 1.0 if (t // 24) % 2 == 0 else 0.0])
        self._t += ADVANCE
        return np.asarray(rows)

    reset = client_module.InferenceClient.reset

    def reset_(self):
        reset(self)
        if isinstance(self._adapter, adapter):
            self._adapter._t, self._adapter._base = 0, None

    adapter.__init__, adapter.infer = __init__, infer
    client_module.InferenceClient.reset = reset_


def split_probe_args(argv):
    """(depenetration cap or None, the remaining arguments for ``examples/02_evaluate.py``): the probe's own
    ``--probe_depen_cap V`` / ``--probe_depen_cap=V`` is removed; everything else is passed through unchanged."""
    cap, rest = split_probe_options(argv)[:2]
    return cap, rest


def split_probe_options(argv):
    """(depenetration cap or None, eval arguments, step-0 env indices or None): ``--probe_depen_cap`` as in
    :func:`split_probe_args` and ``--probe_step0 E[,E...]`` (``=`` forms too) removed; the rest passed through."""
    cap, envs, rest, it = None, None, [], iter(argv)
    for arg in it:
        if arg == "--probe_depen_cap":
            cap = float(next(it))
        elif arg.startswith("--probe_depen_cap="):
            cap = float(arg.split("=", 1)[1])
        elif arg == "--probe_step0":
            envs = [int(v) for v in next(it).split(",")]
        elif arg.startswith("--probe_step0="):
            envs = [int(v) for v in arg.split("=", 1)[1].split(",")]
        else:
            rest.append(arg)
    if cap is not None and not cap > 0:
        raise ValueError(f"--probe_depen_cap must be > 0 m/s, got {cap}")
    if envs is not None and any(e < 0 for e in envs):
        raise ValueError(f"--probe_step0 takes env indices >= 0, got {envs}")
    return cap, rest, envs


if __name__ == "__main__":
    depen_cap, eval_args, STEP0["envs"] = split_probe_options(sys.argv[1:])
    emit("start", argv=sys.argv[1:], policy=POLICY, depen_cap=depen_cap, step0_envs=STEP0["envs"])
    from realm import eval as eval_module

    patch_eval()
    if POLICY != "hold":
        patch_policy()
    import_stack = eval_module._import_stack

    def _import_stack():
        stack = import_stack()
        from realm.environments import env as env_module

        if not getattr(env_module, "_p5c_probe", False):
            patch_env(env_module)
            env_module._p5c_probe = True
            if depen_cap is not None:
                # here, inside the launched app: realm.sim.scene_builder imports pxr / isaaclab at module scope, and
                # importing it before SimulationApp (the flag's old place) made Kit fail to load omni.usd (rc 127)
                patch_depenetration_cap(depen_cap)
        return stack

    eval_module._import_stack = _import_stack
    sys.argv = ["examples/02_evaluate.py"] + eval_args
    runpy.run_path("examples/02_evaluate.py", run_name="__main__")
    emit("end")
