"""Drop, settle, hold and push every catalogue asset on the base task's support; flag what misbehaves. GPU.

    ./scripts/run_apptainer.sh python -u tooling/physics/settle_probe.py --sim_preset newton \
        --packages all --per_wave 21 --out /logs/settle_newton.json

Each wave is one DROID env (the base task's stage, robot holding its reset pose, its main and
target objects moved to the support's corners) with up to ``--per_wave`` catalogue assets as distractors on a
support-contained grid, at least 19 cm apart, shrunk to fit 18 cm where larger, dropped from 2 cm above the desk top. The
spawn path is the benchmark's (``droid_env``), so the collider rules of ``realm/sim/colliders`` run
as in an evaluation (``REALM_COLLIDER_RULES=legacy`` for the earlier rules). Phases:

    settle   reset + warm-up (the benchmark's own)
    hold     ``--hold`` control steps untouched: drift is creep / jitter of a resting object
    push     every asset gets 0.8 m/s along y, neighbouring columns towards each other, then
             ``--push`` steps: head-on object-object contacts, sliding and toppling

Per asset and phase: ``sunk`` (its lowest collider point, from the body pose, more than 5 mm below the desk top while over it),
``off_desk``, ``nan``, ``moved`` (xy from the planned centre, m), and over the push phase ``flung``
(lowest collider point more than 25 cm above the desk top at any step, or faster than 4 m/s) and the peak
speed. Per wave: wall-clock ms per control step in the hold and push phases (cameras off, so physics
and state reads) and on Newton the peak of Newton's rigid contact count per world.
Prints ``SETTLE {...}`` per wave and ``SETTLE_TOTAL {...}``; ``--out`` keeps per-asset rows.
"""
from __future__ import annotations

from realm.sim import newton_access
import argparse
import dataclasses
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))   # run as a script path inside the container

from realm.sim.presets import resolve_preset_from_args  # noqa: E402
from tooling.common import add_preset_args, twin_config, write_json  # noqa: E402
from tooling.physics.twin_engines import NEAR_SPAWN_M  # noqa: E402

GATE_PROTOCOL = "support-contained-v8"
MAX_PER_WAVE = 21
MAX_DIM = 0.18
#: Probe grid: slot margin from the support edge beyond half a probe, and the gap between probes.
GRID_MARGIN, GRID_GAP = 0.005, 0.01
DROP = 0.02
PUSH_SPEED = 0.8
SUNK_TOL, FLUNG_HEIGHT, FLUNG_SPEED = 0.005, 0.25, 4.0
#: A body whose collider bottom is this far below the desk top has fallen off it.
OFF_DESK_DROP = 0.05
#: Catalogue entries larger than this (m) are desks, furniture or crates, not probes.
MAX_PROBE_EXTENT = 0.5
#: The base task's main and target objects are parked at these support corners, just above the top.
CORNERS = {"main": (0.32, 0.8), "target": (0.36, -0.78)}
CORNER_LIFT = 0.002
REGISTRY = "registry:"
#: Environment knobs that change what the probe measures: part of its identity.
PROBE_OVERRIDES = ("REALM_COLLIDER_RULES", "REALM_NEWTON_HULL_VERTICES", "REALM_MJWARP_OVERRIDES",
                   "REALM_NEWTON_SUBSTEPS", "REALM_NEWTON_EQ_SOLREF", "REALM_NEWTON_GEOM_SOLREF",
                   "REALM_NEWTON_COLLIDE_HZ")
_RING = 32


def registry_entries():
    "{registry key: entry} of the movable, non-articulated bimanual registry assets with known extents."
    from realm.environments.task_specs import registry

    from realm.assets.wrappers import is_built

    return {k: r for k, r in sorted(registry().items()) if is_built(r)
            and r.get("native_extent") and not r.get("articulated")}


def _registry_usd(key):
    "Absolute logical USD path of an object-list row (the spawn builds its wrapper)."
    from realm.assets.wrappers import logical_path
    from realm.paths import DATA_ROOT

    return str(DATA_ROOT / logical_path(key))


def _packages(arg, catalog, with_registry=False):
    if arg == "all":
        names = sorted(catalog._packages)
        if with_registry:
            names += [REGISTRY + k for k in registry_entries()]
    elif Path(arg).is_file():
        names = [w for w in Path(arg).read_text().split() if w]
    else:
        names = [w for w in arg.split(",") if w]
    keep = []
    for name in names:
        if not name.startswith(REGISTRY):
            entry = catalog.get(name)
            if "surface" in set(entry.tags or []) or max(entry.extent or [9.0]) > MAX_PROBE_EXTENT:
                continue
        keep.append(name)
    return keep


def support_footprint(spec, surface):
    from realm.environments.footprints import round_top, top_extent, top_yaw
    from realm.placement import support_top

    return support_top(surface.position, top_extent(spec, surface), disc=round_top(spec), yaw=top_yaw(spec))


def probe_grid(footprint):
    """Non-overlapping axis-aligned probe footprints, starting nearest the support centre.

    Every probe lies inside the support: a probe that falls off it cannot establish collider failure.
    """
    x0, x1, y0, y1 = footprint
    margin, spacing = MAX_DIM / 2 + GRID_MARGIN, MAX_DIM + GRID_GAP
    cx, cy = (x0+x1)/2, (y0+y1)/2
    nx = max(0, int(np.floor((x1-x0-2*margin)/spacing + 1e-9)) + 1)
    ny = max(0, int(np.floor((y1-y0-2*margin)/spacing + 1e-9)) + 1)
    slots = [(float(cx+(i-(nx-1)/2)*spacing), float(cy+(j-(ny-1)/2)*spacing))
             for i in range(nx) for j in range(ny)]
    slots = [(x, y) for x, y in slots if footprint.holds(x, y, MAX_DIM/2, MAX_DIM/2)]
    return sorted(slots, key=lambda xy: ((xy[0]-cx)**2+(xy[1]-cy)**2, xy))


def support_status(footprint, centre, bottom, left_support=False):
    """A body rolling off and then moving below the table is not support penetration. A finite pose whose
    collider bottom could not be measured (NaN) is judged by its centre alone and never called off the
    support for that; :func:`run_wave` marks such a row ``unmeasured`` and its verdict inconclusive."""
    posed = bool(np.isfinite(centre).all())
    measured = posed and bool(np.isfinite(bottom))
    over = bool(posed and footprint.holds(centre[0], centre[1]))
    return dict(off_desk=bool(not over or (measured and bottom < -OFF_DESK_DROP)),
                sunk=bool(measured and over and bottom < -SUNK_TOL and not left_support),
                left_support=bool(left_support or not over))


def primitive_points(kind, size=2.0, radius=1.0, height=2.0, axis="Z"):
    """Surface points of a USD gprim collider in its own frame (UsdGeom Cube / Sphere / Cylinder / Cone /
    Capsule with their schema defaults), dense enough that the lowest one is within 2 % of the radius of
    the true lowest point at any orientation. None for a type without an analytic surface here."""
    ring = np.linspace(0.0, 2 * np.pi, _RING, endpoint=False)
    circle = np.stack([np.cos(ring), np.sin(ring)], axis=1) * radius

    def along(z, r=1.0):
        return np.column_stack([circle * r, np.full(len(circle), z)])

    def cap(z, sign):
        rows = [along(z + sign * radius * np.sin(a), np.cos(a)) for a in np.linspace(0, np.pi / 2, 9)[1:-1]]
        return np.concatenate(rows + [[[0.0, 0.0, z + sign * radius]]])

    if kind == "Cube":
        h = size / 2
        return np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], float)
    if kind == "Sphere":
        points = np.concatenate([along(0.0), cap(0.0, 1.0), cap(0.0, -1.0)])
    elif kind == "Cylinder":
        points = np.concatenate([along(-height / 2), along(height / 2)])
    elif kind == "Cone":
        points = np.concatenate([along(-height / 2), [[0.0, 0.0, height / 2]]])
    elif kind == "Capsule":
        points = np.concatenate([along(-height / 2), along(height / 2), cap(height / 2, 1.0), cap(-height / 2, -1.0)])
    else:
        return None
    order = {"X": [2, 0, 1], "Y": [1, 2, 0], "Z": [0, 1, 2]}[str(axis)]
    return points[:, order]


def motion_sample(pose, velocity, initial_z):
    """Measure energy-producing impacts near spawn, excluding a normal fall off the support."""
    finite = bool(np.isfinite(pose).all() and np.isfinite(velocity).all()
                  and np.linalg.norm(pose[3:7]) > 1e-6)
    at_level = finite and pose[2] >= initial_z - NEAR_SPAWN_M
    return dict(peak_level_mps=float(np.linalg.norm(velocity)) if at_level else 0.0,
                rise_m=max(0.0, float(pose[2]-initial_z)) if finite else 0.0,
                invalid=not finite)


def make_plan(packages, args, catalog):
    from realm.environments.object_specs import spec_from_entry
    from realm.environments.planner import build_plan

    plan = build_plan(args.base_task, "Default", 1, np.random.default_rng(args.seed), catalog=catalog,
                      robot="DROID", seed=args.seed, run_ids=[args.seed])
    spec = plan.env_specs[0]
    surface = next(o for o in spec.objects if o.role == "surface")
    top = float(surface.position[2] + surface.extent[2] / 2)
    objects = []
    for o in spec.objects:
        if o.role in ("surface", "immutable"):
            objects.append(o)
        elif o.role in CORNERS:
            x, y = CORNERS[o.role]
            objects.append(dataclasses.replace(o, position=[x, y, top + o.extent[2] / 2 + CORNER_LIFT]))
    footprint = support_footprint(spec, surface)
    slots = probe_grid(footprint)
    if len(packages) > len(slots):
        raise ValueError(f"support fits {len(slots)} probes; requested {len(packages)}")
    for k, package in enumerate(packages):
        x, y = slots[k]
        if package.startswith(REGISTRY):
            probe = _registry_spec(f"t{k:02d}", package[len(REGISTRY):], [x, y, 0.0])
        else:
            entry = catalog.get(package)
            probe = spec_from_entry(f"t{k:02d}", "distractor", entry, [x, y, 0.0], [0.0, 0.0, 0.0, 1.0],
                                    maximum_dim=MAX_DIM)
        z = top + probe.extent[2] / 2 + args.drop
        objects.append(dataclasses.replace(probe, position=[x, y, z]))
    spec = dataclasses.replace(spec, objects=objects)
    return dataclasses.replace(plan, env_specs=[spec]), top, footprint


def _registry_spec(name, key, position):
    """An object-list row as a DROID ``usd`` object at its native size shrunk to ``MAX_DIM`` (the pool rule), as
    the REALM10 twins spawn object-list rows."""
    from realm.environments.object_specs import fit_extent
    from realm.environments.spec import ObjectSpec

    r = registry_entries()[key]
    native = [float(v) for v in r["native_extent"]]
    box, _ = fit_extent(native, MAX_DIM)
    return ObjectSpec(name=name, role="distractor", kind="usd", usd_path=_registry_usd(key), position=list(position),
                      bounding_box=list(box), native_extent=native)


def _contacts():
    try:

        c = newton_access.contacts()
        return int(c.rigid_contact_count.numpy()[0]) if c is not None else None
    except Exception:  # noqa: BLE001 - PhysX: no Newton contact buffer
        return None


class ProbeCapacityError(RuntimeError):
    """The engine dropped contacts/constraints; this run cannot qualify its assets."""


def check_newton_capacity():

    data = newton_access.solver().mjw_data
    overflow = data.overflow.numpy()
    contacts = _contacts()
    if np.any(overflow) or (contacts is not None and contacts > data.naconmax):
        raise ProbeCapacityError(
            f"engine buffers exhausted: flags={overflow.tolist()}, contacts={contacts}, "
            f"contact_capacity={data.naconmax}, constraint_capacity={data.njmax}"
        )


def _print_newton_shapes(names):
    "Newton: each probe body's shape types / counts, mass and inertia as the solver got them."
    try:

        model = newton_access.model()
        labels = list(getattr(model, "body_label", None) or getattr(model, "body_key", []))
        shape_body, shape_type = model.shape_body.numpy(), model.shape_type.numpy()
        mass, inertia, com = model.body_mass.numpy(), model.body_inertia.numpy(), model.body_com.numpy()
        for b, label in enumerate(labels):
            key = next((n for n in names if f"/{n}/" in str(label) or str(label).endswith(f"/{n}")), None)
            if key is None:
                continue
            types = sorted(int(t) for t in shape_type[shape_body == b])
            print(f"    SHAPES {names[key]} {label}: types {dict((t, types.count(t)) for t in set(types))} "
                  f"mass {mass[b]:.4f} com {np.round(com[b], 4).tolist()} I {np.round(np.diag(inertia[b]), 7).tolist()}",
                  flush=True)
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        print(f"    SHAPES unavailable: {exc}", flush=True)


def _body_hulls(env, names):
    """{name: hull vertices of the object's enabled colliders (meshes and gprim primitives) in its rigid
    body's frame}, read off the built stage; the state's AABB is a rotated catalogue box and reads up to
    centimetres low."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    stage = env.h.scene.stage
    xc = UsdGeom.XformCache()
    out = {}
    for n in names:
        root = stage.GetPrimAtPath(f"{env.h.scene.env_prim_paths[0]}/{env.h.env_objects[0][n].key}")
        prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies())) if root else []
        body = next((p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)), root)
        if not body:
            continue
        # The body frame as the solver has it: rotation and translation of the body prim; a scale on it or
        # above it (registry assets spawn scaled) is baked into the collider geometry, so it stays.
        mb = np.asarray(xc.GetLocalToWorldTransform(body))
        rot = mb[:3, :3] / np.linalg.norm(mb[:3, :3], axis=1, keepdims=True)
        pts = []
        for p in prims:
            if not p.HasAPI(UsdPhysics.CollisionAPI) or \
                    UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
                continue
            if p.IsA(UsdGeom.Mesh):
                v = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float).reshape(-1, 3)
            else:   # procedural registry assets collide with Cube / Cylinder gprims
                values = {k: p.GetAttribute(k).Get() for k in ("size", "radius", "height", "axis")
                          if p.GetAttribute(k) and p.GetAttribute(k).Get() is not None}
                v = primitive_points(str(p.GetTypeName()), **values)
            if v is not None and len(v):
                m = np.asarray(xc.GetLocalToWorldTransform(p))                 # row vectors: local -> world
                pts.append((v @ m[:3, :3] + m[3, :3] - mb[3, :3]) @ rot.T)
        if pts:
            pts = np.concatenate(pts)
            try:
                pts = pts[ConvexHull(pts).vertices]
            except Exception:  # noqa: BLE001 - flat point set: keep all
                pass
            out[n] = pts
    return out


def run_wave(packages, args, preset, catalog):
    import torch

    from realm.environments.env import droid_env
    from realm.rollout import CameraSetup

    plan, top, footprint = make_plan(packages, args, catalog)
    names = {f"t{k:02d}": p for k, p in enumerate(packages)}
    planned = {o.name: np.asarray(o.position, float) for o in plan.env_specs[0].objects}
    t0 = time.time()
    env = droid_env(plan, preset, CameraSetup(render=False, record=False), args.device)
    if os.environ.get("REALM_TRACE_SPEED"):          # name the body that blows a world up
        from tooling.placement import support_probe

        support_probe._trace_speed(env, plan, limit=float(os.environ["REALM_TRACE_SPEED"]))
    build_s = time.time() - t0
    contact_peak = {"hold": 0, "push": 0}
    hulls = _body_hulls(env, names)
    # No measurable collider: sinking and the drop height cannot be judged, so the test is invalid for it.
    rows = {n: dict(asset=p, **({} if n in hulls else {"unmeasured": True})) for n, p in names.items()}
    origin = env.h.env_origins.cpu().numpy()[0].astype(float)

    def poses():
        "{name: (body position in the env frame, quat xyzw, lowest collider point above the desk top)}"
        from scipy.spatial.transform import Rotation

        out = {}
        for n in names:
            h = env.h.env_objects[0][n]
            pose = h.asset.data.root_pose_w.torch[h.inst].detach().cpu().numpy().astype(float)
            pos, quat = pose[:3] - origin, pose[3:7]
            bottom = float("nan")
            if np.isfinite(pose).all() and np.linalg.norm(quat) > 0 and n in hulls:
                world = Rotation.from_quat(quat).apply(hulls[n]) + pos
                bottom = float(world[:, 2].min() - top)
                pos = (world.min(0) + world.max(0)) / 2
            out[n] = pos, quat, bottom
        return out

    def look(phase):
        for n, (c, quat, bottom) in poses().items():
            nan = not (np.isfinite(c).all() and np.isfinite(quat).all())
            status = support_status(footprint, c, bottom, rows[n].get("left_support", False))
            rows[n]["left_support"] = status.pop("left_support")
            rows[n][phase] = dict(
                nan=bool(nan), **status,
                bottom=round(bottom, 4) if not nan else None,
                moved=round(float(np.linalg.norm(c[:2] - planned[n][:2])), 4) if not nan else None,
                centre=c.round(4).tolist(), quat=quat.round(4).tolist())

    def steps(n, action, phase):
        times, prev = [], {k: v[0] for k, v in poses().items()}
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            env.step(action)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            count = _contacts()
            if count is not None:
                contact_peak[phase] = max(contact_peak[phase], count)
            current = poses()
            for key, (centre, _, bottom) in current.items():
                status = support_status(footprint, centre, bottom, rows[key].get("left_support", False))
                rows[key]["left_support"] = status["left_support"]
            if phase == "push":
                for k, (c, _, bottom) in current.items():
                    r = rows[k].setdefault("push_peak", dict(height=0.0, speed=0.0))
                    if np.isfinite(c).all():
                        if not math.isnan(bottom):
                            r["height"] = max(r["height"], round(bottom, 4))
                        r["speed"] = max(r["speed"], round(float(np.linalg.norm(c - prev[k]) / env.dt), 3))
                        prev[k] = c
        return 1000 * float(np.median(times))

    motion_phase = "warmup"     # read by monitored_step through the closure

    def monitor_motion():
        original_step = env.h.sim.step
        bindings = [(name, env.h.env_objects[0][name]) for name in names]
        initial = {}

        def monitored_step(*a, **k):
            result = original_step(*a, **k)
            torch.cuda.synchronize()   # observe the completed step across Warp/Torch streams
            packed = torch.stack([torch.cat((obj.asset.data.root_pose_w.torch[obj.inst],
                                            obj.asset.data.root_lin_vel_w.torch[obj.inst]))
                                  for _, obj in bindings]).detach().cpu().numpy()
            for (name, _), sample in zip(bindings, packed):
                initial.setdefault(name, float(sample[2]))
                current = motion_sample(sample[:7], sample[7:], initial[name])
                record = rows[name].setdefault("motion_peak", dict(peak_level_mps=0.0, rise_m=0.0, invalid=False,
                                                                   peak_phase=None, rise_phase=None))
                if current["peak_level_mps"] > record["peak_level_mps"]:
                    record["peak_phase"] = motion_phase
                if current["rise_m"] > record["rise_m"]:
                    record["rise_phase"] = motion_phase
                record["peak_level_mps"] = max(record["peak_level_mps"], current["peak_level_mps"])
                record["rise_m"] = max(record["rise_m"], current["rise_m"])
                record["invalid"] |= current["invalid"]
            return result

        env.h.sim.step = monitored_step

    if args.debug_shapes:
        _print_newton_shapes(names)
    unmonitored_step = env.h.sim.step
    if preset.physics_family == 'newton':
        def guarded_step(*a, **k):
            result = unmonitored_step(*a, **k)
            check_newton_capacity()
            return result

        env.h.sim.step = guarded_step
    try:
        env.reset()
        # Place every probe body ourselves, upright, its lowest collider point DROP above the desk: the
        # probe uses the collider's actual lowest point, independently of visual AABB padding. This is
        # the same measured drop rule for every asset; no source geometry or mass is edited.
        for n in names:
            h = env.h.env_objects[0][n]
            if n not in hulls:
                continue
            pts = hulls[n]
            centre = (pts.min(0) + pts.max(0)) / 2
            pose = h.asset.data.root_pose_w.torch.clone()
            pose[h.inst, :3] = torch.tensor([planned[n][0] - centre[0], planned[n][1] - centre[1],
                                             top + args.drop - pts[:, 2].min()], device=env.h.device) \
                + torch.tensor(origin, dtype=pose.dtype, device=env.h.device)
            pose[h.inst, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.h.device)
            h.asset.write_root_pose_to_sim_index(root_pose=pose)
            h.asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(pose[:, :6]))
        monitor_motion()
        obs = env.warmup()
        look("settle")
        action = np.concatenate([obs.joint_pos, np.ones((1, 1))], axis=1)
        motion_phase = "hold"
        hold_ms = steps(args.hold, action, "hold")
        look("hold")
        motion_phase = "push"
        lanes = sorted({planned[n][1] for n in names})
        for n in names:
            h = env.h.env_objects[0][n]
            vel = torch.zeros((h.asset.num_instances, 6), device=env.h.device)
            column = lanes.index(planned[n][1])
            vel[h.inst, 1] = PUSH_SPEED if column % 2 == 0 else -PUSH_SPEED
            h.asset.write_root_velocity_to_sim_index(root_velocity=vel)
        push_ms = steps(args.push, action, "push")
        look("push")
    finally:
        env.h.sim.step = unmonitored_step
        env.close()
    out = []
    for n, r in rows.items():
        s, h, p = r.get("settle", {}), r.get("hold", {}), r.get("push", {})
        drift = None
        if s.get("centre") and h.get("centre") and not (s["nan"] or h["nan"]):
            drift = round(float(np.linalg.norm(np.subtract(h["centre"], s["centre"]))), 5)
        pk = r.get("push_peak", {})
        motion = r.get("motion_peak", {})
        flung = bool((pk and (pk["height"] > FLUNG_HEIGHT or pk["speed"] > FLUNG_SPEED))
                     or motion.get("peak_level_mps", 0) > FLUNG_SPEED or motion.get("rise_m", 0) > FLUNG_HEIGHT)
        out.append(dict(
            name=n, asset=r["asset"], settle=s, hold=h, push=p, hold_drift=drift, push_peak=pk, motion_peak=motion,
            flung=flung, unmeasured=bool(r.get("unmeasured")),
            bad=bool(any(phase.get("nan") or phase.get("sunk") for phase in (s, h, p))
                     or flung or motion.get("invalid"))))
    wave = dict(build_s=round(build_s, 1), hold_ms=round(hold_ms, 2), push_ms=round(push_ms, 2),
                contacts_hold=contact_peak["hold"], contacts_push=contact_peak["push"])
    return out, wave


def run_all(packages, args, preset, catalog, per_wave):
    "(rows, waves) of ``packages`` in waves of ``per_wave``; a crashed wave marks its assets ``crash``."
    _, _, footprint = make_plan([], args, catalog)
    capacity = len(probe_grid(footprint))
    if not capacity:
        raise ValueError("base task support cannot fit a probe")
    per_wave = min(per_wave, capacity)
    rows, waves = [], []
    for w in range(0, len(packages), per_wave):
        chunk = packages[w:w + per_wave]
        try:
            out, wave = run_wave(chunk, args, preset, catalog)
        except Exception as exc:  # the verdict must be printed; Isaac may exit 0 regardless
            traceback.print_exc()
            wave = dict(crash=f"{type(exc).__name__}: {exc}"[:400])
            out = [dict(name=f"t{k:02d}", asset=p, crash=True, bad=True,
                        capacity_error=isinstance(exc, ProbeCapacityError)) for k, p in enumerate(chunk)]
        wave.update(wave=len(waves), assets=len(chunk), bad=sum(r["bad"] for r in out),
                    flung=sum(bool(r.get("flung")) for r in out))
        for r in out:
            r["wave"] = wave["wave"]
            if r["bad"]:
                print(f"    BAD {r['asset']}: flung={r.get('flung')} peak={r.get('push_peak')} "
                      f"settle={ {k: r.get('settle', {}).get(k) for k in ('nan', 'sunk', 'bottom')} } "
                      f"push={ {k: r.get('push', {}).get(k) for k in ('nan', 'sunk', 'off_desk', 'bottom')} }", flush=True)
        print("SETTLE " + json.dumps(wave), flush=True)
        rows += out
        waves.append(wave)
    return rows, waves


def asset_hash(package, catalog):
    "Geometry hash of a gate candidate (its USD's collider meshes and REALM's collider rules)."
    from realm.sim.colliders import asset_geometry_hash

    if package.startswith(REGISTRY):
        return asset_geometry_hash(_registry_usd(package[len(REGISTRY):]))
    return asset_geometry_hash(catalog.resolve_usd(package))


def gate_cached(path, preset, package, digest, probe_id=None) -> bool:
    "True when ``path`` already holds a verdict for ``package`` on this engine with this geometry hash."
    from realm.assets.collider_gate import load_gate
    from realm.version import realm_version

    entry = load_gate(path).get(preset.physics_family, {}).get(package)
    return (bool(entry) and entry.get("verdict") in ("pass", "fail") and entry.get("geometry") == digest
            and entry.get("protocol") == GATE_PROTOCOL and entry.get("physics_version") == realm_version()
            and entry.get("probe_id") == probe_id)


def failure_causes(row, isolated):
    "Every cause recorded against one probe row."
    causes = []
    if row.get("coupled_wave_crash"):
        causes.append("coupled_wave_crash")
    if row.get("unmeasured"):
        causes.append("unmeasured_collider")
    if row.get("capacity_error"):
        causes.append("engine_capacity")
    elif row.get("crash"):
        causes.append("nan" if isolated and row.get("isolated") else "nan_wave")
    for phase in ("settle", "hold", "push"):
        p = row.get(phase) or {}
        if p.get("nan"):
            causes.append(f"{phase}_nan")
        if p.get("sunk"):
            causes.append(f"{phase}_sunk")
    if row.get("flung"):
        causes.append("flung")
    if row.get("motion_peak", {}).get("invalid"):
        causes.append("invalid_physics_state")
    return set(causes)


def write_verdicts(path, preset, rows, hashes, isolated, probe_id=None):
    """Merge per-asset verdicts into the gate file: ``fail`` with its causes when the asset went NaN
    (alone, with ``--isolate``), was flung, or ended more than 5 mm below the desk top by its collider.
    A run that could not measure the asset (engine capacity, no collider) is ``inconclusive``."""
    from realm.assets.collider_gate import write_gate_entries
    from realm.version import realm_version

    entries = {}
    for r in rows:
        causes = failure_causes(r, isolated)
        invalid = {"engine_capacity", "unmeasured_collider"} & causes
        failed = causes - invalid
        if r.get("capacity_error") or (invalid and not failed):
            verdict = "inconclusive"
        else:
            verdict = "fail" if failed else "pass"
        entries[r["asset"]] = dict(verdict=verdict, causes=sorted(causes), geometry=hashes.get(r["asset"]),
                                   protocol=GATE_PROTOCOL, physics_version=realm_version(), probe_id=probe_id)
    write_gate_entries(path, preset.physics_family, entries)


def probe_identity(args, preset):
    """Keep test conditions in evidence: an easier or differently tuned run is not the same gate."""
    import hashlib

    from realm.version import realm_version

    settings = dict(protocol=GATE_PROTOCOL, physics_version=realm_version(),
                    physics=preset.physics, dt=preset.physics_dt, decimation=preset.decimation,
                    base_task=args.base_task, seed=args.seed, drop=args.drop,
                    hold=args.hold, push=args.push, push_speed=PUSH_SPEED, per_wave=args.per_wave,
                    overrides={key: os.environ.get(key) for key in PROBE_OVERRIDES})
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return digest, settings


def summarize(preset, rows, waves):
    "The SETTLE_TOTAL record of a run."
    ok = [r for r in rows if not r.get("crash")]
    drifts = [r["hold_drift"] for r in ok if r.get("hold_drift") is not None] or [0]
    return dict(
        preset=preset.name, assets=len(rows), waves=len(waves), crashed_waves=sum("crash" in w for w in waves),
        bad=sum(r["bad"] for r in rows), inconclusive=sum(bool(r.get("capacity_error") or r.get("unmeasured")) for r in rows),
        flung=sum(bool(r.get("flung")) for r in ok),
        nan=sum(bool(r["push"].get("nan")) for r in ok if r.get("push")),
        sunk=sum(bool(r["push"].get("sunk")) for r in ok if r.get("push")),
        settle_sunk=sum(bool(r["settle"].get("sunk")) for r in ok if r.get("settle")),
        off_desk_after_push=sum(bool(r["push"].get("off_desk")) for r in ok if r.get("push")),
        hold_drift_mm_p95=round(1000 * float(np.percentile(drifts, 95)), 2),
        hold_drift_mm_max=round(1000 * max(drifts), 2),
        hold_ms_median=round(float(np.median([w["hold_ms"] for w in waves if "hold_ms" in w] or [0])), 2),
        push_ms_median=round(float(np.median([w["push_ms"] for w in waves if "push_ms" in w] or [0])), 2),
        contacts_hold_max=max([w.get("contacts_hold", 0) for w in waves] or [0]),
        contacts_push_max=max([w.get("contacts_push", 0) for w in waves] or [0]))


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_preset_args(parser)
    from realm.config.shared import DEFAULT_SEED

    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--packages", default="all", help="all | comma list | file of package ids")
    parser.add_argument("--per_wave", type=int, default=MAX_PER_WAVE)
    parser.add_argument("--drop", type=float, default=DROP, help="drop height of the lowest collider point (m)")
    parser.add_argument("--hold", type=int, default=30, help="control steps (15 Hz)")
    parser.add_argument("--push", type=int, default=45, help="control steps (15 Hz)")
    parser.add_argument("--debug_shapes", action="store_true", help="Newton: print each probe body's shapes")
    parser.add_argument("--base_task", default=twin_config("put_green_block_into_bowl"),
                        help="its current measured support footprint carries the contained probe grid")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--registry", action="store_true", help="with --packages all: the bimanual registry too")
    parser.add_argument("--isolate", action="store_true", help="rerun the assets of a NaN wave one per wave")
    parser.add_argument("--verdicts", type=Path, help="collider gate file to update (skips assets already gated)")
    add_realm_launcher_args(parser)
    args = parser.parse_args()
    args.per_wave = min(args.per_wave, MAX_PER_WAVE)

    preset = resolve_preset_from_args(args)
    with launch(preset, args, cameras=False):
        from realm.assets.catalog import Catalog

        catalog = Catalog.load()
        probe_id, settings = probe_identity(args, preset)
        packages = _packages(args.packages, catalog, with_registry=args.registry)
        hashes = {}
        if args.verdicts:
            hashes = {p: asset_hash(p, catalog) for p in packages}
            # Removing a cached member would change its neighbours and the coupled test itself.
            if args.per_wave == 1:
                packages = [p for p in packages if not gate_cached(args.verdicts, preset, p, hashes[p], probe_id)]
        print(f"[settle] {len(packages)} assets, {args.per_wave} per wave, preset {preset.name}", flush=True)
        rows, waves = run_all(packages, args, preset, catalog, args.per_wave)
        if args.isolate:
            crashed = [r["asset"] for r in rows if r.get("crash") and not r.get("capacity_error")]
            if crashed:
                print(f"[settle] {len(crashed)} assets of crashed waves, one per wave", flush=True)
                again, more = run_all(crashed, args, preset, catalog, 1)
                rows = [r for r in rows if not r.get("crash") or r.get("capacity_error")] + [
                    dict(r, isolated=True, coupled_wave_crash=True, bad=True) for r in again]
                waves += more
        total = summarize(preset, rows, waves)
        print("SETTLE_TOTAL " + json.dumps(total), flush=True)
        if args.out:
            write_json(args.out, dict(probe_id=probe_id, settings=settings, total=total, waves=waves, rows=rows),
                       indent=1)
        if args.verdicts:
            write_verdicts(args.verdicts, preset, rows, hashes, isolated=args.isolate, probe_id=probe_id)


if __name__ == "__main__":
    main()
