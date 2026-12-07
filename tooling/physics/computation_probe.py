"""P8.3 computation probes (GPU, measurement only): slide, drop and rest on a DROID twin cell, with the cell's own
materials, at the shipped physics step or a finer one (``--dt_div``), at any number of envs.

    ./scripts/run_apptainer.sh python -u tooling/physics/computation_probe.py --task put_green_block_into_bowl \
        --sim_preset physx --num_envs 16 --dt_div 1 --probes slide,drop:0.05,drop:0.2,drop:0.5,rest --out /logs/p8c
    uv run python -m tooling.physics.probe_summary computation <out>      # host: the tables

Every probe starts from a fresh reset + warm-up (the robot holds its start pose, gripper open). Positions and
velocities are read from the engine after every physics step (PhysX: the object's rigid-body tensor view;
Newton: ``state_0.body_q / body_qd``). Nothing in REALM is changed; the probe writes object root states only.

slide:        the probed object gets ``--slide_speed`` horizontally (perpendicular to the robot-object direction, in
              the table plane); result: distance travelled until it stops (speed < 2 mm/s for 0.1 s), its drop in z,
              tilt. The summary sets it against the closed form v^2 / (2 mu g).
drop:h:       the object is raised by h (m) with zero velocity; result: the rebound height above its rest height
              after the first impact, and the largest mechanical energy per kg (translational) after the impact
              against before release.
dropobj:o:h:  as drop, for object ``o``.
drop_on:h:    as drop, but over the next cube (stack_cubes: onto it).
rest:         ``--rest_s`` of holding; per object: drift, tilt, peak translational kinetic energy; robot joint drift.
stack:        stack_cubes only: the main cube and two other cubes stacked on the main's xy, then ``--rest_s`` of
              holding. Newton applies a written pose at the next step: a drift read before that step is the
              teleport, not motion.
tilt:deg:     an incline without moving the table: the probed object carries, for ``--tilt_s``, the extra force a
              support tilted by ``deg`` would give it, ``m g (sin(deg) d + (1 - cos(deg)) z)`` at its centre of mass
              (``d``: horizontal, perpendicular to the robot-object direction), through Isaac Lab's permanent wrench
              composer (written every physics substep by ``scene.write_data_to_sim``); result: displacement along d,
              tilt, whether it slid. Coulomb: it stays below atan(mu_static) and slides above.
tiltramp:deg: the same with the angle ramped from 0 to ``deg`` over ``--tilt_s`` (updated every control step); result:
              the onset angle (displacement along d first above :data:`TILT_ONSET_M`) and its tangent, the static
              friction the engine delivers, against the pair's declared value.

Toggles of one case (A48 item 3, run sheet row 2): each changes one thing, and the output name says which
(:func:`variant_tag`), so toggles of one cell never overwrite each other.

--as_box:         the probed object spawns as a primitive box of its plan extent, with its plan mass
                  (``realm.environments.masses.plan_mass``, else ``--box_mass``) and the friction ``--box_mu`` (the
                  probed object's delivered value: ``probed_shapes`` of a run without ``--as_box``). Separates
                  geometry from material.
--one_hull:       Newton: the probed object's colliders take the hull rung of the collider ladder (its own spawn
                  only; every other object keeps the ladder), so it is one convex piece instead of its CoACD pieces.
                  ``probed_shapes.count`` in the record confirms it.
--pad_friction:   Newton: ``on`` (default) / ``off``, the finger pads' condim-6 module (``REALM_NEWTON_PAD_FRICTION``).
--mj_override k=v (repeatable), Newton: ``condim``, ``torsional``, ``rolling``, ``mu`` are written on the probed object's
                  shapes (``--mj_scope scene``: on every shape not on the robot, the support included: MuJoCo
                  combines a pair by max) before the solver is built; ``substeps`` sets ``REALM_NEWTON_SUBSTEPS``;
                  any other key (``impratio``, ``cone``, ...) is an ``MJWarpSolverCfg`` field and joins
                  ``REALM_MJWARP_OVERRIDES``.
--physx_override k=v (repeatable), PhysX: ``contact_offset`` / ``rest_offset`` (m) and ``mu`` are written on the probed
                  object's shapes after the build (physx.tensors set_contact_offsets / set_rest_offsets /
                  set_material_properties); ``torsional_patch_radius`` / ``min_torsional_patch_radius`` (m) are
                  authored on its colliders at spawn (PhysxCollisionAPI); any other key is a
                  ``PhysxCfg`` scene field (``friction_correlation_distance``, ``min_velocity_iteration_count``,
                  ``solver_type``, ``enable_external_forces_every_iteration``, ...) written into REALM's DROID PhysX
                  settings before launch. Every PhysX record also carries the probed object's delivered offsets and
                  the authored PhysX attributes of the probed object and the support (``physx_usd``).
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from realm.sim import newton_access

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from tooling.common import add_preset_args, twin_config  # noqa: E402

G = 9.81
#: A tilted object has started to slide once it has moved this far along the slope (m).
TILT_ONSET_M = 2e-3
#: ``--mj_override`` keys written on the Newton model's shapes; ``substeps`` is an engine knob; the rest are
#: ``MJWarpSolverCfg`` fields.
MODEL_KEYS = ("condim", "torsional", "rolling", "mu")
#: ``--physx_override`` keys written on the probed object's shapes at run time; the rest are ``PhysxCfg`` fields.
PHYSX_SHAPE_KEYS = ("contact_offset", "rest_offset")
#: ``--physx_override`` keys authored on the probed object's colliders at spawn (before the sim plays; m).
PHYSX_SPAWN_KEYS = ("torsional_patch_radius", "min_torsional_patch_radius")
#: ``--physx_override mu=``: the probed object's static and dynamic friction (tensor API, as ``--as_box --box_mu``).
PHYSX_MU_KEY = "mu"
#: USD attribute prefixes ``physx_usd`` reports (authored values only).
PHYSX_USD_PREFIXES = ("physxCollision:", "physxRigidBody:", "physics:approximation", "physxSDFMeshCollision:",
                      "physxConvexHullCollision:", "physxConvexDecompositionCollision:", "physxMaterial:",
                      "physics:staticFriction", "physics:dynamicFriction")
SUBSTEPS_ENV, OVERRIDES_ENV, PAD_ENV = "REALM_NEWTON_SUBSTEPS", "REALM_MJWARP_OVERRIDES", "REALM_NEWTON_PAD_FRICTION"
DEPTH_ENV = "REALM_NEWTON_PRECISE_MIN_DEPTH_M"
#: The hull / decomposition switch ``--one_hull`` gives the probed object's spawn (m): every collider fits a hull.
ONE_HULL_DEPTH_M = 1000.0
BOX_RGBA = [0.6, 0.6, 0.6, 1.0]
#: A slide has stopped when the horizontal speed stays below this (m/s) for :data:`STOP_HOLD_S`.
STOP_SPEED, STOP_HOLD_S = 2e-3, 0.1
#: The first impact of a drop: vertical speed below -IMPACT_VZ, then up by at least IMPACT_VZ in one step (m/s).
IMPACT_VZ = 0.05


def _np(x):
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


# ----------------------------------------------------------------------------------------------------------------
# the measurements (numpy, host-testable)
# ----------------------------------------------------------------------------------------------------------------
def z_axis_angle_deg(q0, q1) -> float:
    "Angle between the two orientations' z axes (xyzw quaternions, the order both engines report here)."
    def zaxis(q):
        x, y, z, w = q
        return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    a, b = zaxis(q0), zaxis(q1)
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def slide_result(pos, vel, quat, p0, q0, dt) -> list:
    """Per env, from (T, N, 3) positions and velocities and (T, N, 4) quaternions after each step since the push:
    distance to the stop (first step from which the horizontal speed stays under :data:`STOP_SPEED` for
    :data:`STOP_HOLD_S`, else the last step), the final distance, dz and tilt."""
    speed = np.linalg.norm(vel[:, :, :2], axis=2)
    hold = max(1, int(STOP_HOLD_S / dt))
    out = []
    for i in range(pos.shape[1]):
        still = speed[:, i] < STOP_SPEED
        k = next((t for t in range(len(still)) if still[t:t + hold].all()), None)
        end = k if k is not None else len(still) - 1
        out.append(dict(env=i, distance_m=float(np.linalg.norm(pos[end, i, :2] - p0[i, :2])),
                        stop_time_s=None if k is None else k * dt,
                        final_distance_m=float(np.linalg.norm(pos[-1, i, :2] - p0[i, :2])),
                        dz_m=float(pos[-1, i, 2] - p0[i, 2]), min_dz_m=float((pos[:, i, 2] - p0[i, 2]).min()),
                        tilt_deg=z_axis_angle_deg(q0[i], quat[-1, i]), first_speed=float(speed[0, i])))
    return out


def drop_result(pos, vel, h, target, start, masses) -> list:
    """Per env, from (T, N, 3) positions and velocities after release from ``start`` (``h`` above ``target``): rest
    height (median of the last tenth), rebound above it after the first impact, the energy per kg before release
    and its largest value after the impact (relative to the rest height)."""
    out = []
    for i in range(pos.shape[1]):
        z, vz = pos[:, i, 2], vel[:, i, 2]
        z_end = float(np.median(z[-max(5, len(z) // 10):]))
        energy = G * (z - z_end) + 0.5 * np.sum(vel[:, i] ** 2, axis=1)
        hit = next((t for t in range(1, len(vz)) if vz[t - 1] < -IMPACT_VZ and vz[t] >= vz[t - 1] + IMPACT_VZ), None)
        after = slice(hit + 1, None) if hit is not None else slice(len(z), None)
        landed = hit is not None and len(z[after])
        rebound = float(max(z[after].max() - z_end, 0.0)) if landed else None
        m = masses[i] if hasattr(masses, "__len__") else masses
        out.append(dict(env=i, height_m=h, mass_kg=float(m), rest_z_end_m=z_end,
                        settled_offset_m=float(z_end - target[i, 2]), rebound_m=rebound,
                        rebound_ratio=None if rebound is None else rebound / h,
                        energy_before_J_per_kg=float(energy[0]),
                        energy_max_after_J_per_kg=float(energy[after].max()) if landed else None,
                        impact_step=hit, xy_after_m=float(np.linalg.norm(pos[-1, i, :2] - start[i, :2]))))
    return out


def rest_result(name, pos, vel, quat, first_pos, first_quat) -> list:
    "Per env: drift, drift over the last half, tilt, peak and late translational kinetic energy per kg."
    out = []
    for i in range(pos.shape[1]):
        ke = 0.5 * np.sum(vel[:, i] ** 2, axis=1)
        out.append(dict(object=name, env=i, drift_m=float(np.linalg.norm(pos[-1, i] - first_pos[i])),
                        drift_last_half_m=float(np.linalg.norm(pos[-1, i] - pos[len(pos) // 2, i])),
                        tilt_deg=z_axis_angle_deg(first_quat[i], quat[-1, i]),
                        peak_ke_J_per_kg=float(ke.max()), mean_ke_last_half_J_per_kg=float(ke[len(ke) // 2:].mean()),
                        dz_m=float(pos[-1, i, 2] - first_pos[i][2])))
    return out


def tilt_angles(probe: str, steps: int) -> np.ndarray:
    """Incline angle (deg) at each of ``steps`` control steps: ``tilt:<deg>`` holds it, ``tiltramp:<deg>`` ramps from
    0 to it (the last step reaches it)."""
    kind, deg = probe.split(":")
    deg = float(deg)
    if kind == "tilt":
        return np.full(steps, deg)
    if kind == "tiltramp":
        return deg * np.arange(1, steps + 1) / steps
    raise ValueError(f"not a tilt probe: {probe!r}")


#: ``--tilt_dir``: the downhill direction against the robot-object direction (radial, horizontal unit per env).
TILT_DIRECTIONS = ("tangent", "-tangent", "radial", "-radial")


def tilt_direction(radial, which: str = "tangent") -> np.ndarray:
    """(N, 2) downhill unit vectors: ``tangent`` is the radial turned +90 deg about z (the probe's default),
    ``radial`` points away from the robot; ``-`` reverses either."""
    radial = np.asarray(radial, float)
    base = radial if which.lstrip("-") == "radial" else np.stack([-radial[:, 1], radial[:, 0]], axis=1)
    return -base if which.startswith("-") else base


def tilt_force(mass, deg, direction) -> np.ndarray:
    """(N, 3) world force a support tilted by ``deg`` adds to a body of ``mass`` (N,) resting on a level one:
    ``m g sin`` along the horizontal unit ``direction`` (N, 2) and ``m g (1 - cos)`` up, so gravity plus it has the
    tilted gravity's along-slope and normal magnitudes in the table frame."""
    m = np.asarray(mass, float).reshape(-1, 1)
    a = np.radians(deg)
    out = np.zeros((m.shape[0], 3))
    out[:, :2] = m * G * np.sin(a) * np.asarray(direction, float)
    out[:, 2] = m[:, 0] * G * (1.0 - np.cos(a))
    return out


def tilt_result(pos, quat, angles, p0, q0, direction) -> list:
    """Per env, from (T, N, 3) positions and (T, N, 4) quaternions read once per control step at ``angles`` (T,)
    degrees: displacement along the slope direction (N, 2), the onset angle (first step past :data:`TILT_ONSET_M`;
    None: it held) with its tangent, the final tilt and the largest drop."""
    along = np.einsum("tnk,nk->tn", pos[:, :, :2] - p0[None, :, :2], np.asarray(direction, float))
    out = []
    for i in range(pos.shape[1]):
        k = next((t for t in range(len(angles)) if along[t, i] > TILT_ONSET_M), None)
        onset = None if k is None else float(angles[k])
        out.append(dict(env=i, max_deg=float(angles[-1]), along_m=float(along[-1, i]),
                        moved_m=float(np.linalg.norm(pos[-1, i] - p0[i])), slid=k is not None,
                        onset_deg=onset, tan_onset=None if onset is None else float(np.tan(np.radians(onset))),
                        tilt_deg=z_axis_angle_deg(q0[i], quat[-1, i]),
                        tilt_onset_deg=None if k is None else z_axis_angle_deg(q0[i], quat[k, i]),
                        min_dz_m=float((pos[:, i, 2] - p0[i, 2]).min())))
    return out


# ----------------------------------------------------------------------------------------------------------------
# the toggles (host-testable plumbing)
# ----------------------------------------------------------------------------------------------------------------
def parse_mj_overrides(items) -> dict:
    """``["condim=6", "impratio=10", "substeps=8"]`` -> ``{"model": {...}, "substeps": int | None, "solver": {...}}``:
    the shape rows written on the Newton model, the substep count, the ``MJWarpSolverCfg`` fields."""
    from realm.config.engine import parse_overrides

    model, solver, substeps = {}, {}, None
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"--mj_override wants key=value, got {item!r}")
        for key, value in parse_overrides(item).items():
            if key in MODEL_KEYS:
                if key == "condim" and value not in (1, 3, 4, 6):
                    raise ValueError(f"condim must be 1, 3, 4 or 6, got {value!r}")
                if key != "condim" and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0):
                    raise ValueError(f"{key} must be a number >= 0, got {value!r}")
                model[key] = value
            elif key == "substeps":
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"substeps must be an integer >= 1, got {value!r}")
                substeps = value
            else:
                solver[key] = value
    return dict(model=model, substeps=substeps, solver=solver)


def parse_physx_overrides(items) -> dict:
    """``["contact_offset=0.002", "min_velocity_iteration_count=4"]`` -> ``{"shape": {...}, "scene": {...}}``: the
    probed object's shape offsets (m, >= 0) and the ``PhysxCfg`` scene fields."""
    from realm.config.engine import parse_overrides

    shape, scene = {}, {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"--physx_override wants key=value, got {item!r}")
        for key, value in parse_overrides(item).items():
            if key in PHYSX_SHAPE_KEYS + PHYSX_SPAWN_KEYS + (PHYSX_MU_KEY,):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise ValueError(f"{key} must be a number >= 0 (m), got {value!r}")
                shape[key] = float(value)
            else:
                scene[key] = value
    if "contact_offset" in shape and "rest_offset" in shape and shape["rest_offset"] >= shape["contact_offset"]:
        raise ValueError("rest_offset must stay below contact_offset")
    return dict(shape=shape, scene=scene)


def _format_overrides(values: dict) -> str:
    return ",".join(f"{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in values.items())


def probe_environment(args, environ=None) -> dict:
    """The engine variables the toggles set before launch (``{name: value}``); a solver field already in
    ``REALM_MJWARP_OVERRIDES`` is kept unless the probe names it too."""
    from realm.config.engine import parse_overrides

    environ = os.environ if environ is None else environ
    mj = parse_mj_overrides(args.mj_override)
    out = {}
    if args.pad_friction is not None:
        out[PAD_ENV] = args.pad_friction
    if mj["substeps"] is not None:
        out[SUBSTEPS_ENV] = str(mj["substeps"])
    if mj["solver"]:
        merged = dict(parse_overrides(environ.get(OVERRIDES_ENV, "")))
        merged.update(mj["solver"])
        out[OVERRIDES_ENV] = _format_overrides(merged)
    return out


def variant_tag(args) -> str:
    """The output-name suffix of the toggles in effect ("" for none): one file per toggle of one cell."""
    parts = []
    if args.as_box:
        parts.append("box" + ("" if args.box_mu is None else f"mu{args.box_mu:g}"))
    if args.one_hull:
        parts.append("hull")
    if args.pad_friction is not None:
        parts.append(f"pad{args.pad_friction}")
    mj = parse_mj_overrides(args.mj_override)
    for key, value in list(mj["model"].items()) + ([("substeps", mj["substeps"])] if mj["substeps"] else []) \
            + list(mj["solver"].items()):
        parts.append(f"{key}{value}")
    if mj["model"] and args.mj_scope != "probed":
        parts.append(args.mj_scope)
    if args.tilt_dir != "tangent":
        parts.append("dir" + args.tilt_dir.replace("-", "neg"))
    px = parse_physx_overrides(args.physx_override)
    for key, value in list(px["shape"].items()) + list(px["scene"].items()):
        parts.append(f"px{key}{value}")
    return "".join("__" + p.replace("/", "_") for p in parts)


def check_toggles(args, physics_family: str) -> None:
    "Refuse what a toggle cannot do on this engine or without its inputs (before anything is launched)."
    newton_only = [name for name, on in (("--one_hull", args.one_hull), ("--pad_friction", args.pad_friction),
                                         ("--mj_override", args.mj_override)) if on]
    if newton_only and physics_family != "newton":
        raise SystemExit(f"{', '.join(newton_only)}: Newton only (the sim preset is {physics_family})")
    if args.physx_override and physics_family != "physx":
        raise SystemExit(f"--physx_override: PhysX only (the sim preset is {physics_family})")
    parse_physx_overrides(args.physx_override)
    if args.as_box and args.box_mu is None:
        raise SystemExit("--as_box needs --box_mu: the probed object's delivered friction (probed_shapes.mu of a "
                         "run without --as_box)")
    parse_mj_overrides(args.mj_override)


def box_object(obj: dict, mass: float, rgba=None) -> dict:
    """A plan object dict (``ObjectSpec`` fields) as a primitive box of its own extent and pose, of ``mass`` kg; name,
    role and B-HOBJ physics kept."""
    if obj.get("articulation"):
        raise ValueError(f"{obj['name']}: an articulated object cannot become a box")
    extent = obj.get("bounding_box") or obj.get("native_extent")
    if extent is None:
        raise ValueError(f"{obj['name']}: no extent to make a box of")
    out = dict(obj)
    out.update(kind="primitive", primitive=dict(shape="cube", rgba=list(rgba or BOX_RGBA)), asset=None, usd_path=None,
               bounding_box=[float(v) for v in extent], native_extent=None, native_origin_offset=None,
               mass_kg=float(mass))
    return out


def object_leaf_matcher(name: str):
    """A predicate on prim / body paths: the object ``name``'s entity prim (``<parent>/<leaf>[__v<k>]``, realm.sim.layout's
    keys; an env's or the cloner's source) or a prim below it; never a robot prim."""
    import re

    from realm.sim.layout import VARIANT_SEP, prim_leaf

    pattern = re.compile(rf"^/World/[^/]+(/[^/]+)?/{re.escape(prim_leaf(name))}({re.escape(VARIANT_SEP)}[^/]*)?(/|$)")
    return lambda path: "/Robot" not in str(path) and bool(pattern.search(str(path)))


def scope_shapes(body_labels, shape_body, scope: str, probed) -> list:
    """Shape indices a model override reaches: ``probed`` the shapes of bodies ``probed(label)`` accepts; ``scene``
    every shape not on the robot (static shapes included: the table is one)."""
    out = []
    for shape, body in enumerate(shape_body):
        label = "" if body < 0 else str(body_labels[body])
        if scope == "scene":
            if "/Robot" not in label:
                out.append(shape)
        elif body >= 0 and probed(label):
            out.append(shape)
    return out


def model_rows(rows: dict, shapes, values: dict) -> dict:
    """New copies of the per-shape arrays in ``rows`` (``condim``, ``torsional``, ``rolling``, ``mu``) with ``values``
    written on ``shapes``; arrays without a value are returned unchanged."""
    shapes = np.asarray(shapes, dtype=np.int64)
    out = {}
    for key, array in rows.items():
        array = np.array(array, copy=True)
        if key in values:
            array[shapes] = values[key]
        out[key] = array
    return out


# ----------------------------------------------------------------------------------------------------------------
# the engine side
# ----------------------------------------------------------------------------------------------------------------
class Reader:
    """Root position (N, 3), quaternion, linear and angular velocity of one object handle per env, per physics step."""

    def __init__(self, env, name):
        self.env, self.h = env, env.h
        self.newton = env.preset.physics_family == "newton"
        self.handles = [self.h.env_objects[i][name] for i in range(env.num_envs)]
        if self.newton:
            from isaaclab_newton.physics import NewtonManager

            self.manager = NewtonManager
            labels = [str(v) for v in newton_access.model().body_label]
            self.bodies = []
            for i, hd in enumerate(self.handles):
                root = f"/World/envs/env_{i}/{hd.asset.cfg.prim_path.rsplit('/', 1)[-1]}"
                ids = [b for b, lab in enumerate(labels) if lab == root or lab.startswith(root + "/")]
                self.bodies.append(ids[0])
            self.bodies = np.array(self.bodies)

    def read(self):
        if self.newton:
            q = newton_access.state_0().body_q.numpy()[self.bodies]
            qd = newton_access.state_0().body_qd.numpy()[self.bodies]
            # Newton body_qd: (linear, angular) in newton >= 1.0 (spatial vector, world frame)
            return q[:, :3].astype(float), q[:, 3:7].astype(float), qd[:, :3].astype(float), qd[:, 3:6].astype(float)
        out = []
        for hd in self.handles:
            view = hd.asset.root_view
            tf = _np(view.get_transforms()).reshape(view.count, 7)[hd.inst]
            vel = _np(view.get_velocities()).reshape(view.count, 6)[hd.inst]
            out.append((tf[:3], tf[3:7], vel[:3], vel[3:6]))
        return tuple(np.array([o[k] for o in out], float) for k in range(4))


def write_states(env, name, positions=None, velocities=None):
    """Set the root position (world) and/or root velocity (world) of object ``name`` in every env: whole-asset
    arrays (every instance) read from the asset's data and written back with only those rows changed."""
    import torch

    h = env.h
    groups = {}
    for i in range(env.num_envs):
        hd = h.env_objects[i][name]
        groups.setdefault(id(hd.asset), (hd.asset, []))[1].append((i, hd.inst))
    for asset, rows in groups.values():
        n = asset.num_instances
        if positions is not None:
            pose = _np(asset.data.root_pose_w).reshape(n, 7).copy()
            for i, inst in rows:
                pose[inst, :3] = positions[i]
            asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose, device=h.device, dtype=torch.float32))
        if velocities is not None or positions is not None:
            vel = _np(asset.data.root_vel_w).reshape(n, 6).copy()
            for i, inst in rows:
                vel[inst] = 0.0
                if velocities is not None:
                    vel[inst, :3] = velocities[i]
            asset.write_root_velocity_to_sim_index(root_velocity=torch.as_tensor(vel, device=h.device,
                                                                                 dtype=torch.float32))


class Recorder:
    "Wrap sim.step: after every physics step, read the probed objects."

    def __init__(self, env, readers):
        self.sim, self.readers, self.rows = env.h.sim, readers, []
        self.original = self.sim.step
        self.on = False

        def step(*a, **k):
            r = self.original(*a, **k)
            if self.on:
                self.rows.append({n: rd.read() for n, rd in self.readers.items()})
            return r

        self.sim.step = step

    def take(self):
        rows, self.rows = self.rows, []
        return rows


def install_model_overrides(probed, values: dict, scope: str, record: dict) -> None:
    """Newton: wrap ``SolverMuJoCo.__init__`` (outside the pad-friction wrap, so it runs first) to write ``values``
    (``condim`` / ``torsional`` / ``rolling`` / ``mu``) on the shapes :func:`scope_shapes` picks before the solver
    sizes its rows (newton_pad_friction's reason), and to record the probed object's shapes as the solver gets them.
    VERIFY-IN-CONTAINER: Newton combines a contact pair's condim and friction by max (MuJoCo's rule)."""
    from newton.solvers import SolverMuJoCo

    original = SolverMuJoCo.__init__

    # functools.wraps: Isaac Lab passes only the MJWarpSolverCfg fields named in this signature (newton_manager.py:1441);
    # a bare (model, *args, **kwargs) wrapper drops them all and the solver runs on MuJoCo-Warp's defaults (njmax
    # overflow, MuJoCo contacts: Newton pick_spoon NaN after reset).
    @functools.wraps(original)
    def init(self, model, *args, **kwargs):
        labels, shape_body = list(model.body_label), model.shape_body.numpy()
        attrs = getattr(model, "mujoco", None)
        arrays = dict(mu=model.shape_material_mu, torsional=model.shape_material_mu_torsional,
                      rolling=model.shape_material_mu_rolling)
        if attrs is not None and getattr(attrs, "condim", None) is not None:
            arrays["condim"] = attrs.condim
        if values:
            missing = sorted(set(values) - set(arrays))
            if missing:
                raise RuntimeError(f"the Newton model has no per-shape {missing}")
            shapes = scope_shapes(labels, shape_body, scope, probed)
            rows = model_rows({k: a.numpy() for k, a in arrays.items() if k in values}, shapes, values)
            for key, row in rows.items():
                arrays[key].assign(row)
            record["model_overrides"] = dict(values=values, scope=scope, shapes=len(shapes))
            print(f"P8C model overrides {values} on {len(shapes)} shapes ({scope})", flush=True)
        mine = scope_shapes(labels, shape_body, "probed", probed)
        bodies = sorted({int(shape_body[s]) for s in mine})
        record["probed_shapes"] = dict(count=len(mine), bodies=len(bodies),
                                       per_body=len(mine) / max(1, len(bodies)),
                                       **{k: sorted({float(v) for v in a.numpy()[mine]}) for k, a in arrays.items()})
        return original(self, model, *args, **kwargs)

    SolverMuJoCo.__init__ = init


def install_one_hull(probed, record: dict) -> None:
    """Newton: the probed object's spawns run the collider ladder with the hull / decomposition switch at
    :data:`ONE_HULL_DEPTH_M` (every collider fits a hull: one convex piece each); every other spawn keeps the ladder.
    ``finish_spawn`` looks ``apply_collider_rules`` up in realm.sim.spawn_normalize at each call."""
    import realm.sim.spawn_normalize as spawn_normalize

    original = spawn_normalize.apply_collider_rules
    record["one_hull_spawns"] = []

    def apply(prim, **kwargs):
        if not probed(prim.GetPath()):
            return original(prim, **kwargs)
        before = os.environ.get(DEPTH_ENV)
        os.environ[DEPTH_ENV] = str(ONE_HULL_DEPTH_M)
        try:
            line = original(prim, **kwargs)
        finally:
            if before is None:
                os.environ.pop(DEPTH_ENV, None)
            else:
                os.environ[DEPTH_ENV] = before
        record["one_hull_spawns"].append(f"{prim.GetPath()}: {line}")
        print(f"P8C one hull {prim.GetPath()}: {line}", flush=True)
        return line

    spawn_normalize.apply_collider_rules = apply


def install_physx_spawn_attributes(probed, values: dict, record: dict) -> None:
    """PhysX: author ``values`` (:data:`PHYSX_SPAWN_KEYS`, PhysxCollisionAPI) on every collider of the probed
    object's spawns after REALM's collider rules (the hook :func:`install_one_hull` uses)."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    import realm.sim.spawn_normalize as spawn_normalize

    original = spawn_normalize.apply_collider_rules
    record["physx_spawn_attributes"] = []

    def apply(prim, **kwargs):
        line = original(prim, **kwargs)
        if probed(prim.GetPath()):
            n = 0
            for part in Usd.PrimRange(prim):
                if not part.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                api = PhysxSchema.PhysxCollisionAPI.Apply(part)
                if "torsional_patch_radius" in values:
                    api.CreateTorsionalPatchRadiusAttr().Set(float(values["torsional_patch_radius"]))
                if "min_torsional_patch_radius" in values:
                    api.CreateMinTorsionalPatchRadiusAttr().Set(float(values["min_torsional_patch_radius"]))
                n += 1
            record["physx_spawn_attributes"].append(f"{prim.GetPath()}: {values} on {n} colliders")
            print(f"P8C physx spawn attributes {prim.GetPath()}: {values} on {n} colliders", flush=True)
        return line

    spawn_normalize.apply_collider_rules = apply


def _warp_rows(data, rows) -> tuple:
    """(float32 data, int32 row indices) as host warp arrays: the PhysX tensor API's warp frontend takes no torch
    tensors (omni.physics.tensors frontend_warp.as_contiguous_float32; Isaac Lab events.py wraps with wp.from_torch)."""
    import warp as wp

    return (wp.array(np.ascontiguousarray(data, dtype=np.float32), dtype=wp.float32, device="cpu"),
            wp.array(np.asarray(rows, dtype=np.int32), dtype=wp.int32, device="cpu"))


def physx_material(env, name, mu=None) -> list:
    """PhysX: the (static, dynamic, restitution) rows of object ``name``'s shapes in env 0, after writing ``mu`` on
    every env's shapes when given (restitution kept). VERIFY-IN-CONTAINER: physx.tensors RigidBodyView
    get_material_properties / set_material_properties, (count, max_shapes, 3) on the host."""
    h = env.h
    hd0 = h.env_objects[0][name]
    view = hd0.asset.root_view
    props = _np(view.get_material_properties()).reshape(view.count, -1, 3).copy()
    if mu is not None:
        rows = sorted({h.env_objects[i][name].inst for i in range(env.num_envs)})
        props[rows, :, 0] = mu
        props[rows, :, 1] = mu
        view.set_material_properties(*_warp_rows(props, rows))
        props = _np(view.get_material_properties()).reshape(view.count, -1, 3)
    return props[hd0.inst].tolist()


def physx_offsets(env, name, values=None) -> dict:
    """PhysX: object ``name``'s (contact, rest) offsets per shape in env 0 (m), after writing ``values``
    (``contact_offset`` / ``rest_offset``) on every env's shapes when given. Isaac Lab 3.0.0
    isaaclab_physx/envs/mdp/events.py:152-205 (root_view get / set_contact_offsets, get / set_rest_offsets)."""
    h = env.h
    hd0 = h.env_objects[0][name]
    view = hd0.asset.root_view
    rows = sorted({h.env_objects[i][name].inst for i in range(env.num_envs)})
    for key, getter, setter in (("contact_offset", view.get_contact_offsets, view.set_contact_offsets),
                                ("rest_offset", view.get_rest_offsets, view.set_rest_offsets)):
        if values and key in values:
            data = _np(getter()).reshape(view.count, -1).copy()
            data[rows] = float(values[key])
            setter(*_warp_rows(data, rows))
    contact = _np(view.get_contact_offsets()).reshape(view.count, -1)
    rest = _np(view.get_rest_offsets()).reshape(view.count, -1)
    return dict(contact=contact[hd0.inst].tolist(), rest=rest[hd0.inst].tolist())


def usd_physx_attributes(stage, root: str) -> dict:
    """``{attribute: sorted distinct authored values}`` of the PhysX / collider attributes (:data:`PHYSX_USD_PREFIXES`)
    on ``root`` and every prim below it, with the number of prims carrying a collision API."""
    from pxr import Usd, UsdPhysics

    prim = stage.GetPrimAtPath(root)
    if not prim or not prim.IsValid():
        return dict(error=f"no prim at {root}")
    out, colliders = {}, 0
    for part in Usd.PrimRange(prim):
        colliders += part.HasAPI(UsdPhysics.CollisionAPI)
        for attr in part.GetAttributes():
            name = attr.GetName()
            if name.startswith(PHYSX_USD_PREFIXES) and attr.HasAuthoredValue():
                value = attr.Get()
                value = round(value, 6) if isinstance(value, float) else str(value)
                out.setdefault(name, set()).add(value)
    return dict(colliders=colliders, **{k: sorted(v, key=str) for k, v in sorted(out.items())})


def set_object_force(env, name, forces=None):
    """Object ``name``'s permanent world force at its centre of mass, (N, 3) per env (None clears it): Isaac Lab
    3.0.0 utils/wrench_composer.py:294 set_forces_and_torques_index, applied by write_data_to_sim every substep
    (isaaclab_newton assets/rigid_object/rigid_object.py:137; isaaclab_physx rigid_object.py:144)."""
    import torch

    h = env.h
    groups = {}
    for i in range(env.num_envs):
        hd = h.env_objects[i][name]
        groups.setdefault(id(hd.asset), (hd.asset, []))[1].append((i, hd.inst))
    for asset, rows in groups.values():
        composer = asset.permanent_wrench_composer
        if forces is None:
            composer.reset()
            continue
        f = torch.as_tensor(np.array([forces[i] for i, _ in rows])[:, None, :], device=h.device, dtype=torch.float32)
        composer.set_forces_and_torques_index(forces=f, torques=torch.zeros_like(f), body_ids=[0],
                                              env_ids=torch.as_tensor([inst for _, inst in rows], device=h.device,
                                                                      dtype=torch.int32),
                                              is_global=True)


def hold(env, action, steps):
    for _ in range(steps):
        env.step(action)


def fresh(env):
    env.reset()
    obs = env.warmup()
    return np.concatenate([obs.joint_pos, np.ones((env.num_envs, 1))], axis=1)


def _track(rows, name, k):
    return np.array([r[name][k] for r in rows])


def probe_slide(env, rec, main, args):
    action = fresh(env)
    p0, q0, _, _ = rec.readers[main].read()
    base = _np(env.h.robot.data.root_pos_w)[:, :3]
    radial = p0[:, :2] - base[:, :2]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    v = np.zeros((env.num_envs, 3))
    v[:, :2] = args.slide_speed * np.stack([-radial[:, 1], radial[:, 0]], axis=1)
    write_states(env, main, velocities=v)
    rec.on = True
    hold(env, action, int(round(args.slide_s * args.control_hz)))
    rec.on = False
    rows = rec.take()
    return slide_result(_track(rows, main, 0), _track(rows, main, 2), _track(rows, main, 1), p0, q0, env.h.dt)


def probe_drop(env, rec, obj, h, masses, args, onto=None):
    action = fresh(env)
    p_rest, _, _, _ = rec.readers[obj].read()
    target = p_rest.copy()
    if onto is not None:
        po, _, _, _ = rec.readers[onto].read()
        target[:, :2] = po[:, :2]
        target[:, 2] = po[:, 2] + args.edge  # stacked rest height (cubes): centre one edge above
    start = target.copy()
    start[:, 2] += h
    write_states(env, obj, positions=start, velocities=np.zeros((env.num_envs, 3)))
    rec.on = True
    hold(env, action, int(round(args.drop_s * args.control_hz)))
    rec.on = False
    rows = rec.take()
    return drop_result(_track(rows, obj, 0), _track(rows, obj, 2), h, target, start, masses[obj])


def probe_rest(env, rec, names, args, stack=None):
    action = fresh(env)
    if stack:
        main, others = stack
        p, _, _, _ = rec.readers[main].read()
        for k, name in enumerate(others, start=1):
            q = p.copy()
            q[:, 2] = p[:, 2] + k * (args.edge + 0.001)
            write_states(env, name, positions=q, velocities=np.zeros((env.num_envs, 3)))
    rec.on = True
    first = {n: rd.read() for n, rd in rec.readers.items()}
    joint0 = _np(env.h.robot.data.joint_pos).copy()
    hold(env, action, int(round(args.rest_s * args.control_hz)))
    rec.on = False
    rows = rec.take()
    joint1 = _np(env.h.robot.data.joint_pos)
    out = []
    for n in names:
        out += rest_result(n, _track(rows, n, 0), _track(rows, n, 2), _track(rows, n, 1), first[n][0], first[n][1])
    arm = env.h.arm_joint_ids
    out.append(dict(object="robot", joint_drift_max_rad=float(np.abs(joint1[:, arm] - joint0[:, arm]).max())))
    return out


def probe_tilt(env, rec, main, masses, p, args):
    """``tilt:<deg>`` / ``tiltramp:<deg>``: the incline force on the probed object for ``--tilt_s``, read every control
    step (:func:`tilt_result`); the force is cleared afterwards."""
    action = fresh(env)
    p0, q0, _, _ = rec.readers[main].read()
    base = _np(env.h.robot.data.root_pos_w)[:, :3]
    radial = p0[:, :2] - base[:, :2]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    direction = tilt_direction(radial, args.tilt_dir)
    angles = tilt_angles(p, int(round(args.tilt_s * args.control_hz)))
    pos, quat = [], []
    try:
        for deg in angles:
            set_object_force(env, main, tilt_force(masses[main], deg, direction))
            env.step(action)
            q, r, _, _ = rec.readers[main].read()
            pos.append(q)
            quat.append(r)
    finally:
        set_object_force(env, main, None)
    return tilt_result(np.array(pos), np.array(quat), angles, p0, q0, direction)


def run_probe(env, rec, p, main, names, cubes, masses, args):
    if p.startswith(("tilt:", "tiltramp:")):
        return probe_tilt(env, rec, main, masses, p, args)
    if p == "slide":
        return probe_slide(env, rec, main, args)
    if p.startswith("drop:"):
        return probe_drop(env, rec, main, float(p.split(":")[1]), masses, args)
    if p.startswith("dropobj:"):
        _, obj, h = p.split(":")
        return probe_drop(env, rec, obj, float(h), masses, args)
    if p.startswith("drop_on:"):
        return probe_drop(env, rec, main, float(p.split(":")[1]), masses, args, onto=cubes[0])
    if p == "rest":
        return probe_rest(env, rec, names, args)
    if p == "stack":
        return probe_rest(env, rec, [main] + cubes[:2], args, stack=(main, cubes[:2]))
    raise ValueError(f"unknown probe {p!r}")


def add_toggle_args(parser) -> None:
    "The probe's options beyond the cell (host: the tests parse them)."
    parser.add_argument("--tilt_s", type=float, default=4.0, help="tilt / tiltramp duration (s)")
    parser.add_argument("--tilt_dir", choices=TILT_DIRECTIONS, default="tangent",
                        help="tilt / tiltramp downhill direction against the robot-object direction")
    parser.add_argument("--as_box", action="store_true", help="the probed object as a box of its extent and mass")
    parser.add_argument("--box_mu", type=float, default=None, help="--as_box: the box's static and dynamic friction")
    parser.add_argument("--box_mass", type=float, default=None,
                        help="--as_box: kg when the plan has no mass for the probed object")
    parser.add_argument("--one_hull", action="store_true", help="Newton: the probed object as one hull per collider")
    parser.add_argument("--pad_friction", choices=("on", "off"), default=None,
                        help="Newton: the finger pads' condim-6 module (REALM_NEWTON_PAD_FRICTION)")
    parser.add_argument("--mj_override", action="append", default=[], metavar="KEY=VALUE",
                        help="Newton: condim / torsional / rolling / mu (shapes), substeps, or an MJWarpSolverCfg field")
    parser.add_argument("--physx_override", action="append", default=[], metavar="KEY=VALUE",
                        help="PhysX: contact_offset / rest_offset (probed object's shapes) or a PhysxCfg scene field")
    parser.add_argument("--mj_scope", choices=("probed", "scene"), default="probed",
                        help="the shapes condim / torsional / rolling / mu are written on")


def box_plan(plan, name: str, box_mass=None) -> tuple:
    """(plan dict with object ``name`` a box in every env, the box mass per env): the box is authored with the mass
    from ``realm.environments.masses.plan_mass`` of that env's object, else ``box_mass``; the mass returned is the one
    the box spawns with (the mass rule keeps a primitive's own mass only within ``PLAUSIBLE_MASS_RATIO`` of its solid's
    estimate, so a hollow object's mass on a solid box of its extent is replaced, and said so)."""
    from realm.environments.masses import plan_mass
    from realm.environments.spec import ObjectSpec

    data = plan.to_dict()
    masses = []
    for spec, spec_dict in zip(plan.env_specs, data["env_specs"]):
        obj = next(o for o in spec.objects if o.name == name)
        mass = plan_mass(obj)
        mass = box_mass if mass is None else mass
        if mass is None:
            raise SystemExit(f"--as_box: no plan mass for {name!r}; pass --box_mass")
        k = next(k for k, o in enumerate(spec_dict["objects"]) if o["name"] == name)
        spec_dict["objects"][k] = box_object(spec_dict["objects"][k], mass)
        spawned = plan_mass(ObjectSpec(**spec_dict["objects"][k]))
        if abs(spawned - float(mass)) > 1e-9:
            print(f"--as_box: {name!r} box spawns at {spawned:.4g} kg, not the object's {float(mass):.4g} kg "
                  f"(outside the mass rule's band for a solid box)", flush=True)
        masses.append(float(spawned))
    return data, masses


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch
    from realm.sim.presets import resolve_preset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_realm_launcher_args(parser)
    if "--sim_preset" not in parser._option_string_actions:
        add_preset_args(parser)
    parser.add_argument("--task", required=True)
    parser.add_argument("--kind", default="Default")
    from realm.config.shared import DEFAULT_SEED

    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--dt_div", type=int, default=1, help="physics step = the preset's / dt_div")
    parser.add_argument("--probes", default="slide")
    parser.add_argument("--object", default=None, help="probed object (default: the plan's main)")
    parser.add_argument("--slide_speed", type=float, default=0.5)
    parser.add_argument("--slide_s", type=float, default=2.0)
    parser.add_argument("--drop_s", type=float, default=1.5)
    parser.add_argument("--rest_s", type=float, default=10.0)
    parser.add_argument("--edge", type=float, default=0.03, help="cube edge for stacking (m)")
    parser.add_argument("--control_hz", type=float, default=15.0, help="DROID's control rate (steps per second)")
    parser.add_argument("--out", required=True)
    add_toggle_args(parser)
    args = parser.parse_args()
    preset = resolve_preset(args.sim_preset)
    check_toggles(args, preset.physics_family)
    engine_env = probe_environment(args)
    os.environ.update(engine_env)          # before launch: the knobs are read when the engine is built
    physx = parse_physx_overrides(args.physx_override)
    if physx["scene"]:
        from realm.sim import presets as sim_presets

        sim_presets.DROID_PHYSX.update(physx["scene"])   # read by physx_cfg when the sim cfg is built (launch, build)
    if args.dt_div > 1:
        preset = dataclasses.replace(preset, physics_dt=preset.physics_dt / args.dt_div,
                                     decimation=preset.decimation * args.dt_div)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = variant_tag(args)
    stem = f"{args.task}__{args.sim_preset}__n{args.num_envs}__dt{args.dt_div}{tag}"
    record = dict(task=args.task, kind=args.kind, seed=args.seed, preset=args.sim_preset, num_envs=args.num_envs,
                  dt_div=args.dt_div, physics_dt=preset.physics_dt, decimation=preset.decimation,
                  commit=os.environ.get("P8D_COMMIT"), variant=tag.lstrip("_") or "base", engine_env=engine_env,
                  toggles=dict(as_box=args.as_box, box_mu=args.box_mu, one_hull=args.one_hull,
                               pad_friction=args.pad_friction, mj_override=args.mj_override, mj_scope=args.mj_scope,
                               physx_override=args.physx_override),
                  probes={})
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.environments.planner import build_plan, default_background
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup

        cfg = twin_config(args.task)
        plan = build_plan(cfg, args.kind, args.num_envs, np.random.default_rng(args.seed), seed=args.seed,
                          run_ids=list(range(args.num_envs)))
        for spec in plan.env_specs:
            spec.extras.setdefault("background", default_background(cfg))
        main_name = args.object or plan.env_specs[0].main_object().name
        data = plan.to_dict()
        if args.as_box:
            data, record["box_mass"] = box_plan(plan, main_name, args.box_mass)
        probed = object_leaf_matcher(main_name)
        spawn_values = {k: v for k, v in physx["shape"].items() if k in PHYSX_SPAWN_KEYS}
        if spawn_values:
            install_physx_spawn_attributes(probed, spawn_values, record)
        if preset.physics_family == "newton":
            values = parse_mj_overrides(args.mj_override)["model"]
            if args.as_box:
                values = dict(values, mu=args.box_mu)
            install_model_overrides(probed, values, args.mj_scope, record)
            if args.one_hull:
                install_one_hull(probed, record)
        env = droid_env(ScenePlan.from_dict(data), preset, CameraSetup(render=False, record=False), args.device)
        try:
            if args.one_hull and not record.get("one_hull_spawns"):
                raise RuntimeError(f"--one_hull: no spawn of {main_name!r} matched")
            if preset.physics_family == "physx":
                record["probed_material"] = physx_material(env, main_name, args.box_mu if args.as_box
                                                           else physx["shape"].get(PHYSX_MU_KEY))
                from realm.sim import presets as sim_presets

                record["physx_scene"] = dict(sim_presets.DROID_PHYSX)
                record["probed_offsets"] = physx_offsets(
                    env, main_name, {k: v for k, v in physx["shape"].items() if k in PHYSX_SHAPE_KEYS})
                stage = env.h.scene.stage
                record["physx_usd"] = {}
                for n, hd in env.h.env_objects[0].items():
                    if n == main_name or hd.spec.role == "surface":
                        try:
                            leaf = hd.key if hd.asset is None else hd.asset.cfg.prim_path.rsplit("/", 1)[-1]
                            record["physx_usd"][n] = usd_physx_attributes(stage, f"/World/envs/env_0/{leaf}")
                        except Exception as exc:  # noqa: BLE001 - a report only
                            record["physx_usd"][n] = dict(error=f"{type(exc).__name__}: {exc}")
            record["actual_dt"] = float(env.h.dt)
            record["actual_decimation"] = int(env.h.decimation)
            names = [n for n, hd in env.h.env_objects[0].items() if hd.has_view and not hd.articulated
                     and not hd.spec.fixed_base and hd.spec.role not in ("surface", "immutable")]
            record["objects"] = names
            readers = {}
            for n in names:
                try:
                    readers[n] = Reader(env, n)
                except Exception as exc:  # noqa: BLE001 - an unreadable object is listed, the rest probed
                    print("reader", n, exc, flush=True)
            rec = Recorder(env, readers)
            masses = {n: [float(_np(env.h.env_objects[i][n].asset.data.body_mass).reshape(
                env.h.env_objects[i][n].asset.num_instances, -1)[env.h.env_objects[i][n].inst].sum())
                for i in range(env.num_envs)] for n in readers}
            record["masses"] = {n: m[0] for n, m in masses.items()}
            record["main"] = main_name
            cubes = [n for n in names if n != main_name and "cube" in n]
            for p in args.probes.split(","):
                t0 = time.time()
                try:
                    record["probes"][p] = run_probe(env, rec, p, main_name, list(readers), cubes, masses, args)
                    print(f"P8C {stem} {p} ok {time.time() - t0:.0f}s", flush=True)
                except Exception as exc:  # noqa: BLE001 - one failed probe is recorded, the next runs
                    traceback.print_exc()
                    record["probes"][p] = f"error: {type(exc).__name__}: {exc}"
                (out / f"{stem}.json").write_text(json.dumps(record, default=float, indent=1))
        finally:
            env.close()
    (out / f"{stem}.json").write_text(json.dumps(record, default=float, indent=1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
