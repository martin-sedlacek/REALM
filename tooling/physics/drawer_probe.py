"""R1.3 / R1.4 / R1.5 / R1.6 drawer probes (GPU, measurement only): the drawer twins through the shipped build path.

    ./scripts/run_apptainer.sh python -u -m tooling.physics.drawer_probe --allow-gated --mode arm --task open_drawer \
        --sim_preset physx --num_envs 16 --seed 1234 --out /logs/r15a/arm
    uv run python -m tooling.physics.drawer_probe_summary <out root>        # host: the R1 tables

The drawers are parked (``realm/config/robot_tasks.yaml``); with ``--allow-gated`` (required while they are) this
process makes DROID execute them (``tooling.physics.drawer_gate.allow_gated``), nothing shipped changes. The plan is the planner's (``--kind``,
``--seed``, rollouts 0..N-1 of one generator), its robot switched to ``ee_absolute`` (assumption A3: the shipped
EE controller drives the arm; this is a probe, not ``realm/expert``).

The driven drawer is read live every control step: its joint position and openness (the scorer's own snapshot,
``Snapshot.main``), its body pose from the engine, and from the cabinet USD (read once, pxr in the container) the
handle bar (the ``Cylinder*`` meshes of the body the task joint drives, as the parked expert read it) and the joint
axis, both in that body's frame. So the bar and the axis follow the drawer as the engine moves it, on any pose a
setting draws.

Modes:

``force`` (R1.3, no robot action: the arm holds its warm-up pose): a constant world force along the drawer axis on the
drawer body (Isaac Lab's permanent wrench composer, applied every substep), outward for ``open_drawer`` and inward
for ``close_drawer``; env i takes ``--forces[i % len]``. Then the force stays on for 1 s at the limit, then it is
released and the drawer watched for ``--release_s``. Per env: speed (median over 20-80 % of the range), time to the
limit, overshoot past the range, the openness thresholds crossed in order, the live ladder, creep after release.

``arm`` (R1.4): ``open_drawer``: above the bar, fingers turned horizontal along the drawer axis with the pads closing
vertically (a front pinch), in to the bar, close, pull along the live axis with a bounded lead (force-limited: the
drawer sets the pace), re-grasp after a slip (``SLIP_M``) up to ``REGRASPS`` times, open, lift away, hold.
``close_drawer``: gripper closed, fingers down, the tips beside the bar in front of the drawer face, push along the
live axis with a bounded lead into the face. Per env: success (the scorer's), openness, peak force of the robot on
the cabinet and on the pads, finger joint range, slips, arm joint-limit margin, faults (``Env.divergence``, NaN).

``credit`` (R1.6): probe policies with no task skill: ``hold`` (warm-up pose), ``noise`` (1 cm / 0.05 rad Gaussian
around it, gripper random), ``sweep`` (open hand, fingers down, a sweep along the drawer face through the handle bar's
line and back), ``push`` (closed hand, the tips pushed into the drawer face beside the bar along the axis, 35 cm,
tracked). Per env: every stage the live ladder credited and when, success, openness at the end and whether it held.

``--keep_steps`` (credit mode) keeps the per-step rows in the JSON (arm runs always keep them). ``--contact_rows``
(arm / credit) adds to every step row, per env: the robot links' contacts with the drawer body (force on the drawer,
its axial component, point, drawer collider), every finger collider's signed distance to every drawer collider and the
finger links' poses; ``--contact_bodies all`` widens it to every non-robot body (``tooling.physics.drawer_contacts``; summary: ``tooling.physics.sweep_contact_summary``).

``--hobj min|max|hard|soft`` (with ``--kind B-HOBJ``): the main object's six factors set to the range's end points
(``exp(-1)``, ``exp(1)``): ``min`` / ``max`` all of them, ``hard`` the drawer hardest to move (velocity and effort
caps low, stiffness, damping and friction high), ``soft`` the reverse (the creep case).

VERIFY-IN-CONTAINER: ``permanent_wrench_composer`` on an Articulation (Isaac Lab 3.0.0 utils/wrench_composer.py:294
``set_forces_and_torques_index``; body ids of the articulation), ``body_link_pos_w`` / ``body_link_quat_w`` (xyzw).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tooling.common import add_preset_args, twin_config  # noqa: E402
from tooling.physics.drawer_gate import add_allow_gated, allow_gated  # noqa: E402

CONTROL_HZ = 15.0
#: B-HOBJ end points: every factor is exp(uniform(-1, 1)) (realm.environments.perturbations.b_hobj).
HOBJ_LOW, HOBJ_HIGH = math.exp(-1.0), math.exp(1.0)
HOBJ_JOINT_KEYS = ("max_velocity_scale", "max_effort_scale", "stiffness_scale", "damping_scale", "friction_scale")
#: Arm probe constants (m, control steps). The bar: a 15 cm handle, 1.5 cm thick, 2.7 cm off the drawer front.
GRIP_ALONG = 0.05          # from the bar's centre toward its outer end (away from the robot base) where the pads take it
PUSH_ALONG = 0.13          # from the bar's centre along the face where close_drawer pushes (clear of the bar)
BAR_STANDOFF = 0.027       # the bar's centre in front of the drawer face
STEP_M = 0.01              # free-space EE step per control step (0.15 m/s)
APPROACH_STEP = 0.003      # advance onto the bar per control step
# The pull's lead over the live bar grows by PULL_STEP per step up to PULL_LEAD_MAX, the EE controller's per-step bound
# (robot_ik_solver.MAX_LIN_DELTA): at 0.03 m the impedance law pulled about 27 N, too little for the drawer's damping
# under B-HOBJ (A-R10.2, wiki/r15/drawer-feasibility.md).
PULL_STEP, PULL_LEAD_MAX = 0.0015, 0.075
PUSH_STEP, PUSH_LEAD_MAX = 0.002, 0.06      # the push's lead into the live face
SLIP_M = 0.03              # the EE ahead of the live bar along the axis by more than this: the bar slipped
REGRASPS = 3
GRIP_STEPS = 15            # control steps the gripper takes to close / open (1 s)
TOUCH_N = 1.0              # robot force on the cabinet that stops the approach onto the bar
OPEN_DONE, CLOSE_DONE = 0.97, 0.03           # openness at which the pull / push stops
FINAL_HOLD_S = 3.0
#: Arm-probe waypoint offsets (m): open_drawer's start above the bar (along the axis, up), its front waypoints before
#: the approach; close_drawer's start in front of the face (along the axis, up); the retreats after release / push.
OPEN_ABOVE_OUT, OPEN_ABOVE_UP = 0.10, 0.15
OPEN_FRONT_OUT, OPEN_FRONT_UP = 0.06, 0.12
CLOSE_FRONT_OUT, CLOSE_FRONT_UP = 0.03, 0.12
FACE_BELOW_BAR = 0.02
OPEN_RETREAT_OUT, CLOSE_RETREAT_OUT, RETREAT_UP = 0.04, 0.06, 0.08
POLICIES = ("hold", "noise", "sweep", "push")
#: Joint-stage thresholds (realm.config.shared JOINT_STAGE_THRESHOLDS), for the force probe's crossing table.
OPEN_THRESHOLDS = (("OPEN_JOINT_SMALL", 0.125), ("OPEN_JOINT_LARGE", 0.65), ("OPEN_JOINT_FULL", 0.95))
CLOSE_THRESHOLDS = (("CLOSE_JOINT_SMALL", 0.875), ("CLOSE_JOINT_LARGE", 0.35), ("CLOSE_JOINT_FULL", 0.05))


# ------------------------------------------------------------------------------------------------
# host-testable pieces
# ------------------------------------------------------------------------------------------------
def hobj_factors(name: str) -> dict:
    "B-HOBJ factors at the end points of the range (``mass_scale`` 1: the drawers' masses are not the question)."
    low = dict(min=HOBJ_JOINT_KEYS, max=(), hard=("max_velocity_scale", "max_effort_scale"),
               soft=("stiffness_scale", "damping_scale", "friction_scale"))[name]
    return dict(mass_scale=1.0, **{k: HOBJ_LOW if k in low else HOBJ_HIGH for k in HOBJ_JOINT_KEYS})


def aligned_rotation(local_a, local_b, world_a, world_b) -> np.ndarray:
    """The rotation matrix taking the body vectors ``local_a`` -> ``world_a`` exactly and ``local_b`` as close to
    ``world_b`` as the first allows (both pairs orthonormalised on their first vector)."""
    def frame(a, b):
        a = np.asarray(a, float) / np.linalg.norm(a)
        b = np.asarray(b, float) - a * np.dot(a, b)
        b /= np.linalg.norm(b)
        return np.c_[a, b, np.cross(a, b)]
    return frame(world_a, world_b) @ frame(local_a, local_b).T


def bar_axis(out, bar) -> np.ndarray:
    "Horizontal unit vector along the bar (the drawer front's width), pointing away from the robot base (origin)."
    along = np.array([out[1], -out[0], 0.0])
    along /= np.linalg.norm(along)
    return along if np.dot(along[:2], np.asarray(bar, float)[:2]) >= 0 else -along


def lead_command(bar, hold, out, lead) -> np.ndarray:
    "The pull's EE command: the live bar plus the grasp offset plus ``lead`` along the axis ``out``."
    return np.asarray(bar, float) + np.asarray(hold, float) + np.asarray(out, float) * lead


#: The default target drawer speed of the pull / push (m/s; the old lead growth, PULL_STEP per control step).
PULL_SPEED = PULL_STEP * CONTROL_HZ


def load_profile(spec: str) -> dict:
    """``FILE:NAME`` (a ``realm-drawer-pull-profile/1`` JSON, e.g. tooling/physics/drawer_pull_profiles.json) -> that
    profile: per control step the target drawer speed (``speeds_mps``), from a real DROID drawer opening."""
    path, _, name = str(spec).rpartition(":")
    data = json.loads(Path(path).read_text())
    if data.get("format") != "realm-drawer-pull-profile/1":
        raise ValueError(f"{path}: not a realm-drawer-pull-profile/1 file")
    return dict(name=name, **data["profiles"][name])


def profile_speed(profile, k: int, default: float) -> float:
    "The target speed at pull step ``k``: the profile's, then (past its end) its mean; ``default`` without one."
    if not profile:
        return default
    v = profile["speeds_mps"]
    return float(v[k]) if k < len(v) else float(profile["net_speed_mps"])


#: The R5.3 reference pulls / pushes at most this fraction of the drawer's delivered velocity cap (A-R23.4): a pull
#: faster than a hard cap loads the pinch without bound (A-R22.2).
CAP_SPEED_FRACTION = 0.8


def cap_matched_speed(cap_mps, speed: float = PULL_SPEED, fraction: float = CAP_SPEED_FRACTION) -> np.ndarray:
    "Per env: ``min(speed, fraction x cap)``, the pull / push speed that never outruns the joint's velocity cap."
    return np.minimum(float(speed), fraction * np.asarray(cap_mps, float))


def record_speed(record):
    "The run's pull / push speed: a float for every env, or (N,) per env (the reference's cap-matched speeds)."
    v = record.get("pull_speed") or PULL_SPEED
    return float(v) if np.ndim(v) == 0 else np.asarray(v, float)


def _column(v):
    "A per-env speed as a column against (N, 3) directions; a scalar stays a scalar (bit-identical arithmetic)."
    return v if np.ndim(v) == 0 else np.asarray(v, float)[:, None]


def stroke_budget(run, record, steps: int) -> int:
    """The pull / push budget: ``steps``, or with ``--horizon`` (``record["horizon_steps"]``) at least what is left of
    that many control steps (less the release, retreat and final hold), so a slow env can still reach FULL."""
    horizon = record.get("horizon_steps")
    if not horizon:
        return steps
    tail = GRIP_STEPS + 30 + int(FINAL_HOLD_S * CONTROL_HZ)
    return max(steps, int(horizon) - len(run.rows) - tail)


def pull_steps(speed: float, stroke_m: float = 0.3) -> int:
    "Control steps the pull / push may take at ``speed``: the stroke at that speed and 50 % more, plus 30."
    return int(math.ceil(1.5 * stroke_m / max(speed, 1e-3) * CONTROL_HZ)) + 30


def speed_command(ref, anchor, hold, direction, lead_max) -> np.ndarray:
    """The pull / push command: the speed reference ``ref`` (the grasp moving at the target speed), but never more than
    ``lead_max`` along ``direction`` ahead of the live grasp (``anchor`` + ``hold``): the drawer sets the pace when
    it cannot follow, and the command waits for it."""
    ref, live, d = np.asarray(ref, float), np.asarray(anchor, float) + np.asarray(hold, float), np.asarray(direction, float)
    ahead = np.einsum("ij,ij->i", ref - live, d)
    return ref - d * np.maximum(ahead - lead_max, 0.0)[:, None]


def pinch_holds(run) -> np.ndarray:
    "(N,) the pinch holds the bar: the gripper short of closed (< 0.98) with force on the pads."
    s = run.state
    closed = np.asarray(s["gripper_q"], float) < 0.98 * run.env.definition.gripper_closed
    pads = np.asarray(s["finger_force"], float).reshape(run.n, -1).max(axis=1) > 0.0
    return closed & pads


def grip_point(bar, along) -> np.ndarray:
    "Where open_drawer's pads take the bar: ``GRIP_ALONG`` from its centre toward its outer end."
    return np.asarray(bar, float) + np.asarray(along, float) * GRIP_ALONG


def push_face(bar, out, along) -> np.ndarray:
    "Where close_drawer's tips push: the drawer face beside the bar's outer end, ``FACE_BELOW_BAR`` below its line."
    return (np.asarray(bar, float) + np.asarray(along, float) * PUSH_ALONG - np.asarray(out, float) * BAR_STANDOFF
            + [0.0, 0.0, -FACE_BELOW_BAR])


def crossings(openness, thresholds, opening: bool) -> dict:
    "First step each threshold is passed (> for opening, < for closing), None if never."
    o = np.asarray(openness, float)
    out = {}
    for name, value in thresholds:
        hit = np.flatnonzero(o > value if opening else o < value)
        out[name] = int(hit[0]) if len(hit) else None
    return out


def in_order(steps: dict) -> bool:
    "Whether the thresholds were passed in ladder order (every one passed, non-decreasing steps)."
    values = list(steps.values())
    return all(v is not None for v in values) and values == sorted(values)


def force_summary(q, openness, dt, lower, upper, push_steps, hold_steps, opening: bool) -> dict:
    """One env of the force probe from its per-step joint position ``q`` (m) and openness: the pushed phase is the
    first ``push_steps`` steps, then ``hold_steps`` at the limit with the force, then the release."""
    q, o = np.asarray(q, float), np.asarray(openness, float)
    pushed = slice(0, push_steps + hold_steps)
    speed = np.abs(np.diff(q[:push_steps + 1])) / dt
    mid = (o[1:push_steps + 1] > 0.2) & (o[1:push_steps + 1] < 0.8)
    limit = upper if opening else lower
    reached = np.flatnonzero(np.abs(q[:push_steps + hold_steps] - limit) < 0.003)
    released = q[push_steps + hold_steps:]
    return dict(
        speed_mps=float(np.median(speed[mid])) if mid.any() else None,
        peak_speed_mps=float(speed.max()) if len(speed) else None,
        steps_to_limit=int(reached[0]) if len(reached) else None,
        overshoot_m=float(max(q[pushed].max() - upper, lower - q[pushed].min(), 0.0)),
        crossings=crossings(o[:push_steps + hold_steps], OPEN_THRESHOLDS if opening else CLOSE_THRESHOLDS, opening),
        at_release_m=float(q[push_steps + hold_steps - 1]),
        creep_m=float(np.abs(released - released[0]).max()) if len(released) else None,
        rebound_m=float(np.abs(released[-1] - limit)) if len(released) else None)


def carcass_contact(force, push_steps, hold_steps) -> dict:
    """Drawer-carcass contact force (N) of one env's force-probe rows: peak over the stroke (push + hold) and at rest
    (after the release: peak and mean); None when not measured (NaN rows: Newton)."""
    f = np.asarray(force, float)
    if not np.isfinite(f).any():
        return dict(carcass_stroke_peak_n=None, carcass_rest_peak_n=None, carcass_rest_mean_n=None)
    stroke, rest = f[:push_steps + hold_steps + 1], f[push_steps + hold_steps + 1:]
    return dict(carcass_stroke_peak_n=float(np.nanmax(stroke)),
                carcass_rest_peak_n=float(np.nanmax(rest)) if len(rest) else None,
                carcass_rest_mean_n=float(np.nanmean(rest)) if len(rest) else None)


def credited(stage_rows, names) -> dict:
    "{stage: first step credited} over a (S, K) per-step bool table, credited stages only."
    rows = np.asarray(stage_rows, bool)
    return {name: int(np.flatnonzero(rows[:, k])[0]) for k, name in enumerate(names) if rows[:, k].any()}


# ------------------------------------------------------------------------------------------------
# the drawer, live
# ------------------------------------------------------------------------------------------------
def _np(x):
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):    # a warp array (the PhysX tensor views' getters)
        return x.numpy()
    return np.asarray(x)


def _handle(usd_path: str, joint: str):
    """(body prim, handle box (lo, hi)) of the drawer ``joint`` drives, the box of its ``Cylinder*`` meshes in the
    frame of the opened cabinet file (where ``native_origin_offset`` is measured), the drawer closed as authored."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from tooling.physics.drawer_audit import _usd

    stage = Usd.Stage.Open(_usd(usd_path))
    prim = next(p for p in stage.Traverse() if p.GetName() == joint and p.IsA(UsdPhysics.PrismaticJoint))
    body = stage.GetPrimAtPath(UsdPhysics.PrismaticJoint(prim).GetBody1Rel().GetTargets()[0])
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    boxes = [cache.ComputeWorldBound(p).ComputeAlignedRange() for p in Usd.PrimRange(body)
             if p.IsA(UsdGeom.Mesh) and p.GetName().startswith("Cylinder")]
    if not boxes:
        raise ValueError(f"{usd_path}: no Cylinder* handle meshes under {body.GetPath()}")
    lo = np.min([np.asarray(b.GetMin(), float) for b in boxes], 0)
    hi = np.max([np.asarray(b.GetMax(), float) for b in boxes], 0)
    return stage, body, (lo, hi)


def bar_in_file(usd_path: str, joint: str) -> dict:
    """From the cabinet USD, in the cabinet file's frame with the drawer closed: the handle bar's centre and size and
    the joint's travel per metre (``drawer_audit.drawer_geometry``), with the joint's limits (m)."""
    from tooling.physics.drawer_audit import drawer_geometry

    geo = drawer_geometry(usd_path, joint)
    _, _, (lo, hi) = _handle(usd_path, joint)
    return dict(body=geo["body"], bar=(lo + hi) / 2, bar_size=(hi - lo).tolist(), axis=np.asarray(geo["axis"], float),
                lower_m=geo["lower_m"], upper_m=geo["upper_m"])


def bar_in_body(usd_path: str, joint: str) -> dict:
    """From the cabinet USD: the driven drawer's body name, the handle bar's centre and box (its ``Cylinder*``
    meshes) and the joint's travel direction per metre, in that body's (rigid) frame."""
    from pxr import Gf, UsdGeom

    from tooling.physics.drawer_audit import drawer_geometry

    geo = drawer_geometry(usd_path, joint)
    _, body, (lo, hi) = _handle(usd_path, joint)
    world = UsdGeom.XformCache().GetLocalToWorldTransform(body)
    rigid = Gf.Matrix4d(world).RemoveScaleShear()
    inverse = rigid.GetInverse()
    centre = np.asarray(inverse.Transform(Gf.Vec3d(*((lo + hi) / 2))), float)
    axis = np.asarray(inverse.TransformDir(Gf.Vec3d(*map(float, geo["axis"]))), float)
    return dict(body=geo["body"], bar=centre, bar_size=(hi - lo).tolist(), axis=axis / np.linalg.norm(axis),
                lower_m=geo["lower_m"], upper_m=geo["upper_m"])


class Drawer:
    "The driven drawer of every env: joint, openness, the drawer body's pose, the bar and the axis, env frame."

    def __init__(self, env):
        h = env.h
        self.env, self.n = env, env.num_envs
        self.handles, self.geo, self.body_ids, self.joint_ids = [], [], [], []
        for i, spec in enumerate(env.plan.env_specs):
            main = spec.main_object()
            hd = h.env_objects[i][main.name]
            geo = bar_in_body(main.usd_path, main.articulation["joint"])
            ids, names = hd.asset.find_bodies([geo["body"]])
            if not ids:
                ids, names = hd.asset.find_bodies([f".*{geo['body']}"])
            jids, _ = hd.asset.find_joints([main.articulation["joint"]])
            self.handles.append(hd)
            self.geo.append(geo)
            self.body_ids.append(int(ids[0]))
            self.joint_ids.append(int(jids[0]))
        self.contact = None          # CarcassContact, attached by main() after the build

    def read(self) -> dict:
        from scipy.spatial.transform import Rotation

        origins = self.env._origins
        bar, out, q = np.zeros((self.n, 3)), np.zeros((self.n, 3)), np.zeros(self.n)
        for i, (hd, geo, b, j) in enumerate(zip(self.handles, self.geo, self.body_ids, self.joint_ids)):
            pos = _np(hd.asset.data.body_link_pos_w)[hd.inst, b]
            quat = _np(hd.asset.data.body_link_quat_w)[hd.inst, b]
            r = Rotation.from_quat(quat)
            bar[i] = pos - origins[i] + r.apply(geo["bar"])
            out[i] = r.apply(geo["axis"])
            q[i] = _np(hd.asset.data.joint_pos)[hd.inst, j]
        snap = self.env.reader._snapshot
        carcass = self.contact.read() if self.contact is not None else np.full(self.n, np.nan)
        return dict(bar=bar, out=out, q=q, carcass_force=carcass, openness=np.asarray(snap.main.openness(), float),
                    main_force=np.asarray(snap.main_force, float), finger_force=np.asarray(snap.finger_force, float),
                    gripper_q=np.asarray(snap.gripper_q, float), env_contact=np.asarray(snap.env_contact, bool),
                    self_contact=np.asarray(snap.self_contact, bool))

    #: The read's fields every step row records (``Run.step``).
    ROW = ("q", "openness", "main_force", "finger_force", "gripper_q", "bar", "env_contact", "self_contact",
           "carcass_force")

    @staticmethod
    def finite(state) -> np.ndarray:
        "(N,) the read is finite (the drawer joint)."
        return np.isfinite(state["q"])

    def push(self, forces):
        """A permanent world force (N, 3) on every env's drawer body (None clears it)."""
        import torch

        groups = {}
        for i, (hd, b) in enumerate(zip(self.handles, self.body_ids)):
            groups.setdefault((id(hd.asset), b), (hd.asset, b, []))[2].append((i, hd.inst))
        for asset, b, rows in groups.values():
            composer = asset.permanent_wrench_composer
            if forces is None:
                composer.reset()
                continue
            f = torch.as_tensor(np.array([forces[i] for i, _ in rows])[:, None, :], device=self.env.h.device,
                                dtype=torch.float32)
            composer.set_forces_and_torques_index(
                forces=f, torques=torch.zeros_like(f), body_ids=[b],
                env_ids=torch.as_tensor([inst for _, inst in rows], device=self.env.h.device, dtype=torch.int32),
                is_global=True)


def carcass_body(usd_path: str, joint: str) -> str:
    "The name of the body the drawer ``joint`` hangs from (its ``body0``: the cabinet carcass), from the USD (pxr)."
    from pxr import Usd, UsdPhysics

    from tooling.physics.drawer_audit import _usd

    stage = Usd.Stage.Open(_usd(usd_path))
    prim = next(p for p in stage.Traverse() if p.GetName() == joint and p.IsA(UsdPhysics.PrismaticJoint))
    return stage.GetPrimAtPath(UsdPhysics.PrismaticJoint(prim).GetBody0Rel().GetTargets()[0]).GetName()


def _body_prim(stage, env_index: int, main_name: str, body: str) -> str:
    "The prim path of ``body`` of the main object ``main_name`` in env ``env_index`` (its prim, or one below it)."
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(f"/World/envs/env_{env_index}")
    for p in Usd.PrimRange(root):
        if p.GetName() == body and p.HasAPI(UsdPhysics.RigidBodyAPI) and f"/{main_name}" in p.GetPath().pathString:
            return p.GetPath().pathString
    raise LookupError(f"env {env_index}: no rigid body {body!r} under {main_name!r}")


class CarcassContact:
    """The contact force (N) between every env's driven drawer and its cabinet carcass, per control step: a PhysX
    rigid contact view on the drawer body filtered on the carcass body, made after the build (the cabinet's bodies
    carry ``PhysxContactReportAPI``: ``activate_contact_sensors``). On a filtered pair (the drawer is the carcass's
    joint child) it reads 0. Newton: not measured (None), its carcass has no shape before the A-R10 rule.

    Isaac Lab 3.0.0 isaaclab_isaacsim/sensors/contact_sensor/contact_sensor.py:395-405 (``create_rigid_contact_view``
    with one filter list per sensor pattern), :563-570 (``get_contact_force_matrix(dt)``). VERIFY-IN-CONTAINER."""

    def __init__(self, env, drawer):
        self.view, self.reason, self.error, self.n = None, None, None, env.num_envs
        if env.preset.physics_family != "physx":
            self.reason = f"{env.preset.physics_family}: not measured"
            return
        from isaaclab_physx.physics import PhysxManager

        stage = env.h.scene.stage
        sensors, filters = [], []
        for i, spec in enumerate(env.plan.env_specs):
            main = spec.main_object()
            sensors.append(_body_prim(stage, i, main.name, drawer.geo[i]["body"]))
            filters.append([_body_prim(stage, i, main.name, carcass_body(main.usd_path, main.articulation["joint"]))])
        self.paths = dict(drawer=sensors, carcass=[f[0] for f in filters])
        self.dt = float(env.h.sim.get_physics_dt())
        self.view = PhysxManager.get_physics_sim_view().create_rigid_contact_view(
            sensors, filter_patterns=filters, max_contact_data_count=64 * len(sensors))

    def read(self) -> np.ndarray:
        "(N,) |F| drawer-carcass (N), NaN when not measured or when the read fails (``error`` then holds why)."
        if self.view is None:
            return np.full(self.n, np.nan)
        try:
            m = _np(self.view.get_contact_force_matrix(dt=self.dt)).reshape(self.n, -1, 3)
        except Exception as exc:  # noqa: BLE001 - a failed contact read must not end the force probe
            self.error = self.error or f"{type(exc).__name__}: {exc}"
            return np.full(self.n, np.nan)
        return np.linalg.norm(m.sum(axis=1), axis=1)


# ------------------------------------------------------------------------------------------------
# the run
# ------------------------------------------------------------------------------------------------
class Run:
    """One wave: steps the env with EE commands (env frame) and records every control step. ``drawer``: the probe read
    every step (:class:`Drawer`, or any object with ``read()``, ``ROW`` and ``finite(state)``: the R5.3 references'
    ``reference_rollouts.MainBody``)."""

    def __init__(self, env, drawer):
        from scipy.spatial.transform import Rotation

        self.env, self.drawer, self.n = env, drawer, env.num_envs
        h = env.h
        self.limits = _np(h.robot.data.joint_pos_limits)[:, h.arm_joint_ids]
        self.rows, self.stage_rows, self.success_rows, self.tags = [], [], [], []
        env.reset()
        self.obs = env.warmup()
        self.rot0 = Rotation.from_quat(np.asarray(self.obs.ee_quat, float))
        self.pos0 = np.asarray(self.obs.ee_pos, float).copy()
        self.cmd = self.pos0.copy()
        self.cmd_rot = self.rot0
        self.grip = np.ones(self.n)
        self.state = drawer.read()
        self.extra = None           # ``extra(run)`` -> more fields of every step row (``--contact_rows``)

    def action(self):
        from scipy.spatial.transform import Rotation

        out = np.zeros((self.n, 7))
        euler = self.cmd_rot.as_euler("xyz") if isinstance(self.cmd_rot, Rotation) else self.cmd_rot
        for i in range(self.n):
            out[i, :6] = self.env.to_robot_frame(i, np.r_[self.cmd[i], euler[i]])
        out[:, 6] = self.grip
        return out

    def step(self, tag):
        result = self.env.step(self.action())
        self.obs = result.obs
        self.state = self.drawer.read()
        h = self.env.h
        q = _np(h.robot.data.joint_pos)[:, h.arm_joint_ids]
        margins = np.minimum(q - self.limits[..., 0], self.limits[..., 1] - q)          # (N, 7)
        margin = margins.min(axis=1)
        finite = np.isfinite(q).all(axis=1) & self.drawer.finite(self.state)
        s = self.state
        self.rows.append(dict(tag=tag, **{k: np.asarray(s[k]).tolist() for k in self.drawer.ROW},
                              joint_margin=margin.tolist(), joint_margins=margins.tolist(),
                              cmd=np.asarray(self.cmd, float).tolist(), ee=np.asarray(self.obs.ee_pos, float).tolist(),
                              divergence=np.asarray(self.env.divergence).tolist(), finite=finite.tolist()))
        if self.extra is not None:
            self.rows[-1].update(self.extra(self))
        self.stage_rows.append(np.asarray(result.stages, bool))
        self.success_rows.append(np.asarray(result.success, bool))
        self.tags.append(tag)
        return result

    def hold(self, steps, tag, grip=None):
        if grip is not None:
            self.grip = np.full(self.n, float(grip))
        for _ in range(int(steps)):
            self.step(tag)

    def move(self, target, tag, step=STEP_M, tol=0.004, max_steps=80, active=None):
        """Command the EE toward ``target`` (N, 3) in steps of at most ``step``; envs not ``active`` keep theirs."""
        target = np.asarray(target, float)
        active = np.ones(self.n, bool) if active is None else np.asarray(active, bool)
        for _ in range(max_steps):
            d = target - self.cmd
            dist = np.linalg.norm(d, axis=1, keepdims=True)
            self.cmd = np.where(active[:, None], self.cmd + d * np.minimum(1.0, step / np.maximum(dist, 1e-9)), self.cmd)
            self.step(tag)
            err = np.linalg.norm(np.asarray(self.obs.ee_pos, float) - target, axis=1)
            if (np.linalg.norm(target - self.cmd, axis=1)[active] < 1e-9).all() and (err[active] < tol).all():
                break

    def turn(self, rotation, tag, steps=30):
        "Slerp the commanded orientation to ``rotation`` (a scipy Rotation of N) over ``steps`` steps."
        from scipy.spatial.transform import Rotation, Slerp

        start = self.cmd_rot
        for k in range(1, steps + 1):
            self.cmd_rot = Rotation.from_quat([Slerp([0, 1], Rotation.from_quat([start[i].as_quat(),
                                                                               rotation[i].as_quat()]))(k / steps).as_quat()
                                               for i in range(self.n)])
            self.step(tag)

    def finish(self, steps):
        self.hold(steps, "final")

    def record(self) -> dict:
        names = list(self.env.stage_names)
        stages = np.stack(self.stage_rows)          # (S, N, K)
        success = np.stack(self.success_rows)       # (S, N)
        per_env = []
        for i in range(self.n):
            per_env.append(dict(credited=credited(stages[:, i], names),
                                success_any=bool(success[:, i].any()), success_end=bool(success[-1, i]),
                                first_success=int(np.flatnonzero(success[:, i])[0]) if success[:, i].any() else None))
        return dict(stage_names=names, tags=self.tags, steps=self.rows, envs=per_env)


def geometry(run) -> dict:
    """Pinch geometry at the start: the EE's pointing (EE to pad midpoint) and closing (pad to pad) directions in the
    EE frame, the pad depth; the drawer's bar, axis and openness."""
    snap = run.env.reader._snapshot
    pads = np.asarray(snap.finger_points, float)              # (N, 2, 3) env frame
    mid = pads.mean(axis=1)
    ee = np.asarray(run.obs.ee_pos, float)
    inv = run.rot0.inv()
    pointing = inv.apply((mid - ee) / np.linalg.norm(mid - ee, axis=1, keepdims=True))
    closing = inv.apply((pads[:, 1] - pads[:, 0]) / np.linalg.norm(pads[:, 1] - pads[:, 0], axis=1, keepdims=True))
    return dict(pointing=pointing, closing=closing, depth=np.linalg.norm(mid - ee, axis=1))


def pad_midpoint(run):
    return np.asarray(run.env.reader._snapshot.finger_points, float).mean(axis=1)


def arm_open(run, record):
    from scipy.spatial.transform import Rotation

    g = geometry(run)
    s = run.state
    out = s["out"] / np.linalg.norm(s["out"], axis=1, keepdims=True)
    along = np.array([bar_axis(out[i], s["bar"][i]) for i in range(run.n)])
    up = np.tile([0.0, 0.0, 1.0], (run.n, 1))
    pinch = Rotation.from_matrix([aligned_rotation(g["pointing"][i], g["closing"][i], -out[i], up[i])
                                  for i in range(run.n)])
    record["pinch"] = dict(pad_depth=g["depth"].tolist(), out=out.tolist(), along=along.tolist())

    def grip():
        return grip_point(run.state["bar"], along)

    def ee_for(pads_at):        # the EE target that puts the pad midpoint at ``pads_at`` in the pinch orientation
        return pads_at + out * g["depth"][:, None]

    run.hold(5, "open_hand", grip=1.0)
    run.move(grip() + out * OPEN_ABOVE_OUT + [0.0, 0.0, OPEN_ABOVE_UP], "above", max_steps=90)
    run.turn(pinch, "turn")
    run.move(ee_for(grip() + out * OPEN_FRONT_OUT) + [0.0, 0.0, OPEN_FRONT_UP], "front_high", max_steps=60)
    run.move(ee_for(grip() + out * OPEN_FRONT_OUT), "front", step=0.006, max_steps=80)
    # in along the fingers until the pads' midpoint reaches the bar (or the hand touches the drawer front)
    active = np.ones(run.n, bool)
    for _ in range(int(0.10 / APPROACH_STEP)):
        ahead = np.einsum("ij,ij->i", pad_midpoint(run) - grip(), out)   # > 0: pads still in front of the bar
        active &= (ahead > 0.0) & (run.state["main_force"] < TOUCH_N)
        if not active.any():
            break
        run.cmd = np.where(active[:, None], run.cmd - out * APPROACH_STEP, run.cmd)
        run.step("approach")
    record["approach"] = dict(pads_minus_bar_along_out=np.einsum(
        "ij,ij->i", pad_midpoint(run) - grip(), out).tolist(), touched=(run.state["main_force"] >= TOUCH_N).tolist())
    slips = np.zeros(run.n, int)

    def pinch_bar():
        run.hold(GRIP_STEPS, "close", grip=-1.0)
        return np.asarray(run.state["gripper_q"]) < 0.98 * run.env.definition.gripper_closed

    held = pinch_bar()
    record["pinch_held"] = held.tolist()
    hold = run.cmd - run.state["bar"]
    speed = record_speed(record)
    profile = record.get("_profile")
    ref = run.cmd.copy()                                  # the command's reference: the grasp, moving at ``speed``
    pulling = held.copy()
    pad_slip = np.zeros(run.n)
    budget = stroke_budget(run, record, pull_steps(min(float(np.min(speed)), profile["net_speed_mps"]) if profile
                                                   else float(np.min(speed))))
    for k in range(budget):
        if not pulling.any():
            break
        ref = np.where(pulling[:, None], ref + out * (_column(profile_speed(profile, k, speed)) / CONTROL_HZ), ref)
        run.cmd = np.where(pulling[:, None], speed_command(ref, run.state["bar"], hold, out, PULL_LEAD_MAX), run.cmd)
        run.step("pull")
        pulling &= run.state["openness"] < OPEN_DONE
        slide = np.einsum("ij,ij->i", np.asarray(run.obs.ee_pos, float) - run.state["bar"] - hold, out)
        pad_slip = np.maximum(pad_slip, np.where(pulling, slide, 0.0))
        lost = pulling & ~pinch_holds(run)          # the pinch no longer holds: open, back onto the bar, close
        if lost.any():
            slips += lost
            pulling &= slips <= REGRASPS
            regrasp = lost & pulling
            if regrasp.any():
                run.grip = np.where(regrasp, 1.0, run.grip)
                run.hold(8, "regrasp_open")
                run.move(run.state["bar"] + hold, "regrasp_move", step=0.005, max_steps=40, active=regrasp)
                run.grip = np.where(regrasp, -1.0, run.grip)
                run.hold(GRIP_STEPS, "regrasp_close")
                ref = np.where(regrasp[:, None], run.state["bar"] + hold, ref)
    record["slips"] = slips.tolist()
    record["pad_slip_m"] = pad_slip.tolist()
    run.hold(GRIP_STEPS, "release", grip=1.0)
    run.move(run.cmd + out * OPEN_RETREAT_OUT + [0.0, 0.0, RETREAT_UP], "retreat", max_steps=30)


#: Orientation choice (A-R26.3): approach yaws about the vertical (deg), each with and without the 180 deg flip
#: about the fingers' pointing axis; chosen per env by the shipped IK's smallest joint margin over the path.
CHOICE_YAWS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0)
CHOICE_PRE_ITERS, CHOICE_SETTLE_ITERS = 120, 20
#: Per-env regrasp phases (control steps): open, back onto the bar (at most), close.
REGRASP_OPEN, REGRASP_MOVE, REGRASP_CLOSE = 8, 40, GRIP_STEPS


def candidate_rotations(pinch, pointing_local, flips=(False, True), yaws_deg=CHOICE_YAWS_DEG) -> list:
    "[(yaw deg, flip, Rotation of N)]: ``pinch`` turned about world z by each yaw, optionally flipped about pointing."
    from scipy.spatial.transform import Rotation

    out = []
    for yaw in yaws_deg:
        for flip in flips:
            rot = Rotation.from_euler("z", np.radians(yaw)) * pinch
            if flip:
                rot = rot * Rotation.from_rotvec(np.pi * np.asarray(pointing_local, float))
            out.append((float(yaw), bool(flip), rot))
    return out


def ik_rollout_margins(run, rotations, pre_pos, pull_dir, travel, approach_m=OPEN_FRONT_OUT,
                       steps_per_m=1 / 0.006) -> np.ndarray:
    """(C, N, 2) the shipped IK's smallest joint margin (rad) at the pre-grasp and over the pull, per candidate and env:
    the DROID velocity effector (realm.robots.ik_worker, the dm_robotics QP) rolled out kinematically (qd = 0) from
    the live joints to each candidate's pre-grasp EE pose, then onto the bar (``approach_m``) and along the pull
    ``travel`` m in 6 mm steps. The EE pose
    is carried on the Panda flange chain (tests/fakes/franka.franka_flange) by the live EE-in-flange offset.
    CONTAINER ONLY (dm_robotics venv)."""
    from scipy.spatial.transform import Rotation

    from realm.robots.droid_control import MAX_LIN_DELTA, MAX_ROT_DELTA, pose_deltas
    from realm.robots.ik_worker import IKWorker
    from tests.fakes.franka import franka_flange

    env, n, C = run.env, run.n, len(rotations)
    h = env.h
    q0 = _np(h.robot.data.joint_pos)[:, h.arm_joint_ids].astype(float)
    lo, hi = run.limits[..., 0], run.limits[..., 1]

    def robot_pose(i, pos, rot):
        r6 = env.to_robot_frame(i, np.r_[pos, rot.as_euler("xyz")])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_euler("xyz", r6[3:6]).as_matrix(), r6[:3]
        return T

    ee0 = [robot_pose(i, np.asarray(run.obs.ee_pos, float)[i], run.rot0[i]) for i in range(n)]
    X = [np.linalg.inv(franka_flange(q0[i])) @ ee0[i] for i in range(n)]          # EE in flange
    Xinv = [np.linalg.inv(x) for x in X]
    worker = IKWorker(C * n)
    try:
        q = np.tile(q0, (C, 1))
        n_pull = int(np.ceil(travel * steps_per_m))
        margins = np.full((C, n, 2), np.inf)
        for phase, iters in (("pre", CHOICE_PRE_ITERS), ("pull", n_pull + CHOICE_SETTLE_ITERS)):
            for k in range(iters):
                cmd, pos, quat = np.zeros((C * n, 6)), np.zeros((C * n, 3)), np.zeros((C * n, 4))
                for c, rot in enumerate(rotations):
                    for i in range(n):
                        shift = 0.0 if phase == "pre" else min(k, n_pull) / steps_per_m - approach_m
                        T = robot_pose(i, pre_pos[i] + pull_dir[i] * shift, rot[i]) @ Xinv[i]
                        F = franka_flange(q[c * n + i])
                        cmd[c * n + i] = np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_euler("xyz")]
                        pos[c * n + i], quat[c * n + i] = F[:3, 3], Rotation.from_matrix(F[:3, :3]).as_quat()
                v = pose_deltas(cmd, pos, quat, "ee_absolute") / np.array([MAX_LIN_DELTA] * 3 + [MAX_ROT_DELTA] * 3)
                q = q + worker.solve(q, np.zeros_like(q), v)
                m = np.minimum(q - np.tile(lo, (C, 1)), np.tile(hi, (C, 1)) - q).min(axis=1).reshape(C, n)
                if phase == "pull":
                    margins[..., 1] = np.minimum(margins[..., 1], m)
            if phase == "pre":
                margins[..., 0] = m
        return margins
    finally:
        worker.close()


def arm_open_v2(run, record):
    """open_drawer, revision 2 (A-R26.2/.3): ``arm_open`` with (1) per-env regrasps (an env re-grasping no longer
    freezes the others), (2) a hard stop at ``horizon_steps`` counted in control steps, (3) the pads re-centred on the
    bar along the closing axis before each close, (4) ``approach="fast"``: the turn made during one move to the
    front waypoint (grasp near step 120), and (5) ``orientation_choice``: the pinch turned per env to the candidate
    (CHOICE_YAWS_DEG x flip) with the largest smallest IK joint margin over pre-grasp and pull."""
    from scipy.spatial.transform import Rotation, Slerp

    g = geometry(run)
    s = run.state
    n = run.n
    out = s["out"] / np.linalg.norm(s["out"], axis=1, keepdims=True)
    along = np.array([bar_axis(out[i], s["bar"][i]) for i in range(n)])
    up = np.tile([0.0, 0.0, 1.0], (n, 1))
    pinch = Rotation.from_matrix([aligned_rotation(g["pointing"][i], g["closing"][i], -out[i], up[i])
                                  for i in range(n)])
    record["pinch"] = dict(pad_depth=g["depth"].tolist(), out=out.tolist(), along=along.tolist())

    def grip():
        return grip_point(run.state["bar"], along)

    def pointing(rot):
        return np.array([rot[i].apply(g["pointing"][i]) for i in range(n)])

    def ee_for(pads_at, rot):   # the EE target that puts the pad midpoint at ``pads_at`` in orientation ``rot``
        return pads_at - pointing(rot) * g["depth"][:, None]

    if record.get("orientation_choice"):
        cands = candidate_rotations(pinch, g["pointing"][0])
        travel = float(record.get("_travel_m", 0.3 * OPEN_DONE))
        try:
            pre = np.stack([ee_for(grip() + out * OPEN_FRONT_OUT, rot) for _, _, rot in cands])   # (C, N, 3)
            margins = np.stack([ik_rollout_margins(run, [rot], pre[c], out, travel)[0]
                                for c, (_, _, rot) in enumerate(cands)])                          # (C, N, 2)
            best = margins.min(axis=2).argmax(axis=0)
            pinch = Rotation.from_quat([cands[best[i]][2][i].as_quat() for i in range(n)])
            record["orientation"] = dict(
                candidates=[[y, f] for y, f, _ in cands], chosen=best.tolist(),
                chosen_yaw_deg=[cands[b][0] for b in best], chosen_flip=[cands[b][1] for b in best],
                margin_pre_rad=[float(margins[b, i, 0]) for i, b in enumerate(best)],
                margin_pull_rad=[float(margins[b, i, 1]) for i, b in enumerate(best)],
                fixed_margin_pre_rad=margins[0, :, 0].tolist(), fixed_margin_pull_rad=margins[0, :, 1].tolist())
        except Exception as exc:  # noqa: BLE001 - the fixed wrist stands, said so
            record["orientation"] = dict(error=f"{type(exc).__name__}: {exc}")
    horizon = record.get("horizon_steps")
    tail = GRIP_STEPS + 30 + int(FINAL_HOLD_S * CONTROL_HZ)

    def time_left():
        return horizon is None or len(run.rows) < int(horizon) - tail

    run.hold(5, "open_hand", grip=1.0)
    if record.get("approach") == "fast":
        start = run.cmd_rot
        target = ee_for(grip() + out * OPEN_FRONT_OUT, pinch) + [0.0, 0.0, OPEN_FRONT_UP]
        begin = run.cmd.copy()
        steps = 45
        for k in range(1, steps + 1):
            f = min(1.0, k / 30)
            run.cmd_rot = Rotation.from_quat([Slerp([0, 1], Rotation.from_quat(
                [start[i].as_quat(), pinch[i].as_quat()]))(f).as_quat() for i in range(n)])
            run.cmd = begin + (target - begin) * min(1.0, k / 40)
            run.step("fast_front_high")
        run.move(ee_for(grip() + out * OPEN_FRONT_OUT, pinch), "front", step=0.01, max_steps=30)
    else:
        run.move(grip() + out * OPEN_ABOVE_OUT + [0.0, 0.0, OPEN_ABOVE_UP], "above", max_steps=90)
        run.turn(pinch, "turn")
        run.move(ee_for(grip() + out * OPEN_FRONT_OUT, pinch) + [0.0, 0.0, OPEN_FRONT_UP], "front_high", max_steps=60)
        run.move(ee_for(grip() + out * OPEN_FRONT_OUT, pinch), "front", step=0.006, max_steps=80)
    point = pointing(pinch)
    active = np.ones(n, bool)
    for _ in range(int(0.10 / APPROACH_STEP)):
        ahead = np.einsum("ij,ij->i", pad_midpoint(run) - grip(), out)
        active &= (ahead > 0.0) & (run.state["main_force"] < TOUCH_N)
        if not active.any():
            break
        run.cmd = np.where(active[:, None], run.cmd + point * APPROACH_STEP, run.cmd)
        run.step("approach")
    record["approach"] = dict(pads_minus_bar_along_out=np.einsum(
        "ij,ij->i", pad_midpoint(run) - grip(), out).tolist(), touched=(run.state["main_force"] >= TOUCH_N).tolist(),
        mode=record.get("approach", "standard"))

    def closing_world():
        return np.array([pinch[i].apply(g["closing"][i]) for i in range(n)])

    def recentre(which):    # the pads' midpoint onto the bar along the closing axis, before a close
        c = closing_world()
        off = np.einsum("ij,ij->i", run.state["bar"] - pad_midpoint(run), c)
        run.cmd = np.where(which[:, None], run.cmd + c * off[:, None], run.cmd)
        return off

    record["recentre_m"] = recentre(np.ones(n, bool)).tolist()
    run.hold(4, "recentre")
    run.hold(GRIP_STEPS, "close", grip=-1.0)
    held = pinch_holds(run)
    record["pinch_held"] = held.tolist()
    record["first_close_one_pad"] = (np.asarray(run.state["finger_force"], float).reshape(n, -1).min(axis=1)
                                     <= 0.0).tolist()
    hold = run.cmd - run.state["bar"]
    speed = np.broadcast_to(np.asarray(record_speed(record), float), (n,)).copy()
    ref = run.cmd.copy()
    state = np.where(held, 0, 4)            # 0 pull, 1 open, 2 back onto the bar, 3 close, 4 stopped
    phase_k = np.zeros(n, int)
    slips = np.zeros(n, int)
    pad_slip = np.zeros(n)
    grip_cmd = np.full(n, -1.0)
    while (state < 4).any() and time_left():
        pull = state == 0
        ref = np.where(pull[:, None], ref + out * (speed[:, None] / CONTROL_HZ), ref)
        cmd = np.where(pull[:, None], speed_command(ref, run.state["bar"], hold, out, PULL_LEAD_MAX), run.cmd)
        back = state == 2
        to_bar = run.state["bar"] + hold - cmd
        dist = np.linalg.norm(to_bar, axis=1, keepdims=True)
        cmd = np.where(back[:, None], cmd + to_bar * np.minimum(1.0, 0.005 / np.maximum(dist, 1e-9)), cmd)
        run.cmd = cmd
        run.grip = np.where(state == 1, 1.0, np.where(state == 2, 1.0, grip_cmd))
        run.step("pull")
        phase_k += 1
        done = pull & (run.state["openness"] >= OPEN_DONE)
        state = np.where(done, 4, state)
        pull = state == 0
        slide = np.einsum("ij,ij->i", np.asarray(run.obs.ee_pos, float) - run.state["bar"] - hold, out)
        pad_slip = np.maximum(pad_slip, np.where(pull, slide, 0.0))
        lost = pull & ~pinch_holds(run)
        slips += lost
        state = np.where(lost & (slips > REGRASPS), 4, np.where(lost, 1, state))
        phase_k = np.where(lost, 0, phase_k)
        nxt = ((state == 1) & (phase_k >= REGRASP_OPEN)) | \
              ((state == 2) & ((phase_k >= REGRASP_MOVE) | (np.linalg.norm(run.cmd - run.state["bar"] - hold, axis=1)
                                                              < 1e-3)))
        if nxt.any():
            entering_close = nxt & (state == 2)
            if entering_close.any():
                recentre(entering_close)
            state = np.where(nxt, state + 1, state)
            phase_k = np.where(nxt, 0, phase_k)
        closed = (state == 3) & (phase_k >= REGRASP_CLOSE)
        if closed.any():
            ref = np.where(closed[:, None], run.state["bar"] + hold, ref)
            state = np.where(closed, 0, state)
            phase_k = np.where(closed, 0, phase_k)
    record["slips"] = slips.tolist()
    record["pad_slip_m"] = pad_slip.tolist()
    record["stopped_by_horizon"] = (state < 4).tolist()
    run.grip = np.full(n, -1.0)
    run.hold(GRIP_STEPS, "release", grip=1.0)
    run.move(run.cmd + out * OPEN_RETREAT_OUT + [0.0, 0.0, RETREAT_UP], "retreat", max_steps=30)


def arm_close(run, record):
    s = run.state
    out = s["out"] / np.linalg.norm(s["out"], axis=1, keepdims=True)
    along = np.array([bar_axis(out[i], s["bar"][i]) for i in range(run.n)])
    record["push_geometry"] = dict(out=out.tolist(), along=along.tolist())

    def face():        # the drawer face beside the bar's outer end, below the bar's line
        return push_face(run.state["bar"], out, along)

    run.hold(GRIP_STEPS, "close_hand", grip=-1.0)
    g = geometry(run)
    tips = (pad_midpoint(run) - np.asarray(run.obs.ee_pos, float))      # fingers down: EE -> pads, env frame
    run.move(face() + out * CLOSE_FRONT_OUT - tips + [0.0, 0.0, CLOSE_FRONT_UP], "above", max_steps=90)
    run.move(face() + out * CLOSE_FRONT_OUT - tips, "front", step=0.006, max_steps=60)
    record["push_start_err"] = np.linalg.norm(pad_midpoint(run) - face() - out * CLOSE_FRONT_OUT, axis=1).tolist()
    record["pad_depth"] = g["depth"].tolist()
    hold = run.cmd - face()
    speed = record_speed(record)
    profile = record.get("_profile")
    ref = run.cmd.copy()
    pushing = np.ones(run.n, bool)
    budget = stroke_budget(run, record, pull_steps(min(float(np.min(speed)), profile["net_speed_mps"]) if profile
                                                   else float(np.min(speed))))
    for k in range(budget):
        if not pushing.any():
            break
        ref = np.where(pushing[:, None], ref - out * (_column(profile_speed(profile, k, speed)) / CONTROL_HZ), ref)
        run.cmd = np.where(pushing[:, None], speed_command(ref, face(), hold, -out, PUSH_LEAD_MAX), run.cmd)
        run.step("push")
        pushing &= run.state["openness"] > CLOSE_DONE
    run.move(run.cmd + out * CLOSE_RETREAT_OUT + [0.0, 0.0, RETREAT_UP], "retreat", max_steps=30)


def credit_policy(run, policy, rng, record):
    s = run.state
    out = s["out"] / np.linalg.norm(s["out"], axis=1, keepdims=True)
    along = np.array([bar_axis(out[i], s["bar"][i]) for i in range(run.n)])
    steps = int(20 * CONTROL_HZ)
    if policy == "hold":
        run.hold(steps, "hold", grip=1.0)
    elif policy == "noise":
        from scipy.spatial.transform import Rotation

        for _ in range(steps):
            run.cmd = run.pos0 + rng.normal(0.0, 0.01, (run.n, 3))
            run.cmd_rot = Rotation.from_rotvec(rng.normal(0.0, 0.05, (run.n, 3))) * run.rot0
            run.grip = rng.choice([-1.0, 1.0], run.n)
            run.step("noise")
    elif policy == "sweep":
        tips = pad_midpoint(run) - np.asarray(run.obs.ee_pos, float)
        line = run.state["bar"] - tips          # the pads on the bar's line
        run.grip = np.ones(run.n)
        run.move(line - along * 0.25 + out * 0.05 + [0, 0, 0.12], "sweep_above", max_steps=90)
        run.move(line - along * 0.25, "sweep_down", step=0.006, max_steps=60)
        run.move(line + along * 0.25, "sweep", step=0.0067, max_steps=120)      # 10 cm/s through the bar's line
        run.move(line - along * 0.25, "sweep_back", step=0.0067, max_steps=120)
        run.move(run.cmd + out * 0.08 + [0, 0, 0.12], "sweep_retreat", max_steps=40)
    elif policy == "push":
        run.hold(GRIP_STEPS, "push_close", grip=-1.0)
        tips = pad_midpoint(run) - np.asarray(run.obs.ee_pos, float)

        def face():
            return push_face(run.state["bar"], out, along)

        run.move(face() + out * 0.03 - tips + [0, 0, 0.12], "push_above", max_steps=90)
        run.move(face() + out * 0.03 - tips, "push_front", step=0.006, max_steps=60)
        start = run.cmd.copy()
        for k in range(1, int(0.35 / 0.002) + 1):             # 35 cm at 3 cm/s, tracked to the live face's line
            run.cmd = start - out * 0.002 * k
            run.step("push")
        run.move(run.cmd + out * 0.06 + [0, 0, 0.08], "push_retreat", max_steps=30)
    else:
        raise ValueError(policy)
    record["policy"] = policy


def summarize(record, run, opening) -> dict:
    "Per-env numbers of an arm / credit run from its step rows."
    rows = run.rows
    q = np.array([r["openness"] for r in rows])                  # (S, N)
    main_f = np.array([r["main_force"] for r in rows])
    finger_f = np.array([np.asarray(r["finger_force"]).reshape(run.n, -1).max(axis=1) for r in rows])
    grip_q = np.array([r["gripper_q"] for r in rows])
    margin = np.array([r["joint_margin"] for r in rows])
    div = np.array([r["divergence"] for r in rows])
    finite = np.array([r["finite"] for r in rows])
    env_c = np.array([r["env_contact"] for r in rows])
    self_c = np.array([r["self_contact"] for r in rows])
    working = np.array([t in ("pull", "push", "sweep", "noise", "hold") for t in run.tags])
    stroke = np.array([t in ("pull", "push") for t in run.tags])
    margins = np.array([r.get("joint_margins", r["joint_margin"]) for r in rows])     # (S, N, 7)
    residual = np.array([np.linalg.norm(np.asarray(r["cmd"]) - np.asarray(r["ee"]), axis=1) if "cmd" in r
                         else np.full(run.n, np.nan) for r in rows])               # (S, N)
    stages = np.asarray(run.stage_rows, bool) if run.stage_rows else None
    names = list(getattr(run.env, "stage_names", []))
    out = []
    for i in range(run.n):
        e = record["envs"][i]
        sel = working if working.any() else slice(None)
        e.update(openness_end=float(q[-1, i]), openness_max=float(q[:, i].max()), openness_min=float(q[:, i].min()),
                 peak_cabinet_force_n=float(main_f[:, i].max()), peak_pad_force_n=float(finger_f[:, i].max()),
                 gripper_q_range=[float(grip_q[sel, i].min()), float(grip_q[sel, i].max())],
                 min_joint_margin_rad=float(margin[sel, i].min()),
                 env_contact_steps=int(env_c[:, i].sum()), self_contact_steps=int(self_c[:, i].sum()),
                 diverged=bool(div[:, i].any()), nonfinite=bool((~finite[:, i]).any()),
                 done=bool(q[-1, i] > 0.95) if opening else bool(q[-1, i] < 0.05))
        e.update(stroke_detail(q[:, i], margins[:, i] if margins.ndim == 3 else None, residual[:, i], stroke,
                               None if stages is None else stages[:, i], names, opening))
        out.append(e)
    return out


#: The IK's joint-limit keep-out (rad, robot_ik_solver.MIN_DISTANCE_FROM_JOINT_LIMIT) and the band within which a
#: joint counts as held there.
IK_KEEP_OUT_RAD, KEEP_OUT_BAND_RAD = 0.3, 0.02
#: The evaluation's horizon (steps, robot_episode("DROID")["max_steps"]) a probe run is compared against.
HORIZON_STEPS = 500


def stroke_detail(openness, margins, residual, stroke, stages, names, opening) -> dict:
    """One env of an arm run over its pull / push (``stroke`` steps): the largest opening (fraction), the j4 margin
    (and the smallest joint margin, with which joint) and the EE-to-command distance over the stroke, the last
    credited stage, the step FULL was first met, and the cause of a miss: ``ik_keep_out`` (a joint held at the IK's
    keep-out while the drawer stops short), ``horizon`` (FULL after the evaluation's horizon) or ``other``."""
    o = np.asarray(openness, float)
    sel = np.asarray(stroke, bool) if np.asarray(stroke, bool).any() else np.ones(len(o), bool)
    full = np.flatnonzero(o > 0.95) if opening else np.flatnonzero(o < 0.05)
    out = dict(openness_peak=float(o.max() if opening else o.min()),
               full_step=int(full[0]) if len(full) else None,
               ee_residual_max_m=float(np.nanmax(np.asarray(residual, float)[sel])) if sel.any() else None)
    keep_out = False
    if margins is not None:
        m = np.asarray(margins, float)[sel]
        out.update(j4_margin_min_rad=float(m[:, 3].min()), joint_margin_min_rad=float(m.min()),
                   joint_margin_min_joint=int(m.min(axis=0).argmin()) + 1)
        keep_out = bool((m.min(axis=1) <= IK_KEEP_OUT_RAD + KEEP_OUT_BAND_RAD).any())
    if stages is not None and len(names):
        credited = [k for k in range(len(names)) if np.asarray(stages)[:, k].any()]
        out["last_stage"] = names[max(credited)] if credited else None
    if len(full) and full[0] < HORIZON_STEPS:
        out["miss"] = None
    elif len(full):
        out["miss"] = "horizon"         # FULL after the evaluation's 500 steps: needs a longer horizon
    else:
        out["miss"] = "ik_keep_out" if keep_out else "other"
    return out


def drop_steps(rec: dict, mode: str, keep: bool = False) -> None:
    "Credit runs drop their per-step rows unless ``--keep_steps`` (arm runs keep them): in place."
    if mode == "credit" and not keep:
        rec.pop("steps", None)


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch
    from realm.sim.presets import resolve_preset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_realm_launcher_args(parser)
    if "--sim_preset" not in parser._option_string_actions:
        add_preset_args(parser)
    parser.add_argument("--mode", choices=("force", "arm", "credit", "dump"), required=True)
    parser.add_argument("--task", choices=("open_drawer", "close_drawer"), required=True)
    parser.add_argument("--kind", default="Default")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--hobj", choices=("min", "max", "hard", "soft"), default=None)
    parser.add_argument("--pull_profile", default=None, metavar="FILE:NAME",
                        help="arm mode: replay a real DROID pull's speed profile instead of --pull_speed "
                             "(tooling/physics/drawer_pull_profiles.json:median or :fastest)")
    parser.add_argument("--pull_speed", type=float, default=PULL_SPEED,
                        help="arm mode: the target drawer speed of the pull / push (m/s); the command follows it, "
                             f"at most the lead ahead of the live grasp (default {PULL_SPEED:.4g})")
    parser.add_argument("--rev", type=int, choices=(1, 2), default=1,
                        help="arm open_drawer: 2 = per-env regrasps, hard --horizon, re-centre before closing (A-R26.2)")
    parser.add_argument("--approach", choices=("standard", "fast"), default="standard",
                        help="arm --rev 2: fast = turn during one move to the front waypoint (grasp near step 120)")
    parser.add_argument("--orientation_choice", action="store_true",
                        help="arm --rev 2: per env, the approach yaw / flip with the largest shipped-IK joint margin")
    parser.add_argument("--horizon", type=int, default=None,
                        help="arm mode: run up to this many control steps so a slow pull can still reach FULL "
                             f"(the miss is still judged at the evaluation's {HORIZON_STEPS})")
    parser.add_argument("--forces", default="30,60,120,240", help="force mode: N per env, cycled")
    parser.add_argument("--push_s", type=float, default=8.0)
    parser.add_argument("--release_s", type=float, default=10.0)
    parser.add_argument("--policies", default="hold,noise,sweep,push", help="credit mode")
    parser.add_argument("--keep_steps", action="store_true",
                        help="credit mode: keep the per-step rows in the JSON (arm mode always keeps them)")
    parser.add_argument("--contact_rows", action="store_true",
                        help="arm / credit mode: per step and env, the robot links' contacts with the drawer body "
                             "(force, axial force, point, drawer collider) and every finger collider's signed distance "
                             "to every drawer collider (tooling.physics.drawer_contacts)")
    parser.add_argument("--contact_bodies", choices=("drawer", "all"), default="drawer",
                        help="--contact_rows: contacts with the driven drawer only, or with every non-robot body (the "
                             "carcass with the engine's pieces, every drawer, the support): per contact body, piece, "
                             "face, drawer-frame point and normal, normal / tangential force; per body the closest finger")
    parser.add_argument("--finger_links", default=None,
                        help="--contact_rows: regex of the robot links whose colliders are the fingers "
                             "(default drawer_contacts.FINGER_LINKS)")
    parser.add_argument("--out", required=True)
    add_allow_gated(parser)
    args = parser.parse_args()
    allow_gated(args.allow_gated, args.task, who="drawer_probe")
    preset = resolve_preset(args.sim_preset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.mode}__{args.task}__{args.kind}" + (f"-{args.hobj}" if args.hobj else "") + \
        f"__{args.sim_preset}__s{args.seed}__n{args.num_envs}" + \
        (f"__h{args.horizon}" if args.mode == "arm" and args.horizon else "") + \
        (f"__r2{'f' if args.approach == 'fast' else ''}{'o' if args.orientation_choice else ''}"
         if args.mode == "arm" and args.rev == 2 else "") + \
        (f"__v{args.pull_speed:g}" if args.mode == "arm" and args.pull_speed != PULL_SPEED and not args.pull_profile
         else "") + (f"__p{args.pull_profile.rpartition(':')[2]}" if args.mode == "arm" and args.pull_profile else "")
    started = time.time()
    record = dict(mode=args.mode, task=args.task, kind=args.kind, hobj=args.hobj, seed=args.seed,
                  pull_speed=args.pull_speed if args.mode == "arm" else None,
                  num_envs=args.num_envs, preset=args.sim_preset, commit=os.environ.get("R15_COMMIT"), runs={})
    opening = args.task == "open_drawer"
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.environments.planner import build_plan, default_background
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup

        cfg = twin_config(args.task)
        plan = build_plan(cfg, args.kind, args.num_envs, np.random.default_rng(args.seed), seed=args.seed,
                          run_ids=list(range(args.num_envs))).to_dict()
        for spec in plan["env_specs"]:
            spec.setdefault("extras", {}).setdefault("background", default_background(cfg))
            spec["robot"]["control"] = "ee_absolute"
            main = next(o for o in spec["objects"] if o["role"] == "main")
            if args.hobj:
                main["physics"].update(hobj_factors(args.hobj))
        main0 = next(o for o in plan["env_specs"][0]["objects"] if o["role"] == "main")
        record["plan_main"] = dict(name=main0["name"], position=main0["position"], orientation=main0["orientation"],
                                   extent=main0.get("extent"), articulation=main0.get("articulation"),
                                   physics=main0.get("physics"))
        record["pose_draw"] = pose_draws(cfg, plan, args.seed)
        env = droid_env(ScenePlan.from_dict(plan), preset, CameraSetup(render=False, record=False), args.device)
        record["build_s"] = time.time() - started
        try:
            drawer = Drawer(env)
            drawer.contact = CarcassContact(env, drawer)
            record["carcass_contact"] = dict(measured=drawer.contact.view is not None, reason=drawer.contact.reason,
                                             paths=getattr(drawer.contact, "paths", None))
            record["drawer"] = [dict(body=g["body"], bar_in_body=g["bar"].tolist(), bar_size=g["bar_size"],
                                     axis_in_body=g["axis"].tolist(), range_m=[g["lower_m"], g["upper_m"]])
                                for g in drawer.geo[:1]]
            record["engine_joint"] = engine_joint(drawer)
            record["cabinet_pose"] = cabinet_pose(env, drawer)
            probe = None
            if args.contact_rows and args.mode in ("arm", "credit"):
                from tooling.physics.drawer_contacts import FINGER_LINKS, ContactProbe

                probe = ContactProbe(env, drawer, args.finger_links or FINGER_LINKS, bodies=args.contact_bodies)
                record["contact_geometry"] = probe.header()
            runs = args.policies.split(",") if args.mode == "credit" else [args.mode]
            for name in runs:
                rec = dict(pull_speed=args.pull_speed) if args.mode == "arm" else {}
                if args.mode == "arm" and args.horizon:
                    rec["horizon_steps"] = args.horizon
                if args.mode == "arm" and args.rev == 2:
                    rec.update(rev=2, approach=args.approach, orientation_choice=bool(args.orientation_choice))
                if args.mode == "arm" and args.pull_profile:
                    rec["_profile"] = load_profile(args.pull_profile)
                    rec["pull_profile"] = {k: v for k, v in rec["_profile"].items() if k != "speeds_mps"}
                try:
                    run = Run(env, drawer)
                    run.extra = probe
                    rec["reset"] = dict(openness=run.state["openness"].tolist(), bar=run.state["bar"].tolist(),
                                        out=run.state["out"].tolist(), ee=run.pos0.tolist())
                    if args.mode == "dump":
                        rec["envs"] = pose_dump(env, drawer, run, opening)
                        rec["engine_views"] = engine_views(env, drawer)
                        rec["touch"] = touch_test(run, opening)
                    elif args.mode == "force":
                        run_force(run, args, rec, opening)
                    else:
                        if args.mode == "arm":
                            (arm_open_v2 if opening and rec.get("rev") == 2 else
                             arm_open if opening else arm_close)(run, rec)
                        else:
                            credit_policy(run, name, np.random.default_rng(args.seed), rec)
                        run.finish(FINAL_HOLD_S * CONTROL_HZ)
                        rec.update(run.record())
                        rec["envs"] = summarize(rec, run, opening)
                        rec.pop("_profile", None)
                        drop_steps(rec, args.mode, args.keep_steps)
                except Exception as exc:  # noqa: BLE001 - a failed run is a result
                    traceback.print_exc()
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                    rec.pop("_profile", None)
                record["runs"][name] = rec
                print(f"R15A {stem} {name} {'error' if 'error' in rec else 'ok'}", flush=True)
                (out / f"{stem}.json").write_text(json.dumps(record, default=_json))
        finally:
            record["wall_s"] = time.time() - started
            if "carcass_contact" in record and drawer.contact is not None:
                record["carcass_contact"]["error"] = drawer.contact.error
            if "contact_geometry" in record and probe is not None:
                record["contact_geometry"]["error"] = probe.error
            (out / f"{stem}.json").write_text(json.dumps(record, default=_json))
            env.close()
    sys.stdout.flush()
    os._exit(0)


def pose_draws(cfg, plan: dict, seed: int) -> list:
    """Per env: the main object's planned pose against the Default plan's (env 0, same seed): xyz offset (m) and yaw
    offset (deg, about z). VB-POSE's draw, read off the plan; zero for a setting that does not move the main."""
    from realm.environments.planner import build_plan

    ref = next(o for o in build_plan(cfg, "Default", 1, np.random.default_rng(seed), seed=seed, run_ids=[0])
               .to_dict()["env_specs"][0]["objects"] if o["role"] == "main")
    return [pose_offset(ref, next(o for o in spec["objects"] if o["role"] == "main")) for spec in plan["env_specs"]]


def pose_offset(ref: dict, main: dict) -> dict:
    "``main``'s position minus ``ref``'s (m) and its yaw relative to ``ref``'s (deg, wrapped to [-180, 180))."
    from scipy.spatial.transform import Rotation

    d = np.asarray(main["position"], float) - np.asarray(ref["position"], float)
    rel = Rotation.from_quat(main["orientation"]) * Rotation.from_quat(ref["orientation"]).inv()
    yaw = float(np.degrees(rel.as_euler("ZYX")[0]))
    return dict(dxyz=d.tolist(), dyaw_deg=(yaw + 180.0) % 360.0 - 180.0)


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return str(value)


def pose_dump(env, drawer, run, opening: bool) -> list:
    """A-R23.1, per env after reset (no control step): the plan against the engine. The cabinet's root pose, every
    drawer joint's position and its handle's world pose (physics view and USD prim), the plan's handle, and the
    probe's target (open: the pads' grip point and the approach's EE target; close: the push face). Env frame."""
    from pxr import Gf, Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    from tooling.physics import reference_rollouts as rr

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    origins = np.asarray(env._origins, float)
    g = geometry(run)
    s = run.state
    out_dir = s["out"] / np.linalg.norm(s["out"], axis=1, keepdims=True)
    rows = []
    for i, (hd, geo, b, j) in enumerate(zip(drawer.handles, drawer.geo, drawer.body_ids, drawer.joint_ids)):
        spec = env.plan.env_specs[i]
        main = spec.main_object()
        data = hd.asset.data
        o = origins[i]
        row = dict(env=i, key=hd.key, inst=int(hd.inst), prim_path=str(hd.asset.cfg.prim_path),
                   origin=o.tolist(), instruction=spec.instruction,
                   plan=dict(position=list(main.position), orientation=list(main.orientation),
                             joint=main.articulation["joint"], init_openness=main.articulation.get("init_openness"),
                             joints_by_location=main.articulation.get("joints_by_location")),
                   engine=dict(root_pos=(_np(data.root_pos_w)[hd.inst] - o).tolist(),
                               root_quat=_np(data.root_quat_w)[hd.inst].tolist(),
                               joint_names=list(hd.asset.joint_names),
                               joint_pos=_np(data.joint_pos)[hd.inst].tolist(),
                               driven_joint=hd.asset.joint_names[j], driven_joint_id=int(j), bar_body=geo["body"]))
        for name in ("joint_vel_limits", "joint_damping", "joint_stiffness", "joint_friction_coeff"):
            try:
                row["engine"][name] = _np(getattr(data, name))[hd.inst].tolist()
            except Exception as exc:  # noqa: BLE001
                row["engine"][name] = f"error: {type(exc).__name__}: {exc}"
        row["root_pos_minus_plan"] = (np.asarray(row["engine"]["root_pos"]) - np.asarray(main.position)).tolist()
        handles = {}
        table = dict(main.articulation.get("joints_by_location") or {})
        if main.articulation["joint"] not in table.values():
            table["driven"] = main.articulation["joint"]
        for loc, joint in table.items():
            try:
                gj = bar_in_body(main.usd_path, joint)
                ids, _ = hd.asset.find_bodies([gj["body"]])
                if not ids:
                    ids, _ = hd.asset.find_bodies([f".*{gj['body']}"])
                k = int(ids[0])
                pos = _np(data.body_link_pos_w)[hd.inst, k]
                quat = _np(data.body_link_quat_w)[hd.inst, k]
                bar = pos - o + Rotation.from_quat(quat).apply(gj["bar"])
                entry = dict(joint=joint, body=gj["body"], body_pos=(pos - o).tolist(), body_quat=quat.tolist(),
                             bar=bar.tolist())
                body_path = f"{_env_prim(hd, i)}/{gj['body']}"
                prim = stage.GetPrimAtPath(body_path)
                if prim and prim.IsValid():
                    m = Gf.Matrix4d(cache.GetLocalToWorldTransform(prim)).RemoveScaleShear()
                    t = np.asarray(m.ExtractTranslation(), float)
                    entry["usd_body_pos"] = (t - o).tolist()
                    entry["usd_minus_physics_m"] = float(np.linalg.norm(t - pos))
                else:
                    entry["usd_body_pos"] = f"no prim at {body_path}"
                handles[loc] = entry
            except Exception as exc:  # noqa: BLE001 - a failed read is a result
                handles[loc] = f"error: {type(exc).__name__}: {exc}"
        row["handles"] = handles
        try:
            planned = rr.planned_handle(main)
            row["plan_handle"] = {k: np.asarray(v).tolist() if not isinstance(v, (int, float, str)) else v
                                  for k, v in planned.items()}
            row["bar_minus_plan_m"] = (np.asarray(s["bar"][i]) - np.asarray(planned["bar"], float)).tolist()
        except Exception as exc:  # noqa: BLE001
            row["plan_handle"] = f"error: {type(exc).__name__}: {exc}"
        along = bar_axis(out_dir[i], s["bar"][i])
        target = dict(bar=np.asarray(s["bar"][i]).tolist(), out=out_dir[i].tolist(), along=along.tolist(),
                      openness=float(s["openness"][i]), q=float(s["q"][i]))
        if opening:
            grip = grip_point(s["bar"][i], along)
            target.update(grip=grip.tolist(), ee_at_grip=(grip + out_dir[i] * g["depth"][i]).tolist(),
                          pad_depth=float(g["depth"][i]))
        else:
            target["push_face"] = push_face(s["bar"][i], out_dir[i], along).tolist()
        row["probe_target"] = target
        row["raycast"] = bar_raycast(np.asarray(s["bar"][i]) + o, out_dir[i])
        row["robot"] = dict(root_pos=(_np(env.h.robot.data.root_pos_w)[i] - o).tolist(),
                            root_quat=_np(env.h.robot.data.root_quat_w)[i].tolist(),
                            plan_position=list(spec.robot.position), ee=np.asarray(run.pos0[i]).tolist())
        rows.append(row)
    if rows:
        rows[0]["collision_groups"] = collision_groups(stage)
    return rows


#: The touch test (A-R25.1): the closed hand pressed this far past each surface (m), in steps of TOUCH_STEP_M.
TOUCH_DEPTH_M, TOUCH_STEP_M = 0.03, 0.003


def touch_test(run, opening: bool) -> dict:
    """Engine truth of the robot-cabinet collision, per env: the closed hand's tips pressed TOUCH_DEPTH_M past
    (1) the driven drawer's front beside the bar (along -out) and (2) the cabinet's top (down, the carcass), from
    5 cm off. A surface that collides stops the tips (penetration ~0, force > 0); one that does not lets them reach
    the command (penetration ~TOUCH_DEPTH_M, force 0). ``penetration_m``: how far past the surface the tips got."""
    s = run.state
    out = s["out"] / np.linalg.norm(s["out"], axis=1, keepdims=True)
    along = np.array([bar_axis(out[i], s["bar"][i]) for i in range(run.n)])
    up = np.array([0.0, 0.0, 1.0])
    run.hold(GRIP_STEPS, "touch_close", grip=-1.0)
    tips = pad_midpoint(run) - np.asarray(run.obs.ee_pos, float)
    result = {}
    specs = run.env.plan.env_specs
    top = np.array([np.asarray(sp.main_object().position, float) + up * float(sp.main_object().extent[2]) / 2
                    for sp in specs])
    face = push_face(s["bar"], out, along) if opening else None
    surfaces = [("top", top + along * 0.0, -np.tile(up, (run.n, 1)))]
    if opening:
        surfaces.insert(0, ("drawer_front", face, -out))
    for name, point, inward in surfaces:
        run.move(point - inward * 0.05 - tips + up * 0.10, f"touch_{name}_above", max_steps=90)
        run.move(point - inward * 0.05 - tips, f"touch_{name}_off", step=0.006, max_steps=60)
        peak_f = np.zeros(run.n)
        for _ in range(int((0.05 + TOUCH_DEPTH_M) / TOUCH_STEP_M) + 15):
            run.cmd = run.cmd + inward * TOUCH_STEP_M * (np.einsum("ij,ij->i", run.cmd + tips - point, inward)
                                                        < TOUCH_DEPTH_M)[:, None]
            run.step(f"touch_{name}")
            peak_f = np.maximum(peak_f, np.asarray(run.state["main_force"], float))
        reached = np.einsum("ij,ij->i", pad_midpoint(run) - point, inward)
        result[name] = dict(point=point.tolist(), penetration_m=reached.tolist(), peak_main_force_n=peak_f.tolist(),
                            ee_residual_m=np.linalg.norm(run.cmd - np.asarray(run.obs.ee_pos, float), axis=1).tolist())
        run.move(run.cmd - inward * 0.08 + up * 0.08, f"touch_{name}_back", max_steps=40)
    return result


def engine_views(env, drawer) -> list:
    """Per drawer prototype (asset view): PhysX tensor-view counts, per-instance shape contact / rest offsets and
    the articulation's self-collision flag on the USD of each env's robot; failures recorded, never raised."""
    out = []
    seen = set()
    for i, hd in enumerate(drawer.handles):
        if id(hd.asset) in seen:
            continue
        seen.add(id(hd.asset))
        row = dict(key=hd.key, prim_path=str(hd.asset.cfg.prim_path))
        view = getattr(hd.asset, "root_view", None) or getattr(hd.asset, "_root_physx_view", None)
        for name in ("count", "max_shapes", "max_links", "prim_paths"):
            try:
                v = getattr(view, name)
                row[name] = list(map(str, v)) if name == "prim_paths" else int(v)
            except Exception as exc:  # noqa: BLE001
                row[name] = f"error: {type(exc).__name__}: {exc}"
        for name in ("get_contact_offsets", "get_rest_offsets"):
            try:
                row[name] = np.round(_np(getattr(view, name)()), 5).tolist()
            except Exception as exc:  # noqa: BLE001
                row[name] = f"error: {type(exc).__name__}: {exc}"
        out.append(row)
    try:
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        flags = []
        for i in range(env.num_envs):
            prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot")
            attr = prim.GetAttribute("physxArticulation:enabledSelfCollisions") if prim else None
            flags.append(None if not attr else attr.Get())
        out.append(dict(robot_self_collision=flags))
    except Exception as exc:  # noqa: BLE001
        out.append(dict(robot_self_collision=f"error: {type(exc).__name__}: {exc}"))
    return out


def bar_raycast(bar_world, out, standoff: float = 0.10) -> list:
    """PhysX scene query (engine truth, not the USD): every collider hit by a ray from ``standoff`` in front of the bar
    back through it along -``out``; (prim path, distance m). An env whose bar has no collider shows no handle hit."""
    try:
        from omni.physx import get_physx_scene_query_interface

        hits = []

        def report(hit):
            hits.append([str(hit.collision), round(float(hit.distance), 4)])
            return True

        origin = np.asarray(bar_world, float) + np.asarray(out, float) * standoff
        get_physx_scene_query_interface().raycast_all(tuple(map(float, origin)), tuple(map(float, -np.asarray(out))),
                                                      2 * standoff, report)
        return sorted(hits, key=lambda h: h[1])
    except Exception as exc:  # noqa: BLE001
        return [f"error: {type(exc).__name__}: {exc}"]


def collision_groups(stage) -> list:
    "Every UsdPhysics.CollisionGroup on the stage: path, its filtered groups and its collection's include targets."
    from pxr import Usd, UsdPhysics

    out = []
    try:
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.CollisionGroup):
                continue
            group = UsdPhysics.CollisionGroup(prim)
            includes = Usd.CollectionAPI.Get(prim, "colliders").GetIncludesRel().GetTargets()
            out.append(dict(path=str(prim.GetPath()),
                            filtered=[str(t) for t in group.GetFilteredGroupsRel().GetTargets()],
                            includes=[str(t) for t in includes][:40], n_includes=len(includes)))
    except Exception as exc:  # noqa: BLE001
        out.append(f"error: {type(exc).__name__}: {exc}")
    return out


def _env_prim(hd, i: int) -> str:
    "The object's prim in env ``i`` from its view's prim-path expression (``{ENV_REGEX_NS}`` or env_.*)."
    path = str(hd.asset.cfg.prim_path)
    for token in ("{ENV_REGEX_NS}", "/World/envs/env_[^/]+", "/World/envs/env_.*"):
        if token in path:
            return path.replace(token, f"/World/envs/env_{i}")
    return path


def engine_joint(drawer) -> dict:
    "The driven joint as the engine delivers it (env 0): limits, velocity and effort limits, stiffness, damping, friction."
    hd, j = drawer.handles[0], drawer.joint_ids[0]
    data = hd.asset.data
    out = {}
    for name in ("joint_pos_limits", "joint_vel_limits", "joint_effort_limits", "joint_stiffness", "joint_damping",
                 "joint_friction_coeff", "joint_armature"):
        try:
            out[name] = _np(getattr(data, name))[hd.inst, j].tolist()
        except Exception as exc:  # noqa: BLE001
            out[name] = f"error: {type(exc).__name__}: {exc}"
    try:
        out["drawer_body_mass"] = float(_np(data.body_mass)[hd.inst, drawer.body_ids[0]])
    except Exception as exc:  # noqa: BLE001
        out["drawer_body_mass"] = f"error: {exc}"
    return out


def cabinet_pose(env, drawer) -> dict:
    """A-R1 item 7: the cabinet the twin builder produced against its plan (env 0): engine root pose, the engine's
    collider bounds of the cabinet against the plan's AABB, and the support's top under it."""
    from tooling.physics.twin_engines import ENGINES

    hd = drawer.handles[0]
    spec = env.plan.env_specs[0]
    main = spec.main_object()
    origin = env._origins[0]
    out = dict(root_pos=(_np(hd.asset.data.root_pos_w)[hd.inst] - origin).tolist(),
               root_quat=_np(hd.asset.data.root_quat_w)[hd.inst].tolist(),
               plan_position=list(main.position), plan_orientation=list(main.orientation),
               plan_extent=list(main.extent))
    try:
        eng = ENGINES.get(env.preset.name.split("+")[0], ENGINES[env.preset.physics_family])(env)
        try:
            sh = eng.shapes()
        finally:
            eng.close()
        key = hd.asset.cfg.prim_path.rsplit("/", 1)[-1]
        labels, lower, upper = list(sh["labels"]), np.asarray(sh["lower"]), np.asarray(sh["upper"])
        sel = [k for k, lab in enumerate(labels) if lab.startswith(f"/World/envs/env_0/{key}")]
        if sel:
            lo, hi = lower[sel].min(0) - origin, upper[sel].max(0) - origin
            out.update(engine_bounds=[lo.tolist(), hi.tolist()], engine_centre=((lo + hi) / 2).tolist(),
                       centre_minus_plan=((lo + hi) / 2 - np.asarray(main.position)).tolist())
        support = next((o for o in spec.objects if o.role == "surface"), None)
        if support is not None:
            out["support_top"] = float(support.position[2] + support.height / 2)
            if sel:
                out["cabinet_bottom_minus_support_top"] = float(lo[2] - out["support_top"])
    except Exception as exc:  # noqa: BLE001
        out["bounds_error"] = f"{type(exc).__name__}: {exc}"
    return out


def run_force(run, args, rec, opening):
    "R1.3: the force along the axis, held at the limit, released; per env summary and the openness traces."
    forces = [float(f) for f in args.forces.split(",")]
    level = np.array([forces[i % len(forces)] for i in range(run.n)])
    out = run.state["out"] / np.linalg.norm(run.state["out"], axis=1, keepdims=True)
    push = int(args.push_s * CONTROL_HZ)
    hold = int(1.0 * CONTROL_HZ)
    release = int(args.release_s * CONTROL_HZ)
    rows_q, rows_o = [run.state["q"].copy()], [run.state["openness"].copy()]
    rows_c = [np.asarray(run.state["carcass_force"], float).copy()]
    run.drawer.push(out * (level if opening else -level)[:, None])
    for k in range(push + hold):
        run.step("push" if k < push else "hold_force")
        rows_q.append(run.state["q"].copy())
        rows_o.append(run.state["openness"].copy())
        rows_c.append(np.asarray(run.state["carcass_force"], float).copy())
    run.drawer.push(None)
    for _ in range(release):
        run.step("released")
        rows_q.append(run.state["q"].copy())
        rows_o.append(run.state["openness"].copy())
        rows_c.append(np.asarray(run.state["carcass_force"], float).copy())
    q, o, c = np.array(rows_q), np.array(rows_o), np.array(rows_c)
    names = list(run.env.stage_names)
    stages = np.stack(run.stage_rows)
    success = np.stack(run.success_rows)
    envs = []
    for i in range(run.n):
        geo = run.drawer.geo[i]
        s = force_summary(q[:, i], o[:, i], 1.0 / CONTROL_HZ, geo["lower_m"], geo["upper_m"], push, hold, opening)
        stage_end = {name: bool(stages[push + hold - 1, i, k]) for k, name in enumerate(names)}
        s.update(carcass_contact(c[:, i], push, hold))
        s.update(force_n=float(level[i]), credited=credited(stages[:, i], names), stages_at_release=stage_end,
                 full_held_with_force=bool(o[push + 1:push + hold + 1, i].min() > 0.95) if opening
                 else bool(o[push + 1:push + hold + 1, i].max() < 0.05),
                 success_any=bool(success[:, i].any()),
                 thresholds_in_order=in_order(s["crossings"]),
                 diverged=bool(np.array([r["divergence"][i] for r in run.rows]).any()),
                 nonfinite=bool(not np.isfinite(q[:, i]).all()))
        envs.append(s)
    rec.update(stage_names=names, envs=envs, q=q.tolist(), steps_push=push, steps_hold=hold, steps_release=release)


if __name__ == "__main__":
    main()
