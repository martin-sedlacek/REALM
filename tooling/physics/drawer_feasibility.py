"""H6a / R1.3-R1.5 host half: closed-form drawer feasibility from declared data, before any GPU probe.

    uv run --with usd-core==26.11 python -m tooling.physics.drawer_feasibility --out wiki/r15/drawer-feasibility.md

For both drawer twins, every ready setting, seeds 1234 and 2026 (rollouts 0..N-1 of one generator, as the probes plan
them), and the B-HOBJ end points of the drawer probe (``drawer_probe.hobj_factors``):

* **Resistance** of the driven drawer: viscous ``c v`` with ``c`` the task joint's damping (REALM's twin config,
  ``articulation.damping``, the implicit actuator's gain: the asset authors no drive gain) times ``damping_scale``,
  capped at the joint's velocity limit (the asset's ``physxJoint:maxJointVelocity``) times ``max_velocity_scale``;
  Coulomb joint friction on PhysX: the asset's coefficient times the joint's constraint force (the drawer's weight
  at the default density, ``plan_masses.yaml`` solid volume x 1000 kg/m^3) times ``friction_scale``. Newton's
  importer maps no ``physxJoint:jointFriction`` (newton 1.9 ``_src/usd/schemas.py:356-360``): 0 there, so the PhysX
  row is the conservative one.
* **What the gripper transmits** (``open_drawer``, a pinch on the bar, pull along the fingers: friction only): the
  pads' normal force from the finger drive (``droid.yaml`` ``gripper_drive``: 17 N m/rad to the closed target, capped
  at 4 N m) at the finger angle where the pads meet the bar's collider thickness (the Robotiq points of the occupancy
  model, calibrated to the 2F-85's 85 mm open), times the measured pads-per-N-m transmission (16-17.5,
  Simulation-Truth hand probe), times the pad friction (1.0 under ``max`` combine: at least 1.0).
* **What the arm transmits** along the pull / push: DROID's impedance law at steady state
  (``droid_control.impedance_effort``) for the controller's largest per-step EE error ``MAX_LIN_DELTA`` and for the
  probe's bounded lead (``drawer_probe.PULL_LEAD_MAX`` / ``PUSH_LEAD_MAX``): joint error ``J+ dx`` (clipped at the
  IK's 0.2 rad per joint), torque ``(J^T Kx J + Kq) e`` clipped at the effort limits, force ``J^T+ tau`` along the
  axis; the smallest over the pull poses of the R5.3 script solved on the Panda DH model (``tests/fakes/franka.py``).
* **Steady speed** ``v = min(cap, (F - F_friction) / c)`` with ``F`` the smaller of grip and arm for the pull, the
  arm for the push; the time for the stroke to each threshold (``JOINT_STAGE_THRESHOLDS`` of the 0.3 m range), and
  the steps of the whole script at 15 Hz with the pull / push at that speed and the final hold, against the 500-step
  horizon.
* **Reach**: every command of the script solved on the DH model: position / angle error and the smallest joint-limit
  margin (and which joint), overall and over the pull / push.

Module scope: numpy only; the cabinet's facts come from its USD with pxr (``--stand-in`` uses the host stand-ins of
``tests/test_reference_rollouts.py`` instead).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from realm.assets.mass_rule import CLASSES  # noqa: E402
from tooling.physics import drawer_probe as dp  # noqa: E402

TASKS = ("open_drawer", "close_drawer")
SEEDS = (1234, 2026)
ROLLOUTS = 8
GRAVITY = 9.81
CONTROL_HZ = dp.CONTROL_HZ
#: The cabinet's drawer joint as authored (custom_assets/impact_drawer/usd/cabinet.usd): read with pxr when present.
CAP_M_S, JOINT_FRICTION, RANGE_M = 0.1, 1.0, 0.3
#: The drawer body's solid volume (realm/config/objects/plan_masses.yaml impact_drawer) and the density the mass rule
#: gives an articulated link with no authored mass (``mass_rule.decide_articulated_body``: the drawer hint is wood).
DRAWER_SOLID_M3, DRAWER_DENSITY = 0.0004595, CLASSES["wood"][0]
#: The handle bar's collider (``collider_guide``) along the closing direction of the pinch (m).
BAR_COLLIDER_M = 0.02
#: DROID's Robotiq drive (realm/robots/definitions/droid.yaml gripper_drive) and its closed target (rad).
GRIP_KP, GRIP_EFFORT, GRIP_CLOSED = 17.0, 4.0, 0.7853982
#: Pad normal force (total) per N m of drive torque, measured (wiki/Simulation-Truth.md, hand probe, both engines).
PADS_PER_NM = (16.0, 17.5)
#: Pad friction (pads 1.0, combine ``max`` on both engines: the drawer's material can only raise it).
PAD_MU = 1.0
#: The 2F-85's stroke: the occupancy model's finger points are this far apart beyond the pads' aperture.
APERTURE_OPEN_M = 0.085
#: Joint-stage thresholds (openness) and the probe's final hold (steps).
OPEN_STAGES = (("SMALL", 0.125), ("LARGE", 0.65), ("FULL", 0.95))
CLOSE_STAGES = (("SMALL", 0.875), ("LARGE", 0.35), ("FULL", 0.05))
HOBJ_ENDS = ("min", "max", "hard", "soft")


# ------------------------------------------------------------------------------------------------
# closed forms (host-testable)
# ------------------------------------------------------------------------------------------------
def pinch_angle(width_m: float, aperture) -> float:
    """The finger joint angle where the pads meet a ``width_m`` object: ``aperture(q)`` (m) interpolated, decreasing."""
    qs = np.linspace(0.0, GRIP_CLOSED, 64)
    ap = np.array([aperture(q) for q in qs])
    if width_m >= ap[0]:
        return 0.0
    if width_m <= ap[-1]:
        return GRIP_CLOSED
    return float(np.interp(width_m, ap[::-1], qs[::-1]))


def pad_force(q_contact: float, kp=GRIP_KP, effort=GRIP_EFFORT, per_nm=PADS_PER_NM) -> tuple:
    "(drive torque N m, (low, high) total pad normal force N) of the blocked drive at ``q_contact``."
    torque = min(effort, kp * max(0.0, GRIP_CLOSED - q_contact))
    return torque, (per_nm[0] * torque, per_nm[1] * torque)


def resistance(factors: dict, damping=1000.0, cap=CAP_M_S, coeff=JOINT_FRICTION, mass_kg=None) -> dict:
    "The drawer's damping (N s/m), velocity cap (m/s), Coulomb friction on PhysX (N) and the force at the cap (N)."
    mass = DRAWER_SOLID_M3 * DRAWER_DENSITY if mass_kg is None else mass_kg
    c = damping * factors.get("damping_scale", 1.0)
    v_cap = cap * factors.get("max_velocity_scale", 1.0)
    fric = coeff * factors.get("friction_scale", 1.0) * mass * factors.get("mass_scale", 1.0) * GRAVITY
    return dict(c=c, cap=v_cap, friction_physx=fric, friction_newton=0.0, force_at_cap=c * v_cap + fric)


def steady_speed(force: float, res: dict, engine: str = "physx") -> float:
    "Steady drawer speed (m/s) under a constant ``force`` along the axis: viscous balance, at most the cap."
    excess = force - res[f"friction_{engine}"]
    return 0.0 if excess <= 0 else min(res["cap"], excess / res["c"])


def stroke_m(task: str, stage: str, start_openness: float, range_m=RANGE_M) -> float:
    "Travel (m) from the planned openness to the stage threshold."
    table = dict(OPEN_STAGES if task == "open_drawer" else CLOSE_STAGES)
    return abs(table[stage] - start_openness) * range_m


def steps_for(distance_m: float, speed: float) -> float:
    return math.inf if speed <= 0 else distance_m / speed * CONTROL_HZ


def arm_force(jac, direction, dx: float, kq, kx, limits, max_joint_delta=0.2) -> float:
    """Steady force (N) the DROID impedance law applies along ``direction`` when the EE is held ``dx`` short of its
    target (orientation held): ``e = J+ [dx u, 0]`` clipped at ``max_joint_delta`` per joint, ``tau = (J^T Kx J + Kq)
    e`` clipped at ``limits``, ``F = (J J^T)^-1 J tau``."""
    jac = np.asarray(jac, float)
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    twist = np.r_[u * dx, 0.0, 0.0, 0.0]
    e = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), twist)
    e *= min(1.0, max_joint_delta / max(np.abs(e).max(), 1e-12))
    tau = (jac.T @ (np.asarray(kx, float)[:, None] * jac) + np.diag(kq)) @ e
    tau = np.clip(tau, -np.asarray(limits, float), np.asarray(limits, float))
    wrench = np.linalg.solve(jac @ jac.T + 1e-9 * np.eye(6), jac @ tau)
    return float(wrench[:3] @ u)


# ------------------------------------------------------------------------------------------------
# the plans
# ------------------------------------------------------------------------------------------------
def aperture_model():
    "aperture(q) (m) of DROID's Robotiq from the occupancy model's finger points, 85 mm open."
    from scipy.spatial.transform import Rotation

    from realm.robots import occupancy
    from realm.robots.definition import load_definition

    d = load_definition("droid")
    model = occupancy.load(occupancy.droid_occupancy_name(d))

    def points(q):
        joints = dict(zip(d.arm_joints, d.reset_joint_pos), finger_joint=q, right_outer_knuckle_joint=q,
                      left_inner_finger_joint=-q, right_inner_finger_joint=q, left_inner_finger_knuckle_joint=-q,
                      right_inner_finger_knuckle_joint=-q)
        poses = occupancy.link_poses(model, joints, np.eye(4), d.joint_frame_overrides)
        pos = np.array([poses[link][:3, 3] for link in d.finger_links])
        rot = np.array([Rotation.from_matrix(poses[link][:3, :3]).as_quat() for link in d.finger_links])
        f = d.finger_points(pos, rot)
        return float(np.linalg.norm(f[1] - f[0]))

    inset = points(0.0) - APERTURE_OPEN_M
    return lambda q: points(q) - inset


def cabinet_facts(usd_path: str, joint: str) -> dict:
    "The driven joint's cap, friction coefficient and limits, and the bar collider's thickness, from the USD (pxr)."
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.assets.catalog import expand_path

    stage = Usd.Stage.Open(expand_path(usd_path))
    prim = next(p for p in stage.Traverse() if p.GetName() == joint and p.IsA(UsdPhysics.PrismaticJoint))
    spec = UsdPhysics.PrismaticJoint(prim)
    body = stage.GetPrimAtPath(spec.GetBody1Rel().GetTargets()[0])
    guide = next(p for p in Usd.PrimRange(body) if p.GetName() == "collider_guide")
    pts = np.array(UsdGeom.Mesh(guide).GetPointsAttr().Get(), float)
    m = np.array(UsdGeom.Xformable(guide).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))[:3, :3]
    world = pts @ m
    # a box's edges: the three shortest distances from one corner (any rotation of the box)
    size = np.sort(np.linalg.norm(world[1:] - world[0], axis=1))[:3]
    return dict(cap=float(prim.GetAttribute("physxJoint:maxJointVelocity").Get()),
                coeff=float(prim.GetAttribute("physxJoint:jointFriction").Get()),
                range_m=float(spec.GetUpperLimitAttr().Get()) - float(spec.GetLowerLimitAttr().Get()),
                bar_m=float(size[1]))


IK_POS_TOL, IK_ANG_TOL = 2e-3, math.radians(1.0)


def _restarts(q0, count=24):
    "The reset posture, then fixed-seed postures inside the datasheet limits (deterministic)."
    from tests.fakes.franka import random_q

    return [np.asarray(q0, float)] + list(random_q(np.random.default_rng(0), count, margin=0.2))


def _ik_pass(commands, base, q0, phase):
    "IK over every command: worst errors and the smallest joint margin, overall and in ``phase`` (with the q there)."
    from scipy.spatial.transform import Rotation

    from tests.fakes.franka import FRANKA_Q_MAX, FRANKA_Q_MIN, solve_ik

    q = np.asarray(q0, float)
    lo, hi = np.asarray(FRANKA_Q_MIN), np.asarray(FRANKA_Q_MAX)
    worst = dict(pos=0.0, ang=0.0, tag=None, margin=math.inf, joint=None, phase_margin=math.inf, phase_joint=None)
    phase_q = []
    for c in commands:
        target = (c.ee - base, Rotation.from_quat(c.quat).as_matrix())
        q, pos_err, ang_err = solve_ik(*target, q)
        if pos_err > IK_POS_TOL or ang_err > IK_ANG_TOL:      # a warm start can stall: restart before calling it
            for start in _restarts(q0):
                cand = solve_ik(*target, start, iters=200)
                if (cand[1], cand[2]) < (pos_err, ang_err):
                    q, pos_err, ang_err = cand
                if pos_err <= IK_POS_TOL and ang_err <= IK_ANG_TOL:
                    break
        margins = np.minimum(q - lo, hi - q)
        j = int(np.argmin(margins))
        if pos_err > worst["pos"]:
            worst["tag"] = c.tag
        worst["pos"], worst["ang"] = max(worst["pos"], pos_err), max(worst["ang"], ang_err)
        if margins[j] < worst["margin"]:
            worst.update(margin=float(margins[j]), joint=j + 1)
        if c.tag == phase:
            phase_q.append(q.copy())
            if margins[j] < worst["phase_margin"]:
                worst.update(phase_margin=float(margins[j]), phase_joint=j + 1)
    return worst, phase_q


_GEOMETRY: dict = {}


def env_row(task, kind, seed, rollout, spec, handle, aperture, cabinet, factors=None, label=None) -> dict:
    "One env: reach over the script, the arm's and the gripper's force, the speeds and steps per stage."
    from realm.robots.droid_control import EFFORT_LIMIT, KQ, KX, MAX_LIN_DELTA
    from tests.fakes.franka import flange_jacobian
    from tooling.physics import reference_rollouts as rr

    main = spec.main_object()
    factors = dict(factors if factors is not None else {k: v for k, v in main.physics.items() if k.endswith("_scale")})
    hand = rr.Hand.at_reset(spec)
    script = rr.drawer_script(spec, hand, handle)
    commands = rr.expand(script, hand)
    phase = "pull" if task == "open_drawer" else "push"
    base = np.r_[spec.robot.position[:2], spec.robot.position[2] + spec.robot.base_height]
    out = np.asarray(handle["out"], float) / np.linalg.norm(handle["out"])
    key = (task, *np.round(np.r_[handle["bar"], out, base, spec.robot.reset_joint_pos], 6), handle["openness"])
    if key not in _GEOMETRY:      # the settings that keep the cabinet's pose share one solve
        reach, phase_q = _ik_pass(commands, base, spec.robot.reset_joint_pos, phase)
        direction = out if task == "open_drawer" else -out
        lead = dp.PULL_LEAD_MAX if task == "open_drawer" else dp.PUSH_LEAD_MAX
        arm = {name: min(arm_force(flange_jacobian(q)[0], direction, dx, KQ, KX, EFFORT_LIMIT) for q in phase_q)
               for name, dx in (("controller", MAX_LIN_DELTA), ("probe", lead))}
        _GEOMETRY[key] = (reach, arm)
    reach, arm = _GEOMETRY[key]
    res = resistance(factors, damping=float(main.articulation.get("damping") or 0.0), cap=cabinet["cap"],
                     coeff=cabinet["coeff"])
    q_bar = pinch_angle(cabinet["bar_m"], aperture)
    torque, pads = pad_force(q_bar)
    grip = PAD_MU * pads[0] if task == "open_drawer" else math.inf
    other = sum(c.tag != phase and c.tag != "final" for c in commands)
    hold = sum(c.tag == "final" for c in commands)
    stages = dict(OPEN_STAGES if task == "open_drawer" else CLOSE_STAGES)
    row = dict(task=task, kind=kind, seed=seed, rollout=rollout, label=label or kind, factors=factors, **res,
               reach=reach, arm=arm, grip=grip, pad_torque=torque, pads=pads, q_bar=q_bar, bar_m=cabinet["bar_m"],
               openness=handle["openness"], other_steps=other, hold_steps=hold, steps={}, speed={})
    for name in ("controller", "probe"):
        force = min(grip, arm[name])
        v = steady_speed(force, res)
        row["speed"][name] = v
        row["steps"][name] = {s: steps_for(stroke_m(task, s, handle["openness"], cabinet["range_m"]), v)
                              for s in stages}
    return row


def plan_rows(seeds=SEEDS, rollouts=ROLLOUTS, stand_in=False, settings=None) -> list:
    """Every ready (task, setting) x seed x rollout, then the B-HOBJ end points on the Default geometry (first seed);
    ``settings``: only these (``B-HOBJ:<end>`` for an end point)."""
    from tooling.gallery.cells import kinds
    from tooling.physics import reference_rollouts as rr

    aperture = aperture_model()
    rows = []
    for task in TASKS:
        for kind in settings or list(kinds()) + [f"B-HOBJ:{e}" for e in HOBJ_ENDS]:
            plan_kind, end = (kind.split(":") + [None])[:2]
            for seed in (seeds[:1] if end else seeds):
                try:
                    specs = rr.plan_specs(task, "Default" if end else plan_kind, seed, 1 if end else rollouts)
                except NotImplementedError as exc:   # a declared (setting, task type) refusal
                    rows.append(dict(task=task, kind=kind, seed=seed, refused=str(exc).split(" -- ")[0]))
                    break
                for k, spec in enumerate(specs):
                    main = spec.main_object()
                    handle, cabinet = _handle(main, stand_in)
                    rows.append(env_row(task, kind, seed, k, spec, handle, aperture, cabinet,
                                        factors=dp.hobj_factors(end) if end else None))
    return rows


def _handle(main, stand_in):
    from tooling.physics import reference_rollouts as rr

    joint = main.articulation["joint"]
    if not stand_in:
        return rr.planned_handle(main), cabinet_facts(main.usd_path, joint)
    from tests.test_reference_rollouts import bar_stand_in

    original, dp.bar_in_file = dp.bar_in_file, bar_stand_in
    try:
        handle = rr.planned_handle(main)
    finally:
        dp.bar_in_file = original
    return handle, dict(cap=CAP_M_S, coeff=JOINT_FRICTION, range_m=RANGE_M, bar_m=BAR_COLLIDER_M)


# ------------------------------------------------------------------------------------------------
# report
# ------------------------------------------------------------------------------------------------
def merged(rows) -> list:
    "One row per (task, setting): the worst env of its seeds and rollouts."
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["kind"]].append(r)
    out = []
    for (task, kind), mine in groups.items():
        if "refused" in mine[0]:
            out.append(mine[0])
            continue
        worst = max(mine, key=lambda r: (r["steps"]["probe"]["FULL"] + r["other_steps"]))
        out.append(dict(worst, envs=len(mine), seeds=sorted({r["seed"] for r in mine}),
                        reach_pos=max(r["reach"]["pos"] for r in mine), reach_ang=max(r["reach"]["ang"] for r in mine),
                        margin=min(mine, key=lambda r: r["reach"]["margin"])["reach"],
                        phase_margin=min(mine, key=lambda r: r["reach"]["phase_margin"])["reach"],
                        arm_min={k: min(r["arm"][k] for r in mine) for k in ("controller", "probe")},
                        unreachable=sum(r["reach"]["pos"] > IK_POS_TOL or r["reach"]["ang"] > IK_ANG_TOL
                                        for r in mine),
                        total={k: max(r["steps"][k]["FULL"] + r["other_steps"] + r["hold_steps"] for r in mine)
                               for k in ("controller", "probe")}))
    return out


def hobj_fractions(row, horizon, draws=20000, seed=0, damping=None) -> dict:
    """Share of B-HOBJ draws (every factor ``exp(U(-1, 1))``, ``realm.environments.perturbations.b_hobj``) whose FULL
    stroke no longer fits the horizon, on ``row``'s geometry (its arm and grip forces, its other steps), per lead."""
    rng = np.random.default_rng(seed)
    keys = ("mass_scale", "max_velocity_scale", "max_effort_scale", "stiffness_scale", "damping_scale",
            "friction_scale")
    f = np.exp(rng.uniform(-1, 1, size=(draws, len(keys))))
    base = resistance({}, damping=damping or row["c"] / row["factors"].get("damping_scale", 1.0),
                      cap=row["cap"] / row["factors"].get("max_velocity_scale", 1.0))
    c = base["c"] * f[:, 4]
    cap = base["cap"] * f[:, 1]
    fric = base["friction_physx"] * f[:, 5] * f[:, 0]
    distance = stroke_m(row["task"], "FULL", row["openness"])
    budget = (horizon - row["other_steps"] - row["hold_steps"]) / CONTROL_HZ
    out = {}
    for name in ("controller", "probe"):
        force = min(row["grip"], row["arm"][name])
        v = np.minimum(cap, np.clip(force - fric, 0.0, None) / c)
        with np.errstate(divide="ignore"):
            out[name] = float(np.mean(distance / v > budget))
    return out


#: The base drawer damping values the maintainer chooses between (N s/m; A-R10.2: REALM's 1000 and option (c)).
DAMPING_OPTIONS = (1000.0, 500.0, 200.0, 100.0)


def damping_table(rows, horizon, dampings=DAMPING_OPTIONS) -> list:
    """Per task (its Default row's geometry and forces), base damping x B-HOBJ {min, Default, max} (every factor at
    ``exp(-1)`` / 1 / ``exp(1)``): the pull the drawer needs at its velocity cap, the force the probe has (grip and arm
    at the probe's lead), the steady speed, the time and steps to FULL (with the script's other steps and the final
    hold), feasible, and the share of B-HOBJ draws that no longer fit at that base damping."""
    out = []
    for task in TASKS:
        row = next((r for r in rows if r["task"] == task and r["kind"] == "Default"), None)
        if row is None:
            continue
        force = min(row["grip"], row["arm"]["probe"])
        share = None
        for d in dampings:
            share = hobj_fractions(row, horizon, damping=d)["probe"]
            for end in ("min", "Default", "max"):
                factors = {} if end == "Default" else dp.hobj_factors(end)
                res = resistance(factors, damping=d, cap=row["cap"] / row["factors"].get("max_velocity_scale", 1.0))
                v = steady_speed(force, res)
                full = steps_for(stroke_m(task, "FULL", row["openness"]), v)
                total = full + row["other_steps"] + row["hold_steps"]
                out.append(dict(task=task, damping=d, hobj=end, c=res["c"], cap=res["cap"],
                                pull_at_cap=res["force_at_cap"], force=force, speed=v, full_s=full / CONTROL_HZ,
                                steps=total, feasible=total <= horizon, share=share))
    return out


def verdict(row, horizon) -> str:
    c, p = row["total"]["controller"], row["total"]["probe"]
    if row.get("unreachable"):
        return f"**unreachable in {row['unreachable']} / {row['envs']} envs**"
    if c > horizon:
        return "**infeasible**"
    if p > horizon:
        return "**probe lead too short**"
    return "fits"


def _f(v, d=1):
    return "inf" if v == math.inf else f"{v:.{d}f}"


def markdown(rows, horizon, command) -> str:
    m = merged(rows)
    ok = [r for r in m if "refused" not in r]
    first = next(r for r in ok if r["task"] == "open_drawer" and r["kind"] == "Default")
    default = resistance({}, damping=first["c"], cap=first["cap"])
    lines = [
        "# R1 drawer feasibility from declared data (H6a, host)", "",
        "Generated by `tooling/physics/drawer_feasibility.py` (tests `tests/test_drawer_feasibility.py`); do not edit "
        "by hand. Closed forms from declared data only, no simulator: what the R1.3 / R1.4 / R1.5 probes should find,"
        " so an infeasible cell is a question before any GPU time.", "", "```sh", command, "```", "",
        "## Declared data", "",
        f"- **Damping {first['c'] / first['factors'].get('damping_scale', 1.0):g} N s/m is REALM-set**, not the "
        "asset's: the twin config `realm/config/twins/source_2x/{open,close}_drawer.yaml` `articulation.damping` "
        "(since the 2.5 port, `71657c7`), applied as the task joint's implicit actuator gain "
        "(`realm/sim/objects.py` `articulated_object_cfg`); the cabinet authors no drive gain (`drive:linear` only "
        "`maxForce inf`). Effort 1e8 N (REALM's 1.x value) never binds.",
        f"- **Velocity cap {CAP_M_S:g} m/s, joint friction {JOINT_FRICTION:g}, range {RANGE_M:g} m** are the asset's "
        "(`physxJoint:maxJointVelocity`, `physxJoint:jointFriction`, limits). Force at the cap at Default: "
        f"{default['c'] * default['cap']:.0f} N of damping (+ {default['friction_physx']:.1f} N friction on PhysX).",
        f"- **Drawer mass {DRAWER_SOLID_M3 * DRAWER_DENSITY:.4f} kg**: no authored mass, the colliders' solid "
        f"{DRAWER_SOLID_M3 * 1e6:.1f} cm^3 at the mass rule's wood {DRAWER_DENSITY:.0f} kg/m^3 (the d1000-era 0.4595 kg at the "
        "engine default 1000 kg/m^3 is superseded); PhysX joint friction = coefficient x "
        f"weight = {resistance({})['friction_physx']:.1f} N. Newton imports no joint friction (0 N).",
        f"- **Gripper**: the bar's collider is {first['bar_m'] * 1000:.0f} mm across the pinch; the pads meet it at "
        f"finger_joint {first['q_bar']:.3f} rad, where the drive (17 N m/rad to {GRIP_CLOSED:.4f}, cap 4 N m) "
        f"delivers {first['pad_torque']:.2f} N m: pad total {first['pads'][0]:.0f}-{first['pads'][1]:.0f} N, "
        f"friction-limited pull **{first['grip']:.0f} N** at pad mu {PAD_MU:g} (the low end). Handle "
        f"{first['bar_m'] * 1000:.0f} mm vs the 2F-85's 85 mm aperture: fits; the bar stands 25 mm off the drawer "
        "front (room for the fingertips). The probe aims at the visual bar (`Cylinder*`, 15 mm); the collider "
        "(`collider_guide`) is 20 mm and about 3 mm higher.",
        "- **Arm**: DROID's impedance law (Kx 400 N/m, Kq per joint) caps the steady force at the per-step EE error: "
        "`controller` = the IK's 0.075 m bound, `probe` = drawer_probe's lead (pull 0.03 m, push 0.06 m).", "",
        f"Horizon {horizon} steps at {CONTROL_HZ:g} Hz ({horizon / CONTROL_HZ:.1f} s). `steps` = the script's other "
        "steps + the stroke to FULL at the steady speed + the final hold; worst env per row.", "",
        "## Feasibility per setting", "",
        "| task | setting | envs | c N s/m | cap m/s | friction N | arm N (ctrl / probe) | grip N | v m/s (ctrl / probe) "
        "| FULL s (ctrl / probe) | steps (ctrl / probe) | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in m:
        if "refused" in r:
            lines.append(f"| {r['task']} | {r['kind']} | refused: {r['refused']} | | | | | | | | | |")
            continue
        grip = "-" if r["grip"] == math.inf else f"{r['grip']:.0f}"
        full = {k: r["steps"][k]["FULL"] / CONTROL_HZ for k in ("controller", "probe")}
        lines.append(
            f"| {r['task']} | {r['label']} | {r['envs']} | {r['c']:.0f} | {r['cap']:.3f} | {r['friction_physx']:.1f} | "
            f"{r['arm_min']['controller']:.0f} / {r['arm_min']['probe']:.0f} | {grip} | "
            f"{r['speed']['controller']:.4f} / {r['speed']['probe']:.4f} | {_f(full['controller'])} / "
            f"{_f(full['probe'])} | {_f(r['total']['controller'], 0)} / {_f(r['total']['probe'], 0)} | "
            f"{verdict(r, horizon)} |")
    lines += ["", "## B-HOBJ draws that no longer fit", "",
              "Share of 20000 B-HOBJ draws (all six factors `exp(U(-1, 1))`, as the plan draws them) whose stroke to "
              "FULL plus the script's other steps and the final hold exceeds the horizon, on the Default geometry.",
              "", "| task | controller bound | probe lead |", "|---|---|---|"]
    for task in TASKS:
        row = next((r for r in ok if r["task"] == task and r["kind"] == "Default"), None)
        if row is not None:
            share = hobj_fractions(row, horizon)
            lines.append(f"| {task} | {share['controller']:.1%} | {share['probe']:.1%} |")
    lines += ["", "## Base damping options for the maintainer (A-R10.2)", "",
              "The probe's lead (0.075 m): the force it has is the smaller of the grip (pull) and the arm. `pull at cap`: "
              "what the drawer needs to move at its velocity cap (damping x cap + PhysX joint friction). REALM 1.x "
              "authored no drive damping (0 N s/m: OmniGibson reads the gains of the asset's drive, which has none; "
              "its B-HOBJ scaled that 0, so the 1.x drawer had none).", "",
              "| task | damping N s/m | B-HOBJ | c N s/m | cap m/s | pull at cap N | probe force N | v m/s | FULL s "
              "| steps | feasible | B-HOBJ draws infeasible |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in damping_table(ok, horizon):
        lines.append(f"| {t['task']} | {t['damping']:.0f} | {t['hobj']} | {t['c']:.0f} | {t['cap']:.3f} | "
                     f"{t['pull_at_cap']:.0f} | {t['force']:.0f} | {t['speed']:.4f} | {_f(t['full_s'])} | "
                     f"{_f(t['steps'], 0)} | {'yes' if t['feasible'] else '**no**'} | {t['share']:.1%} |")
    lines += ["", "## Reach and joint-limit margin (Panda DH model, every command of the script)", "",
              "IK: damped least squares inside the datasheet limits, warm-started along the script and restarted "
              "from 25 fixed postures where a command misses (2 mm / 1 deg); a margin of 0 is a joint at its limit "
              "in that solution (a margin-seeking IK may find an interior one: the GPU read-back decides).", "",
              "| task | setting | envs | max position error mm | max angle error deg | min joint margin rad (joint) "
              "| min margin over the pull / push rad (joint) |", "|---|---|---|---|---|---|---|"]
    for r in ok:
        lines.append(f"| {r['task']} | {r['label']} | {r['envs']} | {r['reach_pos'] * 1000:.2f} | "
                     f"{math.degrees(r['reach_ang']):.2f} | {r['margin']['margin']:.3f} (j{r['margin']['joint']}) | "
                     f"{r['phase_margin']['phase_margin']:.3f} (j{r['phase_margin']['phase_joint']}) |")
    lines += ["", "## Stroke time per threshold at the probe's lead (s, worst env)", "",
              "| task | setting | SMALL | LARGE | FULL |", "|---|---|---|---|---|"]
    for r in ok:
        s = r["steps"]["probe"]
        lines.append(f"| {r['task']} | {r['label']} | " + " | ".join(_f(s[k] / CONTROL_HZ) for k in ("SMALL", "LARGE",
                                                                                                   "FULL")) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the markdown page")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--rollouts", type=int, default=ROLLOUTS)
    parser.add_argument("--json", type=Path, default=None, help="every env row as JSON")
    parser.add_argument("--stand-in", action="store_true", help="the host stand-ins instead of the cabinet USD")
    args = parser.parse_args(argv)
    from realm.run_config import robot_episode

    horizon = int(robot_episode("DROID")["max_steps"])
    rows = plan_rows(args.seeds, args.rollouts, args.stand_in)
    command = ("uv run --with usd-core==26.11 python -m tooling.physics.drawer_feasibility --out "
               f"{args.out} --seeds {' '.join(map(str, args.seeds))} --rollouts {args.rollouts}"
               + (" --stand-in" if args.stand_in else ""))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown(rows, horizon, command))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=1, default=lambda v: None) + "\n")
    print(args.out.read_text())
    return 1 if any(verdict(r, horizon) != "fits" for r in merged(rows) if "refused" not in r) else 0


if __name__ == "__main__":
    raise SystemExit(main())
