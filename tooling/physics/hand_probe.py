"""P8.5 hand probes (GPU, measurement only), DROID: squeeze force through the policy's action path and by a direct
joint target, then a carry (lift 15 cm, hold 1 s and 5 s, a lateral move at arm speed and back); and a press with an
energy monitor (P8.5.4).

    ./scripts/run_apptainer.sh python -u tooling/physics/hand_probe.py --task put_green_block_into_bowl \
        --sim_preset physx --num_envs 4 --out /logs/p8h [--variants action,direct,press] [--press_on object|table]
    uv run python -m tooling.physics.probe_summary hand <out>/*.json      # host: squeeze, carry and press per variant

The arm is driven in ee_absolute (robot frame, the evaluation's ``cartesian_position`` convention): above the main
object, down to grasp height, close. ``action``: the gripper closes through ``Env.step`` (gripper -1 every
control step, as a policy sends it; REALM's target, slewed on Newton and held within the declared effort,
``realm.robots.joints.effort_bounded_target``). ``direct``: after the descent the finger joint's position target is
written once to the closed value and physics runs with no further gripper command (the drive's Newton slew and effort
bound cleared: the engine's own drive alone, the arm
held by its impedance law, the state read every control step as ``Env.step`` reads it). Per control step: the two pads' normal
force on the main object (the scorer's finger sensors), the finger joint position and effort, the object position.
``gripper_torque`` is Isaac Lab's implicit-actuator telemetry (``data.applied_torque``: the PD law on the current state
clipped at the declared effort limit, computed on the host), NOT what the solver delivered: it reads the declared cap
whenever the PD saturates, on either engine. ``gripper_dof_force`` is the engine's own number at the gripper DOF:
Newton the MuJoCo actuator force (``qfrc_actuator``, the PD after its force range), PhysX the joint force projected on
the DOF (``get_dof_projected_joint_forces``: drive plus the mimic / loop / limit constraints acting on that DOF, so in a
static grip it is the torque the DOF transmits). VERIFY-IN-CONTAINER: both reads (twin_engines.py maps the MuJoCo DOFs
the same way).

``--gripper_effort`` / ``--gripper_stiffness`` replace the declared effort limit / stiffness of the actuator group that
drives the gripper joint, through the plan's ``actuator_overrides`` (the build path both engines share). A sweep over
the effort says which engine bounds the squeeze by the declared effort: a held object wider than the PD saturates at
(the 0.40 kg bottle: 17 N m/rad x 0.41 rad = 7.0 N m at q 0.37) must squeeze in proportion to the effort below 7 N m.

The approach is aimed from the engine's collider bounds, not from the object's root and plan extent: the pads'
midpoint (the union of the inner-finger colliders' bounds, knuckles excluded) goes over the object's collider bounds
centre, and the fingertip bottom to 8 mm above the object's bottom or 4.5 cm below its top, whichever is higher
(``--grasp_dz`` moves it). (P8.5 closed on air on stack_cubes on both engines: the pad midpoint was taken from the
finger links' mean, which is not the pads' midpoint at that task's reset wrist pose.) After the descent the record's
``approach`` says, from env 0's bounds, whether the object lies between the pads; a miss is named, not silent.

``--grasp_at`` (A-R35.2) picks the grasp point: ``bounds`` (default, above), ``com`` (the pads' midpoint over the
main object's engine centre of mass, same height rule: a pinch through the CoM does not twist the object), or
``reference`` (the shipped R5.3 reference's own grasp: ``reference_rollouts.grasp_for`` on the live geometry, the hand
aimed fingers down and closing across the narrower box axis, ``Hand.aim``; the carry then runs at that orientation).

``close`` (A-R35.6): the hand over the object, open, then closed in the air through the action path; every physics
step the finger joint and the distance between the two finger points (``RobotDefinition.finger_points`` of the
finger links' live poses) are recorded: ``closing_metrics`` gives the stroke, the 10-90 % time and speed (mm/s, for
the Robotiq sheet's 20-150 mm/s) and the time to 95 %.

Side records (every variant): ``finger_net`` per sample, each finger sensor's net normal force on anything (the
scorer's own finger sensors, unfiltered): a pad closing on the other finger, the table or a neighbour shows force
here and none on the main. ``contact_material``: per engine, what the pads' and the main object's shapes step with
for twisting and rolling (Newton: ``shape_material_mu`` / ``_mu_torsional`` / ``_mu_rolling``; PhysX: the colliders'
authored ``physxCollision:torsionalPatchRadius`` / ``minTorsionalPatchRadius``, unauthored = PhysX's default 0, and
the tensor view's materials), grouped by :func:`material_groups`. ``main_bodies``: the main object's body count in
the engine; with more than one (a cap on a bottle) each sample carries the bodies' positions and
:func:`body_drift` the largest change of their distances from body 0 (the cap-drift readout); one body is welded,
drift 0 by construction. VERIFY-IN-CONTAINER: the finger link pose fields, the sensors' ``net_normal_forces_w``,
Newton's shape material arrays and the PhysX view's ``get_material_properties``.

``press`` (P8.5.4): the gripper closes in the air, then the closed fingers are driven down at ``--press_speed`` onto
the object's top (``--press_on object``) or the table beside it (``table``, ``--press_offset`` along y), ``--press_depth``
past first touch, held 1 s, and raised. Every physics step (after ``scene.update``): the contact force on the robot
(the robot sensor's net normal force, base excluded) and the pads' force on the main object, the arm's torque over its
limit, the robot's and the main object's kinetic and potential energy, and the drives' power (applied torque times
joint velocity). The energy balance ``E(t) - E(0) - integral(P dt)`` should never rise above zero (contacts and
damping only take energy out); a rise is energy the solver made. The record also holds the Robotiq finger links'
masses and inertias as the engine has them (P8.5.3, against the 2F-85 sheet on the host).
VERIFY-IN-CONTAINER: the articulation data fields read (body_com_lin_vel_w, body_com_ang_vel_w, body_link_quat_w,
body_inertia, applied_torque) on both engines (isaaclab_{physx,newton}/assets/articulation/articulation_data.py), and
the frame of body_inertia (taken as the body's own principal frame here).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from tooling.common import add_preset_args, twin_config  # noqa: E402

G = 9.81
#: Fingertip bottom above the object's bottom, and below its top, the grasp aims at (m).
TIP_ABOVE_BOTTOM_M, TIP_BELOW_TOP_M = 0.008, 0.045
#: Press phases: the closed hand starts this far above the contact height (m) and holds for this long (s).
PRESS_START_M, PRESS_HOLD_S = 0.03, 1.0
CONTROL_HZ = 15.0


def _np(x):
    "A host numpy copy of an Isaac Lab proxy array, a torch tensor, a warp array or a list."
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if not isinstance(x, np.ndarray) and callable(getattr(x, "numpy", None)):
        # a warp array (Newton's MuJoCo-Warp data, the PhysX tensor views on Isaac Lab main): np.asarray would walk
        # it as a sequence and fail ("Invalid indexing in slice: N"); .numpy() copies it to the host
        return np.asarray(x.numpy())
    return np.asarray(x)


# ----------------------------------------------------------------------------------------------------------------
# geometry and energy (numpy, host-testable)
# ----------------------------------------------------------------------------------------------------------------
def under(label: str, prefix: str) -> bool:
    return label == prefix or label.startswith(prefix + "/")


def union_bounds(labels, lower, upper, keep):
    "(lower, upper) of the shapes whose label ``keep`` accepts, None when none does."
    rows = [k for k, label in enumerate(labels) if keep(label)]
    if not rows:
        return None
    return np.asarray(lower)[rows].min(axis=0), np.asarray(upper)[rows].max(axis=0)


def is_pad(label: str, robot_root: str) -> bool:
    "An inner-finger collider of the robot under ``robot_root`` (the knuckles excluded): the pads and fingertips."
    return under(label, robot_root) and "inner_finger" in label and "knuckle" not in label


def grasp_target(obj_bounds, pad_bounds, ee, grasp_dz=0.0, centre_xy=None) -> np.ndarray:
    """EE position (same frame as the bounds) putting the pads' midpoint over the object's bounds centre (or
    ``centre_xy``) and the fingertip bottom at :data:`TIP_ABOVE_BOTTOM_M` above the object's bottom or
    :data:`TIP_BELOW_TOP_M` below its top, whichever is higher, plus ``grasp_dz``; ``pad_bounds`` and ``ee`` read at
    the same pose."""
    (olo, ohi), (plo, phi) = obj_bounds, pad_bounds
    ee = np.asarray(ee, float)
    pads_mid = (np.asarray(plo) + np.asarray(phi)) / 2
    centre = (np.asarray(olo) + np.asarray(ohi)) / 2
    if centre_xy is not None:
        centre = np.r_[np.asarray(centre_xy, float)[:2], centre[2]]
    tip_z = max(olo[2] + TIP_ABOVE_BOTTOM_M, ohi[2] - TIP_BELOW_TOP_M) + grasp_dz
    goal = ee.copy()
    goal[:2] = centre[:2] - (pads_mid[:2] - ee[:2])
    goal[2] = tip_z - (plo[2] - ee[2])
    return goal


def grasp_centre(mode: str, obj_bounds, com=None):
    """The xy the pads' midpoint goes over: ``bounds`` the object's collider bounds centre, ``com`` its centre of
    mass (``com``, same frame)."""
    lo, hi = obj_bounds
    if mode == "com":
        if com is None:
            raise ValueError("--grasp_at com needs the object's centre of mass")
        return np.asarray(com, float)[:2]
    return ((np.asarray(lo, float) + np.asarray(hi, float)) / 2)[:2]


def closing_metrics(t, gap) -> dict:
    """A free close: ``t`` (s) and the finger points' distance ``gap`` (m) per physics step from the close command
    on. Stroke (mm), the 10 % -> 90 % time and mean speed over it (mm/s), the time to 95 % of the stroke and the peak
    speed between two steps (mm/s)."""
    t, gap = np.asarray(t, float), np.asarray(gap, float)
    g0, g1 = float(gap[0]), float(gap[-1])
    stroke = g0 - g1
    if stroke <= 0:
        return dict(stroke_mm=1000 * stroke, t10_90_s=None, speed_10_90_mm_s=None, t95_s=None, peak_mm_s=None)
    travel = (g0 - gap) / stroke

    def first(frac):
        k = int(np.argmax(travel >= frac))
        return float(t[k]) if travel[k] >= frac else None

    t10, t90, t95 = first(0.1), first(0.9), first(0.95)
    speed = -np.diff(gap) / np.maximum(np.diff(t), 1e-12)
    return dict(stroke_mm=round(1000 * stroke, 3), t10_90_s=None if None in (t10, t90) else round(t90 - t10, 5),
                speed_10_90_mm_s=None if None in (t10, t90) or t90 <= t10 else
                round(1000 * 0.8 * stroke / (t90 - t10), 2),
                t95_s=None if t95 is None else round(t95 - float(t[0]), 5), peak_mm_s=round(1000 * float(speed.max()), 2))


def body_drift(positions) -> float:
    """Largest change (m) of any body's distance from body 0 over time: ``positions`` (T, B, 3) of one env's bodies
    of one object (a welded pair keeps its distance; 0 for a single body)."""
    p = np.asarray(positions, float)
    if p.ndim != 3 or p.shape[1] < 2:
        return 0.0
    d = np.linalg.norm(p[:, 1:] - p[:, :1], axis=2)
    return float(np.abs(d - d[:1]).max())


def material_groups(rows) -> dict:
    """``rows`` [{group, **values}] -> {group: {value name: sorted distinct values}} (shapes of one kind collapse)."""
    out = {}
    for row in rows:
        group = out.setdefault(row["group"], {})
        for key, value in row.items():
            if key == "group":
                continue
            group.setdefault(key, set()).add(None if value is None else round(float(value), 6))
    return {g: {k: sorted(v, key=lambda x: (x is None, x)) for k, v in vals.items()} for g, vals in out.items()}


def between_pads(obj_bounds, pad_bounds) -> dict:
    """Whether the object's bounds centre lies inside the pads' union in xy, and the pads' and object's vertical
    overlap (m; <= 0: the pads are above or below it)."""
    (olo, ohi), (plo, phi) = obj_bounds, pad_bounds
    centre = (np.asarray(olo) + np.asarray(ohi)) / 2
    inside = bool(np.all(centre[:2] >= np.asarray(plo)[:2]) and np.all(centre[:2] <= np.asarray(phi)[:2]))
    overlap = float(min(ohi[2], phi[2]) - max(olo[2], plo[2]))
    return dict(centre_between_pads_xy=inside, z_overlap_m=overlap, ok=inside and overlap > 0)


def quat_rotate_inverse(q_xyzw, v) -> np.ndarray:
    "``v`` (..., 3) in the frame of the unit quaternions ``q_xyzw`` (..., 4): R(q)^T v."
    q = np.asarray(q_xyzw, float)
    u, w = -q[..., :3], q[..., 3:4]
    v = np.asarray(v, float)
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def body_energy(mass, inertia, quat_xyzw, lin_vel, ang_vel_w, height, gravity: bool = True) -> dict:
    """Per env (first axis) over bodies (second axis): translational and rotational kinetic energy and potential
    energy (J). ``mass`` (N, B), ``inertia`` (N, B, 9) in the body frame, ``quat_xyzw`` (N, B, 4), ``lin_vel`` of the
    centre of mass and ``ang_vel_w`` (N, B, 3) in the world, ``height`` (N, B) of the centre of mass; ``gravity``
    False: no potential term (a robot whose gravity is off or compensated)."""
    m = np.asarray(mass, float)
    ke_lin = 0.5 * m * np.sum(np.asarray(lin_vel, float) ** 2, axis=-1)
    w_b = quat_rotate_inverse(quat_xyzw, ang_vel_w)
    inertia = np.asarray(inertia, float).reshape(m.shape + (3, 3))
    ke_rot = 0.5 * np.einsum("...i,...ij,...j->...", w_b, inertia, w_b)
    pe = m * G * np.asarray(height, float) if gravity else np.zeros_like(m)
    return dict(ke_lin=ke_lin.sum(axis=-1), ke_rot=ke_rot.sum(axis=-1), pe=pe.sum(axis=-1))


def energy_balance(energy, power, dt) -> np.ndarray:
    """(T, N) ``E(t) - E(0) - sum_{k<=t} P(k) dt`` from the total energy (T, N) and the drives' power (T, N) at each
    physics step: above zero is energy no drive put in."""
    energy, power = np.asarray(energy, float), np.asarray(power, float)
    return (energy - energy[:1]) - np.cumsum(power, axis=0) * dt


def press_heights(start_z: float, end_z: float, speed: float, control_hz: float = CONTROL_HZ) -> np.ndarray:
    "Commanded EE heights, one per control step, from ``start_z`` down to ``end_z`` at ``speed`` (m/s); ends at end_z."
    steps = max(1, int(np.ceil(abs(start_z - end_z) / (speed / control_hz))))
    return start_z + (end_z - start_z) * np.arange(1, steps + 1) / steps


def press_result(steps: list, dt: float) -> dict:
    """The press record's summary: per env the peak and held contact force, the peak arm torque over its limit, the
    main object's largest energy gain over its start (J), and the largest energy-balance excess (J)."""
    force = np.array([s["robot_force"] for s in steps])            # (T, N)
    pads = np.array([s["pads_on_main"] for s in steps])
    hold = np.array([s["phase"] == "hold" for s in steps])
    obj = np.array([s["object_energy"] for s in steps])
    total = np.array([s["robot_energy"] for s in steps]) + obj
    balance = energy_balance(total, np.array([s["drive_power"] for s in steps]), dt)
    ratio = np.array([s["arm_torque_ratio"] for s in steps])
    return dict(peak_force_N=force.max(axis=0).tolist(),
                held_force_N=(force[hold].mean(axis=0) if hold.any() else force[-1]).tolist(),
                peak_pads_on_main_N=pads.max(axis=0).tolist(),
                arm_torque_ratio_max=ratio.max(axis=0).tolist(),
                object_energy_gain_max_J=(obj - obj[:1]).max(axis=0).tolist(),
                energy_balance_max_J=balance.max(axis=0).tolist())


# ----------------------------------------------------------------------------------------------------------------
# the engine side
# ----------------------------------------------------------------------------------------------------------------
def _field(data, *names):
    for name in names:
        if hasattr(data, name):
            return _np(getattr(data, name))
    raise AttributeError(f"none of {names} on {type(data).__name__}")


def energy_of(data, rows=None, gravity=True) -> np.ndarray:
    "(N,) total energy of an asset's bodies (``rows``: its instance per env)."
    sel = (lambda a: a) if rows is None else (lambda a: a[rows])
    mass = sel(_field(data, "body_mass"))
    mass = mass.reshape(mass.shape[0], -1)
    e = body_energy(mass, sel(_field(data, "body_inertia")).reshape(mass.shape + (9,)),
                    sel(_field(data, "body_link_quat_w", "body_quat_w")).reshape(mass.shape + (4,)),
                    sel(_field(data, "body_com_lin_vel_w", "body_lin_vel_w")).reshape(mass.shape + (3,)),
                    sel(_field(data, "body_com_ang_vel_w", "body_ang_vel_w")).reshape(mass.shape + (3,)),
                    sel(_field(data, "body_com_pos_w", "body_pos_w")).reshape(mass.shape + (3,))[..., 2], gravity)
    return e["ke_lin"] + e["ke_rot"] + e["pe"]


def gripper_drive_override(definition, effort=None, stiffness=None) -> dict:
    """``actuator_overrides`` replacing the effort limit / stiffness of the one actuator group whose joint patterns
    match the definition's gripper joint (``{}`` when neither is given)."""
    import re

    values = {key: float(value) for key, value in (("effort_limit", effort), ("stiffness", stiffness))
              if value is not None}
    if not values:
        return {}
    groups = [name for name, group in definition.actuators.items()
              if any(re.fullmatch(pattern, definition.gripper_joint) for pattern in group.joints)]
    if len(groups) != 1:
        raise ValueError(f"{definition.name}: {len(groups)} actuator groups drive {definition.gripper_joint!r}: {groups}")
    return {groups[0]: values}


def with_actuator_overrides(robot: dict, overrides: dict) -> dict:
    "A plan's robot dict with ``overrides`` merged into its ``actuator_overrides`` per group (overrides win)."
    merged = {group: dict(values) for group, values in (robot.get("actuator_overrides") or {}).items()}
    for group, values in overrides.items():
        merged.setdefault(group, {}).update(values)
    return dict(robot, actuator_overrides=merged)


class GripperDofForce:
    """The engine's force at the gripper DOF per env (module docstring): Newton ``qfrc_actuator``, PhysX the projected
    joint force. ``read()`` returns None (and ``error`` says why) where the engine does not expose it."""

    def __init__(self, h, family: str):
        self.h, self.family, self.error, self._mjc = h, family, None, None
        try:
            if family == "newton":
                from realm.sim import newton_access

                model, solver = newton_access.model(), newton_access.solver()
                name = h.robot.joint_names[h.gripper_joint_id]
                labels = [str(v) for v in model.joint_label]
                joint = next(j for j, lab in enumerate(labels)
                             if lab.startswith("/World/envs/env_0/") and lab.rsplit("/", 1)[-1] == name)
                dof = int(model.joint_qd_start.numpy()[joint])
                self._mjc = int(np.flatnonzero(solver.mjc_dof_to_newton_dof.numpy()[0] == dof)[0])
                self._solver = solver
        except Exception as exc:  # noqa: BLE001 - a side record
            self.error = f"{type(exc).__name__}: {exc}"

    def read(self):
        if self.error is not None:
            return None
        try:
            if self.family == "newton":
                return _np(self._solver.mjw_data.qfrc_actuator)[:, self._mjc].tolist()
            return _np(self.h.robot.root_view.get_dof_projected_joint_forces())[:, self.h.gripper_joint_id].tolist()
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            return None


def finger_links(h) -> list:
    "P8.5.3: the gripper links' engine mass and inertia (env 0)."
    names = list(h.robot.body_names)
    mass = _np(h.robot.data.body_mass)[0].reshape(len(names), -1)[:, 0]
    inertia = _np(h.robot.data.body_inertia)[0].reshape(len(names), 9)
    return [dict(link=name, mass_kg=float(mass[k]), inertia=inertia[k].tolist()) for k, name in enumerate(names)
            if any(w in name for w in ("finger", "knuckle", "robotiq", "gripper"))]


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
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--variants", default="action,direct", help="action, direct, press, close")
    parser.add_argument("--grasp_at", choices=("bounds", "com", "reference"), default="bounds",
                        help="grasp point: collider bounds centre, the engine CoM, or the R5.3 reference's grasp")
    parser.add_argument("--envelope", action="store_true",
                        help="--grasp_at reference: the reference's pinch chosen by the open hand's envelope "
                             "(reference_rollouts --envelope, tooling.physics.hand_envelope)")
    parser.add_argument("--grasp_dz", type=float, default=0.0, help="fingertip target above the default height (m)")
    parser.add_argument("--grasp_offset", default="0,0",
                        help="dx,dy (m, env frame) added to the grasp point: an off-centre grasp, so gravity twists "
                             "the object in the grip about the pad normal (torsional friction holds it)")
    parser.add_argument("--press_on", choices=("object", "table"), default="object")
    parser.add_argument("--press_offset", type=float, default=0.10, help="press_on table: y offset from the object (m)")
    parser.add_argument("--press_speed", type=float, default=0.02, help="press descent speed (m/s)")
    parser.add_argument("--press_depth", type=float, default=0.02, help="commanded travel past first touch (m)")
    parser.add_argument("--gripper_effort", type=float, default=None,
                        help="effort limit [N m] of the gripper joint's actuator group (default: declared)")
    parser.add_argument("--gripper_stiffness", type=float, default=None,
                        help="stiffness [N m/rad] of the gripper joint's actuator group (default: declared)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    preset = resolve_preset(args.sim_preset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.task}__{args.sim_preset}__n{args.num_envs}" + \
        ("" if args.grasp_offset == "0,0" else "__off" + args.grasp_offset.replace(",", "_")) + \
        ("" if args.variants == "action,direct" else "__" + args.variants.replace(",", "+")) + \
        ("" if args.grasp_dz == 0.0 else f"__dz{args.grasp_dz:g}") + \
        ("" if args.grasp_at == "bounds" else f"__at{args.grasp_at}") + \
        ("" if "press" not in args.variants else f"__on{args.press_on}_v{args.press_speed:g}") + \
        ("" if args.gripper_effort is None else f"__eff{args.gripper_effort:g}") + \
        ("" if args.gripper_stiffness is None else f"__kp{args.gripper_stiffness:g}")
    record = dict(task=args.task, preset=args.sim_preset, num_envs=args.num_envs, commit=os.environ.get("P8D_COMMIT"),
                  grasp_dz=args.grasp_dz, grasp_offset=args.grasp_offset, grasp_at=args.grasp_at, variants={})
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.environments.env_logic import set_gripper_target
        from realm.environments.planner import build_plan, default_background
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup, robot_frame_ee_pose
        from tooling.physics.twin_engines import ENGINES

        cfg = twin_config(args.task)
        plan = build_plan(cfg, args.kind, args.num_envs, np.random.default_rng(args.seed), seed=args.seed,
                          run_ids=list(range(args.num_envs))).to_dict()
        from realm.robots.definition import load_definition

        override = gripper_drive_override(load_definition(plan["env_specs"][0]["robot"]["definition"]),
                                          args.gripper_effort, args.gripper_stiffness)
        record["gripper_override"] = override
        for spec in plan["env_specs"]:
            spec.setdefault("extras", {}).setdefault("background", default_background(cfg))
            spec["robot"]["control"] = "ee_absolute"
            spec["robot"] = with_actuator_overrides(spec["robot"], override)
        env = droid_env(ScenePlan.from_dict(plan), preset, CameraSetup(render=False, record=False), args.device)
        try:
            h = env.h
            n = env.num_envs
            main = env.plan.env_specs[0].main_object()
            record["main"] = main.name
            extent = np.asarray(main.bounding_box, float)
            record["main_extent"] = extent.tolist()
            hds = [h.env_objects[i][main.name] for i in range(n)]
            insts = [hd.inst for hd in hds]
            record["main_mass"] = float(_np(hds[0].asset.data.body_mass).reshape(hds[0].asset.num_instances, -1)[
                hds[0].inst].sum())
            gid = h.gripper_joint_id
            record["gripper_joint"] = h.robot.joint_names[gid]
            record["gripper_limits"] = _np(h.robot.data.joint_pos_limits)[0, gid].tolist()
            record["gripper_effort_limit"] = float(_np(h.robot.data.joint_effort_limits)[0, gid])
            record["gripper_stiffness"] = float(_np(h.robot.data.joint_stiffness)[0, gid])
            record["gripper_damping"] = float(_np(h.robot.data.joint_damping)[0, gid])
            try:
                record["finger_links"] = finger_links(h)
            except Exception as exc:  # noqa: BLE001 - P8.5.3 data is a side record
                record["finger_links"] = f"error: {type(exc).__name__}: {exc}"
            dof_force = GripperDofForce(h, preset.physics_family)
            try:
                record["contact_material"] = contact_material(env, preset.physics_family, hds[0].asset.cfg.prim_path
                                                              .rsplit("/", 1)[-1])
            except Exception as exc:  # noqa: BLE001 - a side record
                record["contact_material"] = f"error: {type(exc).__name__}: {exc}"
            main_body_count = _np(hds[0].asset.data.body_mass).reshape(hds[0].asset.num_instances, -1).shape[1]
            record["main_bodies"] = int(main_body_count)
            finger_ids = [list(h.robot.body_names).index(link) for link in env.definition.finger_links]
            closed = float(env.definition.gripper_target(-1.0))
            record["closed_target"] = closed
            origins = env._origins
            obj_key = hds[0].asset.cfg.prim_path.rsplit("/", 1)[-1]

            def obj_pos():
                p = _np(hds[0].asset.data.root_pos_w).reshape(hds[0].asset.num_instances, 3)
                return np.array([p[hd.inst] - origins[i] for i, hd in enumerate(hds)])

            def obj_quat():
                "The main object's root orientation per env (as the articulation data holds it)."
                q = _np(hds[0].asset.data.root_quat_w).reshape(hds[0].asset.num_instances, 4)
                return np.array([q[hd.inst] for hd in hds])

            def main_body_pos():
                "(N, B, 3) the main object's body positions (env frame), None for one body."
                if main_body_count < 2:
                    return None
                p = _field(hds[0].asset.data, "body_link_pos_w", "body_pos_w").reshape(hds[0].asset.num_instances,
                                                                                        main_body_count, 3)
                return np.array([p[hd.inst] - origins[i] for i, hd in enumerate(hds)])

            def com_pos():
                "(N, 3) the main object's engine centre of mass (mass-weighted over its bodies), env frame."
                data, k = hds[0].asset.data, hds[0].asset.num_instances
                c = _field(data, "body_com_pos_w").reshape(k, -1, 3)
                m = _np(data.body_mass).reshape(k, -1)
                return np.array([(m[hd.inst, :, None] * c[hd.inst]).sum(0) / m[hd.inst].sum() - origins[i]
                                 for i, hd in enumerate(hds)])

            def finger_gap():
                "(N,) distance between the two finger points (RobotDefinition.finger_points of the live links)."
                pos = _field(h.robot.data, "body_link_pos_w", "body_pos_w")[:, finger_ids]
                quat = _field(h.robot.data, "body_link_quat_w", "body_quat_w")[:, finger_ids]
                pts = env.definition.finger_points(pos.reshape(-1, 3), quat.reshape(-1, 4)).reshape(n, 2, 3)
                return np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)

            def finger_net():
                "(N, 2) each finger sensor's net normal force (N) on anything."
                return np.stack([np.linalg.norm(_np(h.sensors[key].data.net_normal_forces_w), axis=-1)
                                 .reshape(n, -1).sum(axis=1) for key in h.contacts.finger_keys], axis=1)

            def sample(tag, obs):
                fingers, *_ = env._contact_tensors()
                q = _np(h.robot.data.joint_pos)[:, gid]
                eff = _np(h.robot.data.applied_torque)[:, gid] if hasattr(h.robot.data, "applied_torque") else None
                dof = dof_force.read()
                if dof_force.error is not None:
                    record["gripper_dof_force_error"] = dof_force.error
                try:
                    net = finger_net().tolist()
                except Exception as exc:  # noqa: BLE001 - a side record
                    net, record["finger_net_error"] = None, f"{type(exc).__name__}: {exc}"
                bodies = main_body_pos()
                return dict(tag=tag, finger_force=np.asarray(fingers, float).tolist(), gripper_q=q.tolist(),
                            gripper_torque=None if eff is None else eff.tolist(), gripper_dof_force=dof,
                            obj=obj_pos().tolist(),
                            obj_quat=obj_quat().tolist(), finger_net=net,
                            main_bodies=None if bodies is None else bodies.tolist(),
                            ee=None if obs is None else np.asarray(obs.ee_pos, float).tolist())

            def bounds():
                """Per env (object bounds, pad bounds) in the env frame from the engine's colliders; an env the
                collider list does not cover takes env 0's offsets from the object's root and the EE."""
                eng = ENGINES.get(env.preset.name.split("+")[0], ENGINES[env.preset.physics_family])(env)
                try:
                    sh = eng.shapes()
                finally:
                    eng.close()
                labels, lower, upper = list(sh["labels"]), np.asarray(sh["lower"]), np.asarray(sh["upper"])
                found = []
                for i in range(n):
                    root = f"/World/envs/env_{i}"
                    o = union_bounds(labels, lower, upper, lambda lab, r=root: under(lab, f"{r}/{obj_key}"))
                    pd = union_bounds(labels, lower, upper, lambda lab, r=root: is_pad(lab, f"{r}/Robot"))
                    found.append(None if o is None or pd is None else
                                 ((o[0] - origins[i], o[1] - origins[i]), (pd[0] - origins[i], pd[1] - origins[i])))
                if found[0] is None:
                    raise RuntimeError(f"env 0: no colliders of {obj_key!r} or of the robot's inner fingers")
                return found

            def approach_goals(obs):
                "EE goals (env frame) per env from :func:`grasp_target`; env 0's offsets where an env has no bounds."
                found = bounds()
                offset = np.r_[[float(v) for v in args.grasp_offset.split(",")], 0.0]
                p, ee = obj_pos(), np.asarray(obs.ee_pos, float)
                (o0, pd0), p0, ee0 = found[0], p[0], ee[0]
                com = com_pos() if args.grasp_at == "com" else None
                goals = []
                for i in range(n):
                    if found[i] is None:
                        ob = (o0[0] - p0 + p[i], o0[1] - p0 + p[i])
                        pb = (pd0[0] - ee0 + ee[i], pd0[1] - ee0 + ee[i])
                    else:
                        ob, pb = found[i]
                    centre = None if com is None else grasp_centre("com", ob, com[i])
                    goals.append(grasp_target(ob, pb, ee[i], args.grasp_dz, centre) + offset)
                if com is not None:
                    record.setdefault("com_env0", com[0].tolist())
                record.setdefault("aim", dict(object_bounds_env0=[o0[0].tolist(), o0[1].tolist()],
                                              pad_bounds_env0=[pd0[0].tolist(), pd0[1].tolist()],
                                              covered_envs=sum(f is not None for f in found)))
                return np.array(goals), found

            def to_robot(points):
                return np.array([np.asarray(env.to_robot_frame(i, np.r_[points[i], 0, 0, 0]), float)[:3]
                                 for i in range(n)])

            def reference_goals(obs):
                """``--grasp_at reference``: per env the EE goal (env frame) and the robot-frame orientation (rpy)
                of the R5.3 reference's grasp (``reference_rollouts.grasp_for`` / ``Hand.aim``)."""
                from scipy.spatial.transform import Rotation

                from tooling.physics import reference_rollouts as rr

                pads = np.asarray(env.reader._snapshot.finger_points, float)
                goals, rpy, facts = [], [], []
                for i in range(n):
                    spec = env.plan.env_specs[i]
                    hand = rr.Hand(np.asarray(obs.ee_pos, float)[i].copy(), np.asarray(obs.ee_quat, float)[i],
                                   pads[i].mean(axis=0), rr._unit(pads[i][1] - pads[i][0]))
                    surfaces = None
                    if args.envelope:       # the reference's envelope pinch (R5.3, A-R66.4)
                        from tooling.physics import hand_envelope as he

                        surfaces = he.object_surfaces(spec, env.preset.physics_family)
                    grasp = rr._pinch(spec, hand, rr.main_points(env, i), surfaces)
                    quat = hand.aim([0.0, 0.0, -1.0], grasp["closing"])
                    goal = hand.ee_for(grasp["point"], quat)
                    goals.append(goal)
                    rpy.append(np.asarray(env.to_robot_frame(i, np.r_[goal, Rotation.from_quat(quat).as_euler("xyz")]),
                                          float)[3:6])
                    facts.append(rr._facts(grasp, quat))
                record.setdefault("reference_grasp", facts)
                return np.array(goals), np.array(rpy)

            for variant in args.variants.split(","):
                rows = []
                try:
                    env.reset()
                    obs = env.warmup()
                    pose0 = np.array([robot_frame_ee_pose(env, i, obs.ee_pos[i], obs.ee_quat[i]) for i in range(n)])
                    ref = reference_goals(obs) if args.grasp_at == "reference" else None
                    if ref is not None:
                        pose0[:, 3:6] = ref[1]            # the carry runs at the reference's hand orientation

                    def go(xyz, grip, steps, tag):
                        nonlocal obs
                        for k in range(steps):
                            a = pose0.copy()
                            a[:, :3] = xyz
                            obs = env.step(np.concatenate([a, np.full((n, 1), grip)], axis=1)).obs
                            rows.append(sample(tag, obs))

                    if variant == "press":
                        record["variants"][variant] = run_press(env, h, obs, go, bounds, obj_pos, to_robot, args,
                                                                insts, record)
                        print(f"P8H {stem} {variant} ok rows={len(record['variants'][variant]['steps'])}", flush=True)
                        (out / f"{stem}.json").write_text(json.dumps(record, default=float))
                        continue
                    goal = approach_goals(obs)[0] if ref is None else ref[0]
                    if ref is not None:
                        approach_goals(obs)               # the aim record (bounds) for the summary
                    target = to_robot(goal)
                    above = target + np.array([0, 0, 0.12])
                    at = target
                    go(above, 1.0, 30, "above")
                    if variant == "close":
                        record["variants"][variant] = run_close(h, go, above, finger_gap, gid)
                        print(f"P8H {stem} {variant} ok", flush=True)
                        (out / f"{stem}.json").write_text(json.dumps(record, default=float))
                        continue
                    for k in range(1, 21):
                        go(above + (at - above) * k / 20, 1.0, 1, "descend")
                    go(at, 1.0, 5, "settle")
                    after = bounds()[0]
                    record.setdefault("approach", {})[variant] = between_pads(*after)
                    if variant == "action":
                        go(at, -1.0, 45, "squeeze")       # 3 s closing and held, command repeated every step
                    else:
                        # DroidFranka's gripper goal off: no Newton slew and no effort bound (effort_bounded_target),
                        # the raw closed target written once: what each engine's drive does with it on its own
                        env.drive._gripper_goal = None
                        set_gripper_target(h, h.robot.data.joint_pos.torch[:, gid:gid + 1] * 0 + closed)
                        for k in range(45):
                            env._physics()                # the substeps with the drive's control (arm held)
                            env._read()                   # the state read Env.step makes (judged, parked)
                            rows.append(sample("squeeze_direct", None))
                        record["variants"][variant] = rows
                        print(f"P8H {stem} {variant} ok rows={len(rows)}", flush=True)
                        (out / f"{stem}.json").write_text(json.dumps(record, default=float))
                        continue
                    lift = at + np.array([0, 0, 0.15])
                    for k in range(1, 16):
                        go(at + (lift - at) * k / 15, -1.0, 1, "lift")
                    go(lift, -1.0, 15, "hold1s")
                    go(lift, -1.0, 75, "hold5s")
                    side = lift + np.array([0, 0.2, 0])
                    for k in range(1, 7):                 # 20 cm in 0.4 s (0.5 m/s)
                        go(lift + (side - lift) * k / 6, -1.0, 1, "move")
                    go(side, -1.0, 8, "stop")
                    for k in range(1, 7):
                        go(side + (lift - side) * k / 6, -1.0, 1, "back")
                    go(lift, -1.0, 15, "end")
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    rows.append(dict(tag="error", error=f"{type(exc).__name__}: {exc}"))
                record["variants"][variant] = rows        # a press reaches here only with its error row
                print(f"P8H {stem} {variant} ok rows={len(rows)}", flush=True)
                (out / f"{stem}.json").write_text(json.dumps(record, default=float))
        finally:
            env.close()
    (out / f"{stem}.json").write_text(json.dumps(record, default=float))
    sys.stdout.flush()
    os._exit(0)


def run_close(h, go, above, finger_gap, gid) -> dict:
    """A-R35.6: open 1 s over the object, then close in the air through the action path for 2 s; per physics step
    (after ``scene.update``) the finger joint and the finger points' distance. ``closing_metrics`` on the host."""
    steps, phase = [], ["open"]
    original = h.scene.update

    def update(dt):
        original(dt)
        steps.append(dict(phase=phase[0], q=_np(h.robot.data.joint_pos)[:, gid].tolist(), gap=finger_gap().tolist()))

    go(above, 1.0, 15, "open")
    h.scene.update = update
    try:
        go(above, 1.0, 2, "open")
        phase[0] = "close"
        go(above, -1.0, 30, "close")
    finally:
        h.scene.update = original
    dt = float(h.dt)
    close = [k for k, st in enumerate(steps) if st["phase"] == "close"]
    gap = np.array([steps[k]["gap"] for k in close])                  # (T, N)
    start = close[0] - 1 if close and close[0] > 0 else (close[0] if close else 0)
    gap = np.vstack([np.asarray(steps[start]["gap"])[None], gap]) if close else gap
    t = np.arange(len(gap)) * dt
    metrics = [closing_metrics(t, gap[:, i]) for i in range(gap.shape[1])] if len(gap) > 1 else []
    return dict(steps=steps, dt=dt, metrics=metrics)


def contact_material(env, family, main_leaf) -> dict:
    """What env 0's pads and main object step with for twisting and rolling (module docstring), grouped."""
    root = "/World/envs/env_0"
    robot = f"{root}/Robot"

    def group(label):
        if is_pad(label, robot):
            return "pads"
        if under(label, f"{root}/{main_leaf}"):
            return "main"
        return None

    rows = []
    if family == "newton":
        from realm.sim import newton_access

        model = newton_access.model()
        arrays = {k: getattr(model, a).numpy() for k, a in (("mu", "shape_material_mu"),
                                                            ("torsional", "shape_material_mu_torsional"),
                                                            ("rolling", "shape_material_mu_rolling"))
                  if getattr(model, a, None) is not None}
        for s, label in enumerate(str(v) for v in model.shape_label):
            g = group(label)
            if g:
                rows.append(dict(group=g, **{k: a[s] for k, a in arrays.items()}))
        return dict(engine="newton", groups=material_groups(rows), shapes=len(rows))
    from pxr import Usd, UsdPhysics

    stage = env.h.scene.stage
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        g = group(str(prim.GetPath()))
        if not g:
            continue
        vals = {}
        for key, attr in (("torsional_patch_radius", "physxCollision:torsionalPatchRadius"),
                          ("min_torsional_patch_radius", "physxCollision:minTorsionalPatchRadius")):
            a = prim.GetAttribute(attr)
            vals[key] = a.Get() if a and a.HasAuthoredValue() else 0.0
        rows.append(dict(group=g, **vals))
    out = dict(engine="physx", groups=material_groups(rows), shapes=len(rows),
               note="unauthored torsional patch radius = PhysX default 0 (torsion only from the patch's points)")
    try:
        hd = env.h.env_objects[0][env.plan.env_specs[0].main_object().name]
        view = hd.asset.root_view
        props = _np(view.get_material_properties()).reshape(view.count, -1, 3)[hd.inst]
        out["main_material_rows"] = sorted({tuple(round(float(x), 4) for x in r) for r in props})
    except Exception as exc:  # noqa: BLE001
        out["main_material_error"] = f"{type(exc).__name__}: {exc}"
    return out


def run_press(env, h, obs, go, bounds, obj_pos, to_robot, args, insts, record) -> dict:
    """P8.5.4: close in the air, press down at ``--press_speed`` to ``--press_depth`` past the contact height, hold,
    raise; the monitor reads after every ``scene.update`` (once per physics step)."""
    n = env.num_envs
    found = bounds()
    (olo, ohi), (plo, _) = found[0]
    ee = np.asarray(obs.ee_pos, float)
    p = obj_pos()
    tip_below_ee = plo[2] - ee[0, 2]
    contact = np.empty(n)
    xy = np.empty((n, 2))
    for i in range(n):
        (lo, hi) = found[i][0] if found[i] is not None else (olo - p[0] + p[i], ohi - p[0] + p[i])
        xy[i] = (lo[:2] + hi[:2]) / 2
        contact[i] = hi[2] if args.press_on == "object" else lo[2]      # the table top under a resting object
        if args.press_on == "table":
            xy[i, 1] += args.press_offset
    pads_from_ee = ((found[0][1][0] + found[0][1][1]) / 2)[:2] - ee[0, :2]     # env 0's; same pose in every env
    ee_xy = xy - pads_from_ee
    record["press"] = dict(on=args.press_on, contact_z_env0=float(contact[0]), speed=args.press_speed,
                           depth=args.press_depth, tip_below_ee=float(tip_below_ee))

    gravity_robot = not bool(getattr(env.definition, "disable_gravity", False))
    arm = list(h.arm_joint_ids)
    limits = np.abs(_np(h.robot.data.joint_effort_limits)[:, arm])
    main_asset = h.env_objects[0][record["main"]].asset
    root_idx = env._root_sensor_idx
    sensor = h.sensors[h.contacts.robot_main_key]
    steps, phase = [], ["approach"]
    original = h.scene.update

    def update(dt):
        original(dt)
        net = np.linalg.norm(_np(sensor.data.net_normal_forces_w), axis=-1)       # (N, S)
        if root_idx is not None:
            net[:, root_idx] = 0.0
        fingers, *_ = env._contact_tensors()
        tau = _np(h.robot.data.applied_torque) if hasattr(h.robot.data, "applied_torque") else None
        qd = _np(h.robot.data.joint_vel)
        steps.append(dict(phase=phase[0], robot_force=net.sum(axis=1).tolist(),
                          pads_on_main=np.asarray(fingers, float).sum(axis=1).tolist(),
                          arm_torque_ratio=(np.zeros(n) if tau is None else
                                            (np.abs(tau[:, arm]) / np.maximum(limits, 1e-9)).max(axis=1)).tolist(),
                          drive_power=(np.zeros(n) if tau is None else (tau * qd).sum(axis=1)).tolist(),
                          robot_energy=energy_of(h.robot.data, gravity=gravity_robot).tolist(),
                          object_energy=energy_of(main_asset.data, rows=insts).tolist(),
                          obj_z=obj_pos()[:, 2].tolist()))

    h.scene.update = update
    try:
        start = contact + PRESS_START_M
        point = np.c_[ee_xy, start - tip_below_ee]
        go(to_robot(point), -1.0, 30, "close")                       # move over and close in the air
        phase[0] = "press"
        for z in press_heights(0.0, -(PRESS_START_M + args.press_depth), args.press_speed):
            go(to_robot(np.c_[ee_xy, start + z - tip_below_ee]), -1.0, 1, "press")
        phase[0] = "hold"
        go(to_robot(np.c_[ee_xy, contact - args.press_depth - tip_below_ee]), -1.0, int(PRESS_HOLD_S * CONTROL_HZ),
           "hold")
        phase[0] = "raise"
        go(to_robot(point), -1.0, 15, "raise")
    finally:
        h.scene.update = original
    return dict(steps=steps, summary=press_result(steps, float(h.dt)), dt=float(h.dt),
                gravity_on_robot=gravity_robot)


if __name__ == "__main__":
    main()
