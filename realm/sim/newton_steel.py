"""Steel (``newton.solvers.SolverSteel``, Skild AI) as a REALM physics backend: ``--sim_preset steel``.

Steel 0.2 = skild-ai/steel a8471c4 (2026-11-19), whose solver pin is skild-ai/newton@f6fc82a8b (Newton 1.9.0.dev0).
The solver layer follows Isaac Lab main #8940 (``SteelSolverCfg`` / ``SteelSolver``), ported onto the Isaac Lab
3.0.0 manager API REALM runs on: ``realm.sim.steel_manager.NewtonSteelManager`` (like 3.0.0's
``NewtonFeatherstoneManager``). This module is host-importable; Newton 1.9 name shims are ``realm.sim.newton_compat``.
Everything else of the Newton path (USD import, collision pipeline, colliders, OVRTX, scoring) is shared with
MuJoCo-Warp: Steel is one solver option of the Newton family, not a copy of it.

Settings follow Skild's porting guide (agents/workflows/port-from-physx, steps/size-capacities and
examples/docs/steel_tuning/guide.md):

- joint limits, joint velocity limits and joint friction are OFF by default in Steel: all three are enabled;
- ``drive_mode="rows"``: the PD drive is a PGS row whose impulse is clamped, so effort limits bound the whole
  reaction (the default "augmented" drive exceeds them under load);
- capacities are fixed per world and an overflow drops rows: ``row_watermark=True``, every run reads
  :func:`capacity_report` and refuses a run with dropped rows; capacities are 1.3x the measured high-water mark;
- friction anchors (``friction_anchor_beta=None`` -> 0.2) and no contact warm start for anything held;
- ``deterministic=RUN_TO_RUN`` under ``--deterministic`` (Isaac Lab forwards its mode to the solver).

Gravity: REALM spawns DROID, G1 and YAM links gravity-free (``physxRigidBody:disableGravity``; ``mjc:gravcomp`` on
MuJoCo-Warp). Steel honours neither, so every substep the generalised gravity force ``g(q)`` of each articulation
with gravity-compensated bodies is added to ``control.joint_f`` (Newton's own inverse dynamics), clipped to the
joint effort limit, and the controller's force is restored after the substep (track S, A-S1 on ``steel-s2b``).

Isaac Lab 3.0.0 references: isaaclab_newton/physics/featherstone_manager.py (solver subclass pattern),
newton_manager.py:1535 (``_step_solver``), :1437 (``_filter_solver_kwargs``), :1450 (deterministic validation).
"""
from __future__ import annotations

import re

import numpy as np

from realm.assets.contact_material import COMBINE
from realm.sim.solver_overflow import Counters

#: Constraint-row capacities per world: 1.3x the high-water mark of the robots REALM spawns (track S, S-STATUS
#: 2026-11-20: DROID 75, G1 94, G1D 99, Unitree 172, YAM 42, YAM_bimanual 84 rows at 1.3x), plus the task objects'
#: contacts; the twin runs' watermarks are logged by :func:`capacity_report` and must stay below these.
STEEL_ARTICULATION_ROWS = 256
#: Free-body rows are scene dependent, so the capacity is sized per model before the solver is built
#: (:func:`free_body_rows`): STEEL_FREE_BODY_ROWS_PER_BODY rows per free body of the busiest world, x1.3, floor 1024.
#: Measured: twin Default cells 369 rows at most for ~12 free bodies (~31 per body); 64 per body doubles that.
#: STEEL_FREE_BODY_ROWS is the floor and the cfg default (the manager replaces it with the sized value).
STEEL_FREE_BODY_ROWS = 1024
STEEL_FREE_BODY_ROWS_PER_BODY = 64
STEEL_CAPACITY_MARGIN = 1.3

#: The friction / restitution combine mode of every contact on Steel: REALM's one contact-material rule
#: (realm.assets.contact_material.COMBINE, the engines' max). Steel averages by default and reads no USD mode.
STEEL_COMBINE = COMBINE

#: Steel's constructor options of the ``steel`` preset (names as in ``SolverSteel.__init__``).
STEEL_OPTIONS = dict(
    # 24 PGS sweeps, not Steel's 12: the centred-block hold probe needs them to match MuJoCo-Warp's in-grip rotation
    # (1 vs 2-4 deg); the cost at 64 DROID worlds was +8 % blind step time (138 -> 149 ms, 2026-11-22).
    iterations=24,
    baumgarte=0.2,
    enable_joint_limits=True,
    enable_joint_velocity_limits=True,
    enable_joint_friction=True,
    drive_mode="rows",
    articulation_constraint_max=STEEL_ARTICULATION_ROWS,
    free_body_constraint_max=STEEL_FREE_BODY_ROWS,
    row_watermark=True,
    warn_constraint_overflow=True,
    friction_anchor_beta=None,
    contact_warmstart=False,
    # Torsional friction on the finger pads (articulated contacts only; CUDA): the device path plus a positive
    # ``steel:min_torsional_patch_radius`` on the pad shapes (STEEL_PAD_TORSION_RADIUS), fixed_normal friction.
    contact_torsion_device=True,
    # Material combine: one rule for every engine (realm.assets.contact_material); Steel must be told.
    friction_combine=STEEL_COMBINE,
    restitution_combine=STEEL_COMBINE,
)

#: Spin radius [m] written as ``steel:min_torsional_patch_radius`` on every pad shape (the links
#: ``realm.sim.newton_pad_friction`` names); 0.02 held a spinning object in the standalone check (5.0 -> 0.0 rad/s).
STEEL_PAD_TORSION_RADIUS = 0.02


#: Velocity limit [rad/s or m/s] written on the gripper DOFs on Steel: Steel's velocity-limit rows on a closing
#: gripper's linkage halved the pad force (36 vs 63 N on Newton / PhysX, hand probe 2026-11-22); the gripper's
#: closing speed is bounded by its drive (effort limit) instead. Arm and task joints keep their limits.
STEEL_GRIPPER_VELOCITY_LIMIT = 1.0e6

_gripper_joints: tuple = ()   # joint-name patterns of the robot's gripper (realm.sim.newton_setup.before_reset)


def set_gripper_joints(patterns) -> None:
    "The gripper joints (names or regular expressions) the robot config declares, for the next model."
    global _gripper_joints
    _gripper_joints = tuple(str(p) for p in patterns or ())


def gripper_joints() -> tuple:
    return _gripper_joints


def gripper_dofs(joint_labels, joint_qd_start, patterns) -> list:
    """DOF indices of the joints whose last path element fully matches a pattern (plain names match themselves).
    ``joint_qd_start``: (J + 1,) start of each joint's DOFs. Plain lists, so it is testable without Newton."""
    regexes = [re.compile(p) for p in patterns]
    starts = list(joint_qd_start)
    dofs = []
    for j, label in enumerate(joint_labels):
        name = str(label).rsplit("/", 1)[-1]
        if any(r.fullmatch(name) for r in regexes):
            dofs.extend(range(int(starts[j]), int(starts[j + 1])))
    return dofs


_active = False   # set by realm.sim.steel_manager while a Steel solver is built in this process
_solver = None


def set_steel_active(active: bool, solver=None) -> None:
    "Recorded by ``NewtonSteelManager`` when it builds (True, with its solver) and clears (False) its solver."
    global _active, _solver
    _active, _solver = bool(active), (solver if active else None)


def world_overflow(count: int):
    """(count,) bool: worlds whose rows Steel dropped for capacity since the solver was built (a dropped global row
    marks every world), or None when no Steel solver runs. One host read of ``constraint_overflow``."""
    if not _active or _solver is None:
        return None
    flags = _solver.constraint_overflow.numpy().astype(bool)
    worlds = flags[:-1]
    out = worlds[:count] if len(worlds) >= count else np.pad(worlds, (0, count - len(worlds)))
    return out | bool(flags[-1])


def steel_active() -> bool:
    "Whether this process's Newton solver is Steel (``realm.sim.newton_setup.after_reset`` skips MuJoCo-only rows)."
    return _active


#: This solver's name in logs, and its active flag, as ``realm.sim.solvers`` reads a solver module.
SOLVER_NAME = "Steel"
solver_active = steel_active


def is_steel(solver) -> bool:
    "Whether ``solver`` (``NewtonManager._solver``) is Steel."
    return type(solver).__name__ == "SolverSteel"


def quat_rotate_xyzw(q, v) -> np.ndarray:
    "Rotate ``v`` (3,) by the unit quaternion ``q`` (x, y, z, w)."
    x, y, z, w = (float(c) for c in q)
    u = np.array([x, y, z])
    v = np.asarray(v, np.float64)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def pad_box(vertices, scale, position, quat_xyzw):
    """The box that replaces a mesh finger pad on Steel: fitted to the pad's scaled vertices in the shape frame.

    Returns (position (3,), quaternion (4,), half extents (3,)) of the box shape on the same body: the shape
    frame keeps its rotation and moves to the centre of the vertices' bounds. Steel's torsion rows take boxes,
    not meshes (contact_torsion.py:47); everything else about the pad (body, material, gap) stays."""
    points = np.asarray(vertices, np.float64).reshape(-1, 3) * np.asarray(scale, np.float64)
    lower, upper = points.min(axis=0), points.max(axis=0)
    centre, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    half = np.maximum(half, 1.0e-4)        # a flat pad mesh still gets a 0.2 mm thick box
    return np.asarray(position, np.float64) + quat_rotate_xyzw(quat_xyzw, centre), np.asarray(quat_xyzw, np.float64), half


def free_body_rows(free_bodies_per_world: int, per_body: int = STEEL_FREE_BODY_ROWS_PER_BODY,
                   margin: float = STEEL_CAPACITY_MARGIN, floor: int = STEEL_FREE_BODY_ROWS) -> int:
    "Free-body row capacity per world for a scene whose busiest world has ``free_bodies_per_world`` free bodies."
    return max(int(floor), int(np.ceil(margin * per_body * max(0, int(free_bodies_per_world)))))


def free_bodies_per_world(joint_type, joint_world, free_type: int) -> int:
    """Free bodies of the busiest world: joints of ``free_type`` (Newton's FREE) per ``joint_world`` entry (-1:
    global, counted in every world). Plain arrays, so it is testable without Newton."""
    joint_type, joint_world = np.asarray(joint_type), np.asarray(joint_world)
    free = joint_type == int(free_type)
    shared = int((free & (joint_world < 0)).sum())
    local = joint_world[free & (joint_world >= 0)].astype(np.int64)
    busiest = int(np.bincount(local).max()) if len(local) else 0
    return busiest + shared


def overflow_counters(watermarks: dict, overflow_flags, capacities: tuple):
    """Steel's row watermarks and per-world overflow flags as ``realm.sim.solver_overflow.Counters`` (the report
    columns constraint_rows_dropped / nefc_* / ncon_* MuJoCo-Warp fills): nefc_peak = articulation + free-body rows
    requested at the high-water mark (all worlds), nefc_over = 1 for a world that dropped rows (Steel flags worlds,
    it does not count substeps), ncon_peak = the largest contact count, ncon_over = 0 (Steel's contact drops land in
    the world flags)."""
    flags = np.asarray(overflow_flags, bool).reshape(-1)
    worlds = flags[:-1] | bool(flags[-1]) if len(flags) else flags
    rows = int(watermarks.get("articulation_raw_high_water", 0)) + int(watermarks.get("free_body_raw_high_water", 0))
    return Counters(nefc_peak=np.full(len(worlds), rows, np.int64), nefc_over=worlds.astype(np.int64),
                    nacon_peak=int(watermarks.get("contact_high_water", 0)), nacon_over=0,
                    njmax=int(sum(capacities)), naconmax=0)


def capacity_report(solver) -> dict:
    """Row watermarks and overflow of a Steel solver: ``{"watermarks": {...}, "overflow": str | None}``."""
    report = dict(watermarks={}, overflow=None)
    try:
        report["watermarks"] = {k: int(v) for k, v in solver.constraint_row_watermarks().items()}
    except Exception as exc:  # watermarks need row_watermark=True
        report["watermarks"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        solver.check_constraint_capacity()
    except Exception as exc:
        report["overflow"] = f"{type(exc).__name__}: {exc}"[:400]
    return report
