"""A-R14.2 host: does the drawers' interaction path stay outside the shipped IK's joint-limit keep-out?

    uv run --with usd-core==26.11 python -m tooling.physics.drawer_reach share --out tmp/r15/drawer_reach.json
    uv run --with usd-core==26.11 python -m tooling.physics.drawer_reach shift --task open_drawer

The shipped EE controller's IK (dm_robotics' Cartesian 6D velocity effector, ``realm/robots/robot_ik/
robot_ik_solver.py``) keeps every joint ``MIN_DISTANCE_FROM_JOINT_LIMIT`` (0.3 rad; REALM 1.x the same,
``realm/robots/robot_ik/robot_ik_solver.py:32`` in 1.x) from its limit. This checks, on the Panda DH model
(``tests/fakes/franka.py``, the controller's panda.xml chain) with damped least squares projected into the limits
less that margin and restarted from fixed postures, whether every command of the R5.3 script's interaction
(open: approach, close, pull; close: front, push) is reached within 2 mm / 1 deg: ``share`` over every ready
setting x seeds 1234 / 2026 x 16 rollouts; ``shift`` the smallest horizontal move of the cabinet (away from or
toward the robot along the drawer's axis) that makes the Default plan clear. The controller is not changed; a rule
would be plan-side. Not the dm_robotics QP itself (container-only venv): it slows joints near the margin rather
than clamping them, so R1.4 measures the effect through physics.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

KEEP_OUT_RAD = 0.3
POS_TOL, ANG_TOL = 2e-3, math.radians(1.0)
PHASES = dict(open_drawer=("approach", "close", "pull"), close_drawer=("front", "push"))
SEEDS, ROLLOUTS = (1234, 2026), 16


def _restarts(q0, count=24):
    from tests.fakes.franka import random_q

    return [np.asarray(q0, float)] + list(random_q(np.random.default_rng(0), count, margin=KEEP_OUT_RAD + 0.05))


def path_residual(spec, handle, task: str, margin: float = KEEP_OUT_RAD, stride: int = 3) -> dict:
    """The worst (position m, angle rad, command tag) over the interaction commands of ``spec``'s script, each solved
    within the limits less ``margin`` (warm start along the script, restarts where it misses)."""
    from scipy.spatial.transform import Rotation

    from tests.fakes.franka import solve_ik
    from tooling.physics import reference_rollouts as rr

    hand = rr.Hand.at_reset(spec)
    cmds = [c for c in rr.expand(rr.drawer_script(spec, hand, handle), hand) if c.tag in PHASES[task]]
    cmds = cmds[::stride] + cmds[-1:]
    base = np.r_[spec.robot.position[:2], spec.robot.position[2] + spec.robot.base_height]
    q = np.asarray(spec.robot.reset_joint_pos, float)
    worst = (0.0, 0.0, None)
    for c in cmds:
        target = (c.ee - base, Rotation.from_quat(c.quat).as_matrix())
        q, e, a = solve_ik(*target, q, iters=300, margin=margin)
        if e > POS_TOL or a > ANG_TOL:
            for start in _restarts(spec.robot.reset_joint_pos):
                q2, e2, a2 = solve_ik(*target, start, iters=300, margin=margin)
                if e2 + 0.1 * a2 < e + 0.1 * a:
                    q, e, a = q2, e2, a2
                if e <= POS_TOL and a <= ANG_TOL:
                    break
        if e + 0.1 * a > worst[0] + 0.1 * worst[1]:
            worst = (e, a, c.tag)
    return dict(pos_m=float(worst[0]), ang_rad=float(worst[1]), tag=worst[2],
                clear=bool(worst[0] <= POS_TOL and worst[1] <= ANG_TOL))


def _handle(main):
    from tooling.physics.drawer_feasibility import _handle as handle_of

    return handle_of(main, False)[0]


def share(seeds=SEEDS, rollouts=ROLLOUTS, margin=KEEP_OUT_RAD) -> list:
    "Per (task, setting, seed, rollout): the interaction path's residual within the keep-out (geometry deduplicated)."
    from tooling.gallery.cells import kinds
    from tooling.physics import reference_rollouts as rr

    rows, cache = [], {}
    for task in PHASES:
        for kind in kinds():
            for seed in seeds:
                try:
                    specs = rr.plan_specs(task, kind, seed, rollouts)
                except NotImplementedError:
                    break
                for k, spec in enumerate(specs):
                    main = spec.main_object()
                    handle = _handle(main)
                    key = (task, *np.round(np.r_[handle["bar"], handle["out"], spec.robot.position], 5),
                           handle["openness"])
                    if key not in cache:
                        cache[key] = path_residual(spec, handle, task, margin)
                    rows.append(dict(task=task, kind=kind, seed=seed, rollout=k, **cache[key]))
    return rows


def shifted(spec, d: float):
    "A copy of ``spec`` with its cabinet moved ``d`` m horizontally along the drawer's pull axis (> 0: away from it)."
    import copy

    out = copy.deepcopy(spec)
    main = out.main_object()
    handle = _handle(spec.main_object())
    axis = np.asarray(handle["out"], float)
    axis[2] = 0.0
    axis /= np.linalg.norm(axis)
    main.position = (np.asarray(main.position, float) - axis * d).tolist()
    return out


def shift_search(task="open_drawer", seed=1234, steps=np.arange(-0.08, 0.0801, 0.01), margin=KEEP_OUT_RAD) -> list:
    "The Default plan's residual with the cabinet moved by each ``steps`` (m, > 0: away along -out)."
    from tooling.physics import reference_rollouts as rr

    spec = rr.plan_specs(task, "Default", seed, 1)[0]
    rows = []
    for d in steps:
        s = shifted(spec, float(d))
        rows.append(dict(shift_m=round(float(d), 3), **path_residual(s, _handle(s.main_object()), task, margin)))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sh = sub.add_parser("share")
    sh.add_argument("--out", type=Path, required=True)
    sh.add_argument("--margin", type=float, default=KEEP_OUT_RAD)
    sf = sub.add_parser("shift")
    sf.add_argument("--task", default="open_drawer")
    sf.add_argument("--margin", type=float, default=KEEP_OUT_RAD)
    args = parser.parse_args(argv)
    if args.cmd == "share":
        rows = share(margin=args.margin)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1) + "\n")
        from collections import defaultdict

        by = defaultdict(list)
        for r in rows:
            by[r["task"], r["kind"]].append(r)
        for (task, kind), rs in by.items():
            worst = max(rs, key=lambda r: r["pos_m"] + 0.1 * r["ang_rad"])
            print(f"{task:13s} {kind:9s} clear {sum(r['clear'] for r in rs):3d}/{len(rs):3d}  worst "
                  f"{worst['pos_m'] * 1000:6.1f} mm {math.degrees(worst['ang_rad']):5.2f} deg ({worst['tag']})")
        print(f"all: {sum(r['clear'] for r in rows)}/{len(rows)} clear")
        return 0
    for r in shift_search(args.task, margin=args.margin):
        print(f"shift {r['shift_m']:+.3f} m: {r['pos_m'] * 1000:6.1f} mm {math.degrees(r['ang_rad']):5.2f} deg "
              f"({r['tag']}) {'clear' if r['clear'] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
