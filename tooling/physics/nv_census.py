"""MuJoCo DOF per Newton world (nv) of every cell, from its plan alone: no simulator, host-only.

    uv run python -m tooling.physics.nv_census --out tmp/code-quality/nv_census [--workers 8]
    uv run python -m tooling.physics.nv_census --check G1D G1/put_fruit_on_plate VB-POSE 1234 2 [--repeats 4]

The second form checks one cell before a ``--deterministic`` Newton run: it exits 1 when any wave of its rollouts
has nv over 60 (2 when the cell cannot be planned). A twin is named ``REALM_DROID10_TWIN/<task>``; DROID takes twins.

Writes ``cells.csv`` (one row per rollout: engine, robot, suite, task, kind, seed, rollout, nv and what makes it up)
and ``summary.txt``. ``--deterministic`` on Newton pins MuJoCo-Warp's dense Jacobian, which refuses nv > 60
(realm/sim/newton_dense_limit.py); without the flag the solver keeps ``auto`` and has no such limit.

The count follows how the builders spawn a plan (each world holds the same entities, so waves do not add up):
the robot's own DOF, 6 per free or kinematic body (a kinematic body keeps its free joint on Newton), and an
articulated object's joints plus 6 when its root is free. Static colliders (the shared table, conveyor, ground)
have none. A fixed SimReady package counts as one kinematic body; packages with several bodies would count more,
which only the built model shows (``newton: nv = ...`` line of every Newton build).
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tooling.common import ROOT, twin_background, twin_config

#: MuJoCo-Warp 3.12.0 io.py put_model: dense refuses nv above this (realm.sim.newton_dense_limit.DENSE_NV_MAX).
DENSE_NV_MAX = 60
#: A free (or kinematic) rigid body's free joint.
FREE_DOF = 6
#: Robot DOF on Newton, from the built models' ``newton: nv = ...`` lines (tmp/code-quality/nv_census/gpu/).
ROBOT_DOF = {"DROID": 13, "G1D": 19, "YAM": 8, "YAM_crank_bimanual_aligned_pd_control": 16}
#: Shared robots of the twin matrix (tooling/physics/twin_matrix.py ROBOTS without DROID).
SHARED_ROBOTS = ("G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control")
#: The twin matrix's seeds (first rollout each) and the suite's default seed, whose REPEATS rollouts are all planned.
SEEDS = (0, 1234, 2026)
SUITE_SEED = 1234
#: Rollouts per cell (wiki/Cluster-and-Parallel-Runs.md, examples/04_vector_evaluate.py) and DROID's wave size.
REPEATS = 25
DROID_WAVE = 4
SHARED_SUITES_DIR = ROOT / "realm/config/tasks"
FIELDS = ("engine", "robot", "suite", "task", "kind", "seed", "rollout", "status", "nv", "over", "robot_dof",
          "free", "kinematic", "articulated", "articulated_dof", "pool", "foam_balls", "objects", "reason")


def articulated_joints(asset_key, registry, articulation=None) -> int:
    """Joints of an articulated object: the registry's list, else the one joint its plan names."""
    entry = registry.get(asset_key or "", {}).get("articulated")
    if entry:
        return len(entry["joints"])
    return 1 if articulation else 0


def count(robot_dof: int, bodies: list) -> dict:
    """The row's DOF columns from ``bodies``: (name, kind, joints, free root) with kind free|kinematic|articulated|pool|foam."""
    kinds = Counter(kind for _, kind, _, _ in bodies)
    art_dof = sum(joints + (FREE_DOF if free_root else 0) for _, kind, joints, free_root in bodies
                  if kind == "articulated")
    rigid = sum(1 for _, kind, _, _ in bodies if kind != "articulated")
    nv = robot_dof + FREE_DOF * rigid + art_dof
    return dict(nv=nv, over=int(nv > DENSE_NV_MAX), robot_dof=robot_dof, free=kinds["free"],
                kinematic=kinds["kinematic"], articulated=kinds["articulated"], articulated_dof=art_dof,
                pool=kinds["pool"], foam_balls=kinds["foam"],
                objects=";".join(f"{name}:{kind}" + (f"+{joints}j" if kind == "articulated" else "")
                                 for name, kind, joints, _ in bodies))


def shared_bodies(wave: dict, registry) -> list:
    """Bodies of a shared-engine wave dict (``twin_transfer.shared_view`` applied), as SceneBuilder spawns them."""
    from realm.environments.task_specs import asset_key

    spec = wave["task"]
    out = []
    for o in spec["objects"] + list(wave.get("pool") or []):
        asset = o["asset"]
        role_kind = "pool" if o.get("role") == "pool" else None
        if asset["source"] == "droid_twin":
            fields = asset["object"]
            articulation, fixed = fields.get("articulation"), bool(fields.get("fixed_base"))
            key = None
        else:
            key = asset_key(asset)
            articulation = (registry.get(key or "", {}) or {}).get("articulated")
            fixed = bool(o.get("fixed_base"))
        if articulation:
            out.append((o["name"], "articulated", articulated_joints(key, registry, articulation), not fixed))
        else:
            out.append((o["name"], role_kind or ("kinematic" if fixed else "free"), 0, False))
    twin = (spec.get("scene") or {}).get("droid_twin")
    for index, fields in enumerate((twin or {}).get("scenery") or []):     # twins.configure_scenery: kinematic
        out.append((fields["name"], "kinematic", 0, False))
    # realm.sim.shared_physics.foam_ball_count (a torch module): the pour's rigid foam balls
    out += [(f"pill_{i}", "foam", 0, False) for i in range(int((spec.get("rubric") or {}).get("n_foam_balls", 0)))]
    return out


def droid_bodies(env_spec, registry) -> list:
    """Bodies of one DROID env (scene_builder): every object, the fixed ones kinematic, and the mounting desk."""
    out = []
    for o in env_spec.objects:
        if o.is_articulated:
            out.append((o.name, "articulated", articulated_joints(None, registry, o.articulation), not o.fixed_base))
        else:
            out.append((o.name, "kinematic" if o.fixed_base else "free", 0, False))
    out.append(("DroidMountingDesk", "kinematic", 0, False))       # droid_support: kinematic on Newton
    return out


def _row(engine, robot, suite, task, kind, seed, rollout, status="ready", reason="", **dof):
    return dict(engine=engine, robot=robot, suite=suite, task=task, kind=kind, seed=seed, rollout=rollout,
                status=status, reason=reason, **dof)


def shared_twin_rows(job) -> list:
    """A shared robot on one twin, kind and seed: rollouts 0..repeats-1, one env per wave (twin_transfer)."""
    import numpy as np

    from realm.environments.shared_planner import build_plan
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.task_specs import registry
    from realm.environments.twin_transfer import shared_view
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    robot, task, kind, seed, repeats = job
    profile, reg = ROBOTS[robot](), registry()
    rng = np.random.default_rng(seed)
    rows = []
    for rollout in range(repeats):
        try:
            plan = build_plan(twin_config(task), profile, rng, [rollout], kind, twin_background(task), seed=seed)
        except UnsupportedCell as exc:
            return rows + [_row("shared", robot, "REALM_DROID10_TWIN", task, kind, seed, rollout, "refused", str(exc))]
        except Exception as exc:  # noqa: BLE001 -- a census row, not a crash
            return rows + [_row("shared", robot, "REALM_DROID10_TWIN", task, kind, seed, rollout, "error",
                                f"{type(exc).__name__}: {exc}")]
        rows.append(_row("shared", robot, "REALM_DROID10_TWIN", task, kind, seed, rollout,
                         **count(ROBOT_DOF[robot], shared_bodies(shared_view(plan, profile), reg))))
    return rows


def shared_suite_rows(job) -> list:
    """A shared robot on one catalogue task, kind and seed, waved as shared_eval._evaluate waves it (4 envs)."""
    import numpy as np

    from realm.environments.shared_planner import build_plan
    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.task_specs import load_spec, registry
    from realm.environments.waves import wave_size
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    robot, suite, task, kind, seed, repeats, wave = job
    profile, reg = ROBOTS[robot](), registry()
    spec = load_spec(f"{suite}/{task}")
    num_envs = wave_size(kind, "shared", wave)
    rng = np.random.default_rng(seed)
    rows = []
    for start in range(0, repeats, num_envs):
        run_ids = list(range(start, min(start + num_envs, repeats)))
        try:
            plan = build_plan(spec, profile, rng, run_ids, kind, "studio")
        except UnsupportedCell as exc:
            return rows + [_row("shared", robot, suite, task, kind, seed, start, "refused", str(exc))]
        except Exception as exc:  # noqa: BLE001
            return rows + [_row("shared", robot, suite, task, kind, seed, start, "error", f"{type(exc).__name__}: {exc}")]
        dof = count(ROBOT_DOF[robot], shared_bodies(plan, reg))
        rows += [_row("shared", robot, suite, task, kind, seed, r, **dof) for r in run_ids]
    return rows


def droid_rows(job) -> list:
    """DROID on one twin, kind and seed: eval.py's waves of DROID_WAVE envs, nv per env (worlds are uniform)."""
    from dataclasses import replace

    import numpy as np

    from realm.environments.capabilities import UnsupportedCell
    from realm.environments.planner import PlanRequest, build_plan, default_catalog
    from realm.environments.task_specs import registry
    from realm.environments.waves import wave_size

    task, kind, seed, repeats, wave = job
    reg, catalog = registry(), default_catalog()
    num_envs = wave_size(kind, "droid", wave, twin_background(task))
    request = PlanRequest(twin_config(task), kind, num_envs, np.random.default_rng(seed), catalog=catalog, seed=seed)
    rows = []
    for start in range(0, repeats, num_envs):
        run_ids = list(range(start, min(start + num_envs, repeats)))
        try:
            plan = build_plan(replace(request, num_envs=len(run_ids), run_ids=run_ids))
        except (UnsupportedCell, NotImplementedError) as exc:
            return rows + [_row("droid", "DROID", "REALM_DROID10_TWIN", task, kind, seed, start, "refused", str(exc))]
        except Exception as exc:  # noqa: BLE001
            return rows + [_row("droid", "DROID", "REALM_DROID10_TWIN", task, kind, seed, start, "error",
                                f"{type(exc).__name__}: {exc}")]
        for run_id, env_spec in zip(run_ids, plan.env_specs):
            rows.append(_row("droid", "DROID", "REALM_DROID10_TWIN", task, kind, seed, run_id,
                             **count(ROBOT_DOF["DROID"], droid_bodies(env_spec, reg))))
    return rows


def jobs(robots, seeds, suites):
    """Every cell: DROID and the shared robots on the twins, the shared robots on the catalogue suites."""
    from tooling.gallery.cells import kinds, tasks

    twins, all_kinds = tasks()[0], kinds()
    runs = [(seed, REPEATS if seed == SUITE_SEED else 1) for seed in seeds]
    out = [(droid_rows, (task, kind, *run, DROID_WAVE)) for task in twins for kind in all_kinds for run in runs]
    out += [(shared_twin_rows, (robot, task, kind, *run)) for robot in robots for task in twins
            for kind in all_kinds for run in runs]
    for suite in suites:
        for path in sorted((SHARED_SUITES_DIR / suite).glob("*.yaml")):
            out += [(shared_suite_rows, (robot, suite, path.stem, kind, *run, DROID_WAVE)) for robot in robots
                    for kind in all_kinds for run in runs]
    return out


def _run(job):
    fn, args = job
    return fn(args)


def robot_alone() -> list:
    """(profile, DOF on Newton or None, arm + finger joints of the profile) for every shared profile and DROID."""
    from realm.robots.registry import shared_profiles

    ROBOTS = shared_profiles()

    out = [("DROID", ROBOT_DOF["DROID"], "7 arm + 6 Robotiq 2F-85 (finger_joint, 5 mimic / passive)")]
    for key, make in ROBOTS.items():
        profile = make()
        joints = sum(len(v) for v in profile.arm_joints.values()) + sum(len(v) for v in profile.finger_joints.values())
        waist = 1 if getattr(profile, "waist_joint", None) and str(profile.usd_path).endswith("g1d_waist.usd") else 0
        out.append((key, ROBOT_DOF.get(key), f"{joints} arm+finger" + (" + 1 waist (torso_Joint)" if waist else "")))
    return out


def summarize(rows) -> str:
    ready = [r for r in rows if r["status"] == "ready"]
    lines = [f"nv census: {len(rows)} rows, {len(ready)} planned, dense limit nv <= {DENSE_NV_MAX} "
             f"(applies only under --deterministic on Newton)", ""]
    groups: dict = {}
    for r in ready:
        twin = r["suite"] == "REALM_DROID10_TWIN"
        groups.setdefault((r["engine"], r["robot"], "twins" if twin else "catalogue"), []).append(r)
    lines.append("engine robot suites: rollouts, over 60 (share), nv min / median / max")
    for key in sorted(groups):
        g = groups[key]
        nvs = sorted(int(r["nv"]) for r in g)
        over = sum(1 for v in nvs if v > DENSE_NV_MAX)
        lines.append(f"  {' '.join(key)}: {len(g)}, {over} ({100 * over / len(g):.1f} %), "
                     f"{nvs[0]} / {nvs[len(nvs) // 2]} / {nvs[-1]}")
    lines += ["", "per (engine, robot, suite, task): nv range over kinds x seeds x rollouts, over-60 share, kinds over"]
    cells: dict = {}
    for r in ready:
        cells.setdefault((r["engine"], r["robot"], r["suite"], r["task"]), []).append(r)
    for key in sorted(cells):
        g = cells[key]
        nvs = [int(r["nv"]) for r in g]
        over = [r for r in g if int(r["over"])]
        kinds_over = sorted({r["kind"] for r in over})
        lines.append(f"  {'/'.join(key)}: nv {min(nvs)}-{max(nvs)}, over {len(over)}/{len(g)}"
                     + (f" ({', '.join(kinds_over)})" if kinds_over else ""))
    top = max(ready, key=lambda r: int(r["nv"]))
    lines += ["", f"largest nv {top['nv']}: {top['engine']} {top['robot']} {top['suite']}/{top['task']} {top['kind']} "
              f"seed {top['seed']} rollout {top['rollout']}: {top['objects']}"]
    statuses = Counter((r["status"]) for r in rows)
    lines += ["", f"statuses (rows; a refused / error cell stops at its first rollout): {dict(statuses)}"]
    lines += ["", "robot-alone DOF on Newton (profile; host derivation):"]
    lines += [f"  {key}: {dof if dof is not None else 'not measured'} ({note})" for key, dof, note in robot_alone()]
    return "\n".join(lines) + "\n"


TWIN_PREFIX = "REALM_DROID10_TWIN/"


def check_rows(robot, task, kind, seed, num_envs, repeats=None) -> list:
    """The rows of one cell as ``--deterministic`` would build it: rollouts 0..repeats-1 in waves of ``num_envs``."""
    repeats = int(num_envs if repeats is None else repeats)
    twin = task.removeprefix(TWIN_PREFIX)
    if robot == "DROID":
        return droid_rows((twin, kind, int(seed), repeats, int(num_envs)))
    if task.startswith(TWIN_PREFIX):          # one env per wave (twin_transfer), whatever num_envs asks
        return shared_twin_rows((robot, twin, kind, int(seed), repeats))
    suite, name = task.split("/", 1)
    return shared_suite_rows((robot, suite, name, kind, int(seed), repeats, int(num_envs)))


def check(robot, task, kind, seed, num_envs, repeats=None) -> int:
    """Exit status of ``--check``: 0 when every wave is within the dense limit, 1 when one is over, 2 unplanned."""
    try:
        rows = check_rows(robot, task, kind, seed, num_envs, repeats)
    except Exception as exc:  # noqa: BLE001 -- an unknown task or robot: not planned
        print(f"nv check: {robot} {task} {kind} seed {seed}: error {type(exc).__name__}: {exc}")
        return 2
    bad = [r for r in rows if r["status"] != "ready"]
    if bad or not rows:
        print(f"nv check: {robot} {task} {kind} seed {seed}: {bad[0]['status'] if bad else 'no rows'} "
              f"{bad[0].get('reason', '') if bad else ''}")
        return 2
    top = max(rows, key=lambda r: int(r["nv"]))
    over = int(top["nv"]) > DENSE_NV_MAX
    print(f"nv check: {robot} {task} {kind} seed {seed}, {num_envs} env(s): nv = {top['nv']} per world "
          f"(rollout {top['rollout']}), {'OVER' if over else 'within'} the dense limit {DENSE_NV_MAX}")
    return int(over)


def main():
    from realm.environments.task_specs import SHARED_SUITES

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", nargs=5, metavar=("ROBOT", "TASK", "KIND", "SEED", "NUM_ENVS"),
                        help="one cell: exit 1 when nv per world is over the dense limit")
    parser.add_argument("--repeats", type=int, help="--check: rollouts to plan (default NUM_ENVS)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--robots", nargs="*", default=list(SHARED_ROBOTS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--suites", nargs="*", default=sorted(SHARED_SUITES))
    args = parser.parse_args()
    if args.check:
        raise SystemExit(check(*args.check, repeats=args.repeats))
    if args.out is None:
        parser.error("--out is required for the census")
    work = jobs(args.robots, args.seeds, args.suites)
    print(f"nv census: {len(work)} cells on {args.workers} worker(s)", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(_run, work, chunksize=4)):
            rows += part
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(work)} cells", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cells.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    text = summarize(rows)
    (args.out / "summary.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
