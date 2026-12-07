"""What mass properties does the main object actually have? Read them back from the simulator. GPU.

    ./scripts/run_apptainer.sh python -u tooling/physics/hobj_readback.py --sim_preset physx \
        --suite /logs/twin_shipped --cells rotate_mug:Default,rotate_mug:B-HOBJ --num_envs 4

For every cell (a ``build_plan`` wave on the DROID engine) and every env, the main object's mass,
diagonal inertia, centre of mass and contact friction are read from the simulator -- PhysX: the tensor
view (``root_view.get_masses`` / ``get_inertias`` / ``get_coms`` / ``get_material_properties``); Newton:
the model arrays the solver steps (``body_mass`` / ``body_inertia`` / ``body_com`` / ``shape_material_mu``)
and, with MuJoCo-Warp, the solver's own ``mjw_model.body_mass`` -- at three points: ``built`` (after the
scene build, before any reset: what the collider ladder's mass rule left), ``reset1`` and ``reset2``
(with a warm-up and ``--steps`` hold steps between). One ``HOBJ {...}`` JSON line per env and phase,
then one ``HOBJ_CELL`` verdict per cell: for B-HOBJ, mass / built mass against the plan's
``min(mass_scale, mass_clip_kg / built mass)``, the inertia ratio against the same number, an articulated
main's task-joint properties against built x factor, and whether reset2 equals reset1; for any other
perturbation, that nothing changed.
"""
from __future__ import annotations

from realm.sim import newton_access
import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from realm.config.shared import DEFAULT_SEED, DROID_SUITE, MASS_CLIP_KG  # noqa: E402
from realm.sim.hidden_physics import JOINT_FACTORS as HIDDEN_JOINT_FACTORS  # noqa: E402
from realm.sim.presets import resolve_preset_from_args  # noqa: E402
from tooling.common import add_preset_args, write_json  # noqa: E402
from tooling.physics.twin_engines import under  # noqa: E402

#: Relative tolerance of a mass read-back; inertia and joint properties go through more float32 products.
RTOL, DERIVED_RTOL = 1e-4, 1e-3


def _np(x):
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _diag(inertia):
    "Diagonal of a body inertia given as 9 (row-major 3x3) or 3x3 values."
    return np.asarray(inertia, float).reshape(3, 3).diagonal()


def read_physx(handle):
    view, inst = handle.asset.root_view, handle.inst
    masses = _np(view.get_masses()).reshape(view.count, -1)[inst]
    inertia = _np(view.get_inertias()).reshape(view.count, -1, 9)[inst]
    coms = _np(view.get_coms()).reshape(view.count, -1, 7)[inst]
    out = dict(mass=masses.tolist(), inertia=[_diag(i).tolist() for i in inertia], com=coms[:, :3].tolist())
    try:
        mats = _np(view.get_material_properties()).reshape(view.count, -1, 3)[inst]
        out["friction"] = sorted({(round(float(s), 4), round(float(d), 4)) for s, d, _ in mats})
    except Exception as exc:  # noqa: BLE001 - articulation views name it differently
        out["friction"] = f"unavailable: {type(exc).__name__}"
    return out


def read_newton(handle, env_path):

    model = newton_access.model()
    labels = [str(v) for v in (getattr(model, "body_label", None) or getattr(model, "body_key", []))]
    prefix = handle.asset.cfg.prim_path.rsplit("/", 1)[-1]
    root = f"{env_path}/{prefix}"
    bodies = [b for b, label in enumerate(labels) if under(label, root)]
    mass, inertia, com = model.body_mass.numpy(), model.body_inertia.numpy(), model.body_com.numpy()
    shape_body, mu = model.shape_body.numpy(), model.shape_material_mu.numpy()
    out = dict(mass=[float(mass[b]) for b in bodies], inertia=[_diag(inertia[b]).tolist() for b in bodies],
               com=[com[b].tolist() for b in bodies],
               friction=sorted({round(float(v), 4) for b in bodies for v in mu[shape_body == b]}),
               lab_mass=_np(handle.asset.data.body_mass)[handle.inst].reshape(-1).tolist())
    try:   # MuJoCo-Warp steps its own copy of the inertial properties
        solver = newton_access.solver()
        to_newton = solver.mjc_body_to_newton.numpy()
        mj_mass, mj_inertia = solver.mjw_model.body_mass.numpy(), solver.mjw_model.body_inertia.numpy()
        rows = []
        for b in bodies:
            world, body = (int(v[0]) for v in np.nonzero(to_newton == b))
            rows.append(dict(mass=float(mj_mass[min(world, len(mj_mass) - 1), body]),
                             inertia=sorted(float(v) for v in mj_inertia[min(world, len(mj_inertia) - 1), body])))
        out["solver"] = rows
    except Exception as exc:  # noqa: BLE001
        out["solver"] = f"unavailable: {type(exc).__name__}: {exc}"
    return out


#: asset.data attribute -> the plan factor that scales it (the task joint of an articulated main object)
JOINT_FACTORS = {attribute: factor for attribute, factor, _, _ in HIDDEN_JOINT_FACTORS}
#: PhysX articulation view getters of the joint properties B-HOBJ scales (omni.physics.tensors).
PHYSX_DOF_GETTERS = dict(joint_stiffness="get_dof_stiffnesses", joint_damping="get_dof_dampings",
                         joint_friction_coeff="get_dof_friction_coefficients", joint_effort_limits="get_dof_max_forces",
                         joint_vel_limits="get_dof_max_velocities")


def read_joint(handle, newton):
    """The task joint's stiffness / damping / friction / limits: Isaac Lab's buffers (on Newton these
    are the model arrays) and, on PhysX, the articulation view's own values."""
    out = {}
    for attribute in JOINT_FACTORS:
        row = {"lab": float(_np(getattr(handle.asset.data, attribute))[handle.inst, handle.joint_id])}
        if not newton:
            try:
                view = handle.asset.root_view
                row["sim"] = float(_np(getattr(view, PHYSX_DOF_GETTERS[attribute])()).reshape(view.count, -1)[
                    handle.inst, handle.joint_id])
            except Exception as exc:  # noqa: BLE001
                row["sim"] = f"unavailable: {type(exc).__name__}"
        out[attribute] = row
    return out


def read(env, plan):
    h = env.h
    newton = h.preset.physics_family == "newton"
    rows = []
    for i, spec in enumerate(plan.env_specs):
        main = spec.main_object()
        handle = h.env_objects[i][main.name]
        row = read_newton(handle, h.scene.env_prim_paths[i]) if newton else read_physx(handle)
        if handle.articulated:
            row["joint"] = read_joint(handle, newton)
        rows.append(dict(env=i, main=main.name, asset=main.asset or main.usd_path, physics=dict(main.physics), **row))
    return rows


def verdict(cell, perturbation, phases):
    """Per cell: the ratios to ``built`` and whether they are what the plan says."""
    built, r1, r2 = (phases[k] for k in ("built", "reset1", "reset2"))
    hobj = perturbation == "B-HOBJ"
    ok_mass = ok_inertia = same = ok_joint = True
    envs = []
    for b, a, c in zip(built, r1, r2):
        m0, m1, m2 = (np.asarray(x["mass"], float) for x in (b, a, c))
        i0, i1, i2 = (np.asarray(x["inertia"], float) for x in (b, a, c))
        scale = float(a["physics"].get("mass_scale", 1.0)) if hobj else 1.0
        clip = float(a["physics"].get("mass_clip_kg", MASS_CLIP_KG)) if hobj else np.inf
        want = np.minimum(m0 * scale, clip) / m0
        ratio = m1 / m0
        with np.errstate(divide="ignore", invalid="ignore"):
            iratio = np.where(i0 > 0, i1 / i0, 1.0)
        ok_mass &= bool(np.allclose(ratio, want, rtol=RTOL))
        ok_inertia &= bool(np.allclose(iratio, want[:, None], rtol=DERIVED_RTOL))
        same &= bool(np.allclose(m2, m1, rtol=RTOL) and np.allclose(i2, i1, rtol=DERIVED_RTOL))
        joint = {}
        for attribute, factor in JOINT_FACTORS.items() if "joint" in b else ():
            j0, j1, j2 = (x["joint"][attribute]["lab"] for x in (b, a, c))
            f = float(a["physics"].get(factor, 1.0)) if hobj else 1.0
            joint[attribute] = dict(built=round(j0, 5), factor=round(f, 5), reset1=round(j1, 5), reset2=round(j2, 5),
                                    sim=[x["joint"][attribute].get("sim") for x in (b, a, c)])
            ok_joint &= bool(np.isclose(j1, j0 * f, rtol=DERIVED_RTOL) and np.isclose(j2, j1, rtol=DERIVED_RTOL))
        envs.append(dict(env=b["env"], joint=joint, built_mass=m0.round(5).tolist(), mass_scale=round(scale, 5),
                         want_ratio=want.round(5).tolist(), mass_ratio=ratio.round(5).tolist(),
                         inertia_ratio=iratio.round(5).tolist(), reset2_mass=m2.round(5).tolist(),
                         friction=[b.get("friction"), a.get("friction"), c.get("friction")],
                         com_moved=bool(not np.allclose(a["com"], b["com"], atol=1e-6))))
    return dict(cell=cell, mass_ok=ok_mass, inertia_ok=ok_inertia, resets_equal=same, joint_ok=ok_joint,
                verdict="PASS" if ok_mass and ok_inertia and same and ok_joint else "FAIL", envs=envs)


def run_cell(task, perturbation, args, preset, catalog):
    from realm.environments.env import droid_env
    from realm.environments.planner import build_plan
    from realm.rollout import CameraSetup

    plan = build_plan(f"{args.suite}/{task}/default.yaml", perturbation, args.num_envs,
                      np.random.default_rng(args.seed), catalog=catalog, robot="DROID", seed=args.seed,
                      run_ids=list(range(args.seed, args.seed + args.num_envs)))
    env = droid_env(plan, preset, CameraSetup(render=False, record=False), args.device)
    try:
        phases = {"built": read(env, plan)}
        env.reset()
        phases["reset1"] = read(env, plan)
        obs = env.warmup()
        action = np.concatenate([obs.joint_pos, np.ones((args.num_envs, 1))], axis=1)
        for _ in range(args.steps):
            env.step(action)
        env.reset()
        phases["reset2"] = read(env, plan)
        return phases
    finally:
        env.close()


def main():
    from realm.sim.launcher import add_realm_launcher_args, launch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_preset_args(parser)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--cells", default="rotate_mug:Default,rotate_mug:B-HOBJ", help="task:PERTURBATION, comma separated")
    parser.add_argument("--suite", default=DROID_SUITE, help="task directory under realm/config/tasks")
    parser.add_argument("--out", type=Path)
    add_realm_launcher_args(parser)
    args = parser.parse_args()

    preset = resolve_preset_from_args(args)
    results = []
    with launch(preset, args, cameras=False):
        from realm.assets.catalog import Catalog

        catalog = Catalog.load()
        for cell in args.cells.split(","):
            task, perturbation = cell.split(":")
            print(f"[cell] {task} {perturbation}", flush=True)
            try:
                phases = run_cell(task, perturbation, args, preset, catalog)
            except Exception as exc:  # the verdict must be printed; Isaac may exit 0 regardless
                traceback.print_exc()
                print("HOBJ_CELL " + json.dumps(dict(cell=cell, preset=preset.name, crash=f"{type(exc).__name__}: {exc}")),
                      flush=True)
                continue
            for phase, rows in phases.items():
                for row in rows:
                    print("HOBJ " + json.dumps(dict(cell=cell, preset=preset.name, phase=phase, **row)), flush=True)
            line = dict(preset=preset.name, **verdict(cell, perturbation, phases))
            print("HOBJ_CELL " + json.dumps(line), flush=True)
            results.append(dict(line, phases=phases))
        if args.out:
            write_json(args.out, results, indent=1)


if __name__ == "__main__":
    main()
