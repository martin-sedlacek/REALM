"""Prototype: real particle liquid (Newton implicit MPM) poured from a MuJoCo-driven bottle.

Standalone Newton scene, no Isaac Lab and no robot: the DROID10/pour_from_bottle__g1_yellow bottle
(revolved from its registry vessel: 5 x 5 x 20 cm, inner radius 2.1 cm, mouth radius 1.8 cm) hangs on
a revolute joint that MuJoCo-Warp drives with a PD target, as the robot's wrist would. Water is a
Newton ``SolverImplicitMPM`` particle set; Newton's experimental ``SolverCoupledProxy`` couples the
two solvers both ways (bottle -> MPM collider, MPM impulses -> bottle wrench). The bowl
(bowl/rlwpcd, 14.7 x 6.3 cm) and the table are static colliders. Rendering uses Newton's
``ViewerRTX`` (OVRTX, headless), the water as 2.5 mm spheres.

Run inside the REALM container:
    python -u tooling/newton_fluids/pour_mpm.py --out tmp/newton_fluids/pour
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

# Run as a script from the container: make the repository importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tooling.common import write_json  # noqa: E402
from tooling.newton_fluids.scene_utils import Recorder, Timer, bottle_profile, bowl_profile, revolve  # noqa: E402

# DROID10/pour_from_bottle__g1_yellow: registry vessel (native units) times the task scale.
SCALE_XY, SCALE_Z = 0.1143, 0.1755
BOTTLE_H = 0.2
BOTTLE_R_OUT = 0.025
BOTTLE_R_IN = 0.185 * SCALE_XY  # 0.0211
BOTTLE_R_MOUTH = 0.155 * SCALE_XY  # 0.0177
BOTTLE_FLOOR = BOTTLE_H / 2 - 0.5 * SCALE_Z  # inner floor 1.2 cm above the base
BOWL_R_TOP, BOWL_R_BASE, BOWL_H, BOWL_WALL = 0.0733, 0.045, 0.063, 0.006
WATER_DENSITY = 1000.0
WATER_COLOR = (0.2, 0.55, 1.0)
CAMERA = dict(pos=(0.42, -0.38, 0.36), target=(0.0, -0.05, 0.1))
LOG_EVERY = 15  # frames between log rows
SNAPSHOT_PARTICLES = 2000


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tmp/newton_fluids/pour")
    ap.add_argument("--voxel", type=float, default=0.004, help="MPM grid voxel (m)")
    ap.add_argument("--ppc", type=float, default=2.0, help="particles per voxel along each axis")
    ap.add_argument("--fill", type=float, default=0.5, help="fraction of the inner height filled")
    ap.add_argument("--viscosity", type=float, default=1.0e-3, help="Pa s (water 1e-3)")
    ap.add_argument("--iterations", type=int, default=50, help="MPM rheology solver iterations")
    ap.add_argument("--tolerance", type=float, default=1e-3)
    # P0/Q1/pic (the dam-break example's choice) lost 50-70 % of the column height in 0.5 s at
    # 4 mm voxels; quadratic B2 velocities with P1d strain keep about 90 %.
    ap.add_argument("--collider_basis", default="S2")
    ap.add_argument("--velocity_basis", default="B2")
    ap.add_argument("--strain_basis", default="P1d")
    ap.add_argument("--mass_scale", type=float, default=10.0, help="bottle effective mass seen by MPM, x")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--substeps", type=int, default=8, help="coupled steps per frame")
    ap.add_argument("--rigid_substeps", type=int, default=2, help="MuJoCo substeps per coupled step")
    ap.add_argument("--settle", type=float, default=1.0, help="s held upright")
    ap.add_argument("--tilt_time", type=float, default=1.5, help="s to reach the pour angle")
    ap.add_argument("--hold", type=float, default=2.5, help="s held at the pour angle")
    ap.add_argument("--angle", type=float, default=120.0, help="pour angle (deg)")
    ap.add_argument("--offset", type=float, default=0.10, help="bottle pivot behind the bowl centre (m)")
    ap.add_argument("--pivot_z", type=float, default=0.20)
    ap.add_argument("--ke", type=float, default=40.0, help="joint stiffness (N m / rad)")
    ap.add_argument("--kd", type=float, default=2.0)
    ap.add_argument("--no_project", action="store_true", help="skip MPM project_outside after each step")
    ap.add_argument("--graph", action="store_true", help="CUDA-graph capture (fails: the proxy coupler copies to host)")
    ap.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render_every", type=int, default=2)
    ap.add_argument("--point_radius", type=float, default=0.0025, help="rendered sphere radius (m)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no_fluid", action="store_true", help="same scene without liquid (tracking baseline)")
    return ap.parse_args()


def water_particles(spacing, fill):
    """Jittered grid points filling ``fill`` of the bottle's inner height, in the bottle frame."""
    r = BOTTLE_R_IN - 0.6 * spacing
    z0 = -BOTTLE_H / 2 + BOTTLE_FLOOR + 0.6 * spacing
    z_top = BOTTLE_H / 2 - 0.03 - (BOTTLE_R_OUT - BOTTLE_R_IN)
    z1 = z0 + fill * (z_top - z0)
    g = np.arange(-r, r + 1e-9, spacing)
    zs = np.arange(z0, z1, spacing)
    pts = np.array([(x, y, z) for z in zs for x in g for y in g if x * x + y * y <= r * r], np.float32)
    rng = np.random.default_rng(0)
    return pts + rng.uniform(-0.25 * spacing, 0.25 * spacing, pts.shape).astype(np.float32)


def build(args):
    import newton
    from newton.solvers import SolverImplicitMPM

    b = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(b)
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.3))

    bowl_v, bowl_i = revolve(bowl_profile(BOWL_R_TOP, BOWL_R_BASE, BOWL_H, BOWL_WALL), 64)
    b.add_shape_mesh(body=-1, mesh=newton.Mesh(bowl_v, bowl_i, compute_inertia=False),
                     cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.2), color=(0.55, 0.38, 0.22), label="bowl")

    bot_v, bot_i = revolve(bottle_profile(BOTTLE_H, BOTTLE_R_OUT, BOTTLE_R_IN, BOTTLE_R_MOUTH, BOTTLE_FLOOR), 48)
    pivot = wp.vec3(0.0, -args.offset, args.pivot_z)
    link = b.add_link(xform=wp.transform(pivot, wp.quat_identity()), label="bottle")
    # Only MPM sees the hollow bottle; MuJoCo gets an empty-ish box so it never collides it.
    b.add_shape_mesh(link, mesh=newton.Mesh(bot_v, bot_i),
                     cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.1, has_shape_collision=False),
                     color=(0.15, 0.35, 0.85), label="bottle_shell")
    # Mass carrier: ~20 g plastic bottle.
    b.add_shape_box(link, hx=0.02, hy=0.02, hz=0.08,
                    cfg=newton.ModelBuilder.ShapeConfig(density=60.0, has_shape_collision=False,
                                                        has_particle_collision=False, is_visible=False))
    joint = b.add_joint_revolute(
        parent=-1,
        child=link,
        axis=wp.vec3(-1.0, 0.0, 0.0),  # positive angle tips the mouth toward +y (the bowl)
        parent_xform=wp.transform(pivot, wp.quat_identity()),
        child_xform=wp.transform_identity(),
        target_ke=args.ke,
        target_kd=args.kd,
        armature=1e-3,
        label="tilt",
    )
    b.add_articulation([joint], label="pourer")

    n = 0
    if not args.no_fluid:
        sp = args.voxel / args.ppc
        pts = water_particles(sp, args.fill) + np.asarray(pivot, np.float32)
        n = len(pts)
        b.add_particles(
            pos=[wp.vec3(*p) for p in pts],
            vel=[wp.vec3(0.0)] * n,
            mass=[WATER_DENSITY * sp**3] * n,
            radius=[0.5 * sp] * n,
            custom_attributes={
                "mpm:friction": [0.0] * n,
                "mpm:tensile_yield_ratio": [1.0] * n,
                "mpm:viscosity": [args.viscosity] * n,
            },
        )
    return b.finalize(), link, joint, n


def make_solver(args, model, link):
    """MuJoCo alone without liquid; else MuJoCo + MPM coupled through a lagged bottle proxy.

    Returns ``(solver, mpm solver or None)``.
    """
    from newton.solvers import SolverImplicitMPM, SolverMuJoCo
    from newton.solvers.experimental.coupled import SolverCoupledProxy

    cfg = SolverImplicitMPM.Config()
    cfg.voxel_size = args.voxel
    cfg.max_iterations = args.iterations
    cfg.tolerance = args.tolerance
    cfg.warmstart_mode = "particles"
    cfg.strain_basis = args.strain_basis
    cfg.collider_basis = args.collider_basis
    cfg.velocity_basis = args.velocity_basis
    if args.graph:
        cfg.max_active_cell_count = 1 << 18
    mj = dict(use_mujoco_contacts=False, njmax=64)
    if model.particle_count == 0:
        return SolverMuJoCo(model, **mj), None
    solver = SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupledProxy.Entry(name="mjc", solver=lambda v: SolverMuJoCo(model=v, **mj), bodies=[link],
                                     joints=list(range(model.joint_count)), substeps=args.rigid_substeps),
            SolverCoupledProxy.Entry(name="mpm", solver=lambda v: SolverImplicitMPM(model=v, config=cfg),
                                     particles=list(range(model.particle_count)), in_place=True),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(source="mjc", destination="mpm", bodies=[link],
                                              mass_scale=args.mass_scale, mode="lagged",
                                              collision_pipeline=lambda _m: None)],
            iterations=1,
        ),
    )
    return solver, solver.solver("mpm")


def classify(q, body_q):
    """Particles in the bottle / in the bowl / elsewhere (spilled), plus non-finite count."""
    finite = np.isfinite(q).all(axis=1)
    p, (x, y, z, w) = body_q[:3], body_q[3:]  # xyzw
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    loc = (q - p) @ R
    rl = np.hypot(loc[:, 0], loc[:, 1])
    in_bottle = finite & (rl < BOTTLE_R_IN + 0.003) & (loc[:, 2] > -BOTTLE_H / 2) & (loc[:, 2] < BOTTLE_H / 2 + 0.003)
    rb = np.hypot(q[:, 0], q[:, 1])
    # inner bowl surface: radius grows from (base - wall) at z = wall to (top - wall) at the rim
    s = np.clip(q[:, 2] / BOWL_H, 0.0, 1.0)
    r_inner = BOWL_R_BASE + (BOWL_R_TOP - BOWL_R_BASE) * np.sin(0.5 * np.pi * s) - BOWL_WALL
    in_bowl = (finite & ~in_bottle & (rb < r_inner + 0.002) & (q[:, 2] > BOWL_WALL - 0.003)
               & (q[:, 2] < BOWL_H + 0.01))
    # leaked through the bowl wall: under the bowl or inside the wall shell
    leaked = finite & ~in_bottle & ~in_bowl & (rb < BOWL_R_TOP) & (q[:, 2] < BOWL_H)
    return dict(
        bottle=int(in_bottle.sum()),
        bowl=int(in_bowl.sum()),
        through_bowl=int(leaked.sum()),
        spilled=int((finite & ~in_bottle & ~in_bowl & ~leaked).sum()),
        nonfinite=int((~finite).sum()),
        below_table=int((finite & (q[:, 2] < -0.01)).sum()),
    )


def pour_angle(t, args):
    """Target tilt (rad): upright for ``settle`` s, then a cosine ramp to ``angle`` over ``tilt_time``."""
    s = np.clip((t - args.settle) / args.tilt_time, 0.0, 1.0)
    return math.radians(args.angle) * (0.5 - 0.5 * math.cos(math.pi * s))


def main():
    args = parse()
    import newton

    wp.config.quiet = True
    t_build = time.perf_counter()
    model, link, joint, n = build(args)
    solver, mpm = make_solver(args, model, link)
    state = model.state()
    state_1 = model.state()
    control = model.control()
    pipeline = newton.CollisionPipeline(model, soft_contact_max=0)
    contacts = pipeline.contacts()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    if mpm is not None:
        state.mpm.particle_Jp.fill_(1.0)
    build_s = time.perf_counter() - t_build

    frame_dt = 1.0 / args.fps
    dt = frame_dt / args.substeps
    coupled = mpm is not None

    def simulate():
        nonlocal state, state_1
        pipeline.collide(state, contacts)
        for _ in range(args.substeps):
            state.clear_forces()
            if coupled:
                solver.step(state, state, control, contacts, dt)
                if not args.no_project:
                    mpm.project_outside(state, state, dt)
            else:
                for _ in range(args.rigid_substeps):
                    solver.step(state, state_1, control, contacts, dt / args.rigid_substeps)
                    state, state_1 = state_1, state

    graph = None
    if args.graph and coupled:
        simulate()
        with wp.ScopedCapture() as cap:
            simulate()
        graph = cap.graph

    rec = Recorder(model, args.out, args.width, args.height, fps=args.fps / args.render_every, enabled=args.render)
    rec.set_camera(**CAMERA)
    total = args.settle + args.tilt_time + args.hold
    frames = int(round(total * args.fps))
    target = np.zeros(1, np.float32)
    timer, log, snaps = Timer(), [], []
    angle_err = []
    t0 = time.perf_counter()
    for f in range(frames):
        t = f * frame_dt
        last = f == frames - 1
        target[0] = pour_angle(t, args)
        control.joint_target_q.assign(target)
        with timer:
            if graph is not None:
                wp.capture_launch(graph)
            else:
                simulate()
        jq = float(state.joint_q.numpy()[0])
        angle_err.append(math.degrees(jq - target[0]))
        if f % args.render_every == 0 or last:
            rec.render(t, state, {"/water": (state.particle_q, args.point_radius, WATER_COLOR)} if n else None)
        if f % LOG_EVERY == 0 or last:
            row = dict(t=round(t, 3), target_deg=round(math.degrees(target[0]), 2), angle_deg=round(math.degrees(jq), 2))
            if n:
                q = state.particle_q.numpy()
                row.update(classify(q, state.body_q.numpy()[link]))
                fin = q[np.isfinite(q).all(axis=1)]
                # p95 - p5 extent per axis: a liquid keeps its volume, a collapsing one goes flat
                ext = np.percentile(fin, 95, axis=0) - np.percentile(fin, 5, axis=0)
                row["extent_mm"] = [round(float(v) * 1e3, 1) for v in ext]
                row["median"] = [round(float(v), 3) for v in np.median(fin, axis=0)]
                snaps.append(q[:: max(1, n // SNAPSHOT_PARTICLES)].copy())
            log.append(row)
            print(row, flush=True)
    wall = time.perf_counter() - t0
    video = rec.finish("pour", stills=[int(args.settle * args.fps / args.render_every) - 1,
                                       frames // args.render_every - 1])
    settle_row = min(log, key=lambda r: abs(r["t"] - (args.settle - frame_dt)))
    result = dict(
        args=vars(args),
        particles=n,
        liquid_ml=n * (args.voxel / args.ppc) ** 3 * 1e6,
        build_s=build_s,
        frames=frames,
        sim_seconds=total,
        frame_step=timer.summary(),
        realtime_factor=total / sum(timer.samples),
        wall_s=wall,
        **rec.timing(),
        render_frames=len(rec.frames),
        angle_err_deg=dict(
            settle_mean=float(np.mean(angle_err[: int(args.settle * args.fps)])),
            max_abs=float(np.max(np.abs(angle_err))),
            hold_mean=float(np.mean(angle_err[-int(args.hold * args.fps):])),
        ),
        at_settle=settle_row,
        final=log[-1],
        log=log,
        video=video,
    )
    write_json(Path(args.out) / "result.json", result, newline=False, default=float)
    if n:
        np.savez_compressed(Path(args.out) / "final_particles.npz", q=state.particle_q.numpy(),
                            body_q=state.body_q.numpy(), snaps=np.stack(snaps))
    print({k: v for k, v in result.items() if k not in ("log", "args")}, flush=True)


if __name__ == "__main__":
    main()
