"""Prototype: a VBD cloth towel draped over a bar, pinched and lifted by a MuJoCo-driven gripper.

Standalone Newton scene, no Isaac Lab and no robot arm: a 40 x 40 cm towel (Newton ``SolverVBD``,
1681 particles at 1 cm, 0.15 kg) drops onto a static 2 cm bar 35 cm above the table and drapes
asymmetrically. A four-joint gripper (carriage x/z + two fingers) is a MuJoCo-Warp articulation
driven by PD targets; Newton's experimental ``SolverCoupledProxy`` exposes the fingers to VBD as
proxy bodies, so friction between the fingers and the cloth is what holds the towel (no
attachment). ``--scene edge`` is the first attempt (towel hanging over the table edge); see the
runbook for why it failed.

Run inside the REALM container:
    python -u tooling/newton_cloth/towel_vbd.py --out tmp/newton_cloth/towel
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
from tooling.newton_fluids.scene_utils import Recorder, Timer  # noqa: E402

TABLE_T = 0.02  # table thickness; the top is z = 0 and the edge x = 0
CUBE = 0.03  # half size
FINGER = (0.006, 0.03, 0.02)  # half extents: x (pinch axis), y, z
FINGER_OFFSET = 0.05  # finger joint origin from the carriage along x
TABLE_COLOR = (0.62, 0.5, 0.38)
EPISODE_S = 5.0
LOG_EVERY = 15  # frames between log rows
# Schedule phases (start s, duration s), see schedule().
RISE, CLOSE, PULL, LIFT = (0.6, 0.5), (1.2, 0.5), (2.0, 0.8), (2.6, 1.6)
# When the flap position under the fingers is measured: after the rise, before the close.
PINCH_PROBE_T = 1.15
CAMERAS = dict(rack=dict(pos=(0.75, -0.75, 0.55), target=(0.05, 0.0, 0.25)),
               edge=dict(pos=(0.55, -0.55, 0.35), target=(-0.08, 0.0, -0.02)))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tmp/newton_cloth/towel")
    ap.add_argument("--scene", default="rack", choices=["rack", "edge"],
                    help="rack: towel draped over a bar above the table; edge: towel hanging over the table edge")
    ap.add_argument("--bar_z", type=float, default=0.35)
    ap.add_argument("--bar_mu", type=float, default=1.0)
    # Gripping both layers of a symmetric drape closes a loop around the bar: the towel can then
    # never come off (the gripper stalled at bar height). Drape it asymmetrically and grasp only
    # the long side below the end of the short one.
    ap.add_argument("--rack_shift", type=float, default=0.12, help="towel centre offset toward +x (m)")
    ap.add_argument("--size", type=float, default=0.40)
    ap.add_argument("--cell", type=float, default=0.01)
    # A towel hanging a fraction f over the edge stays only if mu >= f / (1 - f): 0.15 of 0.40 with
    # mu 0.6 slid off the table within 0.7 s.
    ap.add_argument("--overhang", type=float, default=0.12)
    # Coupled VBD needed table mu 2.0 to keep the towel from sliding; pure VBD held at 1.0.
    ap.add_argument("--table_mu", type=float, default=2.0)
    ap.add_argument("--mass", type=float, default=0.15, help="towel mass (kg)")
    ap.add_argument("--tri_ke", type=float, default=5.0e3)
    ap.add_argument("--edge_ke", type=float, default=1.0e-3)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--self_contact", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--mu", type=float, default=1.5, help="cloth-body friction")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--grasp_z", type=float, default=None, help="default: 0.20 m below the bar / -0.09 at the edge")
    ap.add_argument("--cube", action=argparse.BooleanOptionalAction, default=False, help="rigid cube under the towel")
    ap.add_argument("--gripper_proxy", action=argparse.BooleanOptionalAction, default=True,
                    help="gripper visible to VBD")
    ap.add_argument("--rise", type=float, default=None, help="fingers start this far below the grasp height")
    ap.add_argument("--squeeze", type=float, default=0.004, help="finger target overlap past the cloth (m)")
    ap.add_argument("--finger_ke", type=float, default=2000.0, help="finger PD stiffness (N/m): sets the pinch force")
    ap.add_argument("--open_gap", type=float, default=0.16, help="finger gap while rising (m)")
    ap.add_argument("--lift", type=float, default=0.30)
    ap.add_argument("--pull", type=float, default=0.20)
    ap.add_argument("--coupling_mode", default="staggered", help="proxy mode; 'lagged' with one pass let the cube explode")
    ap.add_argument("--proxy_iterations", type=int, default=2)
    ap.add_argument("--graph", action=argparse.BooleanOptionalAction, default=False, help="CUDA graph (not validated here)")
    ap.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render_every", type=int, default=2)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()
    rack = args.scene == "rack"
    if args.grasp_z is None:
        args.grasp_z = args.bar_z - 0.22 if rack else -0.09
    if args.rise is None:
        args.rise = 0.12 if rack else 0.16
    return args


def _pose(x, y, z):
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity())


def build(args):
    """Table (or bar), optional cube, the four-joint gripper and the towel grid; returns the model and ids."""
    import newton

    b = newton.ModelBuilder()
    b.default_shape_cfg.ke = 2.0e4
    table_cfg = newton.ModelBuilder.ShapeConfig(mu=args.table_mu)
    rack = args.scene == "rack"
    if rack:  # table top is the ground plane; a 2 cm static bar runs along y at bar_z
        b.add_ground_plane(cfg=table_cfg, color=TABLE_COLOR)
        b.add_shape_capsule(-1, xform=wp.transform(wp.vec3(0.0, 0.0, args.bar_z),
                                                   wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)),
                            radius=0.01, half_height=0.3, cfg=newton.ModelBuilder.ShapeConfig(mu=args.bar_mu),
                            color=(0.7, 0.7, 0.72), label="bar")
        cube_xy = (-0.12, 0.0)
    else:
        b.add_ground_plane(height=-0.75)
        b.add_shape_box(-1, xform=_pose(-0.3, 0.0, -TABLE_T / 2), hx=0.3, hy=0.4, hz=TABLE_T / 2, cfg=table_cfg,
                        color=TABLE_COLOR, label="table")
        cube_xy = (-0.17, 0.0)
    rigid, cube = [], None
    if args.cube:
        cube = b.add_body(xform=_pose(*cube_xy, CUBE + 1e-3), mass=0.2, label="cube")
        b.add_shape_box(cube, hx=CUBE, hy=CUBE, hz=CUBE, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6),
                        color=(0.85, 0.3, 0.2))
        rigid.append(cube)

    # Gripper: world -> x slide -> z slide (carriage) -> two fingers sliding along x.
    home = wp.vec3(0.0, 0.0, args.grasp_z)
    no_coll = newton.ModelBuilder.ShapeConfig(density=500.0, has_shape_collision=False,
                                              has_particle_collision=False, is_visible=False)
    slide_x = b.add_link(xform=wp.transform(home, wp.quat_identity()), label="slide_x")
    b.add_shape_sphere(slide_x, radius=0.01, cfg=no_coll)
    carriage = b.add_link(xform=wp.transform(home, wp.quat_identity()), label="carriage")
    b.add_shape_box(carriage, hx=0.01, hy=0.04, hz=0.01, cfg=no_coll)
    carriage_drive = dict(target_ke=4000.0, target_kd=200.0, armature=0.1)
    joints = [
        b.add_joint_prismatic(-1, slide_x, axis=wp.vec3(1.0, 0.0, 0.0),
                              parent_xform=wp.transform(home, wp.quat_identity()), label="x", **carriage_drive),
        b.add_joint_prismatic(slide_x, carriage, axis=wp.vec3(0.0, 0.0, 1.0), label="z", **carriage_drive),
    ]
    finger_cfg = newton.ModelBuilder.ShapeConfig(density=800.0, mu=args.mu)
    fingers = []
    for side in (-1.0, 1.0):
        offset = wp.vec3(side * FINGER_OFFSET, 0.0, 0.0)
        f = b.add_link(xform=wp.transform(home + offset, wp.quat_identity()), label=f"finger{int(side)}")
        b.add_shape_box(f, hx=FINGER[0], hy=FINGER[1], hz=FINGER[2], cfg=finger_cfg, color=(0.2, 0.2, 0.22))
        joints.append(b.add_joint_prismatic(
            carriage, f, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=wp.transform(offset, wp.quat_identity()),
            target_ke=args.finger_ke, target_kd=0.05 * args.finger_ke, armature=0.01,
            limit_lower=-0.06, limit_upper=0.06, label=f"finger{int(side)}"))
        fingers.append(f)
    b.add_articulation(joints, label="gripper")
    # The z slide: start below the hanging flap, rise around it before closing.
    b.joint_q[-3] = -args.rise
    rigid += [slide_x, carriage, *fingers]
    proxies = [cube] if cube is not None else []
    if args.gripper_proxy:
        proxies += fingers

    # Towel: flat sheet dropped 2 cm onto the bar (centre shifted by rack_shift) or 3 cm onto the table.
    n = int(round(args.size / args.cell))
    first = b.particle_count
    if rack:
        corner = wp.vec3(args.rack_shift - args.size / 2, -args.size / 2, args.bar_z + 0.03)
    else:
        corner = wp.vec3(args.overhang - args.size, -args.size / 2, (2 * CUBE if args.cube else 0.0) + 0.03)
    b.add_cloth_grid(
        pos=corner,
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        cell_x=args.cell,
        cell_y=args.cell,
        mass=args.mass / (n + 1) ** 2,
        tri_ke=args.tri_ke,
        tri_ka=args.tri_ke,
        tri_kd=1.0e-2 * args.tri_ke,
        edge_ke=args.edge_ke,
        edge_kd=1.0e-2 * args.edge_ke,
        particle_radius=0.004,
    )
    b.color()
    model = b.finalize()
    model.soft_contact_ke = 1.0e4
    model.soft_contact_kd = 1.0e-2
    model.soft_contact_mu = args.mu
    return model, dict(cube=cube, fingers=fingers, rigid=rigid, proxies=proxies, joints=joints,
                       particles=(first, b.particle_count), n=n)


def make_solver(args, model, ids):
    """MuJoCo for the rigid bodies coupled to VBD for the cloth, with the proxies (fingers, cube) shared."""
    import newton
    from newton.solvers import SolverMuJoCo, SolverVBD
    from newton.solvers.experimental.coupled import SolverCoupledProxy

    vbd = dict(
        iterations=args.iterations,
        rigid_compliant_alm=True,
        friction_epsilon=0.01,
        particle_enable_self_contact=args.self_contact,
        particle_self_contact_margin=0.006,
        particle_self_contact_gap=0.002,
    )
    return SolverCoupledProxy(
        model=model,
        entries=[
            SolverCoupledProxy.Entry(
                name="mjc", solver=lambda v: SolverMuJoCo(model=v, use_mujoco_contacts=False, njmax=400, nconmax=200),
                bodies=ids["rigid"], joints=list(range(model.joint_count))),
            SolverCoupledProxy.Entry(name="vbd", solver=lambda v: SolverVBD(model=v, **vbd), bodies=[],
                                     particles=list(range(model.particle_count))),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[SolverCoupledProxy.Proxy(
                source="mjc", destination="vbd", bodies=ids["proxies"], mode=args.coupling_mode,
                collision_pipeline=lambda m: newton.CollisionPipeline(m, broad_phase="explicit"),
                collide_interval=1)],
            iterations=args.proxy_iterations,
        ),
    )


def _ramp(t, phase):
    return float(np.clip((t - phase[0]) / phase[1], 0.0, 1.0))


def _smooth(s):
    return 0.5 - 0.5 * math.cos(math.pi * s)


def schedule(t, x_flap, args):
    """Joint targets (x slide, z slide, finger -1, finger +1) at time t.

    0-0.6 s the towel drops and hangs over the edge, 0.6-1.1 s the open fingers rise around the
    flap, 1.2-1.7 s they close to ``squeeze`` of overlap (the PD keeps pressing), then the carriage
    pulls sideways (2-2.8 s, clear of the bar / table edge), lifts (2.6-4.2 s) and holds.
    """
    s_rise, s_close = _ramp(t, RISE), _ramp(t, CLOSE)
    s_pull, s_lift = _smooth(_ramp(t, PULL)), _smooth(_ramp(t, LIFT))
    gap = args.open_gap + (-args.squeeze - args.open_gap) * s_close
    rel = gap / 2 + FINGER[0]  # finger centre offset from the carriage
    z = -args.rise * (1.0 - s_rise) + args.lift * s_lift
    return np.array([x_flap + args.pull * s_pull, z, FINGER_OFFSET - rel, rel - FINGER_OFFSET], np.float32)


def log_row(t, pq, bq, ids, args, joint_q, gripper_targets, pinch_ids):
    """One log line: finger gap, cloth extent and contacts, cube height, joints and the pinched particles."""
    rack = args.scene == "rack"
    fing = bq[ids["fingers"], :3]
    row = dict(
        t=round(t, 3),
        finger_gap_mm=round(float(fing[1, 0] - fing[0, 0] - 2 * FINGER[0]) * 1e3, 2),
        carriage_z=round(float(fing[:, 2].mean()), 4),
        cloth_zmax=round(float(np.nanmax(pq[:, 2])), 4),
        cloth_zmin=round(float(np.nanmin(pq[:, 2])), 4),
        lifted_frac=round(float((pq[:, 2] > (args.bar_z + 0.02 if rack else 0.05)).mean()), 3),
        on_bar=int((np.hypot(pq[:, 0], pq[:, 2] - args.bar_z) < 0.025).sum()) if rack else None,
        on_floor=int((pq[:, 2] < 0.01).sum()),
        on_table_below_top=int(((pq[:, 0] < -0.005) & (pq[:, 2] < -0.001) & (pq[:, 2] > -TABLE_T)).sum()),
        nonfinite=int((~np.isfinite(pq).all(axis=1)).sum()),
        cube_z=None if ids["cube"] is None else round(float(bq[ids["cube"], 2]), 4),
        joint_q=[round(float(v), 4) for v in joint_q[-4:]],
        target=[round(float(v), 4) for v in gripper_targets],
    )
    if pinch_ids is not None and len(pinch_ids):
        mid = fing[:, :3].mean(axis=0)
        row["pinch_dist_mm"] = round(float(np.median(np.linalg.norm(pq[pinch_ids] - mid, axis=1))) * 1e3, 1)
    return row, fing


def main():
    args = parse()
    import newton

    wp.config.quiet = True
    t_build = time.perf_counter()
    model, ids = build(args)
    solver = make_solver(args, model, ids)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit")
    contacts = pipeline.contacts()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    build_s = time.perf_counter() - t_build
    frame_dt = 1.0 / args.fps
    dt = frame_dt / args.substeps
    p0, p1 = ids["particles"]
    # The cube's free joint comes first: write only the gripper slice. joint_target_q is
    # coordinate-shaped (7 for the free joint) or DOF-shaped (6) depending on newton's layout flag.
    targets = control.joint_target_q.numpy()
    start = model.joint_q_start if len(targets) == model.joint_coord_count else model.joint_qd_start
    dof0 = int(start.numpy()[ids["joints"][0]])
    gripper = slice(dof0, dof0 + 4)

    def simulate():
        nonlocal state_0, state_1
        pipeline.collide(state_0, contacts)
        for _ in range(args.substeps):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0

    graph = None
    if args.graph:
        simulate()  # warm up / compile outside the capture
        with wp.ScopedCapture() as cap:
            simulate()
        graph = cap.graph

    rec = Recorder(model, args.out, args.width, args.height, fps=args.fps / args.render_every, enabled=args.render)
    rec.set_camera(**CAMERAS[args.scene])
    frames = int(EPISODE_S * args.fps)
    timer, log, snaps = Timer(), [], []
    x_flap = 0.0 if args.scene == "rack" else 0.006
    pinch_ids = None
    for f in range(frames):
        t = f * frame_dt
        last = f == frames - 1
        targets[gripper] = schedule(t, x_flap, args)
        control.joint_target_q.assign(targets)
        with timer:
            if graph is not None:
                wp.capture_launch(graph)
            else:
                simulate()
        if abs(t - PINCH_PROBE_T) < 0.5 * frame_dt:
            pq = state_0.particle_q.numpy()[p0:p1]
            near = (np.abs(pq[:, 2] - args.grasp_z) < FINGER[2]) & (np.abs(pq[:, 1]) < FINGER[1])
            # rack: the long hanging layer (the short one ends above); edge: the flap past the edge
            hanging = near if args.scene == "rack" else near & (pq[:, 0] > 0.0)
            x_flap = float(np.median(pq[hanging, 0])) if hanging.any() else x_flap
            pinch_ids = np.where(hanging)[0]
        if f % args.render_every == 0 or last:
            rec.render(t, state_0)
        if f % LOG_EVERY == 0 or last:
            pq = state_0.particle_q.numpy()[p0:p1]
            row, fing = log_row(t, pq, state_0.body_q.numpy(), ids, args, state_0.joint_q.numpy(), targets[gripper],
                                pinch_ids)
            log.append(row)
            snaps.append(np.concatenate([pq, fing], axis=0))
            print(row, flush=True)
    video = rec.finish("towel", stills=[int(1.1 * args.fps / args.render_every), frames // args.render_every - 1])
    result = dict(
        args=vars(args),
        particles=p1 - p0,
        triangles=int(model.tri_count),
        build_s=build_s,
        frame_step=timer.summary(),
        realtime_factor=EPISODE_S / sum(timer.samples),
        **rec.timing(),
        x_flap=x_flap,
        pinch_particles=0 if pinch_ids is None else int(len(pinch_ids)),
        final=log[-1],
        log=log,
        video=video,
    )
    write_json(Path(args.out) / "result.json", result, newline=False, default=float)
    np.savez_compressed(Path(args.out) / "snaps.npz", snaps=np.stack(snaps), t=[r["t"] for r in log])
    print({k: v for k, v in result.items() if k not in ("log", "args")}, flush=True)


if __name__ == "__main__":
    main()
