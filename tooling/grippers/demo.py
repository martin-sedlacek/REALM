"""A scripted pick-and-place demonstration for a YAM profile with a mounted gripper, with video.

    python -m tooling.grippers.demo --robot YAM_crank_bimanual_yubi --task DROID10/put_green_block_into_bowl \
        --viz none --output /logs/grippers/demos

The arm nearer the task's main object picks it from above across its narrow side, at the place
along it with most room from the other objects for the open fingers, carries it over the target and
releases it just above it, allowing for how far it settled in the pads. Joint targets come from
damped-least-squares IK on the robot USD's own kinematics (`realm.assets.usd_kinematics.UsdChain`), with the grasp point 12 mm inside the
fingertips; the other arm holds its start pose. It is a demonstration, not a scripted
expert: one grasp strategy, no retries, no feasibility claim beyond the task it is run on.
Writes `<robot>__<task>.mp4` (top view beside the working arm's wrist view) and prints one
`DEMO {json}` line with the rubric's verdict and how far the object turned and moved in the hand
between the closed grasp and the release.
"""

from __future__ import annotations

from realm.sim import newton_access
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SPEED = 0.8  # rad/s, the fastest joint on a segment
CLEARANCE = 0.12  # m above the object before and after the grasp
TIP_INSET = 0.012  # m from the fingertip to the grasp point
TABLE_CLEARANCE = 0.0015  # m between the fingertips and the table at the grasp
RELEASE_GAP = 0.005  # m between the held object's underside and the target's top at release
GRASP_WIDTH = 0.09  # m between the open fingertips' outer faces, with margin
TILTS = (0.0, 15.0, 30.0, 45.0)  # degrees the approach may lean forward, away from the robot
SHAKE = 0.05  # m up and down, a task without a target: the held object is shaken, not placed
SHAKES = 3
SHAKE_SPEED = 2.4  # rad/s, the fastest joint during the shake


def solve(chain, joints, start, target, iterations=200):
    "Joint positions (by name) that put the chain's link at the 4x4 `target`, or None."
    q = np.array([start[j] for j in joints])
    low, high = np.array([chain.limits[j] for j in joints]).T

    def error(values):
        pose = chain.pose(dict(start, **dict(zip(joints, values))))
        turn = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
        return np.concatenate([target[:3, 3] - pose[:3, 3], turn])

    for _ in range(iterations):
        residual = error(q)
        if np.linalg.norm(residual[:3]) < 5e-4 and np.linalg.norm(residual[3:]) < 5e-3:
            return dict(start, **dict(zip(joints, q)))
        jacobian = np.stack([(error(q + 1e-5 * np.eye(len(q))[k]) - residual) / -1e-5 for k in range(len(q))], axis=1)
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-4 * np.eye(6), residual)
        q = np.clip(q + np.clip(step, -0.2, 0.2), low, high)
    return None


def grasp_frame(approach, opening):
    "Rotation of the tool frame: z along `approach`, x along `opening` made perpendicular to it."
    z = approach / np.linalg.norm(approach)
    x = opening - (opening @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def fingertip_reach(gripper):
    "Tool frame to the fingertips along the approach axis, from the gripper module's finger colliders."
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.robots.grippers import MODULES

    stage = Usd.Stage.Open(str(MODULES / f"{gripper.name}.usd"))
    return max(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).Transform(tuple(map(float, point)))[2]
        for finger in ("left_finger", "right_finger")
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f"/{gripper.name}/{finger}"))
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
        for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()) - gripper.measured["tcp"][2]


def minimum_jerk(s):
    "The minimum-jerk blend at phase ``s`` in [0, 1]."
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def grip_state(env, gripper, prefix, opening):
    """The closed grasp: the finger angles, the servo torque the drive law gives there, the pad
    force and the mass it holds by friction, and the pad contacts with their deepest penetration."""
    from realm.sim.arrays import N

    q = dict(zip(env.joint_names, map(float, N(env.art.data.joint_pos)[0])))
    left, right = (q[name] for name in gripper.joints(prefix))
    parameters, servo = gripper.parameters, gripper.servo
    target = parameters["closed"] + float(opening) * (parameters["open"] - parameters["closed"])
    angle = 0.5 * (left - right)
    torque = float(np.clip(servo["stiffness"] * (target - angle), -servo["effort"], servo["effort"]))
    hinge = np.asarray(gripper.measured["hinges"]["left_finger"])
    lever = float(np.linalg.norm((np.asarray(gripper.measured["tcp"]) - hinge)[1:]))
    force = abs(torque) / (2 * lever)  # one servo closes both jaws
    contacts = {}
    if env.backend.family == "newton":  # the pad contacts as the solver holds them

        solver = newton_access.solver()
        pads = solver.mjw_model.geom_condim.numpy().reshape(-1) == 4
        count = int(solver.mjw_data.nacon.numpy()[0])
        geoms, depth = solver.mjw_data.contact.geom.numpy()[:count], solver.mjw_data.contact.dist.numpy()[:count]
        mine = (solver.mjw_data.contact.worldid.numpy()[:count] == 0) & (pads[geoms[:, 0]] != pads[geoms[:, 1]])
        contacts = dict(pad_contacts=int(mine.sum()), deepest_m=round(float(-depth[mine].min()), 5) if mine.any() else None)
    return dict(angle_rad=round(angle, 4), mirror_rad=round(left + right, 4), target_rad=round(target, 4),
                servo_torque_nm=round(torque, 3), pad_force_n=round(force, 1),
                holds_kg=round(2 * gripper.pad_friction * force / 9.81, 2),
                **contacts)


def main():
    from realm.robots.manipulators import ROBOTS
    from realm.sim.launcher import add_args, done, start

    mounted = [name for name in ROBOTS if getattr(ROBOTS[name](), "gripper", None)]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", choices=sorted(mounted), default="YAM_crank_bimanual_yubi")
    parser.add_argument("--task", default="DROID10/put_green_block_into_bowl")
    parser.add_argument("--output", type=Path, default=Path("/logs/grippers/demos"))
    parser.add_argument("--mass", type=float, help="kg of a primitive cube main object (its stand-in density is rescaled)")
    parser.add_argument("--no_video", action="store_true", help="do not render: no video, the physics alone")
    parser.add_argument("--trace", action="store_true", help="print a TRACE line per control step while the object is held")
    parser.add_argument("--tip_inset", type=float, default=TIP_INSET, help="m from the fingertips to the grasp point")
    parser.add_argument("--seed", type=int, default=0, help="the plan's seed (a perturbation draws from it)")
    parser.add_argument("--perturbation", default="Default", help="realm.environments.shared_planner.KINDS")
    parser.add_argument("--background", default="studio")
    add_args(parser)
    args = parser.parse_args()
    start(args)

    from realm.assets.usd_kinematics import UsdChain
    from realm.sim.arrays import N
    from realm.environments.env import shared_env
    from realm.video import FfmpegPipe

    if args.mass:
        import realm.sim.assets as assets
        from realm.environments.task_specs import load_spec

        cube = next(o for o in load_spec(args.task)["objects"] if o["role"] == "main")
        if cube["asset"].get("primitive_type") != "Cube":
            raise SystemExit("--mass needs a primitive cube as the main object")
        assets.DENSITY = args.mass / float(np.prod(cube["bounding_box"]))
    env = shared_env(args.task, robot=args.robot, cameras=not args.no_video, seed=args.seed,
                     perturbation=args.perturbation, background=args.background)
    try:
        robot, gripper = env.robot, env.robot.gripper
        env.reset()
        # the robot root in the world (Isaac Lab quaternions are xyzw)
        mount = np.asarray(N(env.art.data.root_pos_w)[0], float)
        root = np.eye(4)
        root[:3, :3] = Rotation.from_quat(np.asarray(N(env.art.data.root_quat_w)[0], float)).as_matrix()
        root[:3, 3] = mount
        root_inv = np.linalg.inv(root)
        # IK on the gripper frame (D, <prefix>grip_base) of any arm. The tool frame is the TCP: at the gripper's
        # measured tcp in D, axes as YAM's eef_link has them (D's turned back by YAM's mount), so YAM is unchanged.
        grip_to_tool = np.eye(4)
        grip_to_tool[:3, :3] = gripper.mount("yam")[:3, :3].T
        grip_to_tool[:3, 3] = gripper.measured["tcp"]
        tool_to_grip = np.linalg.inv(grip_to_tool)
        main_position, _ = env.object_pose(env.scorer.facts.main)
        box = env.object_aabb(env.scorer.facts.main)[0]
        target = env.object_aabb(env.scorer.facts.target)[0] if env.scorer.facts.target else None  # None: pick, hold and shake
        centre = box.mean(axis=0)
        side = robot.sides[0] if len(robot.sides) == 1 else ("left" if centre[1] - mount[1] > 0 else "right")
        prefix = f"{side}_" if len(robot.sides) == 2 else ""
        chain = UsdChain(robot.usd_path, f"{prefix}grip_base")
        joints = robot.arm_joints[side]

        finger_reach = fingertip_reach(gripper)

        # grasp across the object's narrow horizontal side, from above
        points = env.poses.local_points(env.scorer.facts.main)
        _, quat = env.object_pose(env.scorer.facts.main)
        w, x, y, z = quat[0]
        world = Rotation.from_quat([x, y, z, w]).apply(points) + main_position[0]
        spread = world[:, :2] - world[:, :2].mean(axis=0)
        along = spread @ np.linalg.eigh(spread.T @ spread)[1][:, -1]
        others = [env.object_aabb(name)[0] for name in env.objects if name != env.scorer.facts.main]
        best = None
        for station in np.quantile(along, np.linspace(0.15, 0.85, 15)):  # where along the object to hold it
            # a short object is held as a whole: a slice of it may hold one face of a primitive's corners
            near = world if np.ptp(along) < GRASP_WIDTH else world[np.abs(along - station) < 0.035]
            # across the object here: the horizontal direction in which this stretch of it is narrowest
            turns = np.radians(np.arange(180.0))
            directions = np.stack([np.cos(turns), np.sin(turns)], axis=1)
            projected = near[:, :2] @ directions.T
            narrowest = np.ptp(projected, axis=0).argmin()
            across, width = directions[narrowest], np.ptp(projected[:, narrowest])
            along_here = np.array([-across[1], across[0]])
            middle = (0.5 * (projected[:, narrowest].min() + projected[:, narrowest].max()) * across
                      + np.median(near[:, :2] @ along_here) * along_here)
            if width > GRASP_WIDTH - 0.02:
                continue
            # the open fingers come down on either side: how far they stay from every other object
            fingers = middle + np.outer([-0.5, -0.25, 0.25, 0.5], GRASP_WIDTH * across)
            room = min((np.linalg.norm(np.maximum(0, np.maximum(low[:2] - finger, finger - high[:2])))
                        for low, high in others for finger in fingers), default=1.0)
            if best is None or room > best[0]:
                best = (room, middle, across, 0.5 * (near[:, 2].min() + near[:, 2].max()), width)
        if best is None:
            raise RuntimeError(f"{args.robot}: {env.scorer.facts.main} is wider than the gripper everywhere")
        room, middle, across, height, width = best
        width = width or float(np.abs(across) @ (box[1] - box[0])[:2])  # a primitive has no surface points
        opening = np.array([*across, 0.0])
        # the pads reach at most half way down a low object (a pen, a spoon), the fingertips down to
        # TABLE_CLEARANCE above the table; taller objects are held at their middle as before
        tip_inset = min(args.tip_inset, 0.5 * float(box[1][2] - env.table_top_z))
        inset = finger_reach - tip_inset  # tool frame to grasp point, along the approach
        grasp = np.array([*middle, max(height, env.table_top_z + tip_inset + TABLE_CLEARANCE)])
        # release with the object's underside RELEASE_GAP above the target's top
        if target is None:  # the shake: SHAKE up from the lifted pose and back
            place = grasp + [0, 0, CLEARANCE + SHAKE - 0.05]
        else:
            place = np.array([*target.mean(axis=0)[:2], target[1][2] + RELEASE_GAP + grasp[2] - box[0][2]])

        state = robot.canonical_to_joint_targets(robot.start_canonical())
        plan = None
        for tilt in TILTS:
            lean = Rotation.from_euler("y", -tilt, degrees=True).apply([0.0, 0.0, -1.0])  # down, leaning to +x
            for flip in (1.0, -1.0):
                frame = grasp_frame(lean, flip * opening)

                def tool(point, frame=frame, lean=lean):
                    pose = np.eye(4)
                    pose[:3, :3] = frame
                    pose[:3, 3] = point - inset * lean  # the tool frame, in the world
                    return root_inv @ pose @ tool_to_grip  # the gripper frame, in the robot root

                waypoints, q = [], state
                for point in (grasp + [0, 0, CLEARANCE], grasp, grasp + [0, 0, CLEARANCE], place + [0, 0, 0.05], place):
                    q = solve(chain, joints, q, tool(point))
                    if q is None:
                        break
                    waypoints.append(q)
                if len(waypoints) == 5:
                    plan = dict(tilt=tilt, flip=flip, waypoints=waypoints, tool=tool)
                    break
            if plan:
                break
        if plan is None:
            raise RuntimeError(f"{args.robot}: no reachable grasp of {env.scorer.facts.main} at {grasp.round(3).tolist()}")

        video = None if args.no_video else FfmpegPipe(robot.control_hz)
        command = robot.start_canonical()[None].copy()
        gripper_column = robot.gripper_indices[robot.sides.index(side)]
        # an arm's joints sit just before its gripper column in the canonical action
        columns = dict(zip(joints, range(gripper_column - len(joints), gripper_column)))
        success, lifted = False, 0.0
        held = dict(on=False, first=None, turned=0.0, moved=0.0, now=0.0, after={}, phase="")
        finger_ids = [env.joint_names.index(j) for j in gripper.joints(prefix)]

        def in_hand():
            "The object's pose in the tool frame, from the simulated joints and the object's pose."
            measured = dict(zip(env.joint_names, map(float, N(env.art.data.joint_pos)[0])))
            hand = root @ chain.pose(dict(state, **measured)) @ grip_to_tool   # the tool frame, in the world
            position, (w, x, y, z) = env.object_pose(env.scorer.facts.main)[0][0], env.object_pose(env.scorer.facts.main)[1][0]
            turn = Rotation.from_matrix(hand[:3, :3]).inv() * Rotation.from_quat([x, y, z, w])
            return turn, hand[:3, :3].T @ (np.asarray(position) - hand[:3, 3])

        def pad_force(link):
            "The pad link's summed contact force from the main object, world frame."
            return N(env.contact_forces(f"contact_{link}"))[0, 0, env.contact_cols[env.scorer.facts.main]].sum(axis=0)

        def step():
            nonlocal success, lifted
            observation, _, done_now = env.step(command, render=video is not None)
            success = success or bool(done_now[0])
            lifted = max(lifted, float(env.object_aabb(env.scorer.facts.main)[0][0][2] - box[0][2]))
            if held["on"]:
                turn, offset = in_hand()
                if held["first"] is None:
                    held["first"] = (turn, offset)
                held["now"] = float(np.degrees((held["first"][0].inv() * turn).magnitude()))
                held["turned"] = max(held["turned"], held["now"])
                if args.trace:
                    q = N(env.art.data.joint_pos)[0]
                    hand = root @ chain.pose(dict(state, **dict(zip(env.joint_names, map(float, q))))) @ grip_to_tool
                    torque = N(env.art.data.applied_torque)[0]
                    pads = [pad_force(link) for link in robot.hand_links[side][:2]]
                    print("TRACE " + json.dumps(dict(
                        t=env.t, phase=held["phase"], turned=round(held["now"], 2),
                        offset_mm=(1000 * (offset - held["first"][1])).round(2).tolist(),
                        fingers=[round(float(q[k]), 4) for k in finger_ids],
                        torque=[round(float(torque[k]), 3) for k in finger_ids],
                        hand_z=round(float(hand[2, 3]), 4),
                        normal_dir=[np.round(hand[:3, :3].T @ f / max(np.linalg.norm(f), 1e-9), 2).tolist() for f in pads],
                        normal_n=[round(float(np.linalg.norm(f)), 2) for f in pads])),
                        flush=True)
                held["moved"] = max(held["moved"], float(np.linalg.norm(offset - held["first"][1])))
            elif args.trace:  # the fingers without an object: open, closing, releasing
                q = N(env.art.data.joint_pos)[0]
                torque = N(env.art.data.applied_torque)[0]
                print("TRACE " + json.dumps(dict(t=env.t, phase=held["phase"],
                                                 fingers=[round(float(q[k]), 4) for k in finger_ids],
                                                 torque=[round(float(torque[k]), 3) for k in finger_ids])), flush=True)
            if video is None:
                return
            top = np.asarray(observation["images"]["head_left"][0])
            wrist = np.asarray(observation["images"][f"{side}_wrist"][0])
            scale = top.shape[0] / wrist.shape[0]
            rows = (np.arange(top.shape[0]) / scale).astype(int)
            cols = (np.arange(int(wrist.shape[1] * scale)) / scale).astype(int)
            video.append(np.concatenate([top, wrist[rows][:, cols]], axis=1))

        def move(goal, opening_value, speed=SPEED):
            start = command[0].copy()
            end = start.copy()
            for name in joints:
                end[columns[name]] = goal[name]
            end[gripper_column] = opening_value
            steps = max(8, int(np.ceil(np.abs(end - start)[[columns[j] for j in joints]].max() / (speed / robot.control_hz))))
            for k in range(1, steps + 1):
                command[0] = start + minimum_jerk(k / steps) * (end - start)
                step()

        def hold(opening_value, steps):
            command[0, gripper_column] = opening_value
            for _ in range(steps):
                step()

        above, at, lift, over, down = plan["waypoints"]
        held["phase"] = "start"
        hold(1.0, 10)
        held["phase"] = "approach"
        move(above, 1.0)
        held["phase"] = "descend"
        move(at, 1.0)
        held["phase"] = "close"
        hold(0.0, 25)
        held["on"] = True  # from the closed grasp on the table to the release
        held["phase"] = "lift"
        move(lift, 0.0)
        held["after"]["lift"] = round(held["now"], 1)
        grip = grip_state(env, gripper, prefix, command[0, gripper_column])
        # the object may have settled in the pads: place it from where it actually hangs, by how far it
        # slid out along the fingers since the grasp closed (from the measured joints: a lagging arm is
        # not slip)
        slip = max(0.0, float((in_hand()[1] - held["first"][1])[2])) if held["first"] is not None else 0.0
        if target is not None and lifted > 0.5 * CLEARANCE:
            settled = solve(chain, joints, lift, plan["tool"](place + [0, 0, 0.05 + slip]))
            lowered = settled and solve(chain, joints, settled, plan["tool"](place + [0, 0, slip]))
            if lowered:
                over, down = settled, lowered
        if target is None:
            held["phase"] = "hold"
            hold(0.0, 2 * robot.control_hz)
            held["after"]["hold"] = round(held["now"], 1)
            for k in range(SHAKES):
                held["phase"] = f"up{k}"
                move(over, 0.0, SHAKE_SPEED)
                held["phase"] = f"down{k}"
                move(down, 0.0, SHAKE_SPEED)
            hold(0.0, robot.control_hz)
            held["after"]["shake"] = round(held["now"], 1)
            kept = float(env.object_aabb(env.scorer.facts.main)[0][0][2] - box[0][2]) > 0.5 * CLEARANCE
            held["on"] = False
            move(at, 0.0)
            hold(1.0, 20)
            move(above, 1.0)
        else:
            kept = None
            held["phase"] = "carry"
            move(over, 0.0)
            held["after"]["carry"] = round(held["now"], 1)
            held["phase"] = "lower"
            move(down, 0.0)
            held["after"]["lower"] = round(held["now"], 1)
            held["phase"] = "rest"
            hold(0.0, 10)  # come to rest before letting go
            held["after"]["rest"] = round(held["now"], 1)
            held["on"] = False
            held["phase"] = "release"
            hold(1.0, 20)
            held["phase"] = "retreat"
            move(over, 1.0)
            held["phase"] = "end"
            hold(1.0, 20)

        name = f"{args.robot}__{args.task.replace('/', '_')}__{args.perturbation}_s{args.seed}"
        if video is not None:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"{name}.mp4").write_bytes(video.read())
            video.close()
        success = success if kept is None else kept
        sim_mass = float(N(env.scene[env.objects[env.scorer.facts.main]["key"]].data.body_mass).sum() / env.num_envs)
        result = dict(robot=args.robot, gripper=gripper.name, task=args.task, perturbation=args.perturbation,
                      seed=args.seed, arm=side, backend=env.backend.family,
                      approach_tilt_deg=plan["tilt"], finger_room_m=round(float(room), 3), slip_m=round(slip, 3),
                      turned_in_hand_deg=round(held["turned"], 1), turned_after_deg=held["after"],
                      moved_in_hand_m=round(held["moved"], 4), success=success, lifted_m=round(lifted, 3), steps=env.t,
                      width_m=round(float(width), 4), mass_kg=args.mass, sim_mass_kg=round(sim_mass, 4),
                      tip_inset_m=round(tip_inset, 4), grip=grip,
                      video=None if video is None else str(args.output / f"{name}.mp4"))
        print("DEMO " + json.dumps(result), flush=True)
    finally:
        env.close()
    print(f"{'PASSED' if result['success'] else 'FAILED'} -- {args.robot} {args.task}: scripted pick and place", flush=True)
    done()


if __name__ == "__main__":
    main()
