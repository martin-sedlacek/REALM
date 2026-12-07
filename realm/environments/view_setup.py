"""DROID and shared-embodiment plans as ``view_rules`` inputs: task boxes, obstacle boxes, cameras (host-only)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from realm import plan_math as pm
from realm.environments import view_rules
from realm.robots import occupancy


def planned_aabb(obj):
    """(lower, upper) of an object's planned env-frame AABB: its extent rotated about its AABB centre."""
    extent = np.asarray(obj.extent if obj.extent is not None else (0.0, 0.0, 0.0), float)
    half = pm.matmul(np.abs(Rotation.from_quat(obj.orientation).as_matrix()), extent / 2)
    centre = np.asarray(obj.position, float)
    return centre - half, centre + half


def scene_boxes(spec, offset=(0.0, 0.0, 0.0)):
    """(task, scene) boxes shifted by ``offset``; only primitives and the support occlude (asset AABBs are hulls)."""
    offset = np.asarray(offset, float)
    task, scene = {}, []
    for obj in spec.objects:
        if obj.extent is None:
            continue
        lower, upper = (bound + offset for bound in planned_aabb(obj))
        if obj.kind == "primitive" or obj.role == "surface":
            scene.append(view_rules.aligned_box(obj.name, lower, upper))
        if obj.role in view_rules.TASK_ROLES:
            task[obj.name] = dict(role=obj.role, lower=lower, upper=upper)
    return task, scene


def droid_link_poses(robot):
    """({link: 4x4 env-frame pose}, occupancy model, definition) of a ``RobotSpec`` at its reset posture."""
    from realm.robots.definition import load_definition

    definition = load_definition(robot.definition)
    model = occupancy.load(occupancy.droid_occupancy_name(definition))
    reset = list(robot.reset_joint_pos) if robot.reset_joint_pos else list(definition.reset_joint_pos)
    joints = dict(zip(definition.arm_joints, reset), **definition.gripper_joint_pos_dict)
    root = occupancy.pose_matrix([robot.position[0], robot.position[1], robot.position[2] + robot.base_height],
                                 robot.orientation)
    return occupancy.link_poses(model, joints, root, definition.joint_frame_overrides), model, definition


def droid_robot_boxes(robot):
    """The arm's link boxes plus the column it stands on (env frame)."""
    poses, model, definition = droid_link_poses(robot)
    out = occupancy.boxes(model, poses)
    column = (definition.column or {}).get("size") if hasattr(definition, "column") else None
    if column and robot.base_height > 0:
        half = np.array([column[0] / 2, column[1] / 2, 0.0])
        foot = np.asarray(robot.position, float)
        out.append(view_rules.aligned_box("base_column", foot - half, foot + half + [0, 0, robot.base_height]))
    return out


def droid_camera(camera, full_res, link_poses=None, model=None):
    """A ``CameraSpec`` as a ``view_rules`` camera at the delivered observation size (native with ``full_res``)."""
    from realm.sim.camera_rules import observation_size

    width, height = observation_size(camera.width, camera.height, full_res)
    focal = float(camera.focal_length) / float(camera.horizontal_aperture) * width
    if camera.is_wrist:
        mount = link_poses[camera.mount_link]
        position = mount[:3, 3] + pm.matmul(mount[:3, :3], np.asarray(camera.offset_pos, float))
        orientation = (Rotation.from_matrix(mount[:3, :3]) * Rotation.from_quat(camera.offset_rot)).as_quat()
    else:
        position, orientation = np.asarray(camera.position, float), np.asarray(camera.orientation, float)
    return dict(position=np.asarray(position, float), orientation=np.asarray(orientation, float),
                intrinsics=[[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]],
                crop=(0, 0, height, width), near=float(camera.clipping_range[0]),
                attached=occupancy.rigid_group(model, camera.mount_link) if camera.is_wrist else frozenset())


def droid_rig(spec, full_res):
    """Who looks at a DROID plan: the external camera optics, the robot's boxes, the frame offset."""
    external = next(cam for cam in spec.cameras if not cam.is_wrist)
    return dict(camera=droid_camera(external, full_res), robot=droid_robot_boxes(spec.robot), offset=np.zeros(3))


def droid_views(spec, full_res):
    """{camera name: view_rules camera} for every policy camera of a DROID plan."""
    poses, model, _ = droid_link_poses(spec.robot)
    return {cam.name: droid_camera(cam, full_res, poses, model) for cam in spec.cameras}


def shared_link_poses(robot, start=None):
    """({link: 4x4 pose, robot world frame}, occupancy model) at the reset posture (``start``: canonical vector)."""
    # a robot authored from data at spawn states its boxes itself; the others are measured
    occupancy_model = getattr(robot, "occupancy_model", None)
    model = occupancy_model() if occupancy_model else occupancy.load(occupancy.shared_occupancy_name(robot))
    start = robot.start_canonical() if start is None else np.asarray(start, float)
    joints = {**robot.canonical_to_joint_targets(start), **getattr(robot, "held_joint_positions", {})}
    position, orientation = robot.reset_root_pose()
    return occupancy.link_poses(model, joints, occupancy.pose_matrix(position, orientation)), model


def shared_robot_boxes(robot, start=None):
    poses, model = shared_link_poses(robot, start)
    return occupancy.boxes(model, poses)


def shared_views(robot, start=None, head_stereo=False):
    """{camera name: view_rules camera} of a shared profile's policy cameras at reset."""
    poses, occupied = shared_link_poses(robot, start)
    flip = Rotation.from_matrix(np.diag([1.0, -1.0, -1.0]))      # ROS / OpenCV camera axes -> OpenGL
    views = {}
    for key, model in robot.camera_models(head_stereo=head_stereo).items():
        if model.get("fisheye"):
            # view_rules projects pinhole cameras only: an f-theta wrist lens is not judged at plan time.
            continue
        link = poses[model["link"]]
        w, x, y, z = model["rot"]
        width, height = model["sensor_size"]
        centre = (width / 2, height / 2) if model["centred"] else (model["cx"], model["cy"])
        views[key] = dict(
            position=link[:3, 3] + pm.matmul(link[:3, :3], np.asarray(model["pos"], float)),
            orientation=(Rotation.from_matrix(link[:3, :3]) * Rotation.from_quat([x, y, z, w]) * flip).as_quat(),
            intrinsics=[[model["fx"], 0.0, centre[0]], [0.0, model["fy"], centre[1]], [0.0, 0.0, 1.0]],
            crop=tuple(model["crop"]), near=float(model["near"]),
            attached=occupancy.rigid_group(occupied, model["link"]))
    return views


def shared_rig(robot, translation, start=None):
    """The head camera's optics and the robot's boxes in the DROID plan's frame (``translation`` to the robot)."""
    translation = np.asarray(translation, float)
    head = shared_views(robot, start)["head_left"]
    return dict(camera=head, robot=occupancy.translated(shared_robot_boxes(robot, start), -translation),
                offset=np.zeros(3))


def posed(rig_camera, position, orientation):
    """The rig's optics at another pose, off its mount: the whole robot can now stand in its way."""
    return dict(rig_camera, position=np.asarray(position, float), orientation=np.asarray(orientation, float),
                attached=frozenset())
