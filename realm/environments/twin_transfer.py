"""DROID twin plans for a shared-engine embodiment: the DROID plan, moved by one horizontal translation."""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from realm.environments import view_rules, view_setup
from realm.environments.availability import require_droid_task_execution
from realm.environments.capabilities import UnsupportedCell
from realm.environments.footprints import round_top, top_extent, top_yaw
from realm.environments.spec import RobotTransfer, ScenePlan
from realm.placement import support_top
from realm.robots import occupancy


#: Half width (m) of the strip in front of the torso a humanoid's table edge is measured in.
BODY_HALF_WIDTH = 0.18
#: The scene is moved this far (m) behind the torso before a G1 is placed against the table front.
TORSO_SETBACK = 0.15
#: Gap (m) between a G1's body front and the table front.
G1_TABLE_GAP = 0.015
#: A G1's idle hands are raised to (x forward, |y| sideways, z above the table) in the torso frame.
G1_RAISED_HAND = (0.17, 0.30, 0.24)
#: Shared-engine joints per arm block in the canonical vector (7 arm joints + the gripper).
ARM_BLOCK = 8
ARM_JOINTS = 7
REVIEW_CAMERA_SIZE = (640, 480)


def table_front(top, body_half_width=BODY_HALF_WIDTH):
    """Nearest tabletop edge in the strip occupied by the robot's torso."""
    if top.round:
        dy = max(0.0, abs(top.centre[1]) - body_half_width)
        if dy < top.radius:
            return float(top.centre[0] - np.sqrt(top.radius**2 - dy**2))
        return float(top[0])
    if top.turned:
        vertices = [top.env(u, v) for u, v in ((-top.half[0], -top.half[1]),
                    (top.half[0], -top.half[1]), (top.half[0], top.half[1]), (-top.half[0], top.half[1]))]
    else:
        x0, x1, y0, y1 = top
        vertices = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    candidates = [x for x, y in vertices if abs(y) <= body_half_width]
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        for y in (-body_half_width, body_half_width):
            if (a[1] < y < b[1]) or (b[1] < y < a[1]):
                candidates.append(a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]))
    return float(min(candidates, default=top[0]))


def placement(src, robot, surface):
    torso = robot.torso_in_base()[:3, 3]
    translation = np.array([float(torso[0]) - TORSO_SETBACK, float(torso[1]), 0.0])
    if robot.family == "g1":
        from realm.robots.g1_spec import BODY_FRONT_IN_BASE

        top = support_top(surface.position, top_extent(src, surface), disc=round_top(src), yaw=top_yaw(src))
        translation[0] = BODY_FRONT_IN_BASE + G1_TABLE_GAP - table_front(top)
    return translation


def raised_start(robot, table_z):
    """Reset a humanoid's idle hands above the props, before the settling drop."""
    if robot.family != "g1":
        return None
    from realm.robots.arm_ik import ArmIK

    start = robot.start_canonical().copy()
    x, y, dz = G1_RAISED_HAND
    for index, side in enumerate(robot.sides):
        ik = ArmIK(robot.model, side)
        arm = slice(index * ARM_BLOCK, index * ARM_BLOCK + ARM_JOINTS)
        result = ik.solve([x, y if side == "left" else -y, table_z + dz], [1.0, 0.0, 0.0], q0=start[arm])
        if not result.ok:
            raise UnsupportedCell(f"{robot.key}: no raised reset posture above this tabletop")
        start[arm] = result.q
    return start.tolist()


def reset_view_reports(robot, src, translation, start=None, head_pose=None, body=True):
    """``view_rules`` report per policy camera at reset: ``src`` (DROID frame) moved by ``translation``."""
    task, solid = view_setup.scene_boxes(src, translation)
    links = view_setup.shared_robot_boxes(robot, start) if body else []
    views = view_setup.shared_views(robot, start)
    if head_pose is not None:
        views["head_left"] = view_setup.posed(views["head_left"], head_pose["position"], head_pose["orientation"])
    return {name: view_rules.view_report(view, task, links, solid) for name, view in views.items()}


def require_visible_task(robot, src, translation, start=None, head_pose=None):
    """Refuse a transfer whose main object no policy camera shows at reset; the robot's links are left out."""
    reports = reset_view_reports(robot, src, translation, start, head_pose, body=False)
    if view_rules.visible_in_any(reports):
        return reports
    main = src.main_object().name
    detail = "; ".join(
        f"{camera}: " + ("; ".join(view_rules.view_problems(report)) or "not the main object")
        for camera, report in reports.items())
    raise UnsupportedCell(f"{robot.key}: no policy camera shows the main object {main} at reset ({detail})")


def is_twin(task):
    return not isinstance(task, dict) and "REALM_DROID10_TWIN" in Path(str(task)).parts


def view_camera(src, translation):
    "The DROID camera a shared robot's V-VIEW head rig is anchored at (OpenGL pose, moved by ``translation``)."
    camera = src.camera("external_0")
    return dict(position=(np.asarray(camera.position) + translation).tolist(), orientation=list(camera.orientation))


def build_plan(task, robot, rng, run_ids, kind, background, *, seed):
    """The DROID planner's ``ScenePlan`` for ``robot``: one env, planned around the robot's occupancy, workspace and
    view rig, with ``EnvSpec.transfer`` recording how the scene moves into the robot's frame. ``seed`` (the run's) is
    recorded as the plan's provenance; no draw reads it."""
    from realm.environments.planner import build_plan as droid_plan, default_catalog
    from realm.environments.perturbations.registry import PERTURBATION_FNS

    require_droid_task_execution(task, robot=robot.key)
    if kind not in PERTURBATION_FNS:
        raise ValueError(f"unknown perturbation {kind!r}")
    run_ids = list(run_ids)
    if len(run_ids) != 1:
        raise UnsupportedCell("DROID twin embodiment transfer currently requires one environment per wave")
    # A private rng copy: the caller's per-rollout stream must not advance here.
    catalog = default_catalog()
    base = droid_plan(task, "Default", 1, copy.deepcopy(rng), catalog=catalog,
                      robot_occupancy=[]).env_specs[0]
    require_droid_task_execution(task, base.task_type, robot=robot.key)
    surface = next(o for o in base.objects if o.role == "surface")
    translation = placement(base, robot, surface)
    from realm.environments.workspace import shared_workspace

    workspace = shared_workspace(robot, translation)
    torso = robot.torso_in_base()[:3, 3]
    table_top = float(surface.position[2] + surface.height / 2)
    start = raised_start(robot, table_top - float(torso[2]))
    # The unperturbed transfer must be viewable first: a V-VIEW camera does not make the task this robot's.
    require_visible_task(robot, base, translation, start)
    rig = dict(view_setup.shared_rig(robot, translation, start), viewer=robot.key) if kind == "V-VIEW" else None
    source = droid_plan(task, kind, 1, rng, run_ids=run_ids, catalog=catalog, robot="DROID", seed=seed,
                        multi_view=False, control="ee_absolute", pose_workspace=workspace if kind == "VB-POSE" else None,
                        view_rig=rig,
                        # the robot that stands at this scene, in DROID's frame: nothing is planned inside it
                        robot_occupancy=occupancy.translated(view_setup.shared_robot_boxes(robot, start), -translation))
    src = source.env_specs[0]
    require_droid_task_execution(task, src.task_type, robot=robot.key)
    surface = next(o for o in src.objects if o.role == "surface")
    assert abs(float(surface.position[2] + surface.height / 2) - table_top) < 1e-9, "a perturbation moved the tabletop"
    src.extras.setdefault("background", background)
    src.transfer = RobotTransfer(robot=robot.key, translation=translation.tolist(), configuration=robot.knobs.as_dict(),
                                 start=start, provenance=getattr(robot, "provenance", None))
    require_visible_task(robot, src, translation, start, view_camera(src, translation) if kind == "V-VIEW" else None)
    return source.to_dict()


def shared_view(plan, robot):
    """The shared engine's wave dict of a twin ``ScenePlan`` (``EnvSpec.transfer`` set): the DROID scene moved into
    ``robot``'s frame; read, never journalled. Any other plan is returned as it is; a twin plan from before P6s2c1
    (one embedding ``droid_source``) is refused."""
    if "droid_source" in plan:
        raise ValueError("a twin plan saved before P6s2c1 (droid_source) does not load; plan the cell again")
    if "env_specs" not in plan:
        return plan
    src = ScenePlan.from_dict(plan).env_specs[0]
    transfer, kind = src.transfer, plan["perturbation"]
    translation = np.asarray(transfer.translation)
    torso = robot.torso_in_base()[:3, 3]
    table_top = float(next(o.position[2] + o.height / 2 for o in src.objects if o.role == "surface"))
    objects, scenery = [], []
    for obj in src.objects:
        fields = asdict(obj)
        fields["position"] = (np.asarray(obj.position) + translation).tolist()
        if obj.role == "surface" or (obj.fixed_base and not obj.is_articulated):
            scenery.append(fields)
            continue
        centre = np.asarray(fields["position"]) - torso
        objects.append(dict(name=obj.name, role=obj.role, bounding_box=list(obj.extent),
                            asset=dict(source="droid_twin", object=fields),
                            xy_torso=centre[:2].tolist(),
                            orientation_torso_xyzw=list(obj.orientation),
                            centre_z_above_table=float(obj.position[2] - table_top),
                            fixed_base=obj.fixed_base))
    panorama = copy.deepcopy(src.extras.get("panorama") or {})
    if panorama.get("centre") is not None:
        panorama["centre"] = (np.asarray(panorama["centre"]) + translation).tolist()
    camera = dict(asdict(src.camera("external_0")), **view_camera(src, translation))
    camera["width"], camera["height"] = REVIEW_CAMERA_SIZE
    episode = dict(run_id=int(plan["run_ids"][0]), prompt=src.instruction, poses={}, camera=None, light=None, room=None)
    if kind == "V-AUG":
        episode["image_aug"] = copy.deepcopy(src.image_aug)
    elif kind == "B-HOBJ":
        episode["physics"] = copy.deepcopy(src.main_object().physics)
    elif kind == "V-VIEW":
        episode["camera"] = view_camera(src, translation)
    elif kind == "V-LIGHT":
        episode["light"] = copy.deepcopy(src.extras["light"])
    elif kind == "V-BG":
        episode["room"] = src.extras["background"].removeprefix("room:")
    twin = dict(scenery=scenery, panorama=panorama, translation=transfer.translation, review_camera=camera)
    spec = dict(name=src.task, suite="REALM_DROID10_TWIN", task_type=src.task_type,
                prompt=src.instruction, objects=objects, rubric={},
                scene=dict(table_z_in_torso=table_top - float(torso[2]), floor_z=0.0, droid_twin=twin))
    return dict(schema_version=1, configuration=transfer.configuration, robot=transfer.robot,
                **({"robot_start": transfer.start} if transfer.start is not None else {}),
                **({"robot_provenance": transfer.provenance} if transfer.provenance is not None else {}),
                task=spec, perturbation=kind, background=src.extras["background"], pool=[], placeholders=[],
                episodes=[episode])
