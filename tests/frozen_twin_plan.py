"""FROZEN: the twin planner of main e8089f7 (``realm/environments/twin_transfer.build_plan``), the reference for
tests/test_twin_plan_format.py and the P6s2c1 equality sweep.

Copied verbatim when a shared robot's twin plan became the DROID ``ScenePlan`` with ``EnvSpec.transfer`` (track
P6s2c1): it returns the shared engine's twin dict with the DROID plan embedded as ``droid_source``. DO NOT EDIT: a
change here changes what "the same draws as the plans it replaced" means. Only the import block differs: the helpers
(``placement``, ``raised_start``, ``require_visible_task``, ``REVIEW_CAMERA_SIZE``) are the live ones in
``realm.environments.twin_transfer``, which P6s2c1 did not change.

Not counted by the quality ratchet or coverage: both measure realm/ only.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from realm.environments import view_setup
from realm.environments.availability import require_droid_task_execution
from realm.environments.capabilities import UnsupportedCell
from realm.environments.twin_transfer import REVIEW_CAMERA_SIZE, placement, raised_start, require_visible_task
from realm.robots import occupancy


def build_plan(task, robot, rng, run_ids, kind, background):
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
    source = droid_plan(task, kind, 1, rng, run_ids=run_ids, catalog=catalog, robot="DROID",
                        multi_view=False, control="ee_absolute", pose_workspace=workspace if kind == "VB-POSE" else None,
                        view_rig=rig,
                        # the robot that stands at this scene, in DROID's frame: nothing is planned inside it
                        robot_occupancy=occupancy.translated(view_setup.shared_robot_boxes(robot, start), -translation))
    src = source.env_specs[0]
    require_droid_task_execution(task, src.task_type, robot=robot.key)
    surface = next(o for o in src.objects if o.role == "surface")
    assert abs(float(surface.position[2] + surface.height / 2) - table_top) < 1e-9, "a perturbation moved the tabletop"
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
    camera = asdict(next(cam for cam in src.cameras if cam.name == "external_0"))
    camera["position"] = (np.asarray(camera["position"]) + translation).tolist()
    camera["width"], camera["height"] = REVIEW_CAMERA_SIZE
    episode = dict(run_id=int(run_ids[0]), prompt=src.instruction,
                   poses={}, camera=None, light=None, room=None)
    if kind == "V-AUG":
        episode["image_aug"] = copy.deepcopy(src.image_aug)
    elif kind == "B-HOBJ":
        episode["physics"] = copy.deepcopy(src.main_object().physics)
    elif kind == "V-VIEW":
        episode["camera"] = dict(position=list(camera["position"]), orientation=list(camera["orientation"]))
    elif kind == "V-LIGHT":
        episode["light"] = copy.deepcopy(src.extras["light"])
    elif kind == "V-BG":
        background = src.extras["background"]
        episode["room"] = background.removeprefix("room:")
    name = Path(str(task)).parent.name
    spec = dict(name=name, suite="REALM_DROID10_TWIN", task_type=src.task_type,
                prompt=src.instruction, objects=objects, rubric={},
                scene=dict(table_z_in_torso=table_top - float(torso[2]), floor_z=0.0,
                           droid_twin=dict(scenery=scenery, panorama=panorama,
                                           translation=translation.tolist(), review_camera=camera)))
    if kind == "V-LIGHT":
        # Author lighting before OVRTX builds its render scene: post-build USD light edits do not reliably update it.
        spec["scene"]["droid_twin"]["light"] = copy.deepcopy(episode["light"])
    require_visible_task(robot, src, translation, start, episode["camera"])
    return dict(schema_version=1, configuration=robot.knobs.as_dict(), robot=robot.key,
                **({"robot_start": start} if start is not None else {}),
                **({"robot_provenance": robot.provenance} if hasattr(robot, "provenance") else {}),
                task=spec, perturbation=kind, background=background, pool=[], placeholders=[],
                episodes=[episode],
                droid_source=source.to_dict())
