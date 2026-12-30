"""build_plan(): task, stage, robot and camera configs + catalogue + rng -> ScenePlan, byte-identical per seed."""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from collections.abc import Sequence

import numpy as np

from realm.assets import catalog as catalog_module
from realm.assets.catalog import Catalog
from realm.config.io import load_pose_table, load_yaml
from realm.config.shared import (
    DEFAULT_CAM1_KEY,
    DEFAULT_CAM2_KEY,
    DEFAULT_RESET_JOINTPOS,
    DEFAULT_SEED,
    DRAWER_TASK_TYPES,
    DROID_BASE_HEIGHT,
    PLACEMENT_TASK_TYPES,
    PLACEMENT_TRIES,
    TASK_TYPES,
    UNSUPPORTED_BY_PERTURBATION,
    WRIST_CAMERA_FALLBACK,
)
from realm.environments.layout_rules import AUTHORED, PERTURBED, legalize
from realm.environments.object_specs import object_from_cfg
from realm.environments.perturbations._context import PlanContext
from realm.environments.perturbations.registry import PERTURBATION_FNS
from realm.environments.scoring import droid_ladders
from realm.environments.spec import (
    DEFAULT_CLIPPING_RANGE,
    CameraSpec,
    EnvSpec,
    LightSpec,
    ObjectSpec,
    RobotSpec,
    ScenePlan,
)
from realm.environments.ladder import load_task_progressions
from realm.common.geometry import camera_pose_in_env, quat_to_euler_xyz, yaw_quat
from realm.common.placement import PlacementError
from realm.common.version import realm_version

REALM_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REALM_ROOT / "realm" / "config"
TASK_SCHEMA_VERSION = 2
SPAWN_BBOX_KEYS = ("x_min", "x_max", "y_min", "y_max", "z")
ARM_JOINTS = 7
#: Tolerance (deg) between a stage's declared ``top_rectangle`` yaw and its surface's orientation.
TOP_YAW_TOL_DEG = 0.1


def task_words(task_uuid: str) -> list:
    """The task id as four 32-bit words (SHA-256, so it is stable across processes and platforms)."""
    digest = hashlib.sha256(str(task_uuid).encode("utf-8")).digest()
    return [int.from_bytes(digest[i:i + 4], "little") for i in range(0, 16, 4)]


def task_stream(rng: np.random.Generator, task_uuid: str) -> np.random.Generator:
    """A generator for one rollout of ``task_uuid``: advances ``rng`` by exactly one draw."""
    return np.random.default_rng([int(rng.integers(2 ** 63)), *task_words(task_uuid)])


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        data = load_yaml(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return data


def resolve_task_cfg_path(task_cfg_path, config_root=None) -> Path:
    """Absolute path, or a path relative to ``<config_root>/tasks`` (e.g. 'REALM_DROID10_TWIN/<task>/default.yaml')."""
    config_root = Path(config_root or CONFIG_ROOT)
    candidate = Path(task_cfg_path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    rel = config_root / "tasks" / candidate
    if rel.exists():
        return rel
    parts = candidate.parts[-3:]
    rel = config_root / "tasks" / Path(*parts)
    if rel.exists():
        return rel
    raise FileNotFoundError(f"task config {task_cfg_path!r} not found under {config_root / 'tasks'}")


def default_background(task_cfg_path, config_root=None) -> str:
    "The background a run gets without --background: the task stage's own panorama (twin stages), else studio."
    stage = load_stage_config(load_task_config(task_cfg_path, config_root)["stage"], config_root)
    return (stage.get("panorama") or {}).get("background") or "studio"


def load_task_config(task_cfg_path, config_root=None) -> dict:
    path = resolve_task_cfg_path(task_cfg_path, config_root)
    cfg = _load_yaml(path)
    if cfg.get("schema") != TASK_SCHEMA_VERSION:
        raise ValueError(f"{path}: expected `schema: {TASK_SCHEMA_VERSION}` (2.0 task config), got {cfg.get('schema')!r}")
    for key in ("task_type", "instruction", "instruction_obj_to_replace", "objects", "stage"):
        if key not in cfg:
            raise KeyError(f"{path}: missing required key {key!r}")
    if cfg["task_type"] not in TASK_TYPES:
        raise ValueError(f"{path}: task_type {cfg['task_type']!r} not in {TASK_TYPES}")
    if cfg["instruction_obj_to_replace"] not in cfg["instruction"]:
        raise ValueError(f"{path}: instruction_obj_to_replace is not a substring of the instruction")
    roles = [o.get("role") for o in cfg["objects"]]
    if roles.count("main") != 1:
        raise ValueError(f"{path}: exactly one object with role main, got {roles}")
    if roles.count("target") > 1:
        raise ValueError(f"{path}: at most one object with role target, got {roles}")
    cfg.setdefault("name", path.parent.name)
    # the global task id the random streams are keyed on; a suite copied elsewhere keeps its YAML's id
    variant = "" if path.stem == "default" else f"_{path.stem}"
    cfg.setdefault("task_uuid", f"{path.parent.parent.name}/{path.parent.name}{variant}")
    cfg["_path"] = str(path)
    return cfg


def load_stage_config(stage: str, config_root=None) -> dict:
    config_root = Path(config_root or CONFIG_ROOT)
    cfg = _load_yaml(config_root / "stages" / f"{stage}.yaml")
    for key in ("surface", "lights", "robot", "spawn_bbox"):
        if key not in cfg:
            raise KeyError(f"stage {stage!r}: missing required key {key!r}")
    missing = [k for k in SPAWN_BBOX_KEYS if k not in cfg["spawn_bbox"]]
    if missing:
        raise KeyError(f"stage {stage!r}: spawn_bbox lacks {missing}")
    cfg.setdefault("backdrop", [])
    cfg.setdefault("name", stage)
    return cfg


def planner_robot_settings(robot: str = "DROID", config_root=None) -> dict:
    """Robot definition, column height, wrist mount, control mode; DROID fallbacks on a trimmed checkout."""
    config_root = Path(config_root or CONFIG_ROOT)
    settings = {
        "name": robot,
        "definition": robot.lower(),
        "base_height": DROID_BASE_HEIGHT,
        "wrist_camera": dict(WRIST_CAMERA_FALLBACK),
        "control": None,
        "actuator_overrides": {},
        "source": "fallback",
    }
    try:
        from realm.robots.definition import resolve_robot
        robot_settings, definition = resolve_robot(robot, config_root=str(config_root))
    except (FileNotFoundError, ImportError):
        return settings
    settings["definition"] = robot_settings.definition
    settings["base_height"] = float(definition.base_height)
    wrist = getattr(definition, "wrist_camera", None)
    if isinstance(wrist, dict) and "mount_link" in wrist:
        settings["wrist_camera"] = dict(wrist)
    elif wrist is not None and hasattr(wrist, "mount_link"):
        wcfg = {
            "mount_link": wrist.mount_link,
            "offset_pos": list(getattr(wrist, "offset_pos", [0, 0, 0])),
            "offset_rot": list(getattr(wrist, "offset_rot", [0, 0, 0, 1])),
        }
        for key in ("width", "height", "focal_length", "horizontal_aperture", "clipping_range"):
            val = getattr(wrist, key, None)
            if val is not None:
                wcfg[key] = list(val) if key == "clipping_range" else val
        settings["wrist_camera"] = wcfg
    settings["control"] = robot_settings.control
    settings["ee_height_offset"] = robot_settings.ee_height_offset
    settings["actuator_overrides"] = dict(robot_settings.actuator_overrides)
    settings["num_arm_joints"] = definition.num_arm_joints
    settings["reset_joint_pos"] = list(definition.reset_joint_pos)
    settings["source"] = robot_settings.source_path or "resolve_robot"
    return settings


def load_cameras_config(config_root=None) -> dict:
    config_root = Path(config_root or CONFIG_ROOT)
    cfg = _load_yaml(config_root / "env" / "cameras.yaml")
    for key in ("external", "wrist"):
        if key not in cfg:
            raise KeyError(f"cameras.yaml: missing {key!r}")
    return cfg


def load_camera_extrinsics(config_root=None) -> dict:
    config_root = Path(config_root or CONFIG_ROOT)
    return load_pose_table(config_root / "env" / "camera_extrinsics.yaml")


def default_catalog() -> Catalog:
    """The curated catalogue at its default path, parsed once per file version and shared read-only."""
    path = catalog_module.DEFAULT_CATALOG_PATH
    stat = os.stat(path)
    return _catalog_at(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2)
def _catalog_at(path: str, mtime_ns: int, size: int) -> Catalog:
    return Catalog.load(path)


def _resolve_extrinsic(key_or_pose, extrinsics: dict) -> tuple[list, list, str]:
    if isinstance(key_or_pose, dict):
        return list(key_or_pose["pos"]), list(key_or_pose["rot"]), "<inline>"
    if key_or_pose not in extrinsics:
        raise KeyError(f"camera extrinsics key {key_or_pose!r} not in camera_extrinsics.yaml")
    return list(extrinsics[key_or_pose]["pos"]), list(extrinsics[key_or_pose]["rot"]), str(key_or_pose)


def _camera_size(cfg: dict, full_res: bool | str) -> dict:
    """``{width, height}`` a camera renders at: the observation size (FOV kept)."""
    from realm.sim.camera_rules import observation_size

    size = observation_size(cfg["width"], cfg["height"], full_res)
    return dict(zip(("width", "height"), size))


def _clipping_range(cfg: dict) -> list:
    return [float(v) for v in cfg.get("clipping_range", DEFAULT_CLIPPING_RANGE)]


def build_cameras(task_cfg: dict, cameras_cfg: dict, extrinsics: dict, robot: RobotSpec,
                  robot_settings: dict, multi_view: bool, full_res: bool | str) -> list[CameraSpec]:
    """external_0 (+ external_1 with multi_view) and the wrist camera, at the observation sizes."""
    ext = cameras_cfg["external"]
    task_cams = task_cfg.get("camera_extrinsics") or {}
    cam1 = task_cams.get("cam1", DEFAULT_CAM1_KEY)
    cam2 = task_cams.get("cam2")
    if cam2 is None:
        cam2 = DEFAULT_CAM1_KEY if cam1 == DEFAULT_CAM2_KEY else DEFAULT_CAM2_KEY

    cameras = []
    keys = [cam1, cam2] if multi_view else [cam1]
    for i, key in enumerate(keys):
        pos_b, rot_b, label = _resolve_extrinsic(key, extrinsics)
        pos, rot = camera_pose_in_env(pos_b, rot_b, robot)
        cameras.append(CameraSpec(
            name=f"external_{i}", **_camera_size(ext, full_res),
            focal_length=float(ext["focal_length"]),
            horizontal_aperture=float(ext["horizontal_aperture"]),
            position=pos, orientation=rot,
            clipping_range=_clipping_range(ext),
        ))
    wr = dict(cameras_cfg["wrist"])
    mount = robot_settings["wrist_camera"]
    for key in ("width", "height", "focal_length", "horizontal_aperture", "clipping_range"):
        if key in mount:
            wr[key] = mount[key]
    cameras.append(CameraSpec(
        name="wrist", **_camera_size(wr, full_res),
        focal_length=float(wr["focal_length"]), horizontal_aperture=float(wr["horizontal_aperture"]),
        mount_link=mount["mount_link"], offset_pos=list(mount.get("offset_pos", [0, 0, 0])),
        offset_rot=list(mount.get("offset_rot", [0, 0, 0, 1])),
        clipping_range=_clipping_range(wr),
    ))
    return cameras


def build_robot_spec(stage_cfg: dict, task_cfg: dict, robot_settings: dict,
                     control: Optional[str]) -> RobotSpec:
    """`control` None -> the robot settings file's mode (`realm/config/robots/<name>.yaml`), else joint."""
    r = stage_cfg["robot"]
    control = control or robot_settings.get("control") or "joint"
    expected_joints = int(robot_settings.get("num_arm_joints", ARM_JOINTS))
    default_reset = robot_settings.get("reset_joint_pos") or DEFAULT_RESET_JOINTPOS
    task_reset = task_cfg.get("reset_joint_pos")
    if task_reset is not None and len(task_reset) == expected_joints:
        reset = [float(v) for v in task_reset]
    elif task_reset is not None and expected_joints == ARM_JOINTS:
        raise ValueError(f"reset_joint_pos must have {expected_joints} entries, got {len(task_reset)}")
    else:
        reset = [float(v) for v in default_reset]
    if len(reset) != expected_joints:
        raise ValueError(f"reset_joint_pos must have {expected_joints} entries, got {len(reset)}")
    return RobotSpec(
        definition=robot_settings["definition"],
        position=list(r.get("position", [0.0, 0.0, 0.0])),
        orientation=yaw_quat(math.radians(float(r.get("yaw_deg", 0.0)))),
        base_height=float(r.get("base_height", robot_settings["base_height"])),
        reset_joint_pos=reset,
        control=control,
        ee_height_offset=float(robot_settings.get("ee_height_offset", 0.0)),
        actuator_overrides=dict(robot_settings.get("actuator_overrides", {})),
    )


def build_env_spec(request: PlanRequest, ctx: PlanContext) -> EnvSpec:
    """The unperturbed EnvSpec for one env; a pure function of its inputs."""
    task_cfg, stage_cfg, robot_settings = ctx.task_cfg, ctx.stage_cfg, ctx.robot_settings
    cameras_cfg, extrinsics, catalog = ctx.cameras_cfg, ctx.camera_extrinsics, ctx.catalog
    multi_view, control = request.multi_view, request.control
    spawn_bbox = {k: float(v) for k, v in (task_cfg.get("spawn_bbox") or stage_cfg["spawn_bbox"]).items()}
    for k in SPAWN_BBOX_KEYS:
        if k not in spawn_bbox:
            raise KeyError(f"spawn_bbox lacks {k!r}")

    objects = [object_from_cfg(stage_cfg["surface"], spawn_bbox, catalog, default_role="surface")]
    for entry in stage_cfg.get("backdrop", []):
        objects.append(object_from_cfg(entry, spawn_bbox, catalog, default_role="immutable"))
    for entry in task_cfg["objects"]:
        objects.append(object_from_cfg(entry, spawn_bbox, catalog))

    robot = build_robot_spec(stage_cfg, task_cfg, robot_settings, control)
    cameras = build_cameras(task_cfg, cameras_cfg, extrinsics, robot, robot_settings, multi_view, request.full_res)
    lights = [LightSpec(**light) for light in stage_cfg["lights"]]

    spec = EnvSpec(
        task=task_cfg["name"], task_type=task_cfg["task_type"], instruction=task_cfg["instruction"],
        robot=robot, objects=objects, cameras=cameras, lights=lights, spawn_bbox=spawn_bbox,
        stage=stage_cfg["name"],
    )
    if stage_cfg.get("room_scenery"):
        spec.extras["room_scenery"] = True
    if stage_cfg.get("panorama"):
        spec.extras["panorama"] = dict(stage_cfg["panorama"])
    if stage_cfg.get("robot_column") is False:
        spec.extras["robot_column"] = False
    top_shape = stage_cfg["surface"].get("top_shape", "box")
    if top_shape not in ("box", "disc"):
        raise ValueError(f"stage {stage_cfg['name']!r}: surface top_shape {top_shape!r} is not 'box' or 'disc'")
    if top_shape == "disc":
        spec.extras["surface_top"] = "disc"
    if stage_cfg["surface"].get("top_rectangle") is not None:
        spec.extras["surface_top"] = _turned_top(stage_cfg, objects[0], top_shape)
    main = spec.main_object()
    if main.articulation is not None:
        spec.init_joint_openness = float(main.articulation["init_openness"])
    # authored layout rules (layout_rules.LAYOUT_RULES): no draw
    legalize(spec, AUTHORED)
    return spec


def _turned_top(stage_cfg: dict, surface: ObjectSpec, top_shape: str) -> dict:
    """``extras["surface_top"]`` of a turned rectangular top, checked against the surface entry (yaw mod 180 deg)."""
    turned, name = stage_cfg["surface"]["top_rectangle"], stage_cfg["name"]
    if top_shape == "disc":
        raise ValueError(f"stage {name!r}: surface declares both top_shape: disc and top_rectangle")
    try:
        extent, yaw = [float(v) for v in turned["extent"]], float(turned["yaw_deg"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"stage {name!r}: surface top_rectangle needs extent: [x, y] and yaw_deg, got {turned!r}") from exc
    own = surface.extent
    if len(extent) != 2 or min(extent) <= 0 or own is None or extent[0] > own[0] + 1e-6 or extent[1] > own[1] + 1e-6:
        raise ValueError(f"stage {name!r}: surface top_rectangle extent {extent} is not a rectangle within the "
                         f"surface's own extent {own}")
    surface_yaw = math.degrees(float(quat_to_euler_xyz(surface.orientation)[2]))
    if abs((yaw - surface_yaw + 90.0) % 180.0 - 90.0) > TOP_YAW_TOL_DEG:
        raise ValueError(f"stage {name!r}: surface top_rectangle yaw {yaw} deg is not the surface's ({surface_yaw:.2f} deg)")
    return {"shape": "rectangle", "extent": extent, "yaw_deg": yaw}


def validate_env_spec(spec: EnvSpec) -> None:
    main = spec.main_object()
    if main.extent is None and main.kind != "usd":
        raise ValueError(f"{spec.task}: main object {main.name!r} has no extent (bounding_box / native_extent)")
    if spec.task_type in DRAWER_TASK_TYPES and main.articulation is None:
        raise ValueError(f"{spec.task}: drawer tasks need an articulated main object")
    if spec.task_type in PLACEMENT_TASK_TYPES and spec.target_object() is None:
        raise ValueError(f"{spec.task}: {spec.task_type} tasks need a target object")


def gate_perturbation(perturbation: str, task_type: str) -> None:
    if perturbation not in PERTURBATION_FNS:
        raise KeyError(f"unknown perturbation {perturbation!r} (known: {list(PERTURBATION_FNS)})")
    if task_type in UNSUPPORTED_BY_PERTURBATION.get(perturbation, ()):
        raise NotImplementedError(
            f"{perturbation} does not support task_type {task_type!r} -- deliberate refusal listed "
            f"in realm/config/shared.py UNSUPPORTED_BY_PERTURBATION (see the comment there for why).")


@dataclass(frozen=True)
class PlanRequest:
    """One ``build_plan`` call; ``seed`` is provenance only, ``robot_occupancy`` boxes are in the plan's frame."""

    task_cfg_path: Any
    perturbation: str
    num_envs: int
    rng: np.random.Generator
    run_ids: Optional[Sequence[int]] = None
    catalog: Any = None
    config_root: Any = None
    robot: str = "DROID"
    multi_view: bool = False
    control: Optional[str] = None
    seed: int = DEFAULT_SEED
    pose_workspace: Optional[dict] = None
    view_rig: Optional[dict] = None
    robot_occupancy: Optional[list] = None
    full_res: bool | str = False


def build_plan(task_cfg_path, perturbation=None, num_envs=None, rng=None, **options) -> ScenePlan:
    """One EnvSpec per env, each from its own ``task_uuid`` stream (one ``rng`` draw per env)."""
    request = (task_cfg_path if isinstance(task_cfg_path, PlanRequest)
               else PlanRequest(task_cfg_path, perturbation, num_envs, rng, **options))
    perturbation, num_envs = request.perturbation, request.num_envs
    if request.pose_workspace is not None and perturbation != "VB-POSE":
        raise ValueError("pose_workspace only applies to VB-POSE")
    if request.view_rig is not None and perturbation != "V-VIEW":
        raise ValueError("view_rig only applies to V-VIEW")
    config_root = Path(request.config_root or CONFIG_ROOT)
    task_cfg = load_task_config(request.task_cfg_path, config_root)
    gate_perturbation(perturbation, task_cfg["task_type"])
    stage_cfg = load_stage_config(task_cfg["stage"], config_root)
    robot_settings = planner_robot_settings(request.robot, config_root)
    cameras_cfg = load_cameras_config(config_root)
    extrinsics = load_camera_extrinsics(config_root)
    catalog = request.catalog
    if catalog is None:
        catalog = default_catalog()

    run_ids = request.run_ids
    if run_ids is None:
        run_ids = list(range(num_envs))
    run_ids = [int(r) for r in run_ids]
    if len(run_ids) != num_envs:
        raise ValueError(f"run_ids has {len(run_ids)} entries for num_envs={num_envs}")

    ctx = PlanContext(
        catalog=catalog, task_cfg=task_cfg, stage_cfg=stage_cfg, camera_extrinsics=extrinsics,
        cameras_cfg=cameras_cfg, config_root=config_root, multi_view=request.multi_view,
        robot_settings=robot_settings,
        task_progressions={k: list(v) for k, v in droid_ladders(load_task_progressions()).items()},
        pose_workspace=request.pose_workspace, view_rig=request.view_rig, full_res=request.full_res,
    )
    fn = PERTURBATION_FNS[perturbation]
    env_specs = []
    for i in range(num_envs):
        env_rng = task_stream(request.rng, task_cfg["task_uuid"])
        redrawn = []
        for attempt in range(PLACEMENT_TRIES):
            spec = build_env_spec(request, ctx)
            spec.extras["run_id"] = run_ids[i]
            try:
                fn(spec, env_rng, ctx)
                # final layout rules, no draw; rest poses run once, here, on the final layout
                legalize(spec, PERTURBED, request.robot_occupancy)
                break
            except PlacementError as exc:   # redraw, then the cell fails naming the object
                redrawn.append(str(exc).split(" among ")[0])
                if attempt == PLACEMENT_TRIES - 1:
                    raise PlacementError(f"{task_cfg['name']} {perturbation} env {i} (run_id {run_ids[i]}), "
                                         f"{PLACEMENT_TRIES} layouts drawn: {exc}") from exc
        if redrawn:
            spec.notes.append(f"{perturbation}: {len(redrawn)} layout(s) did not fit and were redrawn ({redrawn[0]})")
        validate_env_spec(spec)
        env_specs.append(spec)

    return ScenePlan(env_specs=env_specs, perturbation=perturbation, seed=int(request.seed),
                     version=realm_version(), task=task_cfg["name"], run_ids=run_ids)
