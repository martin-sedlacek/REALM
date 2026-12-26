"""The DROID scene builder's decisions on plain values (:mod:`realm.sim.scene_builder` applies them)."""
from __future__ import annotations

import importlib
import re

import numpy as np
from scipy.spatial.transform import Rotation

from realm.environments import view_setup
from realm.environments.spec import ObjectSpec
from realm.robots.definition import RobotDefinition, load_definition, load_robot_settings
from realm.sim.arrays import N
from realm.sim.frames import view_root_pose
from realm.sim.layout import SceneLayout, build_layout, merge_view_variants, multi_env_variants
from realm.sim.presets import SimPreset

DESK_SIZE_XY = (0.65, 1.0)
# Long axis behind the arm, mount near the short edge; the forward edge stays 0.10 m ahead (panda_link0: 0.07155 m).
DESK_OFFSET = (-0.4, 0.0, 0.0)
#: The desk's long axis is rotated about z relative to the robot base.
DESK_YAW_DEG = 90.0

#: A plan object counts as resting on another when its bottom is at least this far above the other's (m).
STACK_TOLERANCE_M = 1e-3


def resolve_definition(robot_spec) -> RobotDefinition:
    """A definition name (``droid``) or the ``--robot`` settings name the planner passed through (``DROID_ee_control``)."""
    try:
        return load_definition(robot_spec.definition)
    except FileNotFoundError:
        settings = load_robot_settings(robot_spec.definition)
        return load_definition(settings.definition)


def nearest_env_ids(positions, origins, expected_env_ids, label: str) -> list:
    """Env id of every instance: the nearest env origin in x/y (backends order instances their own way)."""
    pos, centres = np.asarray(positions)[:, :2], np.asarray(origins)[:, :2]
    d = np.linalg.norm(pos[:, None, :] - centres[None, :, :], axis=-1)
    env_ids = [int(i) for i in d.argmin(axis=1)]
    if sorted(env_ids) != sorted(int(e) for e in expected_env_ids):
        raise RuntimeError(f"asset {label}: instances resolve to envs {env_ids}, "
                           f"expected {list(expected_env_ids)}")
    return env_ids


def instance_env_map(asset, env_origins, expected_env_ids) -> list:
    ":func:`nearest_env_ids` of ``asset``'s instances."
    return nearest_env_ids(N(asset.data.root_pos_w), N(env_origins), expected_env_ids, asset.cfg.prim_path)

#: Runtime patch that gives a heterogeneous wave's worlds what each engine's views need (``world_strategy``).
WORLD_PATCHES = {"newton": ("realm.sim.newton_worlds", "newton_uniform_worlds"),
                 "physx": ("realm.sim.scene_plan", "physx_single_env_sources")}


def world_strategy(plan, family: str) -> tuple:
    """``(layout, (module, function) | None)``: the wave's layout for ``family`` and the runtime patch to install.
    PhysX mixed waves: an object the wave varies gets one prototype per env (``build_layout(split_varying=True)``);
    a layout that still replicates a variant over several envs is refused."""
    if family == "newton":
        layout = merge_view_variants(build_layout(plan))
        return layout, WORLD_PATCHES["newton"] if layout.slots else None
    layout = build_layout(plan, split_varying=True)
    if multi_env_variants(layout):
        raise ValueError(f"this mixed PhysX wave would replicate variant prototype(s) "
                         f"{multi_env_variants(layout)} over several envs, which loses the robot's contact in some "
                         f"envs on Isaac Lab 47.2")
    return layout, WORLD_PATCHES["physx"] if layout.heterogeneous else None


def partial_variant_copies(copies, env_ids) -> list:
    """Mixed-wave check on Isaac Lab's PhysX replication queue: the sources replicated to more than one env but not to every
    env (source env included), the structure that loses the robot's contact."""
    n = len(env_ids)
    bad = []
    for (src, _destination), world_ids in copies:
        targets = {int(env_ids[int(w)]) for w in world_ids if int(w) != -1}
        match = re.search(r"/env_(\d+)(?:/|$)", src)
        if match:
            targets.add(int(match.group(1)))
        if 1 < len(targets) < n:
            bad.append(src)
    return bad


def split_self_copies(copies, env_ids) -> tuple:
    """(copied, own) of Isaac Lab's ``_replicate_instances`` copies: ``own`` target only the env they are authored in."""
    copied, own = [], []
    for (src, destination), world_ids in copies:
        targets = [int(env_ids[int(w)]) for w in world_ids if int(w) != -1]
        if len(targets) == 1 and destination.format(targets[0]) == src:
            own.append(((src, destination), world_ids))
        else:
            copied.append(((src, destination), world_ids))
    return copied, own


def physx_replicate_module():
    "Isaac Lab's PhysX cloner module: isaaclab_physx's (3.0.0), else isaaclab_isaacsim's (Isaac Lab main, no alias)."
    for name in ("isaaclab_physx.cloner.replicate", "isaaclab_isaacsim.cloner.replicate"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("no Isaac Lab PhysX cloner (isaaclab_isaacsim / isaaclab_physx)")


def physx_single_env_sources():
    """Wrap Isaac Lab's PhysX ``_replicate_instances`` once per process: a source whose only target is its own env is
    parsed from USD, not replicated onto itself (which would make a twin body); a mixed wave is refused."""
    replicate = physx_replicate_module()
    original = replicate._replicate_instances
    if getattr(original, "_realm_single_env", False):
        return

    def replicate_instances(stage, copies, env_ids, has_usd_only_sources, exclude_self_replication):
        copies = list(copies)
        partial = partial_variant_copies(copies, env_ids)
        if partial:
            raise ValueError(f"mixed PhysX wave: Isaac Lab's PhysX replication copies {partial} to several but not all "
                             f"envs; refusing the wave (the robot's contact would be lost in some envs)")
        copied, own = split_self_copies(copies, env_ids)
        if not own:
            return original(stage, copies, env_ids, has_usd_only_sources, exclude_self_replication)
        print(f"[realm.sim.scene_plan] {len(own)} single-env source(s) parsed from USD, not replicated "
              f"onto themselves; {len(copied)} replicated", flush=True)
        # has_usd_only_sources: exclude exactly the replicated sources and destinations from the USD parse
        return original(stage, copied, env_ids, True, exclude_self_replication)

    replicate_instances._realm_single_env = True
    replicate._replicate_instances = replicate_instances


#: Newton selection errors (newton/_src/utils/selection.py) for structurally different worlds.
NEWTON_WORLD_ERRORS = ("Varying articulation counts per world", "Non-uniform strides between worlds",
                       "Articulations are not identical")


def newton_world_error(exc: ValueError, layout: SceneLayout, preset: SimPreset) -> Exception:
    """A clear refusal for a Newton wave whose worlds still differ structurally after slots and padding; else ``exc``."""
    if preset.physics_family != "newton" or not layout.heterogeneous or not any(
            m in str(exc) for m in NEWTON_WORLD_ERRORS):
        return exc
    return NotImplementedError(
        f"this wave gives its {layout.num_envs} envs different objects ({len(layout.combinations)} "
        f"compositions) and Newton needs structurally identical worlds ({exc}). Run it with "
        f"--num_envs 1 on Newton, or on PhysX (--sim_preset physx).")


def planned_aabb(spec: ObjectSpec):
    """(lo, hi) of an object's planned env-frame AABB (the planners' own: ``view_setup.planned_aabb``)."""
    return view_setup.planned_aabb(spec)


def spawn_lifts(objects, drop: float) -> dict:
    """{name: lift (m)} per movable object; one resting on another takes its support's lift so they fall together."""
    movable = [o for o in objects if not o.fixed_base and not o.is_articulated and o.extent is not None]
    boxes = {o.name: planned_aabb(o) for o in movable}
    lifts = {}
    for o in sorted(movable, key=lambda o: boxes[o.name][0][2]):          # bottom first
        lo, hi = boxes[o.name]
        under = [lifts[n] for n, (l2, h2) in boxes.items() if n in lifts and n != o.name
                 and lo[0] < h2[0] and l2[0] < hi[0] and lo[1] < h2[1] and l2[1] < hi[1]
                 and lo[2] >= l2[2] + STACK_TOLERANCE_M]
        lifts[o.name] = max(under, default=drop)
    return lifts


def target_root_poses(instances, origins) -> np.ndarray:
    """World root poses (n, 7) float32 of one entity's instances: planned view body raised by ``lift``, plus origin."""
    poses = np.zeros((len(instances), 7), np.float32)
    for inst, (env_id, spec, origin_offset, body_offset, lift) in enumerate(instances):
        pos, quat = view_root_pose(spec, origin_offset, body_offset)
        pos = (pos[0], pos[1], pos[2] + lift)
        poses[inst, :3] = origins[env_id] + np.asarray(pos, np.float32)
        poses[inst, 3:7] = np.asarray(quat, np.float32)
    return poses


def mounting_desk_spec(robot, base_height, entry, package, floor_z=0.0):
    """Deterministic scene furnishing; never enters task-object or perturbation sampling."""
    top = float(robot.position[2]) + float(robot.base_height or base_height)
    height = top - floor_z
    if height <= 0:
        raise ValueError(f"DROID mount {top} must be above its support floor {floor_z}")
    base = Rotation.from_quat(robot.orientation)
    centre = np.asarray(robot.position, float) + base.apply(DESK_OFFSET)
    centre[2] = floor_z + height / 2
    orientation = (base * Rotation.from_euler("z", DESK_YAW_DEG, degrees=True)).as_quat()
    return ObjectSpec(name="droid_mounting_desk", role="immutable", kind="simready", asset=package,
                      position=centre.tolist(), orientation=orientation.tolist(),
                      bounding_box=[*DESK_SIZE_XY, height], native_extent=list(entry.extent),
                      native_origin_offset=list(entry.origin_offset), fixed_base=True)
