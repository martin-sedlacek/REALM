"""ScenePlan -> Isaac Lab InteractiveScene (container only); replicate_physics stays True (interactive_scene_cfg.py:106)."""
from __future__ import annotations

import dataclasses
import importlib
import logging
from dataclasses import dataclass
from functools import partial

import isaaclab.sim as sim_utils
import numpy as np
import torch
import warp as wp
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.scene import interactive_scene as lab_scene
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from pxr import Usd, UsdPhysics

from realm.assets.catalog import Catalog, expand_path
from realm.assets.contact_material import default_material
from realm.config.shared import spawn_drop_m
from realm.environments.env_logic import wave_main_names
from realm.environments.spec import CameraSpec, ScenePlan
from realm.robots.definition import RobotDefinition
from realm.robots.robot_cfg import build_articulation_cfg, robot_link_path
from realm.sim import solvers
from realm.sim.arrays import N, T
from realm.sim.background_plan import HDRI_PREFIX, PANORAMA_PRIM_PATH, ROOM_PREFIX, STUDIO_LOOK, background_of
from realm.sim.camera_rules import ROBOT_LABEL
from realm.sim.cameras import camera_cfg, label_prims
from realm.sim.contacts import contact_sensor_cfgs
from realm.sim.layout import (
    SceneLayout,
    world_compositions,
    body_at_prim,
    build_layout,
    check_global_lights,
    scene_light_draw,
    dome_light,
    has_view,
    variant_body_at_prim,
)
from realm.sim.lights import DOME_LIGHT_PATH, apply_ambient_light, light_entities
from realm.sim import newton_setup
from realm.sim.newton_dense_limit import cell_label
from realm.sim import hidden_physics
from realm.sim.backgrounds import drop_room_prims, light_asset_cfg, studio_table_material
from realm.sim.backgrounds import entities as background_entities
from realm.sim.droid_support import support_cfg
from realm.sim.launcher import make_simulation_context
from realm.sim.object_rules import init_joint_q
from realm.sim.object_usd import usd_path_of
from realm.sim.object_usd import _body_count_factory, _usd_body_paths_factory, effective_origin_offset, inspect_usd
from realm.sim.objects import object_cfg, view_body_offset, with_visual_material
from realm.sim.presets import SimPreset, build_renderer_cfg
from realm.sim import newton_access
from realm.sim.scene_handles import ObjectHandle, SceneHandles
from realm.sim.scene_plan import (
    instance_env_map,
    newton_world_error,
    resolve_definition,
    spawn_lifts,
    target_root_poses,
    world_strategy,
)

logger = logging.getLogger("realm.sim")

GROUND_PATH = "/World/defaultGroundPlane"
ROBOT_KEY = "robot"
ROBOT_SUPPORT_KEY = "robot_support"



def slot_cfg(layout: SceneLayout, key: str, variants: list, preset: SimPreset, catalog):
    """One RigidObject entity holding a Newton slot's variants: a ``MultiAssetSpawnerCfg``, each env picking one."""
    # every variant's body at the slot prim, so env 0's view pattern matches each world (variant_body_at_prim)
    cfgs = [object_cfg(p.spec, "{ENV_REGEX_NS}/" + key, preset, catalog,
                       one_body=True if variant_body_at_prim(layout, p) else None)[0] for p in variants]
    if not all(type(c) is RigidObjectCfg for c in cfgs):
        raise NotImplementedError(f"slot {key}: every variant must be a movable rigid object")
    spawn = sim_utils.MultiAssetSpawnerCfg(
        assets_cfg=[c.spawn for c in cfgs], random_choice=False,
        # wrappers.py:86-98 copies a non-None value onto every variant; False would switch their contact reporting off.
        activate_contact_sensors=True)
    return cfgs[0].replace(spawn=spawn)


def realm_scene_class(layout: SceneLayout):
    """``InteractiveScene``, or for a Newton wave with slots a subclass planning each env's composition explicitly."""
    if not layout.slots:
        return InteractiveScene
    claimed, comps, _env_layout = world_compositions(layout)

    class RealmInteractiveScene(InteractiveScene):
        def _collect_asset_cfgs(self):
            combinations = self.cloner_cfg.clone_combinations
            self.cloner_cfg.clone_combinations = []
            try:
                cfgs, _worlds, _weights = super()._collect_asset_cfgs()
            finally:
                self.cloner_cfg.clone_combinations = combinations
            names = {id(cfg): name for name, cfg in vars(self.cfg).items() if cfg is not None}
            groups, offset = [], 0
            for cfg in cfgs:           # the prototype numbering of _collect_asset_cfgs
                count = lab_scene.cloner.num_spawn_variants(getattr(cfg, "spawn", None))
                per_env = lab_scene.cloner.path.match(cfg.prim_path, self._env_fmt) is not None
                spawned = isinstance(cfg, (lab_scene.AssetBaseCfg, lab_scene.CameraCfg)) and cfg.spawn is not None
                if per_env and spawned:
                    groups.append((names.get(id(cfg)), offset, count))
                offset += count
            worlds = tuple(tuple(start + comp.get(name, 0) for name, start, _count in groups
                                 if name not in claimed or name in comp) for comp in comps)
            return cfgs, worlds, np.ones(len(worlds))

    return RealmInteractiveScene


def _stage_entities(spec0, definition: RobotDefinition, preset: SimPreset) -> dict:
    """The ground plane, the stage dome (unless the backdrop brings its own) and the background's entities."""
    background = background_of(spec0)
    room_background = background.startswith((HDRI_PREFIX, ROOM_PREFIX))
    entities: dict = {}
    # Ground and dome light, shared (collision_group -1); the ground always collides but is drawn only for the studio look.
    entities["ground"] = AssetBaseCfg(prim_path=GROUND_PATH, spawn=sim_utils.GroundPlaneCfg(
        visible=not room_background, physics_material=sim_utils.RigidBodyMaterialCfg(**default_material())),
        collision_group=-1)
    dome = dome_light(spec0)
    if dome is not None:
        entities["dome_light"] = light_asset_cfg(dome, DOME_LIGHT_PATH)
    surface = next((o for o in spec0.objects if o.role == "surface"), None)
    panorama_centre = None if surface is None else (float(surface.position[0]), float(surface.position[1]),
                                                    float(spec0.robot.base_height or definition.base_height))
    panorama = spec0.extras.get("panorama") or {}
    proxy = None
    if panorama.get("proxy") and background == panorama.get("background"):
        # A twin stage's room proxy for its own panorama: per env, at the capture point (env frame).
        proxy, panorama_centre = expand_path(panorama["proxy"]), tuple(float(v) for v in panorama["centre"])
    box = spec0.spawn_bbox   # the work area: where the task's objects stand on the surface
    work_centre = ((box["x_min"] + box["x_max"]) / 2, (box["y_min"] + box["y_max"]) / 2, box["z"])
    backdrop = background_entities(background, newton=preset.physics_family == "newton", centre=panorama_centre,
                                   proxy=proxy, prim_path="{ENV_REGEX_NS}/RealmPanorama" if proxy else PANORAMA_PRIM_PATH,
                                   light=spec0.extras.get("light"), work_centre=work_centre)
    if "light" in backdrop:           # an HDRI / panorama dome replaces the stage dome and takes the plan's light draw
        entities.pop("dome_light", None)
    entities.update(backdrop)
    return entities


def _object_entities(spec0, layout: SceneLayout, preset: SimPreset, catalog) -> dict:
    """Every object prototype (fixed ones first: surfaces), the Newton slots and the per-env lights."""
    background = background_of(spec0)
    room_background = background.startswith((HDRI_PREFIX, ROOM_PREFIX))
    entities: dict = {}
    for proto in sorted(layout.objects, key=lambda p: (not p.spec.fixed_base, layout.objects.index(p))):
        if proto.key in layout.slot_of:
            continue
        # a per-env variant of a movable object is one body at its prim in both engines (layout.variant_body_at_prim)
        cfg, _has_view = object_cfg(proto.spec, "{ENV_REGEX_NS}/" + proto.key, preset, catalog,
                                    one_body=True if variant_body_at_prim(layout, proto) else None)
        if (proto.spec.role == "immutable" and room_background and hasattr(cfg.spawn, "visible")
                and not spec0.extras.get("room_scenery")):  # a twin stage's furniture belongs to the room
            cfg.spawn.visible = False  # the stage backdrop would hide the room / panorama behind the desk
        if background == STUDIO_LOOK and proto.spec.role == "surface":
            # Visual only: from_files.py:748 binds it on the asset root, stronger than descendants.
            cfg.spawn = with_visual_material(cfg.spawn, studio_table_material())
        entities[proto.key] = cfg
    for key, variants in layout.slots.items():
        entities[key] = slot_cfg(layout, key, variants, preset, catalog)
    for proto in layout.lights:
        entities[proto.key] = light_asset_cfg(proto.spec, "{ENV_REGEX_NS}/" + proto.key)
    return entities


def lit_entities(plan: ScenePlan, definition: RobotDefinition, preset: SimPreset) -> dict:
    """{key: light entity} a build of ``plan`` authors: the stage dome or backdrop light and the per-env lights
    (``realm.sim.lights.light_writes`` compares two plans' for a kept scene, ``DroidReader.relight``)."""
    lights = {proto.key: light_asset_cfg(proto.spec, "{ENV_REGEX_NS}/" + proto.key) for proto in build_layout(plan).lights}
    return light_entities({**_stage_entities(plan.env_specs[0], definition, preset), **lights})


def _camera_entities(plan: ScenePlan, preset: SimPreset, camera_setup, definition: RobotDefinition, link_path,
                     full_res: bool) -> tuple:
    """({entity key: CameraCfg}, camera names) of the cameras the run renders; ``full_res``: :func:`build_renderer_cfg`."""
    spec0 = plan.env_specs[0]
    entities: dict = {}
    camera_names = []
    if camera_setup.render:
        renderer = build_renderer_cfg(preset, full_res, scene_light_draw(plan))
        for cam in spec0.cameras:
            if cam.name == "external_1" and not camera_setup.multi_view:
                continue
            if cam.is_wrist and definition.wrist_camera is None:
                continue
            mount = link_path(cam.mount_link) if cam.is_wrist else None
            entities["camera_" + cam.name] = camera_cfg(
                cam, renderer, camera_setup.depth, camera_setup.segmentation, mount_path=mount)
            camera_names.append(cam.name)
    return entities, camera_names


def _clone_cfg(layout: SceneLayout):
    """The wave's ``CloneCfg``: Newton slots planned explicitly, a heterogeneous wave's env layout, or the default."""
    clone_cfg = CloneCfg()
    if layout.slots:
        # Newton: each env's composition is planned explicitly (realm_scene_class).
        clone_cfg = CloneCfg(clone_strategy=lambda weights, num_clones, _layout=np.asarray(
            world_compositions(layout)[2], dtype=np.int64): _layout[:num_clones].copy())
    elif layout.heterogeneous:
        env_layout = np.asarray(layout.env_layout, dtype=np.int64)
        clone_cfg = CloneCfg(
            clone_combinations=[InclusionSet(assets=list(keys)) for keys in layout.combinations],
            # cloner_cfg.py:46 clone_strategy -> world prototype per env; single-variant InclusionSets make it the env layout.
            clone_strategy=lambda weights, num_clones, _layout=env_layout: _layout[:num_clones].copy(),
        )
    return clone_cfg


#: The scene cfg's entity order, slot by slot (DROID's): Isaac Lab spawns, and the engines number bodies,
#: in this order.
SLOTS = ("stage", "robot", "support", "objects", "cameras", "sensors")


@dataclass(frozen=True)
class SceneParts:
    """One wave's entities, each slot an ordered ``{key: cfg}`` from an entity provider (:func:`build`)."""
    stage: dict      # ground (and a per-env collider), dome / studio lights, backdrop, rooms, walls
    robot: dict      # {"robot": ArticulationCfg}
    support: dict    # the robot's mounting desk; {} for a robot standing at its own table
    objects: dict    # fixed first (surface or table, scenery, conveyor), then movable, slots, foam balls, env lights
    cameras: dict
    sensors: dict    # contact sensors in the provider's order

    def entities(self) -> dict:
        return {key: cfg for slot in SLOTS for key, cfg in getattr(self, slot).items()}


def scene_cfg(parts: SceneParts, num_envs: int, env_spacing: float, clone_cfg):
    """An InteractiveSceneCfg subclass with one field per entity of ``parts``, in order; Isaac Lab 3.0.0's
    defaults for the three switches stated explicitly."""
    entities = parts.entities()
    namespace = {"__annotations__": {name: type(cfg) for name, cfg in entities.items()}, **entities}
    cls = configclass(type("RealmSceneCfg", (InteractiveSceneCfg,), namespace))
    return cls(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=True,
               filter_collisions=True, clone_cfg=clone_cfg, lazy_sensor_update=True)


def build(provider):
    """One wave's scene from an entity provider (:class:`DroidScene`), reset once; this function owns the order.

    A provider has ``engine`` (a preset), ``num_envs``, ``room_names``, ``pad_links``, ``cell``, ``ambient`` (callable
    or None), and ``simulation()``, ``parts()``, ``clone()`` -> (scene class, CloneCfg, env spacing),
    ``labels(scene)`` -> (labels, required prefix) or None, ``stage_edits(scene)``, ``newton_tuning()``,
    ``after_reset(sim, scene)`` -> handles and ``refusal(ValueError)`` -> the error to raise.
    """
    sim = provider.simulation()
    try:
        try:
            parts = provider.parts()
            scene_class, clone_cfg, env_spacing = provider.clone()
            scene = scene_class(scene_cfg(parts, provider.num_envs, env_spacing, clone_cfg))
            if provider.room_names:
                drop_room_prims(scene.stage, scene.env_prim_paths, provider.room_names)
            labels = provider.labels(scene)
            if labels is not None:
                label_prims(scene.stage, labels[0], required_prefix=labels[1])
            provider.stage_edits(scene)
            _reset_physics(sim, scene, provider)
            return provider.after_reset(sim, scene)
        except ValueError as exc:
            raise provider.refusal(exc) from exc
    except BaseException:
        # The context must not outlive a failed build: the next wave would refuse to start.
        SimulationContext.clear_instance()
        raise


def _reset_physics(sim, scene, provider) -> None:
    """The physics reset with the engine's hooks around it (``preset.reset_hooks``: Newton's model setup, None on
    PhysX) and the provider's ambient light, then one scene update."""
    hooks = provider.engine.reset_hooks
    if hooks is not None:
        hooks.before(provider.pad_links, provider.cell)
    sim.reset()                       # PHYSICS_READY: assets and sensors initialise
    if provider.ambient is not None:
        provider.ambient()
    if hooks is not None:
        hooks.after(provider.newton_tuning())
    scene.update(0.0)



def _robot_adjacent_pairs(stage, robot_prim_path: str) -> set:
    """{frozenset((link_a, link_b))} for every joint under the robot prototype (1.x adjacency)."""
    pairs = set()
    root = stage.GetPrimAtPath(robot_prim_path)
    if not root:
        return pairs
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            b0 = [t.name for t in joint.GetBody0Rel().GetTargets()]
            b1 = [t.name for t in joint.GetBody1Rel().GetTargets()]
            if b0 and b1:
                pairs.add(frozenset((b0[0], b1[0])))
    return pairs


def _robot_ids(robot, definition: RobotDefinition) -> tuple:
    """(arm joint, gripper joint, finger body, end-effector body, root body) ids, checked against ``definition``."""
    arm_ids, _ = robot.find_joints(list(definition.arm_joints), preserve_order=True)
    grip_ids, _ = robot.find_joints([definition.gripper_joint])
    finger_ids, _ = robot.find_bodies(list(definition.finger_links), preserve_order=True)
    ee_ids, _ = robot.find_bodies([definition.ee_link])
    root_ids, _ = robot.find_bodies([definition.base_link])
    if len(arm_ids) != definition.num_arm_joints or len(grip_ids) != 1 or len(finger_ids) != 2 \
            or len(ee_ids) != 1 or len(root_ids) != 1:
        raise RuntimeError(
            f"robot definition {definition.name} does not match the asset: joints={robot.joint_names} "
            f"bodies={robot.body_names}; fix finger_links / ee_link / base_link in {definition.source_path}")
    return arm_ids, grip_ids, finger_ids, ee_ids, root_ids


def _object_handles(scene, plan: ScenePlan, preset: SimPreset, layout: SceneLayout, catalog, env_origins,
                    instance_env_ids: dict) -> tuple:
    """({entity key: asset} of viewed entities, per env {object name: ObjectHandle}); fills ``instance_env_ids``."""
    body_count = _body_count_factory(catalog)
    objects = {}
    env_objects = [dict() for _ in range(plan.num_envs)]
    for proto in layout.objects:
        spec = proto.spec
        viewed = has_view(spec)
        key = layout.entity_key(proto.key)          # a Newton slot holds several prototypes
        asset = scene[key] if viewed else None
        if viewed:
            objects[key] = asset
            if key not in instance_env_ids:
                instance_env_ids[key] = instance_env_map(asset, env_origins, layout.prototype(key).env_ids)
            inst_of_env = {env: inst for inst, env in enumerate(instance_env_ids[key])}
        joint_id = None
        root_link_offset = None
        origin_offset = effective_origin_offset(spec, catalog)
        if spec.is_articulated:
            ids, _ = asset.find_joints([str(spec.articulation["joint"])])
            joint_id = int(ids[0])
            if spec.kind == "usd":
                root_link_offset = inspect_usd(usd_path_of(spec, catalog)).get("root_link")
        elif viewed and not spec.fixed_base and not body_at_prim(layout, proto, body_count):
            root_link_offset = view_body_offset(spec, catalog, preset)   # the view's body is off the prim
        for env_id in proto.env_ids:
            env_spec = plan.env_specs[env_id].object(proto.name)
            handle = ObjectHandle(name=proto.name, key=key, spec=env_spec, asset=asset,
                                  inst=inst_of_env[env_id] if viewed else -1,
                                  articulated=spec.is_articulated, joint_id=joint_id,
                                  origin_offset=origin_offset, root_link_offset=root_link_offset)
            if joint_id is not None:
                lim = asset.data.joint_pos_limits.torch[handle.inst, joint_id]
                handle.joint_limits = (float(lim[0]), float(lim[1]))
            env_objects[env_id][proto.name] = handle
    return objects, env_objects


def build_scene(plan: ScenePlan, preset: SimPreset, camera_setup, device: str = None,
                catalog=None, full_res: bool = False) -> SceneHandles:
    """Build the wave's scene, reset and with buffers ready; the caller applies the plan (:func:`apply_initial_state`)."""
    if device is not None and device != preset.device:
        preset = dataclasses.replace(preset, device=device)
    return build(DroidScene(plan, preset, camera_setup, Catalog.load() if catalog is None else catalog, full_res))


class DroidScene:
    """DROID's entity provider for :func:`build`: a ScenePlan's entities by its :class:`SceneLayout` (heterogeneous
    waves, Newton slots), the robot's mounting desk, the plan's cameras and lights, and :class:`SceneHandles`."""

    def __init__(self, plan: ScenePlan, preset: SimPreset, camera_setup, catalog, full_res: bool):
        self.plan, self.engine, self.camera_setup, self.catalog = plan, preset, camera_setup, catalog
        self.full_res, self.num_envs, self.newton_tuning = full_res, plan.num_envs, newton_setup.droid_tuning
        self.definition = resolve_definition(plan.env_specs[0].robot)
        check_global_lights(plan)         # one dome per scene: realm.environments.waves runs such a wave env by env
        self.layout, patch = world_strategy(plan, preset.physics_family)
        if patch is not None:
            module, name = patch
            getattr(importlib.import_module(module), name)()
        logger.info(f"[scene] {plan.num_envs} env(s), {len(self.layout.objects)} object prototype(s), "
                    f"{len(self.layout.combinations)} layout(s), spacing {self.layout.env_spacing} m")
        background = background_of(plan.env_specs[0])
        self.room_names = [background[len(ROOM_PREFIX):]] if background.startswith(ROOM_PREFIX) else []
        self.cell = cell_label(self.definition.name, plan.task, plan.perturbation, plan.seed, plan.run_ids)
        definition = self.definition
        # The gripper joints the robot config declares, for a solver the registry adds (realm.sim.solvers).
        solvers.set_gripper_joints(preset.physics, [definition.gripper_joint, *definition.gripper_passive_joints])
        self.pad_links, self.ambient = self.definition.finger_links, (
            partial(apply_ambient_light, scene_light_draw(plan), preset.renderer) if camera_setup.render else None)

    def simulation(self):
        return make_simulation_context(self.engine, num_envs=self.num_envs)

    def parts(self) -> SceneParts:
        """The wave's entities; also keeps the contact layout and the rendered camera names for the handles."""
        plan, preset, definition, layout, catalog = self.plan, self.engine, self.definition, self.layout, self.catalog
        spec0 = plan.env_specs[0]
        link_path = partial(robot_link_path, definition, preset.physics_family)
        stage = _stage_entities(spec0, definition, preset)
        robot = {ROBOT_KEY: build_articulation_cfg(definition, spec0.robot, preset)}
        # A mounting desk is scene furniture, twin stages included.
        support = {ROBOT_SUPPORT_KEY: support_cfg(spec0, definition, preset, catalog)}
        objects = _object_entities(spec0, layout, preset, catalog)
        cameras, self.camera_names = _camera_entities(plan, preset, self.camera_setup, definition, link_path,
                                                      self.full_res)
        target = spec0.target_object()
        self.contacts, sensors = contact_sensor_cfgs(
            layout, definition, wave_main_names(plan.env_specs), target.name if target is not None else None,
            _usd_body_paths_factory(catalog), _body_count_factory(catalog), link_path=link_path)
        return SceneParts(stage=stage, robot=robot, support=support, objects=objects, cameras=cameras,
                          sensors=sensors)

    def clone(self) -> tuple:
        return realm_scene_class(self.layout), _clone_cfg(self.layout), self.layout.env_spacing


    def labels(self, scene):
        """Segmentation labels of every object prototype and the robot, each in every env holding it."""
        if not self.camera_setup.segmentation:
            return None
        return {**{f"{scene.env_prim_paths[env_id]}/{self.layout.entity_key(proto.key)}": proto.name
                   for proto in self.layout.objects for env_id in proto.env_ids},
                **{f"{path}/Robot": ROBOT_LABEL for path in scene.env_prim_paths}}, scene.env_prim_paths[0]

    def stage_edits(self, scene) -> None:
        """The robot's adjacent link pairs and rigid-body paths (USD reads); its self-contact sensor's partners."""
        robot_proto_path = scene.env_prim_paths[0] + "/Robot"
        self.adjacent = _robot_adjacent_pairs(scene.stage, robot_proto_path)
        root = scene.stage.GetPrimAtPath(robot_proto_path)
        self.body_paths = [str(prim.GetPath()).removeprefix(robot_proto_path + "/")
                           for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        # Isaac Lab 3.0.0 contact_sensor_cfg.py:79, PhysX contact_sensor.py:395: single-body partners, not one robot
        # column. VERIFY-IN-CONTAINER: reported force columns follow these exact patterns.
        scene[self.contacts.robot_self_key].cfg.filter_prim_paths_expr = [
            scene.env_regex_ns + "/Robot/" + path for path in self.body_paths]

    def refusal(self, exc: ValueError) -> Exception:
        return newton_world_error(exc, self.layout, self.engine)

    def after_reset(self, sim, scene) -> SceneHandles:
        """The robot's ids, instance maps and per-object handles over the reset scene, and the B-HOBJ baseline."""
        plan, preset, definition, layout, contacts = self.plan, self.engine, self.definition, self.layout, self.contacts
        robot = scene[ROBOT_KEY]
        arm_ids, grip_ids, finger_ids, ee_ids, root_ids = _robot_ids(robot, definition)
        env_origins = scene.env_origins
        instance_env_ids = {ROBOT_KEY: instance_env_map(robot, env_origins, range(plan.num_envs))}
        objects, env_objects = _object_handles(scene, plan, preset, layout, self.catalog, env_origins,
                                               instance_env_ids)

        cameras = {name: scene["camera_" + name] for name in self.camera_names}
        camera_specs = {cam.name: cam for cam in plan.env_specs[0].cameras}
        sensors = {key: scene[key] for key in
                   ([*contacts.finger_keys, contacts.robot_main_key, contacts.robot_self_key]
                    + ([contacts.robot_target_key] if contacts.robot_target_key else []))}

        handles = SceneHandles(
            scene=scene, sim=sim, preset=preset, plan=plan, layout=layout, definition=definition,
            robot=robot, objects=objects, env_objects=env_objects, cameras=cameras,
            camera_specs=camera_specs, sensors=sensors, contacts=contacts, env_origins=env_origins,
            arm_joint_ids=[int(i) for i in arm_ids], gripper_joint_id=int(grip_ids[0]),
            finger_link_ids=[int(i) for i in finger_ids], ee_body_id=int(ee_ids[0]),
            root_body_id=int(root_ids[0]), robot_body_names=list(robot.body_names),
            adjacent_link_pairs=self.adjacent, self_filter_names=[p.rsplit("/", 1)[-1] for p in self.body_paths],
            decimation=preset.decimation, dt=sim.get_physics_dt(), device=sim.device, num_envs=plan.num_envs,
            instance_env_ids=instance_env_ids,
        )
        handles.physics_baseline = capture_physics_baseline(handles)
        if plan.env_specs[0].extras.get("link_mass_scale"):   # opt-in (DROID_sysid28): nothing is written without it
            apply_link_mass_scale(handles)
        if "cuda" in sim.device:
            torch.cuda.synchronize()
        return handles



def robot_root_poses(h: SceneHandles):
    """World root poses (N, 7) of the arm base from the plan (reference floor point + base_height)."""
    poses = torch.zeros((h.num_envs, 7), device=h.device)
    for env_id, spec in enumerate(h.plan.env_specs):
        r = spec.robot
        bh = r.base_height if r.base_height else h.definition.base_height
        poses[env_id, :3] = h.env_origins[env_id] + torch.tensor(
            [r.position[0], r.position[1], r.position[2] + bh], device=h.device)
        poses[env_id, 3:7] = torch.tensor(r.orientation, device=h.device)
    return poses


def robot_reset_joint_pos(h: SceneHandles):
    """Full joint-position matrix (N, J): arm at reset_joint_pos, gripper open, followers 0."""
    q = h.robot.data.default_joint_pos.torch.clone()
    for env_id, spec in enumerate(h.plan.env_specs):
        reset = spec.robot.reset_joint_pos or h.definition.reset_joint_pos
        q[env_id, h.arm_joint_ids] = torch.tensor(reset, dtype=q.dtype, device=h.device)
    q[:, h.gripper_joint_id] = h.definition.gripper_open
    return q


def hold_robot(h: SceneHandles, joint_pos):
    """Position targets = ``joint_pos`` for every joint (the warm-up / settle hold)."""
    h.robot.set_joint_position_target_index(target=joint_pos)


def write_object_poses(h: SceneHandles):
    """Root poses of every dynamic object from its env spec, lifted by :func:`spawn_lifts` to fall in the reset settle."""
    drop = spawn_drop_m(h.preset.physics_family)
    lifts = [spawn_lifts([hd.spec for hd in objs.values()], drop) for objs in h.env_objects]
    origins = N(h.env_origins)
    for key, asset in h.objects.items():
        proto = h.layout.prototype(key)
        if proto.spec.fixed_base:
            continue
        instances = []
        for env_id in h.instance_env_ids[key]:
            # by entity key: a Newton slot holds a differently named object per env
            handle = next(hd for hd in h.env_objects[env_id].values() if hd.key == key)
            instances.append((env_id, handle.spec, handle.origin_offset, handle.root_link_offset,
                              lifts[env_id].get(handle.name, 0.0)))   # dropped in the settle
        asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(target_root_poses(instances, origins),
                                                                     device=h.device))
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros((asset.num_instances, 6), device=h.device))


def zero_object_velocities(h: SceneHandles):
    """Zero the root velocity of every movable object (fixed-base articulations are welded: skipped)."""
    for key, asset in h.objects.items():
        if h.layout.prototype(key).spec.fixed_base:
            continue
        asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros((asset.num_instances, 6), device=h.device))


def write_object_joints(h: SceneHandles):
    """Articulated objects: task joint at ``init_pos`` (else from ``init_openness``), others at 0, zero velocity, held."""
    for _env_id, handles in enumerate(h.env_objects):
        for handle in handles.values():
            if not handle.articulated or not handle.has_view:
                continue
            q = init_joint_q(handle.spec.articulation, handle.joint_limits)
            asset = handle.asset
            full = asset.data.default_joint_pos.torch[handle.inst].clone()
            full[handle.joint_id] = q
            full = full.unsqueeze(0)
            asset.write_joint_position_to_sim_index(position=full, env_ids=[handle.inst])
            asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(full), env_ids=[handle.inst])
            asset.set_joint_position_target_index(target=full, env_ids=[handle.inst])


def apply_link_mass_scale(h: SceneHandles) -> None:
    """``extras["link_mass_scale"]`` ({link: factor}, ``RobotSettings.link_mass_scale``) on the built robot, once after
    the build: each named link's mass times its factor, its inertia by the same ratio, in every env (Isaac Lab 3.0.0
    base_articulation.py:1494/1593)."""
    scale_by_link = h.plan.env_specs[0].extras["link_mass_scale"]
    if any(spec.extras.get("link_mass_scale") != scale_by_link for spec in h.plan.env_specs):
        raise ValueError("link_mass_scale differs across the wave's envs; it is a robot setting")
    names = list(h.robot.body_names)
    unknown = sorted(set(scale_by_link) - set(names))
    if unknown:
        raise ValueError(f"link_mass_scale names links the robot does not have: {unknown}")
    mass, inertia = T(h.robot.data.body_mass).clone(), T(h.robot.data.body_inertia).clone()
    scale = torch.ones_like(mass)
    for link, factor in scale_by_link.items():
        scale[:, names.index(link)] = float(factor)
    ids = list(range(h.num_envs))
    h.robot.set_masses_index(masses=mass * scale, env_ids=ids)
    h.robot.set_inertias_index(inertias=inertia * scale[..., None], env_ids=ids)


def capture_physics_baseline(h: SceneHandles) -> dict:
    """{entity key: built mass / joint properties} of objects with ``ObjectSpec.physics``, read once after the build."""
    baseline = {}
    for handles in h.env_objects:
        for handle in handles.values():
            if handle.spec.physics and handle.has_view and handle.key not in baseline:
                baseline[handle.key] = hidden_physics.capture(handle.asset, handle.articulated)
    return baseline


def apply_physics_overrides(h: SceneHandles):
    """``ObjectSpec.physics`` (B-HOBJ) from the build baseline, so resets do not compound (:func:`hidden_physics.apply`)."""
    groups = {}
    for handles in h.env_objects:
        for handle in handles.values():
            if handle.spec.physics and handle.has_view:
                groups.setdefault(handle.key, []).append(handle)
    for key, members in groups.items():
        first = members[0]
        hidden_physics.apply(first.asset, h.physics_baseline[key], [m.inst for m in members], [m.spec.physics for m in members],
              joint_ids=[first.joint_id] if first.articulated else None)


def applied_physics(h: SceneHandles) -> dict:
    """{env: {object: {field: engine value}}} of every B-HOBJ field the plan sets, read back from the engine after
    :func:`apply_physics_overrides`, for the scene journal (``mass_kg``: the sum of body masses)."""
    out = {}
    for env_id, handles in enumerate(h.env_objects):
        for name, hd in handles.items():
            if not (hd.spec.physics and hd.has_view):
                continue
            data = hd.asset.data
            rec = {"mass_kg": float(N(data.body_mass)[hd.inst].sum())}
            if hd.articulated and hd.joint_id is not None:
                for attribute, factor, _, _ in hidden_physics.JOINT_FACTORS:
                    if factor in hd.spec.physics:
                        rec[attribute] = float(N(getattr(data, attribute))[hd.inst, hd.joint_id])
            out.setdefault(str(env_id), {})[name] = rec
    return out


def place_external_cameras(h: SceneHandles):
    """External camera world poses per env (camera.py:498 set_world_poses, convention opengl)."""
    for name, camera in h.cameras.items():
        if name == "wrist":
            continue
        positions = torch.zeros((h.num_envs, 3), device=h.device)
        orientations = torch.zeros((h.num_envs, 4), device=h.device)
        for env_id, spec in enumerate(h.plan.env_specs):
            cam: CameraSpec = spec.camera(name)
            positions[env_id] = h.env_origins[env_id] + torch.tensor(cam.position, dtype=torch.float32, device=h.device)
            orientations[env_id] = torch.tensor(cam.orientation, dtype=torch.float32, device=h.device)
        camera.set_world_poses(positions, orientations, convention="opengl")


def apply_initial_state(h: SceneHandles):
    """Everything the plan says about the initial state, written to the simulation once."""
    h.robot.write_root_pose_to_sim_index(root_pose=robot_root_poses(h))
    h.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros((h.num_envs, 6), device=h.device))
    q = robot_reset_joint_pos(h)
    h.robot.write_joint_position_to_sim_index(position=q)
    h.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
    hold_robot(h, q)
    write_object_poses(h)
    write_object_joints(h)
    apply_physics_overrides(h)
    if h.cameras:
        place_external_cameras(h)
    h.scene.write_data_to_sim()
    return q


#: Newton ``State`` arrays that hold the whole simulated configuration (Newton 1.6.1 state.py).
NEWTON_STATE_FIELDS = ("joint_q", "joint_qd", "body_q", "body_qd")


def authored_body_globs(h: SceneHandles) -> list:
    """Glob paths (every env) of dynamic rigid bodies authored in place that no runtime view resets (desk, back wall)."""
    env0 = h.scene.env_prim_paths[0]
    owned = [env0 + "/Robot"] + [f"{env0}/{key}" for key in h.objects]
    globs = []
    for prim in Usd.PrimRange(h.scene.stage.GetPrimAtPath(env0)):
        path = str(prim.GetPath())
        if any(path == o or path.startswith(o + "/") for o in owned) or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        body = UsdPhysics.RigidBodyAPI(prim)
        if body.GetRigidBodyEnabledAttr().Get() is False or body.GetKinematicEnabledAttr().Get():
            continue
        globs.append(path.replace(env0, env0.rsplit("_", 1)[0] + "_*", 1))
    return globs


def snapshot_built_state(h: SceneHandles):
    """The state the scene was built in, for ``restore_built_state`` on a rebind: Newton State, PhysX authored bodies."""
    if h.preset.physics_family == "newton":

        state = newton_access.state_0()
        return {name: wp.clone(getattr(state, name)) for name in NEWTON_STATE_FIELDS
                if getattr(state, name, None) is not None}
    globs = authored_body_globs(h)
    logger.debug(f"[scene] a rebind restores the authored bodies {globs}")
    if not globs:
        return None
    from isaaclab_physx.physics import PhysxManager

    # isaaclab_physx rigid_object.py:1009 (view), rigid_object_data.py:269/342 (warp tensors).
    view = PhysxManager.get_physics_sim_view().create_rigid_body_view(globs)
    return {"view": view, "poses": wp.clone(view.get_transforms()), "velocities": wp.clone(view.get_velocities()),
            "indices": wp.array(list(range(view.count)), dtype=wp.int32, device=h.device)}


def restore_built_state(h: SceneHandles, snapshot) -> None:
    """Put the bodies back as ``snapshot_built_state`` found them (Newton in place for CUDA graphs; PhysX rigid_object.py:373/567)."""
    if snapshot is None:
        return
    if h.preset.physics_family == "newton":
        from isaaclab_newton.physics import NewtonManager

        state = newton_access.state_0()
        for name, saved in snapshot.items():
            getattr(state, name).assign(saved)
        NewtonManager.invalidate_fk()
        return
    from isaaclab_physx.physics import PhysxManager

    view = snapshot["view"]
    view.set_transforms(snapshot["poses"], indices=snapshot["indices"])
    view.set_velocities(snapshot["velocities"], indices=snapshot["indices"])
    PhysxManager.invalidate_transforms()


def close_scene(sim):
    """Tear a wave down: ``sim.stop()`` unless a GUI runs, then ``SimulationContext.clear_instance``."""
    try:
        if not sim.has_gui:
            sim.stop()
    finally:
        SimulationContext.clear_instance()
