"""A shared-engine wave's scene: pre-simulator decisions (``WaveSetup``), the build, and ``SceneHandles``."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Optional

import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.cloner import CloneCfg
from isaaclab.scene import InteractiveScene
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from realm.config.knobs import BimanualKnobs
from realm.config.shared import DEFAULT_SEED
from realm.environments.shared_planner import build_plan
from realm.environments.shared_scoring import SUCCESS_SENSOR_KEY, success_sensors
from realm.environments.task_specs import for_embodiment, load_spec
from realm.environments.shared_plan import SharedPlan
from realm.environments.twin_transfer import shared_view
from realm.geometry import matrix_to_quat_wxyz, quat_mul_wxyz, quat_to_matrix_wxyz
from realm.performance import Timings
from realm.realm_logging import bimanual_plan_line, write_plan_line
from realm.robots.registry import shared_profiles
from realm.environments.spec import CameraSpec
from realm.robots.joints import ActionDelay, JointLayout
from realm.sim import newton_setup, solvers
from realm.sim.newton_dense_limit import cell_label
from realm.sim.arrays import N, lab_q
from realm.sim.background_plan import SHARED_WALLS
from realm.assets.catalog import expand_path
from realm.sim.backgrounds import (WORK_LIGHT_KEY, abc_sim_lights, entities, hdri_entities, room_entity, room_walls,
                                   studio_lights, work_light_entity)
from realm.sim.lights import light_entities
from realm.sim import assets as asset_lib
from realm.sim.scene_constants import (ABC_SIM_ARM_RGB, ABC_SIM_LOOK, LOOK_ARM_RGB, STUDIO_FLOOR, STUDIO_TABLE, TABLE_SIZE,
                                       table_rgb)
from realm.assets.contact_material import default_material, shared_material
from realm.assets.mass_rule import shared_object_hint
from realm.assets.mass_rule import ball_decision
from realm.sim.shared_backend import current_stage, physics_cfg, refuse_unsupported, renderer_cfg, robot_cfg
from realm.sim.link_contacts import CollisionMonitor, ContactForces, PartnerOrder
from realm.sim.contact_topology import arm_topology, partner_order, self_mask
from realm.sim.step_rules import (ground_per_env, hand_pad_links, key_light_quat_wxyz, segmentation_labels,
                                  simulation_device, table_heights, wave_light)
from realm.sim.object_poses import ObjectPoses, torso_to_env
from realm.sim.launcher import active_backend, active_settings
from realm.sim.shared_physics import PhysicsEdits, fluid_vessel, foam_ball_count, make_fluid, uses_liquid
from realm.sim.rooms import light_scale, room_spacing, rooms_for_plan, wave_background
from realm.sim.scene_object import SceneObject
from realm.sim.solids import (BALL_CONTACT_OFFSET, BALL_RADIUS, BALL_RGB, PARKED_DZ,
                               PARKED_Z)
from realm.sim.shared_twins import configure_scenery, object_cfg
from realm.sim.camera_rules import mask_labels
from realm.sim.camera_stream import Stream
from realm.sim.cameras import camera_cfg, data_types
from realm.sim.launcher import make_simulation_context
from realm.sim.scene_builder import SceneParts, build
from realm.sim.scene_handles import SceneHandles
from realm.sim.colliders import PRECISE_ROLES
from realm.sim.spawn_normalize import finish_spawn

#: Height (m) above the table top of a room panorama's centre: the DROID capture height.
PANORAMA_CENTRE_ABOVE_TABLE = 0.1
TABLE_PATH = "{ENV_REGEX_NS}/BimanTable"
GROUND_THICKNESS = 0.02
#: The ground box reaches this far (m) past the env grid.
GROUND_MARGIN = 50.0
#: Table friction, one coefficient under the one ``max`` combine rule (``realm.assets.contact_material.
#: contact_material``; written out: delivery_compare reads it with ``ast``). The declared dynamic values: MuJoCo
#: steps one coefficient and Newton's import reads the dynamic one (it stepped these before the rule).
TABLE_MATERIAL_PAD_COMBINE = dict(static_friction=0.7, dynamic_friction=0.7, restitution=0.0,
                                  friction_combine_mode="max", restitution_combine_mode="max")
TABLE_MATERIAL = dict(static_friction=0.6, dynamic_friction=0.6, restitution=0.0,
                      friction_combine_mode="max", restitution_combine_mode="max")


def table_material(knobs) -> dict:
    "The support material of every shared scene: the table's, or a twin's surface in its place."
    return TABLE_MATERIAL_PAD_COMBINE if knobs.pad_combine > 0 else TABLE_MATERIAL


CONVEYOR_MATERIAL = dict(static_friction=0.9, dynamic_friction=0.9, restitution=0.0,
                         friction_combine_mode="max", restitution_combine_mode="max")
CONVEYOR_LOOK = dict(diffuse_color=(0.05, 0.05, 0.055), roughness=0.8)
#: BIMAN_LOOK=real: the G1 arm and torso shaders' metallic and roughness inputs (LOOK_ARM_RGB the colour).
LOOK_ARM_METALLIC, LOOK_ARM_ROUGHNESS = 0.6, 0.35
CAMERA_KEYS = ("head_left", "head_right", "left_wrist", "right_wrist", "scene")


@dataclass(frozen=True)
class WaveSetup:
    """One wave's decisions before the simulator starts."""
    robot: Any
    knobs: Any
    timings: Any
    plan: dict
    spec: dict
    backend: Any
    settings: Any
    shared_plan: SharedPlan
    num_envs: int
    control_hz: int
    physics_hz: int
    decimation: int
    T_base_torso: np.ndarray
    T_torso_base: np.ndarray
    q_base_torso: Any
    table_z_in_torso: float
    table_top_z: float
    floor_z: float
    vessel: Optional[dict]
    device: str
    render: str
    head_stereo: bool
    cameras: bool
    sensor_types: tuple
    segmentation: bool
    scene_queries: bool
    background: str
    env_spacing: float
    start_override: Optional[list]
    environ: Any
    cell: str = ""      # robot, task, kind, seed and rollouts, as an error names the cell


@dataclass(frozen=True)
class WaveRequest:
    "``shared_env``'s arguments: the task and robot, and how the wave is planned, simulated, rendered, journalled, timed."
    spec: Any
    robot: str = "G1D"
    num_envs: int = 1
    env_spacing: float = 8.0
    seed: int = DEFAULT_SEED
    background: str = "studio"
    cameras: bool = True
    device: str = "cuda:0"
    scene_queries: bool = False
    perturbation: str = "Default"
    perturb_seed: Optional[int] = None
    render: str = "fast"
    head_stereo: Optional[bool] = None
    plan: Optional[dict] = None
    rng: Any = None
    run_ids: Any = None
    plan_path: Any = None
    record_plan: bool = True
    depth: bool = False
    segmentation: bool = False
    perf: Any = ()
    backend: Any = None
    settings: Any = None
    full_res: bool = False
    timings: Any = None


def wave_setup(request: WaveRequest, environ) -> WaveSetup:
    """A wave's decisions before the simulator starts, from ``shared_env``'s arguments and the process ``environ``."""
    spec, robot, num_envs, env_spacing, seed = (request.spec, request.robot, request.num_envs, request.env_spacing,
                                                request.seed)
    background, cameras, device, scene_queries = request.background, request.cameras, request.device, request.scene_queries
    perturbation, perturb_seed, render, head_stereo = (request.perturbation, request.perturb_seed, request.render,
                                                       request.head_stereo)
    plan, rng, run_ids, plan_path, record_plan = (request.plan, request.rng, request.run_ids, request.plan_path,
                                                  request.record_plan)
    depth, segmentation, perf, backend, settings, full_res = (request.depth, request.segmentation, request.perf,
                                                               request.backend, request.settings, request.full_res)
    robot = shared_profiles()[robot](knobs=BimanualKnobs.from_env())
    robot.full_res = full_res
    timings = Timings.from_perf(perf) if request.timings is None else request.timings
    knobs = robot.knobs
    control_hz = robot.control_hz
    physics_hz = robot.gripper_physics_hz(robot.physics_hz, active_backend().family)
    if plan is None:
        plan_seed = seed if perturb_seed is None else perturb_seed
        if rng is None:
            rng = np.random.default_rng(plan_seed)
        plan = build_plan(spec, robot, rng, range(num_envs) if run_ids is None else run_ids, perturbation,
                          background, seed=plan_seed)
    source = plan if "env_specs" in plan else None   # a twin's ScenePlan: journalled; its wave dict is what runs
    plan = shared_view(plan, robot)
    if "configuration" in plan:
        knobs = robot.knobs = BimanualKnobs(**plan["configuration"])
    if "robot_provenance" in plan and plan["robot_provenance"] != robot.provenance:
        raise ValueError("robot controller parameters differ from the recorded plan")
    shared_plan = SharedPlan.from_dict(plan)
    start_override = plan.get("robot_start")
    spec = for_embodiment(load_spec(plan["task"]), robot)
    if shared_plan.twin:
        background = shared_plan.background
    launched = active_backend()
    backend = backend or launched
    settings = settings or active_settings()
    if backend.family != launched.family:
        raise ValueError(f"this process was launched for {launched.physics}, not {backend.physics}")
    refuse_unsupported(backend, liquid=backend.family != "physx" and uses_liquid(spec, knobs))
    if record_plan:  # standalone scenes (tooling); evaluate() journals per cell itself
        journal = plan_path or Path(environ.get("REALM_LOG_DIR", "logs")) / "plans/bimanual.jsonl"
        simulation = dict(
            physics=backend.physics,
            **({"renderer": backend.renderer} if backend.journal() else {}),
            physics_hz=physics_hz, control_hz=control_hz, render=render, cameras=cameras,
            head_stereo=head_stereo, device=device, depth=depth, segmentation=segmentation, perf=sorted(perf))
        for i in range(len(shared_plan.episodes)):
            write_plan_line(str(journal), bimanual_plan_line(plan, i, seed, simulation, source=source))
    T = robot.torso_in_base()
    table_z_in_torso, table_top_z, floor_z = table_heights(
        T, knobs.table_z, spec.get("scene") or {}, robot.table_z_in_torso(), robot.floor_z)
    vessel = fluid_vessel(spec, knobs)
    return WaveSetup(
        robot=robot, knobs=knobs, timings=timings, plan=plan, spec=spec, backend=backend, settings=settings,
        shared_plan=shared_plan, num_envs=num_envs, control_hz=control_hz, physics_hz=physics_hz,
        decimation=physics_hz // control_hz, T_base_torso=T, T_torso_base=np.linalg.inv(T),
        q_base_torso=matrix_to_quat_wxyz(T[:3, :3]), table_z_in_torso=table_z_in_torso, table_top_z=table_top_z,
        floor_z=floor_z, vessel=vessel, device=simulation_device(device, backend.family, vessel), render=render,
        head_stereo=knobs.head_stereo if head_stereo is None else bool(head_stereo), cameras=cameras,
        sensor_types=data_types(depth, segmentation), segmentation=segmentation, scene_queries=scene_queries,
        background=background, env_spacing=env_spacing,
        start_override=start_override, environ=environ,
        cell=cell_label(robot.key, f"{spec.get('suite', '')}/{spec['name']}", shared_plan.perturbation,
                        seed if perturb_seed is None else perturb_seed, shared_plan.run_ids))


def lit_entities(wave: WaveSetup, light) -> dict:
    "{key: light entity} a build of ``wave`` authors under the light draw ``light`` (``realm.sim.lights.light_writes``)."
    return SharedScene(wave).lit_entities(light)


def build_scene(wave: WaveSetup) -> SceneHandles:
    "Start the simulation for ``wave``, build its scene and reset the physics once (the one builder, ``build``)."
    return build(SharedScene(wave))


def object_spawn_cfg(backend, spawn, precise: bool = False, grasped: bool = False, hints=(),
                     material: dict | None = None):
    """An object's spawn config for the backend: :func:`realm.sim.spawn_normalize.finish_spawn`, as DROID's;
    ``material``: its class's physics material (``realm.assets.contact_material.shared_material``)."""
    # SimReady variant sets sit below the wrapper root, out of reach of UsdFileCfg.variants: Newton selects them here.
    if not hasattr(spawn, "usd_path"):
        return spawn
    newton = backend.family == "newton"
    return spawn.replace(func=finish_spawn(spawn.func, engine=backend.family, precise=precise, grasped=grasped,
                                           hints=hints, material=material,
                                           variants="newton" if newton else None, lock_zero_range=True,
                                           limit_solref=newton, log_prefix=backend.family))


class SharedScene:
    """The shared engine's entity provider for :func:`realm.sim.scene_builder.build`, from a :class:`WaveSetup`:
    registry / twin objects in the torso frame, the robot's own table, cameras and per-link contact sensors."""

    def __init__(self, wave: WaveSetup):
        self.wave = wave
        self.robot, self.knobs, self.spec, self.plan = wave.robot, wave.knobs, wave.spec, wave.plan
        self.backend, self.settings, self.num_envs = wave.backend, wave.settings, wave.num_envs
        self.kind, self.light = wave.shared_plan.perturbation, wave_light(wave.plan)
        self.control_hz, self.physics_hz, self.decimation = wave.control_hz, wave.physics_hz, wave.decimation
        self.T_base_torso, self.T_torso_base, self.q_base_torso = wave.T_base_torso, wave.T_torso_base, wave.q_base_torso
        self.table_z_in_torso, self.table_top_z, self.floor_z = wave.table_z_in_torso, wave.table_top_z, wave.floor_z
        self.vessel, self.device, self.render, self.head_stereo = wave.vessel, wave.device, wave.render, wave.head_stereo
        self.sensor_types, self.engine, self.ambient = wave.sensor_types, wave.backend, None
        self.newton_tuning = partial(newton_setup.shared_tuning, self.robot.knobs, self.robot.gripper, wave.environ)
        self.background = wave_background(self.kind, wave.background)
        self.room_names = rooms_for_plan(self.plan, self.background)
        if len(self.room_names) > 1:
            raise NotImplementedError(f"this wave shows rooms {self.room_names}; every room lights every env, "
                                      "so a wave shows one (V-BG runs one env per wave)")
        self.env_spacing = room_spacing(wave.env_spacing, self.kind, self.room_names)
        self.pad_links = hand_pad_links(self.robot.hand_links)   # the two fingers of each hand (tracked_hand_ids)
        # The gripper joints the robot config declares, for a solver the registry adds (realm.sim.solvers).
        solvers.set_gripper_joints(self.backend.physics,
                                   [j for side in self.robot.sides for j in self.robot.finger_joints[side]])
        self.cell = wave.cell

    def simulation(self):
        # Isaac Lab 3.0.0: sim/simulation_context.py:104. VERIFY-IN-CONTAINER.
        self.sim = make_simulation_context(
            None,
            sim_cfg=sim_utils.SimulationCfg(
                dt=1.0 / self.physics_hz,
                render_interval=self.decimation,
                device=self.device,
                enable_scene_query_support=self.wave.scene_queries,
                physics=physics_cfg(self.backend, self.knobs, self.num_envs,
                                    newton_substeps=self.robot.newton_substeps, settings=self.settings,
                                    physics_hz=self.physics_hz),
            ),
        )
        self.sim._app_control_on_stop_handle = None
        return self.sim

    def clone(self) -> tuple:
        "Every env a copy of env 0 (Isaac Lab's default clone)."
        return InteractiveScene, CloneCfg(), self.env_spacing

    def labels(self, scene):
        "Segmentation labels of the task objects, the robot and the foam balls in every env (segmentation on)."
        if not self.wave.segmentation:
            return None
        return segmentation_labels(self.num_envs, {name: obj.key for name, obj in self.objects.items()},
                                   foam_ball_count(self.spec)), None

    def stage_edits(self, scene) -> None:
        "Readers over the cloned scene, then the look, pad friction, belt, PhysX articulation and fluid edits."
        wave, num_envs = self.wave, self.num_envs
        self.scene = scene
        self.origins = N(self.scene.env_origins).astype(float)
        self.poses = ObjectPoses(self.scene, self.objects, self)
        self.physics = PhysicsEdits(self.scene, self.objects, self.poses, wave)
        # Isaac Lab 3.0.0: scene/interactive_scene.py:699/720. VERIFY-IN-CONTAINER: cached handles.
        self._camera_sensors = {key: self.scene[f"cam_{key}"] for key in CAMERA_KEYS
                                if f"cam_{key}" in self.scene.keys()}
        self.streams = {key: Stream(control_hz=self.control_hz, phases=np.zeros(self.num_envs), **timing)
                        for key, timing in self.robot.camera_streams.items() if key in self._camera_sensors}
        pill_count = foam_ball_count(self.spec)
        self.mask_labels = mask_labels([*self.objects, *(["pills"] if pill_count else [])])
        self._apply_look()
        self.physics.tune_pads()
        self.physics.belt_speed()
        stage = current_stage()
        # Newton keeps only env_0 in USD and replicates it into every world at sim.reset().
        robot_paths = [path for path in (f"/World/envs/env_{i}/Robot" for i in range(num_envs))
                       if stage.GetPrimAtPath(path).IsValid()]
        if self.backend.family == "physx":  # Newton: authored at spawn (backend.robot_cfg)
            self.robot.configure_articulation(stage, robot_paths)
        self.fluid = make_fluid(self.spec, self.poses, self.vessel)

    def refusal(self, exc: ValueError) -> Exception:
        return exc

    def after_reset(self, sim, scene) -> SceneHandles:
        "The minimum link mass, the B-HOBJ baseline, then the handles."
        self.physics.min_link_mass()
        self.physics.capture()
        return self._handles()

    def _handles(self) -> SceneHandles:
        "The robot's articulation, joint layout and contact readers over the built scene."
        num_envs = self.num_envs
        art = self.scene["robot"]
        joint_names = list(art.joint_names)
        arm_ids = [joint_names.index(j) for side in self.robot.sides for j in self.robot.arm_joints[side]]
        finger_ids = [joint_names.index(j) for side in self.robot.sides for j in self.robot.finger_joints[side]]
        joint_layout = JointLayout(self.robot, joint_names)
        tracked_hand_ids = [art.body_names.index(link) for link in hand_pad_links(self.hand_links)]
        delay = ActionDelay(self.robot.command_delay_frames, np.tile(self.robot.start_canonical(), (num_envs, 1)))
        contact_order = self._newton_contact_order() if self.backend.family == "newton" else {}
        contact_forces = ContactForces(self.scene, contact_order)
        keys, mask, robot_columns, _ = self._collision_layout
        collisions = CollisionMonitor(self.scene, keys, mask, robot_columns, forces=contact_forces,
                                      environment_columns=self._collision_env_columns)
        return SceneHandles(
            scene=self.scene, sim=self.sim, robot=art, cameras=self._camera_sensors, env_origins=self.scene.env_origins,
            arm_joint_ids=arm_ids, decimation=self.decimation, dt=1.0 / self.physics_hz, device=self.device,
            num_envs=num_envs, wave=self.wave, origins=self.origins, room_names=self.room_names,
            env_spacing=self.env_spacing, background=self.background, streams=self.streams,
            mask_labels=self.mask_labels, task_objects=self.objects, placeholders=self.placeholders,
            contact_objects=self.contact_objects, contact_cols=self.contact_cols, hand_links=self.hand_links,
            main_contact_n_target=self.main_contact_n_target, poses=self.poses, physics=self.physics,
            fluid=self.fluid, joint_names=joint_names, finger_joint_ids=finger_ids, joint_layout=joint_layout,
            tracked_hand_ids=tracked_hand_ids, delay=delay, contact_order=contact_order,
            contact_forces=contact_forces, collisions=collisions)

    def _newton_contact_order(self):
        "{sensor key: partner column per configured filter} (contacts.partner_order); logs unmatched filters."
        orders = {}
        for key, filters in self._contact_filters.items():
            order = partner_order(self.scene[key], filters)
            missing = [f for f, k in zip(filters, order) if k < 0]
            if missing:
                print(f"newton contacts: {key} has no body column for {missing} (static colliders read 0 N)",
                      flush=True)
            orders[key] = PartnerOrder(order, self.device)
        return orders

    def _table_centre_xy(self):
        "The table's centre (env frame x, y): its front edge the robot's ``table_front_in_torso`` ahead of the torso."
        T = self.T_base_torso
        return float(T[0, 3]) + self.robot.table_front_in_torso + TABLE_SIZE[0] / 2, float(T[1, 3])

    def parts(self) -> SceneParts:
        """The wave's entities: ground and backdrop, the robot, the table (or twin scenery), conveyor, objects and
        foam balls, cameras, contact sensors; also the object, contact and collision layouts the handles read."""
        # Isaac Lab 3.0.0: assets/rigid_object/rigid_object_cfg.py:16; contact_sensor_cfg.py:19.
        # VERIFY-IN-CONTAINER: cloned object paths and contact filter column order.
        background, cameras = self.background, self.wave.cameras
        stage, objects, camera_cfgs, sensors = {}, {}, {}, {}
        side = int(np.ceil(np.sqrt(self.num_envs))) * self.env_spacing + GROUND_MARGIN  # covers the whole env grid
        # Newton collides the floor per env (one grid-sized box made outer worlds NaN); the shared box stays visual.
        per_env = ground_per_env(self.backend.family, self.settings.shared_ground)
        self._ground_path = "{ENV_REGEX_NS}/BimanGround" if per_env else "/World/ground"
        # a room or panorama brings its own floor; abc_sim's cameras see no floor, only its black backdrop
        visible = not (self.room_names or background.startswith("hdri:") or self.knobs.look == ABC_SIM_LOOK)
        floor = AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, self.floor_z - GROUND_THICKNESS / 2))
        stage["ground"] = AssetBaseCfg(
            prim_path="/World/ground",
            spawn=sim_utils.CuboidCfg(
                size=(side, side, GROUND_THICKNESS),
                collision_props=None if per_env else sim_utils.CollisionPropertiesCfg(),
                physics_material=None if per_env else sim_utils.RigidBodyMaterialCfg(**default_material()),
                visible=visible,
                visual_material=sim_utils.PreviewSurfaceCfg(**STUDIO_FLOOR),
            ),
            init_state=floor,
        )
        if per_env:
            stage["ground_collider"] = AssetBaseCfg(
                prim_path=self._ground_path,
                spawn=sim_utils.CuboidCfg(size=(self.env_spacing, self.env_spacing, GROUND_THICKNESS),
                                          collision_props=sim_utils.CollisionPropertiesCfg(), visible=False,
                                          physics_material=sim_utils.RigidBodyMaterialCfg(**default_material())),
                init_state=floor,
            )
        twin = (self.spec.get("scene") or {}).get("droid_twin")
        if not twin:
            self.backdrop(stage, background, self.light)
        table_colour = table_rgb(self.spec.get("scene"), self.knobs.look)
        objects["table"] = AssetBaseCfg(
            prim_path=TABLE_PATH,
            spawn=sim_utils.CuboidCfg(
                size=TABLE_SIZE,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(**table_material(self.knobs)),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=table_colour,
                                                            roughness=STUDIO_TABLE["roughness"]),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(*self._table_centre_xy(), self.table_top_z - TABLE_SIZE[2] / 2)),
        )
        scenery_paths = []
        if twin:
            scenery_paths = configure_scenery(self, stage, objects, background, table_material(self.knobs))
        conv = (self.spec.get("scene") or {}).get("conveyor")
        if conv:  # a belt on the table (torso frame): a static box; PhysicsEdits.belt_drive moves what rests on it
            cx, cy = (float(v) for v in conv["centre_xy_torso"])
            L, W, H = (float(v) for v in conv["size"])  # along the belt (y), across (x), height
            p = torso_to_env(self.T_base_torso, [cx, cy, self.table_z_in_torso + H / 2])
            objects["conveyor"] = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Conveyor",
                spawn=sim_utils.CuboidCfg(
                    size=(W, L, H),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(**CONVEYOR_MATERIAL),
                    visual_material=sim_utils.PreviewSurfaceCfg(**CONVEYOR_LOOK),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(float(v) for v in p)),
            )
        robot = {"robot": robot_cfg(self.backend, self.robot, self.robot.articulation_cfg())}
        if cameras:
            for k, c in self.robot.camera_cfgs(
                renderer_cfg=renderer_cfg(self.backend, self.render, self.knobs, self.robot.full_res, self.light),
                head_stereo=self.head_stereo,
                data_types=self.sensor_types,
            ).items():
                camera_cfgs[f"cam_{k}"] = c
            if twin:
                review = CameraSpec(**twin["review_camera"])
                camera_cfgs["cam_scene"] = camera_cfg(review, renderer_cfg(self.backend, self.render, self.knobs,
                                                                self.robot.full_res, self.light)).replace(
                    prim_path="{ENV_REGEX_NS}/TwinReviewCamera")
                self.robot.camera_crops["scene"] = (0, 0, review.height, review.width)

        self.objects = {}  # name -> SceneObject
        self.placeholders = []
        for o in self.spec["objects"] + self.plan["pool"]:
            key = f"obj_{o['name']}"
            if o["asset"]["source"] == "droid_twin":
                entity, info = object_cfg(o["asset"]["object"], key, self.backend)
                if info is None:
                    raise ValueError(f"{o['name']}: task objects require a physical runtime view")
                objects[key] = entity
                self.objects[o["name"]] = SceneObject.from_info(o["name"], o, key, bool(o.get("fixed_base")), info)
                continue
            spawn, info = asset_lib.spawn_cfg(o, self.knobs)
            spawn = object_spawn_cfg(self.backend, spawn, precise=o.get("role") in PRECISE_ROLES,
                                     grasped=o.get("role") == "main", hints=shared_object_hint(o),
                                     material=shared_material(o))
            if info.get("placeholder"):
                self.placeholders.append(o["name"])
            pos = torso_to_env(self.T_base_torso, [o["xy_torso"][0], o["xy_torso"][1],
                                     self.table_z_in_torso + o["centre_z_above_table"]])
            qx, qy, qz, qw = o["orientation_torso_xyzw"]
            rot = quat_mul_wxyz(self.q_base_torso, (qw, qx, qy, qz))
            obj = SceneObject.from_info(o["name"], o, key, bool(o.get("fixed_base")), info)
            if obj.is_articulation:
                entity, centre_offset = self._articulated_cfg(o, key, spawn, obj, pos, rot)
                objects[key] = entity
                obj = obj.with_centre_offset(centre_offset)
            else:
                objects[key] = RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/{key}", spawn=spawn,
                    init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(float(v) for v in pos), rot=lab_q(rot)))
            self.objects[o["name"]] = obj

        main = [o["name"] for o in self.spec["objects"] if o["role"] == "main"]
        target = [o["name"] for o in self.spec["objects"] if o["role"] == "target"]
        rub = self.spec.get("rubric") or {}
        extra = [n for pl in rub.get("placements") or [] for n in pl[:2]] + (
            [rub["pyramid"]["top"], *rub["pyramid"]["bottom"]] if rub.get("pyramid") else [])
        extra += [e["object"] for e in (rub.get("success") or {}).get("all", ()) if e.get("no_finger_contact")]
        self.contact_objects = list(dict.fromkeys(main + target + extra))
        filt, self.contact_cols = [], {}
        self._contact_filters = {}  # sensor key -> configured partner expressions (column order)
        for n in self.contact_objects:
            paths = self._body_paths(n)
            self.contact_cols[n] = list(range(len(filt), len(filt) + len(paths)))
            filt += paths
        self.hand_links = self.robot.hand_links
        for side, links in self.hand_links.items():
            for ln in links:
                self._contact_filters[f"contact_{ln}"] = filt
                sensors[f"contact_{ln}"] = ContactSensorCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Robot/{ln}", filter_prim_paths_expr=filt, history_length=1)
        movable_main = main and not self.objects[main[0]].is_articulation
        mf = [p for n in target for p in self._body_paths(n)] if movable_main else []
        self.main_contact_n_target = len(mf)  # placement contacts of a movable main object
        # Newton refuses a sensor whose counterparts match nothing (the static table has no column);
        # no sensor reads as zero target columns, which is all the rubric reads.
        if movable_main and (mf or self.backend.family != "newton"):
            self._contact_filters["contact_main"] = mf + [TABLE_PATH]
            sensors["contact_main"] = ContactSensorCfg(prim_path=self._body_paths(main[0])[0],
                                                       filter_prim_paths_expr=mf + [TABLE_PATH], history_length=1)
        # VERIFY-IN-CONTAINER: a rubric.success entry's own sensor on its target (contact_main's configuration).
        for name, on in success_sensors(self.spec).items():
            key, partners = SUCCESS_SENSOR_KEY.format(name), self._body_paths(on)
            self._contact_filters[key] = partners
            sensors[key] = ContactSensorCfg(prim_path=self._body_paths(name)[0], filter_prim_paths_expr=partners,
                                            history_length=1)

        pills = foam_ball_count(self.spec)
        objects.update(foam_balls(pills, ball_decision(self.spec, BALL_RADIUS)["mass_kg"]))

        obstacles = list(dict.fromkeys([TABLE_PATH, self._ground_path] + scenery_paths))
        if conv:
            obstacles.append("{ENV_REGEX_NS}/Conveyor")
        obstacles += [path for name, obj in self.objects.items()
                      if obj.role not in ("main", "target")
                      for path in self._body_paths(name)]
        ignored = []
        self._collision_env_columns = None
        if self.backend.family == "newton":
            # Intended manipulation contacts in the net-force residual, not environment collisions.
            ignored = [path for name, obj in self.objects.items()
                       if obj.role in ("main", "target") for path in self._body_paths(name)]
            self._collision_env_columns = len(obstacles)
        self._collision_layout = configure_collision_sensors(sensors, self.robot, obstacles, ignored)
        self._contact_filters.update(dict.fromkeys(self._collision_layout[0], self._collision_layout[3]))
        return SceneParts(stage=stage, robot=robot, support={}, objects=objects, cameras=camera_cfgs,
                          sensors=sensors)

    def _body_paths(self, name):
        obj = self.objects[name]
        base = f"{{ENV_REGEX_NS}}/{obj.key}"
        if obj.twin is not None:
            return [base + (f"/{path}" if path else "") for path in obj.twin.body_paths]
        if not obj.is_articulation:
            return [base]
        return [f"{base}/{rel}" for rel in obj.articulated["links"].values()]

    def _articulated_cfg(self, o, key, spawn, obj, centre, rot):
        "An articulated prop's ``(ArticulationCfg, box-centre offset in its root frame)``."
        art = obj.articulated
        S = np.asarray(obj.scale or (1.0, 1.0, 1.0), float)  # in the root link's axes
        c = S * np.asarray(art["centre_in_root"], float)
        rot = tuple(float(v) for v in quat_mul_wxyz(rot, art.get("root_quat", (1.0, 0.0, 0.0, 0.0))))
        R = quat_to_matrix_wxyz(rot)
        centre_offset = tuple(float(v) for v in c)
        rub = self.spec.get("rubric") or {}

        def native_to_sim(jname, v):
            return float(np.radians(v)) if art["joints"][jname]["type"] == "revolute" else float(v)

        joint_pos, actuators = {}, {}
        if "openable" in art:
            op = art["openable"]
            default = -1.0 if self.spec["task_type"] in ("open_lid", "open_drawer") else 1.0
            f = op.get("start_fraction", (float(rub.get("open_state", default)) + 1.0) / 2.0)
            joint_pos[op["joint"]] = native_to_sim(op["joint"], op["closed"] + f * (op["open"] - op["closed"]))
            # N m; None: the USD's
            fr = self.knobs.hinge_friction if self.knobs.hinge_friction is not None else rub.get("joint_friction")
            actuators["hinge"] = ImplicitActuatorCfg(
                joint_names_expr=[op["joint"]], stiffness=0.0, damping=float(rub.get("joint_damping", 1.0)),
                friction=None if fr is None else float(fr))
        if "toggle" in art:
            joint_pos[art["toggle"]["joint"]] = native_to_sim(art["toggle"]["joint"], art["toggle"]["start"])
        rest = [j for j in art["joints"] if j != art.get("openable", {}).get("joint")]
        if rest:
            actuators["authored"] = ImplicitActuatorCfg(joint_names_expr=rest, stiffness=None, damping=None)
        return ArticulationCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{key}",
            spawn=spawn,
            actuators=actuators,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(float(v) for v in np.asarray(centre) - R @ c),
                rot=lab_q(rot),
                joint_pos=joint_pos or {".*": 0.0},
            ),
        ), centre_offset

    def backdrop(self, stage, background, light):
        """The wave's lights and backdrop into ``stage`` under the light draw ``light``: a twin stage's own panorama
        proxy for its own background (realm.sim.backgrounds.entities, ``twin_`` keys), else the shared background."""
        twin = (self.spec.get("scene") or {}).get("droid_twin")
        panorama = twin["panorama"] if twin else {}
        if panorama.get("proxy") and background == panorama.get("background"):
            backdrop = entities(background, newton=self.backend.family == "newton",
                                centre=tuple(panorama["centre"]), proxy=expand_path(panorama["proxy"]),
                                prim_path="{ENV_REGEX_NS}/TwinPanorama", light=light)
            stage.update({f"twin_{key}": entity for key, entity in backdrop.items()})
        else:
            self._add_background(stage, background, self.T_base_torso, light)

    def lit_entities(self, light) -> dict:
        "{key: light entity} the build authors under the light draw ``light`` (``realm.sim.lights.light_writes``)."
        stage = {}
        self.backdrop(stage, self.background, light)
        return light_entities(stage)

    def _add_background(self, stage, background, T, light):
        "Lights and backdrop (realm.sim.backgrounds). Intensities are set so a light table is not clipped in the head camera."
        newton = self.backend.family == "newton"
        if background.startswith("hdri:"):
            # An installed room panorama is drawn on a sphere centred on the table (parallax), lit by the dome.
            centre = (*self._table_centre_xy(), self.table_top_z + PANORAMA_CENTRE_ABOVE_TABLE)
            for key, entity in hdri_entities(background[5:], centre, newton=newton,
                                             prim_path="{ENV_REGEX_NS}/RealmPanorama", light=light).items():
                stage[key] = entity
            return
        for name in self.room_names:  # at most one: realm.sim.rooms.rooms_for_plan
            stage[f"room_{name}"] = room_entity(name, self.floor_z, newton=newton)
            work = work_light_entity(name, (*self._table_centre_xy(), self.table_top_z), light)
            if work is not None:
                stage[WORK_LIGHT_KEY] = work
        scale = light_scale(self.plan, background)
        lights = (abc_sim_lights(scale) if self.knobs.look == ABC_SIM_LOOK
                  else studio_lights(scale, real=self.knobs.look == "real"))
        for key, entity in lights.items():
            if light:   # V-LIGHT, authored before the build (OVRTX builds its render scene from it)
                entity.spawn.intensity *= float(light["scale"])
                entity.spawn.color = tuple(light["color"])
                if key == "key_light" and "tilt" in light:
                    # Isaac Lab 3.0.0: assets/asset_base_cfg.py InitialStateCfg.rot (xyzw). VERIFY-IN-CONTAINER.
                    entity.init_state.rot = lab_q(key_light_quat_wxyz(light["tilt"], light["azimuth"]))
            stage[key] = entity
        if background == "room":
            x0 = float(T[0, 3])
            walls = dict(SHARED_WALLS, front_x=x0 + SHARED_WALLS["front_x"], side_x=x0 + SHARED_WALLS["side_x"])
            stage.update(room_walls(floor_z=self.floor_z, **walls))

    def _apply_look(self):
        """BIMAN_LOOK=real: the G1 arm and torso links' white materials turned the real G1's brushed silver.
        BIMAN_LOOK=abc_sim: every OmniPBR material on the robot in abc_sim's arm colour."""
        # abc_sim: OmniPBR shaders only, the frame's UsdPreviewSurface aluminium stays (abc_sim's gate is light grey)
        omni_only = self.knobs.look == ABC_SIM_LOOK
        if omni_only:
            inputs = {"diffuse_color_constant": Gf.Vec3f(*ABC_SIM_ARM_RGB)}
            roots = ["Robot"]
        elif self.knobs.look == "real" and self.robot.family == "g1":
            inputs = {"diffuse_color_constant": Gf.Vec3f(*LOOK_ARM_RGB), "metallic_constant": LOOK_ARM_METALLIC,
                      "reflection_roughness_constant": LOOK_ARM_ROUGHNESS}
            links = [j.replace("_joint", "_link") for s in ("left", "right") for j in self.robot.arm_joints[s]]
            roots = [f"Robot/{ln}" for ln in links + ["torso_link", "head_link"]]
        else:
            return
        stage = current_stage()
        mats = set()
        for i in range(self.num_envs):
            for root in roots:
                prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/{root}")
                if not prim.IsValid():
                    continue
                for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                    if p.IsA(UsdGeom.Gprim):
                        mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
                        if mat:
                            mats.add(str(mat.GetPath()))
        n = 0
        for path in sorted(mats):
            mp = stage.GetPrimAtPath(path)
            if not mp.IsValid() or mp.IsInstanceProxy():
                continue
            for c in mp.GetChildren():
                sh = UsdShade.Shader(c)
                if c.IsA(UsdShade.Shader) and not (omni_only and not sh.GetInput("diffuse_color_constant")):
                    for name, value in inputs.items():
                        kind = Sdf.ValueTypeNames.Color3f if isinstance(value, Gf.Vec3f) else Sdf.ValueTypeNames.Float
                        sh.CreateInput(name, kind).Set(value)
                    n += 1
        print(f"look {self.knobs.look}: {n} shaders of {len(mats)} robot materials recoloured", flush=True)


def foam_balls(count, mass) -> dict:
    "``count`` rigid balls of ``mass`` kg parked below the floor until the first reset (``solids.SolidPour``)."
    # Isaac Lab 3.0.0: assets/rigid_object/rigid_object_cfg.py:16; shapes_cfg.py:123.
    # VERIFY-IN-CONTAINER: small-body contacts inside the bottle and at its mouth.
    return {f"pour_particle_{i}": RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/pour_particle_{i}",
        spawn=sim_utils.SphereCfg(radius=BALL_RADIUS,
                                  rigid_props=sim_utils.RigidBodyPropertiesCfg(enable_gyroscopic_forces=True),
                                  collision_props=sim_utils.CollisionPropertiesCfg(
                                      contact_offset=BALL_CONTACT_OFFSET, rest_offset=0),
                                  mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BALL_RGB)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, PARKED_Z - i * PARKED_DZ))) for i in range(count)}


def configure_collision_sensors(sensors: dict, robot, obstacles, ignored=()):
    """One contact sensor per arm body, into ``sensors``: ``(keys, self mask, robot columns, filters)``."""
    sensing, bodies, edges = arm_topology(robot.usd_path, tuple(
        joint for side in robot.sides for joint in robot.arm_joints[side]))
    prefix = "{ENV_REGEX_NS}/Robot/"
    filters = [prefix + body for body in bodies] + list(obstacles) + list(ignored)
    keys = []
    # Isaac Lab 3.0.0: sensors/contact_sensor/contact_sensor_cfg.py:19,100;
    # isaaclab_physx/sensors/contact_sensor/contact_sensor.py:395. VERIFY-IN-CONTAINER:
    # single-body sensing, exact partner paths and force column order for every rig.
    for index, body in enumerate(sensing):
        key = f"collision_arm_{index}"
        keys.append(key)
        sensors[key] = ContactSensorCfg(prim_path=prefix + body, filter_prim_paths_expr=filters, history_length=0)
    return keys, self_mask(sensing, bodies, edges), len(bodies), filters
