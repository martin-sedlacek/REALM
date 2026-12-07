"""The records a built scene is handled through: DROID's contact layout and object handles, and the scene handles
of both providers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from realm.environments.spec import ObjectSpec, ScenePlan
from realm.robots.definition import RobotDefinition
from realm.sim.layout import SceneLayout
from realm.sim.presets import SimPreset


@dataclass
class ContactLayout:
    finger_keys: list                         # scene keys of the two finger sensors
    robot_main_key: str
    robot_target_key: str | None
    robot_self_key: str
    main_name: str
    target_name: str | None
    main_filters: list = field(default_factory=list)
    target_filters: list = field(default_factory=list)
    main_names: list = field(default_factory=list)          # the wave's main objects, env 0's (main_name) first
    main_filter_names: list = field(default_factory=list)   # per entry of main_filters, its object name


@dataclass
class ObjectHandle:
    """One object of one env: its spec, scene entity and instance index."""

    name: str
    key: str
    spec: ObjectSpec
    asset: Any                     # RigidObject | Articulation | None (authored-only extras)
    inst: int                      # instance index within ``asset`` for this env (-1: no view)
    articulated: bool = False
    joint_id: int | None = None
    joint_limits: tuple | None = None
    #: AABB centre in the spawned prim's frame at scale 1; None falls back to ``spec.native_origin_offset``.
    origin_offset: list | None = None
    #: (translation, quat xyzw) of the view's body in the spawned prim's frame at scale 1; None: the prim itself.
    root_link_offset: tuple | None = None

    @property
    def has_view(self) -> bool:
        return self.asset is not None and self.inst >= 0


@dataclass
class SceneHandles:
    """A built wave, from either provider (``scene_builder.DroidScene``, ``bimanual.scene.SharedScene``): the
    simulation, scene, robot articulation, cameras and step timing every env reads, then the DROID provider's
    entity handles and the shared provider's (each provider leaves the other's at their defaults)."""

    scene: Any
    sim: Any
    robot: Any                     # the robot's Articulation
    cameras: dict                  # camera name / key -> Camera (empty without rendering)
    env_origins: Any               # torch (N, 3)
    arm_joint_ids: list
    decimation: int
    dt: float
    device: str
    num_envs: int
    # DROID (ScenePlan waves)
    preset: SimPreset | None = None
    plan: ScenePlan | None = None
    layout: SceneLayout | None = None
    definition: RobotDefinition | None = None
    objects: dict = field(default_factory=dict)        # entity key -> asset (views only)
    env_objects: list = field(default_factory=list)    # per env: {object name -> ObjectHandle}
    camera_specs: dict = field(default_factory=dict)   # camera name -> CameraSpec (env 0)
    sensors: dict = field(default_factory=dict)        # scene key -> ContactSensor
    contacts: ContactLayout | None = None
    gripper_joint_id: int | None = None
    finger_link_ids: list = field(default_factory=list)
    ee_body_id: int | None = None
    root_body_id: int | None = None
    robot_body_names: list = field(default_factory=list)
    adjacent_link_pairs: set = field(default_factory=set)   # {frozenset((name_a, name_b))} from the robot's joints
    self_filter_names: list = field(default_factory=list)
    instance_env_ids: dict = field(default_factory=dict)   # key -> list[env id] per instance
    physics_baseline: dict = field(default_factory=dict)   # key -> built mass / joint properties (B-HOBJ)
    # shared engine (``bimanual.scene.WaveSetup`` waves)
    wave: Any = None
    origins: Any = None            # numpy (N, 3)
    room_names: list = field(default_factory=list)
    env_spacing: float = 0.0
    background: str = ""
    streams: dict = field(default_factory=dict)
    mask_labels: Any = None
    task_objects: dict = field(default_factory=dict)   # object name -> SceneObject
    placeholders: list = field(default_factory=list)
    contact_objects: list = field(default_factory=list)
    contact_cols: dict = field(default_factory=dict)
    hand_links: dict = field(default_factory=dict)
    main_contact_n_target: int = 0
    poses: Any = None              # bimanual.objects.ObjectPoses
    physics: Any = None            # bimanual.physics.PhysicsEdits
    fluid: Any = None
    joint_names: list = field(default_factory=list)
    finger_joint_ids: list = field(default_factory=list)
    joint_layout: Any = None
    tracked_hand_ids: list = field(default_factory=list)
    delay: Any = None
    contact_order: dict = field(default_factory=dict)
    contact_forces: Any = None
    collisions: Any = None

    @property
    def control_dt(self) -> float:
        return self.decimation * self.dt
