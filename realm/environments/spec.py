"""The scene-plan contract between planner, scene builder, environment and scorer; pure Python (no simulator)."""
# Conventions: env frame (m, Z up; the builder adds the env origin); quaternions xyzw (Isaac Lab 3.0); bounding_box /
# native_extent are full extents, never half-sizes; camera orientations are USD/OpenGL (-Z forward, +Y up).
from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Iterator

from realm.environments.collider_hull import planned_z
from realm.geometry import quat_rows_xyzw

OBJECT_ROLES = ("main", "target", "distractor", "surface", "immutable")
OBJECT_KINDS = ("simready", "usd", "primitive")
PRIMITIVE_SHAPES = ("cube", "cylinder", "sphere")
CAMERA_NAMES = ("external_0", "external_1", "wrist")
LIGHT_KINDS = ("dome", "disk", "sphere", "distant")
CONTROL_MODES = ("joint", "ee_absolute", "ee_delta")

IDENTITY_QUAT = (0.0, 0.0, 0.0, 1.0)
#: The roles of the objects a task moves (``EnvSpec.movable_objects``); surfaces and immutables stay.
MOVABLE_ROLES = ("main", "target", "distractor")
DEFAULT_CLIPPING_RANGE = (0.05, 20.0)
#: How close (m) an object's AABB bottom must be to where another holds it to count as standing on it.
RIDER_TOL_M = 1e-3


def _as_list(values, n=None, name="value"):
    out = [float(v) for v in values]
    if n is not None and len(out) != n:
        raise ValueError(f"{name} must have {n} entries, got {len(out)}: {out}")
    return out


def _aabb_half(row, extent) -> float:
    "Half the env-frame AABB size along one axis (``row`` of the rotation) of a box of ``extent``."
    return sum(abs(r) * e for r, e in zip(row, extent)) / 2


@dataclass
class ObjectSpec:
    """One object in one env. ``position`` is the desired AABB-centre position in the env frame."""

    name: str
    role: str
    kind: str
    position: list[float]
    orientation: list[float] = field(default_factory=lambda: list(IDENTITY_QUAT))
    asset: str | None = None            # simready package id
    usd_path: str | None = None         # kind == "usd"; may contain ${REALM_ASSET_ROOT} / ${ISAAC_NUCLEUS_DIR}
    primitive: dict | None = None       # {"shape": "cube"|"cylinder"|"sphere", "rgba": [r, g, b, a]}
    bounding_box: list[float] | None = None   # desired extent; None keeps the native size
    native_extent: list[float] | None = None  # asset extent at scale 1 (catalogue / USD); None: unknown
    native_origin_offset: list[float] | None = None  # AABB centre in the asset frame at scale 1
    fixed_base: bool = False
    articulation: dict | None = None    # {"joint", "init_pos", "lower", "upper", "stiffness", "damping"}
    physics: dict = field(default_factory=dict)   # post-build overrides (B-HOBJ): mass_scale, friction, ...
    semantic_class: str | None = None   # the noun instructions use: what the rendered asset is (assets/nouns.py)
    mass_kg: float | None = None

    def __post_init__(self):
        if self.role not in OBJECT_ROLES:
            raise ValueError(f"{self.name}: role {self.role!r} not in {OBJECT_ROLES}")
        if self.kind not in OBJECT_KINDS:
            raise ValueError(f"{self.name}: kind {self.kind!r} not in {OBJECT_KINDS}")
        if self.kind == "simready" and not self.asset:
            raise ValueError(f"{self.name}: simready objects need an `asset` package id")
        if self.kind == "usd" and not self.usd_path:
            raise ValueError(f"{self.name}: usd objects need a `usd_path`")
        if self.kind == "primitive":
            if not self.primitive or self.primitive.get("shape") not in PRIMITIVE_SHAPES:
                raise ValueError(f"{self.name}: primitive objects need primitive.shape in {PRIMITIVE_SHAPES}")
            if self.bounding_box is None:
                raise ValueError(f"{self.name}: primitive objects need a bounding_box extent")
        self.position = _as_list(self.position, 3, f"{self.name}.position")
        self.orientation = _as_list(self.orientation, 4, f"{self.name}.orientation")
        if self.bounding_box is not None:
            self.bounding_box = _as_list(self.bounding_box, 3, f"{self.name}.bounding_box")
        if self.native_extent is not None:
            self.native_extent = _as_list(self.native_extent, 3, f"{self.name}.native_extent")
        if self.native_origin_offset is not None:
            self.native_origin_offset = _as_list(self.native_origin_offset, 3,
                                                 f"{self.name}.native_origin_offset")

    @property
    def scale(self) -> list[float]:
        """Per-axis scale the builder applies: desired extent over native extent (1.0 when unknown)."""
        if self.bounding_box is None or self.native_extent is None:
            return [1.0, 1.0, 1.0]
        return [b / n if n > 0 else 1.0 for b, n in zip(self.bounding_box, self.native_extent)]

    @property
    def extent(self) -> list[float] | None:
        """The extent the object will have in the scene, if known."""
        if self.bounding_box is not None:
            return list(self.bounding_box)
        return list(self.native_extent) if self.native_extent is not None else None

    def covers(self, point) -> bool:
        """Whether ``point``'s xy lies over the object's env-frame footprint (False when the extent is unknown)."""
        extent = self.extent
        if extent is None:
            return False
        rows = quat_rows_xyzw(self.orientation)
        return all(abs(point[k] - self.position[k]) <= _aabb_half(rows[k], extent) for k in (0, 1))

    def planned_z(self):
        """``(lowest, highest)`` z of the planned box about the AABB centre where it is not the rotated extent box's:
        the delivered collider's bound under ``orientation`` (``collider_hull.planned_z``); None: the box is the bound."""
        return planned_z(self)

    @property
    def height(self) -> float | None:
        """Env-frame height of the planned box: the extent rotated by ``orientation``, or the delivered collider's
        vertical bound under it where that differs (:meth:`planned_z`); None when the extent is unknown."""
        extent = self.extent
        if extent is None:
            return None
        z = self.planned_z()
        if z is not None:
            return z[1] - z[0]
        return sum(abs(r) * e for r, e in zip(quat_rows_xyzw(self.orientation)[2], extent))

    @property
    def bottom(self) -> float | None:
        """Env-frame z of the planned box bottom (None when the extent is unknown): what placement rests."""
        height = self.height
        if height is None:
            return None
        z = self.planned_z()
        return self.position[2] - height / 2 if z is None else self.position[2] + z[0]

    def rest_bottom_at(self, z: float) -> None:
        """Move the AABB centre vertically so the planned box bottom is at ``z`` (xy unchanged)."""
        height = self.height
        if height is not None:
            bounds = self.planned_z()
            centre = float(z) + height / 2 if bounds is None else float(z) - bounds[0]
            self.position = [self.position[0], self.position[1], centre]

    def resize(self, bounding_box) -> None:
        """Set ``bounding_box`` keeping the AABB bottom where it was (the centre alone would sink or lift it)."""
        bottom = self.bottom
        self.bounding_box = _as_list(bounding_box, 3, f"{self.name}.bounding_box")
        if bottom is not None:
            self.rest_bottom_at(bottom)

    @property
    def is_articulated(self) -> bool:
        return self.articulation is not None


@dataclass
class CameraSpec:
    name: str
    width: int
    height: int
    focal_length: float
    horizontal_aperture: float
    position: list[float] | None = None       # external cameras, env frame
    orientation: list[float] | None = None    # xyzw, opengl convention
    mount_link: str | None = None             # wrist camera: robot link the camera hangs from
    offset_pos: list[float] | None = None     # link-relative, metres
    offset_rot: list[float] | None = None     # link-relative, xyzw, opengl convention
    clipping_range: list[float] = field(default_factory=lambda: list(DEFAULT_CLIPPING_RANGE))

    def __post_init__(self):
        self.clipping_range = _as_list(self.clipping_range, 2, f"{self.name}.clipping_range")
        if self.name not in CAMERA_NAMES:
            raise ValueError(f"camera name {self.name!r} not in {CAMERA_NAMES}")
        if self.mount_link is None and (self.position is None or self.orientation is None):
            raise ValueError(f"{self.name}: external cameras need position and orientation")
        if self.position is not None:
            self.position = _as_list(self.position, 3, f"{self.name}.position")
        if self.orientation is not None:
            self.orientation = _as_list(self.orientation, 4, f"{self.name}.orientation")

    @property
    def is_wrist(self) -> bool:
        return self.mount_link is not None


@dataclass
class LightSpec:
    name: str
    kind: str
    intensity: float
    color: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    position: list[float] | None = None
    orientation: list[float] | None = None
    radius: float | None = None

    def __post_init__(self):
        if self.kind not in LIGHT_KINDS:
            raise ValueError(f"light {self.name!r}: kind {self.kind!r} not in {LIGHT_KINDS}")
        self.color = _as_list(self.color, 3, f"{self.name}.color")


@dataclass
class RobotSpec:
    definition: str                      # realm/robots/definitions/<definition>.yaml
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation: list[float] = field(default_factory=lambda: list(IDENTITY_QUAT))
    base_height: float = 0.0
    reset_joint_pos: list[float] = field(default_factory=list)
    control: str = "joint"
    ee_height_offset: float = 0.0
    actuator_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.control not in CONTROL_MODES:
            raise ValueError(f"robot control {self.control!r} not in {CONTROL_MODES}")
        self.position = _as_list(self.position, 3, "robot.position")
        self.orientation = _as_list(self.orientation, 4, "robot.orientation")
        self.reset_joint_pos = _as_list(self.reset_joint_pos, None, "robot.reset_joint_pos")

    @property
    def ee_control(self) -> bool:
        return self.control != "joint"


@dataclass
class RobotTransfer:
    """A DROID scene planned for a shared-engine robot: the scene moves by ``translation`` (m, DROID env frame to the
    robot's env frame); ``configuration`` is the robot's plan knobs, ``start`` its canonical start vector when it is
    not the robot's own (a G1's raised hands), ``provenance`` its controller parameters."""
    robot: str
    translation: list[float]
    configuration: dict
    start: list[float] | None = None
    provenance: dict | None = None


@dataclass
class EnvSpec:
    task: str
    task_type: str
    instruction: str
    robot: RobotSpec
    objects: list[ObjectSpec]
    cameras: list[CameraSpec]
    lights: list[LightSpec]
    spawn_bbox: dict                                  # {"x_min", "x_max", "y_min", "y_max", "z"}
    image_aug: dict | None = None                     # {"sigma": float, "alpha": float}
    init_joint_openness: float | None = None          # drawer tasks
    stage: str | None = None                          # stage YAML name, provenance only
    notes: list[str] = field(default_factory=list)
    extras: dict = field(default_factory=dict)        # free-form, round-trips through JSON
    transfer: RobotTransfer | None = None             # another robot's twin plan; None for DROID

    def __post_init__(self):
        mains = [o for o in self.objects if o.role == "main"]
        if len(mains) != 1:
            raise ValueError(f"{self.task}: exactly one main object required, got {[o.name for o in mains]}")
        if len([o for o in self.objects if o.role == "target"]) > 1:
            raise ValueError(f"{self.task}: at most one target object")
        names = [o.name for o in self.objects]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.task}: duplicate object names {names}")

    def main_object(self) -> ObjectSpec:
        return next(o for o in self.objects if o.role == "main")

    def target_object(self) -> ObjectSpec | None:
        return next((o for o in self.objects if o.role == "target"), None)

    def distractors(self) -> list[ObjectSpec]:
        return [o for o in self.objects if o.role == "distractor"]

    def movable_objects(self) -> list[ObjectSpec]:
        return [o for o in self.objects if o.role in MOVABLE_ROLES]

    def object(self, name: str) -> ObjectSpec:
        return next(o for o in self.objects if o.name == name)

    def camera(self, name: str) -> CameraSpec | None:
        return next((c for c in self.cameras if c.name == name), None)

    def replace_object(self, old_name: str, new: ObjectSpec) -> None:
        """Put ``new`` in ``old_name``'s slot at the old AABB bottom; riders it cannot hold stay where they stood."""
        from realm.environments.resting import container_top, rest_height

        idx = next(i for i, o in enumerate(self.objects) if o.name == old_name)
        old = self.objects[idx]
        bottom = old.bottom
        riders = self.riders(old_name)
        holder = next((u for u in self.objects if u is not old and container_top(u) is not None
                       and any(r is old for r in self.riders(u.name))), None)
        if bottom is not None:
            new.rest_bottom_at(bottom)
        self.objects[idx] = new
        if bottom is None or new.height is None:
            return
        if holder is not None:      # the new footprint finds its own level in the container
            bottom = holder.bottom + rest_height(holder, new)
            new.rest_bottom_at(bottom)
        for o in riders:
            rest = rest_height(new, o)
            if new.covers(o.position) and (container_top(new) is None or rest < new.height - 1e-9):
                o.rest_bottom_at(bottom + rest)
            else:
                o.rest_bottom_at(old.bottom if holder is None else holder.bottom + rest_height(holder, o))

    def riders(self, name: str) -> list[ObjectSpec]:
        """Free objects standing on ``name`` (within RIDER_TOL_M of ``resting.rest_height``); they follow it."""
        from realm.environments.resting import rest_height

        under = self.object(name)
        if under.extent is None or under.bottom is None:
            return []
        return [o for o in self.objects
                if o is not under and o.role in MOVABLE_ROLES and o.bottom is not None
                and under.covers(o.position)
                and abs(o.bottom - (under.bottom + rest_height(under, o))) < RIDER_TOL_M]

    def move_object(self, name: str, x: float, y: float) -> None:
        """Move ``name``'s AABB centre to ``(x, y)`` (height unchanged), its riders by the same offset."""
        obj = self.object(name)
        dx, dy = float(x) - obj.position[0], float(y) - obj.position[1]
        for o in [obj] + self.riders(name):
            o.position = [o.position[0] + dx, o.position[1] + dy, o.position[2]]


#: EnvSpec fields added after the 2.0.0 plans: serialised only when set, so a plan without them keeps its hash.
OMITTED_WHEN_NONE = ("transfer",)


def env_spec_dict(spec: EnvSpec) -> dict:
    "The one serialisation of an EnvSpec: ``dataclasses.asdict`` without the OMITTED_WHEN_NONE fields left at None."
    return {k: v for k, v in dataclasses.asdict(spec).items() if v is not None or k not in OMITTED_WHEN_NONE}


@dataclass
class ScenePlan:
    env_specs: list[EnvSpec]
    perturbation: str
    seed: int
    version: str
    task: str = ""
    run_ids: list[int] = field(default_factory=list)

    @property
    def num_envs(self) -> int:
        return len(self.env_specs)

    def __iter__(self) -> Iterator[EnvSpec]:
        return iter(self.env_specs)

    def __getitem__(self, i: int) -> EnvSpec:
        return self.env_specs[i]

    def to_dict(self) -> dict:
        return dict(dataclasses.asdict(self), env_specs=[env_spec_dict(spec) for spec in self.env_specs])

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, data: dict) -> "ScenePlan":
        data = copy.deepcopy(data)
        env_specs = []
        for e in data.pop("env_specs"):
            e["robot"] = RobotSpec(**e["robot"])
            e["objects"] = [ObjectSpec(**o) for o in e["objects"]]
            e["cameras"] = [CameraSpec(**c) for c in e["cameras"]]
            e["lights"] = [LightSpec(**light) for light in e["lights"]]
            e["transfer"] = RobotTransfer(**e["transfer"]) if e.get("transfer") is not None else None
            env_specs.append(EnvSpec(**e))
        return cls(env_specs=env_specs, **data)

    @classmethod
    def from_json(cls, text: str) -> "ScenePlan":
        return cls.from_dict(json.loads(text))


# Runtime snapshots, numpy on host, filled once per control step; one EnvState per env.

@dataclass
class ObjectState:
    name: str
    position: Any                 # (3,) AABB centre, env frame
    orientation: Any              # (4,) xyzw
    aabb_min: Any                 # (3,) env frame, axis aligned
    aabb_max: Any                 # (3,)
    joint_pos: float | None = None        # articulated objects: the task joint
    joint_limits: tuple[float, float] | None = None


@dataclass
class EnvState:
    objects: dict[str, ObjectState]
    finger_positions: Any                 # (2, 3) env frame, order = definition.finger_links
    gripper_joint_pos: float              # the drive finger joint
    ee_position: Any                      # (3,)
    ee_orientation: Any                   # (4,) xyzw
    joint_pos: Any                        # (7,) arm joints
    finger_contact_force: dict[str, Any]  # object name -> (2,) per-finger filtered normal force magnitude
    robot_contact_force: dict[str, float] # object name -> summed filtered force over all robot links
    robot_env_contact: bool               # any robot link touching something that is not main/target
    robot_self_contact: bool              # any non-adjacent robot link pair in contact

    def obj(self, name: str) -> ObjectState:
        return self.objects[name]


@dataclass
class Observation:
    """One control step's batched host observation: images [N, H, W, 3] uint8, ``gripper`` in [0, 1] (0 open)."""

    base_im: Any
    base_im_second: Any
    wrist_im: Any
    joint_pos: Any          # [N, 7]
    gripper: Any            # [N]
    ee_pos: Any             # [N, 3]
    ee_quat: Any            # [N, 4] xyzw
    images_fresh: bool
    depth: Any = None
    masks: Any = None
    mask_labels: Any = None

    def member(self, i: int) -> "Observation":
        pick = lambda d: None if d is None else {k: v[i] for k, v in d.items()}  # noqa: E731
        return Observation(
            base_im=self.base_im[i],
            base_im_second=None if self.base_im_second is None else self.base_im_second[i],
            wrist_im=self.wrist_im[i],
            joint_pos=self.joint_pos[i],
            gripper=self.gripper[i],
            ee_pos=self.ee_pos[i],
            ee_quat=self.ee_quat[i],
            images_fresh=self.images_fresh,
            depth=pick(self.depth),
            masks=pick(self.masks),
            mask_labels=self.mask_labels,
        )
