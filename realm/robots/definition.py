"""RobotDefinition (``realm/robots/definitions/<name>.yaml``: the asset) and RobotSettings (``--robot``: control).

Host-importable: yaml + dataclasses only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from realm.common import plan_math as pm
from realm.config.io import load_yaml
from realm.common.paths import DEFAULT_ASSET_ROOT, Paths

DEFINITIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "definitions")
#: ``realm/config/robots`` relative to the repo (overridable per call with ``config_root``).
ROBOT_SETTINGS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "robots")

CONTROL_MODES = ("joint", "ee_absolute", "ee_delta")
IDENTITY_QUAT_XYZW = (0.0, 0.0, 0.0, 1.0)
#: The base column of a definition without a ``column`` block (x, y footprint in m; rgba).
COLUMN_SIZE, COLUMN_RGBA = (0.15, 0.15), (0.35, 0.35, 0.38, 1.0)
COUPLER_RGBA = (0.1, 0.1, 0.1, 1.0)

#: Actuator-group keys a definition / override may carry (ImplicitActuatorCfg fields, 3.0.0:
#: isaaclab/actuators/actuator_base_cfg.py).
ACTUATOR_KEYS = ("joints", "stiffness", "damping", "effort_limit", "velocity_limit",
                 "armature", "friction", "viscous_friction")


@dataclass
class ActuatorGroup:
    name: str
    joints: list                       # joint-name regexes (ImplicitActuatorCfg.joint_names_expr)
    stiffness: Any = None              # float | {joint_regex: float} | None (keep USD value)
    damping: Any = None
    effort_limit: Any = None
    velocity_limit: Any = None
    armature: Any = None
    friction: Any = None
    viscous_friction: Any = None

    def with_overrides(self, overrides: dict) -> ActuatorGroup:
        unknown = set(overrides) - set(ACTUATOR_KEYS[1:])
        if unknown:
            raise ValueError(f"actuator group {self.name!r}: unknown override keys {sorted(unknown)}")
        merged = {k: getattr(self, k) for k in ACTUATOR_KEYS[1:]}
        merged.update(overrides)
        return ActuatorGroup(name=self.name, joints=list(self.joints), **merged)


@dataclass
class WristCamera:
    mount_link: str
    offset_pos: list                   # metres, link frame
    offset_rot: list                   # xyzw, USD-camera ("opengl") convention
    width: int = 1280
    height: int = 720
    focal_length: float = 2.8
    horizontal_aperture: float = 5.376
    clipping_range: tuple = (0.01, 100.0)


#: Franka warm-up control steps after every reset (1.x value): reset joints held, gripper closed for the first half,
#: then open. A definition's ``warmup_steps`` overrides it.
WARMUP_STEPS = 30


@dataclass
class RobotDefinition:
    name: str
    usd_path: str
    variants: dict
    base_height: float
    base_link: str
    arm_joints: list
    ee_link: str
    finger_links: list
    gripper_joint: str
    gripper_open: float
    gripper_closed: float
    gripper_passive_joints: list
    reset_joint_pos: list
    wrist_camera: Optional[WristCamera]
    actuators: dict                     # group name -> ActuatorGroup
    self_collisions: bool = True
    disable_gravity: bool = True
    column: dict = field(default_factory=lambda: {"size": list(COLUMN_SIZE), "rgba": list(COLUMN_RGBA)})
    # {"link", "radius", "length", "rgba"}: a flange-adapter cylinder from ``link``'s origin along +z
    flange_coupler: Optional[dict] = None
    # the static furniture the robot stands on, built per env (``_support``): package, hull tolerance (m), hull limits
    # and CoACD ``decomposition`` settings, applied on both engines
    support: Optional[dict] = None
    variants_by_physics: dict = field(default_factory=dict)   # "newton" | "physx" -> extra variants
    # "newton" | "physx" -> {group: {key: value}}, applied before the robot spec's own overrides
    actuators_by_physics: dict = field(default_factory=dict)
    ee_offset_rot: list = field(default_factory=lambda: list(IDENTITY_QUAT_XYZW))   # xyzw, EE frame in ee_link
    self_contact_unit: list = field(default_factory=list)   # links whose mutual contacts are not self-collisions
    # joint path below the robot prim -> {"pos", "rot" xyzw}: body0 frame authored at spawn, asset unchanged
    joint_frame_overrides: dict = field(default_factory=dict)
    # joint name -> (lower, upper) rad authored at spawn on a gripper linkage joint the asset leaves unlimited: the
    # range it travels over the gripper joint's stroke, so a load on the fingertips cannot fold the linkage past it
    gripper_linkage_limits: dict = field(default_factory=dict)
    # metres, one point per finger_links entry in its link frame (zero: the origin); franka.usd's Robotiq authors
    # every link frame at the gripper base, so the points restore the 1.x droid.usd link origins
    finger_offsets: list = field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    notes: list = field(default_factory=list)
    source_path: Optional[str] = None
    warmup_steps: int = WARMUP_STEPS

    def warmup_gripper(self, t: int) -> float:
        "The warm-up's gripper command at step ``t``: closed (-1) for the first half, then open (+1)."
        return -1.0 if t < self.warmup_steps // 2 else 1.0

    @property
    def num_arm_joints(self) -> int:
        return len(self.arm_joints)

    @property
    def gripper_joint_pos_dict(self) -> dict:
        """Joint-name -> position dict for ``ArticulationCfg.init_state.joint_pos`` (gripper open)."""
        out = {self.gripper_joint: float(self.gripper_open)}
        for expr in self.gripper_passive_joints:
            out[expr] = 0.0
        return out

    def ee_quat(self, quat_xyzw):
        """``ee_link`` orientation(s) -> the EE frame's (``ee_link`` frame rotated by ``ee_offset_rot``)."""
        quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64)
        if np.allclose(self.ee_offset_rot, IDENTITY_QUAT_XYZW):
            return quat_xyzw
        from scipy.spatial.transform import Rotation

        return (Rotation.from_quat(quat_xyzw) * Rotation.from_quat(self.ee_offset_rot)).as_quat()

    def finger_points(self, pos, quat_xyzw):
        """Finger link poses (..., 2, 3) / (..., 2, 4) -> the ``finger_offsets`` points (..., 2, 3)."""
        pos = np.asarray(pos, dtype=np.float64)
        offsets = np.asarray(self.finger_offsets, dtype=np.float64)
        if not offsets.any():
            return pos
        from scipy.spatial.transform import Rotation

        # writable copies: the container's scipy refuses read-only buffers (broadcast views, snapshots)
        quat = np.array(quat_xyzw, dtype=np.float64).reshape(-1, 4)
        offsets = np.tile(offsets, (quat.shape[0] // len(offsets), 1))
        moved = Rotation.from_quat(quat).apply(offsets)
        return pos + moved.reshape(pos.shape)

    def gripper_fraction(self, q) -> float:
        """Finger joint position -> [0, 1] (0 open, 1 closed), the policies' convention."""
        span = self.gripper_closed - self.gripper_open
        return float(min(1.0, max(0.0, (float(q) - self.gripper_open) / span)))

    def gripper_target(self, command: float) -> float:
        """REALM gripper command in {1 (open), -1 (closed)} -> finger joint target."""
        return float(self.gripper_open if command > 0 else self.gripper_closed)

    def expanded_usd_path(self) -> str:
        """``${ISAAC_NUCLEUS_DIR}`` / ``${REALM_REPO}`` / ``${REALM_ASSET_ROOT}`` expanded."""
        return expand_asset_path(self.usd_path)


def _actuators_by_physics(overrides, actuators, name) -> dict:
    out = {}
    for family, groups in overrides.items():
        if family not in ("newton", "physx"):
            raise ValueError(f"{name}: actuators_by_physics keys are newton/physx, got {family!r}")
        for group, values in (groups or {}).items():
            if group not in actuators:
                raise ValueError(f"{name}: actuators_by_physics.{family} names unknown group {group!r}")
            actuators[group].with_overrides(values)   # validates the keys
        out[family] = {str(g): dict(v) for g, v in (groups or {}).items()}
    return out


def _linkage_limits(raw: dict, name: str) -> dict:
    "``gripper_linkage_limits``: joint name -> (lower, upper) rad, lower < upper."
    out = {}
    for joint, pair in raw.items():
        if len(pair) != 2 or not float(pair[0]) < float(pair[1]):
            raise ValueError(f"{name}: gripper_linkage_limits[{joint}] must be [lower, upper] with lower < upper (rad)")
        out[str(joint)] = (float(pair[0]), float(pair[1]))
    return out


def _parse_joint_frames(overrides, name) -> dict:
    frames = {}
    for joint, frame in overrides.items():
        pos = [float(v) for v in frame["pos"]]
        if len(pos) != 3:
            raise ValueError(f"{name}: joint_frame_overrides[{joint}].pos must have three values")
        frames[str(joint)] = {"pos": pos, "rot": _quat_list(frame["rot"], name, f"joint_frame_overrides[{joint}].rot")}
    return frames


def _quat_list(values, name, label="ee_offset_rot") -> list:
    quat = [float(v) for v in values]
    if len(quat) != 4 or abs(pm.norm(quat) - 1.0) > 1e-6:
        raise ValueError(f"{name}: {label} must be a unit xyzw quaternion, got {values}")
    return quat


#: The CoACD settings a support's ``decomposition`` names (all required: they key its cached pieces).
SUPPORT_DECOMPOSITION = {"threshold": float, "mcts_nodes": int, "mcts_iterations": int, "mcts_max_depth": int,
                         "merge": bool, "seed": int, "max_pieces": int}


def _support(support: dict, name: str) -> dict:
    """The robot's static support rule: package, hull tolerance (m), per-piece hull limits and CoACD settings."""
    decomposition = support.get("decomposition") or {}
    missing = sorted(set(SUPPORT_DECOMPOSITION) - set(decomposition))
    if missing:
        raise ValueError(f"{name}: support.decomposition needs {', '.join(missing)}")
    out = {"package": str(support["package"]), "hull_tolerance_m": float(support["hull_tolerance_m"]),
           "max_hull_vertices": int(support["max_hull_vertices"]), "max_hull_faces": int(support["max_hull_faces"]),
           "max_hull_extent_ratio": float(support["max_hull_extent_ratio"]),
           "decomposition": {k: kind(decomposition[k]) for k, kind in SUPPORT_DECOMPOSITION.items()}}
    if not out["package"] or out["hull_tolerance_m"] <= 0:
        raise ValueError(f"{name}: support needs a package and a positive hull_tolerance_m")
    if (out["max_hull_vertices"] < 4 or out["max_hull_faces"] < 4 or out["max_hull_extent_ratio"] <= 1
            or out["decomposition"]["max_pieces"] < 1):
        raise ValueError(f"{name}: support hull limits must be at least 4 (vertices, faces), over 1 (extent ratio); "
                         "max_pieces at least 1")
    return out


def expand_asset_path(path: str) -> str:
    """Expand path macros; ``${ISAAC_NUCLEUS_DIR}``: ``$REALM_NUCLEUS_DIR``, else isaaclab's, else left as is.

    Isaac Lab 3.0.0: utils/assets.py:210 (ISAAC_NUCLEUS_DIR)."""
    paths = Paths.from_environ(os.environ)
    repo = paths.repo or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    asset_root = DEFAULT_ASSET_ROOT if paths.asset_root is None else paths.asset_root
    path = path.replace("${REALM_REPO}", repo).replace("${REALM_ASSET_ROOT}", asset_root)
    if "${ISAAC_NUCLEUS_DIR}" in path:
        nucleus = paths.nucleus
        if nucleus is None:
            try:
                from isaaclab.utils.assets import (
                    ISAAC_NUCLEUS_DIR as nucleus,
                )
            except Exception:  # host without isaaclab: leave the macro for the caller to see
                nucleus = None
        if nucleus is not None:
            path = path.replace("${ISAAC_NUCLEUS_DIR}", nucleus)
    return os.path.expandvars(path)


_REQUIRED = ("name", "usd_path", "base_height", "base_link", "arm_joints", "ee_link",
             "finger_links", "gripper_joint", "gripper_open", "gripper_closed", "reset_joint_pos",
             "actuators")


def _yaml_names(directory: str) -> list:
    return sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".yaml"))


def definition_path(name: str, definitions_dir: Optional[str] = None) -> str:
    return os.path.join(definitions_dir or DEFINITIONS_DIR, f"{name}.yaml")


def list_definitions(definitions_dir: Optional[str] = None) -> list:
    return _yaml_names(definitions_dir or DEFINITIONS_DIR)


def parse_definition(data: dict, source_path: Optional[str] = None) -> RobotDefinition:
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ValueError(f"robot definition {source_path or data.get('name')}: missing keys {missing}")
    arm_joints = [str(j) for j in data["arm_joints"]]
    reset = [float(v) for v in data["reset_joint_pos"]]
    if len(reset) != len(arm_joints):
        raise ValueError(f"{data['name']}: reset_joint_pos has {len(reset)} entries for "
                         f"{len(arm_joints)} arm joints")
    fingers = [str(link) for link in data["finger_links"]]
    if len(fingers) != 2:
        raise ValueError(f"{data['name']}: exactly two finger_links are required, got {fingers}")
    finger_offsets = [[float(v) for v in o] for o in (data.get("finger_offsets") or [[0.0] * 3] * 2)]
    if len(finger_offsets) != 2 or any(len(o) != 3 for o in finger_offsets):
        raise ValueError(f"{data['name']}: finger_offsets needs one [x, y, z] per finger link")
    if float(data["gripper_closed"]) == float(data["gripper_open"]):
        raise ValueError(f"{data['name']}: gripper_open and gripper_closed must differ")

    actuators = {}
    for group, spec in (data["actuators"] or {}).items():
        if not isinstance(spec, dict) or "joints" not in spec:
            raise ValueError(f"{data['name']}: actuator group {group!r} needs a `joints` list")
        unknown = set(spec) - set(ACTUATOR_KEYS)
        if unknown:
            raise ValueError(f"{data['name']}: actuator group {group!r}: unknown keys {sorted(unknown)}")
        actuators[group] = ActuatorGroup(name=group, joints=[str(j) for j in spec["joints"]],
                                         **{k: spec.get(k) for k in ACTUATOR_KEYS[1:]})
    if not actuators:
        raise ValueError(f"{data['name']}: at least one actuator group is required")

    wrist = None
    if data.get("wrist_camera"):
        w = dict(data["wrist_camera"])
        for key in ("mount_link", "offset_pos", "offset_rot"):
            if key not in w:
                raise ValueError(f"{data['name']}: wrist_camera needs {key!r}")
        if len(w["offset_pos"]) != 3 or len(w["offset_rot"]) != 4:
            raise ValueError(f"{data['name']}: wrist_camera offset_pos must have 3 and offset_rot 4 entries")
        w["offset_pos"] = [float(v) for v in w["offset_pos"]]
        w["offset_rot"] = [float(v) for v in w["offset_rot"]]
        if "clipping_range" in w:
            w["clipping_range"] = tuple(float(v) for v in w["clipping_range"])
        wrist = WristCamera(**w)

    column = dict(data.get("column") or {})
    column.setdefault("size", list(COLUMN_SIZE))
    column.setdefault("rgba", list(COLUMN_RGBA))
    if len(column["size"]) != 2 or any(float(s) <= 0 for s in column["size"]):
        raise ValueError(f"{data['name']}: column.size must be two positive numbers (x, y footprint)")

    coupler = data.get("flange_coupler")
    if coupler is not None:
        coupler = {"link": str(coupler["link"]), "radius": float(coupler["radius"]),
                   "length": float(coupler["length"]),
                   "rgba": [float(v) for v in coupler.get("rgba", COUPLER_RGBA)]}
        if coupler["radius"] <= 0 or coupler["length"] <= 0 or len(coupler["rgba"]) != 4:
            raise ValueError(f"{data['name']}: flange_coupler needs positive radius/length and rgba of 4")

    support = _support(data["support"], data["name"]) if data.get("support") is not None else None

    return RobotDefinition(
        name=str(data["name"]),
        usd_path=str(data["usd_path"]),
        variants={str(k): str(v) for k, v in (data.get("variants") or {}).items()},
        base_height=float(data["base_height"]),
        base_link=str(data["base_link"]),
        arm_joints=arm_joints,
        ee_link=str(data["ee_link"]),
        self_contact_unit=[str(link) for link in (data.get("self_contact_unit") or [])],
        ee_offset_rot=_quat_list(data.get("ee_offset_rot", IDENTITY_QUAT_XYZW), data["name"]),
        joint_frame_overrides=_parse_joint_frames(data.get("joint_frame_overrides") or {}, data["name"]),
        finger_links=fingers,
        finger_offsets=finger_offsets,
        gripper_joint=str(data["gripper_joint"]),
        gripper_open=float(data["gripper_open"]),
        gripper_closed=float(data["gripper_closed"]),
        gripper_passive_joints=[str(j) for j in (data.get("gripper_passive_joints") or [])],
        gripper_linkage_limits=_linkage_limits(data.get("gripper_linkage_limits") or {}, data["name"]),
        reset_joint_pos=reset,
        wrist_camera=wrist,
        actuators=actuators,
        self_collisions=bool(data.get("self_collisions", True)),
        disable_gravity=bool(data.get("disable_gravity", True)),
        column=column,
        flange_coupler=coupler,
        support=support,
        variants_by_physics={str(k): {str(a): str(b) for a, b in (v or {}).items()}
                             for k, v in (data.get("variants_by_physics") or {}).items()},
        actuators_by_physics=_actuators_by_physics(data.get("actuators_by_physics") or {}, actuators, data["name"]),
        notes=[str(n) for n in (data.get("notes") or [])],
        source_path=source_path,
        warmup_steps=int(data.get("warmup_steps", WARMUP_STEPS)),
    )


def load_definition(name: str, definitions_dir: Optional[str] = None) -> RobotDefinition:
    """``realm/robots/definitions/<name>.yaml`` -> validated RobotDefinition."""
    path = definition_path(name, definitions_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no robot definition {name!r} at {path}; available: {list_definitions(definitions_dir)}")
    with open(path) as fh:
        data = load_yaml(fh) or {}
    return parse_definition(data, source_path=path)


@dataclass
class RobotSettings:
    """What ``--robot <name>`` selects: a definition plus run-time control settings."""

    name: str
    definition: str
    control: str = "joint"
    actuator_overrides: dict = field(default_factory=dict)   # group -> {stiffness, damping, ...}
    wrist_camera: bool = True
    ee_height_offset: float = 0.0       # added to commanded z in ee_absolute mode
    source_path: Optional[str] = None
    #: Opt-in {link name: factor} on the built link masses, inertia scaled with them (DROID_sysid28). Empty (the
    #: default, every shipped setting but DROID_sysid28) writes nothing: the robot is built exactly as before.
    link_mass_scale: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.control not in CONTROL_MODES:
            raise ValueError(f"{self.name}: control {self.control!r} not in {CONTROL_MODES}")
        self.link_mass_scale = parse_link_mass_scale(self.link_mass_scale, self.name)


def parse_link_mass_scale(raw, name: str) -> dict:
    "``link_mass_scale``: {link: factor}, every factor finite and in (0, 10]."
    out = {}
    for link, factor in (raw or {}).items():
        factor = float(factor)
        if not 0.0 < factor <= 10.0:
            raise ValueError(f"{name}: link_mass_scale[{link}] = {factor} outside (0, 10]")
        out[str(link)] = factor
    return out


def _settings_dir(config_root: Optional[str]) -> str:
    return os.path.join(config_root, "robots") if config_root else ROBOT_SETTINGS_DIR


def settings_path(name: str, config_root: Optional[str] = None) -> str:
    return os.path.join(_settings_dir(config_root), f"{name}.yaml")


def list_robot_settings(config_root: Optional[str] = None) -> list:
    return _yaml_names(_settings_dir(config_root))


def load_robot_settings(name: str, config_root: Optional[str] = None) -> RobotSettings:
    path = settings_path(name, config_root)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no robot settings {name!r} at {path}; available: {list_robot_settings(config_root)}")
    with open(path) as fh:
        data = load_yaml(fh) or {}
    if "definition" not in data:
        raise ValueError(f"{path}: robot settings need a `definition` key")
    return RobotSettings(
        name=str(data.get("name", name)),
        definition=str(data["definition"]),
        control=str(data.get("control", "joint")),
        actuator_overrides={str(k): dict(v or {}) for k, v in (data.get("actuator_overrides") or {}).items()},
        wrist_camera=bool(data.get("wrist_camera", True)),
        ee_height_offset=float(data.get("ee_height_offset", 0.0)),
        source_path=path,
        link_mass_scale=dict(data.get("link_mass_scale") or {}),
    )


def resolve_robot(name: str, config_root: Optional[str] = None,
                  definitions_dir: Optional[str] = None) -> tuple:
    """``--robot`` name -> (RobotSettings, RobotDefinition) with the overrides validated."""
    settings = load_robot_settings(name, config_root)
    definition = load_definition(settings.definition, definitions_dir)
    for group, overrides in settings.actuator_overrides.items():
        if group not in definition.actuators:
            raise ValueError(f"{settings.source_path}: actuator_overrides names unknown group {group!r}; "
                             f"definition has {sorted(definition.actuators)}")
        definition.actuators[group].with_overrides(overrides)   # validates the keys
    return settings, definition


def effective_actuators(definition: RobotDefinition, overrides: dict) -> dict:
    """Definition actuator groups with per-group overrides applied (group -> ActuatorGroup)."""
    return {group: actuator.with_overrides(overrides.get(group, {})) for group, actuator in definition.actuators.items()}
