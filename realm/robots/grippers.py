"""Swappable robot grippers (Specialist actuated, YUBI Dynamixel) shared by every arm (wiki/Grippers.md).

Frame D: origin at the mount face centre, +z the approach direction, +y the opening axis; opening 1 = open.
Both jaws are driven with half the servo each and a mimic keeps them mirrored under load (PhysX mimic joint,
Newton joint equality): two saturated half-servos alone would swing together. No parameter is identified on
hardware.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from realm.robots import pad_materials
from realm.config.engine import PHYSX_JAW_MODES, EngineSettings, settings_or_env  # noqa: F401
from realm.config.io import load_yaml

ASSETS = Path(__file__).with_suffix("")
MODULES = ASSETS.parents[2] / "custom_assets/bimanual/assets/robots/grippers"
FINGERS = ("left_finger", "right_finger")


@lru_cache(maxsize=1)
def config():
    return load_yaml((ASSETS.parent.parent / "config/robots/grippers/grippers.yaml").read_text())


@lru_cache(maxsize=1)
def measured():
    return json.loads((ASSETS / "measured.json").read_text())


def physx_jaw_mode(settings: EngineSettings | None = None):
    "How the jaws are driven on PhysX: `split` (default), `free` or `mimic` (A/B; wiki/Grippers.md)."
    return settings_or_env(settings).gripper_physx


def physx_split(settings: EngineSettings | None = None):
    "True when both jaws are driven on PhysX, half the servo each (`split` and `free`)."
    return physx_jaw_mode(settings) != "mimic"


def servo_parameters(name: str, parameters: dict, variant: str | None) -> dict:
    "`servo` with `servo_variants[variant]` over it; an unknown name is ignored without variants, else refused."
    servo = dict(parameters["servo"])
    variants = parameters.get("servo_variants", {})
    if variant:
        if variants and variant not in variants:
            raise ValueError(f"gripper {name}: no servo variant {variant!r} (have {sorted(variants)})")
        servo.update(variants.get(variant, {}))
    return servo


#: Mixing weight of a hand's own pad contact (``mjc:solmix``): its solref / solimp win each pair, as YUBI-Real2Sim's
#: rubber pads do by geom priority, while the pair's friction keeps the engine's one rule (the larger coefficient).
PAD_CONTACT_SOLMIX = 1000.0


def pad_friction(parameters: dict, hand: str | None = None) -> tuple:
    """A hand's pad friction (float or None: none listed) and PhysX combine: REALM_GRIPPER_PAD_FRICTION /
    _FRICTION_COMBINE over the hand's row of realm/config/robots/grippers/pad_materials.yaml and ``parameters``."""
    engine = EngineSettings.from_env()
    row = pad_materials.table().get(hand) or {}
    friction = engine.gripper_pad_friction or (row["mu"] if row.get("applied") == "pad_materials" else None)
    return (float(friction) if friction else None), engine.gripper_friction_combine or parameters.get("friction_combine")


@dataclass(frozen=True)
class Gripper:
    name: str

    @property
    def parameters(self):
        return config()["grippers"][self.name]

    @property
    def measured(self):
        return measured()[self.name]

    @property
    def pad_friction(self) -> float:
        "The pads' sliding friction (realm/config/robots/grippers/pad_materials.yaml)."
        return pad_materials.pad_mu(self.name)

    @property
    def servo(self):
        "`servo` with the REALM_GRIPPER_SERVO entry of `servo_variants` laid over it."
        return servo_parameters(self.name, self.parameters, EngineSettings.from_env().gripper_servo)

    def usd_path(self, arm_usd):
        "The embodiment layer beside ``arm_usd`` that mounts this gripper."
        arm_usd = Path(arm_usd)
        return str(arm_usd.with_name(f"{arm_usd.stem}_{self.name}.usda"))

    def joints(self, prefix=""):
        return [f"{prefix}grip_{finger}_joint" for finger in FINGERS]

    def links(self, prefix=""):
        "Both fingers, then the base: the order of ``Manipulator.hand_links``."
        return [f"{prefix}grip_{finger}" for finger in FINGERS] + [f"{prefix}grip_base"]

    @property
    def open_positions(self):
        return (self.parameters["open"], -self.parameters["open"])

    @property
    def closed_positions(self):
        return (self.parameters["closed"], -self.parameters["closed"])

    def servo_drive(self, share=1.0):
        "Implicit joint drive of `share` of the servo (PhysX): its back-EMF added to the damping."
        servo = self.servo
        return dict(
            stiffness=share * servo["stiffness"],
            damping=share * (servo["damping"] + servo["back_emf_damping"]),
            effort_limit=share * servo["effort"],
            velocity_limit=servo["velocity"],
            armature=share * servo["armature"],
            friction=share * servo["friction"],
        )

    def motor(self, share=1.0):
        """`share` of the servo as a voltage-driven DC motor: stiffness x error - (damping + back-EMF) x speed,
        capped by the torque-speed line (back-EMF is its slope) and the current limit (`effort`)."""
        servo = self.servo
        return dict(
            stiffness=share * servo["stiffness"],
            damping=share * (servo["damping"] + servo["back_emf_damping"]),
            stall=share * servo["stall_torque"],
            effort_limit=share * servo["effort"],
            no_load_speed=servo["velocity"],
            armature=share * servo["armature"],
            friction=share * servo["friction"],
        )

    def closing_speed(self):
        "The fastest a saturated servo turns a free jaw [rad/s]: where the current limit meets the curve, and beyond."
        servo = self.servo
        return dict(corner=servo["velocity"] * (1.0 - servo["effort"] / servo["stall_torque"]),
                    no_load=servo["velocity"])

    def actuator_cfgs(self, prefixes, physics):
        "Finger actuator groups for `physics` (physx or newton); container only."
        # Isaac Lab 3.0.0: actuators/actuator_pd_cfg.py:21,44 (DCMotorCfg); actuator_pd.py:336 (DCMotor).
        from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg

        def implicit(joints, drive):
            return ImplicitActuatorCfg(
                joint_names_expr=joints, stiffness=drive["stiffness"], damping=drive["damping"],
                joint_effort_limit=drive["effort_limit"], joint_velocity_limit=drive["velocity_limit"],
                armature=drive["armature"], friction=drive["friction"])

        followers, leaders = zip(*(self.joints(prefix) for prefix in prefixes))
        if physics != "physx":
            # Half the servo per jaw, as an explicit DC motor: an implicit MuJoCo drive damps inside its
            # force cap, so a saturated servo would close a free jaw at any speed.
            joints = [*followers, *leaders]
            if EngineSettings.from_env().gripper_motor == "implicit":
                print(f"gripper {self.name}: implicit drive", flush=True)
                return {"fingers": implicit(joints, self.servo_drive(0.5))}
            m = self.motor(0.5)
            print(f"gripper {self.name}: DC motor, stall {m['stall']:.3f} N m, current limit {m['effort_limit']:.3f} N m,"
                  f" no-load {m['no_load_speed']} rad/s per jaw", flush=True)
            return {"fingers": DCMotorCfg(
                joint_names_expr=joints, stiffness=m["stiffness"], damping=m["damping"],
                saturation_effort=m["stall"], actuator_effort_limit=m["effort_limit"],
                actuator_velocity_limit=m["no_load_speed"],
                # no tighter than the motor's own: the motor curve, not the target slew, sets the speed
                joint_effort_limit=m["stall"], joint_velocity_limit=2.0 * m["no_load_speed"],
                armature=m["armature"], friction=m["friction"])}
        if physx_split():  # both jaws driven with half the servo each (as on Newton)
            return {"fingers": implicit([*followers, *leaders], self.servo_drive(0.5))}
        return {"fingers": implicit(list(leaders), self.servo_drive()),
                "finger_mimics": ImplicitActuatorCfg(joint_names_expr=list(followers), stiffness=0.0, damping=0.0)}

    def _materials(self, prims, prefixes, physics):
        "Author body and pad frictions over the built values, and on PhysX the `friction_combine`."
        from pxr import UsdPhysics

        links = {name for prefix in prefixes for name in self.links(prefix)}
        # REALM_GRIPPER_PAD_FRICTION overrides the pads' friction on both engines (A/B; on Newton also
        # through realm.sim.newton_setup.shared_tuning)
        pad = EngineSettings.from_env().gripper_pad_friction or self.pad_friction
        frictions = {"Body": self.parameters["body_friction"], "Grip": float(pad)}
        _, combine = pad_friction(self.parameters)
        materials = [p for p in prims if p.GetName() in frictions and p.HasAPI(UsdPhysics.MaterialAPI)
                     and p.GetParent().GetName() == "materials" and p.GetParent().GetParent().GetName() in links]
        for material in materials:
            api = UsdPhysics.MaterialAPI(material)
            api.GetStaticFrictionAttr().Set(float(frictions[material.GetName()]))
            api.GetDynamicFrictionAttr().Set(float(frictions[material.GetName()]))
        engine = EngineSettings.from_env()
        if physics != "physx":
            return
        from pxr import PhysxSchema

        for material in materials:
            if combine:
                PhysxSchema.PhysxMaterialAPI.Apply(material).CreateFrictionCombineModeAttr().Set(combine)
        # The give of a real grasp, pads, printed fingers and the object together, as a compliant pad contact
        # (`pad_stiffness` [N/m], `pad_damping` [N s/m]; REALM_GRIPPER_PAD_STIFFNESS / _DAMPING override): a spring force, so a
        # jaw closed past contact squeezes with stiffness x depth up to the servo's torque, the way a real
        # grip loads its rubber. Measurable on the real gripper (squeeze force against the jaw's overshoot).
        stiffness = engine.gripper_pad_stiffness or self.parameters.get("pad_stiffness")
        if stiffness and float(stiffness) > 0:  # REALM_GRIPPER_PAD_STIFFNESS=0 turns it off (A/B)
            k = float(stiffness)
            damping = engine.gripper_pad_damping or self.parameters.get("pad_damping")
            b = float(damping) if damping else 2.0 * np.sqrt(k * 0.05)
            for material in materials:
                if material.GetName() == "Grip":
                    api = PhysxSchema.PhysxMaterialAPI.Apply(material)
                    api.CreateCompliantContactStiffnessAttr().Set(k)
                    api.CreateCompliantContactDampingAttr().Set(b)
                    api.CreateCompliantContactAccelerationSpringAttr().Set(False)
            print(f"gripper {self.name}: compliant pads k {k:.0f} N/m, b {b:.1f} N s/m", flush=True)

    def configure(self, stage, robot_paths, prefixes, group, physics):
        "Author the mimic joints and the collision filter (one ``group(name)``: no contact, but the jaws)."
        # Isaac Lab 3.0.0: sim/spawners/from_files/from_files_cfg.py:238 loads USD physics APIs.
        from itertools import combinations

        from pxr import Usd, UsdPhysics

        from realm.sim.articulation import author_jaw_mimic

        jaws = [set(self.links(prefix)[:2]) for prefix in prefixes]
        for root in robot_paths:
            prims = list(Usd.PrimRange(stage.GetPrimAtPath(root)))
            for a, b in combinations([p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)], 2):
                shared = group(a.GetName())
                if shared is not None and shared == group(b.GetName()) and {a.GetName(), b.GetName()} not in jaws:
                    UsdPhysics.FilteredPairsAPI.Apply(a).CreateFilteredPairsRel().AddTarget(b.GetPath())
            joints = {p.GetName(): p for p in prims if p.IsA(UsdPhysics.Joint)}
            self._materials(prims, prefixes, physics)
            if physics != "physx":
                # Newton reads the PhysX mimic as a MuJoCo joint equality (newton import_usd.py:5037),
                # authored here without PhysxSchema, which Newton's runtime need not provide.
                from pxr import Sdf

                # `pad_margin` [m]: contacts push from this distance out, like a pad's give (Newton's
                # default 0 acts only on touch, so a pad a fraction of a millimetre off would not hold).
                engine = EngineSettings.from_env()
                margin = engine.gripper_pad_margin or self.parameters.get("pad_margin")
                pads = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)
                        and (p.GetAttribute("mjc:condim").Get() if p.HasAttribute("mjc:condim") else 3) == 4]
                if margin:
                    for pad in pads:
                        pad.CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(float(margin))
                    print(f"gripper {self.name}: pad contact margin {float(margin)} m on {len(pads)} colliders", flush=True)
                self._pad_contact(pads, Sdf)
                if not engine.gripper_mimic:
                    print(f"gripper {self.name}: no jaw mimic equality on Newton", flush=True)
                    continue

                for prefix in prefixes:
                    follower, leader = (joints[name] for name in self.joints(prefix))
                    author_jaw_mimic(follower, leader, 1.0, typed=False, axis_attr=False)
                continue
            if physx_jaw_mode() == "free":
                continue
            for prefix in prefixes:
                follower, leader = (joints[name] for name in self.joints(prefix))
                author_jaw_mimic(follower, leader, 1.0, typed=True)  # q_left + q_right = 0

    def _pad_contact(self, pads, sdf) -> int:
        """The hand's own pad contact (realm.robots.pad_materials.pad_contact) on its pad colliders ``pads``, as MuJoCo
        authors a geom's: ``mjc:solref`` / ``mjc:solimp`` and ``mjc:solmix`` claiming the pair (Newton 1.9 imports them,
        and the engine's contact tuning leaves such colliders); ``sdf`` is pxr.Sdf; the count."""
        solref, solimp = pad_materials.pad_contact(self.name)
        if solref is None and solimp is None:
            return 0
        for pad in pads:
            if solref is not None:
                pad.CreateAttribute("mjc:solref", sdf.ValueTypeNames.DoubleArray, custom=False).Set([solref, 1.0])
            if solimp is not None:
                pad.CreateAttribute("mjc:solimp", sdf.ValueTypeNames.DoubleArray, custom=False).Set(
                    [*solimp, 0.5, 2.0])
            pad.CreateAttribute("mjc:solmix", sdf.ValueTypeNames.Double, custom=False).Set(PAD_CONTACT_SOLMIX)
        print(f"gripper {self.name}: pad contact solref {solref} s, solimp {solimp} on {len(pads)} colliders",
              flush=True)
        return len(pads)

    def mount(self, arm):
        "4x4 pose of frame D in the flange link of mount ``arm`` (yam or g1)."
        mount = config()["mounts"][arm]
        position = mount["position"]
        w, x, y, z = mount["quat_wxyz"]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        pose[:3, 3] = position[self.name] if isinstance(position, dict) else position
        return pose

    def hand_points(self):
        "Planning keep-out points in D: both finger hinges, then the mount face centre."
        return np.asarray([self.measured["hinges"][finger] for finger in FINGERS] + [[0.0, 0.0, 0.0]])

    @property
    def image_size(self):
        return tuple(self.parameters["camera"]["size"])

    @property
    def stream(self):
        "The camera's own clock, `{rate_hz, latency}`, or None for a live view (also REALM_CAMERA_STREAM=0)."
        from realm.sim import camera_stream

        return self.parameters["camera"].get("stream") if camera_stream.enabled() else None

    def camera_streams(self, sides):
        return {f"{side}_wrist": self.stream for side in sides} if self.stream else {}

    @property
    def lens(self):
        """The lens at `image_size`: cx, cy; r = fx (t + k1 t^3 + .. + k4 t^9) of the off-axis angle t
        (OpenCV fisheye); its inverse `ftheta` (t as a polynomial a..f of r, as traced); max_fov [rad]."""
        return {key: self.measured["camera"][key] for key in ("fx", "fy", "cx", "cy", "k", "ftheta", "max_fov")}

    def lens_radius(self, theta):
        "The pixel radius at which the lens images a ray `theta` [rad] off its axis (the OpenCV-fisheye law)."
        lens = self.lens
        return lens["fx"] * (theta + sum(k * theta ** (2 * i + 3) for i, k in enumerate(lens["k"])))

    @property
    def circle_fov(self):
        "The full angle [rad] of the lens's image circle: its own `circle_fov_deg`, else the traced field."
        degrees = self.parameters["camera"].get("circle_fov_deg")
        return float(np.radians(degrees)) if degrees else float(self.lens["max_fov"])

    def camera_spec(self, prefix=""):
        "(link, position, rotation wxyz in ROS/OpenCV axes, fx, fy, cx, cy, near, fisheye) on the gripper base."
        pose, lens = self.measured["camera"], self.lens
        return (f"{prefix}grip_base", tuple(pose["position"]), tuple(pose["quat_wxyz"]),
                lens["fx"], lens["fy"], lens["cx"], lens["cy"], self.parameters["camera"]["near"],
                dict(ftheta=tuple(lens["ftheta"]), max_fov=lens["max_fov"], circle_fov=self.circle_fov,
                     photometry=self.parameters["camera"].get("photometry")))

    def wide_view(self, frames):
        """(..., H, W, 3) uint8 wrist frames as a policy reads them (specialist_camera.image.to_image):
        block-averaged to the policy size, rounded half up, zero outside the fisheye disc."""
        view = self.parameters["camera"]["policy"]["wide"]
        frames = np.asarray(frames)
        height, width = frames.shape[-3:-1]
        scale = width // view["size"]
        if height != width or view["size"] * scale != width:
            raise ValueError(f"a {width}x{height} frame does not reduce to {view['size']} square by whole blocks")
        blocks = frames.reshape(*frames.shape[:-3], view["size"], scale, view["size"], scale, 3).astype(np.uint32)
        small = ((blocks.sum(axis=(-4, -2)) + scale * scale // 2) // (scale * scale)).astype(np.uint8)
        offset = np.arange(view["size"]) + 0.5 - view["size"] / 2.0
        small[..., offset[:, None] ** 2 + offset[None, :] ** 2 > (view["mask_radius"] * view["size"]) ** 2, :] = 0
        return small

    @lru_cache(maxsize=None)
    def _zoom_grid(self):
        "Where each zoom pixel samples the wrist frame: (rows, columns) in pixel-centre coordinates."
        view, lens = self.parameters["camera"]["policy"]["zoom"], self.lens
        focal = 0.5 * view["size"] / np.tan(np.radians(0.5 * view["fov_deg"]))
        across = (np.arange(view["size"]) + 0.5 - view["size"] / 2.0) / focal
        x, y = np.meshgrid(across, across)
        slope = np.hypot(x, y)
        theta = np.arctan(slope)
        gain = np.divide(self.lens_radius(theta), slope, out=np.full_like(slope, lens["fx"]), where=slope > 0)
        return lens["cy"] + gain * y - 0.5, lens["cx"] + gain * x - 0.5

    def zoom_view(self, frames):
        "The fingertip pinhole view along the lens axis, bilinear from (..., H, W, 3) uint8 wrist frames."
        frames = np.asarray(frames)
        rows, columns = self._zoom_grid()
        row0 = np.clip(np.floor(rows).astype(int), 0, frames.shape[-3] - 2)
        column0 = np.clip(np.floor(columns).astype(int), 0, frames.shape[-2] - 2)
        wr, wc = (rows - row0)[..., None], (columns - column0)[..., None]
        top = (1 - wc) * frames[..., row0, column0, :] + wc * frames[..., row0, column0 + 1, :]
        bottom = (1 - wc) * frames[..., row0 + 1, column0, :] + wc * frames[..., row0 + 1, column0 + 1, :]
        return np.clip(np.rint((1 - wr) * top + wr * bottom), 0, 255).astype(np.uint8)

    @property
    def provenance(self):
        return dict(gripper=self.name, sha256=self.measured["sha256"], mass=self.measured["mass"]["total"],
                    servo=self.servo, identified=False)


GRIPPERS = {name: Gripper(name) for name in config()["grippers"]}
