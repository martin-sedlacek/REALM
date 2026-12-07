"""The handheld pair as a shared-suite robot plugin (:class:`realm.robots.manipulator.SharedSuiteRobot`).

``ROBOTS`` holds one profile per device spec in the tree (``realm/config/robots/handheld/<device>/spec.yaml``; the
fake ``_example`` never), registered in ``realm.robots.manipulators`` like every shared robot, so the DROID cut
leaves them out with the shared engine. The simulator side (USD, articulation config, collision filters) is
``realm.sim.handheld_usd`` / ``realm.sim.handheld_cfg``, reached by name when a scene is built.
"""
from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Optional

import numpy as np

from realm import plan_math as pm
from realm.config.engine import NEWTON_SUBSTEPS
from realm.robots.handheld import body
from realm.robots.handheld.controller import drive_gains
from realm.robots.handheld.drive import HandheldDrive
from realm.robots.handheld.frames import SIDES, chain_joint_names, tcp_joints
from realm.robots.handheld.jaw import JawModel
from realm.robots.handheld.lens import render_plan
from realm.robots.handheld.spec import DEFAULTS_FILE, EXAMPLE_DEVICE, PHYSICS_HZ, list_devices, load_spec
from realm.robots.manipulator import IDENTITY_QUAT_XYZW, SharedSuiteRobot
from realm.sim.camera_rules import OBSERVATION_SIZES

FAMILY = "handheld"
#: The canonical action per side: six chain joint values, then the opening fraction.
SIDE_DIM = 7
SIM_MODULES = ("realm.sim.handheld_cfg",)


def _wxyz(quat_xyzw) -> tuple:
    x, y, z, w = (float(v) for v in quat_xyzw)
    return (w, x, y, z)


@dataclass
class HandheldRobot(SharedSuiteRobot):
    """A pair of free-floating handheld grippers of one device spec (``device``; ``spec_root`` overrides the spec
    directory, for tests; ``units``: {side: unit serial} whose own calibration each hand takes, None: the spec's
    ``default_units``)."""
    device: str = EXAMPLE_DEVICE
    spec_root: Optional[Path] = None
    units: Optional[dict] = None
    family = FAMILY
    physics_hz = PHYSICS_HZ
    sides = SIDES
    gripper_indices = (SIDE_DIM - 1, 2 * SIDE_DIM - 1)
    action_dim = 2 * SIDE_DIM
    drive_class = HandheldDrive
    #: realm/config/robots/handheld/pad_materials.yaml (the tactile gel is not modelled: engine default friction)
    pad_hand = "handheld"
    #: The twins' VB-POSE envelope (x_min, x_max, half width in y) in front of the torso: an operator's forearm reach
    #: in front of the chest (no arm kinematics bounds it).
    twin_workspace = (0.15, 0.60, 0.50)

    # --- the spec ---------------------------------------------------------------------------------------------------

    @cached_property
    def spec(self):
        return load_spec(self.device, self.spec_root, self.units)

    @cached_property
    def jaw(self) -> JawModel:
        return JawModel(self.spec)

    @property
    def key(self):
        return self.spec.profile

    @property
    def name(self):
        return self.spec.profile

    @property
    def model(self):
        return f"handheld_{self.spec.device}"

    @property
    def control_hz(self):
        return self.spec.embodiment.control_hz

    @property
    def usd_path(self):
        "The USD the simulator side authors from the spec (``realm.sim.handheld_usd``), named by the spec's digest."
        return str(Path("handheld") / f"{self.model}_{self.spec_digest[:12]}.usda")

    @cached_property
    def spec_digest(self) -> str:
        "The spec file's, with the defaults file when the spec takes values from it (the USD's masses follow it)."
        digest = hashlib.sha256(Path(self.spec.source_path).read_bytes())
        if self.spec.defaulted:
            digest.update(Path(self.spec.source_path).parent.parent.joinpath(DEFAULTS_FILE).read_bytes())
        return digest.hexdigest()

    @property
    def provenance(self):
        gains = drive_gains(self.spec)
        return dict(controller="handheld pose reference + implicit chain drives", device=self.spec.device,
                    spec_sha256=self.spec_digest, natural_freq_hz=[self.spec.controller.position.natural_freq_hz,
                                                                   self.spec.controller.rotation.natural_freq_hz],
                    stiffness=[round(v, 6) for v in gains.stiffness], damping=[round(v, 6) for v in gains.damping],
                    jaw_force_limit_n=self.spec.jaw.force_limit_n, squeeze_offset_m=self.spec.jaw.squeeze_offset_m,
                    units=dict(self.spec.units), defaulted=list(self.spec.defaulted),
                    defaults_status=self.spec.defaults_status, head_camera=self._head_provenance(), identified=False)

    def _head_provenance(self):
        "The head camera as recorded in a plan: its source, and for a REALM choice its mount, FOV and size."
        head = self.spec.embodiment.head_camera
        if head is None:
            return None
        out = dict(source=head.source, status=head.status, size=list(head.size))
        if head.source == "realm_choice":
            out.update(mount=head.mount, hfov_deg=head.hfov_deg, position=[round(float(v), 6) for v in head.pose.position],
                       quat_xyzw=[round(float(v), 6) for v in head.pose.quat_xyzw])
        return out

    # --- joints -----------------------------------------------------------------------------------------------------

    @property
    def arm_joints(self):
        return {s: chain_joint_names(s) for s in self.sides}

    @property
    def finger_joints(self):
        jaw = self.spec.jaw.joints
        return {s: [body.link_name(s, jaw["left"].name), body.link_name(s, jaw["right"].name)] for s in self.sides}

    def _finger_q(self, opening):
        q = self.jaw.joint_targets(opening)
        return (float(q["left"]), float(q["right"]))

    @property
    def finger_open_positions(self):
        return {s: self._finger_q(self.jaw.stroke) for s in self.sides}

    @property
    def finger_closed_positions(self):
        return {s: self._finger_q(self.jaw.min_opening) for s in self.sides}

    @property
    def hand_links(self):
        "Per side: the two pad links (the grasp's), then the base link."
        pads = list(self.spec.jaw.pad_links)
        return {s: [body.link_name(s, p) for p in pads] + [body.link_name(s, self.spec.base_link)] for s in self.sides}

    # --- planning ---------------------------------------------------------------------------------------------------

    def start_pose(self, side) -> np.ndarray:
        "REALM TCP of ``side`` at reset, 4x4 in the torso frame."
        return self.spec.embodiment.start[side].matrix()

    def start_canonical(self):
        out = []
        for side in self.sides:
            out += [*tcp_joints(self.start_pose(side)), float(self.jaw.fraction(self.spec.embodiment.start_opening_m))]
        return np.asarray(out, float)

    def canonical_to_joint_targets(self, action):
        "{joint: target} of a canonical vector: the chain values, the fingers at the opening's jaw-map values."
        action = np.asarray(action, float)
        out = {}
        for k, side in enumerate(self.sides):
            column = self.gripper_indices[k]
            out.update(zip(self.arm_joints[side], action[column - 6: column]))
            q = self.jaw.joint_targets(self.jaw.from_fraction(action[column]))
            out.update(zip(self.finger_joints[side], (float(q["left"]), float(q["right"]))))
        return out

    def planning_hand_positions(self):
        out = []
        for side in self.sides:
            points = body.hand_points(self.spec, side)
            pose = self.start_pose(side)
            out += [pm.matmul(pose[:3, :3], p) + pose[:3, 3] for p in points]
        return out

    def torso_in_base(self):
        out = np.eye(4)
        out[:3, 3] = self.spec.embodiment.torso_position
        return out

    def table_z_in_torso(self):
        return self.spec.embodiment.table_height_m - float(self.spec.embodiment.torso_position[2])

    def reset_root_pose(self):
        return (0.0, 0.0, 0.0), IDENTITY_QUAT_XYZW

    def occupancy_model(self) -> dict:
        "The pair's boxes for the planner, from the spec (``realm.robots.handheld.body.occupancy_model``)."
        return body.occupancy_model(self.spec)

    # --- simulator side (container) ---------------------------------------------------------------------------------

    def _sim(self):
        return importlib.import_module(SIM_MODULES[0])

    def articulation_cfg(self, prim_path="{ENV_REGEX_NS}/Robot"):
        return self._sim().articulation_cfg(self, prim_path)

    def configure_articulation(self, stage, robot_paths):
        self._sim().configure_articulation(self, stage, robot_paths)

    @property
    def solver_dt(self) -> float:
        "The MuJoCo-Warp step the finger stiffness is capped for (the substep count is both engines')."
        return 1.0 / (self.physics_hz * NEWTON_SUBSTEPS)

    # --- cameras ----------------------------------------------------------------------------------------------------

    @cached_property
    def render_plans(self) -> dict:
        "{side: realm.robots.handheld.lens.RenderPlan} of each wrist camera."
        plans = {}
        for side in self.sides:
            camera = self.spec.wrist_camera[side]
            plan = render_plan(camera.lens, camera.size)
            if plan.kind == "remap" and tuple(plan.render_size) in OBSERVATION_SIZES:
                raise ValueError(f"{self.key}: the {side} wrist proxy {plan.render_size} is an observation preset")
            plans[side] = plan
        return plans

    @property
    def image_sizes(self):
        out = {f"{s}_wrist": tuple(self.render_plans[s].render_size) for s in self.sides}
        head = self.spec.embodiment.head_camera
        if head is not None:
            out["head_left"] = tuple(head.size)
        return out

    @property
    def camera_streams(self):
        return {f"{s}_wrist": self.spec.wrist_camera[s].stream for s in self.sides if self.spec.wrist_camera[s].stream}

    def camera_specs(self, width=640, height=480, head_stereo=False):
        """{key: (link, position, rotation wxyz (ROS axes), fx, fy, cx, cy, near[, fisheye])}: each wrist camera on its
        base link at the render plan's optics (the f-theta proxy or lens as ``fisheye``), the head camera on the root
        at the torso."""
        out = {}
        for side in self.sides:
            camera, plan = self.spec.wrist_camera[side], self.render_plans[side]
            link = body.link_name(side, self.spec.base_link)
            pose = (link, tuple(camera.mount.position), _wxyz(camera.mount.quat_xyzw))
            if plan.proxy == "pinhole":
                out[f"{side}_wrist"] = (*pose, plan.f, plan.f, plan.cx, plan.cy, camera.near_m)
                continue
            lens = camera.lens
            out[f"{side}_wrist"] = (*pose, lens.fx, lens.fy, plan.cx, plan.cy, camera.near_m,
                                    dict(ftheta=tuple(plan.ftheta), max_fov=plan.max_fov_rad,
                                         circle_fov=plan.circle_fov_rad, photometry=None))
        head = self.spec.embodiment.head_camera
        if head is not None:
            position = np.asarray(head.pose.position) + np.asarray(self.spec.embodiment.torso_position)
            out["head_left"] = (body.ROOT_LINK, tuple(float(v) for v in position), _wxyz(head.pose.quat_xyzw),
                                head.fx, head.fy, head.cx, head.cy, head.near_m)
        return out

    def camera_cfgs(self, robot_prim="{ENV_REGEX_NS}/Robot", width=640, height=480, renderer_cfg=None,
                    head_stereo=False, data_types=("rgb",)):
        "The shared cameras; a remapped wrist's image circle is its calibrated field (the remap blanks the rest)."
        cams = super().camera_cfgs(robot_prim, width, height, renderer_cfg, head_stereo, data_types)
        for side, plan in self.render_plans.items():
            if plan.kind == "remap":
                self.camera_outside[f"{side}_wrist"] = plan.remap.outside
        return cams

    def crop(self, key, img):
        "The shared crop; a remapped wrist camera's proxy frame resampled to the recorded lens and size."
        img = super().crop(key, img)
        side = key[: -len("_wrist")] if key.endswith("_wrist") else None
        plan = self.render_plans.get(side) if side else None
        if plan is None or plan.kind != "remap":
            return img
        return plan.remap(img.detach().cpu().numpy() if hasattr(img, "detach") else np.asarray(img))


def _factory(device):
    return lambda knobs=None, device=device: HandheldRobot(knobs=knobs, device=device)


def profiles(root: Optional[Path] = None) -> dict:
    "{profile: factory} of every device spec under ``root`` (the tree's by default; never the fake example)."
    return {load_spec(device, root).profile: _factory(device) for device in list_devices(root)}


ROBOTS = profiles()

