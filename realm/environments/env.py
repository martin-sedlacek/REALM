"""The Isaac Lab 3.0 environment (container only): :class:`Env` on PhysX or Newton, driven by episode plans.

The env drives a ``DroidFranka`` and reads through :class:`DroidReader`; :func:`droid_env` builds it."""
# Per step: joint targets, write_data_to_sim(), decimation x sim.step(render=False), scene.update(dt).
# Contact sensors: net_normal_forces_w (E, S, 3), normal_force_matrix_w (E, S, F, 3); camera rgb (N, H, W, 3|4) uint8.

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import torch

from realm.assets.shipped import engine_plan
from realm.assets.twin_assets import require_current_twin_assets
from realm.config.shared import (COLLISION_FORCE_EPS, FALLBACK_IMAGE_HW, SETTLE_S, WARMUP_RENDERS,
                                 settle_steps)
from realm.robots.definition import load_definition
from realm.environments.availability import require_droid_plan_execution
from realm.environments.env_logic import DroidWaveLogic, contact_columns, own_columns
from realm.environments.spec import Observation, ScenePlan
from realm.common.performance import Timings
from realm.robots.droid_franka import DroidFranka
from realm.sim.arrays import N, snapshot_tensors
from realm.sim.camera_rules import (DEPTH, SEGMENTATION, blank_envs, check_blank, mask_labels,
                                    object_masks, post_process, to_uint8)
from realm.sim.contact_topology import partner_order, self_mask
from realm.sim.divergence import Parking, Watch, describe, divergence
from realm.sim.object_usd import content_sha256
from realm.sim.layout import reusable, scene_light_draw
from realm.sim.object_poses import geometry_points
from realm.sim.lights import LightRefused, apply_ambient_light, light_rebinds, light_writes
from realm.sim.relight import relight
from realm.sim.render_products import installed_versions, reset_render_history
from realm.sim.render_schedule import RESET_PASSES, refresh_cameras
from realm.sim.scene_handles import SceneHandles
from realm.sim.step_rules import (run_substeps, substep_plan)
from realm.run.wave import StepResult
from realm.sim.scene_builder import (
    applied_physics,
    apply_initial_state,
    build_scene,
    close_scene,
    lit_entities,
    snapshot_built_state,
    zero_object_velocities,
)

log = logging.getLogger("realm.env")


class Env:
    """One wave of N envs on a built scene (``handles``), stepped at the control rate: ``drive`` maps commands to
    targets and runs the substep control, ``reader`` reads the scene for the scorer and the policy."""

    def __init__(self, handles: SceneHandles, drive, reader, timings, control_hz, origins, limits):
        self.handles = handles
        self.drive = drive
        self.reader = reader
        self.timings = timings
        self.num_envs = handles.num_envs
        self.control_hz = control_hz
        self.dt = handles.control_dt
        #: Env origins (N, 3) and the joint speed divergence bound (N, J), read once (realm.sim.divergence).
        self._origins = origins
        self._joint_vel_limits = limits
        self._parking = Parking(self.num_envs)
        self._blank_streaks: dict = {}
        self._ended = None
        self._hold_q = None
        self.t = 0
        self._clear_faults()
        reader.env = self

    @property
    def plan(self):
        return self.reader.plan

    @property
    def built_plan(self):
        return self.reader.built_plan

    @property
    def preset(self):
        return self.reader.preset

    @property
    def definition(self):
        return self.reader.definition

    @property
    def ee_control(self):
        return self.reader.ee_control

    @property
    def scorer(self):
        return self.reader.scorer

    @property
    def pose_faults(self):
        return self.reader.pose_faults

    @property
    def stage_names(self) -> tuple:
        return self.reader.scorer.flags()[0]

    def rebind(self, plan: ScenePlan):
        return self.reader.rebind(plan)

    def relight(self, plan: ScenePlan):
        return self.reader.relight(plan)

    def object_poses(self):
        return self.reader.object_poses()

    def collision_flags(self, active=None):
        return self.reader.collision_flags(active)

    def collision_read(self, active=None):
        return self.reader.collision_read(active)

    @property
    def states(self) -> list:
        return self.reader.states

    def ee_pose(self, i: int):
        return self.reader.ee_pose(i)

    def contact_pair(self, i: int):
        return self.reader.contact_pair(i)

    def grasping(self, i: int) -> bool:
        return self.reader.grasping(i)

    def placed_on_target(self, i: int) -> bool:
        return self.reader.placed_on_target(i)

    def poses_of(self, i: int) -> dict:
        return self.reader.poses_of(i)

    def stage_done(self, i: int) -> dict:
        return self.reader.stage_done(i)

    def to_robot_frame(self, i: int, pose6):
        return self.reader.to_robot_frame(i, pose6)

    def _clear_faults(self):
        "A new episode: nothing parked, diverged or blank."
        self._parking.clear()
        #: (N,) int8 ``realm.sim.divergence`` reason, kept from the step it was found until the next reset.
        self.divergence = np.zeros(self.num_envs, np.int8)
        self._parked_now = np.zeros(self.num_envs, bool)   # envs parked by the last state read
        #: (N,) envs whose views stayed blank too long this episode (``check_blank``): the wave ends them BLANK_FRAMES.
        self.blank_faults = np.zeros(self.num_envs, bool)
        self._blank_streaks.clear()

    def reset(self):
        "Start a new episode (initial state, settle, first frame); returns the first observation."
        handles = self.handles
        self._ended = None
        self.t = 0
        self._clear_faults()
        q = self._hold_q = self.reader.initial_state()
        self.drive.reset(q)
        self._settle(q, self.reader.settle_s)
        self.reader.after_settle(q)
        self.drive.after_settle()
        self._read()   # the settled state, judged (an env non-finite after the settle is parked at reset)
        if handles.cameras:
            self._capture(RESET_PASSES)   # the scene jumped: converged passes (realm.sim.render_schedule)
        self.reader.scorer.reset()
        return self.reader.observe(True)

    def warmup(self, renders: int = WARMUP_RENDERS, obs=None):
        """``renders`` renders and the robot's warm-up steps (unscored: the scorer restarts after them); ``obs`` is
        returned when there is no warm-up."""
        handles = self.handles
        if handles.cameras:
            for _ in range(renders):
                handles.sim.render()
        commands = self.drive.warmup_actions(self._hold_q)
        for k, actions in enumerate(commands):
            obs = self.step(actions, render=bool(handles.cameras) and k == len(commands) - 1, passes=RESET_PASSES).obs
        if commands:
            self.reader.scorer.reset(self.reader.scorer.snapshot)
        return obs if obs is not None else self.reader.observe(False)

    def step(self, actions, render: bool = False, passes: int = 1, ended=None) -> StepResult:
        """Step with (N, A) ``actions``; ``ended``: (N,) envs already finished, whose frames are not checked.

        Returns (observation or None, (N, K) stages passed, success)."""
        handles, drive = self.handles, self.drive
        self._ended = ended
        targets = drive.action_targets(actions)
        if self._parking.parked.any():
            targets = self._hold_parked(targets)
        drive.command(targets)
        self._physics()
        self.t += 1
        with self.timings.measure("score"):
            progress = self.reader.scorer.update(self._read())
            _, stages = self.reader.scorer.flags()
        # Park envs the read found diverged or non-finite, and forward their poses before any capture.
        if self._parked_now.any():
            self._park()
            handles.sim.forward()   # simulation_context.py:684: kinematics and transforms for rendering, no physics step
        if render and handles.cameras:   # after the read and the park: no physics substep renders
            self._capture(passes)
        with self.timings.measure("observe"):
            obs = self.reader.observe(render)
        return StepResult(obs, stages, progress >= 1.0)

    def close(self):
        "The robot's workers, the reader's references, then DROID's teardown for both: ``close_scene``."
        if self.handles is None:
            return
        self.drive.close()
        self.reader.close()
        close_scene(self.handles.sim)
        self.handles = self._hold_q = None

    def _settle(self, q, seconds):
        "``seconds`` of control steps holding the joint positions ``q``."
        for _ in range(settle_steps(seconds, self.control_hz)):
            self.drive.hold(q)
            self._physics()

    def _physics(self):
        "One control step's physics substeps with the drive's control at each; none renders."
        handles = self.handles
        run_substeps(handles.scene, handles.sim, substep_plan(handles.decimation, handles.dt, False),
                     self.drive.substep_control, timings=self.timings)

    def _capture(self, passes):
        "Render ``passes`` deep, advance the cameras by one control step and take the reader's frames."
        handles = self.handles
        # Isaac Lab 3.0.0: sensors/sensor_base.py:214 update_batch(dt) advances the cameras' timestamps by dt; at update
        # period 0 the data do not depend on it.
        with self.timings.measure("render"):
            refresh_cameras(handles.sim, handles.cameras.values(), passes, self.dt)
            self.reader.frames(self._ended)

    def _read(self):
        "The reader's state read (judged there, :meth:`_judge`); the drive's faults join its pose faults."
        snapshot = self.reader.read()
        faults = self.drive.take_faults()
        if faults is not None:
            self.reader.pose_faults = self.reader.pose_faults | faults
        return snapshot

    def _judge(self, watch: Watch):
        "Judge a raw state read for divergence; an env that faulted or diverged is parked from now on."
        arm = self.handles.arm_joint_ids
        joint_vel, limits = watch.joint_vel[:, arm], self._joint_vel_limits[:, arm]
        reason = divergence(watch.links, self._origins, watch.objects, joint_vel, limits)
        nonfinite = self.pose_faults | ~np.isfinite(watch.joints).all(axis=1)
        self._parked_now = self._parking.observe(watch.arrays, nonfinite | (reason > 0), watch.owners)
        for i in np.flatnonzero(self._parked_now & ~nonfinite):
            self.divergence[i] = reason[i]
            why = describe(reason[i], watch.links, self._origins, joint_vel, limits, i)
            print(f"[realm.environments.env] env {i} diverged ({why}); parked", flush=True)

    def _park(self):
        """Hold every parked env: the robot at its episode-start joints, movable objects at their last good state, all
at rest. Returns (env ids, held joint positions)."""
        # Isaac Lab 3.0.0: base_articulation.py:997/1051 joint writes with env_ids. VERIFY-IN-CONTAINER: other envs
        # untouched.
        handles = self.handles
        ids = torch.as_tensor(np.flatnonzero(self._parking.parked), device=handles.device)
        q = self._hold_q[ids]
        handles.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
        handles.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
        self.reader.park_objects(self._parking, ids, q)
        return ids, q

    def _hold_parked(self, targets):
        "A step's start with parked envs: held (:meth:`_park`), their targets at the held joints."
        ids, q = self._park()
        return self.drive.park(targets, ids, q)


def joint_speed_limits(handles: SceneHandles) -> np.ndarray:
    "(N, J) the robot's joint velocity limits, read once: the joint_speed divergence bound (realm.sim.divergence)."
    return N(handles.robot.data.joint_vel_limits).astype(np.float64)


class DroidReader(DroidWaveLogic):
    """DROID's reads of a wave over the scene ``handles``: initial state, one packed read of robot links, movable
    objects and four contact sensors, the frames, the batched ``Observation``, and rebinding to the next wave's plan."""

    settle_s = SETTLE_S
    env: Env = None

    def __init__(self, handles: SceneHandles, plan: ScenePlan, preset, timings):
        self.handles = handles
        self.plan = plan
        self.built_plan = plan
        self.preset = preset
        self.timings = timings
        self.device = handles.device
        self._built_state = snapshot_built_state(handles)
        self.num_envs = plan.num_envs
        self.definition = handles.definition
        self._origins = handles.env_origins.cpu().numpy().astype(np.float64)
        self._robot_snapshot = None   # (body_pos, body_quat, joint_pos) host copies of the last read
        self._geometry_cache: dict = {}   # prim path -> its geometry points (_scored_geometry)
        self._images: dict = {}
        self._depth: dict = {}
        self._masks: dict = {}
        self.mask_labels = mask_labels(dict.fromkeys(o.name for s in plan.env_specs for o in s.objects))
        self._states: list = []

    def attach(self, plan: ScenePlan, ee_control: bool):
        "The wave's plan and the contact layout, once the robot is built."
        self.ee_control = ee_control
        self._contact_columns = self._main_contact_columns()
        self._bind(plan)
        self._sensor_body_names = list(self.handles.sensors[self.handles.contacts.robot_main_key].body_names or [])
        self._root_sensor_idx = (self._sensor_body_names.index(self.definition.base_link)
                                 if self.definition.base_link in self._sensor_body_names else None)
        self._self_mask = self._build_self_mask()

    def _scored_geometry(self, plan: ScenePlan) -> dict:
        """{(env, name): points} of the main and target objects' spawned prims, cached by prim path across rebinds;
        articulated objects keep their planned box."""
        cache, out = self._geometry_cache, {}
        for env_id, spec in enumerate(plan.env_specs):
            for obj in (spec.main_object(), spec.target_object()):
                handle = None if obj is None else self.handles.env_objects[env_id].get(obj.name)
                if handle is None or handle.articulated:
                    continue
                path = f"{self.handles.scene.env_prim_paths[env_id]}/{handle.key}"
                if path not in cache:
                    # Isaac Lab 3.0.0: interactive_scene.py env_prim_paths / stage. VERIFY-IN-CONTAINER: every env's
                    # object prim (Newton slots included) carries its own prototype's geometry and spawn scale.
                    cache[path] = geometry_points(self.handles.scene.stage, path)
                out[env_id, obj.name] = cache[path]
        return out

    def _bind(self, plan: ScenePlan):
        super()._bind(plan)
        self._own_columns_t = (None if self._own_columns is None
                               else torch.as_tensor(self._own_columns, device=self.handles.device))

    def _main_contact_columns(self):
        """Object name per force column of the main and finger sensors (:func:`contact_columns`)."""
        c = self.handles.contacts
        if len(c.main_names) == 1 or self.preset.physics_family != "newton":
            return contact_columns(c.main_names, c.main_filter_names)
        # Newton orders a world's counterparts by body index (newton sensor_contact.py:241; isaaclab_newton
        # contact_sensor.py:377); the finger sensors filter the same bodies. VERIFY-IN-CONTAINER.
        order = partner_order(self.handles.sensors[c.robot_main_key], c.main_filters)
        return contact_columns(c.main_names, c.main_filter_names, order)

    def rebind(self, plan: ScenePlan):
        """Point the built scene at the next wave's plan (one ``layout.reusable`` accepts against the built plan)."""
        require_droid_plan_execution(plan)
        plan = engine_plan(plan, self.preset.physics_family)
        if not reusable(self.built_plan, plan, light_in_place=self.preset.light_in_place):
            raise ValueError("the new plan needs a different scene; close() and build a new env")
        if scene_light_draw(plan) != scene_light_draw(self.handles.plan):
            self.relight(plan)
        reset_render_history(self.handles.sim, self.handles.cameras, self.preset.renderer, installed_versions())
        self.handles.plan = plan
        if self._built_state is not None:
            self._built_state.restore()
        for env_id, objects in enumerate(self.handles.env_objects):
            for handle in objects.values():
                handle.spec = plan.env_specs[env_id].object(handle.name)
        self._images.clear()
        self._depth.clear()
        self._masks.clear()
        self._bind(plan)

    def relight(self, plan: ScenePlan):
        "Apply ``plan``'s V-LIGHT draw to the kept scene; raises ``LightRefused`` when a built scene cannot take it."
        handles, light = self.handles, scene_light_draw(plan)
        if not light_rebinds(scene_light_draw(handles.plan), light, self.preset.light_in_place):
            raise LightRefused(f"light draw {scene_light_draw(handles.plan)} -> {light} is not one a built scene takes "
                               f"(preset {self.preset.name}: light_in_place={self.preset.light_in_place})")
        writes = light_writes(*(lit_entities(p, self.definition, self.preset) for p in (handles.plan, plan)), plan.num_envs)
        kit = partial(apply_ambient_light, renderer=self.preset.renderer) if handles.cameras else None
        relight(handles.sim, handles.scene.stage, handles.cameras, self.preset.renderer, writes, light, kit_ambient=kit)

    def initial_state(self):
        "Poses and joints from the plan, then the scene's reset; the robot's joint positions."
        q = apply_initial_state(self.handles)
        self.handles.scene.reset()
        self.applied_physics = applied_physics(self.handles)     # the engine's B-HOBJ values (the scene journal's)
        return q

    def after_settle(self, q):
        "Zero velocities after the settle, the buffers written and updated."
        handles = self.handles
        zero_object_velocities(handles)
        handles.scene.write_data_to_sim()
        handles.scene.update(handles.control_dt)

    def read(self):
        "The packed state read, assembled into the states and the scorer's snapshot, and judged."
        with self.timings.measure("snapshot"):
            self.env._judge(self._read_states())
        return self._snapshot

    def observe(self, render: bool = False) -> Observation:
        """The batched Observation from the current buffers (images from the last capture)."""
        handles = self.handles
        render = render and bool(handles.cameras)
        body_pos, body_quat, joint_pos = self._robot_snapshot   # host copies from the last read
        gripper = np.array([self.definition.gripper_fraction(q) for q in joint_pos[:, handles.gripper_joint_id]],
                           dtype=np.float64)
        return Observation(
            base_im=self._image("external_0"),
            base_im_second=self._image("external_1") if self._has_camera("external_1") else None,
            wrist_im=self._image("wrist"),
            joint_pos=joint_pos[:, handles.arm_joint_ids],
            gripper=gripper,
            ee_pos=body_pos[:, handles.ee_body_id] - self._origins,
            ee_quat=self.definition.ee_quat(body_quat[:, handles.ee_body_id]),
            images_fresh=render,
            depth=self._depth or None,
            masks=self._masks or None,
            mask_labels=self.mask_labels if self._masks else None,
        )

    def close(self):
        self._object_reader = None
        self._built_state = None

    def park_objects(self, parking, ids, q):
        "The parked envs' movable objects at their last good root poses (and joints) at rest."
        # Isaac Lab 3.0.0: base_rigid_object.py:185/355 root writes, selected env_ids (as
        # scene_builder.write_object_joints). VERIFY-IN-CONTAINER: other envs untouched.
        handles = self.handles
        for key, (instances, _) in self._park_rows.items():
            rows, pose = parking.held(("pose", key))
            if not len(rows):
                continue
            asset, inst = handles.objects[key], torch.as_tensor(instances[rows], device=handles.device)
            asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose, dtype=torch.float32, device=handles.device),
                                               env_ids=inst)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(rows), 6, device=handles.device),
                                                   env_ids=inst)
            if ("joints", key) in parking.good:
                joints = torch.as_tensor(parking.held(("joints", key))[1], dtype=torch.float32, device=handles.device)
                asset.write_joint_position_to_sim_index(position=joints, env_ids=inst)
                asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints), env_ids=inst)

    def _has_camera(self, name) -> bool:
        return name in self.handles.cameras or name in self._images

    def _image_hw(self, name):
        spec = self.handles.camera_specs.get(name)
        return (int(spec.height), int(spec.width)) if spec is not None else FALLBACK_IMAGE_HW

    def _image(self, name):
        if name in self._images:
            return self._images[name]
        hgt, wid = self._image_hw(name)
        return np.zeros((self.num_envs, hgt, wid, 3), dtype=np.uint8)

    def frames(self, ended=None):
        "Every camera's frame of the capture just made: post-processed, depth / segmentation."
        handles, env = self.handles, self.env
        blank = {}
        for name, camera in handles.cameras.items():
            rgb = camera.data.output["rgb"].torch[..., :3]
            images = np.ascontiguousarray(to_uint8(rgb.detach().cpu().numpy()))
            self._images[name], raw = post_process(images, augs=[spec.image_aug for spec in self.plan.env_specs])
            blank[name] = blank_envs(raw)
            if DEPTH in camera.data.output:
                self._depth[name] = camera.data.output[DEPTH].torch[..., 0].cpu().numpy()
            if SEGMENTATION in camera.data.output:
                self._masks[name] = object_masks(camera.data.output[SEGMENTATION].torch[..., 0].cpu().numpy(),
                                                 camera.data.info[SEGMENTATION]["idToLabels"], self.mask_labels)
        env.blank_faults = env.blank_faults | check_blank(blank, self.preset.renderer, self.num_envs,
                                                          env._blank_streaks, ended, env.t * env.dt)

    def _build_self_mask(self):
        """Mask the diagonal and joint neighbours by explicit sensing/filter names."""
        # Newton reports its own counterpart order (isaaclab_newton contact_sensor.py:377).
        sensor = self.handles.sensors[self.handles.contacts.robot_self_key]
        filters = list(getattr(sensor, "filter_object_names", None) or self.handles.self_filter_names)
        if sorted(filters) != sorted(self.handles.self_filter_names):
            raise RuntimeError(f"self-contact counterparts {filters} differ from the robot bodies "
                               f"{self.handles.self_filter_names}")
        unit = self.definition.self_contact_unit
        edges = set(self.handles.adjacent_link_pairs) | {frozenset((a, b)) for a in unit for b in unit if a != b}
        mask = self_mask(self._sensor_body_names, filters, edges)
        return torch.as_tensor(mask, device=self.handles.device)

    def _contact_tensors(self):
        """Per-env contact scalars from the four sensors, as host numpy arrays."""
        handles = self.handles
        c = handles.contacts
        finger = []
        own = self._own_columns_t                                          # (N, F): each env's own main
        for key in c.finger_keys:
            m = handles.sensors[key].data.normal_force_matrix_w.torch          # (N, 1, F, 3)
            finger.append(own_columns(torch.linalg.norm(m, dim=-1), own).sum(dim=(1, 2)))  # (N,)
        finger = torch.stack(finger, dim=1)                                # (N, 2)

        main_s = handles.sensors[c.robot_main_key]
        main_m = own_columns(torch.linalg.norm(main_s.data.normal_force_matrix_w.torch, dim=-1), own).sum(dim=2)
        net = torch.linalg.norm(main_s.data.net_normal_forces_w.torch, dim=-1)                   # (N, S)
        explained = main_m.clone()
        target_m = None
        if c.robot_target_key is not None:
            target_m = torch.linalg.norm(handles.sensors[c.robot_target_key].data.normal_force_matrix_w.torch,
                                         dim=-1).sum(dim=2)
            explained = explained + target_m
        self_m = torch.linalg.norm(handles.sensors[c.robot_self_key].data.normal_force_matrix_w.torch, dim=-1)  # (N, S, F)
        explained = explained + self_m.sum(dim=2)
        if tuple(self_m.shape[1:]) != tuple(self._self_mask.shape):
            raise RuntimeError(f"self-contact shape {self_m.shape} does not match declared body pairs {self._self_mask.shape}")
        self_contact = (self_m * self._self_mask).amax(dim=(1, 2)) > COLLISION_FORCE_EPS
        residual = net - explained
        if self._root_sensor_idx is not None:
            residual[:, self._root_sensor_idx] = 0.0
        # the robot's force on everything but the task objects: the host thresholds it (env_logic.above, at
        # COLLISION_FORCE_EPS) into the environment flag and keeps it for the report's env_contact_force columns
        env_force = residual.amax(dim=1)
        # One device -> host copy for the per-env scalars (the self flag travels as 0.0 / 1.0).
        columns = [finger, main_m.sum(dim=1, keepdim=True),
                   torch.zeros((main_m.shape[0], 1), device=main_m.device) if target_m is None
                   else target_m.sum(dim=1, keepdim=True),
                   env_force.unsqueeze(1).to(finger.dtype), self_contact.unsqueeze(1).to(finger.dtype)]
        packed = torch.cat(columns, dim=1).cpu().numpy()
        return (packed[:, :2], packed[:, 2], None if target_m is None else packed[:, 3],
                packed[:, 4], packed[:, 5] > 0.5)

    def _read_states(self) -> Watch:
        handles = self.handles
        positions = handles.robot.data.body_link_pos_w.torch
        quaternions = handles.robot.data.body_link_quat_w.torch
        # joint_vel costs no extra simulator query: Isaac Lab refreshes it at every scene.update.
        fields = dict(body_pos=positions, body_quat=quaternions, joint_pos=handles.robot.data.joint_pos.torch,
                      joint_vel=handles.robot.data.joint_vel.torch)
        for key, asset in handles.objects.items():
            spec = handles.layout.prototype(key).spec
            if not spec.fixed_base:
                # Isaac Lab 3.0.0: base_rigid_object_data.py:679; base_articulation_data.py:1358.
                # VERIFY-IN-CONTAINER: same root frame/quaternion order in the packed snapshot.
                fields["pose", key] = asset.data.root_pose_w.torch
            if spec.is_articulated:
                fields["joints", key] = asset.data.joint_pos.torch
        with self.timings.measure("snapshot_transfer"):
            snapshot = snapshot_tensors(fields, dtype=np.float64)
        with self.timings.measure("snapshot_contacts"):
            contacts = self._contact_tensors()
        return self._assemble_states(snapshot, contacts)


def droid_env(plan: ScenePlan, preset, cameras, device: str = "cuda:0", perf=(), full_res=False,
              timings=None) -> Env:
    "DROID's wave of ``plan`` on ``preset``: the Franka (``DroidFranka``) read by :class:`DroidReader`."
    require_droid_plan_execution(plan)
    require_current_twin_assets(plan, content_hash=content_sha256)   # a stale prepared twin file, by name
    # On PhysX registry stand-ins spawn as their shipped SimReady packages, with the same world geometry.
    plan = engine_plan(plan, preset.physics_family)
    defn = load_definition(plan.env_specs[0].robot.definition)
    preset = preset.with_control_hz(defn.control_hz)
    timings = Timings.from_perf(perf) if timings is None else timings
    handles = build_scene(plan, preset, cameras, device, full_res=full_res)
    reader = DroidReader(handles, plan, preset, timings)
    drive = DroidFranka(handles, plan.env_specs[0].robot, plan.num_envs, timings, torch)
    env = Env(handles, drive, reader, timings, defn.control_hz, reader._origins, joint_speed_limits(handles))
    reader.attach(plan, drive.ee_control)
    return env
