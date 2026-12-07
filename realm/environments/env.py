"""The Isaac Lab 3.0 environment (container only): one env class, :class:`Env`, on PhysX or Newton, driven by recorded
episode plans. Its reset / warm-up / step / read / capture / park / close skeleton is one; the robot it drives is a
``realm.robots.manipulator.Manipulator`` (``DroidFranka``), its reader :class:`DroidReader` over
``scene_builder.DroidScene``'s handles. Built by :func:`droid_env` (``realm.eval``)."""
# Per step: joint targets, write_data_to_sim(), decimation x sim.step(render=False), scene.update(dt).
# Isaac Lab 3.0.0 (SCRATCH/refs/IsaacLab/source): base_articulation.py:1641 set_joint_position_target_index;
# interactive_scene.py:440 write_data_to_sim, :457 update; simulation_context.py:724 step, :750 render;
# base_articulation_data.py:777/1177/1190/964 body_link_pose_w / pos_w / quat_w / joint_pos;
# base_rigid_object_data.py:685/691 root_pos_w / root_quat_w; base_contact_sensor_data.py:79/104 net_normal_forces_w
# (E,S,3), normal_force_matrix_w (E,S,F,3); camera_data.py:97 data.output["rgb"] (N,H,W,3|4) uint8.

from __future__ import annotations

import logging
from functools import partial

import numpy as np
import torch

from realm.assets.shipped import engine_plan
from realm.assets.twin_assets import require_current_twin_assets
from realm.config.shared import (COLLISION_FORCE_EPS, CONTROL_HZ, SETTLE_S, WARMUP_RENDERS,
                                 settle_steps)
from realm.environments.availability import require_droid_plan_execution
from realm.environments.env_logic import FALLBACK_IMAGE_HW, DroidWaveLogic, contact_columns, own_columns
from realm.environments.spec import Observation, ScenePlan
from realm.performance import Timings
from realm.robots.droid_franka import DroidFranka
from realm.sim import solvers
from realm.sim.arrays import N, snapshot_tensors
from realm.sim.camera_rules import (DEPTH, SEGMENTATION, blank_envs, check_blank, mask_labels,
                                    object_masks)
from realm.sim.contact_topology import partner_order, self_mask
from realm.sim.divergence import ROWS_DROPPED, Parking, Watch, describe, divergence
from realm.sim.image_post import post_process, to_uint8
from realm.sim.object_usd import content_sha256
from realm.sim.layout import reusable, scene_light_draw
from realm.sim.object_poses import geometry_points
from realm.sim.lights import LightRefused, apply_ambient_light, light_rebinds, light_writes
from realm.sim.relight import relight
from realm.sim.render_products import installed_versions, reset_render_history
from realm.sim.render_schedule import RESET_PASSES, refresh_cameras
from realm.sim.scene_handles import SceneHandles
from realm.sim.step_rules import (run_substeps, substep_plan)
from realm.wave import StepResult
from realm.sim.scene_builder import (
    applied_physics,
    apply_initial_state,
    build_scene,
    close_scene,
    lit_entities,
    restore_built_state,
    snapshot_built_state,
    zero_object_velocities,
)

log = logging.getLogger("realm.env")


class Env:
    """One wave of N envs on a built scene (``h``), stepped at the robot's control rate: the ``drive`` (a
    ``Manipulator``) maps commands to targets and runs the substep control, the ``reader`` reads the scene for the
    scorer and the policy. Timed per substep as ``control`` / ``physics`` (the speed gate's buckets) and per step as
    ``score`` / ``render`` / ``observe``. The reader's names read through the env:
    ``rebind``, ``object_poses``, ``collision_flags``, ``pose_faults``, ``scorer``, DROID's per-env reads and states."""

    def __init__(self, h: SceneHandles, drive, reader, timings, control_hz, origins, limits):
        self.h, self.drive, self.reader, self.timings = h, drive, reader, timings
        self.num_envs, self.control_hz, self.dt = h.num_envs, control_hz, h.control_dt
        #: Env origins (N, 3) and the joint speed divergence bound (N, J), read once (realm.sim.divergence).
        self._origins, self._joint_vel_limits = origins, limits
        self._parking = Parking(self.num_envs)
        self._blank_streaks: dict = {}
        self._ended = self._hold_q = None
        self.t = 0
        self._clear_faults()
        reader.env = self

    def __getattr__(self, name):
        reader = self.__dict__.get("reader")
        if reader is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(reader, name)

    @property
    def stage_names(self) -> tuple:
        return self.reader.scorer.flags()[0]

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
        """A new episode: the reader's initial state, the settle holding its joints, the first frame; the first
        observation."""
        h = self.h
        self._ended, self.t = None, 0
        self._clear_faults()
        q = self._hold_q = self.reader.initial_state()
        self.drive.reset(q)
        self._settle(q, self.reader.settle_s)
        self.reader.after_settle(q)
        self.drive.after_settle()
        self._read()   # the settled state, judged (an env non-finite after the settle is parked at reset)
        self.reader.start_streams()
        if h.cameras:
            self._capture(RESET_PASSES)   # the scene jumped: converged passes (realm.sim.render_schedule)
        self.reader.scorer.reset(self.reader.reference())
        return self.reader.observe(True)

    def warmup(self, renders: int = WARMUP_RENDERS, obs=None):
        """``renders`` renders, the robot's warm-up steps, then the episode's start (the warm-up is not scored: the
        scorer starts on the state the policy first observes). ``obs``: the observation when there is no warm-up."""
        h = self.h
        if h.cameras:
            for _ in range(renders):
                h.sim.render()
        commands = self.drive.warmup_actions(self._hold_q)
        for k, actions in enumerate(commands):
            obs = self.step(actions, render=bool(h.cameras) and k == len(commands) - 1, passes=RESET_PASSES).obs
        if commands:
            self.reader.scorer.reset(self.reader.scorer.snapshot)
        return obs if obs is not None else self.reader.observe(False)

    def step(self, actions, render: bool = False, passes: int = 1, ended=None) -> StepResult:
        """``actions``: (N, A) the drive's commands; ``ended``: (N,) envs the wave has finished, held or blown, whose
        frames are not checked. The observation (None when the reader shows none unrendered), the (N, K) stages
        passed, success."""
        h, drive = self.h, self.drive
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
        # An env the read finds diverged or non-finite is parked in this step (it has ended: its row is fixed here),
        # and its poses forwarded, so they reach the renderer before any later capture.
        if self._parked_now.any():
            self._park()
            h.sim.forward()   # simulation_context.py:684: kinematics and transforms for rendering, no physics step
        if render and h.cameras:   # after the read and the park: no physics substep renders
            self._capture(passes)
        with self.timings.measure("observe"):
            obs = self.reader.observe(render)
        return StepResult(obs, stages, progress >= 1.0)

    def close(self):
        "The robot's workers, the reader's references, then DROID's teardown for both (A37.9): ``close_scene``."
        if self.h is None:
            return
        self.drive.close()
        self.reader.close()
        close_scene(self.h.sim)
        self.h = self._hold_q = None

    def _settle(self, q, seconds):
        "``seconds`` of control steps holding the joint positions ``q``."
        for _ in range(settle_steps(seconds, self.control_hz)):
            self.drive.hold(q)
            self._physics()

    def _physics(self):
        """One control step's physics substeps, the drive's control at every one (realm.sim.step_rules.run_substeps);
        none renders (the capture follows the read, :meth:`step`)."""
        h = self.h
        run_substeps(h.scene, h.sim, substep_plan(h.decimation, h.dt, False), self.drive.substep_control,
                     before=self.reader.before_substep, timings=self.timings)
        self.reader.after_physics()

    def _capture(self, passes):
        """Render ``passes`` deep and capture every camera (realm.sim.render_schedule), the cameras' clock advanced by
        the control step; the reader's frames taken there, inside the ``render`` time (the observation reads them)."""
        h = self.h
        # Isaac Lab 3.0.0: sensors/sensor_base.py:214 update_batch(dt) advances the cameras' timestamps by dt; at update
        # period 0 the data do not depend on it.
        with self.timings.measure("render"):
            refresh_cameras(h.sim, h.cameras.values(), passes, self.dt)
            self.reader.frames(self._ended)

    def _read(self):
        "The reader's state read (judged there, :meth:`_judge`); the drive's faults join its pose faults."
        snapshot = self.reader.read()
        faults = self.drive.take_faults()
        if faults is not None:
            self.reader.pose_faults = self.reader.pose_faults | faults
        return snapshot

    def _judge(self, watch: Watch):
        """Divergence of a raw state read (the reader's robot links, its movable objects, the arm joint velocities)
        and the parking record: an env that faulted (``pose_faults``, non-finite joints) or diverged is parked from
        now on."""
        arm = self.h.arm_joint_ids
        joint_vel, limits = watch.joint_vel[:, arm], self._joint_vel_limits[:, arm]
        reason = divergence(watch.links, self._origins, watch.objects, joint_vel, limits)
        dropped = solvers.world_overflow(len(reason))
        if dropped is not None:
            reason[(reason == 0) & dropped] = ROWS_DROPPED
        nonfinite = self.pose_faults | ~np.isfinite(watch.joints).all(axis=1)
        self._parked_now = self._parking.observe(watch.arrays, nonfinite | (reason > 0), watch.owners)
        for i in np.flatnonzero(self._parked_now & ~nonfinite):
            self.divergence[i] = reason[i]
            why = describe(reason[i], watch.links, self._origins, joint_vel, limits, i)
            print(f"[realm.environments.env] env {i} diverged ({why}); parked", flush=True)

    def _park(self):
        """Hold every parked env (``realm.sim.divergence.Parking``): the robot at its episode-start joints at rest,
the movable objects at their last good state at rest (the reader's). Returns (env ids, held joint positions)."""
        # Isaac Lab 3.0.0: base_articulation.py:997/1051 joint writes with env_ids. VERIFY-IN-CONTAINER: other envs
        # untouched.
        h = self.h
        ids = torch.as_tensor(np.flatnonzero(self._parking.parked), device=h.device)
        q = self._hold_q[ids]
        h.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
        h.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
        self.reader.park_objects(self._parking, ids, q)
        return ids, q

    def _hold_parked(self, targets):
        "A step's start with parked envs: held (:meth:`_park`), their targets at the held joints."
        ids, q = self._park()
        return self.drive.park(targets, ids, q)


def joint_speed_limits(h: SceneHandles) -> np.ndarray:
    "(N, J) the robot's joint velocity limits, read once: the joint_speed divergence bound (realm.sim.divergence)."
    return N(h.robot.data.joint_vel_limits).astype(np.float64)


class Reader:
    """What the env's skeleton asks of a robot's reader besides its reads (``DroidReader``); the defaults are the hooks
    a reader may leave empty."""

    env: Env = None
    #: The provider's work before each substep's control (None: none).
    before_substep = None

    def after_physics(self):
        "After a control step's physics substeps (settle steps included)."

    def reference(self):
        "What the scorer keeps at reset; None: captured at the episode's start (the warm-up's end)."
        return None

    def start_streams(self):
        "At the first observation, after the reset settle: start the camera streams' clocks (none by default)."


class DroidReader(DroidWaveLogic, Reader):
    """DROID's reads of a wave over ``scene_builder.DroidScene``'s handles ``h``: the plan's initial state, every
    robot link, the movable objects and four contact sensors in one packed read (``DroidWaveLogic`` assembles it),
    the frames, the batched ``Observation``, and the rebind of the built scene to the next wave's plan."""

    settle_s = SETTLE_S

    def __init__(self, h: SceneHandles, plan: ScenePlan, preset, timings):
        self.h, self.plan, self.built_plan, self.preset, self.timings = h, plan, plan, preset, timings
        self.device = h.device
        self._built_state = snapshot_built_state(h)
        self.num_envs = plan.num_envs
        self.definition = h.definition
        self._origins = h.env_origins.cpu().numpy().astype(np.float64)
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
        self._sensor_body_names = list(self.h.sensors[self.h.contacts.robot_main_key].body_names or [])
        self._root_sensor_idx = (self._sensor_body_names.index(self.definition.base_link)
                                 if self.definition.base_link in self._sensor_body_names else None)
        self._self_mask = self._build_self_mask()

    def _scored_geometry(self, plan: ScenePlan) -> dict:
        """The main and target objects' points per env, read from each env's spawned prim (``geometry_points``; cached
        by prim path across rebinds, which keep the built prims). An articulated object keeps its planned box."""
        cache, out = self._geometry_cache, {}
        for env_id, spec in enumerate(plan.env_specs):
            for obj in (spec.main_object(), spec.target_object()):
                handle = None if obj is None else self.h.env_objects[env_id].get(obj.name)
                if handle is None or handle.articulated:
                    continue
                path = f"{self.h.scene.env_prim_paths[env_id]}/{handle.key}"
                if path not in cache:
                    # Isaac Lab 3.0.0: interactive_scene.py env_prim_paths / stage. VERIFY-IN-CONTAINER: every env's
                    # object prim (Newton slots included) carries its own prototype's geometry and spawn scale.
                    cache[path] = geometry_points(self.h.scene.stage, path)
                out[env_id, obj.name] = cache[path]
        return out

    def _bind(self, plan: ScenePlan):
        super()._bind(plan)
        self._own_columns_t = (None if self._own_columns is None
                               else torch.as_tensor(self._own_columns, device=self.h.device))

    def _main_contact_columns(self):
        """Object name per force column of the main and finger sensors (:func:`contact_columns`)."""
        c = self.h.contacts
        if len(c.main_names) == 1 or self.preset.physics_family != "newton":
            return contact_columns(c.main_names, c.main_filter_names)
        # Newton orders a world's counterparts by body index (newton sensor_contact.py:241; isaaclab_newton
        # contact_sensor.py:377); the finger sensors filter the same bodies. VERIFY-IN-CONTAINER.
        order = partner_order(self.h.sensors[c.robot_main_key], c.main_filters)
        return contact_columns(c.main_names, c.main_filter_names, order)

    def rebind(self, plan: ScenePlan):
        """Point the built scene at the next wave's plan (one ``layout.reusable`` accepts against the built plan)."""
        require_droid_plan_execution(plan)
        plan = engine_plan(plan, self.preset.physics_family)
        if not reusable(self.built_plan, plan, light_in_place=self.preset.light_in_place):
            raise ValueError("the new plan needs a different scene; close() and build a new env")
        if scene_light_draw(plan) != scene_light_draw(self.h.plan):
            self.relight(plan)
        reset_render_history(self.h.sim, self.h.cameras, self.preset.renderer, installed_versions())
        self.h.plan = plan
        restore_built_state(self.h, self._built_state)
        for env_id, handles in enumerate(self.h.env_objects):
            for handle in handles.values():
                handle.spec = plan.env_specs[env_id].object(handle.name)
        self._images.clear()
        self._depth.clear()
        self._masks.clear()
        self._bind(plan)

    def relight(self, plan: ScenePlan):
        """``plan``'s light draw (V-LIGHT) on the kept scene: the light values its build would author, written to the
        stage, Kit's ambient term and the renderer (``realm.sim.relight``). Raises ``RebindRefused`` when it cannot."""
        h, light = self.h, scene_light_draw(plan)
        if not light_rebinds(scene_light_draw(h.plan), light, self.preset.light_in_place):
            raise LightRefused(f"light draw {scene_light_draw(h.plan)} -> {light} is not one a built scene takes "
                               f"(preset {self.preset.name}: light_in_place={self.preset.light_in_place})")
        writes = light_writes(*(lit_entities(p, self.definition, self.preset) for p in (h.plan, plan)), plan.num_envs)
        kit = partial(apply_ambient_light, renderer=self.preset.renderer) if h.cameras else None
        relight(h.sim, h.scene.stage, h.cameras, self.preset.renderer, writes, light, kit_ambient=kit)

    def initial_state(self):
        "Poses and joints from the plan, then the scene's reset; the robot's joint positions."
        q = apply_initial_state(self.h)
        self.h.scene.reset()
        self.applied_physics = applied_physics(self.h)     # the engine's B-HOBJ values (the scene journal's)
        return q

    def after_settle(self, q):
        "Zero velocities after the settle, the buffers written and updated."
        h = self.h
        zero_object_velocities(h)
        h.scene.write_data_to_sim()
        h.scene.update(h.control_dt)

    def read(self):
        "The packed state read, assembled into the states and the scorer's snapshot, and judged."
        with self.timings.measure("snapshot"):
            self.env._judge(self._read_states())
        return self._snapshot

    def observe(self, render: bool = False) -> Observation:
        """The batched Observation from the current buffers (images from the last capture)."""
        h = self.h
        render = render and bool(h.cameras)
        body_pos, body_quat, joint_pos = self._robot_snapshot   # host copies from the last read
        gripper = np.array([self.definition.gripper_fraction(q) for q in joint_pos[:, h.gripper_joint_id]],
                           dtype=np.float64)
        return Observation(
            base_im=self._image("external_0"),
            base_im_second=self._image("external_1") if self._has_camera("external_1") else None,
            wrist_im=self._image("wrist"),
            joint_pos=joint_pos[:, h.arm_joint_ids],
            gripper=gripper,
            ee_pos=body_pos[:, h.ee_body_id] - self._origins,
            ee_quat=self.definition.ee_quat(body_quat[:, h.ee_body_id]),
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
        h = self.h
        for key, (instances, _) in self._park_rows.items():
            rows, pose = parking.held(("pose", key))
            if not len(rows):
                continue
            asset, inst = h.objects[key], torch.as_tensor(instances[rows], device=h.device)
            asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose, dtype=torch.float32, device=h.device),
                                               env_ids=inst)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(rows), 6, device=h.device),
                                                   env_ids=inst)
            if ("joints", key) in parking.good:
                joints = torch.as_tensor(parking.held(("joints", key))[1], dtype=torch.float32, device=h.device)
                asset.write_joint_position_to_sim_index(position=joints, env_ids=inst)
                asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints), env_ids=inst)

    def _has_camera(self, name) -> bool:
        return name in self.h.cameras or name in self._images

    def _image_hw(self, name):
        spec = self.h.camera_specs.get(name)
        return (int(spec.height), int(spec.width)) if spec is not None else FALLBACK_IMAGE_HW

    def _image(self, name):
        if name in self._images:
            return self._images[name]
        hgt, wid = self._image_hw(name)
        return np.zeros((self.num_envs, hgt, wid, 3), dtype=np.uint8)

    def frames(self, ended=None):
        "Every camera's frame of the capture just made: post-processed, depth / segmentation."
        h, env = self.h, self.env
        blank = {}
        for name, camera in h.cameras.items():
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
        sensor = self.h.sensors[self.h.contacts.robot_self_key]
        filters = list(getattr(sensor, "filter_object_names", None) or self.h.self_filter_names)
        if sorted(filters) != sorted(self.h.self_filter_names):
            raise RuntimeError(f"self-contact counterparts {filters} differ from the robot bodies "
                               f"{self.h.self_filter_names}")
        unit = self.definition.self_contact_unit
        edges = set(self.h.adjacent_link_pairs) | {frozenset((a, b)) for a in unit for b in unit if a != b}
        mask = self_mask(self._sensor_body_names, filters, edges)
        return torch.as_tensor(mask, device=self.h.device)

    def _contact_tensors(self):
        """Per-env contact scalars from the four sensors, as host numpy arrays."""
        h = self.h
        c = h.contacts
        finger = []
        own = self._own_columns_t                                          # (N, F): each env's own main
        for key in c.finger_keys:
            m = h.sensors[key].data.normal_force_matrix_w.torch          # (N, 1, F, 3)
            finger.append(own_columns(torch.linalg.norm(m, dim=-1), own).sum(dim=(1, 2)))  # (N,)
        finger = torch.stack(finger, dim=1)                                # (N, 2)

        main_s = h.sensors[c.robot_main_key]
        main_m = own_columns(torch.linalg.norm(main_s.data.normal_force_matrix_w.torch, dim=-1), own).sum(dim=2)
        net = torch.linalg.norm(main_s.data.net_normal_forces_w.torch, dim=-1)                   # (N, S)
        explained = main_m.clone()
        target_m = None
        if c.robot_target_key is not None:
            target_m = torch.linalg.norm(h.sensors[c.robot_target_key].data.normal_force_matrix_w.torch,
                                         dim=-1).sum(dim=2)
            explained = explained + target_m
        self_m = torch.linalg.norm(h.sensors[c.robot_self_key].data.normal_force_matrix_w.torch, dim=-1)  # (N, S, F)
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
        h = self.h
        positions = h.robot.data.body_link_pos_w.torch
        quaternions = h.robot.data.body_link_quat_w.torch
        # joint_vel: no new simulator query. DroidController reads it every substep, and Isaac Lab 3.0.0 refreshes it
        # at every scene.update (isaaclab_physx/assets/articulation/articulation_data.py:143 -> joint_acc :1196;
        # isaaclab_newton articulation_data.py:1074 returns the simulator's own array); it rides in the one packed
        # transfer below (realm.sim.divergence).
        fields = dict(body_pos=positions, body_quat=quaternions, joint_pos=h.robot.data.joint_pos.torch,
                      joint_vel=h.robot.data.joint_vel.torch)
        for key, asset in h.objects.items():
            spec = h.layout.prototype(key).spec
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
    timings = Timings.from_perf(perf) if timings is None else timings
    h = build_scene(plan, preset, cameras, device, full_res=full_res)
    reader = DroidReader(h, plan, preset, timings)
    drive = DroidFranka(h, plan.env_specs[0].robot, plan.num_envs, timings, torch)
    env = Env(h, drive, reader, timings, CONTROL_HZ, reader._origins, joint_speed_limits(h))
    reader.attach(plan, drive.ee_control)
    return env
