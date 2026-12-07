"""The Isaac Lab 3.0 environment (container only): one env class, :class:`Env`, for every robot on PhysX or Newton,
driven by recorded episode plans. Its reset / warm-up / step / read / capture / park / close skeleton is one; what
differs comes from the robot it drives (``realm.robots.manipulator.Manipulator``: ``DroidFranka``, ``JointDrive``),
its reader (:class:`DroidReader` over ``scene_builder.DroidScene``'s handles, :class:`SharedReader` over
``bimanual.scene.SharedScene``'s). One order for both (d2b, A47.1): DROID's.
Built by :func:`droid_env` (``realm.eval``) and :func:`shared_env` (``realm.shared_eval``)."""
# Per step: joint targets, write_data_to_sim(), decimation x sim.step(render=False), scene.update(dt).
# Isaac Lab 3.0.0 (SCRATCH/refs/IsaacLab/source): base_articulation.py:1641 set_joint_position_target_index;
# interactive_scene.py:440 write_data_to_sim, :457 update; simulation_context.py:724 step, :750 render;
# base_articulation_data.py:777/1177/1190/964 body_link_pose_w / pos_w / quat_w / joint_pos;
# base_rigid_object_data.py:685/691 root_pos_w / root_quat_w; base_contact_sensor_data.py:79/104 net_normal_forces_w
# (E,S,3), normal_force_matrix_w (E,S,F,3); camera_data.py:97 data.output["rgb"] (N,H,W,3|4) uint8.

from __future__ import annotations

import logging
from functools import partial
import os

import numpy as np
import torch

from realm.assets.shipped import engine_plan
from realm.assets.twin_assets import require_current_twin_assets
from realm.config.shared import (COLLISION_FORCE_EPS, CONTACT_FORCE_EPS, CONTROL_HZ, SETTLE_S, WARMUP_RENDERS,
                                 spawn_drop_m, settle_steps)
from realm.environments import predicates as P
from realm.environments.availability import require_droid_plan_execution
from realm.environments.env_logic import FALLBACK_IMAGE_HW, DroidWaveLogic, contact_columns, own_columns
from realm.environments.interior import box_interior, interior_of
from realm.environments.shared_reader import LazyReads, lazy_extras, wave_facts
from realm.environments.shared_scoring import (SUCCESS_SENSOR_KEY, ObjectFacts, PourFacts, RobotFacts, SharedSnapshot,
                                                 shared_scorer)
from realm.environments.ladder import WaveScorer
from realm.environments.shared_plan import SharedPlan
from realm.environments.spec import Observation, ScenePlan
from realm.performance import Timings
from realm.robots.droid_franka import DroidFranka
from realm.robots.joint_drive import JointDrive
from realm.sim import solvers
from realm.sim.arrays import N, T, snapshot_tensors
from realm.sim.shared_scene import WaveRequest, wave_setup
from realm.sim.shared_scene import build_scene as build_shared_scene
from realm.sim.shared_scene import lit_entities as shared_lit_entities
from realm.sim.camera_rules import (DEPTH, SEGMENTATION, blank_envs, check_blank, check_views, mask_labels,
                                    object_masks)
from realm.sim.camera_stream import phase
from realm.sim.contact_topology import partner_order, self_mask
from realm.sim.divergence import ROWS_DROPPED, Parking, Watch, describe, divergence
from realm.sim.image_post import post_process, to_uint8
from realm.sim.object_usd import content_sha256
from realm.sim.layout import reusable, scene_light_draw
from realm.sim.object_poses import geometry_points
from realm.sim.lights import LightRefused, apply_ambient_light, light_rebinds, light_writes
from realm.sim.relight import relight
from realm.sim.render_products import installed_versions, reset_render_history
from realm.sim.head_rig import HeadRig
from realm.sim.render_schedule import RESET_PASSES, refresh_cameras
from realm.sim.scene_handles import SceneHandles
from realm.sim.scene_plan import spawn_lifts
from realm.sim.step_rules import (initial_root_poses, placed_root_pose, reset_settle_s, run_substeps, start_rows,
                                  substep_plan, wave_light)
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
    ``score`` / ``render`` / ``observe``, both robots. The reader's names read through the env:
    ``rebind``, ``object_poses``, ``collision_flags``, ``pose_faults``, ``scorer``, DROID's per-env reads and states, the
    shared robots' expert surface (TaskEnv's attribute names, A19.4)."""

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
        # period 0 the data do not depend on it. VERIFY-IN-CONTAINER (A47.1): shared-robot frames identical with dt.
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
    """What the env's skeleton asks of a robot's reader besides its reads (``DroidReader``, ``SharedReader``); the
    defaults are the hooks one of them leaves empty."""

    env: Env = None
    #: The provider's work before each substep's control (shared: the pose cache dropped, the belt driven).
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
        """The main and target objects' points per env, read from each env's spawned prim (``geometry_points``, the
        shared engine's own read; cached by prim path across rebinds, which keep the built prims). An articulated
        object keeps its planned box, as on the shared engine."""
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


def target_interior(obj):
    """A built target's ``interior.Interior``: a twin's measured map (its DROID object spec), else its own box."""
    if obj.twin is not None and obj.twin.spec.extent is not None:
        return interior_of(obj.twin.spec)
    return box_interior(2 * np.asarray(obj.half_extents, float))


def scorer_for(handles: SceneHandles) -> WaveScorer:
    "The wave's scorer over the built scene's objects and contact columns."
    wave = handles.wave
    objects = handles.task_objects
    target = next((o["name"] for o in wave.spec["objects"] if o["role"] == "target"), None)
    interiors = (None if target not in objects else (target_interior(objects[target]),) * wave.num_envs)
    return shared_scorer(wave.spec, wave_facts(wave.spec, RobotFacts.of(wave.robot), ObjectFacts(
        wave.num_envs, articulated={name: obj.articulated for name, obj in objects.items()},
        contact_cols=handles.contact_cols, main_contact_n_target=handles.main_contact_n_target,
        table_top_z=wave.table_top_z, origin_z=handles.origins[:, 2], pour=PourFacts.of(handles.fluid),
        box_frames={name: (tuple(obj.centre_offset), tuple((obj.articulated or {}).get("root_quat", (1., 0, 0, 0))))
                    for name, obj in objects.items()},
        target_interiors=interiors)), timings=wave.timings)


class SharedReader(Reader):
    """The shared robots' reads of a wave over ``bimanual.scene.SharedScene``'s handles: the defaults and the
    plan's application point at reset, the tracked hand links, joints, object poses and per-link contacts the scorer
    reads, the frames at each capture, the observation (``{"state", "images", "prompt"}``), and the expert's attribute
    surface (A19.4)."""

    def __init__(self, handles: SceneHandles, scorer: WaveScorer):
        wave = handles.wave
        self.robot, self.knobs = wave.robot, wave.knobs
        self.control_hz, self.physics_hz, self.decimation = wave.control_hz, wave.physics_hz, wave.decimation
        self.plan, self.spec, self.backend = wave.plan, wave.spec, wave.backend
        self.start_override, self.num_envs = wave.start_override, wave.num_envs
        self.head_rig, self.rig_faults = HeadRig(), None   # rig_faults: (N,) at this episode's reset, V-VIEW only
        self.cameras, self.T_base_torso = wave.cameras, wave.T_base_torso
        self.table_z_in_torso, self.table_top_z, self.floor_z = wave.table_z_in_torso, wave.table_top_z, wave.floor_z
        self.device, self.head_stereo = wave.device, wave.head_stereo
        self.sim, self.scene, self.origins = handles.sim, handles.scene, handles.origins
        self.room_names, self.background = handles.room_names, handles.background
        self.light, self._lit_entities = wave_light(self.plan), partial(shared_lit_entities, wave)
        self._camera_sensors, self.streams, self.mask_labels = handles.cameras, handles.streams, handles.mask_labels
        self.objects, self.placeholders = handles.task_objects, handles.placeholders
        self.contact_cols, self.hand_links = handles.contact_cols, handles.hand_links
        self.main_contact_n_target = handles.main_contact_n_target
        self.poses, self.physics, self.fluid = handles.poses, handles.physics, handles.fluid
        self.art, self.joint_names, self.joint_layout = handles.robot, handles.joint_names, handles.joint_layout
        self._arm_ids, self._finger_ids = handles.arm_joint_ids, handles.finger_joint_ids
        #: {side: the hand's finger joint indices, ``Manipulator.finger_joints`` order}: the scorer's closure term.
        self.finger_ids = {side: [self.joint_names.index(j) for j in self.robot.finger_joints[side]]
                           for side in self.robot.sides}
        self.tracked_hand_ids = handles.tracked_hand_ids
        self._contact_order, self._contact_forces = handles.contact_order, handles.contact_forces
        self.collisions = handles.collisions
        self.scorer = scorer
        self._images, self.depth, self.masks = {}, {}, {}   # the last capture's frames (``frames``)

    def object_pose(self, name):
        return self.poses.object_pose(name)

    @property
    def pose_faults(self):
        """(N,) envs whose last object or hand pose read was unusable (``ObjectPoses.pose_faults``), or whose
head-camera pose was at this episode's reset (``HeadRig.place``)."""
        reset = self.rig_faults
        return self.poses.pose_faults if reset is None else self.poses.pose_faults | reset

    def object_aabb(self, name, pose=None):
        return self.poses.object_aabb(name, pose)

    def joint_pos(self, name, joint):
        return self.poses.joint_pos(name, joint)

    def cache_object_poses(self, extra=None):
        return self.poses.cache_object_poses(extra)

    def _invalidate_object_cache(self):
        self.poses.invalidate()

    @property
    def plan(self) -> dict:
        "The wave's plan as journalled; ``shared_plan`` is the same plan typed."
        return self._plan

    @plan.setter
    def plan(self, plan: dict):
        self._plan = plan
        self.shared_plan = SharedPlan.from_dict(plan)

    def rebind(self, plan: dict):
        """The kept scene runs the next wave's ``plan`` (same spec, size and room: ``shared_eval._run_waves``); another
        V-LIGHT draw is written in place first (:meth:`relight`)."""
        light = wave_light(plan)
        if light != self.light:
            self.relight(light)
        self.plan = plan

    def relight(self, light):
        """The light draw ``light`` on the kept scene: the light values its build would author, written to the stage
        and the renderer (``realm.sim.relight``), then the renderer's history restarted as a fresh build starts it.
        Raises ``LightRefused`` / ``RebindRefused`` when it cannot: the caller builds the wave fresh."""
        if not light_rebinds(self.light, light, self.backend.light_in_place):
            raise LightRefused(f"light draw {self.light} -> {light} is not one a built scene takes in place "
                               f"({self.backend.physics} + {self.backend.renderer}: "
                               f"light_in_place={self.backend.light_in_place})")
        writes = light_writes(self._lit_entities(self.light), self._lit_entities(light), self.num_envs)
        relight(self.sim, self.scene.stage, self._camera_sensors, self.backend.renderer, writes, light)
        reset_render_history(self.sim, self._camera_sensors, self.backend.renderer, installed_versions())
        self.light = light

    @property
    def settle_s(self) -> float:
        return reset_settle_s(self.spec.get("scene"))

    def before_substep(self):
        "The scene's own substep work: the pose cache dropped, the belt driven."
        self._invalidate_object_cache()
        if self.physics.belt is not None:
            self.physics.belt_drive()

    def after_physics(self):
        self._invalidate_object_cache()

    def contact_forces(self, key):
        "A contact sensor's (N, S, F, 3) normal force matrix with partner columns in configured order."
        return self._contact_forces(key)

    def read(self):
        "What the scorer reads this control step (judged in ``score_snapshot``)."
        with self.scorer.timings.measure("score_snapshot"):
            return self.score_snapshot()

    def score_snapshot(self) -> SharedSnapshot:
        "What the scorer reads this control step (``WaveScorer.update``)."
        # Isaac Lab 3.0.0: sensors/contact_sensor/base_contact_sensor_data.py:79/104.
        # VERIFY-IN-CONTAINER: filtered normal forces with nested articulated links.
        r = self.scorer.facts
        # Isaac Lab 3.0.0: base_articulation_data.py:964/1412. VERIFY-IN-CONTAINER.
        # joint_vel: no new simulator query; Isaac Lab 3.0.0 refreshes it at every scene.update
        # (isaaclab_physx/assets/articulation/articulation_data.py:143 -> joint_acc :1196; isaaclab_newton
        # articulation_data.py:1074 is the simulator's own array). It rides in the one packed transfer.
        snapshot = self.cache_object_poses({
            ("robot", "hands"): T(self.art.data.body_pos_w)[:, self.tracked_hand_ids],
            ("robot", "joints"): self.art.data.joint_pos,
            ("robot", "joint_vel"): self.art.data.joint_vel,
            **self._object_joint_fields(),
        })
        self.poses.joint_snapshot = snapshot["robot", "joints"]
        self.poses.pose_faults |= ~np.isfinite(snapshot["robot", "hands"]).all(axis=(1, 2))
        env = np.arange(self.num_envs)
        self.env._judge(Watch(snapshot["robot", "hands"], [(snapshot[name][:, :3], env) for name in self.objects],
                              snapshot["robot", "joint_vel"], snapshot["robot", "joints"],
                              self._parking_arrays(snapshot)))
        main_pose = main_box = target_pose = target_box = main_contact = None
        if r.main:
            main_pose = self.object_pose(r.main)
            if r.reads_main_box:
                main_box = self.object_aabb(r.main)
        if r.target:
            target_pose = self.object_pose(r.target)
            if r.reads_target_box:
                target_box = self.object_aabb(r.target)
        links = [ln for side in self.hand_links.values() for ln in side]
        forces = N(torch.stack([self.contact_forces(f"contact_{ln}") for ln in links]))
        flags = P.contact(np.linalg.norm(forces[:, :, 0], axis=-1), CONTACT_FORCE_EPS)
        if "contact_main" in self.scene.keys():
            f = N(self.contact_forces("contact_main"))
            main_contact = P.contact(np.linalg.norm(f[:, 0], axis=-1), CONTACT_FORCE_EPS)
        fluid_counts = self.fluid.counts() if self.fluid is not None else None
        hinge_q = self.joint_pos(r.artic, r.hinge["joint"]) if r.hinge else None
        toggle_q = self.joint_pos(r.artic, r.toggle["joint"]) if r.toggle else None
        body_pos = snapshot["robot", "hands"]
        fingers, offset = {}, 0
        for side, side_links in self.hand_links.items():
            fingers[side] = [body_pos[:, offset+k] for k in range(len(side_links[:2]))]
            offset += len(side_links[:2])
        poses, boxes = lazy_extras(r, self.object_pose, self.object_aabb, main_pose, target_pose)
        joints = snapshot["robot", "joints"]
        return SharedSnapshot(t=self.env.t, contact={ln: flags[k] for k, ln in enumerate(links)}, fingers=fingers,
                              main_pose=main_pose, main_box=main_box, target_pose=target_pose, target_box=target_box,
                              main_contact=main_contact, fluid_counts=fluid_counts, hinge_q=hinge_q,
                              toggle_q=toggle_q, poses=poses, boxes=boxes, supports=self.success_supports(),
                              finger_q={side: joints[:, ids] for side, ids in self.finger_ids.items()})

    def success_supports(self):
        "{object: (N,) its own contact sensor touches its ``rubric.success`` target} (``WaveFacts.success_sensors``)."
        return {name: P.contact(np.linalg.norm(N(self.contact_forces(SUCCESS_SENSOR_KEY.format(name)))[:, 0], axis=-1),
                                CONTACT_FORCE_EPS).any(axis=-1) for name in self.scorer.facts.success_sensors}

    def _object_joint_fields(self) -> dict:
        """The articulated objects' joint positions for the packed read: ``{("joints", name): (N, J)}``."""
        # Isaac Lab 3.0.0: base_articulation_data.py:964 joint_pos. VERIFY-IN-CONTAINER: one packed transfer.
        return {("joints", name): self.scene[info.key].data.joint_pos
                for name, info in self.objects.items() if info.is_articulation}

    def _parking_arrays(self, snapshot) -> dict:
        "What parking keeps of a read: every object's root pose, an articulated object's joint positions."
        arrays = {name: snapshot[name] for name in self.objects}
        arrays.update({key: snapshot[key] for key in self._object_joint_fields()})
        return arrays

    def park_objects(self, parking, ids, q):
        """The parked envs' objects at their last good state at rest: root poses, and an articulated object's joint
        positions (DROID's ``park_objects``), with zero velocities."""
        # Isaac Lab 3.0.0: base_rigid_object.py:185/355, base_articulation.py:997/1051 with env_ids.
        # VERIFY-IN-CONTAINER: other envs untouched.
        for name, info in self.objects.items():
            obj = self.scene[info.key]
            pose = torch.as_tensor(parking.held(name)[1], dtype=q.dtype, device=q.device)
            obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=q.device), env_ids=ids)
            if info.is_articulation:
                joints = torch.as_tensor(parking.held(("joints", name))[1], dtype=q.dtype, device=q.device)
                obj.write_joint_position_to_sim_index(position=joints, env_ids=ids)
                obj.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joints), env_ids=ids)
        self._invalidate_object_cache()

    def reference(self) -> SharedSnapshot:
        """What the scorer keeps at reset: the main object's pose, the hinge position and the pour's counts; the other
        objects' poses are read only when kept (a ``rubric.success`` ``rise``)."""
        r = self.scorer.facts
        return SharedSnapshot(main_pose=self.object_pose(r.main) if r.main else None,
                              poses=LazyReads(r.extra_poses, self.object_pose),
                              main_box=self.object_aabb(r.main) if r.main and r.reads_main_box else None,
                              hinge_q=self.joint_pos(r.artic, r.hinge["joint"]) if r.hinge else None,
                              fluid_counts=self.fluid.counts() if self.fluid is not None else None)

    def policy_state(self):
        positions = self.poses.joint_snapshot if self.poses.joint_snapshot is not None else N(self.art.data.joint_pos)
        return self.joint_layout.state(positions)

    def frames(self, ended=None):
        """Every camera's frame of the capture just made (``Env._capture``): cropped and post-processed, depth /
        segmentation, the streams' delivery, the blank check."""
        env = self.env
        out, raw = {}, {}
        self.depth, self.masks = {}, {}
        augs = ([episode.extra["image_aug"] for episode in self.shared_plan.episodes]
                if self.shared_plan.perturbation == "V-AUG" else ())
        for k, sensor in self._camera_sensors.items():  # captured by refresh_cameras (step / reset)
            data = sensor.data
            if DEPTH in data.output:
                self.depth[k] = N(self.robot.crop(k, T(data.output[DEPTH]))[..., 0])
                if k in self.robot.camera_outside:  # no light outside a fisheye's circle
                    self.depth[k] = np.where(self.robot.camera_outside[k], 0.0, self.depth[k])
            if SEGMENTATION in data.output:
                ids = N(self.robot.crop(k, T(data.output[SEGMENTATION]))[..., 0])
                self.masks[k] = object_masks(ids, data.info[SEGMENTATION]["idToLabels"], self.mask_labels)
            # Crop calibrated overscan and alpha before the owned host transfer.
            out[k], raw[k] = post_process(
                N(self.robot.crop(k, T(data.output["rgb"]))[..., :3]), self.robot.camera_outside.get(k),
                self.robot.camera_photometry.get(k), self._look_gain(k), augs)
        for k, stream in self.streams.items():  # the camera's own clock and latency
            stream.deliver_into(env.t, k, rgb=out, depth=self.depth, masks=self.masks)
        env.blank_faults = env.blank_faults | check_views(raw, self.backend.renderer, streaks=env._blank_streaks,
                                                          ended=ended, t=env.t / self.control_hz)
        self._images = out

    def _look_gain(self, key):
        "``BIMAN_LOOK=real``: camera ``key``'s per-channel exposure / white balance; None otherwise."
        if self.knobs.look != "real":
            return None
        return self.knobs.look_gain_head if key.startswith("head") else self.knobs.look_gain_wrist

    def observe(self, render: bool = True):
        """``{"state", "images", "prompt"}`` (and depth / masks), the frames of the last capture; None when not
        ``render``."""
        if not render:
            return None
        out = {"state": self.policy_state(), "images": dict(self._images), "prompt": list(self.prompts)}
        if self.depth:
            out["depth"] = self.depth
        if self.masks:
            out.update(masks=self.masks, mask_labels=self.mask_labels)
        return out

    def initial_state(self):
        """The scene's reset, then the reset's one application point before the settle: every object at its plan's
        pose (a moved object at its episode's resting pose), the plan's physics edits, the pour from where its
        source is planned and, for V-VIEW, the head rig."""
        self._invalidate_object_cache()
        self.scene.reset()
        self.env.drive.delay.reset(self._start_rows())
        placed = self._placed()
        q = self._write_defaults(placed)
        self.physics.apply_plan(self.shared_plan)
        if self.fluid is not None:  # the water starts where its bottle is planned
            self.fluid.reset(*self._fluid_start(placed))
        self.rig_faults = None
        if self.shared_plan.perturbation == "V-VIEW":
            self.rig_faults = self.head_rig.place(self.scene, self.origins, self.shared_plan.episodes)
        return q

    def _write_defaults(self, placed):
        """Every object at its plan's pose (a moved object at its episode's, ``_placed``; else as spawned, a twin's at
        its planned pose), the robot at its start; the reset's one application point, before the settle."""
        # Isaac Lab 3.0.0: base_articulation.py:997/1051; base_rigid_object.py:185/355.
        # VERIFY-IN-CONTAINER: indexed writes on rigid and articulated props.
        lifts = {}
        if self.shared_plan.twin:
            lifts = spawn_lifts([obj.twin.spec for obj in self.objects.values()],
                                spawn_drop_m(self.backend.family))
        origins = N(self.scene.env_origins)
        for name, info in self.objects.items():
            obj = self.scene[info.key]
            default = T(obj.data.default_root_pose)
            pose = initial_root_poses(N(default), info.twin.initial_pose if info.twin else None, lifts.get(name, 0.0),
                                      origins, placed.get(name))
            obj.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose, device=default.device))
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(T(obj.data.default_root_vel)))
            if info.is_articulation:
                jp = T(obj.data.default_joint_pos)
                obj.write_joint_position_to_sim_index(position=jp)
                obj.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp))
        q = self.env.drive.joint_targets(self._start_rows())
        self.art.write_joint_position_to_sim_index(position=q)
        self.art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.art.set_joint_position_target_index(target=q)
        self.scene.write_data_to_sim()
        return q

    def _placed(self):
        "{object: [env-local root pose (7,) or None per env]} of the objects this wave's episodes move (VB-POSE, V-SC)."
        placed = {}
        for i, episode in enumerate(self.shared_plan.episodes):
            for name, record in episode.poses.items():
                info = self.objects[name]
                root_quat = (info.articulated or {}).get("root_quat", (1.0, 0.0, 0.0, 0.0))
                placed.setdefault(name, [None] * self.num_envs)[i] = placed_root_pose(
                    record, self.T_base_torso, self.table_z_in_torso, info.centre_offset, root_quat)
        return placed

    def _fluid_start(self, placed):
        "The pour source's pose (env-local position, wxyz) when an episode moves it, else () (its spawn pose)."
        rows = placed.get(self.fluid.source)
        if rows is None:
            return ()
        pose = np.array(N(T(self.scene[self.objects[self.fluid.source].key].data.default_root_pose)), float)
        pose[:, :3] -= N(self.scene.env_origins)
        for i, row in enumerate(rows):
            if row is not None:
                pose[i] = row
        return pose[:, :3], pose[:, [6, 3, 4, 5]]

    def _start_rows(self):
        return start_rows(getattr(self, "start_override", None), self.robot.start_canonical(), self.num_envs)

    def after_settle(self, q):
        "Twins: zero velocities; the episodes' prompts; the poses forwarded."
        if self.shared_plan.twin:
            self._zero_object_velocities()
        self.prompts = [episode.prompt for episode in self.shared_plan.episodes]
        self.sim.forward()  # poses written above reach the renderer (Isaac Lab's own reset does this)

    def start_streams(self):
        for key, stream in self.streams.items():
            stream.phases = np.array([phase(episode.run_id, key) for episode in self.shared_plan.episodes])

    def _zero_object_velocities(self):
        """Zero every movable object's root velocity at the end of a twin's reset settle, as DROID does."""
        # Isaac Lab 3.0.0: base_rigid_object.py:355, base_articulation.py:1051.
        for info in self.objects.values():
            if info.twin.spec.fixed_base:
                continue
            obj = self.scene[info.key]
            obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros_like(T(obj.data.default_root_vel)))
        self.scene.write_data_to_sim()

    def close(self):
        self.scorer = None
        self.collisions = None
        self.fluid = None
        self.art = None
        self.physics = None
        self._camera_sensors.clear()
        self._contact_order.clear()
        self.scene = None
        self.sim = None

    def object_poses(self):
        "[{object: (position, quat xyzw)} per env] from the live scene, world frame."
        poses = {name: self.object_pose(name) for name in self.objects}
        return [{name: (pos[i], quat[i][[1, 2, 3, 0]]) for name, (pos, quat) in poses.items()}
                for i in range(self.num_envs)]

    def collision_flags(self, active=None):
        "(N, 2) robot self / environment contact this step; None without collision sensors."
        return None if self.collisions is None else np.stack(self.collisions.flags(), axis=1)

    def collision_read(self, active=None):
        """((N, 2) :meth:`collision_flags`, (N,) the force [N] behind the environment flag) this step, from one
        sensor read; None without collision sensors."""
        if self.collisions is None:
            return None
        self_flags, env_flags, env_force = self.collisions.read()
        return np.stack((self_flags, env_flags), axis=1), np.asarray(env_force, float)


def shared_env(spec, robot="G1D", **options) -> Env:
    "A shared-suite robot's wave of ``spec``; ``options``: the other fields of ``bimanual.scene.WaveRequest``."
    wave = wave_setup(WaveRequest(spec, robot, **options), os.environ)
    h = build_shared_scene(wave)
    reader = SharedReader(h, scorer_for(h))
    limits = joint_speed_limits(h)
    # a robot whose canonical actions are not joint targets names its own drive
    drive_class = getattr(wave.robot, "drive_class", None) or JointDrive
    drive = drive_class(h, wave.backend.slews_targets, wave.physics_hz, limits, torch)
    return Env(h, drive, reader, wave.timings, wave.control_hz, h.origins, limits)
