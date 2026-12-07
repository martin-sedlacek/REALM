"""Steel's ``NewtonManager`` (Isaac Lab main #8940's ``SteelSolver`` on the Isaac Lab 3.0.0 manager API).

Selected by ``SteelSolverCfg.class_type`` (``realm.sim.newton_steel``); see that module for the options and why.
"""
from __future__ import annotations

import numpy as np
import warp as wp
from isaaclab.utils import configclass
from isaaclab_newton.physics import NewtonCfg, NewtonCollisionPipelineCfg, NewtonManager
from isaaclab_newton.physics.newton_manager_cfg import NewtonSolverCfg
from newton import GeoType, JointType
from newton.solvers import SolverMuJoCo, SolverSteel

from realm.sim import newton_pad_friction, presets, solver_overflow
from realm.sim.newton_steel import (STEEL_GRIPPER_VELOCITY_LIMIT, STEEL_OPTIONS, STEEL_PAD_TORSION_RADIUS,
                                    free_bodies_per_world, free_body_rows, gripper_dofs, gripper_joints,
                                    overflow_counters, pad_box, set_steel_active)
from realm.sim.steel_gravity import SteelGravityCompensation
from realm.sim.steel_settings import SteelSettings


def steel_solver_cfg_class():
    """``SteelSolverCfg``: Isaac Lab main's (#8940) fields with REALM's values, dispatching to
    ``realm.sim.steel_manager.NewtonSteelManager`` (built lazily: only the container has Isaac Lab)."""
    @configclass
    class SteelSolverCfg(NewtonSolverCfg):
        class_type: type | str = "realm.sim.steel_manager:NewtonSteelManager"
        solver_type: str = "steel"
        iterations: int = STEEL_OPTIONS["iterations"]
        baumgarte: float = STEEL_OPTIONS["baumgarte"]
        enable_joint_limits: bool = STEEL_OPTIONS["enable_joint_limits"]
        enable_joint_velocity_limits: bool = STEEL_OPTIONS["enable_joint_velocity_limits"]
        enable_joint_friction: bool = STEEL_OPTIONS["enable_joint_friction"]
        drive_mode: str = STEEL_OPTIONS["drive_mode"]
        articulation_constraint_max: int = STEEL_OPTIONS["articulation_constraint_max"]
        free_body_constraint_max: int = STEEL_OPTIONS["free_body_constraint_max"]
        row_watermark: bool = STEEL_OPTIONS["row_watermark"]
        warn_constraint_overflow: bool = STEEL_OPTIONS["warn_constraint_overflow"]
        friction_anchor_beta: float | None = STEEL_OPTIONS["friction_anchor_beta"]
        contact_warmstart: bool = STEEL_OPTIONS["contact_warmstart"]
        contact_torsion_device: bool = STEEL_OPTIONS["contact_torsion_device"]
        friction_combine: str = STEEL_OPTIONS["friction_combine"]
        restitution_combine: str = STEEL_OPTIONS["restitution_combine"]

    return SteelSolverCfg


def newton_steel_cfg(deterministic: bool = False, num_substeps: int = 1, max_triangle_pairs: int | None = None,
                     collision_decimation: int = 0, **_ignored):
    """``NewtonCfg`` running Steel with Newton's collision pipeline; the same substeps / contact refresh / triangle
    buffer as the MuJoCo-Warp preset (``realm.sim.newton_cfg.newton_mjwarp_cfg``)."""
    collision = {}
    if max_triangle_pairs is not None:
        collision["collision_cfg"] = NewtonCollisionPipelineCfg(max_triangle_pairs=int(max_triangle_pairs))
    return NewtonCfg(solver_cfg=steel_solver_cfg_class()(), num_substeps=num_substeps,
                     collision_decimation=int(collision_decimation), debug_mode=False,
                     deterministic=deterministic, **collision)


#: The registry builder's config entry for a Newton backend that takes its fields as given (the shared engine).
newton_cfg = newton_steel_cfg


def physics_substeps() -> int:
    "Steel's own substeps per physics tick (``REALM_STEEL_SUBSTEPS``), not MuJoCo-Warp's per-robot ones."
    return SteelSettings.from_env().steel_substeps


def droid_physics_cfg(preset, deterministic: bool, num_envs: int, settings):
    """The ``steel`` preset's ``NewtonCfg`` for DROID (``realm.sim.presets.build_physics_cfg``): DROID's Newton fields
    with Steel's substeps and the contact refresh at that rate."""
    substeps = physics_substeps()
    fields = presets.droid_newton_fields(preset.physics_dt, num_envs, settings)
    fields.update(num_substeps=substeps, collision_decimation=presets.newton_collision_decimation(
        1.0 / preset.physics_dt, substeps, settings=settings))
    return newton_steel_cfg(deterministic, **fields)



@wp.kernel
def _set_limit(dofs: wp.array(dtype=wp.int32), value: float, limit: wp.array(dtype=wp.float32)):
    limit[dofs[wp.tid()]] = value


class NewtonSteelManager(NewtonManager):
    """:class:`NewtonManager` for Steel (Isaac Lab main's ``SteelSolver`` on the 3.0.0 manager API).

    Registers MuJoCo's builder attributes too, so ``mjc:gravcomp`` (REALM's gravity-free robot links) reaches
    the model and selects the articulations :class:`SteelGravityCompensation` holds up.
    """

    _builder_attribute_solvers = (SolverSteel, SolverMuJoCo)
    _gravity = None
    _base_joint_f = None
    _observables = None
    _gripper_dofs = None

    @classmethod
    def _validate_deterministic_solver_cfg(cls, solver_cfg, deterministic_mode) -> None:
        "Steel supports RUN_TO_RUN (its ``deterministic`` option); 3.0.0's check knows only its own solvers."

    @classmethod
    def _build_solver(cls, model, solver_cfg) -> None:
        overrides = dict(SteelSettings.from_env().steel_overrides)
        pad_radius = float(overrides.pop("pad_torsion_radius", STEEL_PAD_TORSION_RADIUS))
        boxed = cls._box_pads(model)
        pads = cls._author_pad_torsion(model, pad_radius)
        kwargs = cls._filter_solver_kwargs(SolverSteel, solver_cfg)
        free = free_bodies_per_world(model.joint_type.numpy(), model.joint_world.numpy(), int(JointType.FREE))
        kwargs["free_body_constraint_max"] = free_body_rows(free)
        if overrides:
            print(f"steel: REALM_STEEL_OVERRIDES -> {overrides}", flush=True)
            kwargs.update(overrides)
        NewtonManager._solver = solver = SolverSteel(model, **kwargs)
        capacities = (kwargs["articulation_constraint_max"], kwargs["free_body_constraint_max"])
        solver_overflow.register(
            zero=lambda: (solver.constraint_overflow.zero_(), solver._row_watermarks.zero_()),
            counters=lambda: overflow_counters(solver.constraint_row_watermarks(),
                                               solver.constraint_overflow.numpy(), capacities))
        NewtonManager._use_single_state = False
        NewtonManager._needs_collision_pipeline = True
        NewtonManager._supports_rigid_body_force_input = True
        set_steel_active(True, NewtonManager._solver)
        dofs = gripper_dofs(list(model.joint_label), model.joint_qd_start.numpy(), gripper_joints())
        cls._gripper_dofs = wp.array(dofs, dtype=wp.int32, device=model.device) if dofs else None
        cls._free_gripper_velocity(model)
        cls._gravity = SteelGravityCompensation.from_gravcomp(model)
        cls._base_joint_f = None if cls._gravity is None else wp.zeros_like(model.joint_qd)
        print(f"steel: SolverSteel built ({len(STEEL_OPTIONS)} options), gravity compensation on "
              f"{0 if cls._gravity is None else cls._gravity.articulation_count} articulation(s), "
              f"{boxed} mesh pad(s) as boxes, pad torsion radius {pad_radius} m on {pads} shape(s), "
              f"free-body rows {kwargs['free_body_constraint_max']} for {free} free bodies per world, "
              f"{len(dofs)} gripper DOF(s) without velocity-limit rows", flush=True)

    @classmethod
    def _free_gripper_velocity(cls, model) -> None:
        "Gripper DOFs at STEEL_GRIPPER_VELOCITY_LIMIT, so Steel builds no velocity-limit row there (graph-safe)."
        if cls._gripper_dofs is not None:
            wp.launch(_set_limit, dim=cls._gripper_dofs.shape[0], device=model.device,
                      inputs=[cls._gripper_dofs, float(STEEL_GRIPPER_VELOCITY_LIMIT), model.joint_velocity_limit])

    @staticmethod
    def _box_pads(model) -> int:
        """Steel only: every mesh finger pad (the pad links the robot definition names, ``newton_pad_friction``) is
        turned into a box fitted to the mesh's bounds in its shape frame, on the same body with the same material,
        before the solver and the collision pipeline exist. The mesh stops colliding (it is the box now); assets and
        the other engines' models are untouched. Steel's torsional friction takes boxes, not meshes."""
        shapes = newton_pad_friction.pad_shapes(list(model.body_label), model.shape_body.numpy(),
                                                newton_pad_friction._pad_links)
        types = model.shape_type.numpy()
        meshes = {int(GeoType.MESH), int(GeoType.CONVEX_MESH)}
        shapes = [i for i in shapes if int(types[i]) in meshes and getattr(model.shape_source[i], "vertices", None)
                  is not None]
        if not shapes:
            return 0
        names = ("shape_transform", "shape_scale", "shape_collision_radius", "shape_collision_aabb_lower",
                 "shape_collision_aabb_upper", "shape_source_ptr")
        rows = {name: getattr(model, name).numpy() for name in names}
        for i in shapes:
            xform = rows["shape_transform"][i]
            position, _, half = pad_box(np.asarray(model.shape_source[i].vertices), rows["shape_scale"][i],
                                        xform[:3], xform[3:7])
            types[i] = int(GeoType.BOX)
            rows["shape_transform"][i][:3] = position
            rows["shape_scale"][i] = half
            rows["shape_collision_radius"][i] = float(np.linalg.norm(half))
            rows["shape_collision_aabb_lower"][i] = -half
            rows["shape_collision_aabb_upper"][i] = half
            rows["shape_source_ptr"][i] = 0
            model.shape_source[i] = None
        model.shape_type.assign(types)
        for name in names:
            getattr(model, name).assign(rows[name])
        return len(shapes)

    @staticmethod
    def _author_pad_torsion(model, value: float = STEEL_PAD_TORSION_RADIUS) -> int:
        "``steel:min_torsional_patch_radius`` on the pad shapes named for this model (before the solver reads it)."
        radius = getattr(getattr(model, "steel", None), "min_torsional_patch_radius", None)
        if radius is None:
            return 0
        shapes = newton_pad_friction.pad_shapes(list(model.body_label), model.shape_body.numpy(),
                                                newton_pad_friction._pad_links)
        # Steel's torsion rows take primitive pads only (sphere, box, capsule, cylinder; contact_torsion.py:47);
        # mesh / convex-hull pads keep point friction.
        types = model.shape_type.numpy()
        supported = {int(t) for t in (GeoType.SPHERE, GeoType.BOX, GeoType.CAPSULE, GeoType.CYLINDER)}
        shapes = [shape for shape in shapes if int(types[shape]) in supported]
        if shapes:
            values = radius.numpy()
            values[shapes] = value
            radius.assign(values)
        return len(shapes)

    @classmethod
    def _initialize_contacts(cls) -> None:
        """Newton's pipeline contacts, plus Steel's ``CONTACT_F`` observable over them: Steel does not implement
        ``SolverBase.update_contacts`` (Isaac Lab 3.0.0's contact-sensor path); main migrated sensors to
        observables (#8954), which this mirrors."""
        super()._initialize_contacts()
        contacts = NewtonManager._contacts
        cls._observables = (None if contacts is None else
                            NewtonManager._solver.observables([SolverSteel.ObservableKind.CONTACT_F],
                                                              contacts=contacts))

    @classmethod
    def _step_solver(cls, state_0, state_1, control, contacts, substep_dt) -> None:
        # Isaac Lab may rewrite the model's velocity limits from the actuator config at any time: reapply.
        cls._free_gripper_velocity(cls._solver.model)
        observables = cls._observables if contacts is not None and contacts is NewtonManager._contacts else None
        gravity = cls._gravity
        if gravity is None or control is None or control.joint_f is None:
            cls._solver.step(state_0, state_1, control, contacts, substep_dt, observables=observables)
            return
        wp.copy(cls._base_joint_f, control.joint_f)
        gravity.apply(state_0, cls._base_joint_f, control)
        cls._solver.step(state_0, state_1, control, contacts, substep_dt, observables=observables)
        wp.copy(control.joint_f, cls._base_joint_f)

    @classmethod
    def _update_sensors(cls, contacts) -> None:
        """3.0.0's sensor update with the last substep's ``contact_f`` observable copied where the sensors
        read (``contacts.force``) instead of ``solver.update_contacts``."""
        for sensor in cls._newton_frame_transform_sensors:
            sensor.update(cls.backend.state_0)
        for sensor in cls._newton_imu_sensors:
            sensor.update(cls.backend.state_0)
        if cls._report_contacts:
            eval_contacts = contacts if contacts is not None else cls._contacts
            observed = None if cls._observables is None else cls._observables.contact_f
            if observed is not None and getattr(eval_contacts, "force", None) is not None:
                wp.copy(eval_contacts.force, observed)
            for sensor in cls._newton_contact_sensors.values():
                sensor.update(cls.backend.state_0, eval_contacts)

    @classmethod
    def _solver_specific_clear(cls) -> None:
        cls._gravity = None
        cls._base_joint_f = None
        cls._observables = None
        cls._gripper_dofs = None
        set_steel_active(False)
        solver_overflow.clear()
