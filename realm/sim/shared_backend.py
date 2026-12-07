"""Physics backend and camera renderer of the shared engine (host-importable selection)."""
# Isaac Lab 3.0.0: isaaclab_physx/physics/physx_manager_cfg.py:33 (PhysxCfg), isaaclab_newton/physics/
# newton_manager_cfg.py (NewtonCfg), mjwarp_manager_cfg.py, isaaclab_ov/renderers/ovrtx_renderer_cfg.py:21.


from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from realm.config.engine import SharedEngineSettings
from realm.robots import pad_materials
from realm.sim import presets, solvers
from realm.sim.newton_setup import reset_hooks
from realm.sim.step_rules import is_pad_material
from realm.sim.presets import (DEFAULT_PRESET, RENDERERS, SHARED_PHYSICS_ALIASES, needs_kit, physics_family,
                               resolve_shared, shared_preset_parts, slews_targets, validate_combination)
from realm.sim.render_cfg import render_preset

#: The physics the shared engine runs: Isaac Sim PhysX, MuJoCo-Warp and each solver the registry's presets add.
PHYSICS = ("isaacsim_physx", "newton_mjwarp", *presets.SOLVER_PHYSICS)


@dataclass(frozen=True)
class Backend:
    physics: str = "isaacsim_physx"
    renderer: str = "isaacsim_rtx"
    deterministic: bool = False

    def __post_init__(self):
        if self.physics not in PHYSICS:
            raise ValueError(f"the shared engine supports physics {PHYSICS}, not {self.physics!r}")
        if self.renderer not in RENDERERS:
            raise ValueError(f"the shared engine supports renderers {RENDERERS}, not {self.renderer!r}")
        validate_combination(self.physics, self.renderer)

    @property
    def family(self) -> str:
        return physics_family(self.physics)

    @property
    def is_historical(self) -> bool:
        "Isaac Sim PhysX + RTX, the engine every pre-backend plan and report was produced with."
        return (self.physics, self.renderer) == ("isaacsim_physx", "isaacsim_rtx")

    @property
    def needs_kit(self) -> bool:
        return needs_kit(self.physics, self.renderer)

    @property
    def reset_hooks(self):
        "What this backend's physics needs around ``sim.reset()`` (:func:`realm.sim.newton_setup.reset_hooks`)."
        return reset_hooks(self.family)

    @property
    def light_in_place(self) -> bool:
        "Whether a kept scene takes the next V-LIGHT draw in place (:func:`realm.sim.presets.light_in_place`)."
        return presets.light_in_place(self.physics, self.renderer)

    @property
    def slews_targets(self) -> bool:
        "Whether joint position targets are slewed per substep (:func:`realm.sim.presets.slews_targets`)."
        return slews_targets(self.family)

    def journal(self) -> dict:
        "The plan-journal / resume-identity entries; empty for the historical PhysX + RTX engine."
        return {} if self.is_historical else dict(physics=self.physics, renderer=self.renderer)


PHYSX_RTX = Backend()
_PHYSICS_ALIASES = SHARED_PHYSICS_ALIASES


def preset_backend(sim_preset: str) -> Backend:
    "The backend and renderer of a ``realm.sim.presets`` preset name (its 15 Hz DROID timing is not taken)."
    return Backend(*shared_preset_parts(sim_preset))


DEFAULT = preset_backend(DEFAULT_PRESET)


def resolve(sim_preset=None, physics=None, renderer=None, deterministic=False) -> Backend:
    """``--sim_preset`` (+ ``--physics`` / ``--renderer``) -> Backend; nothing given -> ``DEFAULT``."""
    return Backend(*resolve_shared(sim_preset, physics, renderer), bool(deterministic))


def resolve_from_args(args) -> Backend:
    ns = args if isinstance(args, dict) else vars(args)
    return resolve(ns.get("sim_preset"), ns.get("physics"), ns.get("renderer"), ns.get("deterministic", False))


def refuse_unsupported(backend: Backend, *, liquid=False):
    "Raise for scene features the backend cannot run; never fall back silently."
    if backend.family == "physx":
        return
    if liquid:
        raise ValueError("liquid pouring uses PhysX PBD particles (realm.sim.fluid); "
                         "Newton has no particle fluid here: run this cell with --sim_preset physx")


# isaaclab cfg builders (container only)

def physics_cfg(backend: Backend, knobs, num_envs: int = 1, newton_substeps=None, *, physics_hz: float | None,
                settings: SharedEngineSettings | None = None):
    """SimulationCfg ``physics``; ``physics_hz`` (Hz) sets Newton's contact refresh, None only for the launch probe."""
    if backend.family == "physx":
        return presets.physx_cfg(presets.shared_physx(knobs), backend.deterministic)
    # Newton's mesh-contact reducer is one buffer for all worlds; an overflow leaves worlds NaN from the first step.
    override = (settings or SharedEngineSettings.from_env()).newton_substeps
    substeps = presets.newton_substeps(newton_substeps, override)
    # A solver the registry adds builds its own config (container only), at its own substeps.
    solver = solvers.builder(backend.physics) if backend.physics in presets.SOLVER_PHYSICS else None
    if solver is not None:
        substeps = solver.physics_substeps()
    fields = dict(num_substeps=substeps, max_triangle_pairs=presets.newton_triangle_pairs(num_envs),
                  collision_decimation=0 if physics_hz is None
                  else presets.newton_collision_decimation(physics_hz, substeps))
    if solver is not None:
        return solver.newton_cfg(backend.deterministic, **fields)
    return presets.newton_mjwarp_cfg(backend.deterministic, njmax=presets.MJWARP_NJMAX,
                                     nconmax=presets.MJWARP_NCONMAX, **fields)


def renderer_cfg(backend: Backend, render, knobs, full_res: bool, light=None):
    """Camera renderer: the shared engine's RTX settings, or the DROID builders for OVRTX / Warp."""
    if backend.renderer == "isaacsim_rtx":
        return render_preset(render, knobs)
    # OVRTX 3.0.0 has no GI / reflection switch: "quality" and "fast" both keep shadows.
    return presets.build_renderer_cfg(SimpleNamespace(renderer=backend.renderer, render_mode="rt"), full_res, light)


def current_stage():
    """Kit's USD stage when Kit runs, else Isaac Lab's in-memory stage (isaaclab/sim/utils/stage.py:382)."""
    # Newton keeps only env_0 in USD: per-env edits must skip missing /World/envs/env_<i> prims.
    try:
        import omni.usd
    except ImportError:
        omni = None
    if omni is not None:
        stage = omni.usd.get_context().get_stage()
        if stage is not None:
            return stage
    import isaaclab.sim as sim_utils

    return sim_utils.get_current_stage()


def newton_gravity_compensation(stage, robot_paths) -> int:
    """``mjc:gravcomp = 1`` on every gravity-disabled robot body (MuJoCo-Warp has no per-body switch); the count."""
    # Before sim.reset() builds the model, as MujocoRigidBodyCfg would (isaaclab_newton/sim/schemas/schemas_cfg.py:114).
    from pxr import Sdf, Usd, UsdPhysics

    count = 0
    for path in robot_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            attr = prim.GetAttribute("physxRigidBody:disableGravity")
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and attr and attr.Get():
                prim.CreateAttribute("mjc:gravcomp", Sdf.ValueTypeNames.Float, custom=False).Set(1.0)
                count += 1
    return count


def newton_finger_actuators(actuators: dict, family: str, knobs) -> bool:
    """Newton's in-place finger actuator edits; whether the robot has Dex1 mimic followers."""
    # Newton's soft mimic equality lets a zero-gain follower leave its range: the leader's PD drives it.
    mimic = "finger_followers" in actuators
    if mimic and (knobs.newton_driven_followers or not knobs.newton_finger_mimic):
        followers = list(actuators.pop("finger_followers").joint_names_expr)
        fingers = actuators["fingers"]
        fingers.joint_names_expr = list(fingers.joint_names_expr) + followers
    if "fingers" in actuators and family == "g1" and knobs.newton_finger_kd is not None:
        actuators["fingers"].damping = float(knobs.newton_finger_kd)
    return mimic


def with_default_material(cfg):
    """``cfg`` whose spawn binds the declared default material on every robot collider without one, on every engine
    (``realm.sim.materials.bind_default_material``)."""
    from isaaclab.sim.utils import clone
    from realm.sim.materials import bind_default_material

    base = cfg.spawn.func

    def spawn(prim_path, spawn_cfg, *args, **kwargs):
        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        print(f"materials: {prim.GetPath()} default material on {bind_default_material(prim)} colliders", flush=True)
        return prim

    cfg.spawn = cfg.spawn.replace(func=clone(spawn) if not hasattr(base, "__wrapped__") else spawn)
    return cfg


def robot_cfg(backend: Backend, robot, cfg):
    """The robot ``ArticulationCfg`` for the backend: the declared default material (:func:`with_default_material`)
    on every engine; on Newton also the articulation edits below, after it (a collection's holder carries its
    binding onto its meshes)."""
    # Newton builds its model from the prototype at clone (isaaclab/scene/interactive_scene.py:157;
    # isaaclab_newton/cloner/replicate.py:199): later edits never reach it, so the spawn function authors them.
    cfg = with_default_material(cfg)
    if backend.family == "physx":
        return cfg
    from isaaclab.sim.utils import clone

    mimic = newton_finger_actuators(cfg.actuators, robot.family, robot.knobs)
    base = cfg.spawn.func

    def spawn(prim_path, spawn_cfg, *args, **kwargs):
        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        stage, paths = prim.GetStage(), [str(prim.GetPath())]
        if not mimic:  # G1's configure_articulation authors only the mimic joints
            robot.configure_articulation(stage, paths)
        elif robot.knobs.newton_finger_mimic:
            # Kept as MuJoCo equality rows: two saturated finger PDs alone let the pair slide sideways.
            print(f"newton: {paths[0]} {robot.couple_fingers(stage, paths)} finger mimic equalities kept", flush=True)
        moved = newton_collision_collections(stage, paths)
        if moved:
            print(f"newton: {paths[0]} collision API moved onto {moved} collection meshes", flush=True)
        hand = pad_materials.hand(robot)
        # a mounted gripper module writes its own pad material ("Grip", realm.robots.grippers); the arm's own hand here
        if hand is not None and robot.gripper is None and pad_materials.table()[hand]["applied"] == "pad_materials":
            newton_pad_material_friction(stage, paths, pad_materials.pad_mu(hand))
        print(f"newton: {paths[0]} configured, gravity compensation on "
              f"{newton_gravity_compensation(stage, paths)} gravity-free bodies", flush=True)
        return prim

    cfg.spawn = cfg.spawn.replace(func=clone(spawn) if not hasattr(base, "__wrapped__") else spawn)
    return cfg


#: Spawned prim paths that Newton's USD import skips (:func:`newton_visual_only`).
_NEWTON_VISUAL_ONLY: set = set()


def newton_visual_only(spawn):
    """A purely visual USD payload's spawn config on Newton: kept on the stage, left out of the model."""
    # V-BG room colliders inside instance proxies cannot be disabled; their negative-scale meshes fail Newton's export.
    from isaaclab.sim.utils import clone

    newton_import_filter()
    base = spawn.func

    def spawn_fn(prim_path, spawn_cfg, *args, **kwargs):
        from isaaclab.sim.utils.queries import find_matching_prim_paths

        prim = base(prim_path, spawn_cfg, *args, **kwargs)
        _NEWTON_VISUAL_ONLY.update(find_matching_prim_paths(str(prim_path)) or [str(prim.GetPath())])
        return prim

    return spawn.replace(func=clone(spawn_fn) if not hasattr(base, "__wrapped__") else spawn_fn)


def newton_import_filter():
    """Make Newton's USD import skip the :func:`newton_visual_only` prims; installed once per process."""
    # Isaac Lab has no per-asset exclusion (isaaclab_newton cloner/newton_clone_utils.py build_source_builders).
    import newton

    add_usd = newton.ModelBuilder.add_usd
    if getattr(add_usd, "_realm_filtered", False):
        return

    def add_usd_filtered(self, source, *args, ignore_paths=None, **kwargs):
        root = str(kwargs.get("root_path") or "/").rstrip("/") + "/"
        skipped = sorted(p for p in _NEWTON_VISUAL_ONLY if (p + "/").startswith(root))
        if skipped:
            ignore_paths = [*(ignore_paths or ()), *skipped]
        return add_usd(self, source, *args, ignore_paths=ignore_paths, **kwargs)

    add_usd_filtered._realm_filtered = True
    newton.ModelBuilder.add_usd = add_usd_filtered


def newton_collision_collections(stage, roots) -> int:
    """Author the colliders PhysX reads from a collision Xform on its shapes; the count."""
    # Newton accepts CollisionAPI only on a Gprim: without this the official G1 imports with no collider at all.
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    count = 0
    for root in roots:
        holders = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies())
                   if p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsA(UsdGeom.Gprim)]
        for holder in holders:
            if holder.IsInstanceProxy():
                continue  # only a collision Xform inside another instance; its own Xform is handled
            if holder.IsInstance():
                holder.SetInstanceable(False)
            collection = Usd.CollectionAPI(holder, "collisionmeshes")
            query = collection.ComputeMembershipQuery() if collection.GetIncludesRel().GetTargets() else None
            meshes = [p for p in Usd.PrimRange(holder) if p.IsA(UsdGeom.Gprim)
                      and (query is None or query.IsPathIncluded(p.GetPath()))]
            if not meshes or any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(holder) if p != holder):
                continue
            approximation = holder.GetAttribute("physics:approximation").Get()
            enabled = UsdPhysics.CollisionAPI(holder).GetCollisionEnabledAttr().Get()
            material = UsdShade.MaterialBindingAPI(holder).GetDirectBinding("physics").GetMaterial()
            for mesh in meshes:
                UsdPhysics.CollisionAPI.Apply(mesh).CreateCollisionEnabledAttr(True if enabled is None else enabled)
                if approximation and mesh.IsA(UsdGeom.Mesh):
                    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
                if material:
                    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(
                        material, UsdShade.Tokens.weakerThanDescendants, "physics")
                count += 1
            holder.RemoveAPI(UsdPhysics.MeshCollisionAPI)
            holder.RemoveAPI(UsdPhysics.CollisionAPI)
    return count


def newton_pad_material_friction(stage, robot_paths, pad_mu) -> int:
    """The pad materials under ``robot_paths`` at the hand's friction ``pad_mu`` (realm.robots.pad_materials); Newton
    ignores PhysX combine modes and MuJoCo takes the larger coefficient of a contact pair."""
    from pxr import Usd, UsdPhysics, UsdShade

    mu = float(pad_mu)
    count = 0
    for path in robot_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.IsA(UsdShade.Material) and is_pad_material(prim.GetName()):
                api = UsdPhysics.MaterialAPI.Apply(prim)
                api.CreateStaticFrictionAttr().Set(mu)
                api.CreateDynamicFrictionAttr().Set(mu)
                count += 1
    print(f"newton: pad friction {mu} on {count} materials", flush=True)
    return count
