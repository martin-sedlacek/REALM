"""Fixed-base articulation spawning shared by both engines (container only)."""

from __future__ import annotations

from isaaclab.sim.schemas.schemas import create_world_fixed_joint
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone, find_global_fixed_joint_prim
from pxr import Gf, Usd, UsdPhysics

from realm.sim.articulation_usd import author_jaw_mimic  # noqa: F401 (realm.robots.g1 / grippers import it here)
from realm.sim.articulation_usd import add_flange_coupler, author_joint_limits, newton_limit_solref
from realm.sim.colliders.author import rigid_body_of
from realm.sim.materials import bind_default_material


def fixed_root_spawner(joint_limits: dict | None = None):
    """``UsdFileCfg.func`` fixing an Xform-rooted articulation (Isaac Lab raises: physics_manager.py:103, schemas.py:533);
    ``joint_limits`` (revolute joint name -> (lower, upper) rad): robot definition ranges authored on the spawned prim
    (:func:`author_joint_limits`, in-memory stage, before Newton replicates it), never in the asset."""
    if not joint_limits:
        return clone(spawn_usd_fixed_at_root_link)

    def spawn(prim_path, cfg, translation=None, orientation=None, **kwargs):
        prim = spawn_usd_fixed_at_root_link(prim_path, cfg, translation, orientation, **kwargs)
        author_joint_limits(prim, joint_limits, cfg.usd_path)
        print(f"articulation: {prim.GetPath()} joint ranges {joint_limits}", flush=True)
        return prim

    return clone(spawn)


def spawn_usd_fixed_at_root_link(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """``spawn_from_usd``, then enable the asset's world joint or author one on the root link (no joint's child)."""
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    joint = find_global_fixed_joint_prim(prim.GetPath().pathString, stage=prim.GetStage())
    if joint is not None:
        joint.GetJointEnabledAttr().Set(True)
        return prim
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        root_links = [prim]
    else:
        stage = prim.GetStage()
        prims = list(Usd.PrimRange(prim))
        children = {_rigid_body_path(stage.GetPrimAtPath(target)) for p in prims if p.IsA(UsdPhysics.Joint)
                    for target in UsdPhysics.Joint(p).GetBody1Rel().GetTargets()}
        root_links = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetPath() not in children]
    if len(root_links) != 1:
        raise ValueError(f"{cfg.usd_path}: expected one articulation root link, found "
                         f"{[str(p.GetPath()) for p in root_links]}")
    create_world_fixed_joint(root_links[0], prim.GetStage())
    return prim


def _rigid_body_path(prim):
    """Path of the rigid body a joint target belongs to (itself or its nearest RigidBodyAPI ancestor), or None."""
    body = rigid_body_of(prim)
    return None if body is None else body.GetPath()


def robot_spawner(joint_frames: dict, collision_unit: list, coupler: dict | None = None,
                  linkage_limits: dict | None = None):
    """``UsdFileCfg.func``: spawn, then author joint frames, the flange coupler, filtered pairs and the
    gripper linkage's joint limits (``RobotDefinition.gripper_linkage_limits``, :func:`author_joint_limits`) and the
    declared default material on every collider without one (``realm.sim.materials.bind_default_material``)."""

    def spawn(prim_path, cfg, translation=None, orientation=None, **kwargs):
        prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
        stage = prim.GetStage()
        for path, frame in joint_frames.items():
            joint = UsdPhysics.Joint(stage.GetPrimAtPath(prim.GetPath().AppendPath(path)))
            if not joint:
                raise ValueError(f"{cfg.usd_path}: no joint {path} under {prim.GetPath()}")
            x, y, z, w = frame["rot"]
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*frame["pos"]))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(w, x, y, z))
        bodies = {p.GetName(): p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        if coupler:
            if coupler["link"] not in bodies:
                raise ValueError(f"{cfg.usd_path}: flange_coupler link {coupler['link']!r} is not a body")
            add_flange_coupler(prim, bodies[coupler["link"]], coupler)
        if collision_unit:
            # a listed link the asset does not carry is skipped (droid.yaml lists the 1.x asset's panda_link8; franka.usd has none)
            unit = [bodies[name] for name in collision_unit if name in bodies]
            if len(unit) < 2:
                raise ValueError(f"{cfg.usd_path}: fewer than two collision unit bodies in {collision_unit}")
            for body in unit:
                UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel().SetTargets(
                    [other.GetPath() for other in unit if other != body])
        if linkage_limits:
            author_joint_limits(prim, linkage_limits, cfg.usd_path)
        print(f"materials: {prim.GetPath()} default material on {bind_default_material(prim)} colliders", flush=True)
        return prim

    return clone(spawn)


def newton_limit_spawner(base):
    """``base`` (a ``UsdFileCfg.func``), then :func:`newton_limit_solref` on the spawned articulated object."""

    def spawn(prim_path, cfg, *args, **kwargs):
        prim = base(prim_path, cfg, *args, **kwargs)
        limited = newton_limit_solref(prim)
        if limited:
            print(f"newton: {prim.GetPath()} joint limits at the contact solref: {limited}", flush=True)
        return prim

    return clone(spawn) if not hasattr(base, "__wrapped__") else spawn
