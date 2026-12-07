"Physics edits of a shared-engine scene (hidden-physics plans, the conveyor belt, pad materials, link masses) and its pour."

from __future__ import annotations

import numpy as np
import torch
from pxr import UsdPhysics, UsdShade

from realm.config.shared import DEFAULT_BELT_SPEED
from realm.sim.arrays import T
from realm.geometry import conveyor_mask
from realm.assets.registry import registry
from realm.environments.task_specs import asset_key
from realm.sim.shared_backend import current_stage
from realm.assets.contact_material import COMBINE
from realm.sim.step_rules import is_pad_material, pad_mu
from realm.sim.object_poses import torso_to_env
from realm.sim.fluid import Fluid
from realm.sim.solids import SolidPour
from realm.sim.hidden_physics import apply, capture



def role_name(spec, role):
    "The name of the task's first object with ``role`` (main / target)."
    return next(o["name"] for o in spec["objects"] if o["role"] == role)


def foam_ball_count(spec):
    "Rigid foam balls a pour task fills its source with (``rubric.n_foam_balls``); 0: none."
    return int((spec.get("rubric") or {}).get("n_foam_balls", 0))


def fluid_vessel(spec, knobs):
    "The main object's hollow vessel (asset registry) for liquid pour tasks (task_type pour_proxy, not pills)."
    if spec["task_type"] != "pour_proxy" or (spec.get("nouns") or {}).get("object") == "pills":
        return None
    main = next(o for o in spec["objects"] if o["role"] == "main")
    key = asset_key(main["asset"])        # the registry entry's vessel: no wrapper is built to read it
    vessel = registry().get(key, {}).get("vessel") if key else None
    if not vessel:
        print(f"no fluid: {main['name']} has no hollow vessel in the asset registry", flush=True)
    return vessel


def uses_liquid(spec, knobs):
    "PBD liquid runs only for a pour task without foam balls (``make_fluid``); foam balls are rigid bodies."
    return not foam_ball_count(spec) and fluid_vessel(spec, knobs) is not None


def make_fluid(spec, poses, vessel):
    "The pour of ``spec`` over the scene ``poses`` reads: foam balls, a PBD liquid in ``vessel``, or None."
    count = foam_ball_count(spec)
    if count:
        return SolidPour(poses, role_name(spec, "main"), role_name(spec, "target"), count)
    if vessel is None:
        return None
    return Fluid(poses, role_name(spec, "main"), role_name(spec, "target"), vessel)


class PhysicsEdits:
    """What the env writes to the scene's physics besides the robot: B-HOBJ, the belt, pads and link masses."""

    MIN_LINK_MASS = 0.005  # kg

    def __init__(self, scene, objects, poses, wave):
        "``wave``: the wave's ``spec``, ``knobs``, ``robot``, ``backend``, ``num_envs`` and frames."
        self.scene, self.objects, self.poses = scene, objects, poses
        self.spec, self.knobs, self.robot, self.backend = wave.spec, wave.knobs, wave.robot, wave.backend
        self.num_envs, self.origins = wave.num_envs, poses.origins
        self.T_base_torso, self.table_z_in_torso = wave.T_base_torso, wave.table_z_in_torso
        self.belt = None

    def capture(self):
        """The main object's built mass and joint properties, before any reset: the baseline B-HOBJ scales."""
        main = role_name(self.spec, "main")
        self._physics_main = main
        self._physics_defaults = capture(self.scene[self.objects[main].key],
                                         articulated=self.objects[main].is_articulation)

    def apply_plan(self, plan):
        """B-HOBJ of the wave's ``plan`` (a ``SharedPlan``), recompute-then-scale from the baseline, so resets cannot
        compound scales; an articulated main object's joint scales on its task joint only, as DROID's."""
        if plan.perturbation != "B-HOBJ":
            return
        obj = self.objects[self._physics_main]
        asset = self.scene[obj.key]
        joint = obj.task_joint
        apply(asset, self._physics_defaults, range(self.num_envs), [episode.extra["physics"] for episode in plan.episodes],
              joint_ids=None if joint is None else [asset.joint_names.index(joint)])

    def belt_drive(self):
        b = self.belt
        self.poses.cache_object_poses()
        for name, info in self.objects.items():
            if info.is_articulation or info.spec.get("fixed_base"):
                continue
            box = self.poses.object_aabb(name)
            obj = self.scene[info.key]
            ids = np.flatnonzero(conveyor_mask(box, self.origins, b)).tolist()
            if ids:
                vel = T(obj.data.root_vel_w).clone()
                vel[ids, 0], vel[ids, 1] = float(b["v"][0]), float(b["v"][1])
                t = torch.tensor(ids, device=vel.device)
                obj.write_root_velocity_to_sim_index(root_velocity=vel[ids], env_ids=t)

    def belt_speed(self):
        """The scripted belt's geometry and speed (m/s along torso +y; BIMAN_BELT_SPEED overrides)."""
        conv = (self.spec.get("scene") or {}).get("conveyor")
        if not conv:
            return
        v_ = self.knobs.belt_speed if self.knobs.belt_speed is not None else float(
            conv.get("speed", DEFAULT_BELT_SPEED))
        cx, cy = (float(x) for x in conv["centre_xy_torso"])
        L, W, H = (float(x) for x in conv["size"])
        c = torso_to_env(self.T_base_torso, [cx, cy, self.table_z_in_torso + H])  # env-local, the belt's top centre
        stop = conv.get("stop_y_torso")
        self.belt = {
            "cx": float(c[0]), "cy": float(c[1]), "top": float(c[2]), "hw": W / 2, "hl": L / 2,
            "v": (self.T_base_torso[:3, :3] @ np.array([0.0, v_, 0.0]))[:2],
            "stop": None if stop is None else torso_to_env(self.T_base_torso, [cx, float(stop), 0.0])[:2],
        }

    def min_link_mass(self):
        "Articulated props: no link lighter than MIN_LINK_MASS (inertia scaled with it)."
        for name, info in self.objects.items():
            if not info.is_articulation:
                continue
            obj = self.scene[info.key]
            m = T(obj.data.body_mass).clone()
            k = torch.clamp(self.MIN_LINK_MASS / torch.clamp(m, min=1e-9), min=1.0)
            if bool((k > 1.0).any()):
                ids = torch.arange(self.num_envs, device=m.device)
                obj.set_masses_index(masses=m * k, env_ids=ids)
                inertia = T(obj.data.body_inertia).clone()
                obj.set_inertias_index(inertias=inertia * k.unsqueeze(-1), env_ids=ids)
                print(f"{name}: links raised to {self.MIN_LINK_MASS} kg: "
                      f"{[b for b, x in zip(obj.body_names, k[0].tolist()) if x > 1.0]}", flush=True)

    def tune_pads(self):
        """PhysX pad materials: compliant contact and the pads' one coefficient under the ``max`` combine rule, as
        Newton steps it (backend.newton_pad_material_friction)."""
        k = self.knobs.pad_compliant
        mu = self.knobs.pad_combine
        if self.robot.family == "unitree" or (k <= 0 and mu <= 0) or self.backend.family != "physx":
            return
        from pxr import PhysxSchema  # Isaac Sim's PhysX schema: Kit only, absent on kitless Newton

        n = 0
        for prim in current_stage().Traverse():
            if prim.IsA(UsdShade.Material) and is_pad_material(prim.GetName()) and "/Robot" in str(prim.GetPath()):
                api = PhysxSchema.PhysxMaterialAPI.Apply(prim)
                if k > 0:
                    api.CreateCompliantContactStiffnessAttr().Set(k)
                    api.CreateCompliantContactDampingAttr().Set(self.knobs.pad_damping)
                if mu > 0:
                    m = UsdPhysics.MaterialAPI.Apply(prim)
                    m.CreateStaticFrictionAttr().Set(pad_mu(mu))
                    m.CreateDynamicFrictionAttr().Set(pad_mu(mu))
                    api.CreateFrictionCombineModeAttr().Set(COMBINE)
                n += 1
        print(f"pad material on {n} prims (compliant k={k}, friction {pad_mu(mu) if mu > 0 else 'as authored'})",
              flush=True)
