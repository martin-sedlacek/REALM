"""ScenePlan -> Isaac Lab scene layout (host-importable): prototypes and clone_combinations (cloner_cfg.py:40-70)."""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field

import numpy as np

from realm.environments.spec import EnvSpec, LightSpec, ObjectSpec, ScenePlan
from realm.sim.background_plan import ROOM_PREFIX, STUDIO_LOOK, background_of
from realm.sim.rooms import room_extent

DEFAULT_ENV_SPACING = 4.0
#: Damping for an articulated object's task joint when the spec gives none (N s/m or N m s/rad).
DEFAULT_JOINT_DAMPING = 2.0
#: Implicit PD holding an articulated object's non-task joints (e.g. the other four drawers).
LOCK_STIFFNESS = 2000.0
LOCK_DAMPING = 100.0
#: Colour for a primitive whose spec carries none (RGBA); its mass is the rule's (realm.environments.masses.primitive_mass).
DEFAULT_PRIMITIVE_RGBA = (0.5, 0.5, 0.5, 1.0)
VARIANT_SEP = "__v"
LIGHT_KEY_PREFIX = "Light_"
#: Roles of the task objects (the gripper's target and its destination).
TASK_ROLES = ("main", "target")
#: Clearance added to a room's extent when it sets the env spacing (m).
ROOM_SPACING_MARGIN_M = 2.0

_PRIM_NAME_RE = re.compile(r"[^A-Za-z0-9_]")


def prim_leaf(name: str) -> str:
    """A valid USD prim name for an object name (``mug-1`` -> ``mug_1``)."""
    leaf = _PRIM_NAME_RE.sub("_", name)
    if not leaf or leaf[0].isdigit():
        leaf = "obj_" + leaf
    return leaf


def _r(values, nd=6):
    return tuple(round(float(v), nd) for v in values)


def object_signature(o: ObjectSpec) -> tuple:
    """What two envs must share to share one spawned prototype; a fixed-base object's pose is part of it."""
    if o.kind == "primitive":
        rgba = o.primitive.get("rgba", DEFAULT_PRIMITIVE_RGBA)
        ident = ("primitive", o.primitive["shape"], _r(rgba, 4), _r(o.bounding_box))
    elif o.kind == "simready":
        ident = ("simready", o.asset)
    else:
        ident = ("usd", o.usd_path)
    art = None
    if o.articulation is not None:
        art = (str(o.articulation.get("joint")),
               round(float(o.articulation.get("stiffness", 0.0)), 6),
               round(float(o.articulation.get("damping", DEFAULT_JOINT_DAMPING)), 6))
    pose = (_r(o.position), _r(o.orientation)) if o.fixed_base else None
    mass = None if o.mass_kg is None else round(float(o.mass_kg), 6)
    return ident + (_r(o.scale), bool(o.fixed_base), art, mass, pose)


def light_signature(light: LightSpec) -> tuple:
    return (light.kind, round(float(light.intensity), 4), _r(light.color, 4),
            None if light.radius is None else round(float(light.radius), 6),
            None if light.position is None else _r(light.position),
            None if light.orientation is None else _r(light.orientation))


@dataclass
class Prototype:
    """One scene entity: the first spec it was seen with, and which envs use it."""

    key: str                       # scene entity key == prim leaf under {ENV_REGEX_NS}
    name: str                      # object / light name shared across envs
    kind: str                      # "object" | "light"
    spec: object                   # ObjectSpec | LightSpec of the first env using it
    env_ids: list = field(default_factory=list)
    variant: int = 0
    num_variants: int = 1

    @property
    def heterogeneous(self) -> bool:
        return self.num_variants > 1


@dataclass
class SceneLayout:
    num_envs: int
    env_spacing: float
    objects: list                  # [Prototype] in first-seen order
    lights: list                   # [Prototype] per-env lights (dome lights are global)
    env_object_keys: list          # per env: {object name -> entity key}
    env_light_keys: list           # per env: {light name -> entity key}
    combinations: list             # [sorted list of entity keys] per distinct env composition
    env_layout: list               # per env: index into combinations
    #: Newton only (:func:`merge_view_variants`): slot entity key -> [Prototype] variants, one per env.
    slots: dict = field(default_factory=dict)
    slot_of: dict = field(default_factory=dict)        # variant prototype key -> slot key
    slot_variant: list = field(default_factory=list)   # per env: {slot key -> variant index}

    @property
    def heterogeneous(self) -> bool:
        return len(self.combinations) > 1

    def prototype(self, key: str) -> Prototype:
        """The prototype of a scene entity; a slot answers with its first variant, active in every env."""
        if key in self.slots:
            first = self.slots[key][0]
            return Prototype(key=key, name=first.name, kind="object", spec=first.spec,
                             env_ids=list(range(self.num_envs)), num_variants=len(self.slots[key]))
        for p in self.objects + self.lights:
            if p.key == key:
                return p
        raise KeyError(key)

    def entity_key(self, key: str) -> str:
        "The scene entity a prototype is spawned in: its slot on Newton, else itself."
        return self.slot_of.get(key, key)

    def object_keys_for(self, name: str) -> list:
        """Entity keys an object name maps to across the wave (one, or one per variant)."""
        return [p.key for p in self.objects if p.name == name]

    def leaf_expr(self, name: str) -> str:
        """Prim-path regex matching the object's leaf in every env (``<leaf>`` or ``<leaf>__v[^/]*``)."""
        keys = self.object_keys_for(name)
        if not keys:
            raise KeyError(name)
        if len(keys) == 1:
            return keys[0]
        return prim_leaf(name) + VARIANT_SEP + "[^/]*"


def _assign(specs_per_env, signature, kind, split_varying=False):
    """Group per-env specs by name and signature into prototypes + per-env key maps. ``split_varying``: a name whose
    spec varies across the wave gets one prototype per env (B1: every env its own variant's source on PhysX)."""
    varying = set()
    if split_varying:
        seen = {}
        for specs in specs_per_env:
            for spec in specs:
                seen.setdefault(spec.name, set()).add(signature(spec))
        varying = {name for name, sigs in seen.items() if len(sigs) > 1}
    by_name = {}            # name -> {signature: Prototype}
    order = []              # prototypes in first-seen order
    env_keys = [dict() for _ in specs_per_env]
    for env_id, specs in enumerate(specs_per_env):
        for spec in specs:
            variants = by_name.setdefault(spec.name, {})
            sig = signature(spec)
            if spec.name in varying:
                sig = (sig, env_id)
            proto = variants.get(sig)
            if proto is None:
                proto = Prototype(key="", name=spec.name, kind=kind, spec=spec, variant=len(variants))
                variants[sig] = proto
                order.append(proto)
            proto.env_ids.append(env_id)
            env_keys[env_id][spec.name] = proto
    for proto in order:
        n = len(by_name[proto.name])
        proto.num_variants = n
        leaf = prim_leaf(proto.name)
        proto.key = leaf if n == 1 else f"{leaf}{VARIANT_SEP}{proto.variant}"
    keys = [{name: proto.key for name, proto in env.items()} for env in env_keys]
    return order, keys


def env_spacing_of(plan: ScenePlan) -> float:
    spacing = next((float(spec.extras["env_spacing"]) for spec in plan.env_specs
                    if "env_spacing" in spec.extras), DEFAULT_ENV_SPACING)
    for spec in plan.env_specs:
        background = background_of(spec)
        if background.startswith(ROOM_PREFIX):
            spacing = max(spacing, room_extent(background[len(ROOM_PREFIX):]) + ROOM_SPACING_MARGIN_M)
    return spacing


def stage_lights(spec: EnvSpec) -> list:
    """The spec's lights the scene builds: none when the studio look brings its own."""
    return [] if spec.extras.get("background") == STUDIO_LOOK else spec.lights


def per_env_lights(spec: EnvSpec) -> list:
    return [light for light in stage_lights(spec) if light.kind != "dome"]


def dome_light(spec: EnvSpec):
    return next((light for light in stage_lights(spec) if light.kind == "dome"), None)


def global_lights(spec: EnvSpec) -> tuple:
    """What one env asks of the scene-wide lights: the stage dome and the light draw (``extras['light']``)."""
    dome = dome_light(spec)
    light = spec.extras.get("light")
    return (None if dome is None else light_signature(dome),
            None if not light else (round(float(light["scale"]), 6), _r(light["color"])))


#: Why a wave whose envs disagree on :func:`global_lights` is not one scene.
GLOBAL_LIGHTS = ("the dome light and the renderer's ambient term are global and light every env of the wave, "
                 "and the envs draw different lights")


def check_global_lights(plan: ScenePlan) -> None:
    "Refuse a wave whose envs draw different lights: env 0's dome and ambient term would light all of them."
    if len({global_lights(spec) for spec in plan.env_specs}) > 1:
        raise NotImplementedError(f"{GLOBAL_LIGHTS}: run it one env per wave (--num_envs 1)")


def scene_light_draw(plan: ScenePlan):
    """The plan's scene-wide light draw (``extras['light']``) or None; every env shares it (check_global_lights)."""
    return plan.env_specs[0].extras.get("light") or None


def _camera_signature(cam):
    return (cam.name, cam.width, cam.height, round(float(cam.focal_length), 6),
            round(float(cam.horizontal_aperture), 6), cam.mount_link,
            None if cam.offset_pos is None else _r(cam.offset_pos),
            None if cam.offset_rot is None else _r(cam.offset_rot), _r(cam.clipping_range))


#: Object roles the build reads (surface: studio material and panorama centre; immutable: hidden in rooms).
SPAWN_ROLES = ("surface", "immutable")


def _lights_signature(spec: EnvSpec, light_in_place: bool) -> tuple:
    """(per-env lights, scene-wide lights) a built scene fixes. Under a light draw (V-LIGHT) on a preset that takes a
    draw in place (``SimPreset.light_in_place``) a light's intensity and colour are the draw's, which a kept scene
    takes as light writes (``DroidReader.rebind``, ``realm.sim.relight``): the signature keeps each light's nominal
    intensity and that a draw is present, not the draw. Elsewhere the drawn values are spawn-time."""
    draw = spec.extras.get("light")
    if not draw or not light_in_place:
        return tuple(light_signature(light) for light in per_env_lights(spec)), global_lights(spec)

    def nominal(light):
        return dataclasses.replace(light, intensity=float(light.intensity) / float(draw["scale"]), color=[0.0, 0.0, 0.0])

    dome = dome_light(spec)
    return (tuple(light_signature(nominal(light)) for light in per_env_lights(spec)),
            (None if dome is None else light_signature(nominal(dome)), "drawn"))


def _env_signature(spec: EnvSpec, light_in_place: bool) -> tuple:
    """What a built scene fixes for one env: everything ``apply_initial_state`` cannot rewrite."""
    robot = spec.robot
    objects = tuple((o.name, object_signature(o), o.role if o.role in SPAWN_ROLES else None,
                     tuple(sorted((k, round(float(v), 6)) for k, v in (o.physics or {}).items())))
                    for o in spec.objects)
    extras = spec.extras
    return (spec.task, spec.task_type, robot.definition, robot.control, robot.ee_height_offset, _r(robot.position),
            _r(robot.orientation), round(float(robot.base_height), 6),
            tuple(sorted(robot.actuator_overrides.items())) if robot.actuator_overrides else (),
            objects, *_lights_signature(spec, light_in_place),
            tuple(_camera_signature(c) for c in spec.cameras), extras.get("env_spacing"), background_of(spec),
            json.dumps(extras.get("panorama"), sort_keys=True), bool(extras.get("room_scenery")),
            json.dumps(spec.spawn_bbox, sort_keys=True))


def _contact_objects(plan: ScenePlan) -> tuple:
    "(the wave's main object names, env 0's target name): what the built contact sensors filter on."
    target = plan.env_specs[0].target_object()
    return {spec.main_object().name for spec in plan.env_specs}, None if target is None else target.name


def reusable(built: ScenePlan, plan: ScenePlan, *, light_in_place: bool) -> bool:
    """Whether the scene built for ``built`` can be rebound to ``plan``: the same spawn-time signature per env, and
    contact sensors that filter every main object of ``plan`` and its target (an SB-NOUN wave whose mains the build
    did not filter rebuilds). ``light_in_place`` (``SimPreset.light_in_place``): another V-LIGHT draw rebinds."""
    if built.num_envs != plan.num_envs or not all(
            _env_signature(a, light_in_place) == _env_signature(b, light_in_place)
            for a, b in zip(built.env_specs, plan.env_specs)):
        return False
    (built_mains, built_target), (mains, target) = _contact_objects(built), _contact_objects(plan)
    return mains <= built_mains and target == built_target


def build_layout(plan: ScenePlan, split_varying: bool = False) -> SceneLayout:
    """ScenePlan -> SceneLayout. Keys are unique across objects and lights. ``split_varying`` (PhysX, B1): an object
    the wave varies gets one prototype per env, so no variant is replicated from another env's source; a uniform
    wave's layout is unchanged."""
    objects, env_object_keys = _assign([spec.objects for spec in plan.env_specs], object_signature, "object",
                                       split_varying)
    lights, env_light_keys = _assign([per_env_lights(spec) for spec in plan.env_specs], light_signature, "light")
    for light in lights:
        light.key = LIGHT_KEY_PREFIX + light.key
    env_light_keys = [{name: LIGHT_KEY_PREFIX + key for name, key in env.items()} for env in env_light_keys]

    keys = [p.key for p in objects + lights]
    if len(set(keys)) != len(keys):
        raise ValueError(f"scene entity keys collide after prim-name sanitising: {keys}")

    combos = []
    env_layout = []
    for env_id in range(plan.num_envs):
        active = sorted(list(env_object_keys[env_id].values()) + list(env_light_keys[env_id].values()))
        if active not in combos:
            combos.append(active)
        env_layout.append(combos.index(active))
    return SceneLayout(num_envs=plan.num_envs, env_spacing=env_spacing_of(plan), objects=objects,
                       lights=lights, env_object_keys=env_object_keys, env_light_keys=env_light_keys,
                       combinations=combos, env_layout=env_layout)


def has_view(spec: ObjectSpec) -> bool:
    "Whether the builder gives the object a runtime view (RigidObject / Articulation)."
    return not (spec.fixed_base and not spec.is_articulated)


def merge_view_variants(layout: SceneLayout) -> SceneLayout:
    """Newton: group the wave's per-env movable variants into slot entities so every world has the same bodies."""
    n = layout.num_envs
    partial = [p for p in layout.objects if has_view(p.spec) and len(p.env_ids) < n]
    if not partial:
        return layout
    hint = "run this wave with --num_envs 1 on Newton, or with --sim_preset physx"
    if any(p.spec.fixed_base or p.spec.is_articulated for p in partial):
        raise NotImplementedError(
            f"per-env variants of fixed-base or articulated objects "
            f"({[p.key for p in partial if p.spec.fixed_base or p.spec.is_articulated]}) cannot share "
            f"a Newton slot; {hint}")
    by_key = {p.key: p for p in partial}
    per_env = [[k for k in layout.env_object_keys[e].values() if k in by_key] for e in range(n)]
    if len({len(keys) for keys in per_env}) != 1:
        raise NotImplementedError(f"envs hold different numbers of per-env object variants "
                                  f"{[len(k) for k in per_env]}; {hint}")
    slot_of, slot_of_name = {}, {}
    # Task objects first, then first-seen order; a name keeps one slot where it can (leaf_expr / filters match it).
    order = sorted(partial, key=lambda p: (p.spec.role not in TASK_ROLES, partial.index(p)))
    for proto in order:
        taken = {slot_of[k] for e in proto.env_ids for k in per_env[e] if k in slot_of}
        preferred = slot_of_name.get(proto.name)
        j = preferred if preferred is not None and preferred not in taken else \
            next(j for j in range(len(partial)) if j not in taken)
        slot_of[proto.key] = j
        slot_of_name.setdefault(proto.name, j)
    width = len(per_env[0])
    if any(sorted(slot_of[k] for k in keys) != list(range(width)) for keys in per_env):
        raise NotImplementedError(f"the wave's object variants do not pack into {width} shared "
                                  f"slot(s); {hint}")
    groups = [[p for p in partial if slot_of[p.key] == j] for j in range(width)]
    for group in groups:
        if any(p.spec.role in TASK_ROLES for p in group) and len({p.name for p in group}) > 1:
            raise NotImplementedError(f"task-object variants share a slot with other objects "
                                      f"({[p.key for p in group]}); {hint}")
    taken_keys = {p.key for p in layout.objects + layout.lights}
    slots, names = {}, {}
    for j, group in enumerate(groups):
        leaves = {prim_leaf(p.name) for p in group}
        # One name: keep the ``<leaf>__v`` prefix so leaf_expr / contact filters still match.
        key = f"{leaves.pop()}{VARIANT_SEP}s" if len(leaves) == 1 else f"slot_{j}"
        if key in taken_keys or key in slots:
            raise ValueError(f"slot key {key!r} collides with a scene entity")
        slots[key], names[j] = group, key
    layout.slots = slots
    layout.slot_of = {k: names[j] for k, j in slot_of.items()}
    layout.slot_variant = [
        {names[slot_of[k]]: groups[slot_of[k]].index(by_key[k]) for k in keys} for keys in per_env]
    return layout


def world_compositions(layout: SceneLayout) -> tuple:
    """(claimed entity keys, per-env {entity key: variant}, env -> composition, compositions) of an explicit clone plan."""
    claimed = {layout.entity_key(p.key) for p in layout.objects + layout.lights if len(p.env_ids) < layout.num_envs}
    comps, env_layout = [], []
    for e in range(layout.num_envs):
        comp = {layout.entity_key(k): 0 for k in list(layout.env_object_keys[e].values())
                + list(layout.env_light_keys[e].values())}
        comp.update(layout.slot_variant[e] if layout.slot_variant else {})
        if comp not in comps:
            comps.append(comp)
        env_layout.append(comps.index(comp))
    return claimed, comps, env_layout



def physx_world_order(layout: SceneLayout) -> list:
    """The order in which a mixed PhysX wave's envs come out of Isaac Lab 47.2's clone (B1, Q-R26): one source env per
    combination in first-seen order, then each combination's remaining envs, by combination. Fitted on 11 GPU cells
    (r15 lane A r2_x/q26_*), where an env whose position in this order is not its own index lost every robot
    contact while the robot carried the self-contact FilteredPairs. A uniform wave's order is the identity."""
    groups: dict = {}
    for env, combination in enumerate(layout.env_layout):
        groups.setdefault(combination, []).append(env)
    firsts = sorted(groups, key=lambda c: groups[c][0])
    return [groups[c][0] for c in firsts] + [env for c in firsts for env in groups[c][1:]]


def multi_env_variants(layout: SceneLayout) -> list:
    """Keys of object prototypes that are a variant (their name has several prototypes) and span more than one env:
    the B1 structure (Q-R26). ``build_layout(plan, split_varying=True)`` leaves none."""
    return [p.key for p in layout.objects if p.num_variants > 1 and len(p.env_ids) > 1]


def clone_plan_multi_env_variants(world_prototypes, world_prototype_starts, world_prototype_layout) -> list:
    """The same structure read back from Isaac Lab's ``ClonePlan.topology`` (isaaclab/cloner/clone_plan.py): asset
    prototype indices that sit in more than one destination world but not in every world. Shared-world members
    (``starts[0]:starts[1]``) and assets every world holds are exempt."""
    starts = np.asarray(world_prototype_starts, dtype=np.int64)
    members = np.asarray(world_prototypes, dtype=np.int64)
    layout = np.asarray(world_prototype_layout, dtype=np.int64)
    worlds_of = {}
    for env, proto in enumerate(layout):
        for asset in members[starts[proto + 1]:starts[proto + 2]]:
            worlds_of.setdefault(int(asset), set()).add(env)
    n = len(layout)
    return sorted(a for a, envs in worlds_of.items() if 1 < len(envs) < n)


def b1_exposed_envs(layout: SceneLayout) -> list:
    "The envs ``physx_world_order`` places off their own index (B1's predicted robot-contact loss without the fix)."
    order = physx_world_order(layout)
    return [env for env in range(layout.num_envs) if order[env] != env]


#: SimReady bodies sit at ``/RootNode/Geometry/<name>_obj_NN``; Isaac Lab references the default prim (create_prim).
SIMREADY_BODY_SUFFIX = "/Geometry/[^/]*"


def variant_body_at_prim(layout: SceneLayout, proto) -> bool:
    """Whether ``proto`` is a per-env variant of a movable asset, spawned as one rigid body at its own prim."""
    spec = proto.spec
    return (spec.kind != "primitive" and not spec.fixed_base and not spec.is_articulated
            and len(proto.env_ids) < layout.num_envs)


def slot_body_at_prim(layout: SceneLayout, key: str) -> bool:
    "Whether the Newton slot variant ``key`` is one rigid body at the slot prim (:func:`variant_body_at_prim`)."
    proto = next((p for p in layout.objects if p.key == key), None)
    return key in layout.slot_of and proto is not None and variant_body_at_prim(layout, proto)


def merged_body(spec: ObjectSpec, body_count) -> bool:
    """Whether ``spec`` spawns as one welded body at its prim (a RigidObject needs one: rigid_object.py:1006)."""
    return (spec.kind != "primitive" and not spec.fixed_base and not spec.is_articulated
            and int(body_count(spec)) > 1)


def body_at_prim(layout: SceneLayout, proto, body_count) -> bool:
    """Whether ``proto`` spawns with its rigid body at its prim: primitives, movable variants, merged assemblies."""
    spec = proto.spec
    return spec.kind == "primitive" or variant_body_at_prim(layout, proto) or merged_body(spec, body_count)


def contact_filter_exprs(layout: SceneLayout, name: str, usd_body_paths, body_count=None) -> list:
    """Filter regexes (one per prim-path form) naming the object's rigid bodies exactly, in every env."""
    leaf = layout.leaf_expr(name)
    forms = []
    for proto in layout.objects:
        if proto.name != name:
            continue
        spec = proto.spec
        if spec.kind == "primitive" or variant_body_at_prim(layout, proto) or (
                body_count is not None and merged_body(spec, body_count)):
            candidates = [""]           # the body is the prim itself (body_at_prim)
        elif spec.kind == "simready":
            candidates = [SIMREADY_BODY_SUFFIX]
        else:
            candidates = ["/" + path for path in usd_body_paths(spec)] or [""]
        for suffix in candidates:
            if suffix not in forms:
                forms.append(suffix)
    return ["{ENV_REGEX_NS}/" + leaf + suffix for suffix in forms]


def check_uniform_body_counts(layout: SceneLayout, name: str, body_count) -> int:
    """Raise NotImplementedError unless every env has the same number of filter bodies (Isaac Lab contact sensors)."""
    counts = {}
    for proto in layout.objects:
        if proto.name == name:
            counts[proto.key] = 1 if body_at_prim(layout, proto, body_count) else int(body_count(proto.spec))
    distinct = set(counts.values())
    if len(distinct) > 1:
        raise NotImplementedError(
            f"object {name!r} has a different rigid-body count per env ({counts}); Isaac Lab contact "
            "sensors need one filter-body count per wave. Draw replacements with the same body count "
            "(catalogue `bodies`) or run the wave with num_envs=1.")
    return distinct.pop() if distinct else 0
