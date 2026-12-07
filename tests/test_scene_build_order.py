"""Both scene builders' construction, pinned call by call (plan-2 P6 stage 2 d1: Q22 §2, A25.1).

What each builder hands Isaac Lab, recorded over simulator stand-ins and compared with ``tests/scene_build_order.json``:

- (a) DROID: every entity-function call with its arguments (object spec, prim path, ``one_body``; support; robot;
  camera and mount; lights; backdrop keywords; contact-sensor inputs), the entity keys in the scene cfg's order and
  the scene-cfg keywords, for every executable twin x 17 perturbations x both engines, every wave ``realm.eval``
  would build (4 envs, seed 1234, as ``tests/test_scene_reuse.py``);
- (b) DROID: the calls after the cfg: clone, stage edits, the reset bracket, the handles (same journal);
- (c) the shared engine: the entity keys in order and each entity's arguments (keyed, so a reordering shows as an
  order change only), for G1D and YAM_crank_bimanual_aligned_pd_control twins x 17 perturbations x both engines and native tasks with the
  conveyor, foam balls, a fluid, rooms and V-BG; and the construction sequence after the cfg (stage edits, reset).

A journal is pinned by digest per case; the JSON keeps each distinct journal once, readable. Offline by
construction: no registry asset is spawned or fetched (``asset_lib.spawn_cfg`` is a recorder and
``HF_HUB_OFFLINE`` is set here). Rewrite the pins with ``python -m tests.test_scene_build_order --write``.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realm.eval import SUPPORTED_PERTURBATIONS
from tests._paths import droid_task_cfg
from tests._registered import SHARED, needs_shared, profiles
from tests._sweeps import cases

PINS = Path(__file__).with_name("scene_build_order.json")
NUM_ENVS, SEED = 4, 1234
ENGINES = ("physx", "newton")
#: The DROID camera setup recorded: every view, segmentation on (the label edit runs); one blind case per engine.
CAMERAS = NS(render=True, multi_view=True, depth=False, segmentation=True)
BLIND = NS(render=False, multi_view=False, depth=False, segmentation=False)
#: Scene-cfg keywords (not entities).
SCENE_KEYWORDS = ("num_envs", "env_spacing", "replicate_physics", "filter_collisions", "clone_cfg",
                  "lazy_sensor_update")

SHARED_ROBOTS = ("G1D", "YAM_crank_bimanual_aligned_pd_control")
#: Shared native cases: (robot, task, background): a plain task, its room background, the conveyor, foam balls,
#: a fluid (PhysX only; Newton refuses it), an articulated prop.
SHARED_NATIVE = (
    ("G1D", "G1/put_fruit_on_plate", "studio"), ("G1D", "G1/put_fruit_on_plate", "room"),
    ("G1D", "G1D_DATA/conveyor_klt", "studio"), ("G1D", "G1_ST/pour_pills_into_box", "studio"),
    ("G1D", "G1_ST/pour_into_goblet", "studio"), ("G1D", "G1_B/open_cabinet", "studio"),
    ("YAM_crank_bimanual_aligned_pd_control", "BIMANUAL/cap_the_pen", "studio"),
)
#: The shared robot cameras the recorder hands back (the real ``camera_cfgs`` keys of G1D).
CAMERA_KEYS = ("head_left", "left_wrist", "right_wrist")
SHARED_NATIVE_KINDS = ("Default", "V-BG", "VB-MOBJ", "V-SC", "B-HOBJ", "V-LIGHT")


def _canon(x):
    "``x`` with sets sorted and containers as lists / dicts: a digest that does not depend on hash order."
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return _canon(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted((_canon(v) for v in x), key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    return x


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(_canon(value), sort_keys=True, default=str).encode()).hexdigest()[:16]


class Tag(NS):
    "What a recorded entity function returned: its journal label, plus whatever the builder sets on it."

    def replace(self, **changes):
        return Tag(**{**vars(self), **changes})


#: Dataclasses named, not expanded, in a journal.
NAMED = ("RobotDefinition", "SimPreset", "Robot")


def _value(x):
    "A JSON-able, run-independent description of an argument or an entity cfg."
    from tests.fakes.simulator import Stub

    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return float(f"{x:.9g}")
    if isinstance(x, (np.integer, np.floating)):
        return _value(x.item())
    if isinstance(x, np.ndarray):
        return _value(x.tolist())
    if isinstance(x, Tag):
        return x.label if list(vars(x)) == ["label"] else _value(vars(x))
    if isinstance(x, NS):
        return {type(x).__name__: _value(vars(x))}
    if isinstance(x, Stub):
        return {type(x).__qualname__: [_value(list(x.args)), _value(x.kwargs)]}
    if isinstance(x, dict):
        return {str(k): _value(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted((_value(v) for v in x), key=str)
    if isinstance(x, (list, tuple)):
        return [_value(v) for v in x]
    if isinstance(x, functools.partial):
        return {"partial": _value(x.func), "args": _value(x.args), "keywords": _value(x.keywords)}
    if type(x).__name__ == "Backend":
        return f"Backend:{x.physics}/{x.renderer}"
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        name = getattr(x, "name", None)
        if type(x).__name__ in NAMED and name is not None:
            return f"{type(x).__name__}:{name}"
        if type(x).__name__ == "NewtonTuning":
            return {"NewtonTuning": _value(dataclasses.asdict(x))}
        return f"{type(x).__name__}:{name or ''}#{_sha(x)}"
    if callable(x) and hasattr(x, "__qualname__"):
        defaults = getattr(x, "__defaults__", None)
        return x.__qualname__ + ("" if not defaults else json.dumps(_value(list(defaults)), sort_keys=True))
    return f"<{type(x).__name__}>"


class Journal(list):
    "The recorded calls of one build, in order: ``[name, args, kwargs]``."

    def call(self, name, *args, **kwargs) -> Tag:
        entry = [name, _value(list(args)), _value(kwargs)]
        self.append(entry)
        return Tag(label=f"{name}#{_sha(entry)[:8]}")   # by content: a reordering keeps every label

    def recorder(self, name, result=None):
        "A function recording its call; returns ``result(*args, **kwargs)`` or the call's Tag."
        def record(*args, **kwargs):
            tag = self.call(name, *args, **kwargs)
            return tag if result is None else result(*args, **kwargs)
        record.__qualname__ = name
        return record


def _entities(cfg) -> list:
    "A scene cfg's entities in order: the cfg class's fields (a configclass) then attributes set on the instance."
    names = list(getattr(type(cfg), "__annotations__", {}))
    names += [name for name in vars(cfg) if name not in names]
    return [(name, getattr(cfg, name)) for name in names if name not in SCENE_KEYWORDS and not name.startswith("_")]


def _entity_line(name, value) -> str:
    "``key: description`` of one entity cfg (a recorder's label, plus what the builder set on it)."
    return f"{name}: {json.dumps(_value(value), sort_keys=True)}"


def _scene_call(journal, cfg):
    "The scene cfg as ``InteractiveScene`` receives it: its entity lines in order and its keywords."
    journal.call("InteractiveScene(cfg)", [_entity_line(k, v) for k, v in _entities(cfg)],
                 {k: getattr(cfg, k) for k in SCENE_KEYWORDS if k in vars(cfg)})


# ---------------------------------------------------------------------------------------------------------- DROID

@functools.lru_cache(maxsize=1)
def _catalog():
    from realm.assets.catalog import Catalog

    return Catalog.load()


def _executable_tasks(robot: str = "DROID") -> list:
    "The twins ``robot`` executes (its robot data, realm/config/robot_tasks.yaml)."
    from realm.environments.availability import require_droid_task_execution
    from realm.eval import SUPPORTED_TASKS

    tasks = []
    for task in SUPPORTED_TASKS:
        try:
            require_droid_task_execution(task, robot=robot)
        except NotImplementedError:
            continue
        tasks.append(task)
    return tasks


@functools.lru_cache(maxsize=None)
def _droid_waves(kind: str) -> tuple:
    """((case, wave plan), ...): every wave ``realm.eval`` builds for one wave of NUM_ENVS rollouts per task and
    engine (host only: built before any stand-in is installed)."""
    from realm.assets.shipped import engine_plan
    from realm.environments.planner import PlanRequest, build_plan, default_background
    from realm.environments.waves import wave_plans, wave_size
    from realm.eval import DEFAULT_CONFIG_ROOT, _resolve_task_cfg_path

    def bodies(spec):
        return _catalog().get(spec.asset).bodies if spec.kind == "simready" else 1

    out = []
    for task in _executable_tasks():
        cfg = _resolve_task_cfg_path(droid_task_cfg(task), DEFAULT_CONFIG_ROOT)
        background = default_background(cfg, DEFAULT_CONFIG_ROOT)
        for engine in ENGINES:
            size = wave_size(kind, "droid", NUM_ENVS, background)
            request = PlanRequest(cfg, kind, size, np.random.default_rng(SEED), catalog=_catalog(), robot="DROID",
                                  seed=SEED)
            try:
                plan = build_plan(replace(request, run_ids=list(range(size))))
            except NotImplementedError:                    # the planner refuses this cell: no build
                continue
            for spec in plan.env_specs:
                spec.extras.setdefault("background", background)
            for i, wave in enumerate(wave_plans(engine_plan(plan, engine), engine, bodies)):
                out.append((f"{task}/{kind}/{engine}/w{i}", engine_plan(wave, engine)))
    return tuple(out)


class _FakeAsset:
    "A built asset: the after-reset lookups the builder makes on it go to the journal."

    def __init__(self, journal, key):
        self.journal, self.key = journal, key
        self.body_names = []
        self.cfg = _SetRecorder(journal, key)

    def find_joints(self, names, preserve_order=False):
        self.journal.call(f"{self.key}.find_joints", names)
        return [0] * len(names), list(names)


class _SetRecorder:
    def __init__(self, journal, key):
        object.__setattr__(self, "_where", (journal, key))

    def __setattr__(self, name, value):
        journal, key = self._where
        journal.call(f"{key}.cfg.{name}=", value)


class _FakeScene:
    "An ``InteractiveScene`` over the recorded cfg: construction, lookups and updates go to the journal."

    journal = None

    def __init__(self, cfg):
        _scene_call(self.journal, cfg)
        self.journal.call("scene class", type(self).__qualname__)
        self.num_envs = cfg.num_envs
        self.env_prim_paths = [f"/World/envs/env_{i}" for i in range(cfg.num_envs)]
        self.env_regex_ns = "/World/envs/env_.*"
        self.env_origins = np.zeros((cfg.num_envs, 3))
        self.stage = NS(GetPrimAtPath=lambda path: None)

    def __getitem__(self, key):
        self.journal.call("scene[]", key)
        return _FakeAsset(self.journal, key)

    def update(self, dt):
        self.journal.call("scene.update", dt)


class _SceneCfg:
    "``InteractiveSceneCfg``: the keywords it is built with become attributes, as a configclass's do."

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


def _droid_stand_ins(monkeypatch, journal):
    "``realm.sim.scene_builder`` imported over the stand-ins, its simulator-facing names recording into ``journal``."
    import realm.sim.newton_setup as newton_setup
    import realm.sim.scene_builder as sb

    def contacts(layout, definition, main_names, target_name, *factories, link_path=None):
        journal.call("contact_sensor_cfgs", sorted(main_names), target_name, link_path)
        fingers = [f"contact_finger_{i}" for i in range(len(definition.finger_links))]
        keys = fingers + ["contact_robot_main"] + (["contact_robot_target"] if target_name else []) + [
            "contact_robot_self"]
        return (NS(finger_keys=fingers, robot_main_key="contact_robot_main", robot_self_key="contact_robot_self",
                   robot_target_key="contact_robot_target" if target_name else None),
                {key: Tag(label=f"contact_sensor_cfgs:{key}") for key in keys})

    def background(name, **kwargs):
        journal.call("background_entities", name, **kwargs)
        out = {f"<backdrop:{name}>": Tag(label=f"background_entities:{name}")}
        if name.startswith("hdri:"):
            out["light"] = Tag(label="background_entities:light")
        return out

    def object_cfg(spec, prim_path, preset, catalog, one_body=None):
        tag = journal.call("object_cfg", spec, prim_path, preset, one_body=one_body)
        return Tag(label=tag.label, spawn=Tag(label="spawn", visible=True)), not spec.fixed_base

    class FakeSim:
        device = "cpu"
        has_gui = False

        def reset(self):
            journal.call("sim.reset")

        def get_physics_dt(self):
            return 1 / 120

    scene_class = type("InteractiveScene", (_FakeScene,), {"journal": journal})
    names = dict(
        make_simulation_context=journal.recorder("make_simulation_context", lambda *a, **k: FakeSim()),
        object_cfg=object_cfg, slot_cfg=journal.recorder("slot_cfg"), support_cfg=journal.recorder("support_cfg"),
        build_articulation_cfg=journal.recorder("build_articulation_cfg"), camera_cfg=journal.recorder("camera_cfg"),
        build_renderer_cfg=journal.recorder("build_renderer_cfg"), light_asset_cfg=journal.recorder("light_asset_cfg"),
        background_entities=background, contact_sensor_cfgs=contacts,
        robot_link_path=lambda definition, family, link: f"<{family}>/{link}",
        with_visual_material=journal.recorder("with_visual_material"),
        studio_table_material=journal.recorder("studio_table_material"),
        AssetBaseCfg=journal.recorder("AssetBaseCfg"),
        sim_utils=NS(GroundPlaneCfg=journal.recorder("GroundPlaneCfg"),
                     RigidBodyMaterialCfg=journal.recorder("RigidBodyMaterialCfg"),
                     MultiAssetSpawnerCfg=journal.recorder("MultiAssetSpawnerCfg")),
        CloneCfg=journal.recorder("CloneCfg"), InclusionSet=journal.recorder("InclusionSet"),
        configclass=lambda cls: cls, InteractiveSceneCfg=_SceneCfg, InteractiveScene=scene_class,
        SimulationContext=NS(clear_instance=journal.recorder("SimulationContext.clear_instance")),
        importlib=NS(import_module=lambda module: NS(**{name: journal.recorder(f"{module}.{name}")
                                                        for name in ("install", "patch", "apply")})),
        drop_room_prims=lambda stage, env_paths, rooms: journal.call("drop_room_prims", len(env_paths), rooms),
        label_prims=lambda stage, labels, required_prefix=None: journal.call(
            "label_prims", _sha(labels), len(labels), required_prefix=required_prefix),
        Usd=NS(PrimRange=journal.recorder("Usd.PrimRange", lambda root: [])),
        apply_ambient_light=journal.recorder("apply_ambient_light"),
        _robot_ids=journal.recorder("_robot_ids", lambda robot, definition: ([0] * definition.num_arm_joints, [7],
                                                                             [8, 9], [10], [0])),
        instance_env_map=journal.recorder("instance_env_map", lambda asset, origins, env_ids: list(env_ids)),
        _object_handles=journal.recorder("_object_handles", lambda scene, plan, *a: ({}, [{} for _ in
                                                                                         plan.env_specs])),
        capture_physics_baseline=journal.recorder("capture_physics_baseline", lambda h: {}),
        SceneHandles=lambda **kwargs: (journal.call("SceneHandles", sorted(kwargs)), NS(**kwargs))[1],
    )
    for name, value in names.items():
        assert hasattr(sb, name), f"realm.sim.scene_builder has no {name}: update this recorder"
        monkeypatch.setattr(sb, name, value)
    monkeypatch.setattr(newton_setup, "before_reset", journal.recorder("newton_setup.before_reset"))
    monkeypatch.setattr(newton_setup, "after_reset", journal.recorder("newton_setup.after_reset"))
    return sb


def _droid_journal(sb, journal, plan, engine, camera_setup) -> list:
    from realm.sim.presets import PRESETS

    journal.clear()
    try:
        sb.build_scene(plan, PRESETS[engine], camera_setup, catalog=_catalog())
    except Exception as exc:  # noqa: BLE001 (a refusal is part of the record)
        journal.call("raised", type(exc).__name__, str(exc)[:200])
    return list(journal)


def droid_journals(simulator_monkeypatch, kinds) -> dict:
    "{case: journal} of every DROID wave of ``kinds``, plus one blind wave per engine."
    waves = {kind: _droid_waves(kind) for kind in kinds}   # host plans first: no stand-in reaches the planner
    from tests.fakes.simulator import stand_ins

    generator = stand_ins(simulator_monkeypatch)
    next(generator)
    journal = Journal()
    try:
        sb = _droid_stand_ins(simulator_monkeypatch, journal)
        out = {}
        for kind in kinds:
            for case, plan in waves[kind]:
                engine = case.split("/")[-2]
                out[case] = _droid_journal(sb, journal, plan, engine, CAMERAS)
                if kind == "Default" and case.startswith(_executable_tasks()[0] + "/"):   # the ambient term off
                    out[case + "/blind"] = _droid_journal(sb, journal, plan, engine, BLIND)
    finally:
        next(generator, None)
    return out


# --------------------------------------------------------------------------------------------------------- shared

class _Done(Exception):
    "Raised where the shared build hands its cfg to ``InteractiveScene``."


def _shared_cases() -> list:
    """(robot, task, background, kind) of every shared case: runnable twins x 17 kinds, native tasks x a kind
    per path the builder takes (rooms, V-BG, distractor swaps, scale, physics, light)."""

    out = [(robot, f"REALM_DROID10_TWIN/{task}/default.yaml", "studio", kind) for robot in SHARED_ROBOTS
           for task in _executable_tasks(robot) for kind in SUPPORTED_PERTURBATIONS]
    out += [(robot, task, background, kind) for robot, task, background in SHARED_NATIVE
            for kind in SHARED_NATIVE_KINDS]
    return out


def _put(cfg, key, value):
    "Set an entity on a cfg object or into a slot dict (whichever the builder hands the recorder)."
    if isinstance(cfg, dict):
        cfg[key] = value
    else:
        setattr(cfg, key, value)


def _shared_provider(scene):
    "The shared engine's entity provider class (the per-wave object ``build_scene`` hands the one builder)."
    return scene.SharedScene


def _shared_stand_ins(monkeypatch, journal):
    """``realm.environments.env`` over ``tests/fakes/task_env.py``'s stand-ins, the asset-reading leaves of the
    shared build recording into ``journal`` (no registry asset is opened or fetched)."""
    from tests.fakes import task_env as harness

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    module, _ = harness.load(monkeypatch)
    scene = sys.modules["realm.sim.shared_scene"]
    twins = sys.modules["realm.sim.shared_twins"]
    provider = _shared_provider(scene)
    C = harness.Cfg

    def entity(name):
        def make(*args, **kwargs):
            tag = journal.call(name, *args, **kwargs)
            return Tag(label=tag.label, spawn=Tag(label="spawn", intensity=1.0, color=None))
        return make

    def obj_cfg(fields, key, backend):
        tag = journal.call("twins.object_cfg", f"{fields['name']}#{_sha(fields)}", key, backend)
        if key == "BimanTable":       # the twin's surface: its spawner gets the support material
            return Tag(label=tag.label, spawn=Tag(label=f"{tag.label}.spawn")), dict(twin=True)
        return Tag(label=tag.label), dict(twin=True)

    def support_material(spawn, material):
        return Tag(label=journal.call("with_support_material", spawn, material).label)

    def collision(cfg, robot, obstacles, ignored=()):
        journal.call("configure_collision_sensors", robot.name, list(obstacles), list(ignored))
        _put(cfg, "collision_arm_*", Tag(label="configure_collision_sensors"))
        return ["collision_arm_*"], None, 0, list(obstacles) + list(ignored)

    def spawn(o, knobs):
        journal.call("asset_lib.spawn_cfg", o["name"], o["asset"])
        return Tag(label="spawn:" + o["name"]), dict(placeholder=False)

    def from_info(cls, name, o, key, fixed, info):
        return NS(key=key, role=o.get("role"), is_articulation=bool(o.get("articulated")), twin=None,
                  articulated=dict(links={"root": ""}), with_centre_offset=lambda offset: None)

    def articulated(self, o, key, spawn_cfg, obj, pos, rot):
        tag = journal.call("_articulated_cfg", o["name"], key, spawn_cfg, pos, rot)
        return Tag(label=tag.label), None

    def interactive_scene(cfg):
        _scene_call(journal, cfg)
        raise _Done

    monkeypatch.setattr(scene, "object_cfg", obj_cfg)
    monkeypatch.setattr(twins, "object_cfg", obj_cfg)
    monkeypatch.setattr(twins, "with_support_material", support_material)
    monkeypatch.setattr(scene, "entities", lambda background, **k: {"<panorama>": entity("twins.entities")(
        background, **k), "light": Tag(label="twins.entities:light")})
    monkeypatch.setattr(scene.asset_lib, "spawn_cfg", spawn)
    monkeypatch.setattr(scene, "object_spawn_cfg", lambda backend, spawn_cfg, **k: (
        journal.call("object_spawn_cfg", backend, spawn_cfg, **k), spawn_cfg)[1])
    monkeypatch.setattr(scene.SceneObject, "from_info", classmethod(from_info))
    monkeypatch.setattr(provider, "_articulated_cfg", articulated)
    monkeypatch.setattr(scene, "configure_collision_sensors", collision)
    for name in ("hdri_entities", "studio_lights", "room_walls"):
        monkeypatch.setattr(scene, name, (lambda name: lambda *a, **k: {f"<{name}>": entity(name)(*a, **k)})(name))
    monkeypatch.setattr(scene, "room_entity", entity("room_entity"))
    monkeypatch.setattr(scene, "work_light_entity", entity("work_light_entity"))
    monkeypatch.setattr(scene, "robot_cfg", lambda backend, robot, cfg: journal.call("robot_cfg", backend, robot.name))
    monkeypatch.setattr(scene, "renderer_cfg", entity("renderer_cfg"))
    monkeypatch.setattr(scene, "camera_cfg", lambda *a, **k: Tag(label=entity("camera_cfg")(*a, **k).label))
    monkeypatch.setattr(scene, "InteractiveScene", interactive_scene)
    monkeypatch.setattr(C, "InitialStateCfg", C, raising=False)
    monkeypatch.setattr(C, "replace", lambda self, **k: type(self)(**{**vars(self), **k}), raising=False)
    return module, harness


def shared_journals(monkeypatch, selected) -> dict:
    "{case: journal} of the shared entity build up to ``InteractiveScene``, for ``selected`` cases."
    journal = Journal()
    module, harness = _shared_stand_ins(monkeypatch, journal)

    def camera_cfgs(robot, **kwargs):
        journal.call("camera_cfgs", **kwargs)
        robot.camera_crops = {}
        return {key: Tag(label=f"camera_cfgs:{key}") for key in CAMERA_KEYS}

    out = {}
    for robot, task, background, kind in selected:
        for family in ENGINES:
            journal.clear()
            monkeypatch.setattr(sys.modules["realm.sim.launcher"], "_BACKEND", harness.backend_of(family))
            monkeypatch.setattr(harness.SimulationContext, "journal", [])
            try:
                plan = harness.plan_of(task, robot, (0,), kind, 0)
                monkeypatch.setattr(type(profiles()[robot]()), "camera_cfgs", camera_cfgs)
                module.shared_env(task, robot=robot, num_envs=1, seed=0, device="cpu", cameras=True, plan=plan,
                               record_plan=False, background=background, backend=harness.backend_of(family))
                journal.call("no InteractiveScene")
            except _Done:
                pass
            except Exception as exc:  # noqa: BLE001 (a refusal is part of the record)
                journal.call("raised", type(exc).__name__, str(exc)[:200])
            out[f"{robot}/{task}/{background}/{kind}/{family}"] = list(journal)
    return out


def shared_construction(monkeypatch, task, family, perturbation, background="studio") -> list:
    """The shared build's steps after its cfg, in order, over ``tests/fakes/task_env.py`` (segmentation on): the
    two common stage edits, the shared ones, and the simulator calls the harness journals (reset bracket, reads)."""
    from tests.fakes import task_env as harness

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    module, journal = harness.load(monkeypatch)
    scene = sys.modules["realm.sim.shared_scene"]
    physics = sys.modules["realm.sim.shared_physics"]

    def step(name, base=None, keep=lambda *a, **k: ()):
        def record(*args, **kwargs):
            journal.append((name, *keep(*args, **kwargs)))
            return None if base is None else base(*args, **kwargs)
        return record

    for module_name in ("realm.sim.shared_scene", "realm.sim.scene_builder"):
        found = sys.modules.get(module_name)
        if found is not None and hasattr(found, "drop_room_prims"):
            monkeypatch.setattr(found, "drop_room_prims", step("drop_room_prims", keep=lambda stage, paths, rooms: (
                len(paths), list(rooms))))
        if found is not None and hasattr(found, "label_prims"):
            monkeypatch.setattr(found, "label_prims", step("label_prims", keep=lambda stage, labels, *a, **k: (
                len(labels),)))
    provider = _shared_provider(scene)
    monkeypatch.setattr(provider, "_apply_look", step("_apply_look", provider._apply_look))
    for name in ("tune_pads", "belt_speed"):
        monkeypatch.setattr(physics.PhysicsEdits, name, step(name, getattr(physics.PhysicsEdits, name)))
    monkeypatch.setattr(scene, "make_fluid", step("make_fluid", scene.make_fluid))
    robot = type(profiles()["G1D"]())
    monkeypatch.setattr(robot, "configure_articulation", step("configure_articulation",
                                                              robot.configure_articulation))
    harness.open_env(monkeypatch, module, journal, task, family=family, perturbation=perturbation,
                     segmentation=True, background=background)
    return [list(entry) for entry in journal]


#: The shared construction after the cfg, pinned (simulator reads after the reset as tests/test_shared_env_order.py).
CONSTRUCTION = {
    ("G1/put_fruit_on_plate", "physx", "Default"): [
        ["label_prims", 5], ["_apply_look"], ["tune_pads"], ["belt_speed"],             # no room: nothing dropped
        ["configure_articulation"], ["make_fluid"],
        ["sim", "reset"], ["scene", "update", 0.0], ["apple", "data.body_mass"], ["apple", "data.body_inertia"],
        ["collision_arm_0", "data"], ["robot", "data.joint_vel_limits"]],
    ("REALM_DROID10_TWIN/pick_spoon/default.yaml", "newton", "V-BG"): [
        ["drop_room_prims", 1, ["office"]], ["label_prims", 7], ["_apply_look"], ["tune_pads"], ["belt_speed"],
        ["make_fluid"],
        ["newton", "before_reset"], ["sim", "reset"], ["newton", "after_reset"], ["scene", "update", 0.0],
        ["teaspoon", "data.body_mass"], ["teaspoon", "data.body_inertia"], ["collision_arm_0", "data"],
        ["robot", "data.joint_vel_limits"]],
}


@pytest.mark.parametrize("task,family,perturbation", list(CONSTRUCTION))
@needs_shared
def test_shared_construction_steps_are_pinned(monkeypatch, task, family, perturbation):
    assert shared_construction(monkeypatch, task, family, perturbation) == CONSTRUCTION[task, family, perturbation]


def _shared_record(entries) -> dict:
    """A shared case as pinned: the entity keys in order, each entity's description by key, the scene keywords, and
    the other calls as a sorted list. A reordering of entities or calls changes ``order`` only."""
    scene = next((e for e in entries if e[0] == "InteractiveScene(cfg)"), None)
    calls = sorted((json.dumps(e, sort_keys=True) for e in entries if e is not scene))
    if scene is None:
        return {"calls": calls}
    lines = [line.split(": ", 1) for line in scene[1][0]]
    return {"order": [key for key, _ in lines], "entities": dict(lines), "keywords": scene[1][1], "calls": calls}



# ---------------------------------------------------------------------------------------------------------- pins

#: Cases kept readable in full in the pins (the structure a digest stands for).
DROID_EXAMPLES = ("put_green_block_into_bowl/Default/physx/w0", "put_green_block_into_bowl/Default/newton/w0")
SHARED_EXAMPLES = ("G1D/REALM_DROID10_TWIN/pick_spoon/default.yaml/studio/V-BG/physx",
                   "G1D/G1D_DATA/conveyor_klt/studio/Default/newton",
                   "G1D/G1_ST/pour_pills_into_box/studio/Default/physx")


def _load() -> dict:
    return json.loads(PINS.read_text())


def _call_digests(journal) -> list:
    return [_sha(entry)[:8] for entry in journal]


def _shared_pin(record) -> dict:
    """A shared case's pin: its entity order (a digest into ``shared_orders``) and one digest of everything else
    (each entity's description by key, the scene keywords, the sorted calls)."""
    rest = {key: value for key, value in record.items() if key != "order"}
    return {"order": _sha(record["order"]) if "order" in record else None, "rest": _sha(rest)}


def _dump(pins) -> str:
    "One line per case (a diff shows the cases that changed); the examples indented."
    lines = ["{"]
    for i, (key, value) in enumerate(sorted(pins.items())):
        if key.endswith("_examples"):
            body = json.dumps(value, indent=1, sort_keys=True)
        else:
            body = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, sort_keys=True, separators=(',', ':'))}"
                                      for k, v in sorted(value.items())) + "\n}"
        lines.append(f"{json.dumps(key)}: {body}" + ("," if i < len(pins) - 1 else ""))
    return "\n".join(lines) + "\n}\n"


@pytest.mark.sweep(*cases(kind=("Default", "V-BG", "VB-MOBJ", "B-HOBJ")))
@pytest.mark.parametrize("kind", SUPPORTED_PERTURBATIONS)
def test_droid_build_calls_are_pinned(monkeypatch, kind):
    pins = _load()
    journals = json.loads(json.dumps(droid_journals(monkeypatch, (kind,))))
    expected = {case: pins["droid_calls"][d] for case, d in pins["droid"].items() if case.split("/")[1] == kind}
    assert len(journals) == pins["droid_counts"][kind], "the sweep's case count changed (rule 8)"
    assert set(journals) == set(expected)
    for case in sorted(expected):
        got = _call_digests(journals[case])
        if got != expected[case]:
            i = next((i for i, (a, b) in enumerate(zip(got, expected[case])) if a != b),
                     min(len(got), len(expected[case])))
            pytest.fail(f"{case} builds differently from call {i} on: now {journals[case][i:i + 2]} "
                        f"({len(got)} calls, pinned {len(expected[case])})")


@pytest.mark.sweep(*cases(robot=("G1D",)))
@pytest.mark.parametrize("robot", SHARED_ROBOTS)
@needs_shared
def test_shared_build_calls_are_pinned(monkeypatch, robot):
    pins = _load()
    selected = [c for c in _shared_cases() if c[0] == robot]
    records = {case: _shared_record(json.loads(json.dumps(j)))
               for case, j in shared_journals(monkeypatch, selected).items()}
    expected = {case: pin for case, pin in pins["shared"].items() if case.split("/")[0] == robot}
    assert len(records) == pins["shared_counts"][robot], "the sweep's case count changed (rule 8)"
    assert set(records) == set(expected)
    for case in sorted(expected):
        pin, record = expected[case], records[case]
        if pin["order"] is not None:
            assert record.get("order") == pins["shared_orders"][pin["order"]], f"{case}: entity order"
        assert _shared_pin(record) == pin, f"{case}: {json.dumps(record)[:3000]}"


def _write():
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    try:
        droid = json.loads(json.dumps(droid_journals(mp, tuple(SUPPORTED_PERTURBATIONS))))
    finally:
        mp.undo()
    calls = {case: _call_digests(j) for case, j in droid.items()}
    mp = MonkeyPatch()
    try:    # a tree without the shared engine pins its DROID builds only
        shared = {case: _shared_record(json.loads(json.dumps(j)))
                  for case, j in shared_journals(mp, _shared_cases()).items()} if SHARED else {}
    finally:
        mp.undo()
    pins = {
        "droid_counts": {kind: sum(case.split("/")[1] == kind for case in droid) for kind in SUPPORTED_PERTURBATIONS},
        "droid": {case: _sha(c) for case, c in calls.items()},
        "droid_calls": {_sha(c): c for c in calls.values()},
        "droid_examples": {case: droid[case] for case in DROID_EXAMPLES},
        "shared_counts": {robot: sum(case.split("/")[0] == robot for case in shared) for robot in SHARED_ROBOTS},
        "shared": {case: _shared_pin(r) for case, r in shared.items()},
        "shared_orders": {_sha(r["order"]): r["order"] for r in shared.values() if "order" in r},
        "shared_examples": {case: shared[case] for case in SHARED_EXAMPLES if SHARED},
    }
    PINS.write_text(_dump(pins))
    print(f"wrote {PINS}: {len(droid)} DROID cases ({len(pins['droid_calls'])} distinct builds), "
          f"{len(shared)} shared cases ({len(pins['shared_orders'])} distinct entity orders)")


if __name__ == "__main__":
    if "--write" in sys.argv:
        _write()
