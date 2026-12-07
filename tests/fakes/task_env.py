"""The shared robots' env (``env.shared_env``) on the host, over recording stand-ins for the simulator.

:func:`load` imports the shared scene modules (``realm.sim.shared_scene`` and its siblings) against stand-in ``isaaclab`` / ``pxr`` / ``torch`` modules (NumPy
behind the few ``torch`` functions the env calls); the ``realm`` modules that import added are dropped when the test
ends, so no later test sees a module bound to a stand-in.
:func:`open_env` builds a wave through the env's own constructor over a real robot, task spec, plan, rubric
and joint layout; the scene entities (:func:`_scene_parts`), the scene, the simulation context, the stage, the
articulations, contact sensors and cameras are fakes that write into one journal, so a test reads the order of
every simulator read and write (``tests/fakes/sim_data.py``). :func:`construct` runs the constructor only up
to where the simulation would start.

These are the one place that knows how the shared env is composed: the tests drive construction, ``reset`` and
``step`` and read the journal, so a change to how the env is composed changes this module, not the tests.
"""
from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import numpy as np

from tests.fakes.sim_data import FakeArticulation, FakeCamera, FakeSensor, FakeTensor, Journal
from tests.fakes.simulator import StubModule, _Finder, is_simulator

#: The camera keys a fake wave has, with their frame size (W, H) before the robot's crop.
CAMERAS = ("head_left", "left_wrist", "right_wrist")
FRAME = (32, 24)


class Stop(Exception):
    "Raised by the fake ``SimulationContext``: a constructor test ends where the simulation would start."


def _tensor(values, dtype=None):
    return np.array(values, dtype=dtype).view(FakeTensor)


def _torch():
    "The ``torch`` functions the shared env's reset / step / scoring call, on NumPy."
    def as_tensor(data, device=None, dtype=None):
        return np.asarray(data, dtype=dtype).view(FakeTensor)

    return dict(
        Tensor=type("Tensor", (), {}),       # what array libraries test ``isinstance`` against; no array is one
        as_tensor=as_tensor,
        tensor=lambda data, device=None, dtype=None: _tensor(data, dtype),
        long=np.int64,
        zeros=lambda *shape, device=None, dtype=None: np.zeros(shape, dtype=dtype).view(FakeTensor),
        zeros_like=lambda x: np.zeros_like(np.asarray(x)).view(FakeTensor),
        stack=lambda xs, dim=0: np.stack([np.asarray(x) for x in xs], axis=dim).view(FakeTensor),
        cat=lambda xs: np.concatenate([np.asarray(x) for x in xs]).view(FakeTensor),
        linalg=SimpleNamespace(vector_norm=lambda x, dim: np.linalg.norm(np.asarray(x), axis=dim).view(FakeTensor)),
        minimum=lambda a, b: np.minimum(np.asarray(a), np.asarray(b)).view(FakeTensor),
        maximum=lambda a, b: np.maximum(np.asarray(a), np.asarray(b)).view(FakeTensor),
    )


class _Absent:
    "A simulator name the host does not have: importing it works, using it fails."

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attribute):
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        raise AssertionError(f"the host test reached {self._name}.{attribute}")

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"the host test called {self._name}")


class Cfg(SimpleNamespace):
    "An Isaac Lab configclass: the keywords it was built with."


class SimulationContext:
    """Records the cfg it is built with into ``built``; without a ``journal`` it stops the constructor
    (:class:`Stop`), with one it starts a :class:`FakeSim` writing there."""
    built = []
    journal = None

    def __new__(cls, cfg):
        cls.built.append(cfg)
        if cls.journal is None:
            raise Stop(cfg)
        return FakeSim(cls.journal)

    @staticmethod
    def instance():
        return None

    @classmethod
    def clear_instance(cls):
        if cls.journal is not None:
            cls.journal.append(("SimulationContext", "clear_instance"))



def _modules(journal):
    absent = {name: _Absent(name) for name in ("Gf", "Sdf", "Usd", "UsdGeom", "UsdShade", "UsdPhysics", "Vt",
                                               "PhysxSchema")}

    def update_batch(cameras, dt):
        journal.append(("cameras", "update_batch", len(cameras), dt))

    return {
        "torch": _torch(),
        "pxr": absent,
        "isaaclab": {},
        "isaaclab.sim": dict(RigidBodyMaterialCfg=Cfg, SimulationCfg=Cfg, SimulationContext=SimulationContext,
                             create_new_stage=lambda: None, get_current_stage=FakeStage),
        "isaaclab.scene": dict(InteractiveScene=lambda cfg: FakeScene(_scene_entities(cfg), _origins(cfg), journal),
                               InteractiveSceneCfg=Cfg),
        "isaaclab.utils": dict(configclass=lambda cls: cls),       # the scene cfg class keeps its entity fields
        "isaaclab.cloner": dict(CloneCfg=Cfg, InclusionSet=Cfg),
        "isaaclab.actuators": dict(ImplicitActuatorCfg=Cfg),
        "isaaclab.assets": dict(ArticulationCfg=Cfg, AssetBaseCfg=Cfg, RigidObjectCfg=Cfg),
        "isaaclab.sensors": dict(ContactSensorCfg=Cfg, SensorBase=SimpleNamespace(update_batch=update_batch)),
        "isaaclab.app": dict(add_launcher_args=lambda parser: None, launch_simulation=_Absent("launch_simulation")),
        "isaaclab_physx": {},
        "isaaclab_physx.physics": dict(PhysxCfg=Cfg),
        "omni": {},
        "omni.usd": dict(get_context=lambda: SimpleNamespace(get_stage=lambda: None)),   # no Kit: Isaac Lab's stage
        "isaaclab_newton": {},
        "isaaclab_newton.physics": dict(MJWarpSolverCfg=Cfg, NewtonCfg=Cfg, NewtonCollisionPipelineCfg=Cfg),
    }


def _keep_until_teardown(monkeypatch, name):
    "A module imported during the test: removed from ``sys.modules`` and from its package afterwards."
    module = sys.modules.pop(name)
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent in sys.modules and getattr(sys.modules[parent], child, None) is module:
        delattr(sys.modules[parent], child)
        monkeypatch.setattr(sys.modules[parent], child, module, raising=False)


def load(monkeypatch):
    """``realm.environments.env`` imported against the stand-ins; returns ``(module, journal)`` (a
    :class:`~tests.fakes.sim_data.Journal`: ``journal.values`` holds the arguments of every recorded write)."""
    journal = Journal()
    SimulationContext.built, SimulationContext.journal = [], None
    stubs = _modules(journal)
    for name in [name for name in sys.modules if is_simulator(name)]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])   # any other simulator module: stand-ins
    for name, attributes in stubs.items():
        module = StubModule(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    for name in stubs:
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, sys.modules[name])
    monkeypatch.delitem(sys.modules, "realm.environments.env", raising=False)
    before = set(sys.modules)
    module = importlib.import_module("realm.environments.env")
    added = set(sys.modules) - before
    dropped = (n for n in added if n == "realm" or n.startswith("realm.") or is_simulator(n))
    for name in sorted(dropped, key=len, reverse=True):
        _keep_until_teardown(monkeypatch, name)
    return module, journal


TABLE = "{ENV_REGEX_NS}/BimanTable"


class FakeStage:
    "A USD stage holding no prims: every lookup is invalid, a traversal is empty."

    def GetPrimAtPath(self, path):
        return SimpleNamespace(IsValid=lambda: False)

    def Traverse(self):
        return []


def _scene_entities(cfg):
    "The entities of a scene cfg (``realm.sim.scene_builder.scene_cfg``): its class's fields, in order."
    return {key: getattr(cfg, key) for key in type(cfg).__annotations__}


def _origins(cfg):
    "Env origins on a line, ``cfg.env_spacing`` apart."
    return np.c_[np.arange(cfg.num_envs) * cfg.env_spacing, np.zeros((cfg.num_envs, 2))]


class FakeScene:
    "An ``InteractiveScene``: assets by key; buffer writes, updates and resets go to the journal."

    def __init__(self, assets, origins, journal):
        self.assets = dict(assets)
        self.env_origins = _tensor(origins)
        self.env_prim_paths = [f"/World/envs/env_{i}" for i in range(len(origins))]
        self.stage = FakeStage()
        self.journal = journal

    def __getitem__(self, key):
        return self.assets[key]

    def keys(self):
        return self.assets.keys()

    def write_data_to_sim(self):
        self.journal.append(("scene", "write_data_to_sim"))

    def update(self, dt):
        self.journal.append(("scene", "update", dt))

    def reset(self):
        self.journal.append(("scene", "reset"))


class FakeSim:
    "A ``SimulationContext`` after start-up (headless): steps, renders, forwards and the teardown's stop go to the journal."

    has_gui = False

    def __init__(self, journal):
        self.journal = journal

    def stop(self):
        self.journal.append(("sim", "stop"))

    def step(self, render):
        self.journal.append(("sim", "step", render))

    def render(self):
        self.journal.append(("sim", "render"))

    def forward(self):
        self.journal.append(("sim", "forward"))

    def reset(self):
        self.journal.append(("sim", "reset"))


def twin_object(name, spec):
    "A DROID twin's SceneObject: one rigid body at its prim, planned at the spec's position and orientation."
    from realm.environments.spec import ObjectSpec
    from realm.sim.scene_object import SceneObject, TwinBody

    fields = spec["asset"]["object"]
    twin = TwinBody(ObjectSpec(**fields), ("",), None, [*fields["position"], *fields["orientation"]])
    return SceneObject(name=name, spec=spec, key=f"obj_{name}", fixed=bool(spec.get("fixed_base")), kind=fields["kind"],
                       half_extents=(np.asarray(fields["bounding_box"]) / 2).tolist(), centre_offset=(0.0, 0.0, 0.0),
                       twin=twin)


def native_object(name, spec):
    "A registered or stand-in object's SceneObject: a box of the spec's bounding box at its root."
    from realm.sim.scene_object import SceneObject

    box = spec.get("bounding_box") or [0.05, 0.05, 0.05]
    return SceneObject(name=name, spec=spec, key=f"obj_{name}", fixed=bool(spec.get("fixed_base")), kind="usd",
                       half_extents=(np.asarray(box, float) / 2).tolist(), centre_offset=(0.0, 0.0, 0.0))


def _object_asset(obj, num_envs, rng):
    pose = np.tile(np.r_[0.4, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0], (num_envs, 1)) + rng.normal(0, 0.01, (num_envs, 7))
    return FakeArticulation(root_pose_w=pose, root_pos_w=pose[:, :3], root_quat_w=pose[:, 3:],
                            default_root_pose=pose, default_root_vel=np.zeros((num_envs, 6)),
                            root_vel_w=np.zeros((num_envs, 6)), body_mass=np.full((num_envs, 1), 0.2),
                            body_inertia=np.tile(np.eye(3).ravel() * 1e-4, (num_envs, 1, 1)))


def _robot_asset(robot, num_envs, rng):
    joints = [j for side in robot.sides for j in (*robot.arm_joints[side], *robot.finger_joints[side])]
    joints = ["torso_joint", *joints, *([robot.waist_joint] if robot.waist else [])]
    bodies = ["pelvis", *[link for side in robot.sides for link in robot.hand_links[side]]]
    n, j = num_envs, len(joints)
    return FakeArticulation(joint_names=joints, body_names=bodies, default_joint_pos=np.zeros((n, j)),
                            joint_pos=rng.normal(0, 0.1, (n, j)), joint_vel=np.zeros((n, j)),
                            joint_vel_limits=np.full((n, j), 2.0), body_pos_w=rng.normal(0, 0.1, (n, len(bodies), 3)))


def backend_of(family):
    from realm.sim import shared_backend as backend

    return backend.resolve("physx" if family == "physx" else "newton")


def plan_of(task, robot="G1D", run_ids=(0,), perturbation="Default", seed=0):
    from realm.environments.shared_planner import build_plan
    from realm.robots.registry import shared_profiles

    return build_plan(task, shared_profiles()[robot](), np.random.default_rng(seed), list(run_ids), perturbation, "studio")


def _scene_parts(journal, rng):
    """Stands in for the entities the env's provider gives the builder (``SharedScene.parts``): sets what it sets
    (objects, contact columns and filters, the collision sensor layout, the camera crops) and hands the fake
    assets to the fake ``InteractiveScene`` as the entities of the scene cfg."""
    def parts(env):
        from realm.environments.shared_scoring import SUCCESS_SENSOR_KEY, success_sensors

        num_envs, cameras = env.num_envs, env.wave.cameras
        specs = env.spec["objects"] + env.plan["pool"]
        env.objects = {o["name"]: (twin_object if o["asset"]["source"] == "droid_twin" else native_object)(o["name"], o)
                       for o in specs}
        env.placeholders = []
        env.hand_links = env.robot.hand_links
        main = [o["name"] for o in env.spec["objects"] if o["role"] == "main"]
        target = [o["name"] for o in env.spec["objects"] if o["role"] == "target"]
        rubric = env.spec.get("rubric") or {}
        extra = [n for pl in rubric.get("placements") or [] for n in pl[:2]] + (
            [rubric["pyramid"]["top"], *rubric["pyramid"]["bottom"]] if rubric.get("pyramid") else [])
        extra += [e["object"] for e in (rubric.get("success") or {}).get("all", ()) if e.get("no_finger_contact")]
        env.contact_objects = list(dict.fromkeys(main + target + extra))
        partners = [f"{{ENV_REGEX_NS}}/obj_{name}" for name in env.contact_objects]
        env.contact_cols = {name: [k] for k, name in enumerate(env.contact_objects)}
        env._contact_filters = {f"contact_{link}": partners for side in env.hand_links.values() for link in side}
        movable_main = bool(main) and not env.objects[main[0]].is_articulation
        env.main_contact_n_target = len(target) if movable_main else 0
        if movable_main and (target or env.backend.family != "newton"):
            env._contact_filters["contact_main"] = [f"{{ENV_REGEX_NS}}/obj_{name}" for name in target] + [TABLE]
        for name, on in success_sensors(env.spec).items():
            env._contact_filters[SUCCESS_SENSOR_KEY.format(name)] = [f"{{ENV_REGEX_NS}}/obj_{on}"]
        bodies = ["pelvis", *(link for side in env.hand_links.values() for link in side)]
        obstacles = [TABLE, "/World/ground"]
        env._collision_env_columns = len(obstacles) if env.backend.family == "newton" else None
        env._collision_layout = (["collision_arm_0"], np.ones((1, len(bodies)), bool), len(bodies),
                                 [f"{{ENV_REGEX_NS}}/Robot/{body}" for body in bodies] + obstacles)
        env._contact_filters["collision_arm_0"] = env._collision_layout[3]

        assets = {obj.key: _object_asset(obj, num_envs, rng).journal_into(journal, name)
                  for name, obj in env.objects.items()}
        assets["robot"] = _robot_asset(env.robot, num_envs, rng).journal_into(journal, "robot")
        for key, filters in env._contact_filters.items():
            sensor = FakeSensor(normal_force_matrix_w=rng.normal(0, 1, (num_envs, 1, len(filters), 3)),
                                net_normal_forces_w=rng.normal(0, 1, (num_envs, 1, 3)))
            sensor.filter_object_names = [path.rstrip("/").split("/")[-1] for path in filters]
            assets[key] = sensor.journal_into(journal, key)
        keys = CAMERAS if cameras else ()
        models = env.robot.camera_models(*FRAME, env.head_stereo)
        env.robot.camera_crops = {key: models[key]["crop"] for key in keys}
        env.robot.camera_outside, env.robot.camera_photometry = {}, {}
        for key in keys:
            width, height = models[key]["sensor_size"]
            poses = dict(pos_w=rng.normal(0, 0.1, (num_envs, 3)) + [0.0, 0.0, 1.2],
                         quat_w_world=np.tile([0.0, 0.0, 0.0, 1.0], (num_envs, 1)),
                         quat_w_opengl=np.tile([0.0, 0.0, 0.0, 1.0], (num_envs, 1)))
            camera = FakeCamera(rgb=rng.integers(0, 255, (num_envs, height, width, 4), dtype=np.uint8), poses=poses)
            camera.supports_batch_update = True
            assets[f"cam_{key}"] = camera.journal_into(journal, f"cam_{key}")
        return sys.modules["realm.sim.scene_builder"].SceneParts(
            stage={}, robot={}, support={}, objects=assets, cameras={}, sensors={})
    return parts


def open_env(monkeypatch, module, journal, task, robot="G1D", family="physx", run_ids=(0,), cameras=True, perf=(),
             seed=0, perturbation="Default", segmentation=False, background="studio"):
    """The shared env of ``task`` through its own constructor, launched for ``family``: the scene cfg is
    :func:`_scene_parts`', the scene, the simulation context, the stage and Newton's model hooks are fakes, so the
    construction's reads and writes are in ``journal`` too. Returns ``(env, scene)``."""
    from realm.sim import newton_setup
    from realm.sim import launcher

    monkeypatch.setattr(launcher, "_BACKEND", backend_of(family))
    monkeypatch.setattr(SimulationContext, "journal", journal)
    monkeypatch.setattr(newton_setup, "before_reset", lambda pad_links, cell="": journal.append(("newton", "before_reset")))
    monkeypatch.setattr(newton_setup, "after_reset", lambda tuning: journal.append(("newton", "after_reset")))
    scene, objects = sys.modules["realm.sim.shared_scene"], sys.modules["realm.sim.object_poses"]
    monkeypatch.setattr(scene.SharedScene, "parts", _scene_parts(journal, np.random.default_rng(seed)))
    monkeypatch.setattr(objects.ObjectPoses, "local_points", lambda poses, name: None)   # a box per object, no USD
    plan = plan_of(task, robot, run_ids, perturbation, seed)
    env = module.shared_env(task, robot=robot, num_envs=len(run_ids), seed=seed, device="cpu", cameras=cameras,
                         plan=plan, record_plan=False, perf=perf, backend=backend_of(family),
                         segmentation=segmentation, background=background)
    return env, env.scene


def build(monkeypatch, module, journal, task, **kwargs):
    "``open_env``, with the construction's journal cleared: what a test of reset / step starts from."
    env, scene = open_env(monkeypatch, module, journal, task, **kwargs)
    journal.clear()
    return env, scene


def construct(module, task, robot="G1D", family="physx", **kwargs):
    """The env's constructor on the host, for a wave of ``task``, launched for ``family``. The fake
    ``SimulationContext`` stops it (:class:`Stop`) where the simulation would start."""
    return module.shared_env(task, robot=robot, num_envs=1, device="cpu", backend=backend_of(family), record_plan=False,
                          **kwargs)


def actions(env, value=0.5):
    "One canonical action per env: the robot's start pose with every gripper half open."
    rows = np.tile(np.asarray(env.robot.start_canonical(), float), (env.num_envs, 1))
    rows[:, list(env.robot.gripper_indices)] = value
    return rows
