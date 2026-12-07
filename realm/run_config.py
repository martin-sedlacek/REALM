"""The run configuration of one evaluation cell, for both engines, built once at the entry point.

``ENTRY_DEFAULTS`` holds every default that differs by entry point or engine (planner A38.2): one row per
(entry, engine), one place per value. The seed (``DEFAULT_SEED``) and the robot's episode (``max_steps`` /
``horizon`` of ``DroidFranka`` and ``SharedSuiteRobot``) are the same at every entry. ``droid_identity`` / ``shared_identity`` are the manifests
``run_state.prepare_cell`` checks on resume, key for key.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Sequence

from realm.config.engine import RenderSettings, full_res_or_env
from realm.config.shared import DEFAULT_SEED, DROID_SUITE
from realm.environments.twin_transfer import is_twin
from realm.policy_conventions import DEFAULT_UNNORM_KEY
from realm.robots.droid_franka import DroidFranka
from realm.robots.manipulator import SharedSuiteRobot
from realm.robots.registry import is_shared_robot
from realm.sim.render_schedule import RENDER_SCHEDULE

#: The robot of each entry point when none is given: "api" realm.eval.evaluate, "cli" examples/02,
#: "cli_vector" examples/04, "campaign" tooling/campaign/eval_policy.
DEFAULT_ROBOT = dict(api="DROID", cli="DROID", cli_vector="DROID", campaign="G1D")
_DROID = dict(task=None, background=None, rendering_mode=None)
_SHARED = dict(task=f"{DROID_SUITE}/{{}}/default.yaml", background="studio", rendering_mode="quality")
_API = dict(repeats=1, num_envs=1, log_dir="/app/logs", host="127.0.0.1", resume=False, model_type="openpi", port=8000)
_CLI = dict(repeats=5, num_envs=1, host="127.0.0.1", resume=False, run_id=None,
            required=("model_type", "model_name", "port", "experiment_name"))
_VECTOR = dict(_CLI, repeats=25, num_envs=4, log_dir="/logs")
#: Per (entry, engine): what an argument left out resolves to; ``required``: the entry's mandatory flags. The seed
#: is one value for every entry (``DEFAULT_SEED``), the episode (``max_steps`` / ``horizon``) is the robot's
#: (``robot_episode``); ``entry_defaults`` adds both. ``task``: DROID's None and the shared robots' format are both
#: the twin of ``SUPPORTED_TASKS[task_id]`` (D8); ``background`` None: the stage's own; ``rendering_mode`` None: the
#: preset's. ``log_dir`` is the root of ``<log_dir>/<experiment_name>[/<model_name>][/<run_id>]`` (the campaign has no
#: model level).
ENTRY_DEFAULTS = {
    ("api", "droid"): dict(_DROID, **_API),
    ("api", "shared"): dict(_SHARED, **_API),
    ("cli", "droid"): dict(_DROID, **_CLI, log_dir="/app/logs"),
    ("cli", "shared"): dict(_SHARED, **_CLI, log_dir="/logs"),
    ("cli_vector", "droid"): dict(_DROID, **dict(_VECTOR, run_id="vec")),
    ("cli_vector", "shared"): dict(_SHARED, **_VECTOR),
    ("campaign", "shared"): dict(_SHARED, **dict(_API, repeats=8, num_envs=4, log_dir="outputs/eval",
                                                 host="localhost", resume=True),
                                 task=None, experiment_name="policy", run_id=None, required=("task",)),
}
#: What a twin task (``REALM_DROID10_TWIN/<task>/...``, given or the row's default) takes instead of its row, per
#: engine (d4b): its stage's own background (None), as DROID's rows have it, so a shared robot plans the twin as the
#: twin matrix does (``hdri:twin__<task>``); on the shared engine one env per wave (``twin_transfer.build_plan`` plans
#: one env).
TWIN_DEFAULTS = dict(droid=dict(background=None), shared=dict(background=None, num_envs=1))
#: The robot definition holding each engine's episode (``max_steps`` / ``horizon``, D9).
EPISODES = dict(droid=DroidFranka, shared=SharedSuiteRobot)


def engine_of(robot: str) -> str:
    "``shared`` for a shared-engine profile (``realm.robots.registry``), else ``droid``."
    return "shared" if is_shared_robot(robot) else "droid"


def robot_episode(robot: str) -> dict:
    "``max_steps`` / ``horizon`` of ``robot`` when none is given: its robot definition's (D9)."
    episode = EPISODES[engine_of(robot)]
    return dict(max_steps=episode.max_steps, horizon=episode.horizon)


def entry_defaults(entry: str, robot: Optional[str], task: Optional[str] = None) -> dict:
    """``ENTRY_DEFAULTS`` of ``entry`` for ``robot`` (None: the entry's robot), with the robot, the seed and the
    robot's episode; the twin defaults over it when the task (``task``, else the row's) is a twin."""
    robot = robot or DEFAULT_ROBOT[entry]
    engine = engine_of(robot)
    row = ENTRY_DEFAULTS[(entry, engine)]
    task = task or row["task"]
    twin = TWIN_DEFAULTS[engine] if task is not None and is_twin(task) else {}
    return dict(row, robot=robot, seed=DEFAULT_SEED, **robot_episode(robot), **twin)


_API = entry_defaults("api", None)
class CameraSetup(NamedTuple):
    """Which cameras a run needs: `render` False builds none (zero images), `record` False skips the video;
`depth` / `segmentation` are never persisted."""

    multi_view: bool = False
    render: bool = True
    record: bool = True
    depth: bool = False
    segmentation: bool = False


def films(cameras):
    "Whether a shared-engine run records video: it needs rendered cameras as well as ``record``."
    return cameras.record and cameras.render


@dataclass(frozen=True)
class PolicyConfig:
    """The policy server and its contract. ``jpeg`` / ``unnorm_key``: shared engine only."""

    model_type: str = _API["model_type"]
    host: str = _API["host"]
    port: int = _API["port"]
    horizon: int = _API["horizon"]
    batched: bool = False
    jpeg: bool = True
    unnorm_key: str = DEFAULT_UNNORM_KEY


@dataclass(frozen=True)
class RenderConfig:
    """When and how the cameras render (realm/sim/render_schedule.py); ``full_res`` None: ``REALM_FULL_RES == "1"``;
``shared_passes`` is recorded as given."""

    render_on_demand: bool = True
    n_pre_obs_renders: int = 2
    max_render_interval: int = 8
    video_every: int = 3
    quality: str = _SHARED["rendering_mode"]
    head_stereo: bool = False
    full_res: Optional[bool] = None
    shared_passes: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "full_res", full_res_or_env(self.full_res))

    @classmethod
    def from_passes(cls, passes: Optional[int], **fields) -> RenderConfig:
        "With ``passes`` given (the shared form: passes per query, negative to render every step) it sets both."
        if passes is not None:
            fields.update(render_on_demand=passes >= 0, shared_passes=passes,
                          n_pre_obs_renders=passes if passes >= 0 else cls.n_pre_obs_renders)
        return cls(**fields)

    @property
    def render_passes(self) -> int:
        "The shared engine's form: passes per query step, or a negative value to render every step."
        if self.shared_passes is not None:
            return self.shared_passes
        return self.n_pre_obs_renders if self.render_on_demand else -1


@dataclass(frozen=True)
class RunConfig:
    """One evaluation cell; ``task`` None: ``SUPPORTED_TASKS[task_id]``; ``backend`` None: the launched one."""

    task_id: int = 0
    task: Optional[str] = None
    perturbation: str = "Default"
    robot: str = "DROID"
    control: Optional[str] = None
    repeats: int = _API["repeats"]
    num_envs: int = _API["num_envs"]
    max_steps: int = _API["max_steps"]
    seed: int = _API["seed"]
    device: str = "cuda:0"
    log_dir: Any = _API["log_dir"]
    resume: bool = _API["resume"]
    config_root: Optional[str] = None
    background: Optional[str] = None
    perf: frozenset = frozenset()
    #: DROID: build every wave instead of rebinding a scene ``layout.reusable`` accepts (the default reuses).
    fresh_scenes: bool = False
    sim_preset: Any = None
    physics: Optional[str] = None
    renderer: Optional[str] = None
    backend: Any = None
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    cameras: CameraSetup = CameraSetup()

    def __post_init__(self):
        object.__setattr__(self, "perf", frozenset(self.perf))

    @classmethod
    def from_evaluate_kwargs(cls, kwargs: dict, perturbations: Sequence[str], tasks: Sequence[str] = (),
                             entry: str = "api") -> RunConfig:
        """From ``realm.eval.evaluate``'s keywords (``perturbations`` / ``tasks`` indexed by the ids); a keyword left
        out or None takes ``entry``'s default (``ENTRY_DEFAULTS``). Refuses REALM_RENDER_SCALE."""
        RenderSettings.from_env()
        flat = cls().evaluate_kwargs(perturbations)
        flat.update(perturbation=None, rendering_mode=None, head_stereo=False, jpeg=True, unnorm_key=DEFAULT_UNNORM_KEY,
                    render_passes=None, video_every=RenderConfig.video_every, backend=None)
        unknown = set(kwargs) - set(flat)
        if unknown:
            raise TypeError(f"evaluate() got unexpected keyword arguments {sorted(unknown)}")
        defaults = entry_defaults(entry, kwargs.get("robot"), kwargs.get("task_cfg_path"))
        flat.update({key: None for key in defaults if key in flat}, **kwargs)
        flat.update({key: value for key, value in defaults.items() if flat.get(key) is None})
        perturbation = flat["perturbation"] or perturbations[flat["perturbation_id"]]
        task = flat["task_cfg_path"] or (defaults["task"] and defaults["task"].format(tasks[flat["task_id"]]))
        return cls(
            task_id=flat["task_id"], task=task, perturbation=perturbation, robot=flat["robot"],
            control=flat["control"], repeats=flat["repeats"], num_envs=flat["num_envs"], max_steps=flat["max_steps"],
            seed=flat["seed"], device=flat["device"], log_dir=flat["log_dir"], resume=flat["resume"],
            config_root=flat["config_root"], background=flat["background"], perf=flat["perf"],
            fresh_scenes=flat["fresh_scenes"], sim_preset=flat["sim_preset"], physics=flat["physics"],
            renderer=flat["renderer"], backend=flat["backend"],
            policy=PolicyConfig(model_type=flat["model_type"], host=flat["host"], port=flat["port"],
                                horizon=flat["horizon"], batched=flat["batched"], jpeg=flat["jpeg"],
                                unnorm_key=flat["unnorm_key"]),
            render=RenderConfig.from_passes(
                flat["render_passes"], render_on_demand=flat["render_on_demand"],
                n_pre_obs_renders=flat["n_pre_obs_renders"], max_render_interval=flat["max_render_interval"],
                video_every=flat["video_every"], quality=flat["rendering_mode"] or RenderConfig.quality,
                head_stereo=flat["head_stereo"], full_res=flat["full_res"]),
            cameras=CameraSetup(multi_view=flat["multi_view"], render=not flat["no_render"],
                                record=not flat["no_record"], depth=flat["depth"],
                                segmentation=flat["segmentation"]),
        )

    def evaluate_kwargs(self, perturbations: Sequence[str]) -> dict:
        "``realm.eval.evaluate``'s DROID keywords for this configuration (every one of them)."
        return dict(
            task_id=self.task_id, perturbation_id=list(perturbations).index(self.perturbation),
            repeats=self.repeats, max_steps=self.max_steps, horizon=self.policy.horizon,
            model_type=self.policy.model_type, port=self.policy.port, host=self.policy.host,
            log_dir=self.log_dir, num_envs=self.num_envs, resume=self.resume,
            multi_view=self.cameras.multi_view, no_record=not self.cameras.record,
            no_render=not self.cameras.render, task_cfg_path=self.task, robot=self.robot, control=self.control,
            render_on_demand=self.render.render_on_demand, n_pre_obs_renders=self.render.n_pre_obs_renders,
            max_render_interval=self.render.max_render_interval, sim_preset=self.sim_preset,
            physics=self.physics, renderer=self.renderer, seed=self.seed, device=self.device,
            config_root=self.config_root, depth=self.cameras.depth, segmentation=self.cameras.segmentation,
            perf=self.perf, background=self.background, batched=self.policy.batched, full_res=self.render.full_res,
            fresh_scenes=self.fresh_scenes,
        )

    def droid_identity(self, version, simulation, task_sha256) -> dict:
        """DROID's run manifest: this configuration plus ``version``, the ``simulation`` record and the task hash."""
        return dict(version=version, simulation=simulation, seed=self.seed, repeats=self.repeats,
                    num_envs=self.num_envs, max_steps=self.max_steps, robot=self.robot, control=self.control,
                    task_sha256=task_sha256, render_on_demand=self.render.render_on_demand,
                    n_pre_obs_renders=self.render.n_pre_obs_renders,
                    max_render_interval=self.render.max_render_interval, render_schedule=RENDER_SCHEDULE,
                    full_res=self.render.full_res)

    def shared_identity(self, version, source_sha256, task, configuration, backend_journal, registry_sha256) -> dict:
        """The shared engine's manifest: this configuration plus task spec, knob configuration, journal and hashes."""
        identity = dict(version=version, source_sha256=source_sha256, task=task,
                        robot=self.robot, seed=self.seed, repeats=self.repeats, num_envs=self.num_envs,
                        max_steps=self.max_steps, horizon=self.policy.horizon, model_type=self.policy.model_type,
                        batched=self.policy.batched, no_record=not self.cameras.record,
                        no_render=not self.cameras.render, background=self.background, render=self.render.quality,
                        head_stereo=self.render.head_stereo, jpeg=self.policy.jpeg,
                        unnorm_key=self.policy.unnorm_key, render_passes=self.render.render_passes,
                        render_schedule=RENDER_SCHEDULE, video_every=self.render.video_every, device=self.device,
                        depth=self.cameras.depth, segmentation=self.cameras.segmentation, perf=sorted(self.perf),
                        full_res=self.render.full_res, configuration=configuration, **backend_journal)
        identity["registry_sha256"] = registry_sha256
        return identity
