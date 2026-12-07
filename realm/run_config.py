"""The run configuration of one evaluation cell, built once at the entry point.

``ENTRY_DEFAULTS`` holds every default that differs by entry point (planner A38.2): one row per entry, one place per
value. The seed (``DEFAULT_SEED``) and the robot's episode (``max_steps`` / ``horizon`` of ``DroidFranka``) are the
same at every entry. ``droid_identity`` is the manifest ``run_state.prepare_cell`` checks on resume, key for key.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Sequence

from realm.config.engine import RenderSettings, full_res_or_env
from realm.config.shared import DEFAULT_SEED
from realm.environments.availability import is_twin
from realm.robots.droid_franka import DroidFranka
from realm.sim.render_schedule import RENDER_SCHEDULE

#: The robot of each entry point when none is given: "api" realm.eval.evaluate, "cli" examples/02,
#: "cli_vector" examples/04.
DEFAULT_ROBOT = dict(api="DROID", cli="DROID", cli_vector="DROID")
_DROID = dict(task=None, background=None, rendering_mode=None)
_API = dict(repeats=1, num_envs=1, log_dir="/app/logs", host="127.0.0.1", resume=False, model_type="openpi", port=8000)
_CLI = dict(repeats=5, num_envs=1, host="127.0.0.1", resume=False, run_id=None,
            required=("model_type", "model_name", "port", "experiment_name"))
_VECTOR = dict(_CLI, repeats=25, num_envs=4, log_dir="/logs")
#: Per entry: what an argument left out resolves to; ``required``: the entry's mandatory flags. The seed is one value
#: for every entry (``DEFAULT_SEED``), the episode (``max_steps`` / ``horizon``) is the robot's (``robot_episode``);
#: ``entry_defaults`` adds both. ``task`` None: the twin of ``SUPPORTED_TASKS[task_id]`` (D8); ``background`` None: the
#: stage's own; ``rendering_mode`` None: the preset's. ``log_dir`` is the root of
#: ``<log_dir>/<experiment_name>[/<model_name>][/<run_id>]``.
ENTRY_DEFAULTS = {
    "api": dict(_DROID, **_API),
    "cli": dict(_DROID, **_CLI, log_dir="/app/logs"),
    "cli_vector": dict(_DROID, **dict(_VECTOR, run_id="vec")),
}
#: What a twin task (``REALM_DROID10_TWIN/<task>/...``, given or the row's default) takes instead of its row (d4b): its
#: stage's own background (None), as the rows have it.
TWIN_DEFAULTS = dict(background=None)


def robot_episode(robot: str) -> dict:
    "``max_steps`` / ``horizon`` of ``robot`` when none is given: its robot definition's (D9)."
    return dict(max_steps=DroidFranka.max_steps, horizon=DroidFranka.horizon)


def entry_defaults(entry: str, robot: Optional[str], task: Optional[str] = None) -> dict:
    """``ENTRY_DEFAULTS`` of ``entry`` for ``robot`` (None: the entry's robot), with the robot, the seed and the
    robot's episode; the twin defaults over it when the task (``task``, else the row's) is a twin."""
    robot = robot or DEFAULT_ROBOT[entry]
    row = ENTRY_DEFAULTS[entry]
    task = task or row["task"]
    twin = TWIN_DEFAULTS if task is not None and is_twin(task) else {}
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


@dataclass(frozen=True)
class PolicyConfig:
    """The policy server and its contract."""

    model_type: str = _API["model_type"]
    host: str = _API["host"]
    port: int = _API["port"]
    horizon: int = _API["horizon"]
    batched: bool = False


@dataclass(frozen=True)
class RenderConfig:
    """When and how the cameras render (realm/sim/render_schedule.py); ``full_res`` None: ``REALM_FULL_RES == "1"``.
``video_every`` None: film every observation the policy is shown (``max_render_interval`` bounds the blind steps);
N: film every N-th control step at a fixed cadence, the video at control rate / N."""

    render_on_demand: bool = True
    n_pre_obs_renders: int = 2
    max_render_interval: int = 8
    full_res: Optional[bool] = None
    video_every: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "full_res", full_res_or_env(self.full_res))
        if self.video_every is not None and (isinstance(self.video_every, bool) or int(self.video_every) != self.video_every
                                             or self.video_every < 1):
            raise ValueError(f"video_every must be a positive integer or None, got {self.video_every!r}")

    @classmethod
    def from_passes(cls, passes: Optional[int], **fields) -> RenderConfig:
        """``passes`` (``render_passes``: passes per query step, negative to render every step) is shorthand for
        ``n_pre_obs_renders`` / ``render_on_demand``; None leaves them as given. Giving both is refused."""
        if passes is not None:
            if fields.get("n_pre_obs_renders", cls.n_pre_obs_renders) != cls.n_pre_obs_renders \
                    or not fields.get("render_on_demand", True):
                raise ValueError("render_passes is shorthand for n_pre_obs_renders / render_on_demand: give one form")
            fields.update(render_on_demand=passes >= 0,
                          n_pre_obs_renders=int(passes) if passes >= 0 else cls.n_pre_obs_renders)
        return cls(**fields)


@dataclass(frozen=True)
class RunConfig:
    """One evaluation cell; ``task`` None: ``SUPPORTED_TASKS[task_id]``."""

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
        flat.update(perturbation=None)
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
            renderer=flat["renderer"],
            policy=PolicyConfig(model_type=flat["model_type"], host=flat["host"], port=flat["port"],
                                horizon=flat["horizon"], batched=flat["batched"]),
            render=RenderConfig.from_passes(
                flat["render_passes"], render_on_demand=flat["render_on_demand"],
                n_pre_obs_renders=flat["n_pre_obs_renders"], max_render_interval=flat["max_render_interval"],
                full_res=flat["full_res"], video_every=flat["video_every"]),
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
            max_render_interval=self.render.max_render_interval, render_passes=None,
            video_every=self.render.video_every, sim_preset=self.sim_preset,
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
                    full_res=self.render.full_res,
                    # recorded only when set, so a default run's manifest is the 1.5.0 one
                    **({} if self.render.video_every is None else dict(video_every=self.render.video_every)))
