"""The one evaluation command line: examples/02_evaluate.py (``cli``) and examples/04_vector_evaluate.py
(``cli_vector``); their defaults differ only, per entry, in ``realm.run_config.ENTRY_DEFAULTS`` (the seed and the
robot's episode are one value: ``entry_defaults``).

Without isaaclab the parser adds ``realm.sim.launcher.HOST_LAUNCHER_FLAGS``, a copy of the launcher's flags kept in
step by tests/test_evaluation_cli.py; simulator imports wait until after parsing.
"""
from __future__ import annotations

import argparse
import dataclasses

from realm.config.engine import RenderSettings, full_res_or_env
from realm.config.knobs import SCENE_OVERRIDES
from realm.config.perf import PERF_FLAGS, parse_perf
from realm.environments.availability import droid_robot, require_droid_task_execution
from realm.eval import SIM_PRESET_NAMES, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS, evaluate
from realm.paths import run_log_dir
from realm.run_config import RenderConfig, RunConfig, entry_defaults
from realm.sim import launcher
from realm.sim.presets import NEWTON_PHYSICS, RENDER_MODES
from realm.video import ffmpeg_executable

RENDERING_MODES = RENDER_MODES
CONTROL_MODES = ("joint", "ee_absolute", "ee_delta")


class _OneTask(argparse.Action):
    "``--task_cfg_path`` / ``--task``: one task; the two (or one twice) with different values is refused."

    def __call__(self, parser, namespace, values, option_string=None):
        given = getattr(namespace, self.dest, None)
        if given is not None and given != values:
            parser.error(f"--task_cfg_path and --task name one task; got {given!r} and {values!r}")
        setattr(namespace, self.dest, values)


_ENTRY = dict(per_entry=True)
#: Every flag of every entry, in --help order, as (names, add_argument keywords); ``per_entry``: the default is the
#: entry's and robot's (``ENTRY_DEFAULTS``), unless the entry requires the flag.
FLAGS = [
    (("--num_envs",), dict(_ENTRY, type=int, help="rollouts stepped together in one simulator (waves of num_envs)")),
    (("--repeats", "--episodes"), dict(_ENTRY, type=int, help="total rollouts, run in waves of num_envs")),
    (("--max_steps",), dict(_ENTRY, type=int)),
    (("--horizon",), dict(_ENTRY, type=int)),
    (("--task_id",), dict(type=int, default=0)),
    (("--perturbation_id",), dict(type=int, default=0)),
    (("--perturbation",), dict(default=None, help="perturbation name; overrides --perturbation_id")),
    (("--task_cfg_path", "--task"), dict(_ENTRY, dest="task", action=_OneTask, help="task config (relative to realm/config/tasks "
                                         "or absolute); overrides --task_id")),
    (("--model_type", "--policy"), dict(_ENTRY)),
    (("--model_name",), dict(type=str)),
    (("--port",), dict(_ENTRY, type=int)),
    (("--host",), dict(_ENTRY, type=str, help="Inference server host")),
    (("--batched_inference", "--batched"), dict(action="store_true",
                                                help="one request per wave; requires REALM's batched policy server "
                                                "(packages/openpi-batch-server, serve_batched.py)")),
    (("--experiment_name", "--tag"), dict(_ENTRY)),
    (("--run_id",), dict(_ENTRY, type=str)),
    (("--log_dir", "--out"), dict(_ENTRY, type=str, help="log root; the run goes to "
                                  "<log_dir>/<experiment_name>[/<model_name>][/<run_id>]")),
    (("--robot",), dict(type=str, help="robot settings (realm/config/robots/<name>.yaml): DROID")),
    (("--background",), dict(_ENTRY, help="studio, room:NAME, hdri:NAME or bimanual_studio "
                             "(the studio with another set of lights, floor and table material)")),
    (("--control",), dict(type=str, default=None, choices=CONTROL_MODES, help="robot command space")),
    (("--rendering_mode", "--render"), dict(_ENTRY, type=str, choices=RENDERING_MODES, help="render quality, mapped "
                                            "onto the preset's renderer settings (rt: ray-traced, pt: "
                                            "path-traced, r: cheap, quality: GI/reflections/AO, fast: the quality "
                                            "settings with GI/reflections/AO/translucency off)")),
    (("--multi-view",), dict(dest="multi_view", action="store_true", help="Enable second external camera")),
    (("--full-res",), dict(action=argparse.BooleanOptionalAction, default=None, help="render cameras at their "
                           "calibrated native resolution instead of the fixed small observation presets (default: on "
                           "when REALM_FULL_RES=1 is exported)")),
    (("--no_record",), dict(action="store_true", help="Do not record rollout videos")),
    (("--no_render",), dict(action="store_true", help="Build no cameras; observation images are zeros")),
    (("--depth",), dict(action="store_true", help="Also render ground-truth depth (Observation.depth, metres)")),
    (("--segmentation",), dict(action="store_true",
                               help="Also render ground-truth object masks (Observation.masks / mask_labels)")),
    (("--perf",), dict(type=parse_perf, default=frozenset(), metavar="A,B", help="opt-in performance switches, "
                       "comma-separated (wiki/Performance.md): " + ", ".join(PERF_FLAGS))),
    (("--fresh_scenes",), dict(action="store_true", help="DROID: build every wave's scene instead of rebinding the "
                               "previous one when the plans allow it (the default reuses; wiki/Performance.md)")),
    (("--resume",), dict(_ENTRY, action="store_true", default=None,
                         help="Resume from an existing run report (same --run_id)")),
    (("--render_on_demand",), dict(action=argparse.BooleanOptionalAction, default=True, help="Render only the steps "
                                   "whose observation feeds a policy query (once per action chunk, whatever the "
                                   "policy's chunk length) or a recorded video frame; pass --no-render_on_demand to "
                                   "render every step (realm/sim/render_schedule.py).")),
    (("--n_pre_obs_renders",), dict(type=int, default=RenderConfig.n_pre_obs_renders, help="render passes of a query "
                                    "step: each re-captures every camera on the same physics state so RTX/OVRTX "
                                    "temporal history converges on it")),
    (("--render_passes",), dict(type=int, default=None, help="shorthand for the render passes of a query step "
                                "(--n_pre_obs_renders N); a negative value renders every step "
                                "(--no-render_on_demand); default: those two flags")),
    (("--video_every",), dict(type=int, default=None, help="film every N-th control step at a fixed cadence (the "
                              "video at control rate / N); default: film every observation the policy is shown, "
                              "--max_render_interval bounding the gaps (no effect with --no_record)")),
    (("--max_render_interval",), dict(type=int, default=RenderConfig.max_render_interval, help="DROID, while "
                                      "recording: at most this many blind steps between two video frames (no effect "
                                      "with --no_record)")),
    *[((f"--{name}",), dict(type=str, default=None, help=f"shared robots: scene override, exported as "
                            f"BIMAN_{name.upper()} (wiki/Environment-Variables.md)")) for name in SCENE_OVERRIDES],
    (("--sim_preset",), dict(type=str, default=None, choices=SIM_PRESET_NAMES, help="physics + renderer + dt preset "
                             "(realm/sim/presets.py); default: presets.DEFAULT_PRESET (physx: Isaac Sim PhysX + Kit "
                             "RTX)")),
    (("--physics",), dict(type=str, default=None, help="override the preset's physics backend (Isaac Lab selector: "
                          f"{', '.join(('physx', 'isaacsim_physx', *NEWTON_PHYSICS, 'ovphysx'))})")),
    (("--renderer",), dict(type=str, default=None,
                           help="override the preset's renderer (ovrtx, isaacsim_rtx, newton_warp)")),
    (("--seed",), dict(_ENTRY, type=int, help="seeds the planner's RNG stream and the simulator RNGs")),
]


def build_evaluation_parser(*, vectorized=False, entry=None):
    "The parser of ``entry`` (None: ``cli_vector`` when ``vectorized``, else ``cli``): ``FLAGS``, then the launcher's."
    entry = entry or ("cli_vector" if vectorized else "cli")
    row = entry_defaults(entry, None)
    parser = argparse.ArgumentParser(description=f"REALM evaluation ({entry})",
                                     epilog="A flag left out takes its entry's and robot's default: "
                                            "realm.run_config.entry_defaults (wiki/CLI-Reference.md).")
    parser.per_entry = set()     # the flags whose default is in ENTRY_DEFAULTS
    for names, kwargs in FLAGS:
        kwargs = dict(kwargs)
        per_entry = kwargs.pop("per_entry", False)
        dest = kwargs.get("dest", names[0].lstrip("-"))
        if dest in row["required"]:
            kwargs["required"] = True
        elif per_entry:
            parser.per_entry.add(dest)
        parser.add_argument(*names, **kwargs)
    parser.set_defaults(robot=row["robot"])
    launcher.add_launcher_flags(parser)
    return parser


def resolve_preset_from_args(args):
    """The SimPreset the parsed args select, with --rendering_mode applied."""
    from realm.sim.presets import resolve_preset

    preset = resolve_preset(args.sim_preset, physics=args.physics, renderer=args.renderer)
    if args.rendering_mode is not None:
        preset = dataclasses.replace(preset, render_mode=args.rendering_mode)
    return preset


def resolve_args(args, entry):
    "Fill every per-entry default of ``args`` for its robot (``entry_defaults``); the run directory."
    for name, value in entry_defaults(entry, args.robot, args.task).items():
        if name not in ("required", "task") and getattr(args, name, None) is None:
            setattr(args, name, value)
    args.perturbation = args.perturbation or SUPPORTED_PERTURBATIONS[args.perturbation_id]
    args.perturbation_id = SUPPORTED_PERTURBATIONS.index(args.perturbation)
    return run_log_dir(args.log_dir, args.experiment_name, args.model_name, args.run_id)


def evaluate_kwargs(args, log_dir, preset):
    """The `realm.eval.evaluate` keyword arguments one resolved namespace maps to."""
    return dict(
        task_id=args.task_id, perturbation_id=args.perturbation_id, repeats=args.repeats, max_steps=args.max_steps,
        horizon=args.horizon, model_type=args.model_type, port=args.port, host=args.host, log_dir=log_dir,
        num_envs=args.num_envs, resume=args.resume, multi_view=args.multi_view, no_record=args.no_record,
        no_render=args.no_render, task_cfg_path=args.task, robot=args.robot, control=args.control,
        render_on_demand=args.render_on_demand, n_pre_obs_renders=args.n_pre_obs_renders,
        max_render_interval=args.max_render_interval, render_passes=args.render_passes,
        video_every=args.video_every, sim_preset=preset, seed=args.seed, device=args.device,
        depth=args.depth, segmentation=args.segmentation, perf=args.perf, background=args.background,
        batched=args.batched_inference, full_res=args.full_res, fresh_scenes=args.fresh_scenes)


def run_config(args, log_dir, preset):
    """The `RunConfig` one resolved namespace selects."""
    return RunConfig.from_evaluate_kwargs(evaluate_kwargs(args, log_dir, preset), SUPPORTED_PERTURBATIONS,
                                          SUPPORTED_TASKS)


def run_evaluation_cli(*, vectorized=False, entry=None):
    """Parse, launch, evaluate."""
    entry = entry or ("cli_vector" if vectorized else "cli")
    args = build_evaluation_parser(entry=entry).parse_args()
    RenderSettings.from_env()  # refuses the removed REALM_RENDER_SCALE before a runtime starts
    log_dir = resolve_args(args, entry)
    full_res = full_res_or_env(args.full_res)
    if any(getattr(args, name) is not None for name in SCENE_OVERRIDES):
        raise ValueError(f"--{', --'.join(SCENE_OVERRIDES)} are shared-engine scene overrides; DROID takes none")
    require_droid_task_execution(args.task or SUPPORTED_TASKS[args.task_id], robot=droid_robot(args.robot))
    if not args.no_record:
        ffmpeg_executable()     # before the runtime starts (realm.video.ffmpeg_executable)
    preset = resolve_preset_from_args(args)
    with launcher.launch(preset, args, full_res=full_res):
        evaluate(**evaluate_kwargs(args, log_dir, preset))
