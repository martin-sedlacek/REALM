"""``realm.run_config``: defaults are the one table's, keyword round trips are exact, the CLI's ``evaluate_kwargs``
is unchanged, and the identity equals the run manifest the driver writes."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import realm.eval as droid_driver  # noqa: E402
from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS  # noqa: E402
from realm.evaluation_cli import build_evaluation_parser, evaluate_kwargs, resolve_args, run_config  # noqa: E402
from realm.config.engine import full_res_or_env  # noqa: E402
from realm.run_config import CameraSetup, PolicyConfig, RenderConfig, RunConfig  # noqa: E402
from tests.test_driver_replay import DROID_TASK, droid_runner  # noqa: E402

REQUIRED_ARGS = ["--model_type", "openpi", "--model_name", "pi05", "--port", "8000", "--experiment_name", "test"]


def _defaults(function):
    return {name: p.default for name, p in inspect.signature(function).parameters.items()}


def _comparable(kwargs):
    "Keywords as RunConfig records them: perf as a set, full_res resolved (None: REALM_FULL_RES)."
    return dict(kwargs, perf=frozenset(kwargs["perf"]), full_res=full_res_or_env(kwargs["full_res"]))


def test_defaults_are_the_tables_api_row():
    "RunConfig's own defaults are evaluate()'s with no argument: entry_defaults('api', 'DROID')."
    from realm.run_config import entry_defaults

    assert RunConfig.from_evaluate_kwargs({}, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS) == RunConfig()
    row = entry_defaults("api", "DROID")
    config = RunConfig()
    assert (config.seed, config.max_steps, config.policy.horizon, config.repeats, config.log_dir) == \
        (row["seed"], row["max_steps"], row["horizon"], row["repeats"], row["log_dir"])
    assert {name for name, value in _defaults(droid_driver.evaluate).items() if value is None} >= \
        {"repeats", "max_steps", "horizon", "model_type", "port", "host", "log_dir", "num_envs", "resume", "seed",
         "robot"}


def test_scene_reuse_is_the_default_on_every_preset_and_fresh_scenes_opts_out():
    assert RunConfig().fresh_scenes is False and _defaults(droid_driver.evaluate)["fresh_scenes"] is False
    assert build_evaluation_parser().parse_args(REQUIRED_ARGS).fresh_scenes is False
    for preset in ("physx", "newton"):
        args = build_evaluation_parser().parse_args(REQUIRED_ARGS + ["--sim_preset", preset])
        resolve_args(args, "cli")
        assert run_config(args, "/run", preset).fresh_scenes is False
        args = build_evaluation_parser().parse_args(REQUIRED_ARGS + ["--sim_preset", preset, "--fresh_scenes"])
        resolve_args(args, "cli")
        assert run_config(args, "/run", preset).fresh_scenes is True


def test_droid_keywords_round_trip():
    kwargs = dict(task_id=3, perturbation_id=5, repeats=7, max_steps=40, horizon=4, model_type="debug", port=9,
                  host="h", log_dir="/x", num_envs=2, resume=True, multi_view=True, no_record=True, no_render=True,
                  task_cfg_path="a/b.yaml", robot="DROID", control="ee_delta", render_on_demand=False,
                  n_pre_obs_renders=3, max_render_interval=5, sim_preset="newton", physics="p", renderer="r",
                  seed=11, device="cpu", config_root="/c", depth=True, segmentation=True,
                  perf=frozenset({"profile"}), background="studio", batched=True, full_res=True, fresh_scenes=True,
                  render_passes=None, video_every=4)
    config = RunConfig.from_evaluate_kwargs(kwargs, SUPPORTED_PERTURBATIONS)
    assert config.perturbation == "S-PROP" and config.cameras == CameraSetup(True, False, False, True, True)
    assert config.evaluate_kwargs(SUPPORTED_PERTURBATIONS) == kwargs
    with pytest.raises(TypeError, match="render_quality"):
        RunConfig.from_evaluate_kwargs(dict(render_quality="rt"), SUPPORTED_PERTURBATIONS)


def _evaluate_kwargs_before_run_config(args, log_dir, preset):
    "realm.evaluation_cli.evaluate_kwargs before RunConfig."
    return dict(
        task_id=args.task_id, perturbation_id=args.perturbation_id, repeats=args.repeats, max_steps=args.max_steps,
        horizon=args.horizon, model_type=args.model_type, port=args.port, host=args.host, log_dir=log_dir,
        num_envs=args.num_envs, batched=args.batched_inference, resume=args.resume, multi_view=args.multi_view,
        no_record=args.no_record, no_render=args.no_render, depth=args.depth, segmentation=args.segmentation,
        background=args.background, perf=args.perf, task_cfg_path=args.task, robot=args.robot,
        control=args.control, render_on_demand=args.render_on_demand, n_pre_obs_renders=args.n_pre_obs_renders,
        max_render_interval=args.max_render_interval, sim_preset=preset, seed=args.seed, device=args.device,
        # --full-res travels as a keyword, not through REALM_FULL_RES; without it an exported one counts (A38.2)
        full_res=full_res_or_env(args.full_res),
        fresh_scenes=args.fresh_scenes, render_passes=None, video_every=None)


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("extra", [[], ["--perturbation_id", "13", "--multi-view", "--no_record", "--depth",
                                        "--perf", "profile", "--fresh_scenes", "--no-render_on_demand", "--control",
                                        "ee_delta", "--batched_inference", "--background", "studio",
                                        "--task_cfg_path", "REALM_DROID10_TWIN/rotate_mug/default.yaml"]])
def test_cli_evaluate_kwargs_are_unchanged(vectorized, extra):
    args = build_evaluation_parser(vectorized=vectorized).parse_args(REQUIRED_ARGS + extra)
    resolve_args(args, "cli_vector" if vectorized else "cli")
    preset = object()
    kwargs = run_config(args, "/run", preset).evaluate_kwargs(SUPPORTED_PERTURBATIONS)
    assert {k: v for k, v in kwargs.items() if k not in ("physics", "renderer", "config_root")} == \
        _evaluate_kwargs_before_run_config(args, "/run", preset)
    assert set(evaluate_kwargs(args, "/run", preset)) >= set(_evaluate_kwargs_before_run_config(args, "/run", preset))
    config = run_config(args, "/run", preset)
    assert config.policy == PolicyConfig("openpi", "127.0.0.1", 8000, 8, "--batched_inference" in extra)
    assert config.render == RenderConfig(render_on_demand=not extra, n_pre_obs_renders=2, max_render_interval=8)


def _manifest(root, task):
    return json.loads((Path(root) / f"plans/{task}_Default.run.json").read_text())


def test_droid_identity_is_the_manifest_key_for_key(tmp_path, monkeypatch):
    arguments = dict(repeats=3, num_envs=2, no_record=True, render_on_demand=False, n_pre_obs_renders=3)
    droid_runner(monkeypatch)(tmp_path, **arguments)
    written = _manifest(tmp_path, DROID_TASK)
    # droid_runner's fixed arguments, as it passes them
    from realm.sim.presets import resolve_preset

    config = RunConfig.from_evaluate_kwargs(dict(
        task_id=droid_driver.SUPPORTED_TASKS.index(DROID_TASK), model_type="debug", log_dir=str(tmp_path),
        max_steps=24, horizon=4, sim_preset=resolve_preset("physx"), seed=7, **arguments), SUPPORTED_PERTURBATIONS)
    identity = config.droid_identity(written["version"], written["simulation"], written["task_sha256"])
    assert list(json.loads(json.dumps(identity, sort_keys=True)).items()) == list(written.items())


@pytest.mark.parametrize("flag", [[], ["--full-res"]])
def test_full_resolution_is_a_render_setting(flag):
    args = build_evaluation_parser().parse_args(REQUIRED_ARGS + flag)
    resolve_args(args, "cli")
    assert run_config(args, "/run", None).render.full_res is bool(flag)
    assert full_res_or_env(evaluate_kwargs(args, "/run", None)["full_res"]) is bool(flag)


def test_the_episode_is_the_robots():
    "D9: max_steps / horizon left out are the robot definition's at every entry: DROID 500 / 8."
    from realm.run_config import robot_episode

    assert robot_episode("DROID") == dict(max_steps=500, horizon=8)
    config = RunConfig.from_evaluate_kwargs(dict(robot="DROID"), SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    assert (config.max_steps, config.policy.horizon) == tuple(robot_episode("DROID").values())
    for entry in ("cli", "cli_vector"):
        args = build_evaluation_parser(entry=entry).parse_args(REQUIRED_ARGS + ["--robot", "DROID"])
        resolve_args(args, entry)
        assert (args.max_steps, args.horizon) == tuple(robot_episode("DROID").values()), entry


def test_render_passes_is_shorthand_for_the_droid_knobs():
    "``render_passes`` N >= 0 is ``n_pre_obs_renders`` N, negative is ``--no-render_on_demand``; None changes nothing."
    build = lambda **kw: RunConfig.from_evaluate_kwargs(kw, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS).render
    assert build(render_passes=None) == build() == RenderConfig()
    assert build(render_passes=3) == RenderConfig(n_pre_obs_renders=3)
    assert build(render_passes=0) == RenderConfig(n_pre_obs_renders=0)
    assert build(render_passes=-1) == RenderConfig(render_on_demand=False)
    with pytest.raises(ValueError, match="give one form"):
        build(render_passes=1, n_pre_obs_renders=3)
    with pytest.raises(ValueError, match="give one form"):
        build(render_passes=1, render_on_demand=False)


def test_video_every_defaults_to_the_shown_frame_schedule(tmp_path):
    "None keeps the 1.5.0 schedule and manifest; N must be a positive integer and is recorded in the manifest."
    default = RunConfig.from_evaluate_kwargs({}, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    assert default.render.video_every is None
    assert "video_every" not in default.droid_identity("1.5.0", {}, "0" * 64)
    every = RunConfig.from_evaluate_kwargs(dict(video_every=3), SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    assert every.droid_identity("1.5.0", {}, "0" * 64)["video_every"] == 3
    for bad in (0, -2, 1.5, True):
        with pytest.raises(ValueError, match="video_every"):
            RenderConfig(video_every=bad)


def test_cli_render_passes_and_video_every_reach_the_config():
    parser = build_evaluation_parser()
    args = parser.parse_args(REQUIRED_ARGS + ["--render_passes", "-1", "--video_every", "5"])
    log_dir = resolve_args(args, "cli")
    render = run_config(args, log_dir, None).render
    assert render == RenderConfig(render_on_demand=False, video_every=5)
    args = parser.parse_args(REQUIRED_ARGS)
    assert run_config(args, resolve_args(args, "cli"), None).render == RenderConfig()
