"""``realm.run_config``: defaults are the one table's, keyword round trips are exact, the CLI's ``evaluate_kwargs``
is unchanged, and the identities equal the run manifests both drivers write."""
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
from tests.test_driver_replay import (DROID_TASK, SHARED_TASK, droid_runner,  # noqa: E402
                                      shared_runner)
from tests._registered import needs_shared, profiles, registered  # noqa: E402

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
                  perf=frozenset({"profile"}), background="studio", batched=True, full_res=True, fresh_scenes=True)
    config = RunConfig.from_evaluate_kwargs(kwargs, SUPPORTED_PERTURBATIONS)
    assert config.perturbation == "S-PROP" and config.cameras == CameraSetup(True, False, False, True, True)
    assert config.evaluate_kwargs(SUPPORTED_PERTURBATIONS) == kwargs
    with pytest.raises(TypeError, match="render_quality"):
        RunConfig.from_evaluate_kwargs(dict(render_quality="rt"), SUPPORTED_PERTURBATIONS)


@pytest.mark.parametrize("render_passes", [-1, 0, 4])
@needs_shared
def test_shared_keywords_reach_the_config(render_passes):
    backend = object()
    kwargs = dict(task_cfg_path="YAM/x", robot="YAM", repeats=3, num_envs=2, max_steps=9, horizon=5,
                  model_type="debug", host="h", port=1, log_dir=Path("/x"), perturbation="V-AUG", seed=4, resume=True,
                  no_record=True, background="room:office", rendering_mode="rt", head_stereo=True, batched=True,
                  jpeg=False, unnorm_key="k", render_passes=render_passes, video_every=2, device="cpu", depth=True,
                  perf=frozenset({"profile"}), backend=backend, full_res=True)
    config = RunConfig.from_evaluate_kwargs(kwargs, SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    assert (config.task, config.perturbation, config.backend, config.log_dir) == ("YAM/x", "V-AUG", backend, Path("/x"))
    assert config.policy == PolicyConfig("debug", "h", 1, 5, True, False, "k")
    assert config.render.render_passes == render_passes and config.render.quality == "rt"
    assert config.render.head_stereo and config.render.video_every == 2 and config.render.full_res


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
        fresh_scenes=args.fresh_scenes)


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


@needs_shared
def test_shared_identity_is_the_manifest_key_for_key(tmp_path, monkeypatch):
    from realm.sim.shared_backend import DEFAULT

    arguments = dict(repeats=3, num_envs=2, no_record=False, render_passes=-1, head_stereo=True, video_every=2)
    shared_runner(monkeypatch)(tmp_path, **arguments)
    written = _manifest(tmp_path, SHARED_TASK.split("/")[-1])
    config = RunConfig.from_evaluate_kwargs(dict(task_cfg_path=SHARED_TASK, robot="G1D", model_type="debug",
                                                 log_dir=str(tmp_path), max_steps=10, horizon=4, seed=7, **arguments),
                                            SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
    identity = config.shared_identity(written["version"], written["source_sha256"], written["task"],
                                      written["configuration"], DEFAULT.journal(), written["registry_sha256"])
    assert list(json.loads(json.dumps(identity, sort_keys=True)).items()) == list(written.items())


@pytest.mark.parametrize("flag", [[], ["--full-res"]])
def test_full_resolution_is_a_render_setting(flag):
    args = build_evaluation_parser().parse_args(REQUIRED_ARGS + flag)
    resolve_args(args, "cli")
    assert run_config(args, "/run", None).render.full_res is bool(flag)
    assert full_res_or_env(evaluate_kwargs(args, "/run", None)["full_res"]) is bool(flag)


def test_the_episode_is_the_robots():
    "D9: max_steps / horizon left out are the robot definition's at every entry: DROID 500 / 8, shared 1200 / 15."
    from realm.run_config import robot_episode

    shared = profiles()
    assert robot_episode("DROID") == dict(max_steps=500, horizon=8)
    assert not shared or {(robot_episode(r)["max_steps"], robot_episode(r)["horizon"]) for r in shared} == {(1200, 15)}
    for robot in registered("DROID", "G1D", "YAM_crank_bimanual_aligned_pd_control"):
        config = RunConfig.from_evaluate_kwargs(dict(robot=robot), SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS)
        assert (config.max_steps, config.policy.horizon) == tuple(robot_episode(robot).values())
        for entry in ("cli", "cli_vector", "campaign"):
            if entry != "campaign" or robot != "DROID":
                args = build_evaluation_parser(entry=entry).parse_args(
                    (["--task", "G1/put_fruit_on_plate"] if entry == "campaign" else REQUIRED_ARGS) + ["--robot", robot])
                resolve_args(args, entry)
                assert (args.max_steps, args.horizon) == tuple(robot_episode(robot).values()), (entry, robot)
