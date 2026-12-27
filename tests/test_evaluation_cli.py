"""The CLI contract of examples/02_evaluate.py and examples/04_vector_evaluate.py, on the host.

One parser serves both entry points; this pins what differs (defaults) and what must not
(every flag present on both), that the Isaac Lab launcher flags are on the parser, and that
`evaluate_kwargs` hands `realm.run.eval.evaluate` exactly the keywords it accepts.
"""
import inspect

import pytest

from realm.run import eval as realm_eval
from realm.run.evaluation_cli import (
    CONTROL_MODES,
    RENDERING_MODES,
    build_evaluation_parser,
    evaluate_kwargs,
    resolve_args,
)
from realm.robots import registry
from realm.sim import presets
from realm.sim.launcher import HOST_LAUNCHER_FLAGS

REQUIRED_ARGS = [
    "--model_type", "openpi",
    "--model_name", "pi05",
    "--port", "8000",
    "--experiment_name", "test",
]


@pytest.fixture
def parked_drawers(monkeypatch):
    """The gate with DROID's drawers parked again (as before DROID's robot data listed them): every other robot
    still parks them, so the refusal path stays pinned on DROID's entry points."""
    from realm.environments import availability

    default, robots = availability._robot_tasks()
    robots = {k: v for k, v in robots.items() if k != "DROID"}
    monkeypatch.setattr(availability, "_robot_tasks", lambda: (default, robots))


@pytest.mark.parametrize("task_id", [8, 9])
@pytest.mark.parametrize("preset", ["physx", "newton", "smoke"])
def test_parked_droid_drawers_refuse_before_simulator_import(monkeypatch, parked_drawers, task_id, preset):
    def no_stack():
        pytest.fail("a parked task must fail before importing the simulator stack")

    monkeypatch.setattr(realm_eval, "_import_stack", no_stack)
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        realm_eval.evaluate(task_id=task_id, sim_preset=preset)
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        realm_eval.evaluate(task_cfg_path=f"REALM_DROID10_TWIN/{realm_eval.SUPPORTED_TASKS[task_id]}/default.yaml",
                            sim_preset=preset)


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("selector", [["--task_id", "8"], ["--task_id", "9"],
                                     ["--task_cfg_path", "/tmp/tasks/open_drawer/alternate.yaml"],
                                     ["--task_cfg_path", "REALM_DROID10_TWIN/close_drawer/default.yaml"]])
def test_parked_drawer_cli_refuses_before_launch(monkeypatch, parked_drawers, vectorized, selector):
    import sys
    from realm.run.evaluation_cli import run_evaluation_cli

    # This host has no Isaac Lab: reaching the launch import would fail instead of this explicit gate.
    monkeypatch.setattr(sys, "argv", ["evaluate"] + REQUIRED_ARGS + selector)
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        run_evaluation_cli(vectorized=vectorized)


@pytest.mark.parametrize("task_type", ["open_drawer", "close_drawer"])
def test_droid_executes_the_drawers_after_r17(task_type):
    "DROID's robot data lists the drawers, so its plans pass the gate; another robot's are still refused."
    from types import SimpleNamespace

    from realm.environments.availability import require_droid_plan_execution, require_droid_task_execution

    plan = SimpleNamespace(env_specs=[SimpleNamespace(task="t", task_type=task_type,
                                                       robot=SimpleNamespace(definition="droid"))])
    require_droid_plan_execution(plan)
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        require_droid_task_execution(task_type=task_type, robot="ANOTHER_ROBOT")


@pytest.mark.parametrize("task_type", ["open_drawer", "close_drawer"])
def test_direct_drawer_plan_and_scene_reuse_refuse_even_with_a_renamed_task(parked_drawers, task_type):
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    from realm.environments.availability import require_droid_plan_execution

    # Plan inspection remains allowed, but direct environment construction/reuse cannot bypass the gate:
    # droid_env and DroidReader.rebind (a simulator shell, not importable here) check the plan before anything else.
    plan = SimpleNamespace(env_specs=[SimpleNamespace(task="renamed-task", task_type=task_type,
                                                       robot=SimpleNamespace(definition="droid"))])
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        require_droid_plan_execution(plan)
    source = Path(__file__).resolve().parents[1] / "realm/environments/env.py"
    tree = ast.parse(source.read_text()).body
    reader = next(n for n in tree if isinstance(n, ast.ClassDef) and n.name == "DroidReader")
    for method in ("droid_env", "rebind"):
        scope = tree if method == "droid_env" else reader.body
        body = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == method).body
        first = body[1] if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) else body[0]
        assert ast.unparse(first) == "require_droid_plan_execution(plan)", method


def test_single_evaluation_defaults():
    args = build_evaluation_parser().parse_args(REQUIRED_ARGS)
    assert args.log_dir is None and args.seed is None    # per entry and robot: realm.run.run_config.entry_defaults
    assert resolve_args(args, "cli") == "/app/logs/test/pi05"

    assert args.num_envs == 1
    assert args.repeats == 5
    assert args.log_dir == "/app/logs"
    assert args.rendering_mode is None   # -> the preset's own
    assert args.resume is False
    assert args.no_render is False
    assert args.no_record is False
    assert args.multi_view is False
    assert args.depth is False and args.segmentation is False
    assert args.perf == frozenset()
    assert args.render_on_demand is True
    assert args.n_pre_obs_renders == 2
    assert args.max_render_interval == 8
    assert args.robot == "DROID"
    assert args.control is None  # None -> the --robot settings file decides


def test_vector_evaluation_defaults():
    args = build_evaluation_parser(vectorized=True).parse_args(REQUIRED_ARGS)
    assert resolve_args(args, "cli_vector") == "/logs/test/pi05/vec"

    assert args.num_envs == 4
    assert args.repeats == 25
    assert args.log_dir == "/logs"
    # 1.x's vector CLI lacked these; the single engine has them on both entry points.
    assert args.resume is False
    assert args.no_render is False


def test_simulation_flags():
    args = build_evaluation_parser().parse_args(REQUIRED_ARGS)
    resolve_args(args, "cli")
    assert args.sim_preset is None  # presets.DEFAULT_PRESET on both engines
    assert args.physics is None
    assert args.renderer is None
    assert args.seed == 1234
    assert args.device == "cuda:0"

    args = build_evaluation_parser().parse_args(
        REQUIRED_ARGS + ["--sim_preset", "smoke", "--physics", "physx", "--renderer", "ovrtx",
                         "--seed", "7", "--device", "cpu", "--rendering_mode", "pt",
                         "--control", "ee_delta", "--viz", "none"])
    assert (args.sim_preset, args.physics, args.renderer, args.seed, args.device) == \
        ("smoke", "physx", "ovrtx", 7, "cpu")
    assert args.rendering_mode == "pt"
    assert args.control == "ee_delta"
    assert args.visualizer in ("none", [])   # host fallback keeps the string; the launcher parses it


def test_default_preset_is_physx_with_kit_rtx_and_newton_is_unchanged():
    """One default for every entry point (realm.sim.presets.DEFAULT_PRESET); timing follows the preset selected."""
    import inspect

    from realm.run.evaluation_cli import resolve_preset_from_args
    from realm.sim import presets

    assert presets.DEFAULT_PRESET == "physx"
    default = presets.resolve_preset(None)
    assert default is presets.PRESETS["physx"] is presets.resolve_preset_from_args({})
    assert (default.physics, default.renderer, default.decimation) == ("isaacsim_physx", "isaacsim_rtx", 8)
    assert abs(default.physics_dt - 1 / 120) < 1e-12 and default.needs_kit
    assert resolve_preset_from_args(build_evaluation_parser().parse_args(REQUIRED_ARGS)) is default
    assert inspect.signature(realm_eval.evaluate).parameters["sim_preset"].default is None
    newton = resolve_preset_from_args(build_evaluation_parser().parse_args(REQUIRED_ARGS + ["--sim_preset", "newton"]))
    assert (newton.name, newton.physics, newton.renderer, newton.decimation) == ("newton", "newton_mjwarp", "ovrtx", 8)
    assert abs(newton.physics_dt - 1 / 120) < 1e-12 and not newton.needs_kit
    # one DROID tick for every physics: an override from the other family keeps it
    for physics in ("newton_mjwarp", "newton_vbd", "physx", "isaacsim_physx"):
        assert presets.resolve_preset(None, physics=physics).physics_dt == default.physics_dt
    assert presets.resolve_preset(None, physics="newton_mjwarp").decimation == default.decimation == 8


def test_choices_are_closed():
    with pytest.raises(SystemExit):
        build_evaluation_parser().parse_args(REQUIRED_ARGS + ["--sim_preset", "mujoco"])
    with pytest.raises(SystemExit):
        build_evaluation_parser().parse_args(REQUIRED_ARGS + ["--rendering_mode", "ultra"])
    with pytest.raises(SystemExit):
        build_evaluation_parser().parse_args(REQUIRED_ARGS + ["--control", "teleop"])
    assert set(RENDERING_MODES) == {"rt", "pt", "r", "quality", "fast"}
    assert set(CONTROL_MODES) == {"joint", "ee_absolute", "ee_delta"}
    # the presets this tree carries (realm/config/engines.yaml), the source resolve_preset reads: on every tree
    assert tuple(realm_eval.SIM_PRESET_NAMES) == tuple(registry.presets()) == presets.PRESET_NAMES
    choices = next(a.choices for a in build_evaluation_parser()._actions if "--sim_preset" in a.option_strings)
    assert tuple(choices) == tuple(registry.presets())


def test_launcher_flags_present_on_both_parsers():
    """Isaac Lab's launcher flags (or their host mirror) are parseable on both entry points."""
    launcher_flags = ["--device", "cuda:0", "--viz", "none", "--livestream", "0",
                      "--experience", "", "--kit_args", "", "--deterministic", "--verbose", "--info"]
    for vectorized in (False, True):
        args = build_evaluation_parser(vectorized=vectorized).parse_args(REQUIRED_ARGS + launcher_flags)
        assert args.deterministic is True
        assert args.livestream == 0
    # The host mirror lists exactly the Kit launcher flags 3.0.0 defines that REALM's own parser
    # relies on (--device is read by evaluate_kwargs).
    mirrored = {flags[0] for flags, _ in HOST_LAUNCHER_FLAGS}
    assert {"--device", "--visualizer", "--livestream", "--experience", "--kit_args",
            "--deterministic", "--verbose", "--info"} == mirrored


def test_evaluate_kwargs_match_engine_signature():
    args = build_evaluation_parser().parse_args(REQUIRED_ARGS)
    resolve_args(args, "cli")
    kwargs = evaluate_kwargs(args, "/tmp/run", preset=object())
    params = inspect.signature(realm_eval.evaluate).parameters

    unknown = set(kwargs) - set(params)
    assert not unknown, f"evaluate_kwargs passes keywords evaluate() does not take: {unknown}"
    # What the CLI does not set: what the preset object already carries (physics and renderer), the config root, which
    # only the API form overrides, and the perturbation name, which the CLI hands over as its id.
    unset = set(params) - set(kwargs)
    assert unset == {"physics", "renderer", "config_root", "perturbation"}
    assert kwargs["log_dir"] == "/tmp/run"
    assert kwargs["num_envs"] == 1


def test_supported_lists_are_literals_and_indexable():
    """Tests and batch scripts ast-parse these; the ids on the CLI are indices into them."""
    import ast
    tree = ast.parse(open(realm_eval.__file__).read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) in ("SUPPORTED_TASKS", "SUPPORTED_PERTURBATIONS"):
                    found[t.id] = ast.literal_eval(node.value)
    assert found["SUPPORTED_TASKS"] == realm_eval.SUPPORTED_TASKS
    assert found["SUPPORTED_PERTURBATIONS"] == realm_eval.SUPPORTED_PERTURBATIONS
    assert len(found["SUPPORTED_TASKS"]) == 10
    assert len(found["SUPPORTED_PERTURBATIONS"]) == 17
    assert found["SUPPORTED_PERTURBATIONS"][0] == "Default"


def test_plan_line_schema():
    """The plans/*.jsonl record carries what rebuilds a rollout: run id, seed, version, EnvSpec."""
    from realm.environments.spec import (CameraSpec, EnvSpec, LightSpec, ObjectSpec, RobotSpec,
                                         ScenePlan)
    from realm.results.realm_logging import droid_plan_line

    spec = EnvSpec(
        task="stack_cubes", task_type="stack", instruction="stack the green cube on the yellow cube",
        robot=RobotSpec(definition="droid", reset_joint_pos=[0.0] * 7),
        objects=[ObjectSpec(name="green", role="main", kind="primitive", position=[0, 0, 0.8],
                            primitive={"shape": "cube", "rgba": [0, 1, 0, 1]}, bounding_box=[0.03] * 3),
                 ObjectSpec(name="yellow", role="target", kind="primitive", position=[0.1, 0, 0.8],
                            primitive={"shape": "cube", "rgba": [1, 1, 0, 1]}, bounding_box=[0.03] * 3)],
        cameras=[CameraSpec(name="external_0", width=320, height=180, focal_length=24.0,
                            horizontal_aperture=20.955, position=[1, 0, 1], orientation=[0, 0, 0, 1])],
        lights=[LightSpec(name="dome", kind="dome", intensity=1000.0)],
        spawn_bbox={"x_min": 0, "x_max": 1, "y_min": 0, "y_max": 1, "z": 0.76},
    )
    plan = ScenePlan(env_specs=[spec, spec], perturbation="Default", seed=1234, version="2.0.0",
                     task="stack_cubes", run_ids=[3, 4])
    line = droid_plan_line(plan, 1, 4, "stack_cubes", "Default", 1234, "2.0.0")

    assert set(line) == {"run_id", "task", "perturbation", "seed", "version", "plan_version",
                         "wave_index", "num_envs", "simulation", "env_spec"}
    assert (line["run_id"], line["wave_index"], line["num_envs"]) == (4, 1, 2)
    rebuilt = ScenePlan.from_dict({"env_specs": [line["env_spec"]], "perturbation": "Default",
                                   "seed": 1234, "version": "2.0.0"})
    assert rebuilt[0].main_object().name == "green"
    assert rebuilt[0].camera("external_0").width == 320


@pytest.mark.parametrize("name", ["rendering_mode", "head_stereo", "jpeg", "unnorm_key", "backend"])
def test_evaluate_takes_none_of_the_shared_engines_arguments(name):
    with pytest.raises(TypeError, match="unexpected keyword"):
        realm_eval.evaluate(**{name: None})


def _no_ffmpeg(monkeypatch):
    "Neither lookup of realm.results.realm_logging.ffmpeg_executable finds a binary: no ffmpeg on PATH, no imageio_ffmpeg."
    import sys

    import realm.results.realm_logging as video

    monkeypatch.setattr(video, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)     # `import imageio_ffmpeg` raises ImportError


def test_ffmpeg_lookup_without_any_binary_names_the_install(monkeypatch):
    from realm.results.realm_logging import ffmpeg_executable

    _no_ffmpeg(monkeypatch)
    with pytest.raises(RuntimeError, match="needs an ffmpeg binary.*imageio-ffmpeg.*--no_record"):
        ffmpeg_executable()


@pytest.mark.parametrize("vectorized", [False, True])
def test_droid_cli_without_ffmpeg_refuses_a_recording_run_before_launch(monkeypatch, vectorized):
    import sys

    from realm.run.evaluation_cli import run_evaluation_cli

    import realm.sim.launcher as launcher

    _no_ffmpeg(monkeypatch)
    started = []
    monkeypatch.setattr(launcher, "launch", lambda *args, **kwargs: started.append("launch"))
    monkeypatch.setattr(realm_eval, "_import_stack", lambda: started.append("stack"))
    monkeypatch.setattr(sys, "argv", ["evaluate"] + REQUIRED_ARGS)
    with pytest.raises(RuntimeError, match="needs an ffmpeg binary"):
        run_evaluation_cli(vectorized=vectorized)
    assert started == []
    # A run that does not record never asks for ffmpeg: it reaches the (stand-in) launch.
    monkeypatch.setattr("realm.run.evaluation_cli.evaluate", lambda **kwargs: started.append("evaluate"))
    monkeypatch.setattr(launcher, "launch", _NullLaunch)
    monkeypatch.setattr(sys, "argv", ["evaluate"] + REQUIRED_ARGS + ["--no_record"])
    run_evaluation_cli(vectorized=vectorized)
    assert started == ["evaluate"]


class _NullLaunch:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def test_droid_evaluate_without_ffmpeg_refuses_a_recording_run_before_the_stack(monkeypatch):
    class Stack(Exception):
        pass

    def stack():
        raise Stack

    _no_ffmpeg(monkeypatch)
    monkeypatch.setattr(realm_eval, "_import_stack", stack)
    with pytest.raises(RuntimeError, match="needs an ffmpeg binary"):
        realm_eval.evaluate(task_id=0)
    with pytest.raises(Stack):     # not recording: past the check, at the simulator stack
        realm_eval.evaluate(task_id=0, no_record=True)
