"""The CLI contract of examples/02_evaluate.py and examples/04_vector_evaluate.py, on the host.

One parser serves both entry points; this pins what differs (defaults) and what must not
(every flag present on both), that the Isaac Lab launcher flags are on the parser, and that
`evaluate_kwargs` hands `realm.eval.evaluate` exactly the keywords it accepts.
"""
import inspect

import pytest

from realm import eval as realm_eval
from realm.evaluation_cli import (
    CONTROL_MODES,
    RENDERING_MODES,
    build_evaluation_parser,
    evaluate_kwargs,
    resolve_args,
)
from realm.robots import registry
from realm.sim import presets
from realm.sim.launcher import HOST_LAUNCHER_FLAGS
from tests._registered import needs_shared, shared_driver

REQUIRED_ARGS = [
    "--model_type", "openpi",
    "--model_name", "pi05",
    "--port", "8000",
    "--experiment_name", "test",
]


@pytest.fixture
def parked_drawers(monkeypatch):
    """The gate with DROID's drawers parked again (the robot data before R1.7): every other robot still parks them,
    so the refusal path stays pinned on DROID's entry points."""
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
    from realm.evaluation_cli import run_evaluation_cli

    # This host has no Isaac Lab: reaching the launch import would fail instead of this explicit gate.
    monkeypatch.setattr(sys, "argv", ["evaluate"] + REQUIRED_ARGS + selector)
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        run_evaluation_cli(vectorized=vectorized)


@pytest.mark.parametrize("task_type", ["open_drawer", "close_drawer"])
def test_droid_executes_the_drawers_after_r17(task_type):
    "R1.7: DROID's robot data lists the drawers, so its plans pass the gate; another robot's are still refused."
    from types import SimpleNamespace

    from realm.environments.availability import require_droid_plan_execution, require_droid_task_execution

    plan = SimpleNamespace(env_specs=[SimpleNamespace(task="t", task_type=task_type, transfer=None,
                                                       robot=SimpleNamespace(definition="droid"))])
    require_droid_plan_execution(plan)
    with pytest.raises(NotImplementedError, match="parked and not implemented"):
        require_droid_task_execution(task_type=task_type, robot="YAM")


@pytest.mark.parametrize("task_type", ["open_drawer", "close_drawer"])
def test_direct_drawer_plan_and_scene_reuse_refuse_even_with_a_renamed_task(parked_drawers, task_type):
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    from realm.environments.availability import require_droid_plan_execution

    # Plan inspection remains allowed, but direct environment construction/reuse cannot bypass the gate:
    # droid_env and DroidReader.rebind (a simulator shell, not importable here) check the plan before anything else.
    plan = SimpleNamespace(env_specs=[SimpleNamespace(task="renamed-task", task_type=task_type, transfer=None,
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


@needs_shared
def test_drawer_parking_does_not_block_shared_engine_tasks(monkeypatch):
    "The shared engine's own port DROID10/open_drawer runs; --task_id 8 is the parked twin (d4c, D8)."
    calls = _capture_shared_engine(monkeypatch)
    assert realm_eval.evaluate(task_cfg_path="DROID10/open_drawer", robot="G1D", model_type="debug") == ["row"]
    assert calls[0][0] == "DROID10/open_drawer"
    realm_eval.evaluate(task_id=8, robot="G1D", model_type="debug")
    assert calls[1][0] == "REALM_DROID10_TWIN/open_drawer/default.yaml"   # refused by the twin planner


@needs_shared
def test_a_shared_drawer_twin_is_refused_before_the_runtime_starts(monkeypatch):
    import sys

    import realm.sim.launcher as launcher
    from realm.evaluation_cli import run_evaluation_cli

    monkeypatch.setattr(launcher, "start", lambda *a, **k: pytest.fail("the runtime started"))
    monkeypatch.setattr(sys, "argv", ["evaluate"] + REQUIRED_ARGS + ["--robot", "G1D", "--task_id", "9"])
    with pytest.raises(NotImplementedError, match="close_drawer is parked"):
        run_evaluation_cli()


def test_single_evaluation_defaults():
    args = build_evaluation_parser().parse_args(REQUIRED_ARGS)
    assert args.log_dir is None and args.seed is None    # per entry and robot: realm.run_config.entry_defaults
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

    from realm.evaluation_cli import resolve_preset_from_args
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
    assert set(RENDERING_MODES) == {"rt", "pt", "r", "quality", "fast"}   # fast: the shared engine's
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
    # What the CLI does not set: what the preset object already carries (a shared robot's run adds physics and
    # renderer), the config root and the launched backend, which only the API form overrides, and the perturbation
    # name, which the CLI hands over as its id.
    unset = set(params) - set(kwargs)
    assert unset == {"physics", "renderer", "config_root", "backend", "perturbation"}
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
    from realm.realm_logging import droid_plan_line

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


# ------------------------------------------------------------------------------------------------
# the one hand-off to the shared engine (realm.eval._evaluate_shared_engine)
# ------------------------------------------------------------------------------------------------
def _capture_shared_engine(monkeypatch):
    "Record (task, config) of each shared-engine call (realm.shared_eval.run)."
    shared_eval = shared_driver()
    calls = []
    monkeypatch.setattr(shared_eval, "run", lambda config: calls.append((config.task, config)) or ["row"])
    return calls


@needs_shared
def test_shared_engine_api_defaults_the_background_to_studio(monkeypatch):
    """evaluate(robot="G1D") with only task_id runs the twin with its stage's background (d4c, D8); a native task
    without a background gets studio."""
    calls = _capture_shared_engine(monkeypatch)
    assert realm_eval.evaluate(task_id=2, perturbation_id=16, robot="G1D", model_type="debug", seed=5,
                               n_pre_obs_renders=3) == ["row"]
    (task, config), = calls
    assert task == f"REALM_DROID10_TWIN/{realm_eval.SUPPORTED_TASKS[2]}/default.yaml"
    assert config.background is None and config.perturbation == "V-BG"
    realm_eval.evaluate(robot="G1D", task_cfg_path="G1/x")
    assert calls[-1][1].background == "studio"
    assert config.robot == "G1D" and config.seed == 5 and config.render.render_passes == 3
    realm_eval.evaluate(robot="G1D", background="room:office", render_on_demand=False, task_cfg_path="G1/x")
    assert calls[-1][0] == "G1/x" and calls[-1][1].background == "room:office"
    assert calls[-1][1].render.render_passes == -1


@pytest.mark.parametrize("override", [dict(multi_view=True), dict(max_render_interval=4), dict(config_root="/x"),
                                      dict(control="ee_delta"), dict(sim_preset="newton"),
                                      dict(physics="newton_mjwarp"), dict(sim_preset="smoke")])
@needs_shared
def test_shared_engine_refuses_arguments_it_would_ignore(monkeypatch, override):
    calls = _capture_shared_engine(monkeypatch)
    with pytest.raises(ValueError):
        realm_eval.evaluate(robot="G1D", **override)
    assert not calls


@pytest.mark.parametrize("override", [dict(rendering_mode="fast"), dict(head_stereo=True), dict(jpeg=False),
                                      dict(unnorm_key="k"), dict(render_passes=-1), dict(video_every=2),
                                      dict(backend=object())])
def test_droid_engine_refuses_the_shared_engines_arguments(monkeypatch, override):
    started = []
    monkeypatch.setattr(realm_eval, "_evaluate_droid", started.append)
    with pytest.raises(ValueError, match="not an argument of the DROID engine"):
        realm_eval.evaluate(**override)
    assert not started


@needs_shared
def test_shared_engine_takes_the_launched_backend(monkeypatch):
    import realm.sim.launcher as launcher
    from realm.sim.shared_backend import resolve

    calls = _capture_shared_engine(monkeypatch)
    monkeypatch.setattr(launcher, "_BACKEND", resolve("newton"))
    with pytest.raises(ValueError, match="launched backend"):
        realm_eval.evaluate(robot="G1D")  # evaluate's default sim_preset is presets.DEFAULT_PRESET (physx)
    realm_eval.evaluate(robot="G1D", sim_preset="newton")
    realm_eval.evaluate(robot="G1D", physics="newton_mjwarp")
    monkeypatch.setattr(launcher, "_BACKEND", resolve("physx"))
    with pytest.raises(ValueError, match="launched backend"):
        realm_eval.evaluate(robot="G1D", sim_preset="newton")
    realm_eval.evaluate(robot="G1D")
    realm_eval.evaluate(robot="G1D", sim_preset="physx")
    realm_eval.evaluate(robot="G1D", sim_preset=None, physics="isaacsim_physx")
    assert len(calls) == 5


@needs_shared
def test_cli_hands_the_shared_engine_to_evaluate(monkeypatch):
    """The CLI's shared-engine branch starts the runtime once and goes through realm.eval.evaluate."""
    import sys

    import realm.evaluation_cli as evaluation_cli
    import realm.sim.launcher as launcher
    from realm.evaluation_cli import run_evaluation_cli
    from realm.sim.shared_backend import resolve_from_args

    calls = _capture_shared_engine(monkeypatch)
    launched = []

    def fake_start(args, cameras=None, full_res=None):
        launched.append(vars(args).copy())
        monkeypatch.setattr(launcher, "_BACKEND", resolve_from_args(args))

    class Done(Exception):
        pass

    def fake_done(code=0):
        raise Done(code)

    monkeypatch.setattr(launcher, "start", fake_start)
    monkeypatch.setattr(launcher, "done", fake_done)
    monkeypatch.setattr(evaluation_cli, "ffmpeg_executable", lambda: "ffmpeg")  # recording; this host may have none
    argv = ["x", "--model_type", "debug", "--model_name", "dbg", "--port", "1", "--experiment_name", "e",
            "--robot", "G1D", "--task", "G1/put_fruit_on_plate", "--perturbation", "V-AUG", "--log_dir", "/tmp/r",
            "--sim_preset", "physx", "--repeats", "2", "--no-render_on_demand"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(Done):
        run_evaluation_cli()
    (task, config), = calls
    assert task == "G1/put_fruit_on_plate" and config.perturbation == "V-AUG" and config.background == "studio"
    assert config.log_dir == "/tmp/r/e/dbg" and config.repeats == 2 and config.render.render_passes == -1
    assert config.policy.model_type == "debug" and config.policy.batched is False and len(launched) == 1
    assert launched[0]["seed"] == config.seed == 1234

    monkeypatch.setattr(sys, "argv", argv + ["--multi-view"])
    with pytest.raises(ValueError, match="multi_view"):
        run_evaluation_cli()
    monkeypatch.setattr(sys, "argv", argv + ["--rendering_mode", "fast"])     # the shared engine's quality knob
    with pytest.raises(Done):
        run_evaluation_cli()
    assert calls[-1][1].render.quality == "fast"


def _no_ffmpeg(monkeypatch):
    "Neither lookup of realm.video.ffmpeg_executable finds a binary: no ffmpeg on PATH, no imageio_ffmpeg."
    import sys

    import realm.video as video

    monkeypatch.setattr(video, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)     # `import imageio_ffmpeg` raises ImportError


def test_ffmpeg_lookup_without_any_binary_names_the_install(monkeypatch):
    from realm.video import ffmpeg_executable

    _no_ffmpeg(monkeypatch)
    with pytest.raises(RuntimeError, match="needs an ffmpeg binary.*imageio-ffmpeg.*--no_record"):
        ffmpeg_executable()


@pytest.mark.parametrize("vectorized", [False, True])
def test_droid_cli_without_ffmpeg_refuses_a_recording_run_before_launch(monkeypatch, vectorized):
    import sys

    from realm.evaluation_cli import run_evaluation_cli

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
    monkeypatch.setattr("realm.evaluation_cli.evaluate", lambda **kwargs: started.append("evaluate"))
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


@needs_shared
def test_shared_cli_without_ffmpeg_refuses_a_recording_run_before_launch(monkeypatch):
    import sys

    import realm.sim.launcher as launcher
    from realm.evaluation_cli import run_evaluation_cli

    _no_ffmpeg(monkeypatch)
    started = []
    monkeypatch.setattr(launcher, "start", lambda args, **kwargs: started.append("launch"))
    calls = _capture_shared_engine(monkeypatch)
    argv = ["x", "--model_type", "debug", "--model_name", "dbg", "--port", "1", "--experiment_name", "e",
            "--robot", "G1D", "--task", "G1/put_fruit_on_plate", "--log_dir", "/tmp/r"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(RuntimeError, match="needs an ffmpeg binary"):
        run_evaluation_cli()
    assert started == [] and calls == []
    # --no_render films nothing on the shared engine, so it needs no ffmpeg either.
    monkeypatch.setattr(launcher, "done", lambda code=0: None)
    for flag in ("--no_record", "--no_render"):
        monkeypatch.setattr(sys, "argv", argv + [flag])
        run_evaluation_cli()
    assert started == ["launch", "launch"] and len(calls) == 2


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


@needs_shared
def test_shared_evaluate_without_ffmpeg_refuses_a_recording_run_before_the_plans(monkeypatch):
    import sys
    from types import ModuleType

    import realm.sim.launcher as launcher
    from realm.sim.shared_backend import DEFAULT

    driver = shared_driver()

    class Plans(Exception):
        pass

    def load_spec(task):
        raise Plans

    _no_ffmpeg(monkeypatch)
    module = ModuleType("realm.environments.env")
    module.shared_env = None
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(launcher, "active_backend", lambda: DEFAULT)
    monkeypatch.setattr(driver, "load_spec", load_spec)
    native = "G1/put_fruit_on_plate"
    with pytest.raises(RuntimeError, match="needs an ffmpeg binary"):
        realm_eval.evaluate(robot="G1D", model_type="debug", task_cfg_path=native)
    for flag in ("no_record", "no_render"):
        with pytest.raises(Plans):
            realm_eval.evaluate(robot="G1D", model_type="debug", task_cfg_path=native, **{flag: True})
