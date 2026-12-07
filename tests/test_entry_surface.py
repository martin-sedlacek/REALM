"""Entry-surface pins (planner A38.3, d4a): what every evaluation entry point resolves, before and after one launcher.

For each entry point -- the DROID CLI (``examples/02``), the vector CLI (``examples/04``), the ``evaluate()`` API, the
shared engine's API as its callers use it, the campaign CLI (``eval_policy``) and the campaign recipes recorded in
the repository (``scripts/clara/lib/eval.sh``, the Chiral recipe of wiki/Running-Evaluations.md with every line of
``chiral_g1_tasks.txt``, the UnifoLM README) -- over a matrix of argument sets: the ``RunConfig`` the engine body
receives (the fields that engine reads) and the plan hash of the cell's first wave, against
``tests/golden/entry_surface.json``. Nothing launches: the runtime start and both engine bodies are stand-ins, the
plans are the host planners'.

    uv run python -m pytest -q tests/test_entry_surface.py
    uv run python tests/test_entry_surface.py --update     # rewrite the golden; review its diff

Plus Q_d4's three: (i) the entry defaults, one table per (entry, engine); (ii) the launcher seeds the RNGs with
``RunConfig.seed``; (iii) the plan hash of an unseeded run per robot and entry.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GOLDEN = PROJECT_ROOT / "tests" / "golden" / "entry_surface.json"
REQUIRED = ["--model_type", "openpi", "--model_name", "pi05", "--port", "8000", "--experiment_name", "test"]
CHIRAL_LINES = (PROJECT_ROOT / "scripts/clara/campaign/chiral_g1_tasks.txt").read_text().splitlines()
#: wiki/Running-Evaluations.md, "Chiral-parity G1 policy evals": the sbatch arguments, then policy_job.sh's own.
CHIRAL_ARGS = ["--robot", "G1", "--episodes", "50", "--horizon", "30", "--max_steps", "1200", "--background",
               "room:simple_room", "--perturbation", "VB-POSE", "--seed", "0", "--no_record", "--sim_preset", "physx"]
CHIRAL_JOB = ["--policy", "openpi", "--port", "8301", "--tag", "chiral", "--viz", "none", "--batched"]
CHIRAL_ENV = dict(BIMAN_LOOK="real", BIMAN_ARM_DYNAMICS="g1d_sysid", REALM_COLLIDER_RULES="off", REALM_FULL_RES="1")
#: The scene overrides eval_policy exports as BIMAN_<NAME> (plan-affecting).
SCENE_OVERRIDES = ("BIMAN_TABLE_Z", "BIMAN_TORSO_PITCH", "BIMAN_BLOCK_SIZE", "BIMAN_OBJECT_SCALE", "BIMAN_HEAD_K")
#: A row the engine stand-ins return, as the campaign summary reads it.
ROW = dict(binary_SR=1.0, task_progression=1.0, placed_fraction=1.0, instruction="do it", steps=3, stage="SUCCESS",
           task="t")

# ------------------------------------------------------------------------------------------------
# the matrix: cell id -> (entry, arguments, environment)
# ------------------------------------------------------------------------------------------------
_DROID_CLI = {
    "defaults": [],
    "sweep": ["--task_id", "3", "--perturbation_id", "13", "--seed", "7", "--multi-view", "--control", "ee_delta",
              "--background", "studio", "--no_record", "--repeats", "3", "--num_envs", "2"],
    "explicit": ["--task_cfg_path", "REALM_DROID10_TWIN/rotate_mug/default.yaml", "--perturbation", "V-LIGHT",
                 "--full-res", "--run_id", "r1", "--log_dir", "/x", "--no-render_on_demand", "--n_pre_obs_renders",
                 "3", "--max_render_interval", "4", "--horizon", "4", "--max_steps", "40", "--sim_preset", "newton",
                 "--fresh_scenes", "--perf", "profile", "--batched_inference", "--host", "h"],
    "blind": ["--sim_preset", "smoke", "--resume", "--depth", "--segmentation", "--no_render", "--device", "cpu",
              "--perturbation_id", "5", "--task_id", "6"],
    # scripts/clara/lib/eval.sh eval_cell_command, with its flags as a sweep sets them
    "eval_sh": ["--viz", "none", "--num_envs", "4", "--perturbation_id", "2", "--task_id", "1", "--repeats", "8",
                "--max_steps", "500", "--horizon", "8", "--model_name", "pi05", "--model_type", "openpi", "--port",
                "8000", "--host", "127.0.0.1", "--run_id", "run/t1_p2", "--experiment_name", "sweep", "--log_dir",
                "/logs", "--sim_preset", "physx", "--seed", "1234"],
}
_SHARED_CLI = {
    "g1d": ["--robot", "G1D"],
    "g1d_task": ["--robot", "G1D", "--task", "G1/put_fruit_on_plate", "--perturbation", "V-AUG", "--seed", "7",
                 "--repeats", "2", "--no-render_on_demand"],
    "yam_id": ["--robot", "YAM", "--task_id", "2", "--perturbation_id", "13", "--background", "room:office",
               "--n_pre_obs_renders", "3", "--log_dir", "/x", "--run_id", "r"],
    "g1_newton": ["--robot", "G1", "--task", "collect_eggs", "--perturbation", "VB-POSE", "--sim_preset", "newton",
                  "--full-res", "--no_record", "--horizon", "15", "--max_steps", "1200"],
    "yam_bimanual": ["--robot", "YAM_crank_bimanual_aligned_pd_control", "--no_render", "--model_type", "debug", "--num_envs", "2",
                     "--repeats", "4", "--perturbation_id", "6", "--batched_inference"],
    # d4b: a DROID twin on a shared robot through the one CLI (pinned against tooling.physics.twin_matrix below)
    "g1d_twin": ["--robot", "G1D", "--task", "REALM_DROID10_TWIN/rotate_mug/default.yaml"],
    "yam_twin": ["--robot", "YAM", "--task_cfg_path", "REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml",
                 "--perturbation", "VB-POSE", "--seed", "0", "--repeats", "3"],
    "yam_bimanual_twin": ["--robot", "YAM_crank_bimanual_aligned_pd_control", "--task", "REALM_DROID10_TWIN/stack_cubes/default.yaml",
                          "--perturbation", "V-LIGHT", "--seed", "2026", "--num_envs", "2"],
    "g1d_twin_studio": ["--robot", "G1D", "--task", "REALM_DROID10_TWIN/pick_spoon/default.yaml", "--background",
                        "studio", "--perturbation", "V-SC"],
    # d4c (D8): a shared robot given only --task_id, every supported family, and a drawer id
    "yam_bimanual_id": ["--robot", "YAM_default_bimanual_aligned_pd_control", "--task_id", "6", "--perturbation", "VB-POSE"],
    "yam_crank_id": ["--robot", "YAM_crank_bimanual_aligned_pd_control", "--task_id", "3"],
    "g1d_drawer": ["--robot", "G1D", "--task_id", "8"],
}
_API = {
    "defaults": {},
    "sweep": dict(task_id=3, perturbation_id=13, seed=7, multi_view=True, control="ee_delta", num_envs=2, repeats=3),
    "explicit": dict(task_cfg_path="REALM_DROID10_TWIN/rotate_mug/default.yaml", full_res=True, background="studio",
                     perturbation_id=6, max_steps=40, horizon=4, log_dir="/x", render_on_demand=False,
                     n_pre_obs_renders=3, max_render_interval=4, fresh_scenes=True, perf=("profile",)),
    "g1d": dict(robot="G1D"),
    "g1d_task": dict(robot="G1D", task_cfg_path="G1/put_fruit_on_plate", perturbation_id=1, seed=5,
                     n_pre_obs_renders=3, repeats=2, num_envs=2),
    "yam": dict(robot="YAM", render_on_demand=False, background="room:office", no_record=True),
    "g1d_physx": dict(robot="G1D", sim_preset="physx", model_type="debug", no_render=True),
    "g1d_twin": dict(robot="G1D", task_cfg_path="REALM_DROID10_TWIN/rotate_marker/default.yaml", perturbation_id=10,
                     seed=1234, repeats=2),
    "yam_twin": dict(robot="YAM", task_cfg_path="REALM_DROID10_TWIN/pick_water_bottle/default.yaml",
                     perturbation="V-VIEW", seed=0),
    # d4c (D8): only task_id, and a drawer id
    "yam_bimanual_id": dict(robot="YAM_crank_bimanual_aligned_pd_control", task_id=5),
    "g1d_drawer": dict(robot="G1D", task_id=9),
}
_SHARED_API = {
    "defaults": {},
    "yam": dict(task="G1/put_fruit_on_plate", robot="YAM", repeats=4, num_envs=2, max_steps=9, horizon=5),
    "sweep": dict(render_passes=-1, video_every=2, head_stereo=True, jpeg=False, unnorm_key="k", render="rt",
                  perturbation="V-AUG", seed=4, log_dir="/x", resume=True, batched=True, model_type="openpi",
                  host="h", port=9, device="cpu", depth=True, perf=("profile",)),
    "g1_room": dict(robot="G1", task="collect_eggs", perturbation="VB-POSE", background="room:simple_room",
                    full_res=True, render_passes=0, no_record=True),
}
_CAMPAIGN = {
    "minimal": ["--task", "put_fruit_on_plate"],
    "explicit": ["--task", "G1/put_fruit_on_plate", "--robot", "YAM", "--head_stereo", "--render_passes", "-1",
                 "--video_every", "2", "--no_jpeg", "--unnorm_key", "k", "--render", "rt", "--perf", "profile",
                 "--host", "h", "--port", "9", "--out", "o", "--tag", "t", "--episodes", "3", "--num_envs", "2",
                 "--seed", "5", "--perturbation", "V-AUG", "--background", "room:office"],
    # tooling/policies/unifolm/README.md
    "unifolm": ["--viz", "none", "--policy", "unifolm", "--task", "UNIFOLM/stack_rgy_blocks", "--robot", "G1D",
                "--port", "8777", "--unnorm_key", "g1_stack_block", "--horizon", "25", "--episodes", "8"],
    "twin": ["--task", "REALM_DROID10_TWIN/put_banana_into_box/default.yaml", "--robot", "G1D", "--perturbation",
             "S-LANG", "--seed", "1234"],
    # d4c (D7): a campaign twin with no --seed
    "twin_unseeded": ["--task", "REALM_DROID10_TWIN/rotate_marker/default.yaml", "--robot", "YAM", "--perturbation",
                      "VB-POSE", "--episodes", "2"],
    # wiki/Running-Evaluations.md, the cheaper studio ranking run
    "chiral_studio": CHIRAL_ARGS[:8] + ["--background", "studio", "--num_envs", "50"] + CHIRAL_ARGS[10:]
    + CHIRAL_JOB + ["--task", "put_fruit_on_plate"],
}


_TWIN = "REALM_DROID10_TWIN/rotate_mug/default.yaml"


def cells() -> dict:
    "{cell id: (entry, arguments, environment)}: the whole matrix, in a fixed order."
    table = {}
    for vectorized, entry in ((False, "cli"), (True, "cli_vector")):
        for name, argv in {**_DROID_CLI, **_SHARED_CLI}.items():
            table[f"{entry}/{name}"] = (entry, REQUIRED + argv, {})
        for name in ("defaults", "explicit"):          # an exported REALM_FULL_RES under the CLI (A38.2 defect)
            table[f"{entry}/{name}+REALM_FULL_RES"] = (entry, REQUIRED + _DROID_CLI[name], dict(REALM_FULL_RES="1"))
        table[f"{entry}/g1d+REALM_FULL_RES"] = (entry, REQUIRED + _SHARED_CLI["g1d"], dict(REALM_FULL_RES="1"))
    for name, kwargs in _API.items():
        table[f"api/{name}"] = ("api", kwargs, {})
    for name in ("defaults", "g1d"):
        table[f"api/{name}+REALM_FULL_RES"] = ("api", _API[name], dict(REALM_FULL_RES="1"))
    for name, kwargs in _SHARED_API.items():
        table[f"shared_api/{name}"] = ("shared_api", kwargs, {})
    table["shared_api/defaults+REALM_FULL_RES"] = ("shared_api", {}, dict(REALM_FULL_RES="1"))
    # --task_cfg_path and --task with the same value name one task (different values are refused, below)
    table["cli/task_twice_droid"] = ("cli", REQUIRED + ["--task_cfg_path", _TWIN, "--task", _TWIN], {})
    table["cli/task_twice_shared"] = ("cli", REQUIRED + ["--robot", "G1D", "--task", "G1/put_fruit_on_plate",
                                                         "--task_cfg_path", "G1/put_fruit_on_plate"], {})
    for name, argv in _CAMPAIGN.items():
        table[f"campaign/{name}"] = ("campaign", argv, {})
    table["campaign/minimal+REALM_FULL_RES"] = ("campaign", _CAMPAIGN["minimal"], dict(REALM_FULL_RES="1"))
    for line in CHIRAL_LINES:
        task = line.split()[1]
        table[f"campaign/chiral/{task}"] = ("campaign", CHIRAL_ARGS + CHIRAL_JOB + line.split(), CHIRAL_ENV)
    return table


# ------------------------------------------------------------------------------------------------
# what is pinned of one engine call
# ------------------------------------------------------------------------------------------------
def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _render_passes(render) -> int:
    "The shared engine's passes: the given value, else the DROID pair's (negative: every step)."
    given = getattr(render, "shared_passes", None)
    if given is not None:
        return given
    return render.n_pre_obs_renders if render.render_on_demand else -1


def resolved(engine: str, config) -> dict:
    "The fields of ``config`` the ``engine`` body reads, JSON-plain."
    policy, render, cameras = config.policy, config.render, config.cameras
    common = dict(task=config.task, perturbation=config.perturbation, robot=config.robot, repeats=config.repeats,
                  num_envs=config.num_envs, max_steps=config.max_steps, seed=config.seed, device=config.device,
                  log_dir=str(config.log_dir), resume=config.resume, background=config.background,
                  perf=sorted(config.perf), model_type=policy.model_type, host=policy.host, port=policy.port,
                  horizon=policy.horizon, batched=policy.batched, full_res=render.full_res, render=cameras.render,
                  record=cameras.record, depth=cameras.depth, segmentation=cameras.segmentation)
    if engine == "shared":
        backend = config.backend
        return dict(common, backend=[backend.physics, backend.renderer, backend.deterministic], jpeg=policy.jpeg,
                    unnorm_key=policy.unnorm_key, render_passes=_render_passes(render), video_every=render.video_every,
                    quality=render.quality, head_stereo=render.head_stereo)
    preset = config.sim_preset
    if dataclasses.is_dataclass(preset):
        preset = dataclasses.asdict(preset)
    return dict(common, task_id=config.task_id, control=config.control, config_root=config.config_root,
                fresh_scenes=config.fresh_scenes, sim_preset=preset, physics=config.physics, renderer=config.renderer,
                render_on_demand=render.render_on_demand, n_pre_obs_renders=render.n_pre_obs_renders,
                max_render_interval=render.max_render_interval, multi_view=cameras.multi_view)


def droid_plan(config):
    "The first wave's plan as ``realm.eval._evaluate_droid`` builds and journals it."
    import numpy as np

    from realm import eval as droid
    from realm.environments.planner import PlanRequest, build_plan, default_background
    from realm.environments.waves import wave_size
    from realm.rollout import resolve_task

    _, path = resolve_task(config.task_id, config.task, droid.SUPPORTED_TASKS, name_includes_config=True)
    root = config.config_root or droid.DEFAULT_CONFIG_ROOT
    path = droid._resolve_task_cfg_path(path, root)
    background = default_background(path, root) if config.background is None else config.background
    num_envs = wave_size(config.perturbation, "droid", config.num_envs, background)
    run_ids = list(range(min(num_envs, config.repeats)))
    plan = build_plan(PlanRequest(path, config.perturbation, len(run_ids), np.random.default_rng(config.seed),
                                  run_ids=run_ids, config_root=root, robot=config.robot,
                                  multi_view=config.cameras.multi_view, control=config.control, seed=config.seed,
                                  full_res=config.render.full_res))
    for spec in plan.env_specs:
        spec.extras.setdefault("background", background)
    return plan.to_dict()


def shared_plan(config):
    "The first wave's plan as ``realm.shared_eval._evaluate`` builds it, under this process's BIMAN_* knobs."
    import numpy as np

    from realm.environments.shared_planner import build_plan
    from realm.environments.planner import default_background
    from realm.environments.task_specs import load_spec
    from realm.environments.twin_transfer import is_twin
    from realm.environments.waves import wave_size
    from realm.robots.manipulators import ROBOTS
    from realm.robots.manipulator import BimanualKnobs

    profile = ROBOTS[config.robot](knobs=BimanualKnobs.from_env())
    profile.full_res = config.render.full_res
    if is_twin(config.task):     # d4b: a twin plans from its DROID config, one env, its stage's background by default
        background = config.background or default_background(config.task)
        return build_plan(config.task, profile, np.random.default_rng(config.seed), [0], config.perturbation,
                          background, seed=config.seed)
    spec = load_spec(config.task)
    num_envs = wave_size(config.perturbation, "shared", config.num_envs, config.background)
    return build_plan(spec, profile, np.random.default_rng(config.seed), range(0, min(num_envs, config.repeats)),
                      config.perturbation, config.background)


def record(engine: str, config) -> dict:
    "One engine call as the golden keeps it: the resolved configuration and the first wave's plan hash."
    try:
        plan = _digest(droid_plan(config) if engine == "droid" else shared_plan(config))
    except Exception as exc:  # a refusal is pinned too
        plan = f"{type(exc).__name__}: {exc}"
    return dict(engine=engine, config=resolved(engine, config), plan_sha256=plan)


# ------------------------------------------------------------------------------------------------
# running an entry point with the runtime and both engine bodies replaced
# ------------------------------------------------------------------------------------------------
class _Done(Exception):
    "The shared path's process exit (``done``), raised instead."


class _Runtime:
    """Stand-ins for the runtime start: no simulator, the launched backend recorded as the real start records it."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.seeds = []
        from realm.sim import shared_backend as backend

        self.backend = backend

    def install(self):
        import realm.sim.launcher as launcher

        mp = self.monkeypatch
        for name, value in (("launch", self.droid_launch), ("start", self.shared_start), ("done", self.done),
                            ("_BACKEND", None)):
            mp.setattr(launcher, name, value)
        self.modules = [launcher]

    def _set_backend(self, ns):
        selected = self.backend.resolve_from_args(ns)
        for module in self.modules:
            if hasattr(module, "_BACKEND"):
                self.monkeypatch.setattr(module, "_BACKEND", selected)
        return selected

    @contextlib.contextmanager
    def droid_launch(self, selection=None, args=None, cameras=True, full_res=False):
        ns = vars(args) if isinstance(args, argparse.Namespace) else (args or {})
        if isinstance(selection, self.backend.Backend):
            self._set_backend(ns)
        self.seeds.append(ns.get("seed"))
        yield None

    def shared_start(self, args, cameras=None, full_res=None):
        ns = args if isinstance(args, dict) else vars(args)
        self._set_backend(ns)
        self.seeds.append(ns.get("seed", 1234))
        return None

    @staticmethod
    def done(code=0):
        raise _Done(code)


@pytest.fixture
def surface(monkeypatch, tmp_path):
    return make_surface(monkeypatch, tmp_path)


def make_surface(monkeypatch, tmp_path):
    "Run one cell: (entry, arguments, environment) -> [record of each engine call]."
    import realm.shared_eval as shared_driver
    import realm.eval as droid_driver
    import realm.video as video

    calls = []

    def droid_body(config):
        calls.append(record("droid", config))
        return [dict(ROW)]

    def shared_body(config, TaskEnv):
        calls.append(record("shared", config))
        return [dict(ROW)]

    monkeypatch.setattr(droid_driver, "_evaluate_droid", droid_body)
    monkeypatch.setattr(shared_driver, "_evaluate", shared_body)
    env_module = ModuleType("realm.environments.env")
    env_module.shared_env = None
    monkeypatch.setitem(sys.modules, env_module.__name__, env_module)
    monkeypatch.setattr(video, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.chdir(tmp_path)                    # eval_policy's default --out is relative
    runtime = _Runtime(monkeypatch)
    runtime.install()

    def run(entry, arguments, environment):
        calls.clear()
        for name in SCENE_OVERRIDES + ("REALM_FULL_RES", "BIMAN_LOOK", "BIMAN_ARM_DYNAMICS", "REALM_COLLIDER_RULES"):
            monkeypatch.setenv(name, "")            # unset for the knob readers; restored after the test
        for name, value in environment.items():
            monkeypatch.setenv(name, value)
        try:
            _run_entry(monkeypatch, tmp_path, entry, arguments)
        except _Done:
            pass
        except Exception as exc:    # an entry's own refusal, before any engine call, is pinned too
            calls.append(dict(refused=f"{type(exc).__name__}: {exc}"))
        return list(calls)

    run.runtime = runtime
    return run


def _run_entry(monkeypatch, tmp_path, entry, arguments):
    if entry in ("cli", "cli_vector"):
        from realm.evaluation_cli import run_evaluation_cli

        monkeypatch.setattr(sys, "argv", ["evaluate"] + list(arguments))
        run_evaluation_cli(vectorized=entry == "cli_vector")
    elif entry == "api":
        from realm.eval import evaluate

        evaluate(**arguments)
    elif entry == "shared_api":
        shared_api(**arguments)
    else:
        campaign = _campaign_module()
        monkeypatch.setattr(sys, "argv", ["eval_policy"] + list(arguments))
        campaign.main()


#: ``realm.shared_eval.evaluate``'s own defaults where they differed from ``realm.eval.evaluate``'s; that second
#: API is gone (d4a: one evaluate()), so its callers pass them.
SHARED_API_DEFAULTS = dict(task="G1/put_fruit_on_plate", robot="G1D", max_steps=1200, horizon=15,
                           log_dir="logs/bimanual")


def shared_api(**kwargs):
    "A call of the former shared-engine API, as the one evaluate() takes it."
    from realm.eval import evaluate

    kwargs = dict(SHARED_API_DEFAULTS, **kwargs)
    renamed = dict(task="task_cfg_path", render="rendering_mode")
    return evaluate(**{renamed.get(name, name): value for name, value in kwargs.items()})


def _campaign_module():
    import importlib

    module = importlib.import_module("tooling.campaign.eval_policy")
    return module


def test_every_entry_resolves_as_pinned(surface):
    golden = json.loads(GOLDEN.read_text())
    table = cells()
    assert sorted(golden) == sorted(table)
    stale = {}
    for cell, (entry, arguments, environment) in table.items():
        got = surface(entry, arguments, environment)
        if got != golden[cell]:
            stale[cell] = got
    assert not stale, "entry surface moved:\n" + json.dumps({c: [golden[c], stale[c]] for c in stale}, indent=1)


@pytest.mark.parametrize("entry, arguments", [
    ("cli", REQUIRED + ["--task_cfg_path", _TWIN, "--task", "REALM_DROID10_TWIN/pick_spoon/default.yaml"]),
    ("cli_vector", REQUIRED + ["--robot", "G1D", "--task", "G1/put_fruit_on_plate", "--task_cfg_path", "G1/x"]),
    ("campaign", ["--task", "G1/put_fruit_on_plate", "--task_cfg_path", "G1/x"]),
])
def test_two_different_tasks_are_refused(surface, capsys, entry, arguments):
    "--task_cfg_path and --task given with different values refuse at parsing; neither is picked (NOTE 82)."
    with pytest.raises(SystemExit):
        surface(entry, arguments, {})
    assert "name one task" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------
# Q_d4 (i): one table of entry defaults
# ------------------------------------------------------------------------------------------------
#: What each entry resolves with no optional argument, per engine. d4c: one seed (D7), a shared robot's default task is
#: the twin of --task_id with its stage's background and one env per wave (D8), the episode is the robot's (D9).
_TWIN0 = "REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml"
ENTRY_DEFAULTS = {
    ("cli", "droid"): dict(seed=1234, max_steps=500, horizon=8, repeats=5, num_envs=1, log_dir="/app/logs/test/pi05",
                           background=None, host="127.0.0.1", task=None, task_id=0),
    ("cli", "shared"): dict(seed=1234, max_steps=1200, horizon=15, repeats=5, num_envs=1, log_dir="/logs/test/pi05",
                            background=None, host="127.0.0.1", task=_TWIN0),
    ("cli_vector", "droid"): dict(seed=1234, max_steps=500, horizon=8, repeats=25, num_envs=4,
                                  log_dir="/logs/test/pi05/vec", background=None, host="127.0.0.1", task=None,
                                  task_id=0),
    ("cli_vector", "shared"): dict(seed=1234, max_steps=1200, horizon=15, repeats=25, num_envs=1,
                                   log_dir="/logs/test/pi05", background=None, host="127.0.0.1", task=_TWIN0),
    ("api", "droid"): dict(seed=1234, max_steps=500, horizon=8, repeats=1, num_envs=1, log_dir="/app/logs",
                           background=None, host="127.0.0.1", task=None, task_id=0),
    ("api", "shared"): dict(seed=1234, max_steps=1200, horizon=15, repeats=1, num_envs=1, log_dir="/app/logs",
                            background=None, host="127.0.0.1", task=_TWIN0),
    ("shared_api", "shared"): dict(seed=1234, max_steps=1200, horizon=15, repeats=1, num_envs=1,
                                   log_dir="logs/bimanual", background="studio", host="127.0.0.1",
                                   task="G1/put_fruit_on_plate"),
    ("campaign", "shared"): dict(seed=1234, max_steps=1200, horizon=15, repeats=8, num_envs=4,
                                 log_dir="outputs/eval/policy", background="studio", host="localhost",
                                 task="G1/put_fruit_on_plate"),
}
_NO_FLAGS = {"cli": REQUIRED, "cli_vector": REQUIRED, "api": {}, "shared_api": {}, "campaign": []}


_SHARED_ROBOTS = ("G1D", "G1", "YAM", "YAM_crank_bimanual_aligned_pd_control", "G1_unitree")


@pytest.mark.parametrize("entry, engine, robot", [
    (entry, engine, robot) for entry, engine in sorted(ENTRY_DEFAULTS)
    for robot in (("DROID",) if engine == "droid" else _SHARED_ROBOTS)])
def test_entry_defaults_are_one_table(surface, entry, engine, robot):
    arguments = _NO_FLAGS[entry]
    if entry in ("cli", "cli_vector"):
        arguments = arguments + ([] if robot == "DROID" else ["--robot", robot])
    elif entry == "campaign":
        arguments = ["--task", "G1/put_fruit_on_plate", "--robot", robot]
    elif robot != "DROID":
        arguments = dict(arguments, robot=robot)
    (call,) = surface(entry, arguments, {})
    expected = dict(ENTRY_DEFAULTS[(entry, engine)])
    if engine == "droid":
        assert call["config"]["task_id"] == expected.pop("task_id")
    assert {key: call["config"][key] for key in expected} == expected
    assert call["config"]["robot"] == robot


# ------------------------------------------------------------------------------------------------
# Q_d4 (ii): the launcher seeds every RNG with RunConfig.seed
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("entry, arguments", [
    ("cli", REQUIRED), ("cli", REQUIRED + ["--seed", "7"]), ("cli_vector", REQUIRED),
    ("cli", REQUIRED + ["--robot", "G1D"]), ("cli", REQUIRED + ["--robot", "YAM", "--seed", "3"]),
    ("campaign", ["--task", "G1/put_fruit_on_plate"]), ("campaign", ["--task", "G1/put_fruit_on_plate", "--seed", "9"]),
])
def test_the_launcher_seed_is_the_run_seed(surface, entry, arguments):
    runtime = surface.runtime
    runtime.seeds.clear()
    (call,) = surface(entry, arguments, {})
    assert runtime.seeds == [call["config"]["seed"]]


def test_the_code_table_is_the_pinned_one():
    """realm.run_config.entry_defaults (ENTRY_DEFAULTS, DEFAULT_SEED and the robot's episode) holds the values the
    entries resolve above; the seed and the episode are in no row."""
    from realm.run_config import ENTRY_DEFAULTS as CODE, entry_defaults

    assert not any({"seed", "max_steps", "horizon"} & set(row) for row in CODE.values())
    for (entry, engine), expected in ENTRY_DEFAULTS.items():
        if entry == "shared_api":
            assert (entry, engine) not in CODE       # the second API is gone; SHARED_API_DEFAULTS are its callers'
            continue
        row = entry_defaults(entry, "DROID" if engine == "droid" else "G1D",
                             expected["task"] if entry == "campaign" else None)
        for key in ("seed", "max_steps", "horizon", "repeats", "num_envs", "background", "host"):
            assert row[key] == expected[key], (entry, engine, key)


@pytest.mark.parametrize("selection, argv, seed", [
    ("physx", {}, 1234), ("physx", dict(seed=7), 7), ("shared", {}, 1234), ("shared", dict(seed=5), 5)])
def test_the_real_launch_seeds_from_the_arguments_or_the_tools_default(monkeypatch, selection, argv, seed):
    "realm.sim.launcher.launch with Isaac Lab stood in: --seed, else DEFAULT_SEED for every tool (D7)."
    import realm.sim.launcher as launcher
    from realm.sim.shared_backend import DEFAULT
    from realm.sim.presets import resolve_preset

    seeded = []
    app = ModuleType("isaaclab.app")
    app.launch_simulation = lambda probe, args: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "isaaclab", ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    monkeypatch.setattr(launcher, "_probe", lambda *a: SimpleNamespace(sim=SimpleNamespace(device="cuda:0")))
    monkeypatch.setattr(launcher, "report_engine_settings", lambda: None)
    monkeypatch.setattr(launcher, "ensure_runtime_dir", lambda: None)
    monkeypatch.setattr(launcher, "seed_everything", seeded.append)
    monkeypatch.setattr(launcher, "_BACKEND", None)
    chosen = DEFAULT if selection == "shared" else resolve_preset(selection)
    with launcher.launch(chosen, dict(argv), cameras=False):
        assert launcher.active_backend() == DEFAULT
    assert seeded == [seed]


def test_start_keeps_the_runtime_open_for_the_process(monkeypatch):
    """realm.sim.launcher.start (shared robots) leaves launch_simulation entered until an explicit close: the CLI,
    controller_response, grippers/stroke and gallery/plan_render run after it returns (c10fcb4 closed Kit at once)."""
    import gc

    import realm.sim.launcher as launcher

    events = []

    @contextlib.contextmanager
    def launch_simulation(probe, args):
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    app = ModuleType("isaaclab.app")
    app.launch_simulation = launch_simulation
    monkeypatch.setitem(sys.modules, "isaaclab", ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    monkeypatch.setattr(launcher, "_probe", lambda *a: SimpleNamespace(sim=SimpleNamespace(device="cuda:0")))
    monkeypatch.setattr(launcher, "report_engine_settings", lambda: None)
    monkeypatch.setattr(launcher, "ensure_runtime_dir", lambda: None)
    monkeypatch.setattr(launcher, "seed_everything", lambda seed: None)
    monkeypatch.setattr(launcher, "_BACKEND", None)
    monkeypatch.setattr(launcher, "_LAUNCH", None, raising=False)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    launcher.start({}, cameras=False, full_res=False)
    gc.collect()
    assert events == ["enter"], "the launch context closed when start() returned"
    launcher._LAUNCH.__exit__(None, None, None)
    assert events == ["enter", "exit"]


# ------------------------------------------------------------------------------------------------
# Q_d4 (iii): the plan of an unseeded run, per robot and entry (pins the default-seed decision)
# ------------------------------------------------------------------------------------------------
#: First 16 hex digits of the first wave's plan hash with no seed given (Default kind, each entry's default task: a
#: shared robot's is the twin of task 0 since d4c, whose plan records the run seed; the campaign's seed 0 -> 1234
#: leaves its native Default plans unchanged).
UNSEEDED = {
    ("api", "DROID"): "b480fb70bf202ff3",
    ("api", "G1D"): "5ba3dc642039b8a6",
    ("api", "YAM"): "50b974401eae61c4",
    ("api", "G1"): "a0a4e3c50dd75282",
    ("cli", "DROID"): "b480fb70bf202ff3",
    ("cli", "G1D"): "5ba3dc642039b8a6",
    ("cli", "YAM"): "50b974401eae61c4",
    ("cli", "G1"): "a0a4e3c50dd75282",
    ("shared_api", "G1D"): "6a132c75796b9c42",
    ("shared_api", "YAM"): "03678a6cc4838f40",
    ("shared_api", "G1"): "cea002dd90855589",
    ("campaign", "G1D"): "8cafb640a7eb77a8",
    ("campaign", "YAM"): "25caf2f133a3ead6",
    ("campaign", "G1"): "40b556aba23f9b3f",
}


@pytest.mark.parametrize("entry, robot", sorted(UNSEEDED))
def test_unseeded_plan_hash_per_robot(surface, entry, robot):
    arguments = {"cli": REQUIRED + ([] if robot == "DROID" else ["--robot", robot]),
                 "api": {} if robot == "DROID" else dict(robot=robot),
                 "shared_api": dict(robot=robot),
                 "campaign": ["--task", "G1/put_fruit_on_plate", "--robot", robot]}[entry]
    (call,) = surface(entry, arguments, {})
    assert call["plan_sha256"][:16] == UNSEEDED[(entry, robot)]


# ------------------------------------------------------------------------------------------------
# d4b: a DROID twin on a shared robot through the one entry plans as the shared engine's own twin path
# ------------------------------------------------------------------------------------------------
def _twin_calls() -> list:
    "(cell, engine call) of every golden cell that hands a twin task to the shared engine."
    golden = json.loads(GOLDEN.read_text())
    return [(cell, call) for cell, calls in sorted(golden.items()) for call in calls
            if call.get("engine") == "shared" and "REALM_DROID10_TWIN" in str(call["config"]["task"])]


def test_twin_cells_on_shared_robots_plan_as_the_twin_matrix():
    """Each twin cell of the matrix on a shared robot (CLI, vector CLI, API, campaign) has the plan
    tooling.physics.twin_matrix.plan_cell builds for (robot, task, kind, seed); an explicit background is the run's."""
    from tooling.physics.twin_matrix import plan_cell

    calls = _twin_calls()
    assert {call["config"]["robot"] for _, call in calls} >= {"G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control"}
    compared = 0
    for cell, call in calls:
        config = call["config"]
        if config["background"] is not None:       # the twin matrix plans with the stage's own background only
            continue
        if ":" in call["plan_sha256"]:              # a refused cell (the parked drawers) is pinned by its message
            continue
        row = plan_cell(config["robot"], Path(config["task"]).parent.name, config["perturbation"], config["seed"])
        assert row["status"] == "ready", (cell, row.get("reason"))
        assert call["plan_sha256"] == row["plan_sha256"], cell
        compared += 1
    assert compared >= 9


@pytest.mark.parametrize("robot, task, kind, seed", [("G1D", "rotate_mug", "Default", 1234),
                                                     ("YAM", "put_green_block_into_bowl", "VB-POSE", 0)])
def test_the_shared_driver_runs_a_twin_as_its_census_stream(monkeypatch, tmp_path, robot, task, kind, seed):
    """realm.shared_eval._evaluate on a twin config: one env per wave whatever --num_envs, the stage's background,
    every rollout the plan of tooling.physics.layout_diversity.eval_stream (the census stream) journalled as its
    ScenePlan, and the env built from that plan's shared_view."""
    from realm import shared_eval
    from realm.environments.twin_transfer import shared_view
    from realm.realm_logging import plans_path, read_plan_lines
    from realm.robots.manipulators import ROBOTS
    from realm.run_config import CameraSetup, PolicyConfig, RunConfig
    from realm.sim.shared_backend import Backend
    from tooling.physics.layout_diversity import eval_stream
    from tooling.physics.twin_matrix import plan_cell

    class Built(Exception):
        "Raised by the stand-in env: the plans are journalled and the first env requested."

    built = []

    def shared_env(spec, **options):
        built.append(options)
        raise Built

    repeats = 3
    config = RunConfig(task=f"REALM_DROID10_TWIN/{task}/default.yaml", perturbation=kind, robot=robot,
                       repeats=repeats, num_envs=4, seed=seed, log_dir=tmp_path, background=None,
                       policy=PolicyConfig(model_type="debug"), cameras=CameraSetup(render=False), backend=Backend())
    with pytest.raises(Built):
        shared_eval._evaluate(config, shared_env)
    lines = read_plan_lines(plans_path(str(tmp_path), task, kind))
    assert [line["run_id"] for line in lines] == list(range(repeats))
    assert all(line["num_envs"] == 1 for line in lines)
    stream = eval_stream(robot, task, kind, repeats, seed)
    assert [_digest(line["plan"]["env_specs"]) for line in lines] == [_digest([spec]) for spec in stream]
    assert _digest(lines[0]["plan"]) == plan_cell(robot, task, kind, seed)["plan_sha256"]
    (options,) = built
    assert (options["num_envs"], options["background"]) == (1, f"hdri:twin__{task}")
    assert options["plan"] == shared_view(lines[0]["plan"], ROBOTS[robot]())


# ------------------------------------------------------------------------------------------------
# regeneration
# ------------------------------------------------------------------------------------------------
def compute() -> dict:
    "{cell id: [record of each engine call]} for the whole matrix."
    import tempfile

    with pytest.MonkeyPatch.context() as monkeypatch, tempfile.TemporaryDirectory() as tmp:
        surface = make_surface(monkeypatch, Path(tmp))
        return {cell: surface(*spec) for cell, spec in cells().items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="rewrite tests/golden/entry_surface.json")
    args = parser.parse_args(argv)
    out = compute()
    old = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if args.update:
        GOLDEN.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    moved = sorted(c for c in set(old) | set(out) if old.get(c) != out.get(c))
    print(f"{len(out)} cells; {len(moved)} differ from the golden" + "".join(f"\n  {c}" for c in moved))
    return 0


if __name__ == "__main__":
    sys.exit(main())


@pytest.mark.parametrize("given, expected", [
    (None, "--/crashreporter/url= --/crashreporter/compressDumpFiles=false --/crashreporter/preserveDump=true "
           "--/crashreporter/skipOldDumpUpload=true"),
    ("--ext-folder=/x --/crashreporter/url=http://dumps.local",
     "--ext-folder=/x --/crashreporter/url=http://dumps.local --/crashreporter/compressDumpFiles=false "
     "--/crashreporter/preserveDump=true --/crashreporter/skipOldDumpUpload=true"),
])
def test_offline_crash_kit_args_keep_the_callers_settings(given, expected):
    "Every launch hands Kit the offline crash-reporter settings; a setting the caller's --kit_args names wins."
    from realm.sim.launcher import offline_crash_kit_args

    assert offline_crash_kit_args(given) == expected
    assert offline_crash_kit_args(expected) == expected


def test_the_real_launch_hands_kit_the_offline_crash_reporter(monkeypatch):
    "realm.sim.launcher.launch passes OFFLINE_CRASH_REPORTER through kit_args (no minidump upload hang on the nodes)."
    import realm.sim.launcher as launcher
    from realm.sim.presets import resolve_preset

    seen = {}

    def launch_simulation(probe, args):
        seen.update(args)
        return contextlib.nullcontext()

    app = ModuleType("isaaclab.app")
    app.launch_simulation = launch_simulation
    monkeypatch.setitem(sys.modules, "isaaclab", ModuleType("isaaclab"))
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    monkeypatch.setattr(launcher, "_probe", lambda *a: SimpleNamespace(sim=SimpleNamespace(device="cuda:0")))
    monkeypatch.setattr(launcher, "report_engine_settings", lambda: None)
    monkeypatch.setattr(launcher, "ensure_runtime_dir", lambda: None)
    monkeypatch.setattr(launcher, "seed_everything", lambda seed: None)
    monkeypatch.setattr(launcher, "_BACKEND", None)
    with launcher.launch(resolve_preset("physx"), {"kit_args": "--ext-folder=/x"}, cameras=False):
        pass
    assert seen["kit_args"].split() == ["--ext-folder=/x", *launcher.OFFLINE_CRASH_REPORTER]
