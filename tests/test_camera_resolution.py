"""Fixed observation sizes and calibrated projection at the sensor configuration boundary."""
from __future__ import annotations

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from realm.config.engine import full_res_or_env
from realm.sim.camera_rules import observation_size
from tests._registered import profiles, registered


@pytest.mark.parametrize("native,small", [((1280, 720), (320, 180)),
                                         ((960, 720), (320, 240)),
                                         ((640, 480), (320, 240))])
def test_fixed_sizes_and_native_override(native, small):
    assert observation_size(*native, False) == small
    assert observation_size(*native, True) == native


def test_relative_scaling_is_refused(monkeypatch):
    from realm.config.engine import RenderSettings

    from realm.evaluation_cli import run_evaluation_cli

    monkeypatch.setenv("REALM_RENDER_SCALE", "0.5")
    with pytest.raises(ValueError, match="removed"):
        RenderSettings.from_env()
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model_type", "openpi", "--model_name", "pi05", "--port", "8000",
                                      "--experiment_name", "test"])
    with pytest.raises(ValueError, match="removed"):
        run_evaluation_cli()


def test_relative_scaling_is_refused_by_both_evaluate_calls(monkeypatch):
    "A direct evaluate() of either engine builds its RunConfig first, which refuses REALM_RENDER_SCALE."
    import realm.eval as droid_driver
    from realm.eval import SUPPORTED_PERTURBATIONS
    from realm.run_config import RunConfig

    monkeypatch.setenv("REALM_RENDER_SCALE", "0.5")
    for build in (lambda: RunConfig.from_evaluate_kwargs({}, SUPPORTED_PERTURBATIONS), droid_driver.evaluate,
                  *(lambda: droid_driver.evaluate(robot=robot) for robot in registered("G1D"))):
        with pytest.raises(ValueError, match="REALM_RENDER_SCALE was removed"):
            build()


@pytest.mark.parametrize("robot_key", registered("G1D", "YAM", "YAM_crank_bimanual_aligned_pd_control"))
@pytest.mark.parametrize("full_res", [False, True])
@pytest.mark.parametrize("crop", [False, True])
def test_all_calibrated_views_preserve_projection(monkeypatch, robot_key, full_res, crop):
    class Config(SimpleNamespace):
        @classmethod
        def from_intrinsic_matrix(cls, **kwargs):
            return cls(**kwargs)

        OffsetCfg = SimpleNamespace

    for name in ("isaaclab", "isaaclab.sim", "isaaclab.sensors", "isaaclab.sim.spawners",
                 "isaaclab.sim.spawners.sensors", "isaaclab.sim.spawners.sensors.sensors_cfg"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["isaaclab.sim"].PinholeCameraCfg = Config
    sys.modules["isaaclab.sensors"].CameraCfg = Config
    sys.modules["isaaclab.sim.spawners.sensors.sensors_cfg"].OpenCvPinholeDistortionCfg = Config
    monkeypatch.delenv("REALM_RENDER_SCALE", raising=False)
    robot = profiles()[robot_key]()
    robot.full_res = full_res
    robot.knobs = replace(robot.knobs, cam_crop=crop)
    specs = robot.camera_specs()
    configs = robot.camera_cfgs()
    for key, cfg in configs.items():
        native = getattr(robot, "image_sizes", {}).get(key, (640, 480))
        expected = native if full_res else observation_size(*native, False)
        r, c, h, w = robot.camera_crops[key]
        assert (w, h) == tuple(expected)
        fx, fy, cx, cy = specs[key][3:7]
        if crop:
            k = cfg.spawn.intrinsic_matrix
            actual = np.array([k[0], k[4], k[2]-c, k[5]-r])
        else:
            d = cfg.spawn.distortion
            actual = np.array([d.fx, d.fy, d.cx, d.cy])
        target = np.array([fx*w/native[0], fy*h/native[1], cx*w/native[0], cy*h/native[1]])
        np.testing.assert_allclose(actual, target, atol=0.5 if crop else 1e-9, rtol=0)


def test_cli_offers_only_fixed_presets():
    from realm.evaluation_cli import build_evaluation_parser

    parser = build_evaluation_parser()
    assert "--full-res" in parser._option_string_actions
    assert "--render_scale" not in parser._option_string_actions


def test_droid_full_resolution_preserves_other_plan_fields(monkeypatch):
    import json

    from tests.test_planner import plan

    monkeypatch.delenv("REALM_RENDER_SCALE", raising=False)
    small = json.loads(plan("rotate_mug", multi_view=True).to_json())
    native = json.loads(plan("rotate_mug", multi_view=True, full_res=True).to_json())
    for a, b in zip(small["env_specs"], native["env_specs"]):
        for ca, cb in zip(a["cameras"], b["cameras"]):
            assert (ca["width"], ca["height"]) == (320, 180)
            assert (cb["width"], cb["height"]) == (1280, 720)
            ca["width"], ca["height"] = cb["width"], cb["height"]
    assert small == native


@pytest.mark.parametrize("exported, given, expected", [
    ("1", None, True), ("0", None, False), (None, None, False), ("yes", None, False),
    ("1", False, False), ("0", True, True), (None, True, True)])
def test_evaluate_takes_full_resolution_from_the_argument_or_an_exported_variable(monkeypatch, exported, given,
                                                                                expected):
    """evaluate(), either engine (the shared one when this tree carries it): an exported REALM_FULL_RES=1 counts when
    no full_res is given; a given one wins."""
    import realm.eval as droid_driver
    import realm.sim.launcher as shared_launcher
    from realm.sim.shared_backend import DEFAULT
    from tests._registered import shared_driver as registered_driver

    shared_driver = registered_driver()

    if exported is None:
        monkeypatch.delenv("REALM_FULL_RES", raising=False)
    else:
        monkeypatch.setenv("REALM_FULL_RES", exported)
    seen = []
    monkeypatch.setattr(droid_driver, "_evaluate_droid", lambda config: seen.append(config.render.full_res))
    if shared_driver is not None:
        monkeypatch.setattr(shared_driver, "_evaluate", lambda config, shared_env: seen.append(config.render.full_res))
    monkeypatch.setitem(sys.modules, "realm.environments.env", ModuleType("realm.environments.env"))
    sys.modules["realm.environments.env"].shared_env = None
    monkeypatch.setattr(shared_launcher, "active_backend", lambda: DEFAULT)
    arguments = {} if given is None else dict(full_res=given)
    droid_driver.evaluate(**arguments)
    if shared_driver is not None:
        droid_driver.evaluate(robot="G1D", **arguments)     # the hand-off to the shared engine
    assert seen == [expected] * (2 if shared_driver is not None else 1)


@pytest.mark.parametrize("exported, flag, expected", [
    ("1", [], True), ("0", [], False), ("1", ["--no-full-res"], False), ("0", ["--full-res"], True)])
def test_the_cli_flag_wins_and_an_exported_variable_counts_without_one(monkeypatch, exported, flag, expected):
    """--full-res / --no-full-res travel as an argument and win; without either an exported REALM_FULL_RES=1 counts,
    as for evaluate() and eval_policy (planner A38.2). The CLI writes no variable."""
    import os

    import realm.evaluation_cli as cli

    calls = []
    monkeypatch.setenv("REALM_FULL_RES", exported)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model_type", "openpi", "--model_name", "pi05", "--port", "8000",
                                      "--experiment_name", "test"] + flag)

    class Launch:
        def __init__(self, preset, args, full_res=False):
            calls.append(("launch", full_res))

        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False
    monkeypatch.setattr(cli.launcher, "launch", Launch)
    monkeypatch.setattr(cli, "evaluate", lambda **kwargs: calls.append(("evaluate", kwargs["full_res"])))
    monkeypatch.setattr(cli, "ffmpeg_executable", lambda: "ffmpeg")  # a recording run; this host may have none
    cli.run_evaluation_cli()
    assert calls[0] == ("launch", expected) and calls[1][0] == "evaluate"
    assert full_res_or_env(calls[1][1]) is expected
    assert os.environ["REALM_FULL_RES"] == exported
