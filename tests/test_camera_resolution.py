"""Fixed observation sizes and calibrated projection at the sensor configuration boundary."""
from __future__ import annotations

import sys

import pytest

from realm.config.engine import full_res_or_env
from realm.sim.camera_rules import observation_size


@pytest.mark.parametrize("native,small", [((1280, 720), (320, 180))])
def test_fixed_sizes_and_native_override(native, small):
    assert observation_size(*native, False) == small
    assert observation_size(*native, True) == native
    assert observation_size(*native, "2x") == (2 * small[0], 2 * small[1])
    assert observation_size(640, 480, "2x") == (640, 480)  # unknown sizes are kept


def test_the_camera_size_setting_takes_three_values():
    for given in (True, False, "2x"):
        assert full_res_or_env(given, {"REALM_FULL_RES": "1"}) is given
    assert full_res_or_env(None, {"REALM_FULL_RES": "2x"}) == "2x"
    with pytest.raises(ValueError, match="full_res must be"):
        full_res_or_env("4x")


def test_relative_scaling_is_refused(monkeypatch):
    from realm.config.engine import RenderSettings

    from realm.run.evaluation_cli import run_evaluation_cli

    monkeypatch.setenv("REALM_RENDER_SCALE", "0.5")
    with pytest.raises(ValueError, match="removed"):
        RenderSettings.from_env()
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model_type", "openpi", "--model_name", "pi05", "--port", "8000",
                                      "--experiment_name", "test"])
    with pytest.raises(ValueError, match="removed"):
        run_evaluation_cli()


def test_relative_scaling_is_refused_by_evaluate(monkeypatch):
    "A direct evaluate() builds its RunConfig first, which refuses REALM_RENDER_SCALE."
    import realm.run.eval as droid_driver
    from realm.run.eval import SUPPORTED_PERTURBATIONS
    from realm.run.run_config import RunConfig

    monkeypatch.setenv("REALM_RENDER_SCALE", "0.5")
    for build in (lambda: RunConfig.from_evaluate_kwargs({}, SUPPORTED_PERTURBATIONS), droid_driver.evaluate):
        with pytest.raises(ValueError, match="REALM_RENDER_SCALE was removed"):
            build()


def test_cli_offers_only_fixed_presets():
    from realm.run.evaluation_cli import build_evaluation_parser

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


def test_droid_2x_cameras_are_twice_the_default(monkeypatch):
    from tests.test_planner import plan

    monkeypatch.delenv("REALM_RENDER_SCALE", raising=False)
    cameras = plan("rotate_mug", multi_view=True, full_res="2x").env_specs[0].cameras
    assert len(cameras) == 3 and {(c.width, c.height) for c in cameras} == {(640, 360)}


@pytest.mark.parametrize("exported, given, expected", [
    ("1", None, True), ("0", None, False), (None, None, False), ("yes", None, False),
    ("1", False, False), ("0", True, True), (None, True, True),
    ("2x", None, "2x"), ("1", "2x", "2x"), ("2x", True, True)])
def test_evaluate_takes_full_resolution_from_the_argument_or_an_exported_variable(monkeypatch, exported, given,
                                                                                expected):
    """evaluate(): an exported REALM_FULL_RES=1 counts when no full_res is given; a given one wins."""
    import realm.run.eval as droid_driver

    if exported is None:
        monkeypatch.delenv("REALM_FULL_RES", raising=False)
    else:
        monkeypatch.setenv("REALM_FULL_RES", exported)
    seen = []
    monkeypatch.setattr(droid_driver, "_evaluate_droid", lambda config: seen.append(config.render.full_res))
    arguments = {} if given is None else dict(full_res=given)
    droid_driver.evaluate(**arguments)
    assert seen == [expected]


@pytest.mark.parametrize("exported, flag, expected", [
    ("1", [], True), ("0", [], False), ("1", ["--no-full-res"], False), ("0", ["--full-res"], True),
    ("0", ["--res-2x"], "2x"), ("2x", [], "2x"), ("2x", ["--no-full-res"], False)])
def test_the_cli_flag_wins_and_an_exported_variable_counts_without_one(monkeypatch, exported, flag, expected):
    """--full-res / --no-full-res travel as an argument and win; without either an exported REALM_FULL_RES=1 counts,
    as for evaluate(). The CLI writes no variable."""
    import os

    import realm.run.evaluation_cli as cli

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
    assert full_res_or_env(calls[1][1]) == expected
    assert os.environ["REALM_FULL_RES"] == exported
