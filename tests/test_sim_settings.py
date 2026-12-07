"""The camera, collider-ladder and shared-engine settings (realm/config/engine.py): each variable parses as its old
in-place reader did, and the readers in realm/sim take the settings as an argument instead of the environment."""
from __future__ import annotations

import dataclasses

import pytest

from realm.config.engine import ColliderSettings, EngineSettings, RenderSettings, SharedEngineSettings
from realm.sim import camera_stream
from realm.sim.camera_rules import OBSERVATION_SIZES, fisheye_photometry, observation_size
from realm.sim.colliders.ladder import (DEFAULT_CACHE_DIR, NEWTON_PRECISE_MIN_DEPTH_M, PRECISE_MIN_DEPTH_M,
                                        collider_cache_dir, collider_rules_mode, newton_hull_vertex_limit,
                                        precise_min_depth)

LENS = dict(cx=320.0, cy=240.0, ftheta=(0.0, 0.004, 0.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("cls", [RenderSettings, ColliderSettings, SharedEngineSettings])
def test_unset_environment_is_the_defaults(cls):
    assert cls.from_env({"PATH": "/bin"}) == cls()
    names = [f.metadata["env"] for f in dataclasses.fields(cls)]
    assert len(names) == len(set(names))


def test_engine_settings_own_none_of_their_variables():
    owned = {f.metadata["env"] for f in dataclasses.fields(EngineSettings)}
    for cls in (RenderSettings, ColliderSettings, SharedEngineSettings):
        assert not owned & {f.metadata["env"] for f in dataclasses.fields(cls)}


@pytest.mark.parametrize("variable, raw, field, value", [
    ("REALM_CAMERA_PHOTOMETRY", "0", "camera_photometry", False),
    ("REALM_CAMERA_PHOTOMETRY", "", "camera_photometry", True),
    ("REALM_CAMERA_JPEG", "40", "camera_jpeg", 40),
    ("REALM_CAMERA_JPEG", "0", "camera_jpeg", 0),
    ("REALM_CAMERA_JPEG", "", "camera_jpeg", None),
    ("REALM_CAMERA_STREAM", "0", "camera_stream", False),
    ("REALM_CAMERA_STREAM", "1", "camera_stream", True),
])
def test_render_variables(variable, raw, field, value):
    assert getattr(RenderSettings.from_env({variable: raw}), field) == value


def test_removed_render_scale_is_refused():
    with pytest.raises(ValueError, match="REALM_RENDER_SCALE was removed"):
        RenderSettings.from_env({"REALM_RENDER_SCALE": "0.5"})


@pytest.mark.parametrize("variable, raw, field, value", [
    ("REALM_COLLIDER_RULES", " Legacy ", "collider_rules", "legacy"),
    ("REALM_COLLIDER_RULES", "0", "collider_rules", "off"),
    ("REALM_COLLIDER_RULES", "NONE", "collider_rules", "off"),
    ("REALM_COLLIDER_RULES", "anything", "collider_rules", "auto"),
    ("REALM_NEWTON_PRECISE_MIN_DEPTH_M", " 0.004 ", "newton_precise_min_depth", 0.004),
    ("REALM_NEWTON_PRECISE_MIN_DEPTH_M", "  ", "newton_precise_min_depth", None),
    ("REALM_NEWTON_HULL_VERTICES", "32", "newton_hull_vertices", 32),
    ("REALM_NEWTON_HULL_VERTICES", "", "newton_hull_vertices", None),
    ("REALM_COLLIDER_CACHE", "/tmp/c", "collider_cache", "/tmp/c"),
])
def test_collider_variables(variable, raw, field, value):
    assert getattr(ColliderSettings.from_env({variable: raw}), field) == value


@pytest.mark.parametrize("env, value", [({}, SharedEngineSettings()), ({"BIMAN_NEWTON_SUBSTEPS": "8"},
                                                                       SharedEngineSettings(newton_substeps=8)),
                                        ({"BIMAN_GROUND": "shared"}, SharedEngineSettings(shared_ground=True)),
                                        ({"BIMAN_GROUND": "per_env"}, SharedEngineSettings())])
def test_shared_engine_variables(env, value):
    assert SharedEngineSettings.from_env(env) == value


def test_readers_take_the_settings_without_the_environment(monkeypatch, tmp_path):
    for variable in ("REALM_FULL_RES", "REALM_CAMERA_PHOTOMETRY", "REALM_CAMERA_JPEG", "REALM_CAMERA_STREAM",
                     "REALM_RENDER_SCALE", "REALM_COLLIDER_RULES", "REALM_NEWTON_PRECISE_MIN_DEPTH_M",
                     "REALM_NEWTON_HULL_VERTICES", "REALM_COLLIDER_CACHE"):
        monkeypatch.delenv(variable, raising=False)
    native, small = next(iter(OBSERVATION_SIZES.items()))
    assert observation_size(*native, full_res=False) == small
    assert observation_size(*native, full_res=True) == native
    assert not camera_stream.enabled(RenderSettings(camera_stream=False)) and camera_stream.enabled()
    spec = {"exposure": {"target_srgb_mean": 110.0}}
    assert fisheye_photometry(640, 480, *LENS.values(), None, spec, RenderSettings(camera_photometry=False)) is None
    jpeg = fisheye_photometry(640, 480, *LENS.values(), None, None, RenderSettings(camera_jpeg=40))
    assert jpeg.jpeg == 40 and not jpeg.shading
    assert fisheye_photometry(640, 480, *LENS.values(), None, None) is None

    assert precise_min_depth("newton") == NEWTON_PRECISE_MIN_DEPTH_M
    assert precise_min_depth("newton", ColliderSettings(newton_precise_min_depth=0.004)) == 0.004
    assert precise_min_depth("physx", ColliderSettings(newton_precise_min_depth=0.004)) == PRECISE_MIN_DEPTH_M
    assert collider_rules_mode() == "auto" and collider_rules_mode(ColliderSettings(collider_rules="off")) == "off"
    assert newton_hull_vertex_limit() is None and newton_hull_vertex_limit(ColliderSettings(newton_hull_vertices=16)) == 16
    assert DEFAULT_CACHE_DIR == ColliderSettings().collider_cache
    assert collider_cache_dir(ColliderSettings(collider_cache=str(tmp_path / "cache"))) == str(tmp_path / "cache")
