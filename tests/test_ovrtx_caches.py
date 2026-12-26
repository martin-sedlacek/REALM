"""OVRTX cache redirection in realm/sim/launcher.py (host only): the shader and datastore caches land on the Kit
cache bind, and the datastore cache reaches the renderer config before init."""

from __future__ import annotations

import sys
import types

import realm.sim.launcher as launcher


def test_ovrtx_datastore_cache_is_set_on_the_config_before_shader_redirect(tmp_path, monkeypatch):
    calls = []
    shader_module = types.ModuleType("isaaclab_ov.renderers.ovrtx_shader_cache")

    def redirect_shader_cache(config):
        calls.append(config.datastore_cache)

    shader_module.redirect_shader_cache = redirect_shader_cache
    renderer_module = types.ModuleType("isaaclab_ov.renderers.ovrtx_renderer")
    renderer_module.redirect_shader_cache = redirect_shader_cache
    package = types.ModuleType("isaaclab_ov.renderers")
    package.ovrtx_shader_cache = shader_module
    monkeypatch.setitem(sys.modules, "isaaclab_ov", types.ModuleType("isaaclab_ov"))
    monkeypatch.setitem(sys.modules, "isaaclab_ov.renderers", package)
    monkeypatch.setitem(sys.modules, "isaaclab_ov.renderers.ovrtx_shader_cache", shader_module)
    monkeypatch.setitem(sys.modules, "isaaclab_ov.renderers.ovrtx_renderer", renderer_module)
    monkeypatch.setenv("OVRTX_DATASTORE_CACHE_PATH", str(tmp_path / "ovrtx_datastore"))

    path = launcher.ensure_ovrtx_datastore_cache()
    assert path == str(tmp_path / "ovrtx_datastore") and (tmp_path / "ovrtx_datastore").is_dir()
    assert launcher.ensure_ovrtx_datastore_cache() == path  # idempotent: no double wrap
    config = types.SimpleNamespace(datastore_cache=None)
    renderer_module.redirect_shader_cache(config)
    assert calls == [f"local://{path}"] and config.datastore_cache == f"local://{path}"
    explicit = types.SimpleNamespace(datastore_cache="grpcdns://host:1")
    shader_module.redirect_shader_cache(explicit)
    assert explicit.datastore_cache == "grpcdns://host:1"


def test_ovrtx_datastore_cache_skips_without_runtime_or_writable_bind(tmp_path, monkeypatch):
    monkeypatch.delenv("OVRTX_DATASTORE_CACHE_PATH", raising=False)
    monkeypatch.setattr(launcher, "OVRTX_DATASTORE_CACHE_DIR", str(tmp_path / "missing" / "ovrtx_datastore"))
    assert launcher.ensure_ovrtx_datastore_cache() is None


def test_ovrtx_shader_cache_keeps_an_explicit_path_and_skips_without_a_bind(tmp_path, monkeypatch):
    monkeypatch.setenv("OVRTX_SHADER_CACHE_PATH", str(tmp_path / "mine"))
    assert launcher.ensure_ovrtx_shader_cache() == str(tmp_path / "mine")
    monkeypatch.delenv("OVRTX_SHADER_CACHE_PATH")
    monkeypatch.setattr(launcher, "OVRTX_SHADER_CACHE_DIR", str(tmp_path / "missing" / "ovrtx_shadercache"))
    assert launcher.ensure_ovrtx_shader_cache() is None and "OVRTX_SHADER_CACHE_PATH" not in launcher.os.environ
    (tmp_path / "bind").mkdir()
    monkeypatch.setattr(launcher, "OVRTX_SHADER_CACHE_DIR", str(tmp_path / "bind" / "ovrtx_shadercache"))
    assert launcher.ensure_ovrtx_shader_cache() == str(tmp_path / "bind" / "ovrtx_shadercache")
    assert (tmp_path / "bind" / "ovrtx_shadercache").is_dir()
    assert launcher.os.environ["OVRTX_SHADER_CACHE_PATH"] == str(tmp_path / "bind" / "ovrtx_shadercache")


def test_prepare_renderer_touches_the_caches_only_for_ovrtx_with_cameras(monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "ensure_ovrtx_shader_cache", lambda: calls.append("shader"))
    monkeypatch.setattr(launcher, "ensure_ovrtx_datastore_cache", lambda: calls.append("datastore"))
    launcher.prepare_renderer("ovrtx", cameras=False)
    launcher.prepare_renderer("rtx", cameras=True)
    assert calls == []
    launcher.prepare_renderer("ovrtx", cameras=True)
    assert calls == ["shader", "datastore"]
