"""The path variables are read into one ``Paths`` record; the robot-definition and catalogue expanders keep their
own defaults (the definition treats an empty REALM_REPO as unset and does not expand ``~``; the catalogue does)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from realm.assets import catalog
from realm.common.paths import DEFAULT_ASSET_ROOT, Paths
from realm.robots.definition import expand_asset_path

CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIABLES = ("REALM_REPO", "REALM_ASSET_ROOT", "REALM_NUCLEUS_DIR")


@pytest.fixture
def environ(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_paths_hold_the_variables_as_set():
    assert Paths.from_environ({}) == Paths()
    assert Paths.from_environ(dict(REALM_REPO="/r", REALM_ASSET_ROOT="", REALM_NUCLEUS_DIR="/n", OTHER="x")) == \
        Paths(repo="/r", asset_root="", nucleus="/n")


def test_unset_variables_take_each_readers_default(environ):
    assert expand_asset_path("${REALM_REPO}/a.usd") == f"{CHECKOUT}/a.usd"
    assert expand_asset_path("${REALM_ASSET_ROOT}/a.usd") == f"{DEFAULT_ASSET_ROOT}/a.usd"
    assert catalog.repo_root() == CHECKOUT and catalog.asset_root() == DEFAULT_ASSET_ROOT


def test_set_variables_reach_both_readers(environ):
    environ.setenv("REALM_REPO", "/repo")
    environ.setenv("REALM_ASSET_ROOT", "/assets")
    environ.setenv("REALM_NUCLEUS_DIR", "/nucleus")
    assert expand_asset_path("${REALM_REPO}/${REALM_ASSET_ROOT}/${ISAAC_NUCLEUS_DIR}") == "/repo//assets//nucleus"
    assert catalog.expand_path("${REALM_REPO}/${REALM_ASSET_ROOT}") == "/repo//assets"


def test_empty_and_home_relative_values_keep_each_readers_rule(environ):
    environ.setenv("REALM_REPO", "")
    environ.setenv("REALM_ASSET_ROOT", "~/assets")
    assert expand_asset_path("${REALM_REPO}|${REALM_ASSET_ROOT}") == f"{CHECKOUT}|~/assets"
    assert catalog.repo_root() == "" and catalog.asset_root() == os.path.expanduser("~/assets")


def test_host_asset_root_is_the_variable_else_the_host_default(monkeypatch, tmp_path):
    from realm.common import paths

    assert paths.host_asset_root(dict(REALM_ASSET_ROOT_HOST="/h")) == Path("/h")
    assert paths.host_asset_root(dict(REALM_ASSET_ROOT_HOST="")) == Path("")       # as set, like os.environ.get
    assert paths.host_asset_root({}) == (paths.host_path("asset_root") or paths.REPO_ROOT / "data/realm_assets")
    (tmp_path / "host_paths.yaml").write_text("asset_root: null\n")
    monkeypatch.setattr(paths, "HOST_PATHS", tmp_path / "host_paths.yaml")
    assert paths.host_asset_root({}) == paths.REPO_ROOT / "data/realm_assets"
    (tmp_path / "host_paths.yaml").write_text("asset_root: /d\n")
    assert paths.host_path("asset_root") == Path("/d") and paths.host_asset_root({}) == Path("/d")
    assert paths.host_path("unset_root") is None
    monkeypatch.setattr(paths, "HOST_PATHS", tmp_path / "missing.yaml")
    assert paths.host_path("asset_root") is None


def test_offline_droid_robot_resolves_to_the_nucleus_mirror(environ, tmp_path):
    """The DROID robot (franka.usd) is not in the repository: ``python -m realm.assets.nucleus --root
    /data/realm_assets/nucleus`` mirrors its USD closure with a manifest, the container entrypoint points
    REALM_NUCLEUS_DIR at the mirror when the manifest is there, and the definition then resolves to the local file.
    Without the variable the macro is Isaac Lab's (NVIDIA's asset server), or left unexpanded on a host without it."""
    import json

    from realm.assets import nucleus
    from realm.robots.definition import load_definition

    entrypoint = (Path(CHECKOUT) / ".docker/realm-entrypoint.sh").read_text()
    assert ('if [ -f "${REALM_ASSET_ROOT}/nucleus/manifest.json" ]; then\n'
            '  export REALM_NUCLEUS_DIR="${REALM_ASSET_ROOT}/nucleus/Isaac"\nfi') in entrypoint
    definition = load_definition("droid")
    assert definition.usd_path == "${ISAAC_NUCLEUS_DIR}/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    assert nucleus.TARGET == "Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    environ.setenv("REALM_NUCLEUS_DIR", str(tmp_path / "Isaac"))
    assert definition.expanded_usd_path() == str(tmp_path / nucleus.TARGET)

    # --verify-only: no manifest, a missing target and a changed file are each refused by name
    assert nucleus.verify(tmp_path) == [str(tmp_path / "manifest.json")]
    usd = tmp_path / nucleus.TARGET
    usd.parent.mkdir(parents=True)
    usd.write_bytes(b"#usda 1.0\n")
    manifest = dict(base_url="x", target=nucleus.TARGET, files={nucleus.TARGET: nucleus._sha256(usd)})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert nucleus.verify(tmp_path) == []
    usd.write_bytes(b"changed")
    assert nucleus.verify(tmp_path) == [nucleus.TARGET]
    (tmp_path / "manifest.json").write_text(json.dumps(dict(manifest, files={})))
    assert nucleus.verify(tmp_path) == ["manifest has no target asset"]
    environ.setattr("sys.argv", ["nucleus", "--root", str(tmp_path / "none"), "--verify-only"])
    with pytest.raises(SystemExit, match="DROID asset mirror missing or changed"):
        nucleus.main()
