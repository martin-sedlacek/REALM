"""The container launchers (scripts/run_docker.sh, scripts/run_apptainer.sh) with a stubbed ``docker`` / ``apptainer``:
the persistent caches are bound where the code inside expects them. Never starts a container."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from realm.sim import launcher

ROOT = Path(__file__).resolve().parents[1]


def _stub(tmp_path, name, body):
    binary = tmp_path / "bin"
    binary.mkdir(exist_ok=True)
    path = binary / name
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)
    return binary


def _env(tmp_path, binary, **extra):
    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ["PATH"], REALM_DATA_PATH=str(tmp_path / "data"),
               REALM_LOG_DIR=str(tmp_path / "logs"), REALM_TMP_DIR=str(tmp_path / "tmp"), ACCEPT_EULA="Y",
               CALL_TRACE=str(tmp_path / "argv"))
    for name in ("REALM_ASSET_ROOT", "CONTAINER_HOME", "REALM_COLLIDER_CACHE", "REALM_KIT_CACHE", "SLURM_JOB_ID",
                 "REALM_OVERLAY_DIR", "REALM_APPTAINER_ARGS", "REALM_PYDEPS"):
        env.pop(name, None)
    return dict(env, **extra)


def _binds(argv, flag):
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_docker_launcher_persists_the_collider_cache(tmp_path):
    """run_docker.sh: REALM's collider cache (``~/.cache/realm``) is a host directory under ``$REALM_DATA_PATH/isaac-sim``,
    so a second container run reads the decompositions the first one wrote."""
    binary = _stub(tmp_path, "docker", 'printf "%s\\0" "$@" > "$CALL_TRACE"\n')
    trace = tmp_path / "argv"

    def mounts(**extra):
        subprocess.run(["bash", "scripts/run_docker.sh", "python", "-c", "pass"], cwd=ROOT,
                       env=_env(tmp_path, binary, **extra), capture_output=True, text=True, check=True)
        argv = trace.read_bytes().decode().split("\0")[:-1]
        assert argv[0] == "run" and argv[-3:] == ["python", "-c", "pass"]
        return _binds(argv, "-v")

    data = tmp_path / "data"
    cache = data / "isaac-sim/cache/realm"
    assert f"{cache}:/root/.cache/realm:rw" in mounts()
    assert cache.is_dir()                                   # created on the host, so Docker does not make it root-owned
    # the cache follows the container home; nothing sets REALM_COLLIDER_CACHE inside, so the default path is used
    assert f"{cache}:/home/realm/.cache/realm:rw" in mounts(CONTAINER_HOME="/home/realm")
    assert "REALM_COLLIDER_CACHE" not in (ROOT / ".docker/realm.Dockerfile").read_text()
    # the OVRTX caches realm.sim.launcher writes live under the persisted Kit cache bind
    assert f"{data}/isaac-sim/kit/cache:/isaac-sim/kit/cache:rw" in mounts()


@pytest.mark.parametrize("name", ["OVRTX_SHADER_CACHE_DIR", "OVRTX_DATASTORE_CACHE_DIR"])
def test_the_ovrtx_caches_sit_under_the_kit_cache_bind(name):
    assert os.path.dirname(getattr(launcher, name)) == "/isaac-sim/kit/cache"


def test_apptainer_launcher_binds_the_shared_kit_cache_or_a_seeded_copy(tmp_path):
    """run_apptainer.sh outside Slurm binds ``$REALM_DATA_PATH/isaac-sim/kit/cache``; ``REALM_KIT_CACHE=<dir>`` binds a
    copy seeded once with the shader caches, the OVRTX ones (realm.sim.launcher) among them."""
    binary = _stub(tmp_path, "apptainer", '[[ "$1" == exec && "$3" == test ]] && exit 0\n'
                                          'printf "%s\\0" "$@" > "$CALL_TRACE"\n')
    trace = tmp_path / "argv"
    sif = tmp_path / "realm.sif"
    sif.write_text("")

    def binds(**extra):
        subprocess.run(["bash", "scripts/run_apptainer.sh", "python", "-c", "pass"], cwd=ROOT,
                       env=_env(tmp_path, binary, REALM_SIF=str(sif), **extra), capture_output=True, text=True,
                       check=True)
        argv = trace.read_bytes().decode().split("\0")[:-1]
        assert argv[0] == "exec" and argv[-3:] == ["python", "-c", "pass"]
        assert "--writable-tmpfs" in argv                    # no Slurm job: no node-local overlay
        return _binds(argv, "--bind")

    shared = tmp_path / "data/isaac-sim/kit/cache"
    assert f"{shared}:/isaac-sim/kit/cache" in binds()
    for sub in (os.path.basename(launcher.OVRTX_SHADER_CACHE_DIR), os.path.basename(launcher.OVRTX_DATASTORE_CACHE_DIR),
                "unrelated"):
        (shared / sub).mkdir(parents=True)
        (shared / sub / "blob").write_text(sub)
    copy = tmp_path / "kitcache"
    assert f"{copy}:/isaac-sim/kit/cache" in binds(REALM_KIT_CACHE=str(copy))
    assert (copy / "ovrtx_shadercache/blob").read_text() == "ovrtx_shadercache"
    assert (copy / "ovrtx_datastore/blob").read_text() == "ovrtx_datastore"
    assert not (copy / "unrelated").exists() and (copy / ".seeded").exists()
    (shared / "ovrtx_datastore/blob").write_text("newer")
    binds(REALM_KIT_CACHE=str(copy))
    assert (copy / "ovrtx_datastore/blob").read_text() == "ovrtx_datastore"   # seeded once, never overwritten
