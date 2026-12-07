"""Exercise launchers with stubbed Slurm/container commands; never launch a simulator."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from realm.config.shared import DEFAULT_SEED
from realm.sim.presets import DEFAULT_PRESET

ROOT = Path(__file__).resolve().parents[1]

#: Launch scripts that name a preset when the caller gives none. Bash cannot import the default, so
#: each literal is pinned to ``realm.sim.presets.DEFAULT_PRESET`` here.
PRESET_LITERALS = {
    "scripts/clara/lib/common.sh": 'SIM_PRESET="{}"',
    "scripts/cluster_evals/run_evals_for_ckpt.sh": 'SIM_PRESET="{}"',
    "scripts/cluster_evals/run_single_eval.sh": 'SIM_PRESET="{}"',
    "scripts/karolina/run_eval_for_ckpt.sh": 'SIM_PRESET="{}"',
    "scripts/karolina/run_eval_single.sh": 'SIM_PRESET="{}"',
    "scripts/clara/interactive/sbatch_eval_pi05.sh": "SIM_PRESET=${{SIM_PRESET:-{}}}",
    "scripts/clara/interactive/sbatch_eval_twins_pi05.sh": "SIM_PRESET=${{SIM_PRESET:-{}}}",
}


def test_launch_scripts_default_to_the_default_preset():
    import re

    for script, pattern in PRESET_LITERALS.items():
        text = (ROOT / script).read_text()
        assert pattern.format(DEFAULT_PRESET) in text, script
    # no launch script names a preset default that this table does not pin
    for path in sorted((ROOT / "scripts").rglob("*.sh")):
        script = str(path.relative_to(ROOT))
        assigned = re.findall(r'^SIM_PRESET=(?:"(\w+)"|\$\{SIM_PRESET:-(\w+)\})', path.read_text(), flags=re.M)
        assert bool(assigned) == (script in PRESET_LITERALS), script


#: Launch scripts that name the evaluation seed when the caller gives none (D7: one seed); pinned to
#: ``realm.config.shared.DEFAULT_SEED`` the same way.
SEED_LITERALS = {
    "scripts/clara/lib/common.sh": "SEED={}",
    "scripts/cluster_evals/run_evals_for_ckpt.sh": "SEED={}",
    "scripts/cluster_evals/run_single_eval.sh": "SEED={}",
    "scripts/karolina/run_eval_for_ckpt.sh": "SEED={}",
    "scripts/karolina/run_eval_single.sh": "SEED={}",
    "scripts/clara/interactive/sbatch_eval_pi05.sh": "SEED=${{SEED:-{}}}",
    "scripts/clara/interactive/sbatch_eval_twins_pi05.sh": "SEED=${{SEED:-{}}}",
}


def test_launch_scripts_default_to_the_default_seed():
    import re

    for script, pattern in SEED_LITERALS.items():
        assert pattern.format(DEFAULT_SEED) in (ROOT / script).read_text(), script
    for path in sorted((ROOT / "scripts").rglob("*.sh")):
        script = str(path.relative_to(ROOT))
        assigned = re.findall(r"^\s*SEED=(?:(\d+)|\$\{SEED:-(\d+)\})\s*$", path.read_text(), flags=re.M)
        assert bool(assigned) == (script in SEED_LITERALS), script


def test_docker_launcher_persists_the_collider_cache(tmp_path):
    """run_docker.sh with a stub ``docker``: REALM's collider cache (``~/.cache/realm``) is a host directory under
    ``$REALM_DATA_PATH/isaac-sim``, so a second container run reads the decompositions the first one wrote."""
    binary = tmp_path / "bin"
    binary.mkdir()
    docker = binary / "docker"
    docker.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$CALL_TRACE"\n')
    docker.chmod(0o755)
    data, trace = tmp_path / "data", tmp_path / "docker_argv"
    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ["PATH"], REALM_DATA_PATH=str(data),
               REALM_LOG_DIR=str(tmp_path / "logs"), ACCEPT_EULA="Y", CALL_TRACE=str(trace))
    for name in ("REALM_ASSET_ROOT", "CONTAINER_HOME", "REALM_COLLIDER_CACHE"):
        env.pop(name, None)

    def mounts(**extra):
        subprocess.run(["bash", "scripts/run_docker.sh", "python", "-c", "pass"], cwd=ROOT, env=dict(env, **extra),
                       capture_output=True, text=True, check=True)
        argv = trace.read_bytes().decode().split("\0")[:-1]
        assert argv[0] == "run" and argv[-3:] == ["python", "-c", "pass"]
        return [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]

    cache = data / "isaac-sim/cache/realm"
    assert f"{cache}:/root/.cache/realm:rw" in mounts()
    assert cache.is_dir()                                   # created on the host, so Docker does not make it root-owned
    # the cache follows the container home; nothing sets REALM_COLLIDER_CACHE inside, so the default path is used
    assert f"{cache}:/home/realm/.cache/realm:rw" in mounts(CONTAINER_HOME="/home/realm")
    assert "REALM_COLLIDER_CACHE" not in (ROOT / ".docker/realm.Dockerfile").read_text()


def environment(tmp_path):
    return dict(os.environ, REALM_SHARED_V2=str(tmp_path), REALM_LOG_DIR_V2=str(tmp_path / "logs"))


def test_clara_submission_expands_metadata_and_skips_declared_gates(tmp_path):
    binary = tmp_path / "bin"
    binary.mkdir()
    sbatch = binary / "sbatch"
    sbatch.write_text('#!/usr/bin/env python3\nimport json, os, sys\nwith open(os.environ["SUBMISSIONS"], "a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n')
    sbatch.chmod(0o755)
    env = dict(environment(tmp_path), PATH=str(binary) + os.pathsep + os.environ["PATH"],
               SUBMISSIONS=str(tmp_path / "submitted.jsonl"))
    subprocess.run(["bash", "scripts/clara/run_eval_for_ckpt.sh", "--debug", "--task_ids", "7,8",
                    "--perturbation_ids", "0,11,12,14,15", "--experiment_name", "check",
                    "--perf", "profile,parallel_inference", "--background", "hdri:empty_workshop"],
                   cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    metadata = json.loads((tmp_path / "logs/check/metadata.json").read_text())
    assert metadata["task_ids"] == [7, 8] and metadata["perturbation_ids"] == [0, 11, 12, 14, 15]
    submitted = [json.loads(line) for line in (tmp_path / "submitted.jsonl").read_text().splitlines()]
    assert len(submitted) == 4   # 10 cells, 6 declared gates (push_switch SB-VRB among them, A-R1 a)
    for argv in submitted:
        assert argv[argv.index("--perf")+1] == "profile,parallel_inference"
        assert argv[argv.index("--background")+1] == "hdri:empty_workshop"


@pytest.mark.parametrize("gate", [0, 19])
def test_cell_output_is_isolated_and_artifact_failure_propagates(tmp_path, gate):
    trace = tmp_path / "calls"
    code = '''
source scripts/clara/lib/common.sh
apptainer_exec() {
  printf '%s\\0' "$@" >> "$CALL_TRACE"
  if [ "$2" = -m ]; then return "$GATE_CODE"; fi
}
RUN_ID=trial
EXPERIMENT_NAME=experiment
MODEL_NAME=debug
MODEL_TYPE=debug
port=8000
TASK_CFG_PATH="a directory/task.yaml"
PERF_ARGS=(--perf profile)
run_eval_cell 2 3
'''
    result = subprocess.run(["bash", "-c", code], cwd=ROOT,
                            env=dict(environment(tmp_path), CALL_TRACE=str(trace), GATE_CODE=str(gate)),
                            capture_output=True, text=True)
    assert result.returncode == gate, result.stderr
    args = trace.read_bytes().decode().split("\0")
    assert "a directory/task.yaml" in args and "trial/t2_p3" in args
    assert "/logs/experiment/debug/trial/t2_p3" in args and "check-run" in args


def test_verification_preview_is_host_safe_and_lists_prerequisites(tmp_path):
    out = tmp_path / "verification"
    env = dict(environment(tmp_path), REALM_VERIFY_OUT=str(out))
    env.pop("ALLOC", None)
    for mode in ("host", "cpu", "gpu"):
        result = subprocess.run(["bash", "scripts/clara/verify_benchmark.sh", mode, "--list"],
                                cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        assert not out.exists()
        if mode == "host":
            assert "--only local" in result.stdout and "realm audit" in result.stdout
            assert "run_apptainer" not in result.stdout
        if mode == "gpu":
            assert result.stdout.count("--report --strict") == 2
            assert result.stdout.index("--level preflight --report") < result.stdout.index("--level controls --strict")
            assert "RUNNING_ALLOC" in result.stdout


def test_gpu_verification_stops_before_launch_when_cpu_evidence_is_rejected(tmp_path):
    binary = tmp_path / "bin"
    binary.mkdir()
    uv = binary / "uv"
    uv.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALL_TRACE"\nexit 23\n')
    uv.chmod(0o755)
    trace = tmp_path / "calls"
    env = dict(environment(tmp_path), PATH=str(binary) + os.pathsep + os.environ["PATH"],
               REALM_VERIFY_OUT=str(tmp_path / "verification"), CALL_TRACE=str(trace), ALLOC="123")
    result = subprocess.run(["bash", "scripts/clara/verify_benchmark.sh", "gpu"],
                            cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 23
    calls = trace.read_text().splitlines()
    assert len(calls) == 1 and "--report --strict" in calls[0]
    assert "--jobid" not in calls[0]


def test_twin_pi05_launcher_runs_every_built_twin_on_a_per_job_port(tmp_path):
    script = "scripts/clara/interactive/sbatch_eval_twins_pi05.sh"
    env = dict(environment(tmp_path), DRY_RUN="1", SLURM_JOB_ID="275770")
    out = subprocess.run(["bash", script], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    commands = [line.split()[3:] for line in out.splitlines() if line.startswith("[dry-run] timeout")]
    built = sorted(p.name for p in (ROOT / "realm/config/tasks/REALM_DROID10_TWIN").iterdir() if p.is_dir())
    assert sorted(argv[argv.index("--run_id") + 1] for argv in commands) == built
    assert len(built) == 10 and {"open_drawer", "close_drawer"} <= set(built)   # all ten twins since 2026-11-11
    for argv in commands:
        assert argv[argv.index("--port") + 1] == "8770"                  # 8000 + job id % 1000
        assert argv[argv.index("--sim_preset") + 1] == DEFAULT_PRESET and argv[argv.index("--perf") + 1] == "profile"
        assert argv[argv.index("--horizon") + 1] == "8" and argv[argv.index("--num_envs") + 1] == "16"
        task = argv[argv.index("--run_id") + 1]
        assert argv[argv.index("--task_cfg_path") + 1] == f"REALM_DROID10_TWIN/{task}/default.yaml"
    env["TASKS"] = "put_apple_on_plate"                                    # a desk task, never a twin
    refused = subprocess.run(["bash", script], cwd=ROOT, env=env, capture_output=True, text=True)
    assert refused.returncode != 0 and "no twin task" in refused.stderr
