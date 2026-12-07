"""The one motion-column builder (``realm.metrics.motion_fields``) and the one plan-line builder
(``realm.realm_logging.plan_line``) against what each driver computes today."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from realm.config.shared import CONTROL_DT
from realm.metrics import motion_fields, motion_metrics, smoothness_metrics, tracking_rmse
from realm.inference.utils import DROID_ARM_DOF
from realm.realm_logging import bimanual_plan_line, droid_plan_line, plan_line
from tests._registered import needs_shared, profiles


def joint_space_metrics(qpos):
    "realm.rollout.joint_space_metrics before motion_fields."
    m = motion_metrics(qpos[:, :DROID_ARM_DOF], CONTROL_DT)
    return {"joint_vel_var": m["vel_var"], "joint_acc_var": m["acc_var"],
            "joint_jerk": m["jerk"], "joint_path_length": m["path_length"]}


def cartesian_metrics(ee_positions):
    "realm.rollout.cartesian_metrics before motion_fields."
    m = motion_metrics(np.asarray(ee_positions), CONTROL_DT)
    return {"cart_jerk": m["jerk"], "cart_path_length": m["path_length"]}


def rollout_plan_line(plan, wave_index, run_id, task, perturbation, seed, version, simulation=None):
    "realm.eval.rollout_plan_line before droid_plan_line."
    return {
        "run_id": int(run_id),
        "task": task,
        "perturbation": perturbation,
        "seed": int(seed),
        "version": version,
        "plan_version": plan.version,
        "wave_index": int(wave_index),
        "num_envs": int(plan.num_envs),
        "simulation": simulation,
        # EnvSpec.transfer postdates this line and is omitted unset (realm.environments.spec.OMITTED_WHEN_NONE).
        "env_spec": {k: v for k, v in dataclasses.asdict(plan.env_specs[wave_index]).items() if k != "transfer"},
    }


def _shared_engine_fields(q, a, ee, dt):
    "realm.shared_eval._run_wave's motion columns."
    motion, cart = motion_metrics(q, dt), motion_metrics(ee, dt)
    return dict(joint_vel_var=motion["vel_var"], joint_acc_var=motion["acc_var"],
                joint_jerk=motion["jerk"], joint_path_length=motion["path_length"],
                cart_jerk=cart["jerk"], cart_path_length=cart["path_length"],
                **smoothness_metrics(q, dt, "joint"), **smoothness_metrics(ee, dt, "ee"),
                joint_rmse_mean=tracking_rmse(a, q))


def _droid_fields(qpos, actions, ee, ee_control):
    "realm.rollout.build_result_entry's motion columns before motion_fields."
    arm_q, arm_commands = qpos[:, :7], actions[:, :7]
    return dict(**joint_space_metrics(qpos), **cartesian_metrics(ee),
                **smoothness_metrics(arm_q, CONTROL_DT, "joint"), **smoothness_metrics(ee, CONTROL_DT, "ee"),
                joint_rmse_mean=None if ee_control else tracking_rmse(arm_commands, arm_q))


def _same(a, b):
    assert set(a) == set(b)
    for key in a:
        assert (a[key] is None and b[key] is None) or np.array_equal(a[key], b[key], equal_nan=True), key


@pytest.mark.parametrize("steps", [1, 4, 5, 80, 1100])
@pytest.mark.parametrize("seed", [0, 1])
def test_motion_fields_equal_both_drivers(steps, seed):
    rng = np.random.default_rng(seed)
    q, a = rng.normal(size=(steps, 14)).cumsum(axis=0), rng.normal(size=(steps, 14)).astype(np.float32)
    ee = rng.normal(size=(steps, 6)).cumsum(axis=0)
    _same(motion_fields(q, a, ee, 1 / 30), _shared_engine_fields(q, a, ee, 1 / 30))
    qpos, actions = rng.normal(size=(steps, 8)).cumsum(axis=0), rng.normal(size=(steps, 8))
    for ee_control in (False, True):
        _same(motion_fields(qpos[:, :7], actions[:, :7], ee[:, :3], CONTROL_DT, track=not ee_control),
              _droid_fields(qpos, actions, ee[:, :3], ee_control))


def test_motion_fields_keep_a_diverged_rollout_nan():
    q = np.ones((10, 3))
    q[6:] = np.nan
    fields = motion_fields(q, q, q, 0.1)
    assert np.isnan(fields["joint_sparc_mean"]) and np.isnan(fields["ee_sparc"])


def test_droid_plan_line_is_the_driver_s():
    from realm.environments.planner import build_plan

    plan = build_plan("REALM_DROID10_TWIN/stack_cubes/default.yaml", "V-AUG", 2, np.random.default_rng(3),
                      run_ids=[4, 5])
    for i, run_id in enumerate(plan.run_ids):
        expected = rollout_plan_line(plan, i, run_id, "stack_cubes", "V-AUG", 3, "2.5.9", {"device": "cpu"})
        line = droid_plan_line(plan, i, run_id, "stack_cubes", "V-AUG", 3, "2.5.9", {"device": "cpu"})
        assert json.dumps(line, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _bimanual_plan_line_before(plan, wave_index, seed, simulation, task=None):
    "realm.realm_logging.bimanual_plan_line before plan_line."
    from realm.config.knobs import BimanualKnobs
    from realm.realm_logging import git_revision, realm_version, registry_sha256, source_sha256

    episode = plan["episodes"][wave_index]
    one = dict(plan, episodes=[episode])
    one.setdefault("configuration", BimanualKnobs.from_env().as_dict())
    return {
        "run_id": int(episode["run_id"]), "task": task or plan["task"]["name"], "perturbation": plan["perturbation"],
        "seed": int(seed), "version": realm_version(), "plan_version": plan.get("schema_version"),
        "wave_index": int(wave_index), "num_envs": len(plan["episodes"]),
        "simulation": dict(simulation, git_commit=git_revision(), source_sha256=source_sha256(),
                           registry_sha256=registry_sha256()),
        "plan": one,
    }


@pytest.mark.parametrize("task", [None, "renamed"])
@needs_shared
def test_bimanual_plan_line_is_unchanged(task):
    from realm.environments.shared_planner import build_plan
    from realm.environments.task_specs import load_spec

    plan = build_plan(load_spec("G1/put_fruit_on_plate"), profiles()["G1D"](), np.random.default_rng(2), range(3),
                      "Default", "studio")
    for i in range(3):
        line = bimanual_plan_line(plan, i, 2, dict(physics="newton"), task)
        assert json.dumps(line, sort_keys=True) == \
            json.dumps(_bimanual_plan_line_before(plan, i, 2, dict(physics="newton"), task), sort_keys=True)


def test_plan_line_casts_the_counters():
    line = plan_line(np.int64(3), "t", "Default", np.int32(7), "v", np.int64(1), np.int64(2), plan_version=None)
    assert json.dumps(line, sort_keys=True) == ('{"num_envs": 2, "perturbation": "Default", "plan_version": null, '
                                               '"run_id": 3, "seed": 7, "task": "t", "version": "v", "wave_index": 1}')
