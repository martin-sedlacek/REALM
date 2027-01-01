"""Host-safe unit tests for 6-DoF UR5e sys-id helpers (`tooling.robots.arm_replay.ur5_sysid`)."""

from __future__ import annotations

import json

import numpy as np

from realm.robots.definition import load_robot_settings
from tooling.robots.arm_replay import ur5_sysid as U


def test_encode_decode_roundtrip():
    for stage in ("arm12", "pd24"):
        u = U.encode(U.BASELINE, stage)
        assert u.shape == (6 * len(U.STAGES[stage]),)
        assert np.all((u >= 0.0) & (u <= 1.0))
        back = U.decode(u, stage)
        for key in U.STAGES[stage]:
            assert np.allclose(back[key], U.BASELINE[key], atol=1e-4)


def test_free_end_loss_and_best_lag():
    t = np.linspace(0.0, 2.0, 60)[:, None]
    real = np.sin(t + np.arange(6))
    # Sim matches real shifted by 2 steps.
    sim = real[2:]
    grip = np.zeros(60)
    grip[40:] = 1.0
    assert U.free_end(grip) == 40
    res = U.episode_loss(sim, real, grip, offset=2)
    assert res["loss"] < 1e-6
    assert res["steps"] == 40
    lag, err = U.best_lag(sim, real)
    assert lag == 2 and err < 1e-6


def test_write_settings_yaml_loads_with_robot_settings(tmp_path):
    best_path = tmp_path / "best.json"
    best_path.write_text(json.dumps({
        "stage": "arm12",
        "loss": 0.42,
        "params": {
            "armature": [0.1, 0.2, 0.3, 0.2, 0.15, 0.1],
            "viscous_friction": [1.0, 2.0, 1.5, 1.0, 0.8, 0.5],
        },
    }))
    out_dir = tmp_path / "robots"
    out_dir.mkdir()
    dest = U.write_settings_yaml(best_path, "UR5_fitted", out_dir=out_dir)
    settings = load_robot_settings("UR5_fitted", config_root=tmp_path)
    assert settings.name == "UR5_fitted"
    assert settings.definition == "ur5"
    assert settings.actuator_overrides["ur5_shoulder"]["armature"]["shoulder_pan_joint"] == 0.1
    assert settings.actuator_overrides["ur5_wrist"]["viscous_friction"]["wrist_3_joint"] == 0.5
    assert dest.is_file()
