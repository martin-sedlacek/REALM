"""The G1 rigs' host contracts (realm/robots/g1.py, unitree_g1.py), moved out of tests/test_host_contracts.py: shared
robots' modules, so the DROID release cut leaves this file behind."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from realm.config.knobs import BimanualKnobs
from realm.robots.g1 import G1Robot


def test_g1_arm_dynamics_opt_in_puts_the_g1d_fit_on_the_chosen_joints_and_nominal_stays_unidentified(monkeypatch):
    from realm.robots import g1_spec as spec

    nominal = spec.fitted_dynamics("g1s")
    assert nominal["arm_armature"] == spec.ARM_ARMATURE and "arm_viscous" not in nominal
    assert spec.fitted_dynamics("g1d", "nominal")["arm_viscous"] == spec.G1D_SYSID["viscous"]  # G1D: always fitted
    shared, every = spec.fitted_dynamics("g1s", "g1d_sysid"), spec.fitted_dynamics("g1s", "g1d_sysid_all")
    for i in range(spec.ARM_DOF):
        fitted = i in spec.G1S_SYSID_JOINTS
        assert shared["arm_friction"][i] == (spec.G1D_SYSID["friction"][i] if fitted else 0.0)
        assert shared["arm_viscous"][i] == (spec.G1D_SYSID["viscous"][i] if fitted else 0.0)
        assert shared["arm_armature"][i] == (spec.G1D_SYSID["armature"][i] if fitted else spec.ARM_ARMATURE[i])
    assert every["arm_viscous"] == spec.G1D_SYSID["viscous"] and "payload" not in every
    assert shared["arm_kp"] == nominal["arm_kp"] and shared["arm_kd"] == nominal["arm_kd"]
    with pytest.raises(ValueError):
        spec.fitted_dynamics("g1s", "fitted")
    monkeypatch.setenv("BIMAN_ARM_DYNAMICS", "g1d_sysid")
    robot = G1Robot()
    assert robot.provenance["dynamics"]["arm_viscous"] == list(spec.fitted_dynamics(robot.model, "g1d_sysid")["arm_viscous"])


def test_knobs_parse_typed_overrides_and_do_not_leak_between_robots(monkeypatch):
    knobs = BimanualKnobs.from_env({"BIMAN_PAD_COMBINE": "2.5", "BIMAN_FINGER_MIMIC": "0",
                                    "BIMAN_HEAD_K": "600,600,320,240", "BIMAN_BLOCK_SIZE": "0.04"})
    assert knobs.pad_combine == 2.5 and not knobs.finger_mimic
    assert knobs.head_k == (600, 600, 320, 240) and knobs.block_size == 0.04
    assert BimanualKnobs(**knobs.as_dict()) == knobs
    with pytest.raises(FrozenInstanceError):
        knobs.pad_combine = 9
    monkeypatch.setenv("BIMAN_FINGER_OVERDRIVE", "0.003")
    first = G1Robot()
    monkeypatch.setenv("BIMAN_FINGER_OVERDRIVE", "0.008")
    second = G1Robot()
    assert first.finger_overdrive == 0.003 and second.finger_overdrive == 0.008


def test_official_g1_dex1_opens_toward_the_lower_limit():
    from realm.robots.unitree_g1 import UnitreeG1Robot

    robot = UnitreeG1Robot()
    for side in robot.sides:
        for o, c in zip(robot.finger_open_positions[side], robot.finger_closed_positions[side]):
            assert o < 0 < c  # +q closes the fingers on g1_29dof_with_dex1_base_fix1.usd
