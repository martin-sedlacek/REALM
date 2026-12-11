"""Opt-in ``link_mass_scale`` (DROID_sysid28): absent means the default robot's settings, plan and scene identity are
exactly what they were, and the default arm keeps its actuator values. Host-safe: yaml / planner only, no simulator.

    uv run python -m pytest -q tests/test_robot_link_mass_scale.py

The default plans' RNG draws are pinned separately by tests/test_plan_golden.py (golden/plan_hashes.json).
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from realm.environments.planner import build_plan, planner_robot_settings
from realm.environments.spec import ScenePlan, env_spec_dict
from realm.robots.definition import load_robot_settings, resolve_robot
from realm.robots.robot_cfg import actuator_kwargs, physics_actuators

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "realm/config"
TWIN = "REALM_DROID10_TWIN/put_green_block_into_bowl/default.yaml"
#: planner_robot_settings keys before link_mass_scale existed.
PLANNER_KEYS_BEFORE = {"name", "definition", "base_height", "wrist_camera", "control", "actuator_overrides", "source",
                       "ee_height_offset"}
#: The DROID arm actuator kwargs (realm/robots/definitions/droid.yaml, the 1.5.0 arm14 fit) the default robot keeps.
DROID_ARM = {
    "panda_shoulder": dict(joint_names_expr=["panda_joint[1-4]"], stiffness=0.0, damping=0.0, joint_effort_limit=87.0,
                           joint_velocity_limit=2.175, armature={"panda_joint1": 0.124985, "panda_joint2": 0.427417,
                                                                 "panda_joint3": 0.079746, "panda_joint4": 0.143959},
                           friction=0.0, viscous_friction={"panda_joint1": 4.15549, "panda_joint2": 2.16979,
                                                           "panda_joint3": 3.53731, "panda_joint4": 4.9885}),
    "panda_forearm": dict(joint_names_expr=["panda_joint[5-7]"], stiffness=0.0, damping=0.0, joint_effort_limit=12.0,
                          joint_velocity_limit=2.61, armature={"panda_joint5": 0.060768, "panda_joint6": 0.045453,
                                                               "panda_joint7": 0.057956},
                          friction=0.0, viscous_friction={"panda_joint5": 3.87466, "panda_joint6": 1.38898,
                                                          "panda_joint7": 1.12539}),
}


def _plan(robot="DROID", config_root=None, n=2):
    return build_plan(TWIN, "Default", n, np.random.default_rng(1234), robot=robot,
                      **({"config_root": str(config_root)} if config_root else {}))


def _opt_in_root(tmp_path, scale):
    "A copy of realm/config whose robots/ also holds DROID_massy.yaml (DROID with ``link_mass_scale``)."
    root = tmp_path / "config"
    shutil.copytree(CONFIG_ROOT, root)
    text = (root / "robots/DROID.yaml").read_text().replace("name: DROID", "name: DROID_massy")
    (root / "robots/DROID_massy.yaml").write_text(text + f"link_mass_scale: {json.dumps(scale)}\n")
    return root


def test_default_settings_carry_no_mass_scale():
    for name in ("DROID", "DROID_ee_control", "DROID_ee_delta_control", "DROID_v15pre"):
        assert load_robot_settings(name).link_mass_scale == {}, name
        assert set(planner_robot_settings(name)) == PLANNER_KEYS_BEFORE, name


def test_default_arm_actuators_unchanged():
    settings, definition = resolve_robot("DROID")
    assert settings.actuator_overrides == {}
    for family in ("physx", "newton"):
        groups = physics_actuators(definition, family, settings.actuator_overrides)
        for group, expected in DROID_ARM.items():
            assert actuator_kwargs(groups[group]) == expected, (family, group)


def test_default_plan_carries_no_mass_scale():
    "The opt-in rides in ``EnvSpec.extras``, set only when the robot settings carry it: no key in a default plan."
    plan = _plan()
    for spec in plan.env_specs:
        assert "link_mass_scale" not in spec.extras
        assert "link_mass_scale" not in env_spec_dict(spec)["robot"]
        assert dataclasses.asdict(spec) == env_spec_dict(spec)


def test_opt_in_reaches_the_spec_and_signature(tmp_path):
    from realm.sim.layout import _env_signature

    scale = {"panda_link2": 1.2, "panda_link4": 0.9}
    root = _opt_in_root(tmp_path, scale)
    massy, base = _plan("DROID_massy", root), _plan("DROID", root)
    assert massy.env_specs[0].extras["link_mass_scale"] == scale
    again = ScenePlan.from_dict(json.loads(json.dumps(massy.to_dict())))
    assert again.env_specs[0].extras["link_mass_scale"] == scale
    stripped = dataclasses.replace(massy.env_specs[0], extras={k: v for k, v in massy.env_specs[0].extras.items()
                                                               if k != "link_mass_scale"})
    assert env_spec_dict(stripped) == env_spec_dict(base.env_specs[0])
    assert _env_signature(base.env_specs[0], False) == _env_signature(stripped, False)
    assert _env_signature(massy.env_specs[0], False) != _env_signature(base.env_specs[0], False)


@pytest.mark.parametrize("bad", [0.0, -1.0, 11.0])
def test_mass_scale_bounds(tmp_path, bad):
    root = _opt_in_root(tmp_path, {"panda_link1": bad})
    with pytest.raises(ValueError, match="link_mass_scale"):
        load_robot_settings("DROID_massy", str(root))

