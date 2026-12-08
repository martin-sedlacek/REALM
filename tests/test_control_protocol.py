"""Host-check the GPU motion probes with exact synthetic joint/Cartesian responses."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.run.wave import StepResult
from tests.test_env_smoke import check_motion, ee_motion


def test_clara_control_gate_covers_all_droid_assets_modes_and_backends():
    from itertools import product

    from tests.run_suite import LEVELS, SUITE

    selected = [SUITE[name]["argv"] for name in LEVELS["controls"] if name.startswith("test_droid_control_")]
    actual = {tuple(args[args.index(flag)+1] for flag in ("--robot", "--control", "--sim_preset")) for args in selected}
    assert actual == set(product(("DROID",), ("joint", "ee_absolute", "ee_delta"),
                                 ("smoke", "physx")))
    assert all(all(flag in args for flag in ("--motion", "--depth", "--segmentation")) for args in selected)


class Environment:
    num_envs = 2

    def __init__(self, mode, behavior="correct"):
        self.mode, self.behavior = mode, behavior
        self._ee = SimpleNamespace(ee_pose_in_root=lambda: (self.p, self.rotation.as_quat()))
        self.drive = self    # Env.drive (DroidFranka): the probes read its EE pose and warm-up command
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.q = np.tile(np.arange(7)*.01, (2, 1))
        self.p = np.tile([.3, .1, .8], (2, 1))
        self.rotation = Rotation.from_euler("xyz", [[.2, -.1, .4]]*2)
        self.origin = self.q.copy() if self.mode == "joint" else self._warmup_ee_cmd()

    def warmup(self, renders):
        assert renders == 0
        return SimpleNamespace(joint_pos=self.q.copy())

    def _warmup_ee_cmd(self):
        return np.c_[self.p, self.rotation.as_euler("xyz")] if self.mode == "ee_absolute" else np.zeros((2, 6))

    def step(self, command):
        target = command[:, :-1]
        if self.behavior == "blocked":
            return StepResult(SimpleNamespace(joint_pos=self.q.copy()), None, None)
        if self.behavior == "reversed":
            target = 2*self.origin - target
        if self.mode == "joint":
            self.q = target.copy()
        elif self.mode == "ee_absolute":
            self.p = target[:, :3].copy()
            self.rotation = Rotation.from_euler("xyz", target[:, 3:])
        else:
            self.p += target[:, :3]
            self.rotation = Rotation.from_rotvec(target[:, 3:])*self.rotation
        return StepResult(SimpleNamespace(joint_pos=self.q.copy()), None, None)


@pytest.mark.parametrize("mode,probes", [("joint", 14), ("ee_absolute", 12), ("ee_delta", 12)])
@pytest.mark.parametrize("behavior", ["correct", "blocked", "reversed"])
def test_gpu_motion_protocol_checks_both_signs_of_every_axis(mode, probes, behavior, capsys):
    env = Environment(mode, behavior)
    problems = []
    check_motion(env, mode, problems)
    assert env.resets == probes
    assert len(problems) == (0 if behavior == "correct" else probes)
    assert capsys.readouterr().out.count("DROID_RESPONSE ") == probes


def test_absolute_angular_motion_wraps_at_pi_and_delta_uses_root_axes():
    p = np.zeros((1, 3))
    start = Rotation.from_euler("xyz", [[0., 0., np.pi-.01]])
    finish = Rotation.from_euler("xyz", [[0., 0., -np.pi+.02]])
    np.testing.assert_allclose(ee_motion((p, start.as_quat()), (p, finish.as_quat()), "ee_absolute"),
                               [[0, 0, 0, 0, 0, .03]], atol=1e-12)
    start = Rotation.from_euler("xyz", [[.4, -.3, 1.2]])
    turn = Rotation.from_rotvec([[.03, 0, 0]])
    np.testing.assert_allclose(ee_motion((p, start.as_quat()), (p, (turn*start).as_quat()), "ee_delta"),
                               [[0, 0, 0, .03, 0, 0]], atol=1e-12)
