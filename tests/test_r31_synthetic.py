"""R3.1 synthetic DROID episodes (tooling/robots/arm_replay/synthetic.py): construction and analysis, host only."""
from __future__ import annotations

import json

import numpy as np

from tooling.robots.arm_replay import droid_replay as R
from tooling.robots.arm_replay import synthetic as S


def test_flange_pose_is_the_droid_cartesian_convention():
    # identity at q = 0 of the reference chain: the flange straight above the base, pointing down
    pose = S.flange_pose(np.zeros(7))[0]
    assert abs(pose[0] - 0.088) < 1e-3 and abs(pose[1]) < 1e-9 and abs(pose[2] - 0.926) < 1e-3
    # Q0 is clear of a twin table (base about 6.6 cm above its top): flange 0.44 m out, 0.55 m up
    assert np.allclose(S.flange_pose(S.Q0)[0, :3], [0.439, 0.0, 0.547], atol=2e-3)


def test_every_episode_loads_through_the_replay_driver(tmp_path):
    paths = S.write(tmp_path)
    assert [int(p.stem[8:]) for p in paths] == list(S.EPISODES)
    for number, kind in S.EPISODES.items():
        data = R.load_episode(tmp_path, number)
        n = len(data["cmd"])
        assert data["cmd"].shape == (n, 8) and data["cart_cmd"].shape == (n, 6) and data["cart_vel"].shape == (n, 6)
        np.testing.assert_array_equal(data["meas"][0, :7], S.Q0)
        for control in R.CONTROLS:
            assert R.commands(data, control).shape[0] == n
        assert np.all(np.abs(data["cart_vel"]) <= 1.0)
        assert str(data["episode_kind"]) == kind


def test_paths_and_limits():
    q, grip, seg = S.joint_path("step")
    assert len(seg) == 14 and np.isclose(q[seg[0][1], 0] - S.Q0[0], S.STEP_RAD)
    q, _, seg = S.joint_path("joint_limits")
    limits = S.joint_limits()
    assert limits.shape == (7, 2) and np.isclose(limits[3, 1], -0.0698)
    held = [s for s in seg if s[0] == "j2_held"][0]
    assert np.isclose(q[held[1], 1], limits[1, 0] - S.LIMIT_PAST_RAD)   # joint 2: the lower (lean-back) side
    _, grip, seg = S.joint_path("gripper")
    assert grip.sum() == 90 and len(seg) == 4
    # the ee_delta velocities integrate back to the commanded path (unclipped episodes)
    ep = S.episode("chirp")
    assert float(ep["cart_vel_clipped"]) == 0.0
    steps = ep["cart_vel"] * R.EE_DELTA_LIMITS
    np.testing.assert_allclose(ep["cart_cmd"][0, :3] + np.cumsum(steps[:-1, :3], 0), ep["cart_cmd"][1:, :3], atol=1e-9)
    assert float(S.episode("unreachable_ee")["cart_vel_clipped"]) > 0     # the 1.2 m jump saturates


def _run(ep, sim_q, grip=None):
    "A replay npz for ``ep`` whose joints are ``sim_q``; the flange from the reference FK, root at the origin."
    from scipy.spatial.transform import Rotation

    cart = S.flange_pose(sim_q)
    grip = np.zeros(len(sim_q)) if grip is None else grip
    quat = Rotation.from_euler("xyz", cart[:, 3:]).as_quat()
    return dict(sim=np.c_[sim_q, grip], ee_env=np.c_[cart[:, :3], quat],
                root_pos_env=np.zeros(3), root_quat=np.array([0, 0, 0, 1.0]))


def test_analysis_on_ideal_and_broken_runs():
    ep = S.episode("step")
    ideal = S.analyze_run("step", ep, _run(ep, ep["cmd"][:, :7]), "joint")
    assert ideal["problems"] == [] and all(abs(m["reached"] - 1) < 1e-9 for m in ideal["steps"])
    dead = ep["cmd"][:, :7].copy()
    dead[:, 3] = S.Q0[3]                                               # joint 4 never moves
    assert any(p.startswith("j4_up") for p in S.analyze_run("step", ep, _run(ep, dead), "joint")["problems"])
    ee = S.analyze_run("step", ep, _run(ep, ep["cmd"][:, :7]), "ee_absolute")
    assert ee["problems"] == []
    ep = S.episode("joint_limits")
    over = ep["cmd"][:, :7].copy()                                     # follows the command 0.1 rad past every limit
    problems = S.analyze_run("joint_limits", ep, _run(ep, over), "joint")["problems"]
    assert len([p for p in problems if "past its limit" in p]) == 7
    clipped = np.clip(over, S.joint_limits()[:, 0], S.joint_limits()[:, 1])
    assert S.analyze_run("joint_limits", ep, _run(ep, clipped), "joint")["problems"] == []
    ep = S.episode("gripper")
    seg = json.loads(str(ep["segments"]))
    grip = np.zeros(len(ep["cmd"]))
    for _, a, b in seg[1:]:
        grip[a + 6:b] = 1.0
    (first, *_) = S.analyze_run("gripper", ep, _run(ep, ep["cmd"][:, :7], grip), "joint")["gripper"]
    assert first["close_steps"] == 7 and first["open_steps"] == 1
    ep = S.episode("gravity_hold")
    assert S.analyze_run("gravity_hold", ep, _run(ep, ep["cmd"][:, :7]), "joint")["drift_rad"] == 0.0


def test_unreachable_variants_hold_back_longer_or_pass_through_a_via_pose():
    long, via = S.episode("unreachable_ee_long"), S.episode("unreachable_ee_via")
    seg_long, seg_via = json.loads(str(long["segments"])), json.loads(str(via["segments"]))
    assert [s[0] for s in seg_long] == ["out", "back"] and seg_long[1][2] - seg_long[1][1] == 20 * S.FPS
    assert [s[0] for s in seg_via] == ["out", "via", "back"]
    np.testing.assert_allclose(via["cart_cmd"][seg_via[1][1], :3], (0.62, 0.0, 0.87))
    start = S.flange_pose(S.Q0)[0, :3]
    np.testing.assert_allclose(via["cart_cmd"][seg_via[2][1], :3], start, atol=1e-12)
    np.testing.assert_allclose(long["cart_cmd"][seg_long[0][1], 0], start[0] + S.UNREACHABLE_M, atol=1e-12)
    result = S.analyze_run("unreachable_ee_via", via, _run(via, via["cmd"][:, :7]), "ee_absolute")
    assert set(result["segment_end_error_m"]) == {"via", "back"} and result["returned_m"] < 1e-9
