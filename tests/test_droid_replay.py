"""Host logic of the DROID real-episode replay and the arm sys-id (tooling/robots/arm_replay/): dummy episodes, no
dataset, no sim. The GPU halves (``BatchReplay``, ``ArmParams``, ``sysid serve``) are not reached."""
from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from realm.robots.definition import load_robot_settings
from realm.robots.droid_control import panda_chain
from tooling.robots.arm_replay import droid_replay as R
from tooling.robots.arm_replay import sysid as S

T = 12


def dummy_episode(root, episode=5, seed=0):
    "A LeRobot DROID 1.0.1 parquet with the columns ``read_parquet`` reads, under ``root``'s layout."
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(seed)
    q = rng.uniform(-1, 1, (T, 7))
    columns = {
        "action.joint_position": list(q + 0.01),
        "action.gripper_position": list(np.r_[np.zeros(T // 2), np.ones(T - T // 2)]),
        "observation.state.joint_position": list(q),
        "observation.state.gripper_position": list(np.linspace(0, 1, T)),
        "observation.state.cartesian_position": list(rng.normal(size=(T, 6))),
        "language_instruction": ["put the block in the bowl"] * T,
    }
    path = R.episode_file(root, episode)
    path.parent.mkdir(parents=True)
    pd.DataFrame(columns).to_parquet(path)
    return q


def test_the_episode_list_is_frozen_data():
    assert R.episode_list() == [0, 1, 3, 7, *range(50, 1000, 50)]
    assert R.episode_file("/d", 1234).as_posix() == "/d/data/chunk-001/episode_001234.parquet"


def test_export_then_load_and_commands(tmp_path):
    q = dummy_episode(tmp_path / "droid")
    assert R.main(["export", "--root", str(tmp_path / "droid"), "--episodes", "5", "--out", str(tmp_path / "ep")]) == 0
    data = R.load_episode(tmp_path / "ep", 5)
    assert data["cmd"].shape == (T, 8) and data["meas"].shape == (T, 8) and str(data["task"]).startswith("put")
    assert data["cart_meas"].shape == (T, 6) and int(data["episode"]) == 5
    np.testing.assert_array_equal(data["meas"][:, :7], q)
    joint = R.commands(data)
    np.testing.assert_allclose(joint[:, :7], q + 0.01)
    # closure-valued gripper: 0 -> open (+1), 1 -> closed (-1)
    assert list(joint[:, 7]) == [1.0] * (T // 2) + [-1.0] * (T - T // 2)
    short = R.load_episode(tmp_path / "ep", 5, max_steps=4)
    assert short["cmd"].shape == (4, 8) and short["meas"].shape == (4, 8) and int(short["episode"]) == 5
    assert R.free_end(data["cmd"]) == T // 2 and R.free_end(np.zeros((7, 8))) == 7
    assert R.run_stem(5, "physx") == "droid_ep000005_physx_joint"
    assert R.run_stem(5, "newton", 3) == "droid_ep000005_newton_joint_p003"


def test_tracking_error_lag_and_compare(tmp_path):
    rng = np.random.default_rng(1)
    real = np.cumsum(rng.normal(size=(40, 8)), 0)
    assert R.REAL_OFFSET == 2               # sim after step t <-> real row t + 2 (the log's index convention)
    lagged = real[3:]                       # sim after step t equals real at t + 2 + 1: a 1-step real-arm delay
    assert R.best_lag(lagged, real) == 1
    assert np.allclose(R.tracking_error(lagged, real, 1), 0) and R.tracking_error(lagged, real).mean() > 0.1
    assert np.allclose(R.tracking_error(real, real, offset=0), 0)        # offset 0: the same-index comparison
    assert R.best_lag(lagged, real, offset=0) == 3
    a, b = R.aligned(real[2:], real)
    assert len(a) == len(b) == 38 and np.array_equal(a, b) and a.shape[1] == 7
    for name, offset in (("current", 0.0), ("tuned", 0.001)):
        (tmp_path / name).mkdir()
        np.savez(tmp_path / name / "droid_ep000005_physx_joint.npz", sim=real[2:] + offset, real=real)
    result = R.compare([tmp_path / "current", tmp_path / "tuned"])
    first, second = (result[str(tmp_path / n)]["droid_ep000005_physx_joint"] for n in ("current", "tuned"))
    assert np.allclose(first["error"], 0) and first["lag"] == 0 and np.allclose(first["error_lag"], 0)
    assert np.allclose(second["error"], 0.001)
    assert R.main(["compare", str(tmp_path / "current"), str(tmp_path / "tuned")]) == 0


def test_hand_is_the_flange_on_the_reference_chain():
    chain = panda_chain()
    q = np.random.default_rng(2).uniform(-1, 1, (5, 7))
    rotation, origin = R.forward(q, chain)
    assert rotation.shape == (5, 7, 3, 3) and origin.shape == (5, 7, 3)
    np.testing.assert_allclose(rotation @ np.swapaxes(rotation, -1, -2), np.broadcast_to(np.eye(3), rotation.shape),
                               atol=1e-12)
    np.testing.assert_allclose(R.hand(q, chain), origin[:, -1] + rotation[:, -1] @ R.FLANGE)
    # joint7 spins about its own axis: the hand origin sits on that axis, so it does not move.
    turned = q.copy()
    turned[:, 6] += 0.7
    np.testing.assert_allclose(R.hand(turned, chain), R.hand(q, chain), atol=1e-12)


def test_bare_replay_plan_keeps_support_and_main_and_each_reset():
    from tooling.common import twin_config

    resets = [[0.1, -0.4, 0.0, -2.2, 0.0, 1.8, 0.7], [0.0, -0.2, 0.0, -2.0, 0.0, 2.0, 0.5]]
    plan = R.replay_plan(twin_config(R.DEFAULT_TASK), resets, 1234)
    assert len(plan.env_specs) == 2
    for spec, reset in zip(plan.env_specs, resets):
        assert {o.role for o in spec.objects} == set(R.BARE_ROLES)
        assert [o.role for o in spec.objects].count("main") == 1
        assert spec.robot.reset_joint_pos == reset and spec.extras.get("background")
    first, second = plan.env_specs
    assert [o.name for o in first.objects] == [o.name for o in second.objects]


# ---- sysid.py --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stage", sorted(S.STAGES))
def test_encode_decode_round_trip_inside_the_bounds(stage):
    u = np.random.default_rng(3).uniform(0, 1, 7 * len(S.STAGES[stage]))
    row = S.decode(u, stage)
    assert list(row) == list(S.STAGES[stage]) and all(len(v) == 7 for v in row.values())
    np.testing.assert_allclose(S.encode(row, stage), u, atol=1e-5)
    for key, values in row.items():
        lo, hi, _ = S.PARAMS[key]
        assert np.all(np.asarray(values) >= lo - 1e-9) and np.all(np.asarray(values) <= hi + 1e-9)
    assert np.array_equal(S.decode(np.full_like(u, 2.0), stage)["armature"], [1.0] * 7)    # clipped into the box
    np.testing.assert_allclose(S.decode(S.encode({}, stage), stage)["armature"], S.BASELINE["armature"], atol=1e-5)


def test_episode_loss_is_zero_on_a_perfect_replay_and_windowed():
    rng = np.random.default_rng(4)
    real = np.cumsum(rng.normal(scale=0.01, size=(60, 8)), 0)
    cmd = np.zeros((58, 8))
    cmd[30:, 7] = 1.0                                       # closes at step 30: the free span ends there
    assert S.window_end(cmd) == 30 and S.window_end(cmd, window=10) == 10
    perfect = S.episode_loss(real[2:], real, cmd)
    assert perfect["loss"] == pytest.approx(0.0, abs=1e-12) and perfect["steps"] == 30
    off = real[2:].copy()
    off[:, 3] += np.radians(1.0)                            # 1 degree on joint4 everywhere: no velocity error
    got = S.episode_loss(off, real, cmd)
    assert got["joint"][3] == pytest.approx(1.0) and got["vel"] == pytest.approx([0.0] * 7, abs=1e-9)
    assert got["loss"] == pytest.approx(1.0 / 7 + got["tcp_cm"]) and got["tcp_cm"] > 0


def test_split_is_stratified_by_speed_and_deterministic():
    rng = np.random.default_rng(5)
    episodes = {ep: dict(meas=np.cumsum(rng.normal(scale=0.001 * (1 + k), size=(20, 8)), 0))
                for k, ep in enumerate(R.episode_list())}
    out = S.split(episodes)
    assert len(out["held_out"]) == S.HELD_OUT and len(out["train"]) == len(episodes) - S.HELD_OUT
    assert set(out["train"]) | set(out["held_out"]) == set(episodes)
    assert out == S.split(dict(reversed(list(episodes.items()))))
    order = sorted(episodes, key=lambda ep: out["speed"][str(ep)])
    ranks = sorted(order.index(ep) for ep in out["held_out"])
    assert ranks[0] < len(order) // 4 and ranks[-1] > 3 * len(order) // 4    # spread over the speed range


def test_stability_cases_step_one_joint_each():
    reset = np.linspace(-1, 1, 7)
    cases = S.stability_cases(reset)
    assert [n for n, _ in cases][:2] == ["hold", "step_j1_0.005"] and len(cases) == 1 + 7 * len(S.STEP_SIZES)
    hold = cases[0][1]
    assert hold.shape == (S.HOLD_STEPS, 8) and np.all(hold[:, :7] == reset) and np.all(hold[:, 7] == 0)
    for name, cmd in cases[1:]:
        moved = np.nonzero(np.any(cmd[:, :7] != hold[:, :7], 0))[0]
        assert len(moved) == 1 and name.startswith(f"step_j{moved[0] + 1}_")


def test_score_dir_reads_replay_npz(tmp_path):
    rng = np.random.default_rng(6)
    real = np.cumsum(rng.normal(scale=0.01, size=(30, 8)), 0)
    cmd = np.zeros((28, 8))
    for ep, row in ((5, 0), (7, 1)):
        np.savez(tmp_path / f"{R.run_stem(ep, 'physx', row)}.npz", sim=real[2:], real=real, cmd=cmd,
                 meta=np.asarray(json.dumps(dict(episode=ep, row=row))))
    scores = S.score_dir(tmp_path)
    assert set(scores) == {5, 7} and set(scores[7]) == {1}
    assert scores[5][0]["loss"] == pytest.approx(0.0, abs=1e-12) and scores[5][0]["lag"] == 0
    assert S.score_dir(tmp_path, episodes=[7]).keys() == {7}
    (line,) = S.table(scores, "run", row=0)
    assert line.startswith("| run | ") and line.count("|") == S.TABLE_HEAD[0].count("|")


def test_settings_yaml_reproduces_the_shipped_sysid28_settings(tmp_path):
    shipped = load_robot_settings("DROID_sysid28")
    row = {key: [shipped.actuator_overrides[group][key][f"panda_joint{i + 1}"]
                 for group, idx in S.JOINT_GROUPS.items() for i in idx]
           for key in ("armature", "viscous_friction", "friction")}
    row["link_mass_scale"] = [shipped.link_mass_scale[f"panda_link{i}"] for i in range(1, 8)]
    (tmp_path / "robots").mkdir()
    (tmp_path / "robots" / "fitted.yaml").write_text(S.settings_yaml(row, "a note\nover two lines", name="fitted"))
    made = load_robot_settings("fitted", config_root=str(tmp_path))
    assert made.name == "fitted" and made.definition == shipped.definition and made.control == shipped.control
    assert made.actuator_overrides == shipped.actuator_overrides
    assert made.link_mass_scale == shipped.link_mass_scale
    assert (made.wrist_camera, made.ee_height_offset) == (shipped.wrist_camera, shipped.ee_height_offset)
    text = S.settings_yaml({"armature": S.BASELINE["armature"]}, "")
    assert "link_mass_scale" not in yaml.safe_load(text) and "friction" not in text
