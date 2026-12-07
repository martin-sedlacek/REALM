"""realm.sim.newton_math: NumPy references of the Newton patches' kernels and their host-side decisions.

Host (``make check``): each reference / decision on hand-made inputs. With CPU Warp (+ Newton, + mujoco_warp for the
velocity limit), the Warp ports are launched on the same inputs and compared:
``uv run --with warp-lang --with newton==1.6.1 python -m pytest -q tests/test_newton_math.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

from realm.sim import newton_math as nm


def test_transforms_round_trip():
    q = np.r_[np.array([1.0, 2.0, 3.0]) / np.sqrt(14) * np.sin(0.35), np.cos(0.35)]
    pose = np.r_[[0.1, -0.2, 0.3], q]
    p = np.array([0.4, 0.5, -0.6])
    np.testing.assert_allclose(nm.transform_point_inverse(pose, nm.transform_point(pose, p)), p, atol=1e-12)
    np.testing.assert_allclose(nm.quat_rotate([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)], [1, 0, 0]), [0, 1, 0],
                               atol=1e-12)


# ------------------------------------------------------------------------------------------------
# velocity limit: targets (the _targets kernel) and coverage
# ------------------------------------------------------------------------------------------------
#: one world: 0 an independent hinge over its cap, 1 a slide under its cap, 2 a hinge leading 3 (y = -1.2 x + 0.3 x^2)
CASE = dict(jnt_type=[3, 2, 3, 3], jnt_qposadr=[0, 1, 2, 3], jnt_dofadr=[0, 1, 2, 3],
            qpos0=np.zeros(4), invweight0=np.array([2.0, 3.0, 4.0, 5.0]), dof_to_newton=[0, 1, 2, 3],
            limit=np.array([1.0, 0.5, 1.0, 0.8]), qpos=np.array([0.1, 0.0, 0.2, -0.2]),
            qvel=np.array([2.0, 0.3, 0.9, -1.0]))
COEFFS = (0.0, -1.2, 0.3, 0.0, 0.0)


def _targets(mode, rows=((3, 2, COEFFS),)):
    return nm.velocity_targets(eq_rows=list(rows), mode=mode, **CASE)


def test_velocity_targets_leader_mode():
    target, marked, impulse, clamped = _targets(0)
    gear = -1.2 + 0.2 * 2 * 0.3
    scale = 0.8 / abs(gear * 0.9)                           # the follower's cap binds the leader
    assert marked.tolist() == [1, 0, 1, 0] and clamped == [0, 2]
    np.testing.assert_allclose(target[[0, 2]], [1.0, scale * 0.9])
    np.testing.assert_allclose(impulse[[0, 2]], [(1.0 - 2.0) / 2.0, (scale * 0.9 - 0.9) / 4.0])


def test_velocity_targets_exempt_and_group_modes():
    target, marked, _, clamped = _targets(1)
    assert marked.tolist() == [1, 0, 0, 0] and clamped == [0]
    target, marked, impulse, _ = _targets(2)
    assert marked.tolist() == [1, 0, 1, 1]
    gear = -1.2 + 0.2 * 2 * 0.3
    np.testing.assert_allclose(target[3], gear * target[2])
    np.testing.assert_allclose(impulse[3], (gear * target[2] + 1.0) / 5.0)


def test_velocity_targets_without_the_equality():
    _, marked, _, clamped = _targets(0, rows=())
    assert marked.tolist() == [1, 0, 0, 1] and clamped == [0, 3]   # the follower is capped on its own


def test_velocity_kernel_is_the_reference():
    wp = pytest.importorskip("warp")
    try:
        from mujoco_warp._src.types import EqType

        from realm.sim import newton_velocity_limit as vl
    except ImportError:
        pytest.skip("mujoco_warp not importable")
    vec11 = wp.types.vector(length=11, dtype=wp.float32)
    for mode in (0, 1, 2):
        f = lambda a, t=wp.float32: wp.array(np.asarray(a), dtype=t, device="cpu")  # noqa: E731
        two = lambda a, t=wp.float32: wp.array(np.asarray(a)[None], dtype=t, device="cpu")  # noqa: E731
        target, marked, impulse = (wp.zeros((1, 4), dtype=t, device="cpu") for t in (wp.float32, wp.int32, wp.float32))
        clamps = wp.zeros(4, dtype=wp.int32, device="cpu")
        data = np.zeros((1, 1, 11), np.float32)
        data[0, 0, :5] = COEFFS
        wp.launch(vl._targets, dim=(1, 4), device="cpu", inputs=[
            f(CASE["jnt_type"], wp.int32), f(CASE["jnt_qposadr"], wp.int32), f(CASE["jnt_dofadr"], wp.int32),
            f([int(EqType.JOINT)], wp.int32), f([3], wp.int32), f([2], wp.int32),
            wp.array(data, dtype=vec11, device="cpu"), wp.array(np.ones((1, 1), bool), dtype=bool, device="cpu"),
            two(CASE["qpos0"]), two(CASE["invweight0"]), two(CASE["dof_to_newton"], wp.int32), f(CASE["limit"]),
            two(CASE["qpos"]), two(CASE["qvel"]), target, marked, impulse, wp.zeros(1, dtype=wp.int32, device="cpu"),
            clamps, mode])
        t, m, i, clamped = _targets(mode)
        np.testing.assert_allclose(target.numpy()[0], t, rtol=1e-6, atol=1e-7)
        assert marked.numpy()[0].tolist() == m.tolist()
        np.testing.assert_allclose(impulse.numpy()[0], i, rtol=1e-6, atol=1e-7)
        assert np.flatnonzero(clamps.numpy()).tolist() == clamped


def test_coverage_rules():
    address = [0, 1, 2, 3, 4]
    rows = [(3, 2), (4, -1)]                                 # 3 follows 2; 4 is tied to a constant
    assert nm.velocity_limit_covered(True, [0], rows, address, exempt=False)
    assert not nm.velocity_limit_covered(False, [0], rows, address, exempt=False)
    assert nm.velocity_limit_covered(True, [2], rows, address, exempt=False)       # leader
    assert nm.velocity_limit_covered(True, [3], rows, address, exempt=False)       # follower
    assert not nm.velocity_limit_covered(True, [2], rows, address, exempt=True)    # mimic member, exempt
    assert not nm.velocity_limit_covered(True, [4], rows, address, exempt=False)   # tied to a constant
    chained = [(3, 2), (2, 1)]                               # 2 follows 1 and leads 3
    assert not nm.velocity_limit_covered(True, [2], chained, address, exempt=False)
    assert not nm.velocity_limit_covered(True, [3], chained, address, exempt=False)
    assert nm.velocity_limit_covered(True, [1], chained, address, exempt=False)


# ------------------------------------------------------------------------------------------------
# monitor verdict
# ------------------------------------------------------------------------------------------------
def test_monitor_report():
    report = nm.monitor_report(
        ticks=12, labels=["/World/envs/env_0/Robot/base", "/World/envs/env_0/cup", "/World/envs/env_0/plate"],
        peaks=np.array([0.0, 2.0, 0.4]), invalid=np.array([1, 0, 0]),
        spawn_depth=np.array([-1e30, 0.003, 0.001]), spawn_partner=np.array([-2, 2, -1]),
        clamps=np.array([0, 5, 0]), joint_qd_start=np.array([0, 2]), joint_labels=["arm", "finger"],
        velocity_limits=np.array([1.0, 2.0, 3.0]))
    assert report["ticks"] == 12 and report["peak_level_mps"] == 2.0
    assert report["velocity_limit_clamps"] == [dict(joint="arm[1]", limit=2.0, ticks=5)]
    assert report["spawn_contacts"] == [
        dict(body="/World/envs/env_0/cup", partner="/World/envs/env_0/plate", depth_m=0.003),
        dict(body="/World/envs/env_0/plate", partner="world", depth_m=0.001)]
    assert [f["body"] for f in report["failures"]] == ["/World/envs/env_0/Robot/base", "/World/envs/env_0/cup"]
    assert len(report["bodies"]) == 3
    empty = nm.monitor_report(0, [], np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
                              np.zeros(1, int), ["root"], np.zeros(0))
    assert empty["peak_level_mps"] == 0.0 and empty["failures"] == []


# ------------------------------------------------------------------------------------------------
# face-axis depth and the depth cap are pinned in tests/test_newton_convex_depth.py / test_newton_depth_cap.py
# ------------------------------------------------------------------------------------------------
