"""Blank frames, both engines (``camera_rules.check_blank``).

A renderer that runs out of device memory returns all-zero frames for every env: that raises. One env whose views
stay blank (every view, or one view while its others render: the same rule) ends after BLANK_FRAMES_S (2.0 s) of
sim time and at least MIN_BLANK_CAPTURES (2) captures in a row, with its own verdict (``realm.wave.BLANK_FRAMES``),
and the wave goes on: one env's fault must not lose the wave."""

import numpy as np
import pytest

from realm.environments.ladder import BLANK_FRAMES_S
from realm.sim.camera_rules import MIN_BLANK_CAPTURES, BlankFrameError, blank_envs, check_blank, check_views

DT = 1 / 15                     # DROID's control step
ON_DEMAND = 16 * DT             # a capture every horizon (16 steps) under render on demand


def frames(n=4, h=72, w=128, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, h, w, 3), dtype=np.uint8)


def captures_until_ended(views, interval, streaks=None, start=0.0, limit=200, **kw):
    "Capture ``views`` every ``interval`` s from ``start``; (captures until some env ends, its mask) or (None, None)."
    streaks = {} if streaks is None else streaks
    for k in range(limit):
        out = check_views(views, "isaacsim_rtx", streaks=streaks, t=start + k * interval, **kw)
        if out.any():
            return k + 1, out
    return None, None


def test_the_time_and_capture_bounds_are_data():
    assert BLANK_FRAMES_S == 2.0 and MIN_BLANK_CAPTURES == 2


def test_rendered_frames_pass():
    assert not check_views({"external_0": frames()}).any()


@pytest.mark.parametrize("value", [0, 128, 255])
def test_a_single_value_frame_is_blank(value):
    images = frames()
    images[2] = value
    assert blank_envs(images).tolist() == [2]
    assert not check_views({"external_0": images}).any()          # counted, not yet ended


def test_every_env_black_is_a_renderer_failure():
    with pytest.raises(BlankFrameError, match="4 of 4"):
        check_views({"wrist": np.zeros((4, 720, 1280, 3), np.uint8)})
    views = {"head": np.zeros((3, 16, 16, 3), np.uint8), "wrist": np.zeros((3, 16, 16, 3), np.uint8)}
    with pytest.raises(BlankFrameError, match="'every'.*3 of 3"):
        check_views(views, "isaacsim_rtx")


def test_every_checked_env_black_raises_although_an_ended_env_renders():
    images = np.zeros((3, 16, 16, 3), np.uint8)
    images[0] = frames(1)[0, :16, :16]
    with pytest.raises(BlankFrameError, match="2 of 3"):
        check_views({"head": images, "wrist": images.copy()}, ended=np.array([True, False, False]))


def test_a_dim_but_structured_frame_passes():
    images = np.zeros((1, 64, 64, 3), np.uint8)
    images[0, 32:, :, 1] = 1        # one grey level of structure is enough
    assert not check_views({"head_left": images}).any()


def test_float_frames_are_checked_too():
    with pytest.raises(BlankFrameError):
        check_views({"wrist": np.zeros((2, 16, 16, 3), np.float32)})


def test_one_flat_view_is_tolerated_on_every_renderer(capsys):
    # pick_spoon (OVRTX): the wrist view of env 1 of 16 went flat, the env's other views rendered.
    # G1D VB-POSE (Warp): env 0 left_wrist is one flat 49 while OVRTX draws the scene.
    for renderer in ("ovrtx", "isaacsim_rtx", "newton_warp", None):
        views = {"head_left": frames(2), "left_wrist": frames(2, seed=1), "right_wrist": frames(2, seed=2)}
        views["left_wrist"][0] = 49
        assert not check_views(views, renderer).any()
        assert "left_wrist" in capsys.readouterr().out


def _every_view_blank_in_env_2():
    views = {"external_0": frames(4), "wrist": frames(4, seed=1)}
    views["external_0"][2] = 0
    views["wrist"][2] = 0
    return views


def _one_view_blank_in_env_2():
    views = {"external_0": frames(4), "wrist": frames(4, seed=1)}
    views["wrist"][2] = 7
    return views


@pytest.mark.parametrize("views", [_every_view_blank_in_env_2, _one_view_blank_in_env_2])
def test_per_step_render_ends_the_env_after_two_seconds(views, capsys):
    """Every step rendered at 15 Hz (the env was not blank at the capture before, t = 0): 2.0 s is the 30th blank
    capture. Only env 2 ends; the other three go on. Every view blank or one view blank: the same rule."""
    streaks = {}
    check_views({"external_0": frames(4), "wrist": frames(4, seed=1)}, "isaacsim_rtx", streaks=streaks, t=0.0)
    captures, out = captures_until_ended(views(), DT, streaks, start=DT)
    assert captures == 30 and out.tolist() == [False, False, True, False]
    assert "ends BLANK_FRAMES" in capsys.readouterr().out


@pytest.mark.parametrize("views", [_every_view_blank_in_env_2, _one_view_blank_in_env_2])
def test_render_on_demand_ends_the_env_at_the_second_blank_capture(views):
    "Captures 16 steps (1.07 s) apart: the first blank capture is 1.07 s, the second 2.13 s, so it ends there."
    streaks = {}
    check_views({"external_0": frames(4), "wrist": frames(4, seed=1)}, "isaacsim_rtx", streaks=streaks, t=0.0)
    captures, out = captures_until_ended(views(), ON_DEMAND, streaks, start=ON_DEMAND)
    assert captures == 2 and out.tolist() == [False, False, True, False]


def test_one_glitch_frame_never_ends_an_env():
    "However far apart the captures, one blank capture alone is not enough (MIN_BLANK_CAPTURES)."
    streaks = {}
    fine = {"external_0": frames(4), "wrist": frames(4, seed=1)}
    check_views(fine, streaks=streaks, t=0.0)
    assert not check_views(_every_view_blank_in_env_2(), streaks=streaks, t=10.0).any()
    assert not check_views(fine, streaks=streaks, t=20.0).any()       # recovered: the streak is gone
    assert set(streaks) == {"t"}


def test_a_recovery_resets_the_clock():
    streaks = {}
    fine = {"external_0": frames(4), "wrist": frames(4, seed=1)}
    check_views(fine, streaks=streaks, t=0.0)
    for k in range(1, 29):                                            # 28 blank captures: 1.87 s
        assert not check_views(_one_view_blank_in_env_2(), streaks=streaks, t=k * DT).any()
    check_views(fine, streaks=streaks, t=29 * DT)
    captures, _ = captures_until_ended(_one_view_blank_in_env_2(), DT, streaks, start=30 * DT)
    assert captures == 30                                             # a full 2 s again


def test_an_ended_env_is_not_checked():
    views = _every_view_blank_in_env_2()
    captures, _ = captures_until_ended(views, DT, ended=np.array([False, False, True, False]))
    assert captures is None


def test_a_single_camera_counts_an_env_and_raises_only_when_all_are_blank():
    images = frames(2)
    images[0] = 0
    captures, out = captures_until_ended({"wrist": images}, ON_DEMAND)
    assert captures == 3 and out.tolist() == [True, False]           # first capture of an episode starts the clock


def test_check_blank_takes_precomputed_envs():
    images = frames(2)
    images[1] = 0
    assert check_blank({"wrist": blank_envs(images)}, "ovrtx", 2).tolist() == [False, False]
    with pytest.raises(BlankFrameError, match="wrist.*2 of 2"):
        check_blank({"wrist": blank_envs(np.zeros((2, 8, 8, 3)))}, "ovrtx", 2)
