"""The video tilers (realm_logging): DROID frames (tile_views) equal the old _build_frame; the shared engine's row
(view_row) keeps each view's resolution and aspect ratio up to VIDEO_ROW_HEIGHT; every frame is even-sized and capped."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from realm.config.shared import VIDEO_ROW_HEIGHT, VIDEO_TARGET_HEIGHT
from realm.realm_logging import VideoRecorder, _to_uint8, tile_views, view_row


def _old_droid_frame(base_im, wrist_im, base_im_second=None):
    "VideoRecorder._build_frame before the unification."
    base_im, wrist_im = _to_uint8(base_im), _to_uint8(wrist_im)
    if base_im_second is not None:
        base_im_second = _to_uint8(base_im_second)
    target_size = (base_im.shape[1], base_im.shape[0])
    if wrist_im.shape[:2] != base_im.shape[:2]:
        wrist_im = np.array(Image.fromarray(wrist_im).resize(target_size))
    if base_im_second is not None and base_im_second.shape[:2] != base_im.shape[:2]:
        base_im_second = np.array(Image.fromarray(base_im_second).resize(target_size))
    if base_im_second is not None:
        h, w = base_im.shape[:2]
        frame_img = np.empty((2*h, 2*w, 3), dtype=base_im.dtype)
        frame_img[:h, :w], frame_img[:h, w:] = base_im, base_im_second
        frame_img[h:, :w], frame_img[h:, w:] = wrist_im, 0
    else:
        frame_img = np.concatenate((base_im, wrist_im), axis=1)
    h, w = frame_img.shape[:2]
    if h > VIDEO_TARGET_HEIGHT:
        new_w = int(w * (VIDEO_TARGET_HEIGHT / h))
        frame_img = np.array(Image.fromarray(frame_img).resize((new_w, VIDEO_TARGET_HEIGHT)))
    h, w = frame_img.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        frame_img = np.array(Image.fromarray(frame_img).resize((w if w % 2 == 0 else w - 1, h if h % 2 == 0 else h - 1)))
    return frame_img


class _TapRecorder(VideoRecorder):
    "``VideoRecorder`` whose ffmpeg pipe is replaced by a list: the frames exactly as the encoder would get them."

    def __init__(self, frames):
        self.pipe, self.count = SimpleNamespace(append=frames.append), 0


def _image(rng, h, w, float_=False):
    return rng.random((h, w, 3)) if float_ else rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("sizes", [((180, 320), (180, 320), None), ((720, 1280), (480, 640), None),
                                   ((181, 321), (90, 160), None), ((720, 1280), (480, 640), (720, 1280)),
                                   ((241, 320), (241, 320), (120, 160))])
@pytest.mark.parametrize("float_", [False, True])
def test_droid_frames_equal_the_old_tiling(sizes, float_):
    rng = np.random.default_rng(len(str(sizes)))
    base, wrist = _image(rng, *sizes[0], float_), _image(rng, *sizes[1], float_)
    second = None if sizes[2] is None else _image(rng, *sizes[2], float_)
    old = _old_droid_frame(base, wrist, second)
    frames = []
    recorder = _TapRecorder(frames)
    recorder.add_frame(base, wrist, second)
    np.testing.assert_array_equal(frames[0], old)
    assert frames[0].shape[0] <= VIDEO_TARGET_HEIGHT and not frames[0].shape[0] % 2
    assert not frames[0].shape[1] % 2


@pytest.mark.parametrize("count", [2, 3, 4])
def test_shared_frames_equal_the_old_row(count):
    rng = np.random.default_rng(count)
    views = [_image(rng, 480, 640)[::2, ::2] for _ in range(count)]
    np.testing.assert_array_equal(tile_views(views), np.concatenate(views, axis=1))


def test_shared_views_reach_the_encoder_as_one_row():
    frames = []
    recorder = _TapRecorder(frames)
    recorder.add_views([np.zeros((120, 160, 3), np.uint8)] * 4)
    assert recorder.count == 1 and len(frames) == 1 and frames[0].shape == (120, 640, 3)


def test_a_row_of_equal_views_is_their_concatenation():
    rng = np.random.default_rng(5)
    views = [_image(rng, 240, 320) for _ in range(3)]
    np.testing.assert_array_equal(view_row(views), np.concatenate(views, axis=1))


@pytest.mark.parametrize("sizes, height, widths", [
    # YAM full-res: head 1280 x 720, wrists 960 x 720 (4:3 stays 4:3, nothing scaled)
    (((720, 1280), (720, 960), (720, 960)), 720, (1280, 960, 960)),
    # YAM observation sizes: head 320 x 180 up to the wrists' 240 rows at 16:9
    (((180, 320), (240, 320), (240, 320)), 240, (426, 320, 320)),
    # taller than VIDEO_ROW_HEIGHT: scaled down, each view at its own ratio
    (((1080, 1920), (960, 1280)), VIDEO_ROW_HEIGHT, (1280, 960)),
    # odd sizes: even height and widths
    (((181, 321), (91, 161)), 180, (318, 318)),
])
def test_a_row_keeps_each_views_aspect_ratio(sizes, height, widths):
    rng = np.random.default_rng(len(sizes))
    views = [_image(rng, h, w, float_=k == 0) for k, (h, w) in enumerate(sizes)]
    frame = view_row(views)
    assert frame.dtype == np.uint8 and frame.shape == (height, sum(widths), 3)
    assert not frame.shape[0] % 2 and not frame.shape[1] % 2
    for (h, w), width in zip(sizes, widths):
        assert abs(width / height - w / h) < 2.5 / height  # within the even rounding of one column


def test_the_shared_row_reaches_the_encoder_unscaled():
    frames = []
    recorder = _TapRecorder(frames)
    head, wrist = np.zeros((720, 1280, 3), np.uint8), np.full((720, 960, 3), 7, np.uint8)
    recorder.add_row([head, wrist, wrist])
    assert recorder.count == 1 and frames[0].shape == (720, 3200, 3)
    np.testing.assert_array_equal(frames[0][:, 1280:2240], wrist)
