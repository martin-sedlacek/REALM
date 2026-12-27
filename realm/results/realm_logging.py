"""Run artifacts: CSV reports, consolidated parquet trajectories/videos, plans, and the video recorder.

Layout contract (frozen -- downstream tooling and tests/_paths.py read it):
    reports/{task}_{perturbation}.csv          one row per rollout, written by save_results
    {qpos,actions}/{task}.parquet              one row per rollout, appended by append_trajectory
    videos/{task}.parquet                      one row per rollout, appended by append_video
    plans/{task}_{perturbation}.jsonl          one JSON line per rollout (both engines), appended by append_plan_line

A parquet "append" rewrites the file (through ``<file>.tmp``) from this process's rows plus those it held when
first touched (--resume), so every parquet stays readable while a run is going. """
from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which

import numpy as np
import pandas as pd
from PIL import Image

from realm.config.shared import VIDEO_TARGET_HEIGHT
from realm.environments.spec import env_spec_dict
from realm.common.version import file_sha256

log = logging.getLogger("realm")

#: Frame rate of DROID rollout videos.
DROID_VIDEO_FPS = 15
#: Report-row columns that go to the parquets, not the CSV.
PARQUET_COLUMNS = ("qpos", "actions", "video")


def save_results(results, log_dir, task, perturbation, filename=None):
    """Rewrite the run report CSV, one row per rollout minus the array columns; returns the path to pass back."""
    if filename is None:
        os.makedirs(log_dir, exist_ok=True)
        base_filename = f"{log_dir}/{task}_{perturbation}"
    else:
        base_filename = os.path.splitext(filename)[0]
        os.makedirs(os.path.dirname(base_filename), exist_ok=True)

    csv_filename = f"{base_filename}.csv"
    if results:
        from realm.results.stats import summarize

        csv_rows = [{k: v for k, v in r.items() if k not in PARQUET_COLUMNS} for r in results]
        with open(csv_filename + ".tmp", "w", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=csv_rows[-1].keys())
            writer.writeheader()
            writer.writerows(csv_rows)

        summary_path = f"{base_filename}.summary.json"
        with open(summary_path + ".tmp", "w") as fh:
            json.dump(summarize(results), fh, indent=1)
        os.replace(summary_path + ".tmp", summary_path)
        os.replace(csv_filename + ".tmp", csv_filename)
    log.info(f"Saved run report to {csv_filename}")
    return csv_filename


_ROWS: dict = {}          # path -> every row the file holds


def _existing_frame(parquet_path):
    if not os.path.exists(parquet_path):
        return None
    return pd.read_parquet(parquet_path)


def _append_parquet_row(parquet_path, row):
    """Append one row (a plain dict) to @parquet_path, creating it if absent (see the module doc)."""
    if parquet_path not in _ROWS:
        os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
        existing = _existing_frame(parquet_path)
        _ROWS[parquet_path] = [] if existing is None else existing.to_dict("records")
    _ROWS[parquet_path].append(row)
    pd.DataFrame(_ROWS[parquet_path]).to_parquet(parquet_path + ".tmp", index=False)
    os.replace(parquet_path + ".tmp", parquet_path)


def close_parquets():
    """Drop the row caches: the next append re-reads its file (a resumed or re-prepared cell)."""
    _ROWS.clear()


def append_trajectory(log_dir, task, perturbation, repeat, qpos_arr, actions_arr):
    """Append one repeat's qpos and actions (task, perturbation, repeat, data) to {qpos,actions}/{task}.parquet."""
    for subdir, arr in [("qpos", qpos_arr), ("actions", actions_arr)]:
        _append_parquet_row(
            os.path.join(log_dir, subdir, f"{task}.parquet"),
            {"task": task, "perturbation": perturbation, "repeat": repeat, "data": arr.tolist()},
        )


def plans_path(log_dir, task, perturbation):
    return os.path.join(log_dir, "plans", f"{task}_{perturbation}.jsonl")


def scenes_path(log_dir, task, perturbation):
    """The DROID scene journal (one line per wave: built or rebound). Kept out of plans/, whose *.jsonl
    files are each one cell's plan journal to every reader that globs them."""
    return os.path.join(log_dir, "scenes", f"{task}_{perturbation}.jsonl")


def append_plan_line(log_dir, task, perturbation, line):
    """Append one rollout's plan record (``env_spec`` or ``plan``) to plans/{task}_{perturbation}.jsonl."""
    write_plan_line(plans_path(log_dir, task, perturbation), line)


def write_plan_line(path, line):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(line, sort_keys=True) + "\n")


def plan_line(run_id, task, perturbation, seed, version, wave_index, num_envs, **record):
    """One plans/*.jsonl record: rollout, seed, version, wave slot, then ``record`` (plan_version, simulation, plan)."""
    return dict(run_id=int(run_id), task=task, perturbation=perturbation, seed=int(seed), version=version,
                wave_index=int(wave_index), num_envs=int(num_envs), **record)


def droid_plan_line(plan, wave_index, run_id, task, perturbation, seed, version, simulation=None):
    "DROID's record for env ``wave_index`` of the ``ScenePlan``: its EnvSpec as ``env_spec``."
    return plan_line(run_id, task, perturbation, seed, version, wave_index, plan.num_envs,
                     plan_version=plan.version, simulation=simulation,
                     env_spec=env_spec_dict(plan.env_specs[wave_index]))


def registry_sha256():
    "Hash of the object registry (the repo copy every build reads)."
    from realm.assets.wrappers import REGISTRY_FILE

    return file_sha256(REGISTRY_FILE)


def read_plan_lines(path):
    """The per-rollout plan records of a plans/*.jsonl file, in file order, blank lines skipped."""
    with open(path) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def append_video(log_dir, task, perturbation, repeat, video_bytes):
    if video_bytes is None:
        return
    _append_parquet_row(
        os.path.join(log_dir, "videos", f"{task}.parquet"),
        {"task": task, "perturbation": perturbation, "repeat": repeat, "video": video_bytes},
    )


def _to_uint8(img):
    if img.dtype.kind == 'f':
        return (img * 255).astype(np.uint8)
    if img.dtype != np.uint8:
        return img.astype(np.uint8)
    return img


def tile_views(views, columns=None):
    """One video frame: views at the first one's size, row-major ``columns`` wide, scaled to
``VIDEO_TARGET_HEIGHT`` when taller, trimmed to even dimensions (H.264)."""
    views = [_to_uint8(np.asarray(view)) for view in views]
    h, w = views[0].shape[:2]
    views = [view if view.shape[:2] == (h, w) else np.array(Image.fromarray(view).resize((w, h)))
             for view in views]
    columns = len(views) if columns is None else columns
    rows = -(-len(views) // columns)
    if rows == 1:
        frame_img = np.concatenate(views, axis=1)
    else:
        frame_img = np.zeros((rows * h, columns * w, 3), dtype=views[0].dtype)
        for k, view in enumerate(views):
            r, c = divmod(k, columns)
            frame_img[r * h:(r + 1) * h, c * w:(c + 1) * w] = view

    h, w = frame_img.shape[:2]
    if h > VIDEO_TARGET_HEIGHT:
        new_w = int(w * (VIDEO_TARGET_HEIGHT / h))
        frame_img = np.array(Image.fromarray(frame_img).resize((new_w, VIDEO_TARGET_HEIGHT)))

    # H.264 requires even dimensions.
    h, w = frame_img.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        frame_img = np.array(Image.fromarray(frame_img).resize((w - w % 2, h - h % 2)))
    return frame_img


FFMPEG_INSTALL_HINT = ("install ffmpeg on PATH (e.g. `apt install ffmpeg`) or `pip install imageio-ffmpeg` "
                       "(the container image ships it, .docker/requirements.txt), or pass --no_record")


def ffmpeg_executable():
    """ffmpeg from PATH, else imageio_ffmpeg's bundled binary; RuntimeError with the install hint if neither exists.
Called before the runtime starts, so a missing encoder fails early."""
    executable = which("ffmpeg")
    if executable is not None:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(f"recording rollout videos needs an ffmpeg binary and none was found: "
                           f"{FFMPEG_INSTALL_HINT}") from exc


class FfmpegPipe:
    def __init__(self, fps, queue_depth=2):
        if fps <= 0 or queue_depth < 1:
            raise ValueError("video FPS and queue depth must be positive")
        self.fps = fps
        self.queue_depth = queue_depth
        self.pending = deque()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")
        self.directory = tempfile.TemporaryDirectory(prefix="realm-video-")
        self.path = Path(self.directory.name) / "video.mp4"
        self.log = (Path(self.directory.name) / "ffmpeg.log").open("w+b")
        self.process = None
        self.shape = None
        self.frame_buffers = []
        self.next_buffer = 0

    def append(self, frame):
        frame = np.asarray(frame)
        if self.process is None:
            executable = ffmpeg_executable()
            self.shape = frame.shape
            h, w, channels = frame.shape
            if channels != 3:
                raise ValueError("video frames must have three RGB channels")
            self.frame_buffers = [np.empty(self.shape, dtype=np.uint8) for _ in range(self.queue_depth)]
            self.process = subprocess.Popen(
                [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "pipe:0",
                 "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                 "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-threads", "1", str(self.path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        if frame.shape != self.shape or self.process.stdin.closed:
            raise ValueError("video frame dimensions changed or recorder is already finalized")
        while len(self.pending) >= self.queue_depth:
            self.pending.popleft().result()
        # Camera buffers can be reused as soon as append returns. Never drop queued frames.
        owned = self.frame_buffers[self.next_buffer]
        self.next_buffer = (self.next_buffer+1) % self.queue_depth
        np.copyto(owned, frame, casting="unsafe")
        self.pending.append(self.writer.submit(self.process.stdin.write, memoryview(owned).cast("B")))

    def read(self):
        if self.process is None:
            return None
        while self.pending:
            self.pending.popleft().result()
        if not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.wait() != 0:
            self.log.seek(0)
            raise RuntimeError(f"ffmpeg encoding failed: {self.log.read().decode()}")
        return self.path.read_bytes()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.writer.shutdown(wait=True, cancel_futures=True)
        self.frame_buffers.clear()
        if self.process is not None and not self.process.stdin.closed:
            with contextlib.suppress(BrokenPipeError):
                self.process.stdin.close()
        self.log.close()
        self.directory.cleanup()


class VideoRecorder:
    """One rollout's camera frames, streamed to H.264 through the bounded ffmpeg queue (:class:`FfmpegPipe`)."""

    def __init__(self, fps):
        self.pipe = FfmpegPipe(fps)
        self.count = 0

    def add_frame(self, base_im, wrist_im, base_im_second=None):
        "DROID: base | wrist, or base | second exterior over wrist | black."
        if base_im_second is None:
            self.add_views([base_im, wrist_im])
        else:
            self.add_views([base_im, base_im_second, wrist_im], columns=2)

    def add_views(self, views, columns=None):
        self.add_tiled_frame(tile_views(views, columns))

    def add_tiled_frame(self, frame_img):
        """Append a frame whose camera tiles have already been arranged."""
        self.pipe.append(_to_uint8(frame_img))
        self.count += 1

    def get_video_bytes(self):
        "The finished MP4, or None when no frame was added."
        return self.pipe.read()

    def cleanup(self):
        self.pipe.close()
