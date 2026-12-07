"""Bounded-memory RGB -> H.264 recording through ffmpeg's stdin."""

from __future__ import annotations

import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which

import numpy as np

FFMPEG_INSTALL_HINT = ("install ffmpeg on PATH (e.g. `apt install ffmpeg`) or `pip install imageio-ffmpeg` "
                       "(the container image ships it, .docker/requirements.txt), or pass --no_record")


def ffmpeg_executable():
    """ffmpeg from PATH, else imageio_ffmpeg's bundled binary; RuntimeError with the install hint if neither exists.

A recording run calls it before its runtime starts, so a missing encoder fails there and not after the build."""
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
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
        self.log.close()
        self.directory.cleanup()
