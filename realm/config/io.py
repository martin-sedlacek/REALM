"""Safe YAML parsing with LibYAML when available; every call returns fresh containers."""

from __future__ import annotations

import functools
import json
import os
import re

import yaml

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def load_yaml(stream):
    return yaml.load(stream, Loader=_LOADER)


_POSE_LINE = re.compile(r"\s+(pos|rot):\s*(\[[^\]]+\])")


@functools.lru_cache(maxsize=4)
def _pose_table(path: str, mtime_ns: int) -> dict:
    "The parsed table; ``mtime_ns`` is only the cache key, so an edited file is read again."
    poses, current = {}, None
    with open(path, encoding="utf-8") as source:
        for line in source:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if not line[0].isspace():
                current = poses.setdefault(line.split(":", 1)[0].strip(), {})
                continue
            match = _POSE_LINE.match(line)
            if current is None or not match:
                raise ValueError(f"{path}: not a `name:` / `pos: [...]` / `rot: [...]` pose table: {line!r}")
            current[match.group(1)] = [float(v) for v in json.loads(match.group(2))]
    bad = [name for name, pose in poses.items() if len(pose.get("pos", ())) != 3 or len(pose.get("rot", ())) != 4]
    if bad:
        raise ValueError(f"{path}: entries without a 3-vector pos and a 4-vector rot: {bad[:5]}")
    return poses


def load_pose_table(path) -> dict:
    """``{name: {"pos": [3], "rot": [4]}}`` of a 3-line-per-entry pose table; cached and SHARED: never mutate it."""
    path = os.fspath(path)
    return _pose_table(path, os.stat(path).st_mtime_ns)
