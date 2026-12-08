"""The release version every plan and report records, and the execution facts recorded with it."""

from __future__ import annotations

import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path

VERSION_FILE = Path(__file__).resolve().parents[2] / "VERSION"


def realm_version() -> str:
    return VERSION_FILE.read_text().strip()


def git_revision():
    "The checkout's commit, or None outside a git checkout (the container ships without .git)."
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=VERSION_FILE.parent, capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def source_sha256():
    """Identify the actual code/configuration, including an uncommitted checkout."""
    root = VERSION_FILE.parent
    suffixes = {".py", ".yaml", ".yml", ".xml", ".sh", ".toml", ".txt", ".lock"}
    paths = [VERSION_FILE, root / "pyproject.toml", root / "uv.lock"]
    for folder in ("realm", "examples", "scripts", "packages", ".docker"):
        paths.extend(path for path in (root/folder).rglob("*") if path.is_file() and path.suffix in suffixes)
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()
