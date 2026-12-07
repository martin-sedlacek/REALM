"""The twins' derived asset files (furniture, room proxies) against what this checkout generates, read-only.

``python -m tooling.twins.prepare`` builds the files a twin stage loads from ``${REALM_ASSET_ROOT}/twins/<task>/``
and records them in :data:`DIGESTS`: the SHA-256 of each file and, for a USD file, the SHA-256 of its content
(``realm.sim.object_usd.usd_content``: prims, types, schemas and property values, independent of the order
they are written in).
:func:`require_current_twin_assets` refuses a run whose plan loads one that is missing or whose content differs (a
root prepared by an older generator); a file written in another order passes. It hashes only the files the plan
loads, once per file state, and never rebuilds; it changes no plan.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from realm.assets.catalog import asset_root
from realm.paths import REPO_ROOT
from realm.sim.background_plan import background_of

DIGESTS = REPO_ROOT / "realm/config/twins/derived_assets.json"
TWINS_PREFIX = "${REALM_ASSET_ROOT}/"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def load_digests(path=DIGESTS) -> dict:
    '{"files": {asset-root-relative path: sha256}, "content": {path: content sha256 of a USD file}}.'
    data = json.loads(Path(path).read_text()) if Path(path).is_file() else {}
    return {"files": data.get("files", {}), "content": data.get("content", {})}


def plan_twin_files(plan) -> list:
    """Asset-root-relative paths of the recorded derived files ``plan`` loads: its objects' ``usd_path`` and the
    room proxy of a stage shown with its own panorama."""
    files = load_digests()["files"]
    rels = set()
    for spec in plan.env_specs:
        paths = [o.usd_path for o in spec.objects if o.usd_path]
        panorama = spec.extras.get("panorama") or {}
        if panorama.get("proxy") and background_of(spec) == panorama.get("background"):
            paths.append(panorama["proxy"])
        rels |= {p[len(TWINS_PREFIX):] for p in paths if p.startswith(TWINS_PREFIX) and p[len(TWINS_PREFIX):] in files}
    return sorted(rels)


@lru_cache(maxsize=None)
def _status(path: str, size: int, mtime_ns: int, sha: str, content: str | None, content_hash) -> str:
    "``ok`` (bytes, or a USD file's content, as recorded) or why the file is stale; cached per file state."
    if sha256_file(path) == sha:
        return "ok"
    if content is None:
        return "its bytes differ from the recorded ones"
    if content_hash is None:
        return "its bytes differ from the recorded ones (no pxr to compare its content)"
    return "ok" if content_hash(path) == content else "its content differs from what this checkout generates"


def stale_twin_files(rels, root, content_hash=None) -> list:
    """[(path, why)] of the asset-root-relative ``rels`` under ``root`` that are missing or stale. ``content_hash``:
    ``realm.sim.object_usd.content_sha256`` (pxr), which lets a USD file written in another order pass."""
    digests, out = load_digests(), []
    for rel in rels:
        path = Path(root) / rel
        if not path.is_file():
            out.append((str(path), "missing"))
            continue
        st = os.stat(path)
        why = _status(str(path), st.st_size, st.st_mtime_ns, digests["files"][rel], digests["content"].get(rel),
                      content_hash)
        if why != "ok":
            out.append((str(path), why))
    return out


def require_current_twin_assets(plan, root=None, content_hash=None) -> None:
    "Refuse a run that would load a missing or stale derived twin file (:func:`stale_twin_files`)."
    stale = stale_twin_files(plan_twin_files(plan), root or asset_root(), content_hash)
    if stale:
        raise RuntimeError("stale twin assets: " + "; ".join(f"{p}: {why}" for p, why in stale)
                           + ". Rebuild them with: python -m tooling.twins.prepare --asset-root <REALM_ASSET_ROOT> "
                           "(Installation.md, Assets)")
