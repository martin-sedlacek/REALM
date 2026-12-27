"""Download SimReady packages from Hugging Face into ``$REALM_ASSET_ROOT/simready/<package>``.

    python -m realm.assets.fetch --packages dishware_mug_a01 food_produce_banana_a01
    python -m realm.assets.fetch --catalog            # every package in simready_catalog.yaml
    python -m realm.assets.fetch --tasks              # only what the task configs reference (+ pinned)
    options: --root DIR (default $REALM_ASSET_ROOT) --no-textures --force --dry-run --verify-only

Each package is verified file by file against its own BOM (path, size, sha256); a verified package is skipped
unless ``--force``. ``--no-textures`` skips (and does not verify) image files.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from typing import Optional

import yaml

from realm.assets.catalog import (
    REPO_ID,
    SIMREADY_SUBDIR,
    Catalog,
    asset_root,
    repo_root,
)

BOM_JSON = os.path.join(".metadata", "com.nvidia.simready.packaging.bom.json")
THUMB_PATTERNS = ["*/.thumbs/*", "*/.thumbs/**"]
TEXTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".exr", ".hdr")
TEXTURE_PATTERNS = ["*.png", "*.jpg", "*.jpeg", "*.exr", "*.hdr"]


def sha256_of(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_bom(pkg_dir: str) -> list:
    """The package BOM items ``[{relative_path, size, hash: {sha256}}]`` (empty if absent)."""
    path = os.path.join(pkg_dir, BOM_JSON)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(json.load(f).get("items") or [])


def _is_thumb(rel: str) -> bool:
    return "/.thumbs/" in rel or rel.startswith(".thumbs/")


def _unverified(**fields) -> dict:
    "A verify dict for a package nothing was checked of (``fields`` override the empty lists)."
    return {"ok": False, "checked": 0, "missing": [], "mismatched": [], "skipped": [], **fields}


def verify_package(pkg_dir: str, textures: bool = True) -> dict:
    """Check every BOM item on disk. Returns {"ok", "checked", "missing", "mismatched", "skipped"}."""
    items = read_bom(pkg_dir)
    if not items:
        return _unverified(missing=[BOM_JSON])
    missing, mismatched, skipped, checked = [], [], [], 0
    for it in items:
        rel = it["relative_path"]
        if _is_thumb(rel) or (not textures and rel.lower().endswith(TEXTURE_SUFFIXES)):
            skipped.append(rel)
            continue
        path = os.path.join(pkg_dir, rel)
        if not os.path.exists(path):
            missing.append(rel)
            continue
        want = (it.get("hash") or {}).get("sha256")
        if it.get("size") is not None and os.path.getsize(path) != int(it["size"]):
            mismatched.append(rel)
            continue
        if want and sha256_of(path) != want:
            mismatched.append(rel)
            continue
        checked += 1
    return {"ok": not missing and not mismatched, "checked": checked, "missing": missing,
            "mismatched": mismatched, "skipped": skipped}


def fetch_package(package: str, root: Optional[str] = None, textures: bool = True, force: bool = False,
                  dry_run: bool = False, revision: Optional[str] = None, token: Optional[str] = None) -> dict:
    """Download (if needed) and verify one package. Returns the verify dict plus ``status``."""
    root = root or asset_root()
    dest = os.path.join(root, SIMREADY_SUBDIR)
    pkg_dir = os.path.join(dest, package)
    if not force and os.path.isdir(pkg_dir):
        v = verify_package(pkg_dir, textures=textures)
        if v["ok"]:
            return {"package": package, "status": "present", "dir": pkg_dir, **v}
    if dry_run:
        return {"package": package, "status": "would-download", "dir": pkg_dir, **_unverified()}
    from huggingface_hub import snapshot_download  # lazy: host tools do not need it

    ignore = list(THUMB_PATTERNS)
    if not textures:
        ignore += TEXTURE_PATTERNS
    os.makedirs(dest, exist_ok=True)
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=[f"{package}/**"],
                      ignore_patterns=ignore, local_dir=dest, revision=revision, token=token)
    if not os.path.isdir(pkg_dir):
        return {"package": package, "status": "not-found", "dir": pkg_dir, **_unverified()}
    v = verify_package(pkg_dir, textures=textures)
    return {"package": package, "status": "downloaded" if v["ok"] else "corrupt", "dir": pkg_dir, **v}


def task_packages(catalog: Catalog, tasks_dir: Optional[str] = None) -> list:
    """Packages the task configs reference (``asset: <pkg>`` anywhere in them) plus ``pinned`` entries."""
    tasks_dir = tasks_dir or os.path.join(repo_root(), "realm", "config", "tasks")
    found = {e.package for e in catalog.with_tag("pinned")}

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "asset" and isinstance(v, str) and v in catalog:
                    found.add(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    task_yamls = [p for p in sorted(glob.glob(os.path.join(tasks_dir, "**", "*.yaml"), recursive=True))
                  if "_legacy" not in p]
    # stage YAMLs name their surface asset the same way
    stage_yamls = sorted(glob.glob(os.path.join(repo_root(), "realm", "config", "stages", "*.yaml")))
    for path in task_yamls + stage_yamls:
        with open(path) as f:
            try:
                walk(yaml.safe_load(f))
            except yaml.YAMLError:
                continue
    return sorted(found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = ap.add_mutually_exclusive_group(required=True)
    sel.add_argument("--packages", nargs="+", metavar="PKG", help="explicit package ids")
    sel.add_argument("--catalog", action="store_true", help="every package in the catalogue")
    sel.add_argument("--tasks", action="store_true", help="packages the task/stage configs reference")
    ap.add_argument("--root", default=None, help=f"asset root (default $REALM_ASSET_ROOT = {asset_root()})")
    ap.add_argument("--catalog-path", default=None, help="catalogue YAML (default: the repo one)")
    ap.add_argument("--no-textures", action="store_true", help="skip image files (USD layers only)")
    ap.add_argument("--force", action="store_true", help="re-download even if the BOM verifies")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    ap.add_argument("--verify-only", action="store_true", help="only verify what is on disk")
    ap.add_argument("--revision", default=None, help="dataset revision (default: main)")
    args = ap.parse_args(argv)

    catalog = Catalog.load(args.catalog_path)
    if args.packages:
        packages = list(args.packages)
        unknown = [p for p in packages if p not in catalog]
        if unknown:
            print(f"warning: not in the catalogue (downloading anyway): {unknown}", file=sys.stderr)
    elif args.catalog:
        packages = catalog.packages()
    else:
        packages = task_packages(catalog)
    if args.revision is None:
        args.revision = catalog.meta.get("source_revision")
    root = args.root or asset_root()
    textures = not args.no_textures
    bad = 0
    for pkg in packages:
        if args.verify_only:
            pkg_dir = os.path.join(root, SIMREADY_SUBDIR, pkg)
            if os.path.isdir(pkg_dir):
                r = {"package": pkg, "status": "present", **verify_package(pkg_dir, textures=textures)}
            else:
                r = {"package": pkg, "status": "absent", **_unverified()}
        else:
            r = fetch_package(pkg, root=root, textures=textures, force=args.force, dry_run=args.dry_run,
                              revision=args.revision)
        ok = r["ok"] or r["status"] == "would-download"
        bad += 0 if ok else 1
        detail = "" if r["ok"] else f" missing={len(r['missing'])} mismatched={len(r['mismatched'])}"
        print(f"{r['status']:15s} {pkg}  ({r['checked']} files verified{detail})")
    print(f"{len(packages)} package(s), {bad} problem(s)", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
