"""Mirror Isaac room dependencies using the shipped dependency manifest."""

from __future__ import annotations

import csv
import gzip
import json
import posixpath
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from realm.paths import DATA_ROOT as ROOT

BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/"
DEST = ROOT / "assets/third_party/isaac"
MANIFEST_GZ = ROOT / "assets/isaac_env_manifest.json.gz"
KLT_BIN = "Isaac/Props/KLT_Bin/small_KLT.usd"
DEFAULT_ASSETS = (
    KLT_BIN,
    "Isaac/Environments/Simple_Room/simple_room.usd",
    "Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
    "Isaac/Environments/Office/office.usd",
    "Isaac/Environments/Hospital/hospital.usd",
)
BUILTIN_MDL = {
    "OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl", "OmniPBR_ClearCoat.mdl", "OmniSurfaceLite.mdl",
    "OmniHairPresets.mdl", "OmniSurfacePresets.mdl", "OmniPBR_Opacity.mdl", "OmniGlass_Opacity.mdl",
    "OmniPBR_Base.mdl", "OmniImage.mdl",
}
USD_SUFFIXES = (".usd", ".usda", ".usdc")
#: The texture / module file names an MDL source quotes, and its relative ``using`` / ``import`` modules.
_MDL_FILES = re.compile(r'"([^"\n]+\.(?:png|jpg|jpeg|exr|hdr|tga|mdl))"')
_MDL_MODULES = re.compile(r"(?:using|import)\s+(\.{1,2})::([A-Za-z0-9_:]+?)(?:::\*|\s+import|;)")
#: The tile a ``<UDIM>`` texture path is mirrored as (the first UDIM tile).
UDIM_TILE = "1001"


def mdl_dependencies(text: str) -> set:
    "Paths an MDL source references: quoted texture / module files and relative ``using`` / ``import`` modules."
    found = set(_MDL_FILES.findall(text))
    for dots, name in _MDL_MODULES.findall(text):
        found.add(("" if dots == "." else "../") + name.replace("::", "/") + ".mdl")
    return found


def layer_dependencies(layer, Sdf) -> set:  # noqa: N803 - the pxr module, imported lazily by the caller
    "Composition arcs and asset-valued attribute defaults of one ``Sdf.Layer``."
    found = set(layer.GetCompositionAssetDependencies())

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.AttributeSpec):
            value = spec.default
            values = value if type(value).__name__.endswith("Array") else [value]
            found.update(v.path for v in values if isinstance(v, Sdf.AssetPath) and v.path)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found


def _sdf():
    try:
        from pxr import Sdf
    except ImportError:
        return None
    return Sdf


@lru_cache(maxsize=1)
def _manifest():
    if MANIFEST_GZ.exists():
        return json.loads(gzip.decompress(MANIFEST_GZ.read_bytes()).decode("utf-8"))
    return {}


def get(rel):
    out = DEST / rel
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(BASE + urllib.parse.quote(rel), timeout=30) as r:
            out.write_bytes(r.read())
        return out
    except Exception as e:  # noqa: BLE001
        print(f"  missing {rel}: {e}", flush=True)
        return None


def deps(rel):
    Sdf = _sdf()  # noqa: N806
    f = DEST / rel
    found = set()
    if f.suffix == ".mdl":
        found = mdl_dependencies(f.read_text(errors="replace"))
    elif f.suffix in USD_SUFFIXES and Sdf is not None:
        layer = Sdf.Layer.FindOrOpen(str(f))
        if layer is None:
            return set()
        found = layer_dependencies(layer, Sdf)
    base = posixpath.dirname(rel)
    res = set()
    for d in found:
        if "://" in d or posixpath.basename(d) in BUILTIN_MDL:
            continue
        d = d.replace("<UDIM>", UDIM_TILE)
        res.add(posixpath.normpath(d.lstrip("/") if d.startswith("/") else posixpath.join(base, d)))
    return res


def _record_in_manifest_csv(rel):
    "Append ``rel`` to the asset provenance table ``assets/MANIFEST.csv`` once."
    man = ROOT / "assets/MANIFEST.csv"
    if not man.exists():
        return
    key = f"env {rel}"
    if key in {r[0] for r in csv.reader(man.open())}:
        return
    with man.open("a", newline="") as fh:
        csv.writer(fh).writerow([key, f"assets/third_party/isaac/{rel}", "NVIDIA Isaac Sim 5.1 assets", BASE + rel,
                                 "NVIDIA Omniverse / Isaac Sim asset license -- verify",
                                 "none (visual-only background)", "backgrounds"])


def fetch(rel):
    Sdf = _sdf()  # noqa: N806
    rel = posixpath.normpath(rel)
    if not rel.startswith("Isaac/") and posixpath.normpath("Isaac/" + rel) in _manifest():
        rel = posixpath.normpath("Isaac/" + rel)
    known = _manifest().get(rel)
    if known and all((DEST / f).exists() for f in known):
        return DEST / rel
    seen = set()
    with ThreadPoolExecutor(16) as pool:
        if known and Sdf is None:
            todo = [f for f in known if not (DEST / f).exists()]
            if todo:
                print(f"Downloading {rel} ({len(todo)}/{len(known)} files from {BASE})...", flush=True)
                list(pool.map(get, todo))
            seen = set(known)
        else:
            frontier = set(known) if known else {rel}
            while frontier:
                todo = sorted(frontier)
                got = list(pool.map(get, todo))
                seen |= frontier
                nxt = set()
                for r, g in zip(todo, got):
                    if g is not None and not known:
                        nxt |= deps(r)
                frontier = nxt - seen
    size = sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file()) if DEST.exists() else 0
    print(f"{rel}: {len(seen)} files referenced; {size / 1e6:.0f} MB under {DEST.relative_to(ROOT)}", flush=True)
    _record_in_manifest_csv(rel)
    return DEST / rel


if __name__ == "__main__":
    for r in sys.argv[1:] or DEFAULT_ASSETS:
        fetch(r)
