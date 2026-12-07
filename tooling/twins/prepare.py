"""Prepare the DROID twins' generated assets in an asset root, from their public sources only.

    uv run --locked --with usd-core==26.11 python -m tooling.twins.prepare --asset-root DIR [--tasks TASK ...]
    options: --check-only (fetch and build nothing) --reference ROOT (compare pixels against another root)

The ten twin stages (``realm/config/stages/twin_<task>.yaml``) reference a panorama ``hdri:twin__<task>``, a room
proxy ``${REALM_ASSET_ROOT}/twins/<task>/room_proxy.usda`` and furniture ``${REALM_ASSET_ROOT}/twins/<task>/*.usda``.
All three are generated: this step downloads their sources, checks each against its SHA-256 in
:data:`SOURCES`, and writes into ``DIR`` (the root the run's ``REALM_ASSET_ROOT`` names):

  realm/assets/third_party/polyhaven_ldr/<name>.jpg     Poly Haven tonemapped panorama (CC0), as downloaded
  realm/assets/third_party/droid_hdri/twin__<task>.jpg  that panorama at 4096 x 2048 (background hdri:twin__<task>)
  twins/sources/<package>/<file>                           SimReady tile textures (CC-BY-4.0), as downloaded (or
                                                           copied from a fetched package under simready/)
  twins/<task>/<piece>.usda + textures/                    the furniture (tooling/twins/furniture.py)
  twins/<task>/room_proxy.usda                             the panorama room (realm.sim.background_usd)

What is built comes from :data:`RECIPE`, which the REALM twin builder (maintainer tool, not shipped) writes beside
the stage configs (the builder, size, options and materials of every piece; the room each panorama is projected on);
the builder writes its own assets through this module, so both build the same bytes. Each output is then compared with
:data:`DIGESTS` (the SHA-256 of the files this commit builds) and reported per file: ``equal``, ``differs`` or
``missing``. With ``--reference ROOT`` (another asset root, e.g. one built by an earlier version) each file is
compared with ROOT's copy instead, and a file whose bytes differ can still pass: ``within bound (max abs diff N)``
for an image whose pixels are within :data:`PIXEL_BOUND` of it, ``same content`` for a USD file whose prims and
values are its, written in another order. The exit status is 1 unless every file passes.

Reproducibility: the USD files are text written by OpenUSD (``usd-core``, pinned above); the images are written by
Pillow (pinned by ``uv.lock``: 12.3.0) -- a Lanczos resize and a quality-95 JPEG for the panoramas, a float32 tint
and a PNG for the tinted albedos. Pillow 10.4 to 12.3 gave the same bytes; another encoder is what ``--reference``
and the pixel bound are for.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml

from realm.assets import twin_assets as TA
from realm.assets.twin_assets import sha256_file

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources.yaml"
RECIPE = HERE / "recipe.yaml"
DIGESTS = TA.DIGESTS     # realm/config/twins/derived_assets.json: the run-start guard reads it too
PANORAMA_SOURCES = "realm/assets/third_party/polyhaven_ldr"
PANORAMAS = "realm/assets/third_party/droid_hdri"
TILE_SOURCES = "twins/sources"
#: Where ``python -m realm.assets.fetch`` puts a SimReady package's textures: a tile already there is copied.
SIMREADY_TEXTURES = "simready/{package}/simready_usd/Textures/{file}"
PANORAMA_SIZE = (4096, 2048)
JPEG_QUALITY = 95
#: Largest per-channel 8-bit difference accepted for an image whose bytes differ from the reference's.
PIXEL_BOUND = 2
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
PASSING = ("equal", "within bound", "same content")
USER_AGENT = {"User-Agent": "realm-twins/1.0"}
CHANNELS = ("alb", "nor", "orm")


def load_sources(path=SOURCES) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_recipe(path=RECIPE) -> dict:
    "{task: recipe entry} as written by the REALM twin builder."
    return yaml.safe_load(Path(path).read_text())["tasks"]


def load_digests(path=DIGESTS) -> dict:
    "{asset-root-relative path: sha256} of the files this commit builds."
    return TA.load_digests.__wrapped__(path)["files"]


def load_content(path=DIGESTS) -> dict:
    "{asset-root-relative path: content sha256} of the USD files this commit builds (twin_assets.content_sha256)."
    return TA.load_digests.__wrapped__(path)["content"]


# ------------------------------------------------------------------------------------------------
# sources
# ------------------------------------------------------------------------------------------------
def _urlopen(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=300) as resp:
        return resp.read()


def download(url: str, dest: Path, sha256: str, opener=None, local=None) -> str:
    """``dest`` holding the file at ``url`` whose SHA-256 is ``sha256``: "present" when it already does, "copied"
    from ``local`` (the same file already on disk, e.g. in a fetched SimReady package) when that has the hash,
    else "downloaded". A download with another hash is refused and nothing is written."""
    dest = Path(dest)
    if dest.is_file() and sha256_file(dest) == sha256:
        return "present"
    if local is not None and Path(local).is_file() and sha256_file(local) == sha256:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dest)
        return "copied"
    data = (opener or _urlopen)(url)
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise ValueError(f"{url}: SHA-256 {got} is not the pinned {sha256} (tooling/twins/sources.yaml)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(data)
    part.replace(dest)
    return "downloaded"


def panorama_source(root, name: str) -> Path:
    return Path(root) / PANORAMA_SOURCES / f"{name}.jpg"


def fetch_panorama(root, sources: dict, name: str, opener=None) -> Path:
    "The Poly Haven panorama ``name`` under ``root``, downloaded and checked."
    if name not in sources["panoramas"]:
        raise KeyError(f"panorama {name!r} is not pinned in tooling/twins/sources.yaml (panoramas)")
    dest = panorama_source(root, name)
    status = download(sources["polyhaven"]["url"].format(name=name), dest, sources["panoramas"][name], opener)
    print(f"{status:10s} {dest.relative_to(root)}", flush=True)
    return dest


def tile_files(root, sources: dict, names) -> dict:
    "{tile: {channel: path}} under ``root`` for the tile materials ``names`` (furniture.write_piece's ``tiles``)."
    out = {}
    for name in names:
        if name not in sources["tiles"]:
            raise KeyError(f"tile {name!r} is not pinned in tooling/twins/sources.yaml (tiles)")
        pin = sources["tiles"][name]
        out[name] = {ch: str(Path(root) / TILE_SOURCES / pin["package"] / pin[ch]["file"])
                     for ch in CHANNELS if ch in pin}
    return out


def fetch_tiles(root, sources: dict, names, opener=None) -> dict:
    "The SimReady texture files of the tile materials ``names`` under ``root``, downloaded and checked."
    simready = sources["simready"]
    for name in sorted(set(names)):
        pin = sources["tiles"].get(name)
        if pin is None:
            raise KeyError(f"tile {name!r} is not pinned in tooling/twins/sources.yaml (tiles)")
        for ch in CHANNELS:
            if ch in pin:
                url = simready["url"].format(repo=simready["repo"], revision=simready["revision"],
                                             package=pin["package"], file=pin[ch]["file"])
                dest = Path(root) / TILE_SOURCES / pin["package"] / pin[ch]["file"]
                fetched = Path(root) / SIMREADY_TEXTURES.format(package=pin["package"], file=pin[ch]["file"])
                status = download(url, dest, pin[ch]["sha256"], opener, local=fetched)
                print(f"{status:10s} {dest.relative_to(root)}", flush=True)
    return tile_files(root, sources, names)


def recipe_tiles(entries) -> list:
    "The tile materials the recipe entries' pieces are dressed in."
    return sorted({m["tile"] for entry in entries for piece in entry["pieces"]
                   for m in piece.get("materials", {}).values() if m.get("tile")})


# ------------------------------------------------------------------------------------------------
# build
# ------------------------------------------------------------------------------------------------
def materials_of(materials: dict):
    "{slot: furniture.Material} of a recipe piece's (or a material library's) ``{slot: {tile, tile_m, rgb, ...}}``."
    from tooling.twins.furniture import Material

    return {slot: Material(**{k: (tuple(v) if k == "rgb" else v) for k, v in m.items()}) for slot, m in materials.items()}


def build_piece(piece: dict, out_dir: Path, tiles: dict) -> dict:
    "Write one recipe piece to ``out_dir/<name>.usda`` (furniture.write_piece's result)."
    from tooling.twins.furniture import BUILDERS, write_piece

    shape = BUILDERS[piece["builder"]](tuple(piece["size"]), **piece.get("options", {}))
    return write_piece(shape, materials_of(piece.get("materials", {})), Path(out_dir) / f"{piece['name']}.usda", tiles)


def panorama(src, yaw_deg: float, out) -> Path:
    """The panorama ``src`` at :data:`PANORAMA_SIZE` (Lanczos), turned by ``yaw_deg`` (left positive), as a
    quality-:data:`JPEG_QUALITY` JPEG at ``out``."""
    import numpy as np
    from PIL import Image

    im = np.asarray(Image.open(src).convert("RGB").resize(PANORAMA_SIZE, Image.LANCZOS))
    im = np.roll(im, -int(round(float(yaw_deg) / 360.0 * im.shape[1])), axis=1)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(im).save(out, quality=JPEG_QUALITY)
    return out


def build_task(task: str, entry: dict, root, tiles: dict) -> None:
    """Write a twin's furniture, panorama and room proxy under ``root`` from its recipe ``entry`` (the panorama's
    source and the tile textures already fetched)."""
    root, out_dir = Path(root), Path(root) / "twins" / task
    out_dir.mkdir(parents=True, exist_ok=True)
    for piece in entry["pieces"]:
        build_piece(piece, out_dir, tiles)
    proxy = entry.get("room_proxy")
    if proxy:
        from realm.sim.background_usd import panorama_sphere_usd

        texture = root / proxy["texture"]
        if entry.get("panorama"):
            panorama(panorama_source(root, entry["panorama"]["name"]), entry["panorama"].get("yaw_deg", 0.0), texture)
        panorama_sphere_usd(texture, rings=proxy["rings"], segments=proxy["segments"], room=proxy["room"],
                            out=out_dir / "room_proxy.usda")


def prepare(root, tasks=None, recipe=None, sources=None, opener=None) -> list:
    "Fetch and build ``tasks`` (default: every task of the recipe) under ``root``; returns the tasks built."
    recipe, sources = recipe or load_recipe(), sources or load_sources()
    tasks = list(tasks or recipe)
    unknown = [t for t in tasks if t not in recipe]
    if unknown:
        raise KeyError(f"no recipe for {unknown}; tasks: {sorted(recipe)}")
    for name in sorted({recipe[t]["panorama"]["name"] for t in tasks if recipe[t].get("panorama")}):
        fetch_panorama(root, sources, name, opener)
    tiles = fetch_tiles(root, sources, recipe_tiles(recipe[t] for t in tasks), opener)
    for task in tasks:
        build_task(task, recipe[task], root, tiles)
        print(f"built      twins/{task} ({len(recipe[task]['pieces'])} pieces"
              f"{', room proxy' if recipe[task].get('room_proxy') else ''})", flush=True)
    return tasks


# ------------------------------------------------------------------------------------------------
# check
# ------------------------------------------------------------------------------------------------
TEXTURE_REF = re.compile(r"asset inputs:file = @(textures/[^@]+)@")


def outputs(root, recipe: dict, tasks) -> list:
    """Asset-root-relative paths of what ``tasks`` reference: the panorama, the room proxy, every piece and the
    textures the written pieces name."""
    root, out = Path(root), []
    for task in tasks:
        entry = recipe[task]
        if entry.get("room_proxy"):
            out += [entry["room_proxy"]["texture"], f"twins/{task}/room_proxy.usda"]
        for piece in entry["pieces"]:
            rel = f"twins/{task}/{piece['name']}.usda"
            out.append(rel)
            if (root / rel).is_file():
                out += [f"twins/{task}/{ref}" for ref in TEXTURE_REF.findall((root / rel).read_text())]
    return sorted(set(out))


def pixel_diff(a, b):
    "Largest per-channel difference of two images' decoded RGB(A) pixels, None when their sizes or modes differ."
    import numpy as np
    from PIL import Image

    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size != ib.size or ia.mode != ib.mode:
            return None
        return int(np.abs(np.asarray(ia, np.int32) - np.asarray(ib, np.int32)).max())


NATIVE_EXTENT = re.compile(r"realm:native_extent = \(([^)]*)\)")


def native_extent(path):
    "A furniture piece's authored ``realm:native_extent`` (its full size), None when it has none."
    m = NATIVE_EXTENT.search(Path(path).read_text())
    return [float(v) for v in m.group(1).split(",")] if m else None


def compare(root, rel: str, sha256, reference=None, bound: int = PIXEL_BOUND, content=None) -> tuple:
    """(status, detail) of ``root/rel``: against its recorded ``sha256`` (None: not recorded) and, for a USD file,
    its recorded ``content`` hash; or with ``reference`` against ``reference/rel``. "equal"; "same content" (a USD
    file whose prims and values are the recorded or reference ones, written in another order); against a reference
    also "within bound" (an image whose pixels are within ``bound`` of it); else "differs", or "missing"."""
    path = Path(root) / rel
    if not path.is_file():
        return "missing", ""
    ref = Path(reference) / rel if reference else None
    if ref is not None:
        if not ref.is_file():
            return "differs", "not in the reference root"
        sha256 = sha256_file(ref)
    elif sha256 is None:
        return "differs", "no recorded digest (realm/config/twins/derived_assets.json)"
    if sha256_file(path) == sha256:
        return "equal", ""
    if ref is None:
        if path.suffix in (".usda", ".usd") and content is not None:
            try:
                from realm.sim.object_usd import content_sha256

                if content_sha256(path) == content:
                    return "same content", "prims or properties written in another order"
                return "differs", "content differs from what this checkout generates"
            except ImportError:
                return "differs", "bytes differ (no pxr to compare the content)"
        return "differs", "bytes differ" + (" (give --reference to bound the pixels)"
                                            if path.suffix.lower() in IMAGE_SUFFIXES else "")
    if path.suffix.lower() in IMAGE_SUFFIXES:
        diff = pixel_diff(path, ref)
        if diff is None:
            return "differs", "image size or mode differs"
        return ("within bound", f"max abs diff {diff}") if diff <= bound else ("differs", f"max abs diff {diff}")
    if path.suffix in (".usda", ".usd"):
        from realm.sim.object_usd import usd_content

        mine, theirs = usd_content(path), usd_content(ref)
        if mine == theirs:
            return "same content", "prims or properties written in another order"
        changed = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
        return "differs", f"{len(changed)} prim(s) differ, first {changed[0] or 'layer metadata'}"
    return "differs", "bytes differ"


def check(root, tasks, recipe=None, digests=None, reference=None, bound: int = PIXEL_BOUND, content=None) -> list:
    """[(path, status, detail)] for every output of ``tasks`` and every recorded digest of theirs. A furniture
    piece whose size is not the recipe's says so (``native_extent X, configs Y``)."""
    recipe = recipe or load_recipe()
    digests = load_digests() if digests is None else digests
    content = load_content() if content is None else content
    prefixes = tuple(f"twins/{t}/" for t in tasks) + tuple(recipe[t]["room_proxy"]["texture"]
                                                         for t in tasks if recipe[t].get("room_proxy"))
    rels = set(outputs(root, recipe, tasks)) | {r for r in digests if r.startswith(prefixes)}
    sizes = {f"twins/{t}/{p['name']}.usda": [round(float(v), 4) for v in p["size"]]
             for t in tasks for p in recipe[t]["pieces"] if "size" in p}
    rows = []
    for rel in sorted(rels):
        status, detail = compare(root, rel, digests.get(rel), reference, bound, content.get(rel))
        if rel in sizes and (Path(root) / rel).is_file():
            authored = native_extent(Path(root) / rel)
            if authored is not None and [round(v, 4) for v in authored] != sizes[rel]:
                status, detail = "differs", f"native_extent {authored}, configs {sizes[rel]}" + (f"; {detail}" if detail else "")
        rows.append((rel, status, detail))
    return rows


def report(rows) -> bool:
    "Print the per-file table; True when every file is equal, within bound or the same content."
    for rel, status, detail in rows:
        print(f"{status:13s} {rel}" + (f"  ({detail})" if detail else ""))
    counts = {}
    for _, status, _ in rows:
        counts[status] = counts.get(status, 0) + 1
    ok = all(status in PASSING for _, status, _ in rows)
    print(("PASSED -- " if ok else f"FAILED -- {sum(v for k, v in counts.items() if k not in PASSING)} "
           "problem(s): ") + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())) + f" of {len(rows)} file(s)")
    return ok


def record(reference, tasks, recipe=None, path=DIGESTS, content_hash=None) -> dict:
    """Write :data:`DIGESTS` from the outputs of ``tasks`` as they are in ``reference`` (a root this commit
    prepared): every file's SHA-256 and every USD file's content hash (needs pxr)."""
    recipe = recipe or load_recipe()
    files, content = load_digests(path), load_content(path)
    for rel in outputs(reference, recipe, tasks):
        files[rel] = sha256_file(Path(reference) / rel)
        if rel.endswith((".usda", ".usd")):
            if content_hash is None:
                from realm.sim.object_usd import content_sha256 as content_hash
            content[rel] = content_hash(Path(reference) / rel)
    Path(path).write_text(json.dumps({"files": dict(sorted(files.items())), "content": dict(sorted(content.items()))},
                                     indent=1) + "\n")
    return files


def main(argv=None) -> int:
    from realm.assets.catalog import asset_root

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asset-root", default=None, help=f"the asset root to write (default $REALM_ASSET_ROOT = {asset_root()})")
    ap.add_argument("--tasks", nargs="*", default=None, help="twin tasks (default: all ten)")
    ap.add_argument("--check-only", action="store_true", help="only compare what is on disk")
    ap.add_argument("--reference", default=None,
                    help="compare with another asset root instead of the recorded digests (pixels, USD content)")
    ap.add_argument("--bound", type=int, default=PIXEL_BOUND, help=f"pixel bound (default {PIXEL_BOUND})")
    ap.add_argument("--record", action="store_true",
                    help="maintainer: write realm/config/twins/derived_assets.json from --reference instead of checking")
    a = ap.parse_args(argv)
    root = Path(a.asset_root or asset_root()).expanduser().resolve()
    recipe = load_recipe()
    tasks = list(a.tasks or recipe)
    if a.record:
        if not a.reference:
            ap.error("--record needs --reference")
        print(f"recorded {len(record(a.reference, tasks, recipe))} digest(s) in {DIGESTS}")
        return 0
    if not a.check_only:
        prepare(root, tasks, recipe)
    return 0 if report(check(root, tasks, recipe, reference=a.reference, bound=a.bound)) else 1


if __name__ == "__main__":
    sys.exit(main())
