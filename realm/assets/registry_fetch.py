"""Fetch and verify the external assets the object list's rows name (each row's ``source``)."""

from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

from realm.paths import DATA_ROOT as ROOT
from realm.assets.registry import registry
from realm.assets.wrappers import is_built, source_usd
from realm.assets.isaac import BASE, DEFAULT_ASSETS, DEST, KLT_BIN
from realm.assets.isaac import fetch as fetch_isaac
from realm.config.knobs import DebugKnobs

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
IGNORE_PATTERNS = ("*.psd", "*.exr", "*8k*", "*.zip")
PEN_TEXTURE_MAP = {
    "t_stationery_pen_plastic_a01_alb.png": "t_stationery_pen_plastic_a_albedo.png",
    "t_stationery_pen_plastic_a01_nor.png": "t_stationery_pen_plastic_a_normal.png",
    "t_stationery_pen_plastic_a01_orm.png": "t_stationery_pen_plastic_a_orm.png",
    "t_stationery_pen_plastic_a01_rou.png": "t_stationery_pen_plastic_a_rough.png",
}
_POLYHAVEN = "https://dl.polyhaven.org/file/ph-assets/HDRIs"


def _polyhaven_url(stem, fmt="hdr"):
    return f"{_POLYHAVEN}/{fmt}/2k/{stem}_2k.{fmt}"


#: Poly Haven HDRI name -> download URL (2k); a few names are aliases of a numbered release.
POLYHAVEN_HDRIS = {
    **{name: _polyhaven_url(name) for name in (
        "empty_warehouse_01", "empty_workshop", "lythwood_room", "hospital_room", "brown_photostudio_02",
        "aircraft_workshop_01", "art_studio", "garage", "industrial_pipe_and_valve_01", "reading_room",
        "aerodynamics_workshop", "billiard_hall", "hotel_room", "machine_shop_01", "small_hangar_01",
        "tv_studio")},
    "brown_photostudio": _polyhaven_url("brown_photostudio_02"),
    "empty_warehouse": _polyhaven_url("empty_warehouse_01"),
    "home_office": _polyhaven_url("home_office", "exr"),
}
#: The HDRIs fetched and verified for offline runs.
DEFAULT_HDRIS = ("empty_warehouse_01", "empty_workshop", "lythwood_room", "hospital_room", "brown_photostudio_02")
USER_AGENT = {"User-Agent": "realm.sim.bimanual-asset-fetcher/1.0"}
PEN_DIR = "assets/third_party/nvidia_physicalai/pen_plastic_capped_loose"


def _ignored(path_str):
    name = path_str.rsplit("/", 1)[-1].lower()
    return any(fnmatch.fnmatch(name, pat.lower()) for pat in IGNORE_PATTERNS)


def _hf_download_stdlib(repo, folder, dest):
    "Download a folder from a public Hugging Face dataset repository using standard library urllib."
    quoted_folder = urllib.parse.quote(folder, safe="/")
    api_url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{quoted_folder}?recursive=true"
    with urllib.request.urlopen(urllib.request.Request(api_url, headers=USER_AGENT), timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    files = [it["path"] for it in items if it.get("type") == "file" and not _ignored(it["path"])]

    def _get_one(rel_path):
        out = dest / rel_path
        if out.exists() and out.stat().st_size > 0:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(rel_path, safe='/')}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=60) as src:
            out.write_bytes(src.read())

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(_get_one, files))


def fetch_hf_folder(url):
    "Download a https://huggingface.co/datasets/<repo>/tree/main/<folder> URL into assets/third_party/hf/. Returns True on success."
    rest = url[len("https://huggingface.co/datasets/"):]
    if "/tree/main/" not in rest:
        return False
    repo = "/".join(rest.split("/")[:2])
    folder = urllib.parse.unquote(rest.split("/tree/main/", 1)[1])
    dest = ROOT / "assets/third_party/hf" / repo.replace("/", "__")
    target = dest / folder
    if target.exists() and any(target.rglob("*.usd*")):
        return True
    print(f"Fetching HF dataset {repo} :: {folder} ...", flush=True)
    if snapshot_download is not None:
        snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{folder}/**", "LICENSE*", "LICENSING*"],
                          ignore_patterns=list(IGNORE_PATTERNS), local_dir=dest)
    else:
        _hf_download_stdlib(repo, folder, dest)
    print(f"got {repo} {folder}", flush=True)
    return True


def prepare_pen_textures():
    "Populate assets/third_party/nvidia_physicalai/pen_plastic_capped_loose/Textures/ from stationery_pen_plastic_a01."
    pen_dir = ROOT / PEN_DIR
    if not pen_textures_apply():
        return
    tex_dir = pen_dir / "Textures"
    if all((tex_dir / dst).exists() for dst in PEN_TEXTURE_MAP.values()):
        return
    hf_url = "https://huggingface.co/datasets/nvidia/simready-assets/tree/main/stationery_pen_plastic_a01"
    fetch_hf_folder(hf_url)
    src_dir = ROOT / "assets/third_party/hf/nvidia__simready-assets/stationery_pen_plastic_a01/simready_usd/Textures"
    if not src_dir.exists():
        return
    tex_dir.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in PEN_TEXTURE_MAP.items():
        s, d = src_dir / src_name, tex_dir / dst_name
        if s.exists() and not d.exists():
            shutil.copy2(s, d)


def fetch_url_or_path(u):
    "Fetch one row ``source`` (a Hugging Face folder URL, an Isaac release URL or a local path). Returns (ok, error_msg)."
    u = str(u).strip()
    if not u or u == "nan":
        return False, "empty"
    try:
        if u.startswith("https://huggingface.co/datasets/"):
            ok = fetch_hf_folder(u)
            if "stationery_pen_plastic_a01" in u:
                prepare_pen_textures()
            return ok, None if ok else u
        if u.startswith("https://omniverse-content-production.s3"):

            fetch_isaac(u[len(BASE):] if u.startswith(BASE) else u.split("/Assets/Isaac/5.1/", 1)[-1])
            return True, None
        src = Path(u) if Path(u).is_absolute() else (ROOT / u)
        if "pen_plastic_capped_loose" in str(src):
            prepare_pen_textures()
        if KLT_BIN in str(src) and not src.exists():

            fetch_isaac(KLT_BIN)
        if src.exists():
            if ROOT not in src.resolve().parents:
                dest = ROOT / "assets/third_party/local" / src.parent.name / src.name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    (shutil.copytree if src.is_dir() else shutil.copy2)(src, dest)
            return True, None
        return False, f"{u} (not found)"
    except Exception as e:  # noqa: BLE001
        return False, f"{u} ({e.__class__.__name__}: {str(e)[:80]})"


def _fetchable(row) -> bool:
    "Whether ``row``'s wrapper is built from a downloaded or local source (not a REALM prop, not its own file)."
    return is_built(row) and not row.get("procedural")


def ensure_object_asset(key, row=None):
    "Ensure the source files object-list row ``key`` is built from are present on disk."
    row = row or {}
    if not DebugKnobs.from_env().auto_download or not _fetchable(row):
        return
    src_url = row["source"]
    if src_url.startswith("https://") and source_usd(src_url, ROOT) is not None:
        return
    fetch_url_or_path(src_url)    # a local path: copies it in, fetches the KLT bin, prepares the pen textures


def ensure_room_asset(room_usd_path):
    "Ensure an Isaac Sim room USD and its referenced materials/textures exist under assets/third_party/isaac/."
    p = Path(room_usd_path)
    if p.exists() or not DebugKnobs.from_env().auto_download:
        return p

    try:
        rel = str(p.resolve().relative_to(DEST.resolve()))
    except ValueError:
        rel = str(p).split("assets/third_party/isaac/", 1)[-1]
    return fetch_isaac(rel)


#: Folders searched for ``hdri:NAME`` and the dome-light image types; ``droid_hdri``: per-task 8-bit equirect PNGs.
HDRI_FOLDERS = ("polyhaven", "robolab_hdri", "droid_hdri")
HDRI_SUFFIXES = (".hdr", ".exr", ".png", ".jpg")


def find_hdri(name):
    "First HDRI / panorama whose file name starts with ``name`` under the HDRI folders, else None."
    for d in HDRI_FOLDERS:
        hits = sorted(p for p in (ROOT / "assets" / "third_party" / d).glob(f"{name}*") if p.suffix in HDRI_SUFFIXES)
        if hits:
            return hits[0]
    return None


def ensure_hdri_asset(name):
    "Ensure an HDRI named `name` (Poly Haven, with or without _2k/_4k suffix, or an installed panorama) exists under assets/third_party/."
    hit = find_hdri(name)
    if hit is not None:
        return hit
    if not DebugKnobs.from_env().auto_download:
        return None
    stem = name
    for suf in ("_2k", "_4k"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    url = POLYHAVEN_HDRIS.get(stem) or _polyhaven_url(stem)
    out = ROOT / "assets/third_party/polyhaven" / url.rsplit("/", 1)[-1]
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading HDRI {name} -> {out.relative_to(ROOT)} ...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=60) as resp:
        out.write_bytes(resp.read())
    return out


#: The object-list rows a release tree's plans can draw, written by the cut (``tooling/release/cut_droid.py``);
#: a tree with the shared engine has no such file and checks every row.
DRAWABLE_ROWS = Path(__file__).resolve().parents[1] / "config/objects/drawable_rows.json"


def drawable_rows() -> frozenset:
    "The object-list keys this release tree's plans can draw (:data:`DRAWABLE_ROWS`)."
    if not DRAWABLE_ROWS.is_file():
        raise FileNotFoundError(f"{DRAWABLE_ROWS}: a tree without the shared engine lists its drawable rows here")
    return frozenset(json.loads(DRAWABLE_ROWS.read_text())["rows"])


def rows_in_scope() -> dict:
    """The object-list rows this tree fetches and checks: every row, or on a release tree (no shared engine) the rows
    its plans can draw (:data:`DRAWABLE_ROWS`, written by the cut)."""
    from realm.robots.registry import has_shared_engine

    rows = registry()
    if not has_shared_engine():
        rows = {key: entry for key, entry in rows.items() if key in drawable_rows()}
    return rows


def isaac_in_scope(rooms=True) -> tuple:
    """The Isaac release assets this tree fetches and checks (each with the files it references): on a tree with the
    shared engine :data:`realm.assets.isaac.DEFAULT_ASSETS` (unchanged); on a release tree the ones its plans can draw,
    the ``isaac`` list of :data:`DRAWABLE_ROWS` (written by the cut from the V-BG rooms and the drawable rows'
    sources). ``rooms=False``: without the V-BG rooms (``--no-rooms``)."""
    from realm.robots.registry import has_shared_engine

    scope = tuple(DEFAULT_ASSETS) if has_shared_engine() else tuple(json.loads(DRAWABLE_ROWS.read_text())["isaac"])
    return scope if rooms else tuple(rel for rel in scope if not rel.startswith("Isaac/Environments/"))


def pen_textures_apply(root=None) -> bool:
    "Whether the tree stages the pen package whose textures :func:`prepare_pen_textures` fills (fetch and check alike)."
    return (Path(root or ROOT) / PEN_DIR).exists()


def fetch_sources(rows: dict, pen: bool, isaac=DEFAULT_ASSETS, hdri=True, nucleus=None) -> list:
    """What the documented install downloads, as ``{kind, name, url}``: :func:`main` (no ``--only``) fetches each
    fetchable row's ``source`` that is not a repo path, the pen textures' SimReady package (when ``pen``), the Isaac
    assets ``isaac`` (:func:`isaac_in_scope`; each with the files it references) and the default HDRIs; and the
    Nucleus mirror (``realm.assets.nucleus``) fetches ``nucleus``, one entry per file of its closure. The licence gate
    of the cut (``tooling/release/cut_gates.py``) reads this list, so every download has a provenance row."""
    out = [dict(kind="object", name=key, url=row["source"]) for key, row in sorted(rows.items())
           if _fetchable(row) and str(row.get("source", "")).startswith("https://")]
    if pen:
        out.append(dict(kind="pen", name="stationery_pen_plastic_a01",
                        url="https://huggingface.co/datasets/nvidia/simready-assets/tree/main/stationery_pen_plastic_a01"))
    out += [dict(kind="isaac", name=rel, url=BASE + rel) for rel in isaac]
    if hdri:
        out += [dict(kind="hdri", name=name, url=POLYHAVEN_HDRIS.get(name) or _polyhaven_url(name)) for name in DEFAULT_HDRIS]
    out += [dict(kind="nucleus", name=rel, url=f"ISAAC_NUCLEUS_DIR/{rel}") for rel in sorted(nucleus or ())]
    return out


def verify_offline_assets(check_rooms=True, check_hdri=True):
    "Verify that all robot USDs, object wrappers + their referenced source USDs, rooms, and HDRIs exist locally."
    import gzip
    import hashlib

    missing = []
    from realm.robots.definition import expand_asset_path
    from realm.robots.registry import has_shared_engine, shared_profiles

    rows = rows_in_scope()
    for key, entry in rows.items():
        if is_built(entry):  # built from its source at scene build (realm.assets.wrappers)
            if not entry.get("procedural") and source_usd(entry["source"], ROOT) is None:
                missing.append(f"{key}: source {entry['source']}")
            continue
        path = Path(expand_asset_path(entry["usd"]))
        if not path.is_file():
            missing.append(f"{key}: {path}")
        elif entry.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            missing.append(f"{key}: SHA-256 mismatch")
    for name, factory in (shared_profiles() if has_shared_engine() else {}).items():
        if not Path(factory().usd_path).is_file():
            missing.append(f"{name}: missing robot USD")
    if check_rooms:
        from realm.sim.rooms import ROOMS

        missing.extend(str(room["usd"]) for room in ROOMS.values() if not room["usd"].is_file())
    if has_shared_engine():  # the G1 robot files are the shared engine's; a DROID-only tree carries neither
        for rob in ("assets/robots/g1/g1d.usd", "assets/robots/g1/g1s.usd"):
            if not (ROOT / rob).exists():
                missing.append(rob)
        unitree = ROOT / "assets/robots/unitree"
        source = json.loads((unitree / "SOURCE.json").read_text())
        official = unitree / source["member"].rsplit("/", 1)[-1]
        if not official.exists():
            missing.append(str(official.relative_to(ROOT)))
        elif hashlib.sha256(official.read_bytes()).hexdigest() != source["sha256"]:
            missing.append(f"{official.relative_to(ROOT)} (sha256 differs from SOURCE.json)")
    for dst in PEN_TEXTURE_MAP.values() if pen_textures_apply() else ():
        p = ROOT / PEN_DIR / "Textures" / dst
        if not p.exists():
            missing.append(str(p.relative_to(ROOT)))
    manifest_gz = ROOT / "assets/isaac_env_manifest.json.gz"
    if manifest_gz.exists():
        manifest = json.loads(gzip.decompress(manifest_gz.read_bytes()).decode("utf-8"))
        keys = list(manifest.keys()) if check_rooms else [KLT_BIN]
        if not has_shared_engine():  # a release tree checks the Isaac assets its plans can draw
            keys = [k for k in keys if k in isaac_in_scope(check_rooms)]
        for k in keys:
            for rel in manifest.get(k, ()):
                p = ROOT / "assets/third_party/isaac" / rel
                if not p.exists():
                    missing.append(f"assets/third_party/isaac/{rel}")
    if check_hdri:
        for name in DEFAULT_HDRIS:
            hits = [p for d in ("polyhaven", "robolab_hdri") for p in (ROOT / "assets/third_party" / d).glob(f"{name}*")
                    if p.suffix in (".hdr", ".exr")]
            if not hits:
                missing.append(f"assets/third_party/polyhaven/{name}_2k.hdr")
    return missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-rooms", action="store_true", help="Skip downloading the 4 Isaac Sim room environments.")
    ap.add_argument("--no-hdri", action="store_true", help="Skip downloading Poly Haven HDRIs.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify that all assets are present on disk.")
    ap.add_argument("--only", nargs="*", default=None, help="Only fetch specific object-list rows (e.g. food_produce_apple_b01).")
    a = ap.parse_args()

    if a.verify_only:
        missing = verify_offline_assets(check_rooms=not a.no_rooms, check_hdri=not a.no_hdri)
        if missing:
            print(f"MISSING {len(missing)} asset file(s):", *missing[:25], sep="\n  ", file=sys.stderr)
            sys.exit(1)
        print("All robot, object, room, and HDRI assets verified present for offline use.")
        return

    urls = {row["source"] for key, row in rows_in_scope().items()
            if _fetchable(row) and (not a.only or key in a.only)}

    # a source the asset check and the scene build already resolve (e.g. a SimReady package the catalogue fetch
    # installed) is not downloaded a second time
    todo = sorted(u for u in urls if not (u.startswith("https://") and source_usd(u, ROOT) is not None))
    ok, skipped = 0, []
    for u in todo:
        success, err = fetch_url_or_path(u)
        if success:
            ok += 1
        elif err:
            skipped.append(err)

    if not a.only:
        prepare_pen_textures()

        for rel in isaac_in_scope(rooms=not a.no_rooms):
            fetch_isaac(rel)
        if not a.no_hdri:
            for name in DEFAULT_HDRIS:
                ensure_hdri_asset(name)

    print(f"fetched {ok}/{len(todo)}; skipped {len(skipped)}:", *skipped, sep="\n  ")
    if not a.only:
        missing = verify_offline_assets(check_rooms=not a.no_rooms, check_hdri=not a.no_hdri)
        if missing:
            print(f"WARNING: {len(missing)} asset file(s) still missing:", *missing[:20], sep="\n  ", file=sys.stderr)
            sys.exit(1)
        print("Verified: all robot, object, room, and HDRI assets are ready for offline execution.")


if __name__ == "__main__":
    main()
