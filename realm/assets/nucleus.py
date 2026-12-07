"""Mirror the DROID Nucleus USD dependency closure before entering an offline GPU node."""

from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import urllib.parse
import urllib.request
from pathlib import Path

TARGET = "Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
#: The closure :func:`mirror` downloads for :data:`TARGET` ({relative path: sha256}), committed so the release's
#: licence gate can require a provenance row per downloaded file; ``--write-closure`` rewrites it from a mirror.
CLOSURE = Path(__file__).resolve().parents[1] / "config/robots/droid_nucleus_closure.json"


def closure(path=CLOSURE) -> dict:
    "{relative path: sha256} of the committed closure (:data:`CLOSURE`)."
    return json.loads(Path(path).read_text())["files"]


def write_closure(root, path=CLOSURE) -> dict:
    "Rewrite :data:`CLOSURE` from the ``manifest.json`` of a mirror under ``root``; returns the files."
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    data = json.loads(Path(path).read_text()) if Path(path).is_file() else {}
    data.update(target=manifest["target"], files=dict(sorted(manifest["files"].items())))
    Path(path).write_text(json.dumps(data, indent=1) + "\n")
    return data["files"]


def dependencies(path):
    from pxr import Sdf

    from realm.assets.isaac import BUILTIN_MDL, UDIM_TILE, USD_SUFFIXES, layer_dependencies, mdl_dependencies

    found = set()
    if path.suffix in USD_SUFFIXES:
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise ValueError(f"cannot parse {path}")
        found = layer_dependencies(layer, Sdf)
    elif path.suffix == ".mdl":
        found = mdl_dependencies(path.read_text(errors="replace"))
    # Internal (same-layer) arcs report an empty asset path.
    return sorted(value.replace("<UDIM>", UDIM_TILE) for value in found
                  if value and posixpath.basename(value) not in BUILTIN_MDL)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mirror(base_url, root, target=TARGET):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    todo, seen = [target], {}
    while todo:
        relative = posixpath.normpath(todo.pop())
        if relative.startswith(("../", "/")):
            raise ValueError(f"asset dependency escapes mirror root: {relative}")
        if relative in seen:
            continue
        path = root / relative
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = base_url.rstrip("/") + "/" + urllib.parse.quote(relative)
            with urllib.request.urlopen(url, timeout=60) as response:
                payload = response.read()
            temporary = path.with_name(path.name + ".download")
            temporary.write_bytes(payload)
            temporary.replace(path)
        seen[relative] = _sha256(path)
        for dependency in dependencies(path):
            if "://" in dependency:
                prefix = base_url.rstrip("/") + "/"
                if not dependency.startswith(prefix):
                    raise ValueError(f"external dependency needs an explicit mirror: {dependency}")
                todo.append(urllib.parse.unquote(dependency[len(prefix):]))
            else:
                todo.append(posixpath.normpath(posixpath.join(posixpath.dirname(relative), dependency)))
    manifest = dict(base_url=base_url, target=target, files=dict(sorted(seen.items())))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(root):
    root = Path(root)
    path = root / "manifest.json"
    if not path.is_file():
        return [str(path)]
    manifest = json.loads(path.read_text())
    if manifest.get("target") not in manifest.get("files", {}):
        return ["manifest has no target asset"]
    return [name for name, sha in manifest["files"].items()
            if not (root / name).is_file() or _sha256(root / name) != sha]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--base-url", help="asset-release root containing Isaac/ and NVIDIA/")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--write-closure", action="store_true",
                        help="rewrite realm/config/robots/droid_nucleus_closure.json from the mirror under --root")
    args = parser.parse_args()
    if args.write_closure:
        print(f"{len(write_closure(args.root))} files -> {CLOSURE}", flush=True)
    elif args.verify_only:
        missing = verify(args.root)
        if missing:
            raise SystemExit(f"DROID asset mirror missing or changed: {missing[:20]}")
    else:
        base = args.base_url
        if base is None:
            from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

            base = ISAAC_NUCLEUS_DIR.rsplit("/Isaac", 1)[0]
        result = mirror(base, args.root)
        print(f"Mirrored {len(result['files'])} DROID asset files", flush=True)


if __name__ == "__main__":
    main()
