"""Snapshot NVIDIA's category export, supplementing unindexed packages from shipped USD metadata.

Network access and OpenUSD are needed only by this offline tool. Runtime planners read the
checked-in snapshot. No meshes, textures or simulator are loaded. Source files are cached outside Git.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import yaml

REPO = "nvidia/simready-assets"
CENTRAL = "https://nvidia-simready-central.hf.space"


def download(url, path):
    if not path.exists():
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "REALM-SimReady-inventory/1.0 (research metadata)"})
                with urlopen(request, timeout=90) as response:
                    body = response.read()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    return path


def read_metadata(path):
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(path))
    if layer is None:
        raise ValueError(f"Cannot read {path}")
    metadata = dict(layer.customLayerData.get("SimReady_Metadata", {}))
    codes = set(re.findall(r"\bQ[1-9][0-9]*\b", str(metadata.get("qcode", ""))))
    labels = set()
    for prim in layer.rootPrims:
        for attr in prim.attributes:
            if "wikidata_qcode" in attr.name:
                codes.update(re.findall(r"\bQ[1-9][0-9]*\b", str(attr.default)))
            if "wikidata_class" in attr.name and attr.default:
                value = attr.default
                labels.update([value] if isinstance(value, str) else list(value))
    return {
        "qcodes": sorted(codes),
        "authored_category": str(metadata.get("category", "")) or None,
        "authored_labels": sorted(str(v) for v in labels),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build(cache, output, local_root=None, workers=8):
    export = json.loads(download(f"{CENTRAL}/install_categories.json", cache / "install_categories.json").read_text())
    hierarchy = json.loads(download(f"{CENTRAL}/wikidata_hierarchy.json", cache / "hierarchy.json").read_text())
    info = json.loads(download(f"https://huggingface.co/api/datasets/{REPO}", cache / "repository.json").read_text())
    revision = info["sha"]
    packages = []
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}?recursive=false&limit=1000"
    page = 0
    while url:
        page += 1
        target = cache / f"listing-{page}.json"
        headers = cache / f"listing-{page}.headers.json"
        if not target.exists():
            with urlopen(url, timeout=90) as response:
                target.write_bytes(response.read())
                headers.write_text(json.dumps(dict(response.headers)))
        packages.extend(e["path"] for e in json.loads(target.read_text()) if e["type"] == "directory")
        head = {k.lower(): v for k, v in json.loads(headers.read_text()).items()}
        match = re.search(r'<([^>]+)>; rel="next"', head.get("link", ""))
        url = match.group(1) if match else None
    indexed = {v["asset_path"]: v for v in export["assets"].values() if v["repository"] == REPO}
    categories = {k: {"label": v["label"], "path": "/".join(p["label"] for p in v["path"][:-1])}
                  for k, v in hierarchy["qcodes"].items() if re.fullmatch(r"Q[1-9][0-9]*", k)}

    def package_record(package):
        record = indexed.get(package, {})
        row = {"qcodes": record.get("qcodes", []), "category_path": record.get("category_path"),
               "source": "central", "revision": record.get("revision")}
        # Use locally available authored metadata as well: current artist metadata and the old
        # semantic labels can disagree. Preserve their union; the domain rule is conservative.
        local = local_root / package if local_root else None
        if local is not None and not local.is_dir():
            local = None
        if row["qcodes"] and not (local and local.is_dir()):
            return package, row
        base = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{quote(package)}"
        manifest_name = ".metadata/com.nvidia.simready.root_usds.json"
        manifest = (local / manifest_name) if local and (local / manifest_name).exists() else download(
            f"{base}/{manifest_name}", cache / package / manifest_name)
        roots = json.loads(manifest.read_text())["entries"]
        codes, facts = set(), []
        for root in roots:
            path = local / root if local and (local / root).exists() else download(
                f"{base}/{quote(root)}", cache / package / root)
            fact = read_metadata(path)
            codes.update(fact["qcodes"])
            facts.append(dict(root_usd=root, **fact))
        row.update(qcodes=sorted(codes), source="shipped_usd", revision=revision if not local else None,
                   roots=facts)
        if local:
            row["local_metadata"] = True  # content hashes identify these bytes, not the latest HF revision
        if record.get("qcodes") and set(record["qcodes"]) != codes:
            row["central_qcodes"] = record["qcodes"]
        return package, row

    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, (package, record) in enumerate(executor.map(package_record, sorted(packages)), 1):
            rows[package] = record
            if i % 200 == 0:
                print(f"{i}/{len(packages)} packages", flush=True)
    missing_codes = set()
    for package, row in rows.items():
        for code in row["qcodes"]:
            if code not in categories:
                # The shipped category is still useful when Central has not indexed this code.
                labels = [r["authored_category"] for r in row.get("roots", []) if r["authored_category"]]
                categories[code] = {"label": labels[0] if len(set(labels)) == 1 else code, "path": None}
                missing_codes.add(code)
    # Newly shipped identities may not be in Central's older hierarchy. Resolve the label of
    # that same ID, never infer a replacement ID from an asset name or a language model.
    if missing_codes:
        ids = "|".join(sorted(missing_codes))
        labels_path = cache / ("wikidata-" + hashlib.sha256(ids.encode()).hexdigest()[:16] + ".json")
        response = json.loads(download("https://www.wikidata.org/w/api.php?action=wbgetentities"
                                       "&props=labels%7Cdescriptions%7Cinfo&languages=en&format=json&ids="
                                       + quote(ids), labels_path).read_text())
        for code, entity in response.get("entities", {}).items():
            label = entity.get("labels", {}).get("en", {}).get("value")
            if label:
                categories[code].update(label=label, label_source="wikidata",
                                        wikidata_revision=entity.get("lastrevid"))
    data = {
        "schema_version": 1,
        "source": {"repository": REPO, "listing_revision": revision,
                   "central_run": export["provenance"]["run_id"],
                   "central_generated_at": export["generated_at"],
                   "install_categories_sha256": hashlib.sha256((cache / "install_categories.json").read_bytes()).hexdigest(),
                   "hierarchy_sha256": hashlib.sha256((cache / "hierarchy.json").read_bytes()).hexdigest()},
        "categories": dict(sorted(categories.items())),
        "packages": rows,
    }
    output.write_text("# NVIDIA category IDs and authored semantics; generated by tooling/catalog/import_simready_semantics.py.\n"
                      + yaml.safe_dump(data, sort_keys=False, width=110))
    print(f"Wrote {len(rows)} packages, {len(categories)} category definitions to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("realm/config/objects/simready_semantics.yaml"))
    parser.add_argument("--local-root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    build(args.cache, args.output, args.local_root, args.workers)
