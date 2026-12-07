"""Shipped NVIDIA categories and the reviewed DROID domain crosswalk (host only); not a geometry catalogue."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

from realm.assets.registry import registry
from realm.config.io import load_yaml

OBJECTS = Path(__file__).resolve().parents[1] / "config" / "objects"
SEMANTICS_PATH = OBJECTS / "simready_semantics.yaml"
SPLIT_PATH = OBJECTS / "simready_droid_split.yaml"
IN_DOMAIN, OUT_OF_DOMAIN, UNLISTED = "in_domain", "out_of_domain", "unlisted"
#: Non-NVIDIA category labels spelled differently from the shipped Wikidata label of the same thing.
EXTERNAL_LABEL_ALIASES = {"water glass": "drinking glass", "cellulose tape": "adhesive tape"}


@lru_cache(maxsize=1)
def inventory():
    return load_yaml(SEMANTICS_PATH.read_text())


@lru_cache(maxsize=1)
def split():
    return load_yaml(SPLIT_PATH.read_text())


@lru_cache(maxsize=1)
def in_domain_codes():
    return frozenset(q for g in split()["groups"] for q in g["qcodes"] + g["neighbour_qcodes"])


def package_codes(package):
    row = inventory()["packages"].get(package, {})
    # Conflicting old/new authored metadata is retained; an in-domain interpretation wins.
    return frozenset(row.get("qcodes", ())) | frozenset(row.get("central_qcodes", ()))


def package_domain(package):
    codes = package_codes(package)
    if codes & in_domain_codes():
        return IN_DOMAIN
    if not codes or codes & set(split()["ambiguous_qcodes"]):
        return UNLISTED
    return OUT_OF_DOMAIN


def registry_package(key, record=None):
    "The SimReady package object-list row ``key`` wraps whole (its ``package``), else None."
    if record is None:
        record = registry().get(key, {})
    return record.get("package")


def familiar_external_category(category):
    """Apply the expanded split to exact non-NVIDIA category names too."""
    label = (category or "").replace("_", " ").lower()
    label = EXTERNAL_LABEL_ALIASES.get(label, label)
    return any(q in in_domain_codes() and row["label"].lower() == label
               for q, row in inventory()["categories"].items())


def object_package(obj):
    """Package behind a DROID catalogue object or registry wrapper; primitives have none."""
    if obj.asset:
        return obj.asset
    path = obj.usd_path or ""
    match = re.search(r"assets/objects/([^/]+)/model\.usda$", path)
    if match:
        return registry_package(match[1])
    match = re.search(r"/simready/([^/]+)/", path)
    return match[1] if match else None


def receiver_category(package, relation):
    """Semantic permission only; geometry/opening checks are separate."""
    codes = package_codes(package)
    allowed = set(split()["receivers"][relation])
    return bool(codes & allowed)
