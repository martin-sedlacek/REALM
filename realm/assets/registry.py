"""The object list and stand-in shapes, host-only, so ``realm.assets`` never imports environments."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from realm.assets.wrappers import REGISTRY_FILE
from realm.config.io import load_yaml

#: Placeholder primitive per object category (``containers`` -> open box, ``flat`` and upright ``round`` ->
#: cylinder, else cube); see ``stand_in_shape``.
STAND_IN_SHAPES = Path(__file__).resolve().parents[1] / "config/objects/stand_in_shapes.yaml"


@lru_cache(maxsize=1)
def registry():
    "The object list, ``{row key: row}``: ``realm.assets.wrappers.REGISTRY_FILE``."
    return load_yaml(REGISTRY_FILE.read_text())


@lru_cache(maxsize=1)
def stand_in_categories():
    "``{containers, flat, round}`` -> frozenset of categories, from ``STAND_IN_SHAPES``."
    table = load_yaml(STAND_IN_SHAPES.read_text())
    return {kind: frozenset(table[kind]) for kind in ("containers", "flat", "round")}


def stand_in_shape(asset, category, bbox, categories=None):
    """Primitive for ``asset``: "OpenBox", "Cylinder", "Cube" or its ``primitive_type``; ``round`` is a cylinder only
when x and y are within 30 % of the larger."""
    categories = stand_in_categories() if categories is None else categories
    if asset["source"] == "generated":
        return "OpenBox"
    if asset["source"] == "primitive":
        return asset.get("primitive_type", "Cube")
    if category in categories["containers"]:
        return "OpenBox"
    if category in categories["flat"]:
        return "Cylinder"
    if category in categories["round"] and abs(bbox[0] - bbox[1]) < 0.3 * max(bbox[:2]):
        return "Cylinder"
    return "Cube"
