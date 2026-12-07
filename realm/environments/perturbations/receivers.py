"""Semantic and measured-opening rules for newly sampled placement receivers."""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

from realm.assets import semantics
from realm.config.io import load_yaml
from realm.config.shared import RECEIVER_MAX_DIM
from realm.environments.resting import PROFILES_PATH, CONTAINER_SCALE_MARGIN

INSIDE_CATEGORIES = frozenset(("bowl", "box", "basket", "cup", "mug", "glass", "wineglass", "goblet",
                               "paper_cup", "coffee_cup", "teacup", "tray", "frying_pan", "saucepot"))
ON_CATEGORIES = frozenset(("plate", "tray", "cutting_board", "box", "cube", "toy_cube", "block"))


@lru_cache(maxsize=1)
def measured_containers():
    return load_yaml(PROFILES_PATH.read_text())["containers"]


def support_orientation(entry, relation):
    """xyzw quaternion laying an ``on`` support on its broad face; extents stay in the asset frame."""
    if relation == "on":
        thin = min(range(3), key=lambda axis: entry.extent[axis])
        half = sqrt(.5)
        if thin == 0:
            return [0.0, half, 0.0, half]
        if thin == 1:
            return [half, 0.0, 0.0, half]
    return [0.0, 0.0, 0.0, 1.0]


def allowed(package, category, relation, *, max_dim=None):
    """NVIDIA by Q-codes (``inside`` also needs a basin open at the scale cap), others by category; no fallback."""
    if package in semantics.inventory()["packages"]:
        if not semantics.receiver_category(package, relation):
            return False
        if relation == "inside" and max_dim is not None:
            profile = measured_containers().get(package)
            if not profile:
                return False
            scale = min(1.0, RECEIVER_MAX_DIM / max_dim)
            return scale >= profile["open_above_scale"] * CONTAINER_SCALE_MARGIN
        return True
    return category in (INSIDE_CATEGORIES if relation == "inside" else ON_CATEGORIES)
