"""The object list, host-only, so ``realm.assets`` never imports environments."""

from __future__ import annotations

from functools import lru_cache

from realm.assets.wrappers import REGISTRY_FILE
from realm.config.io import load_yaml


@lru_cache(maxsize=1)
def registry():
    "The object list, ``{row key: row}``: ``realm.assets.wrappers.REGISTRY_FILE``."
    return load_yaml(REGISTRY_FILE.read_text())
