"""The REALM object catalogue: REALM categories -> NVIDIA SimReady packages (host-importable: yaml + numpy).

``extent``: world-aligned AABB size [m] of the root prim at scale 1 over the ``default`` + ``render`` purposes;
``origin_offset``: AABB centre in the asset frame at scale 1 (prim origin = ``position - origin_offset * scale``).
Draws: one ``rng.choice(len(candidates), size=k, replace=False)`` over the package-sorted filtered entries, so
changing the catalogue changes the draws.
"""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator, Optional

import numpy as np
import yaml

from realm.config.io import load_yaml
from realm.config.shared import DISTRACTOR_MAX_DIM, RECEIVER_MAX_DIM
from realm.paths import SIMREADY_SUBDIR, Paths, asset_root_of  # noqa: F401 (SIMREADY_SUBDIR: this module's name)

log = logging.getLogger(__name__)

REPO_ID = "nvidia/simready-assets"
LICENSE = "CC-BY-4.0"
SCHEMA_VERSION = 1

ASSET_ROOT_ENV = "REALM_ASSET_ROOT"
DEFAULT_ASSET_ROOT = "/data/realm_assets"
REPO_ENV = "REALM_REPO"

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CATALOG_PATH = os.path.join(_REPO_ROOT, "realm", "config", "objects", "simready_catalog.yaml")

# `distractor` / `receiver` tags only where the planner's rescale to DISTRACTOR_MAX_DIM / RECEIVER_MAX_DIM
# keeps at least this fraction of the native size (a 0.6 m box shrunk to 0.12 m no longer reads as a box).
DISTRACTOR_MIN_SCALE = 0.33
RECEIVER_MIN_SCALE = 0.25
DISTRACTOR_NATIVE_CEILING = DISTRACTOR_MAX_DIM / DISTRACTOR_MIN_SCALE   # ~0.364 m
RECEIVER_NATIVE_CEILING = RECEIVER_MAX_DIM / RECEIVER_MIN_SCALE         # 0.74 m
GRIPPER_OPENING = 0.085       # Robotiq 2F-85: an object is `graspable` if its smallest extent fits
# The `graspable` TAG threshold; not the planner's VSB-NOBJ cap (config/shared.py GRASPABLE_MAX_DIM, 0.15).
GRASPABLE_TAG_MAX_DIM = 0.30
GRASPABLE_MAX_MASS_KG = 2.0

TAGS = (
    "graspable",    # smallest extent <= GRIPPER_OPENING, largest <= GRASPABLE_TAG_MAX_DIM, mass <= 2 kg if known
    "small",        # largest extent <= DISTRACTOR_MAX_DIM without any rescale
    "distractor",   # V-SC candidate: tabletop object, largest extent <= DISTRACTOR_NATIVE_CEILING
    "receiver",     # SB-VRB candidate: open-top container category, largest extent <= RECEIVER_NATIVE_CEILING
    "surface",      # stage furniture with a usable top (desk, table, workbench)
    "large",        # largest extent > DISTRACTOR_NATIVE_CEILING and not a surface
    "multi_body",   # more than one PhysicsRigidBodyAPI body (bottle + cap, ...)
    "pinned",       # was referenced by a task of the removed desk suite (provenance only; no planner effect)
)

# The catalogue's broad receiver tags. SB-VRB additionally checks shipped semantic identities,
# measured openings and the new task's relation (environments/perturbations/receivers.py).
RECEIVER_TAG_CATEGORIES = ("bowl", "box", "tray", "plate", "cup", "mug", "glass", "wineglass", "jug", "basket", "bin")
SURFACE_CATEGORIES = ("desk", "table", "workbench", "counter")

# Every REALM category the catalogue may use; keep in sync with simready_catalog.yaml (tests pin it).
REALM_CATEGORIES = [
    "bowl", "mug", "cup", "glass", "wineglass", "plate", "tray", "jug", "kettle", "teapot", "thermos",
    "spoon", "fork", "knife", "cutting_board",
    "bottle_of_water", "bottle", "can", "jar", "box", "bag_of_chips", "chocolate", "milk",
    "yogurt", "juice_box", "cereal", "condiment",
    "banana", "apple", "orange", "lemon", "lime", "tomato", "potato", "pear", "peach", "mango",
    "avocado", "kiwi", "tangerine", "onion", "garlic", "cucumber", "carrot", "bell_pepper",
    "mushroom", "eggplant", "strawberry", "grape",
    "bread", "bagel", "croissant", "donut", "cupcake", "granola_bar", "waffle", "egg", "cheese",
    "book", "sponge", "towel", "candle", "keyboard", "mouse", "eyeglasses", "soap_dispenser",
    "bar_soap", "spray_bottle", "wipes", "brush", "paper_towel", "sugar_packet", "light_bulb",
    "toaster", "inhaler", "bandage", "disinfectant", "bin",
    "hammer", "pliers", "wrench", "screwdriver", "ratchet", "socket", "hex_key",
    "desk", "table", "workbench", "counter",
]


# Instruction noun per category where it is not the category with spaces; the USD `label` is NOT a noun.
CATEGORY_NOUNS = {
    "bag_of_chips": "bag of chips",
    "bottle_of_water": "water bottle",
    "juice_box": "juice box",
    "granola_bar": "granola bar",
    "soap_dispenser": "soap dispenser",
    "spray_bottle": "spray bottle",
    "paper_towel": "paper towel roll",
    "sugar_packet": "sugar packet",
    "light_bulb": "light bulb",
    "cutting_board": "cutting board",
    "hex_key": "hex key",
    "bar_soap": "bar of soap",
    "bell_pepper": "bell pepper",
}


def category_noun(category: str) -> str:
    return CATEGORY_NOUNS.get(category, category.replace("_", " "))


@dataclass
class CatalogEntry:
    """One SimReady package as REALM sees it. All geometry fields are at scale 1, asset frame."""

    package: str
    category: str
    label: Optional[str] = None             # semantics:labels:wikidata_class[0]
    qcode: Optional[str] = None             # semantics:labels:wikidata_qcode[0]
    root_usd: str = ""                      # relative path inside the package (root_usds.json)
    extent: Optional[list] = None           # [x, y, z] AABB size, metres
    origin_offset: Optional[list] = None    # [x, y, z] AABB centre in the asset frame
    mass_kg: Optional[float] = None         # authored physics:mass, if any
    tags: list = field(default_factory=list)
    bodies: int = 1                         # number of PhysicsRigidBodyAPI bodies
    density: Optional[float] = None         # authored material density (kg/m^3), if any
    doc: Optional[str] = None               # omni:simready:documentation

    def __post_init__(self):
        if self.extent is not None:
            self.extent = [float(v) for v in self.extent]
            if len(self.extent) != 3:
                raise ValueError(f"{self.package}: extent must have 3 entries, got {self.extent}")
        if self.origin_offset is not None:
            self.origin_offset = [float(v) for v in self.origin_offset]
            if len(self.origin_offset) != 3:
                raise ValueError(f"{self.package}: origin_offset must have 3 entries")
        self.tags = [str(t) for t in self.tags]
        for t in self.tags:
            if t not in TAGS:
                raise ValueError(f"{self.package}: unknown tag {t!r}; known: {TAGS}")

    @property
    def max_dim(self) -> Optional[float]:
        return None if self.extent is None else float(max(self.extent))

    def has_tag(self, tag: str) -> bool:
        return tag in self.tags

    @property
    def noun(self) -> str:
        """The noun an instruction should use for this object (a function of the category)."""
        return category_noun(self.category)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("package")
        return d

    @classmethod
    def from_dict(cls, package: str, data: dict) -> "CatalogEntry":
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in data.items() if k in known and k != "package"}
        unknown = set(data) - known
        if unknown:
            log.debug("catalog entry %s: ignoring unknown keys %s", package, sorted(unknown))
        return cls(package=package, **kwargs)


def asset_root() -> str:
    """``$REALM_ASSET_ROOT`` (default ``/data/realm_assets``), expanded."""
    return str(asset_root_of(os.environ))


def repo_root() -> str:
    """``$REALM_REPO`` (default: this checkout), the base of ``${REALM_REPO}`` paths in the YAML."""
    repo = Paths.from_environ(os.environ).repo
    return os.path.expanduser(_REPO_ROOT if repo is None else repo)


def expand_path(path: str) -> str:
    """Expand ``${REALM_REPO}`` / ``${REALM_ASSET_ROOT}`` (and any other env var) in a catalogue path."""
    path = path.replace("${REALM_REPO}", repo_root()).replace("${REALM_ASSET_ROOT}", asset_root())
    return os.path.expandvars(path)


class Catalog:
    """The curated catalogue. Package/category membership is fixed; rebuild after editing it."""

    def __init__(self, entries: Iterable[CatalogEntry], custom: Optional[dict] = None,
                 meta: Optional[dict] = None):
        self._entries: dict[str, CatalogEntry] = {}
        for e in entries:
            if e.package in self._entries:
                raise ValueError(f"duplicate catalogue package {e.package!r}")
            self._entries[e.package] = e
        self._packages = tuple(sorted(self._entries))
        self._ordered = tuple(self._entries[key] for key in self._packages)
        self._by_category = {}
        for entry in self._ordered:
            self._by_category.setdefault(entry.category, []).append(entry)
        self.custom: dict[str, dict] = dict(custom or {})
        self.meta: dict = dict(meta or {})


    @classmethod
    def load(cls, path: Optional[str] = None) -> "Catalog":
        path = path or DEFAULT_CATALOG_PATH
        with open(path) as f:
            data = load_yaml(f) or {}
        raw = data.get("entries") or {}
        entries = [CatalogEntry.from_dict(pkg, body or {}) for pkg, body in raw.items()]
        meta = {k: v for k, v in data.items() if k not in ("entries", "custom")}
        meta["path"] = path
        return cls(entries, custom=data.get("custom") or {}, meta=meta)

    @classmethod
    def from_entries(cls, entries: Iterable[CatalogEntry], custom: Optional[dict] = None) -> "Catalog":
        return cls(entries, custom=custom)


    def get(self, package: str) -> CatalogEntry:
        try:
            return self._entries[package]
        except KeyError:
            raise KeyError(f"package {package!r} is not in the catalogue "
                           f"({len(self._entries)} entries; see {self.meta.get('path', 'from_entries')})") from None

    def __contains__(self, package: str) -> bool:
        return package in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[CatalogEntry]:
        return iter(self._ordered)

    def entries(self) -> list:
        """Every entry, sorted by package name (the order every draw is defined over)."""
        return list(self._ordered)

    def packages(self) -> list:
        return list(self._packages)

    def by_category(self, category: str) -> list:
        return list(self._by_category.get(category, ()))

    def categories(self) -> list:
        return sorted(self._by_category)

    def with_tag(self, tag: str) -> list:
        return [e for e in self._ordered if e.has_tag(tag)]

    def candidates(self, category: Optional[str] = None, exclude_categories: Optional[Iterable[str]] = None,
                   max_dim: Optional[float] = None, exclude_packages: Iterable[str] = (),
                   tag: Optional[str] = None) -> list:
        """The sorted entry list ``sample`` draws from. ``max_dim`` skips entries with unknown extent."""
        excl_cat = set(exclude_categories or ())
        excl_pkg = set(exclude_packages or ())
        out = []
        for e in self._ordered if category is None else self._by_category.get(category, ()):
            if e.category in excl_cat or e.package in excl_pkg:
                continue
            if max_dim is not None and (e.extent is None or e.max_dim > max_dim):
                continue
            if tag is not None and not e.has_tag(tag):
                continue
            out.append(e)
        return out

    def sample(self, rng: np.random.Generator, n: int = 1, category: Optional[str] = None,
               exclude_categories: Optional[Iterable[str]] = None, max_dim: Optional[float] = None,
               exclude_packages: Iterable[str] = ()) -> list:
        """Up to ``n`` package-sorted candidates, one ``rng.choice`` without replacement; fewer (a warning) when the
filters leave too few, and ``n <= 0`` draws nothing."""
        cands = self.candidates(category=category, exclude_categories=exclude_categories,
                                max_dim=max_dim, exclude_packages=exclude_packages)
        if n <= 0:
            return []
        if not cands:
            warnings.warn(f"Catalog.sample: no candidates (category={category!r}, "
                          f"exclude_categories={exclude_categories}, max_dim={max_dim})")
            return []
        k = n
        if len(cands) < n:
            warnings.warn(f"Catalog.sample: only {len(cands)} candidates for n={n} "
                          f"(category={category!r}, max_dim={max_dim}); returning all")
            k = len(cands)
        idx = rng.choice(len(cands), size=k, replace=False)
        return [cands[int(i)] for i in idx]


    def package_dir(self, package: str) -> str:
        """``$REALM_ASSET_ROOT/simready/<package>`` (the package must be in the catalogue)."""
        self.get(package)
        return os.path.join(asset_root(), SIMREADY_SUBDIR, package)

    def resolve_usd(self, package: str) -> str:
        """Absolute path of the package's root USD under ``$REALM_ASSET_ROOT``."""
        entry = self.get(package)
        if not entry.root_usd:
            raise ValueError(f"package {package!r} has no root_usd recorded")
        return os.path.join(self.package_dir(package), entry.root_usd)


    def custom_asset(self, name: str) -> dict:
        try:
            return self.custom[name]
        except KeyError:
            raise KeyError(f"custom asset {name!r} not in catalogue; have {sorted(self.custom)}") from None

    def resolve_custom_path(self, name: str) -> str:
        return expand_path(self.custom_asset(name)["path"])


    def to_dict(self) -> dict:
        data = {k: v for k, v in self.meta.items() if k != "path"}
        data.setdefault("repo", REPO_ID)
        data.setdefault("license", LICENSE)
        data.setdefault("schema_version", SCHEMA_VERSION)
        data["entries"] = {e.package: e.to_dict() for e in self.entries()}
        if self.custom:
            data["custom"] = self.custom
        return data

    def dump(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, default_flow_style=None, width=100)


def derive_tags(category: str, extent: Optional[list], mass_kg: Optional[float], bodies: int,
                pinned: bool = False) -> list:
    """The tag set the inspector writes for an entry (pure function of the measured fields)."""
    tags = []
    if category in SURFACE_CATEGORIES:
        tags.append("surface")
    elif extent is not None:
        mx, mn = max(extent), min(extent)
        if mn <= GRIPPER_OPENING and mx <= GRASPABLE_TAG_MAX_DIM and (mass_kg is None or mass_kg <= GRASPABLE_MAX_MASS_KG):
            tags.append("graspable")
        if mx <= DISTRACTOR_MAX_DIM:
            tags.append("small")
        if mx <= DISTRACTOR_NATIVE_CEILING:
            tags.append("distractor")
        else:
            tags.append("large")
        if category in RECEIVER_TAG_CATEGORIES and mx <= RECEIVER_NATIVE_CEILING:
            tags.append("receiver")
    if bodies > 1:
        tags.append("multi_body")
    if pinned:
        tags.append("pinned")
    return tags
