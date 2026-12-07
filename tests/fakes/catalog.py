"""An in-memory stand-in for ``realm.assets.catalog.Catalog`` with the same read API.

Used by the host tests so they do not depend on the real catalogue YAML. Entries mirror the
``CatalogEntry`` fields (package, category, label, qcode, root_usd, extent, origin_offset, mass_kg,
tags); the extents of the packages the removed desk suite pinned are the measured ones.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FakeEntry:
    package: str
    category: str
    label: str
    extent: list | None = None
    origin_offset: list | None = None
    mass_kg: float | None = None
    qcode: str | None = None
    root_usd: str = ""
    tags: list = field(default_factory=list)

    def __post_init__(self):
        if not self.root_usd:
            self.root_usd = f"simready_usd/sm_{self.package}_01.usd"


# (package, category, label, extent, origin_offset, mass)
PINNED = [
    ("desk_a01", "desk", "desk", [0.802, 1.802, 0.759], [0, 0, 0.380], 25.0),
    ("dishware_mug_a01", "mug", "mug", [0.114, 0.090, 0.080], [0.012, 0, 0.042], 0.35),
    ("dishware_bowl_a01", "bowl", "bowl", [0.163, 0.163, 0.055], [0, 0, 0.028], 0.4),
    ("kitchenware_bowl_b01", "bowl", "ceramic bowl", [0.173, 0.173, 0.060], [0, 0, 0.030], 0.5),
    ("dishware_plastic_spoon_a01", "spoon", "spoon", [0.157, 0.035, 0.011], [0, 0, 0.005], 0.01),
    ("instrument_spoon_a01", "spoon", "spoon", [0.183, 0.029, 0.029], [-0.010, 0, 0], 0.365),
    ("food_beverage_bottledWater_b01", "bottle", "water bottle", [0.068, 0.068, 0.245], [0, 0, 0.124], 0.55),
    ("box_cardboard_open_a01", "box", "cardboard box", [0.636, 0.512, 0.302], [0, 0, 0.151], 0.8),
    ("food_produce_banana_a01", "banana", "banana", [0.116, 0.162, 0.032], [0.012, 0.014, 0.016], 0.12),
    ("food_produce_apple_b01", "apple", "apple", [0.070, 0.067, 0.068], [0, 0, 0.034], 0.15),
    ("dishware_glass_wine_a01", "wineglass", "wine glass", [0.082, 0.082, 0.227], [0, 0, 0.114], 0.2),
    ("dishware_glass_8oz_a01", "glass", "glass", [0.066, 0.066, 0.100], [0, 0, 0.050], 0.2),
    ("kitchenware_fork_a01", "fork", "fork", [0.025, 0.200, 0.023], [0, -0.021, 0.012], 0.05),
    ("book_open_a01", "book", "open book", [0.207, 0.320, 0.037], [-0.004, 0.004, 0.019], 0.6),
    # extra small things so sampling has a pool
    ("toy_block_a01", "toy", "toy block", [0.05, 0.05, 0.05], [0, 0, 0.025], 0.05),
    ("toy_block_b01", "toy", "toy block", [0.04, 0.04, 0.04], [0, 0, 0.02], 0.04),
    ("office_stapler_a01", "stapler", "stapler", [0.16, 0.04, 0.06], [0, 0, 0.03], 0.3),
    ("office_tape_a01", "tape", "roll of tape", [0.10, 0.10, 0.025], [0, 0, 0.012], 0.1),
    ("kitchenware_bowl_c01", "bowl", "wooden bowl", [0.15, 0.15, 0.07], [0, 0, 0.035], 0.3),
    ("dishware_plate_a01", "plate", "plate", [0.26, 0.26, 0.02], [0, 0, 0.01], 0.4),
    ("test_cutting_board", "cutting_board", "cutting board", [0.18, 0.12, 0.01], [0, 0, 0.005], 0.2),
    # one large thing that only fits after shrinking
    ("furniture_workbench_standard_d01", "workbench", "workbench", [0.644, 1.220, 1.560], [0.008, 0, 0.780], 60.0),
    # one entry with unknown extent (long tail)
    ("misc_unknown_a01", "misc", "thing", None, None, None),
]


#: The fake's out-of-domain packages (the VSB-NOBJ pool; membership is arbitrary, the real catalogue's
#: comes from realm/config/objects/simready_semantics.yaml). One is too large to be drawn. The mug keeps
#: put_green_block_into_bowl's pool at VSB_NOBJ_MIN_POOL beside its "water glass" (the bare "glass" clashes).
OUT_OF_DOMAIN = frozenset({"toy_block_a01", "toy_block_b01", "office_tape_a01", "dishware_glass_8oz_a01",
                           "food_produce_apple_b01", "dishware_glass_wine_a01", "dishware_mug_a01"})


class FakeCatalog:
    out_of_domain_packages = OUT_OF_DOMAIN

    def __init__(self, entries=None):
        self._entries = {}
        for e in (entries if entries is not None else [FakeEntry(*row) for row in PINNED]):
            self._entries[e.package] = e

    @classmethod
    def load(cls, path=None):
        return cls()

    def get(self, package):
        try:
            return self._entries[package]
        except KeyError:
            raise KeyError(f"unknown package {package!r}")

    def categories(self):
        return sorted({e.category for e in self._entries.values()})

    def by_category(self, category):
        return sorted((e for e in self._entries.values() if e.category == category),
                      key=lambda e: e.package)

    def sample(self, rng, n=1, category=None, exclude_categories=None, max_dim=None, exclude_packages=()):
        pool = self.by_category(category) if category else sorted(self._entries.values(), key=lambda e: e.package)
        excluded = set(exclude_categories or ())
        pool = [e for e in pool if e.category not in excluded and e.package not in exclude_packages
                and (max_dim is None or (e.extent is not None and max(e.extent) <= max_dim))]
        if not pool:
            return []
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        return [pool[int(i)] for i in idx]

    def resolve_usd(self, package):
        return f"/data/realm_assets/simready/{package}/{self.get(package).root_usd}"
