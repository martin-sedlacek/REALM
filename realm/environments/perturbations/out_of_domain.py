"""Out-of-domain pools for VSB-NOBJ, shared by both planners; a pool is never widened."""
from __future__ import annotations

from functools import lru_cache

from realm.assets import semantics
from realm.assets.semantics import IN_DOMAIN, OUT_OF_DOMAIN, UNLISTED  # noqa: F401  (re-exported)
from realm.assets.wrappers import is_built, pool_extent
from realm.config.shared import VSB_NOBJ_MIN_POOL

ASSIGNMENT_PATH = semantics.SEMANTICS_PATH


class OutOfDomainPoolError(RuntimeError):
    """The out-of-domain pool of a VSB-NOBJ cell is too small to draw a replacement from."""


@lru_cache(maxsize=1)
def assignments() -> dict:
    """Domain decisions from shipped categories, without text embedding assignments."""
    return {p: {"qcodes": sorted(semantics.package_codes(p)), "domain": semantics.package_domain(p)}
            for p in semantics.inventory()["packages"]}


def out_of_domain_packages(records=None) -> frozenset:
    """Packages outside the expanded DROID in-domain category set; unresolved ones are excluded."""
    records = assignments() if records is None else records
    return frozenset(pkg for pkg, rec in records.items()
                     if rec["domain"] == OUT_OF_DOMAIN and not rec.get("flagged"))


def require_pool(pool: list, where: str) -> list:
    """``pool`` if it holds at least ``VSB_NOBJ_MIN_POOL`` candidates; raises otherwise."""
    if len(pool) < VSB_NOBJ_MIN_POOL:
        raise OutOfDomainPoolError(
            f"VSB-NOBJ: {where} has {len(pool)} out-of-domain replacement candidate(s), fewer than "
            f"VSB_NOBJ_MIN_POOL={VSB_NOBJ_MIN_POOL}. The pool is not widened: review shipped categories in "
            f"{ASSIGNMENT_PATH.name} or add measured out-of-domain assets.")
    return pool


def catalog_pool(catalog, *, max_dim, exclude_categories=None, exclude_packages=(), records=None) -> list:
    """Out-of-domain catalogue entries, sorted by package, at most ``max_dim``, without the exclusions."""
    from realm.environments.perturbations.object_sampling import candidates

    allowed = getattr(catalog, "out_of_domain_packages", None)
    if allowed is None or records is not None:
        allowed = out_of_domain_packages(records)
    return [e for e in candidates(catalog, exclude_categories=exclude_categories, max_dim=max_dim,
                                  exclude_packages=exclude_packages)
            if e.package in allowed]


def registry_extent(entry: dict, max_dim: float) -> list:
    """Size a row is drawn at: its native extent, shrunk uniformly to at most ``max_dim`` (the pool rule)."""
    return pool_extent(entry, max_dim)


def registry_pool(registry: dict, *, exclude_category=None) -> list:
    """Sorted keys of the object list's rigid rows whose ``domain`` is out of domain, not of ``exclude_category``."""
    return sorted(key for key, row in registry.items()
                  if row.get("domain") == OUT_OF_DOMAIN and not row.get("joints") and is_built(row)
                  and row.get("category") != exclude_category)
