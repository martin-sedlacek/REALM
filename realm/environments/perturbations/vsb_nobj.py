"""VSB-NOBJ: replace the main object with an out-of-domain catalogue draw and rewrite its noun."""
from __future__ import annotations

from functools import lru_cache

from realm.assets import semantics
from realm.assets.semantics import OUT_OF_DOMAIN
from realm.assets.nouns import entry_noun, is_ambiguous, normalise, object_noun, scene_nouns, unambiguous
from realm.config.shared import FIXED_BASE_TASK_TYPES, GRASPABLE_MAX_DIM, VSB_NOBJ_MIN_POOL
from realm.environments.legalize import replace_on_support
from realm.environments.object_specs import object_category, spec_from_entry
from realm.environments.perturbations._context import refuse_if_unsupported
from realm.environments.perturbations.object_sampling import candidates, draw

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
    allowed = getattr(catalog, "out_of_domain_packages", None)
    if allowed is None or records is not None:
        allowed = out_of_domain_packages(records)
    return [e for e in candidates(catalog, exclude_categories=exclude_categories, max_dim=max_dim,
                                  exclude_packages=exclude_packages)
            if e.package in allowed]


def vsb_nobj(spec, rng, ctx) -> None:
    refuse_if_unsupported(
        "VSB-NOBJ", spec.task_type, ctx.unsupported,
        "SimReady ships no second articulated switch / cabinet to draw a replacement from.")

    main = spec.main_object()
    own = object_category(main, ctx.catalog)
    pool = require_pool(
        catalog_pool(ctx.catalog, max_dim=GRASPABLE_MAX_DIM, exclude_categories=[own] if own else None,
                     exclude_packages=(main.asset,) if main.asset else ()),
        f"the catalogue pool for {main.name!r}")
    entry = draw(rng, pool, 1)[0]
    taken = scene_nouns(spec, besides=(main.name,))
    if ctx.task_cfg.get("instruction_target_to_replace"):
        taken.add(normalise(ctx.task_cfg["instruction_target_to_replace"]))
    if is_ambiguous(entry_noun(entry), taken):    # second draw only when ambiguous: unambiguous plans unchanged
        entry = draw(rng, require_pool(unambiguous(pool, taken), f"the unambiguous catalogue pool for {main.name!r}"), 1)[0]

    fixed = spec.task_type in FIXED_BASE_TASK_TYPES
    orientation = [0, 0, 0, 1] if fixed else main.orientation
    new_main = spec_from_entry(main.name, "main", entry, main.position, orientation,
                               maximum_dim=GRASPABLE_MAX_DIM, fixed_base=fixed)
    replace_on_support(spec, new_main)
    noun = object_noun(new_main)
    spec.instruction = ctx.task_cfg["instruction"].replace(
        ctx.task_cfg["instruction_obj_to_replace"], noun)
    spec.notes.append(f"VSB-NOBJ: main <- {entry.package} ({noun})")
