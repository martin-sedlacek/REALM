"""VSB-NOBJ: replace the main object with an out-of-domain catalogue draw and rewrite its noun."""
from __future__ import annotations

from realm.assets.nouns import entry_noun, is_ambiguous, normalise, object_noun, scene_nouns, unambiguous
from realm.config.shared import FIXED_BASE_TASK_TYPES, GRASPABLE_MAX_DIM
from realm.environments.legalize import replace_on_support
from realm.environments.object_specs import object_category, spec_from_entry
from realm.environments.perturbations._context import refuse_if_unsupported
from realm.environments.perturbations.object_sampling import draw
from realm.environments.perturbations.out_of_domain import catalog_pool, require_pool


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
