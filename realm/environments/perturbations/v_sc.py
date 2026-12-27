"""V-SC: extra distractors, one model swap per distractor, then re-placement; draws in that order."""
from __future__ import annotations

from realm.assets import semantics
from realm.assets.nouns import head
from realm.config.shared import DISTRACTOR_MAX_DIM, V_SC_NUM_DISTRACTORS
from realm.environments.footprints import fixed_obstacles, placement_region, spawn_centre
from realm.environments.object_specs import apply_cfg_positions, object_category, object_cfgs, spec_from_entry
from realm.environments.perturbations.object_sampling import candidates, sample_objects
from realm.common.placement import place_within


def v_sc(spec, rng, ctx) -> None:
    main, target = spec.main_object(), spec.target_object()
    protected = [o for o in (main, target) if o is not None]
    excluded = [c for c in (object_category(o, ctx.catalog) for o in protected) if c is not None]
    protected_codes = set().union(*(semantics.package_codes(semantics.object_package(o)) for o in protected))
    protected_heads = {head(o.semantic_class or o.name) for o in protected}
    # Registry-wrapper twins are not kind='simready': protect their rendered category by codes and nouns.
    blocked = tuple(e.package for e in candidates(ctx.catalog)
                    if semantics.package_codes(e.package) & protected_codes
                    or head(getattr(e, "noun", None) or e.label or e.category) in protected_heads)

    n_existing = len(spec.distractors())
    centre = spawn_centre(spec)
    for k, entry in enumerate(sample_objects(rng, ctx.catalog, V_SC_NUM_DISTRACTORS,
                                             exclude_categories=excluded or None,
                                             exclude_packages=blocked,
                                             max_dim=DISTRACTOR_MAX_DIM)):
        spec.objects.append(spec_from_entry(f"distractor_{n_existing + k}", "distractor", entry,
                                            centre, [0, 0, 0, 1], maximum_dim=DISTRACTOR_MAX_DIM))

    # model swap: one draw per distractor, in scene order
    swapped = []
    for dist in list(spec.distractors()):
        own = object_category(dist, ctx.catalog)
        exclude = list(excluded) + ([own] if own is not None else [])
        drawn = sample_objects(rng, ctx.catalog, 1, exclude_categories=exclude,
                               max_dim=DISTRACTOR_MAX_DIM,
                               exclude_packages=blocked + ((dist.asset,) if dist.asset else ()))
        if not drawn:
            spec.notes.append(f"V-SC: no catalogue candidate to replace {dist.name}; kept")
            continue
        spec.replace_object(dist.name, spec_from_entry(dist.name, "distractor", drawn[0],
                                                       dist.position, dist.orientation,
                                                       maximum_dim=DISTRACTOR_MAX_DIM))
        swapped.append(f"{dist.name}<-{drawn[0].package}")

    region, support = placement_region(spec)
    obstacles = fixed_obstacles(spec, support)
    cfgs = object_cfgs(spec.movable_objects() + obstacles)
    keep = [o.name for o in (target, main) if o is not None] + [o.name for o in obstacles]
    cfgs = place_within(region, cfgs, rng, main_object_names=keep,
                        maximum_dim=DISTRACTOR_MAX_DIM, support=support)
    apply_cfg_positions(spec, cfgs)
    spec.notes.append(f"V-SC: {len(spec.distractors())} distractors; swapped {swapped}")
