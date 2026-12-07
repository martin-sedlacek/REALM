"""Structurally identical Newton worlds for waves whose envs hold different object variants."""

from __future__ import annotations

import importlib

from isaaclab.cloner import path as clone_path

from realm.config.engine import EngineSettings, settings_or_env
from realm.sim.newton_world_shapes import uniform_variant_shapes


def variant_groups(plan, source_builders: dict) -> list:
    """Source paths that clone to the same per-env path in different world prototypes (groups of two or more)."""
    sources = clone_path.get_asset_prototype_paths(plan)
    templates, _starts = clone_path.get_world_prototype_asset_templates(plan)
    by_template: dict = {}
    for asset, template in zip(plan.topology.world_prototypes, templates):
        source = sources[asset]
        if source is not None and source in source_builders:
            group = by_template.setdefault(template, [])
            if source not in group:
                group.append(source)
    return [group for group in by_template.values() if len(group) > 1]


def newton_uniform_worlds(settings: EngineSettings | None = None):
    """Wrap Isaac Lab's Newton ``replicate_builder_mapping`` so each slot's variants share one shape layout; once."""
    # the module that calls replicate_builder_mapping by its global name: replicate.py on isaaclab_newton 9.1.4 and 18.x
    replicate = importlib.import_module("isaaclab_newton.cloner.replicate")
    mapping = replicate.replicate_builder_mapping
    if getattr(mapping, "_realm_uniform", False):
        return

    def replicate_uniform(builder, plan, positions, quaternions, source_builders, **kwargs):
        if not settings_or_env(settings).newton_uniform_worlds:   # A/B probes: Newton's own refusal
            return mapping(builder, plan, positions, quaternions, source_builders, **kwargs)
        sites = kwargs.get("source_site_indices") or {}
        for group in variant_groups(plan, source_builders):
            structure = {src: (source_builders[src].body_count, source_builders[src].joint_count) for src in group}
            if len(set(structure.values())) > 1:   # not paddable here; Newton refuses the wave (newton_world_error)
                print(f"[realm.sim.newton_worlds] variants differ in (bodies, joints): {structure}", flush=True)
                continue
            before = {src: source_builders[src].shape_count for src in group}
            remaps = uniform_variant_shapes({src: source_builders[src] for src in group})
            for src, old_to_new in remaps.items():
                key = id(source_builders[src])
                if key in sites:
                    sites[key] = {label: [int(old_to_new[i]) for i in idx] for label, idx in sites[key].items()}
            if remaps:
                after = source_builders[group[0]].shape_count
                print(f"[realm.sim.newton_worlds] {len(group)} variants of {group[0].rsplit('/', 2)[-2]}: "
                      f"shapes {sorted(set(before.values()))} -> {after} each", flush=True)
        return mapping(builder, plan, positions, quaternions, source_builders, **kwargs)

    replicate_uniform._realm_uniform = True
    replicate.replicate_builder_mapping = replicate_uniform
