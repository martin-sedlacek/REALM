"""PhysX: a source whose only target is its own env is parsed from USD, not replicated onto itself (a twin body)."""

from __future__ import annotations

import importlib

from realm.config.engine import EngineSettings, settings_or_env
from realm.sim.scene_plan import partial_variant_copies, split_self_copies


def physx_replicate_module():
    "Isaac Lab's PhysX cloner module: isaaclab_physx's (3.0.0), else isaaclab_isaacsim's (Isaac Lab main, no alias)."
    for name in ("isaaclab_physx.cloner.replicate", "isaaclab_isaacsim.cloner.replicate"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise ImportError("no Isaac Lab PhysX cloner (isaaclab_isaacsim / isaaclab_physx)")


def physx_single_env_sources(settings: EngineSettings | None = None):
    """Wrap Isaac Lab's PhysX ``_replicate_instances`` so single-env sources are parsed from USD; once per process."""
    replicate = physx_replicate_module()
    original = replicate._replicate_instances
    if getattr(original, "_realm_single_env", False):
        return

    def replicate_instances(stage, copies, env_ids, has_usd_only_sources, exclude_self_replication):
        copies = list(copies)
        partial = partial_variant_copies(copies, env_ids)
        if partial:
            raise ValueError(f"mixed PhysX wave: Isaac Lab's PhysX replication copies {partial} to several but not all "
                             f"envs; refusing the wave (the robot's contact would be lost in some envs)")
        copied, own = (copies, []) if settings_or_env(settings).physx_self_copy else split_self_copies(copies, env_ids)
        if not own:
            return original(stage, copies, env_ids, has_usd_only_sources, exclude_self_replication)
        print(f"[realm.sim.physx_worlds] {len(own)} single-env source(s) parsed from USD, not replicated "
              f"onto themselves; {len(copied)} replicated", flush=True)
        # has_usd_only_sources: exclude exactly the replicated sources and destinations from the USD parse
        return original(stage, copied, env_ids, True, exclude_self_replication)

    replicate_instances._realm_single_env = True
    replicate._replicate_instances = replicate_instances
