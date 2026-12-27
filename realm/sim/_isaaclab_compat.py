"""Isolated Isaac Lab 3.0.0 private-API shims (container only).

Keep any subclassing or private-hook overrides of ``isaaclab`` internals in this module so
Isaac Lab upgrades only need to audit one file.
"""

from __future__ import annotations

import numpy as np
from isaaclab.scene import InteractiveScene
from isaaclab.scene import interactive_scene as lab_scene

from realm.sim.layout import SceneLayout, world_compositions


def realm_scene_class(layout: SceneLayout, base_scene_cls=InteractiveScene):
    """``base_scene_cls`` (``InteractiveScene``), or for a Newton wave with slots a subclass planning each env's
    composition explicitly.

    Overrides Isaac Lab 3.0.0's private ``InteractiveScene._collect_asset_cfgs`` to pass explicit
    per-env prototype worlds to the cloner.
    """
    if not layout.slots:
        return base_scene_cls
    claimed, comps, _env_layout = world_compositions(layout)

    class RealmInteractiveScene(base_scene_cls):
        def _collect_asset_cfgs(self):
            combinations = self.cloner_cfg.clone_combinations
            self.cloner_cfg.clone_combinations = []
            try:
                cfgs, _worlds, _weights = super()._collect_asset_cfgs()
            finally:
                self.cloner_cfg.clone_combinations = combinations
            names = {id(cfg): name for name, cfg in vars(self.cfg).items() if cfg is not None}
            groups, offset = [], 0
            for cfg in cfgs:           # the prototype numbering of _collect_asset_cfgs
                count = lab_scene.cloner.num_spawn_variants(getattr(cfg, "spawn", None))
                per_env = lab_scene.cloner.path.match(cfg.prim_path, self._env_fmt) is not None
                spawned = isinstance(cfg, (lab_scene.AssetBaseCfg, lab_scene.CameraCfg)) and cfg.spawn is not None
                if per_env and spawned:
                    groups.append((names.get(id(cfg)), offset, count))
                offset += count
            worlds = tuple(tuple(start + comp.get(name, 0) for name, start, _count in groups
                                 if name not in claimed or name in comp) for comp in comps)
            return cfgs, worlds, np.ones(len(worlds))

    return RealmInteractiveScene
