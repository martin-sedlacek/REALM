"""PlanContext: what a perturbation may read besides the EnvSpec and the rng; one per ``build_plan``, read-only."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from realm.config.shared import (
    COMPATIBILITY_MATRIX,
    UNSUPPORTED_BY_PERTURBATION,
    VERB_PHRASE,
)


@dataclass
class PlanContext:
    catalog: Any                                  # realm.assets.catalog.Catalog (or a test fake)
    task_cfg: dict
    stage_cfg: dict
    camera_extrinsics: dict                       # key -> {"pos": [3], "rot": [4] xyzw}, robot-base frame
    cameras_cfg: dict = field(default_factory=dict)
    config_root: Path | None = None
    multi_view: bool = False
    robot_settings: dict = field(default_factory=dict)
    task_progressions: dict = field(default_factory=dict)     # task_type -> [stage, ...]
    pose_workspace: dict | None = None                       # optional VB-POSE envelope, env frame
    view_rig: dict | None = None                             # who looks (view_setup.*_rig); None: DROID itself
    full_res: bool | str = False
    compatibility_matrix: dict = field(default_factory=lambda: dict(COMPATIBILITY_MATRIX))
    verb_phrase: dict = field(default_factory=lambda: dict(VERB_PHRASE))
    unsupported: dict = field(default_factory=lambda: dict(UNSUPPORTED_BY_PERTURBATION))


def refuse_if_unsupported(perturbation: str, task_type: str, unsupported: dict, reason: str) -> None:
    if task_type in unsupported.get(perturbation, ()):
        raise NotImplementedError(
            f"{perturbation} does not support task_type {task_type!r}: {reason} Deliberate refusal "
            f"(realm/config/shared.py UNSUPPORTED_BY_PERTURBATION), not an unimplemented branch.")
