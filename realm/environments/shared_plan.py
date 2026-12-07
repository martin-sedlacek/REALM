"""The shared engine's plan as types; ``to_dict`` returns ``build_plan``'s dict key for key, unnamed keys in ``extra``."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from functools import lru_cache
from typing import Optional


class _Items:
    """Dict-style access for plan readers that have not moved to attributes."""

    extra: dict

    def __getitem__(self, key):
        if key in _names(type(self)):
            return getattr(self, key)
        return self.extra[key]

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key) -> bool:
        return key in _names(type(self)) or key in self.extra


@lru_cache(maxsize=None)
def _names(cls) -> tuple:
    return tuple(f.name for f in fields(cls) if f.name != "extra")


def _split(cls, data: dict) -> tuple[dict, dict]:
    "``data`` as (the named fields, the rest), deep-copied."
    names = _names(cls)
    missing = [name for name in names if name not in data]
    if missing:
        raise KeyError(f"{cls.__name__}: missing {missing}")
    return ({k: copy.deepcopy(data[k]) for k in names},
            {k: copy.deepcopy(v) for k, v in data.items() if k not in names})


def _plain(record, **typed) -> dict:
    "The record's dict: its named fields (``typed`` overriding them) and then ``extra``, deep-copied."
    out = {name: typed[name] if name in typed else copy.deepcopy(getattr(record, name)) for name in _names(type(record))}
    out.update(copy.deepcopy(record.extra))
    return out


@dataclass(frozen=True)
class SharedObject(_Items):
    """One shared-engine object, torso frame: ``xy_torso`` centre, height over the table, full size, xyzw."""

    name: str
    role: str
    asset: dict
    bounding_box: list
    xy_torso: list
    orientation_torso_xyzw: list
    centre_z_above_table: float
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> SharedObject:
        known, extra = _split(cls, data)
        return cls(**known, extra=extra)

    def to_dict(self) -> dict:
        return _plain(self)


@dataclass(frozen=True)
class TaskSpec(_Items):
    "A shared-engine task as planned: its objects, prompt, rubric and scene."

    name: str
    task_type: str
    prompt: str
    objects: tuple
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> TaskSpec:
        known, extra = _split(cls, data)
        known["objects"] = tuple(SharedObject.from_dict(o) for o in known["objects"])
        return cls(**known, extra=extra)

    def to_dict(self) -> dict:
        return _plain(self, objects=[o.to_dict() for o in self.objects])


@dataclass(frozen=True)
class EpisodePlan(_Items):
    """One rollout's draws: object ``poses``, and V-VIEW ``camera``, V-LIGHT ``light``, V-BG ``room`` (or None)."""

    run_id: int
    prompt: str
    poses: dict
    camera: Optional[dict]
    light: Optional[dict]
    room: Optional[str]
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> EpisodePlan:
        known, extra = _split(cls, data)
        return cls(**known, extra=extra)

    def to_dict(self) -> dict:
        return _plain(self)


@dataclass(frozen=True)
class SharedPlan(_Items):
    "A shared-engine wave plan: the task, the V-SC pool and the episodes, with the knobs and robot they assume."

    schema_version: int
    configuration: dict
    robot: str
    task: TaskSpec
    perturbation: str
    background: str
    pool: tuple
    episodes: tuple
    placeholders: tuple
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> SharedPlan:
        known, extra = _split(cls, data)
        known.update(task=TaskSpec.from_dict(known["task"]),
                     pool=tuple(SharedObject.from_dict(o) for o in known["pool"]),
                     episodes=tuple(EpisodePlan.from_dict(e) for e in known["episodes"]),
                     placeholders=tuple(known["placeholders"]))
        return cls(**known, extra=extra)

    def to_dict(self) -> dict:
        return _plain(self, task=self.task.to_dict(), pool=[o.to_dict() for o in self.pool],
                      episodes=[e.to_dict() for e in self.episodes], placeholders=list(self.placeholders))

    @property
    def run_ids(self) -> list:
        return [episode.run_id for episode in self.episodes]

    @property
    def twin(self) -> bool:
        "A DROID twin's wave (``twin_transfer.shared_view``): its scene is the DROID scene, ``droid_twin``."
        return "droid_twin" in (self.task.get("scene") or {})
