"""One task object of a shared-engine scene, as built (host: no simulator import)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional


@dataclass(frozen=True)
class TwinBody:
    """A DROID twin object: spec, body paths, view body (translation, quat xyzw) in the prim frame, root pose (xyzw)."""
    spec: Any
    body_paths: tuple
    body_offset: Optional[tuple]
    initial_pose: list


#: Keys of the build-time ``info`` dict that name a :class:`TwinBody` field.
_TWIN_KEYS = {"droid_object": "spec", "droid_body_paths": "body_paths", "droid_body_offset": "body_offset",
              "droid_initial_pose": "initial_pose"}


@dataclass(frozen=True)
class SceneObject:
    """A task object as built: half extents and box-centre offset in its root frame (m), plus optional asset records."""
    name: str
    spec: dict
    key: str
    fixed: bool
    kind: str
    half_extents: list
    centre_offset: tuple
    placeholder: bool = False
    asset_key: Optional[str] = None
    native_extent: Optional[list] = None
    scale: Optional[tuple] = None
    vessel: Optional[dict] = None
    articulated: Optional[dict] = None
    twin: Optional[TwinBody] = None

    @classmethod
    def from_info(cls, name: str, spec: dict, key: str, fixed: bool, info: dict) -> SceneObject:
        "From the ``info`` dict ``assets.spawn_cfg`` / ``twins.object_cfg`` return."
        twin = TwinBody(info["droid_object"], tuple(info["droid_body_paths"]), info["droid_body_offset"],
                        info["droid_initial_pose"]) if "droid_object" in info else None
        return cls(name=name, spec=spec, key=key, fixed=fixed, kind=info["kind"], half_extents=info["half_extents"],
                   centre_offset=info["centre_offset"], placeholder=info.get("placeholder", False),
                   asset_key=info.get("asset_key"), native_extent=info.get("native_extent"), scale=info.get("scale"),
                   vessel=info.get("vessel"), articulated=info.get("articulated"), twin=twin)

    def with_centre_offset(self, centre_offset: tuple) -> SceneObject:
        return replace(self, centre_offset=centre_offset)

    @property
    def role(self) -> str:
        return self.spec["role"]

    @property
    def is_articulation(self) -> bool:
        return self.kind == "articulation"

    @property
    def task_joint(self) -> Optional[str]:
        "An articulated prop's task joint (its openable, else its toggle joint); None for anything else."
        moving = (self.articulated or {}).get("openable") or (self.articulated or {}).get("toggle")
        return moving["joint"] if self.is_articulation and moving else None

    def __getitem__(self, key: str):
        """``info["key"]``-style reads (tooling and tests read objects like the spawn ``info`` dict)."""
        value = getattr(self.twin, _TWIN_KEYS[key]) if key in _TWIN_KEYS and self.twin else getattr(self, key, None)
        if value is None:
            raise KeyError(key)
        return value

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None
