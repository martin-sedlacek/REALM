"""Registry objects as the SimReady packages they wrap, colliders and materials as shipped (PhysX only).

The package spawns at ``orientation * /obj/src_frame rotation`` with the wrapper's AABB centre and size, so the
plan, its journal and its hash never see the difference. Masses come from ``realm.assets.mass_rule`` on both.
``REALM_SHIPPED_ASSETS=off`` keeps the wrappers (A/B). Container only below :func:`use_shipped` (pxr).
"""
from __future__ import annotations

import dataclasses
import re
from functools import lru_cache
from pathlib import Path

from realm.assets.registry import registry
from realm.assets.wrappers import key_of

SHIPPED_ENV = "REALM_SHIPPED_ASSETS"
#: A registry stand-in's path, whatever asset root it sits under.
WRAPPER = re.compile(r"bimanual/(assets/objects/[^/]+/model\.usda)$")
THIRD_PARTY = "bimanual/assets/third_party/hf/nvidia__simready-assets"


#: ``REALM_SHIPPED_ASSETS`` values that keep the registry wrappers.
SHIPPED_OFF = ("off", "0", "none", "registry")


def shipped_mode(settings=None) -> str:
    """``REALM_SHIPPED_ASSETS``: ``auto`` (default: PhysX spawns the shipped packages) or ``off``."""
    if settings is None:
        from realm.config.engine import EngineSettings

        settings = EngineSettings.from_env()
    return "off" if settings.shipped_assets in SHIPPED_OFF else "auto"


def use_shipped(physics_family: str) -> bool:
    "Whether an engine of this physics family spawns registry stand-ins as their shipped packages."
    return physics_family == "physx" and shipped_mode() == "auto"


def object_assets(physics_family: str) -> str:
    "``shipped`` or ``registry``: the run-record name of what :func:`engine_plan` does for this engine."
    return "shipped" if use_shipped(physics_family) else "registry"


def _asset_root() -> Path:
    from realm.assets.catalog import asset_root

    return Path(asset_root())


def package_usd(pkg: str):
    """(path, ``${REALM_ASSET_ROOT}`` path) of a package root USD: fetched copy, else registry source, else (None, None)."""
    root = _asset_root()
    for sub in ("simready", THIRD_PARTY):
        usd = root / sub / pkg / "simready_usd" / f"sm_{pkg}_01.usd"
        if usd.exists():
            return usd, f"${{REALM_ASSET_ROOT}}/{sub}/{pkg}/simready_usd/sm_{pkg}_01.usd"
    return None, None


def wrapper_rotation(key, row, root, size=None):
    """Rotation ``key``'s wrapper at ``size`` applies to its source (``/obj/src_frame``), scale removed."""
    import numpy as np
    from realm.sim.wrapper_usd import src_frame_rotation, wrapper_file

    rot = np.array(src_frame_rotation(wrapper_file(key, row, size, root=root))).T   # Gf rows -> column convention
    rot /= np.linalg.norm(rot, axis=0, keepdims=True)
    return rot


@lru_cache(maxsize=512)
def _package_of(wrapper: str, root: str, size=None):
    """Pose-independent ``(facts or None, why)`` of one wrapper path (relative to ``bimanual/``) at ``size`` under
    one root."""
    import numpy as np

    key = key_of(wrapper, registry())
    entry = registry().get(key, {})
    pkg = entry.get("package")
    usd, token = package_usd(pkg) if pkg else (None, None)
    if usd is None:
        return None, f"{key}: wraps no SimReady package on disk ({pkg!r})"
    from realm.assets.usd_inspect import inspect_stage

    facts = inspect_stage(str(usd))
    if not facts["bodies"]:  # several (bottle + cap) spawn as one welded body (layout.merged_body)
        return None, f"{key}: {pkg} has no rigid body"
    rot = wrapper_rotation(key, entry, Path(root) / "bimanual", size)
    perm = np.abs(rot)
    if not np.allclose(perm, np.round(perm), atol=1e-6):
        return None, f"{key}: wrapper rotation is not a 90-degree multiple"
    return dict(token=token, rot=rot, extent=np.asarray(facts["extent"], float),
                origin_offset=facts["origin_offset"], key=key, pkg=pkg,
                variants=facts["variants"]), f"{key} -> {pkg} ({facts['variants']})"


def shipped_fields(kind, usd_path, orientation, bounding_box, native_extent):
    """``(fields or None, why)`` that spawn the package behind a registry stand-in in its place; None otherwise."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    m = WRAPPER.search(usd_path or "")
    if kind != "usd" or not m:
        return None, "not a registry stand-in"
    size = native_extent if native_extent is not None else bounding_box   # the wrapper's axes (object_usd.usd_path_of)
    size = None if size is None else tuple(float(v) for v in size)
    facts, why = _package_of(m.group(1), str(_asset_root()), size)
    if facts is None:
        return None, why
    perm = np.abs(facts["rot"])
    if native_extent is not None and not np.allclose(perm.T @ np.asarray(native_extent, float), facts["extent"],
                                                     rtol=0.03, atol=2e-3):
        return None, (f"{facts['key']}: extents disagree (wrapper {list(native_extent)} vs {facts['pkg']} "
                      f"{facts['extent'].tolist()})")
    q = Rotation.from_quat(orientation if orientation is not None else [0, 0, 0, 1]) * Rotation.from_matrix(facts["rot"])
    fields = dict(kind="usd", usd_path=facts["token"], native_extent=[round(float(v), 5) for v in facts["extent"]],
                  native_origin_offset=facts["origin_offset"],
                  orientation=[round(float(v), 7) for v in q.as_quat()])
    if bounding_box is not None:
        fields["bounding_box"] = [round(float(v), 5) for v in perm.T @ np.asarray(bounding_box, float)]
    return fields, why


def shipped_entry(obj: dict):
    "``(task-YAML object entry of the shipped package or None, why)`` for one task-YAML object entry."
    fields, why = shipped_fields(obj.get("kind"), obj.get("usd_path"), obj.get("orientation"),
                                 obj.get("bounding_box"), obj.get("native_extent"))
    return (None if fields is None else {**obj, **fields}), why


def shipped_object(spec):
    "The ``ObjectSpec`` of the shipped package behind a registry stand-in; ``spec`` itself for anything else."
    fields, why = shipped_fields(spec.kind, spec.usd_path, spec.orientation, spec.bounding_box, spec.native_extent)
    if fields is None:
        return spec
    _log_once(spec.usd_path, why)
    return dataclasses.replace(spec, **fields)


@lru_cache(maxsize=512)
def _log_once(usd_path, why):
    # printed like the builder's ``colliders:`` lines (the run log is the record of what spawned)
    print(f"assets: PhysX spawns the shipped package: {why}", flush=True)


def engine_object(spec, physics_family: str):
    "The ``ObjectSpec`` this engine spawns (one object of :func:`engine_plan`): ``spec`` itself unless shipped."
    return shipped_object(spec) if use_shipped(physics_family) else spec


def engine_plan(plan, physics_family: str):
    """The plan this engine spawns: ``plan`` itself on Newton, when off, or without a stand-in; else a copy. Idempotent."""
    if not use_shipped(physics_family):
        return plan
    changed, env_specs = False, []
    for spec in plan.env_specs:
        objects = [engine_object(o, physics_family) for o in spec.objects]
        if any(new is not old for new, old in zip(objects, spec.objects)):
            changed = True
            spec = dataclasses.replace(spec, objects=objects)
        env_specs.append(spec)
    return dataclasses.replace(plan, env_specs=env_specs) if changed else plan
