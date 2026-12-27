"""ObjectSpecs from YAML entries and catalogue entries, and the plain cfg dicts ``realm.common.placement`` works on."""
from __future__ import annotations

import numpy as np

from realm.config.shared import DEFAULT_BBOX_EXTENT, PLACEMENT_FALLBACK_SEPARATION
from realm.environments.footprints import env_extent
from realm.environments.spec import IDENTITY_QUAT, ObjectSpec


def _catalog_entry(catalog, package: str):
    try:
        return catalog.get(package)
    except KeyError as exc:
        raise KeyError(f"catalogue has no package {package!r} -- add it to "
                       f"realm/config/objects/simready_catalog.yaml") from exc


def object_from_cfg(entry: dict, spawn_bbox: dict, catalog, default_role: str | None = None) -> ObjectSpec:
    """One YAML object entry -> ObjectSpec with the catalogue fields filled and the env position set."""
    entry = dict(entry)
    kind = entry.get("kind")
    role = entry.get("role", default_role)
    bounding_box = entry.get("bounding_box")
    native_extent = entry.get("native_extent")
    native_origin_offset = entry.get("native_origin_offset")
    semantic_class = entry.get("semantic_class")
    mass_kg = entry.get("mass_kg")

    if kind == "simready":
        ce = _catalog_entry(catalog, entry["asset"])
        native_extent = list(ce.extent) if ce.extent is not None else native_extent
        native_origin_offset = (list(ce.origin_offset) if ce.origin_offset is not None
                                else native_origin_offset)
        semantic_class = semantic_class or getattr(ce, "noun", None) or ce.label
        mass_kg = mass_kg if mass_kg is not None else ce.mass_kg
    elif kind == "usd" and native_extent is None and bounding_box is not None:
        native_extent = list(bounding_box)

    articulation = None
    if entry.get("articulation") is not None:
        articulation = dict(entry["articulation"])
        lower, upper = articulation.get("lower"), articulation.get("upper")
        openness = articulation.get("init_openness", 0.0)
        articulation["init_openness"] = float(openness)
        articulation["init_pos"] = (float(lower + openness * (upper - lower))
                                    if lower is not None and upper is not None else None)

    obj = ObjectSpec(
        name=entry["name"], role=role, kind=kind,
        position=entry.get("position", [0.0, 0.0, 0.0]),
        orientation=entry.get("orientation", list(IDENTITY_QUAT)),
        asset=entry.get("asset"), usd_path=entry.get("usd_path"), primitive=entry.get("primitive"),
        bounding_box=bounding_box, native_extent=native_extent,
        native_origin_offset=native_origin_offset,
        fixed_base=bool(entry.get("fixed_base", False)), articulation=articulation,
        semantic_class=semantic_class, mass_kg=mass_kg,
    )
    if "position" not in entry:
        if "relative_bbox_position" not in entry:
            raise KeyError(f"object {obj.name!r}: needs `position` or `relative_bbox_position`")
        rel = [float(v) for v in entry["relative_bbox_position"]]
        extent = env_extent(obj)
        z_half = extent[2] / 2.0 if extent is not None else 0.0
        obj.position = [spawn_bbox["x_min"] + rel[0], spawn_bbox["y_min"] + rel[1],
                        spawn_bbox["z"] + rel[2] + z_half]
    return obj


def fit_extent(extent, maximum_dim) -> tuple[list[float], bool]:
    """(``extent`` shrunk uniformly to a largest side of at most ``maximum_dim``, shrunk?)."""
    extent = np.asarray(extent, float)
    max_dim = float(np.max(extent))
    if max_dim <= 0:
        return [float(v) for v in extent], False
    factor = maximum_dim / max_dim
    if factor < 1.0:
        return [float(v) for v in extent * factor], True
    return [float(v) for v in extent], False


def object_cfgs(objects: list[ObjectSpec]) -> list[dict]:
    """Plain dicts for ``realm.common.placement`` (bounding_box = env-frame extent or the default)."""
    cfgs = []
    for obj in objects:
        extent = env_extent(obj)
        cfgs.append({
            "name": obj.name,
            "position": list(obj.position),
            "orientation": list(obj.orientation),
            "bounding_box": extent if extent is not None else list(DEFAULT_BBOX_EXTENT),
        })
    return cfgs


def apply_cfg_positions(spec, cfgs: list[dict]) -> None:
    """Write placed positions back; note objects that overflowed the spawn bbox. ``realm.common.placement`` rests a placed
    object's extent box on the support; where the planned box is the delivered collider's (``planned_z``), that is
    rested there instead."""
    for cfg in cfgs:
        obj = spec.object(cfg["name"])
        position = [float(v) for v in cfg["position"]]
        moved = position != obj.position
        obj.position = position
        if moved and obj.planned_z() is not None:
            obj.rest_bottom_at(position[2] - float(cfg["bounding_box"][2]) / 2)
        if cfg.get("tight"):
            spec.notes.append(f"placement: {cfg['name']} placed with a {PLACEMENT_FALLBACK_SEPARATION * 100:.0f} cm gap "
                              "(no room at the normal separation)")
        if cfg.get("overflow"):
            spec.notes.append(f"placement: {cfg['name']} did not fit in the spawn bbox; placed elsewhere on the support")


def object_category(obj: ObjectSpec, catalog) -> str | None:
    """Catalogue category of a simready object (None for primitives / plain USD)."""
    if obj.kind == "simready" and obj.asset:
        try:
            return catalog.get(obj.asset).category
        except KeyError:
            return None
    return None


def spec_from_entry(name: str, role: str, entry, position, orientation, *, maximum_dim=None,
                    fixed_base: bool = False) -> ObjectSpec:
    """An ObjectSpec for catalogue ``entry``; ``bounding_box`` set only to shrink an oversize draw."""
    bounding_box = None
    if entry.extent is not None and maximum_dim is not None:
        fitted, shrunk = fit_extent(entry.extent, maximum_dim)
        if shrunk:
            bounding_box = fitted
    return ObjectSpec(
        name=name, role=role, kind="simready", asset=entry.package,
        position=list(position), orientation=list(orientation),
        bounding_box=bounding_box,
        native_extent=list(entry.extent) if entry.extent is not None else None,
        native_origin_offset=list(entry.origin_offset) if entry.origin_offset is not None else None,
        fixed_base=fixed_base, semantic_class=getattr(entry, "noun", None) or entry.label,
        mass_kg=entry.mass_kg,
    )
