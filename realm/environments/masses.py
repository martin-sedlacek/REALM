"""The mass (kg) an object spawns with, at plan time: REALM's mass rule on facts measured offline per asset."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

from realm.assets.mass_rule import decide, decide_articulated_body, decide_primitive, object_hint, solid_geometry
from realm.config.io import load_yaml

MASSES_PATH = Path(__file__).resolve().parents[1] / "config" / "objects" / "plan_masses.yaml"
#: A repo asset of the catalogue's ``custom`` section (``custom_assets/<name>/...``): its plan_masses.yaml key.
_CUSTOM_USD = re.compile(r"(?:^|/)custom_assets/([^/]+)/(?:[^/]+/)*[^/]+\.usda?$")


@lru_cache(maxsize=1)
def load_masses(path=None) -> dict:
    path = Path(path or MASSES_PATH)
    if not path.exists():
        return {}
    with open(path) as f:
        return (load_yaml(f) or {}).get("masses") or {}


@lru_cache(maxsize=1)
def _catalog():
    from realm.assets.catalog import Catalog

    return Catalog.load()


def mass_key(obj) -> str | None:
    """An object's plan_masses.yaml key: its top_profiles key (package, stand-in directory, shipped package),
    else the catalogue ``custom`` name of a repo asset (``custom_assets/<name>/...``)."""
    from realm.environments.resting import profile_key

    key = profile_key(obj)
    if key:
        return key
    m = _CUSTOM_USD.search(getattr(obj, "usd_path", None) or "")
    return m.group(1) if m else None


def entry_mass(entry: dict, hints=(), volume_scale: float = 1.0) -> float | None:
    """kg of one plan_masses.yaml entry with semantic ``hints`` at ``volume_scale``: ``mass_rule.decide``."""
    return decide(entry.get("bodies") or [], tuple(hints), volume_scale)


def authored_mass(entry: dict) -> float | None:
    """kg of an articulated object's bodies as authored: the sum, None when one has none."""
    masses = [b.get("authored_kg") for b in entry.get("bodies") or []]
    if not masses or any(not m or m <= 0 for m in masses):
        return None
    return float(sum(masses))


def articulated_mass(entry: dict, hints=(), volume_scale: float = 1.0) -> float | None:
    """kg an articulated object spawns with (``realm.sim.objects.normalizer_spawner``, both engines): each body's
    authored mass, or the mass rule for a body without one (``mass_rule.decide_articulated_body``); None when a
    body has neither."""
    total = 0.0
    for body in entry.get("bodies") or []:
        d = decide_articulated_body(body, tuple(hints), volume_scale)
        if d is None:
            return None
        total += d["mass_kg"]
    return total if total > 0 else None


def primitive_decision(obj) -> dict:
    """The mass rule for a primitive ``ObjectSpec`` as it spawns (``realm.sim.objects.primitive_spawner``, every
    robot and engine): its solid, the class its task entry (``primitive.material``) or hint names, else
    ``mass_rule.PRIMITIVE_DEFAULT_CLASS``; its own ``mass_kg`` kept within the rule's band."""
    from realm.sim.object_rules import cylinder_dims

    shape = obj.primitive["shape"]
    extent = [float(v) for v in obj.bounding_box]
    if shape == "sphere":
        dims = (0.5 * min(extent),)
    elif shape == "cylinder":
        _, radius, height = cylinder_dims(extent)
        dims = (radius, height)
    else:
        dims = extent
    volume, area = solid_geometry(shape, dims)
    return decide_primitive(volume, area, object_hint(obj), obj.primitive.get("material"),
                            float(obj.mass_kg) if obj.mass_kg else None)


def primitive_mass(obj) -> float:
    "kg a primitive ``ObjectSpec`` spawns with: :func:`primitive_decision`."
    return float(primitive_decision(obj)["mass_kg"])


def plan_mass(obj, masses=None) -> float | None:
    """kg the object spawns with, or None when unknown. ``obj``: an ``ObjectSpec``. One source with the spawn:
    the rule on the stored facts; for an articulated object its authored link masses, the rule for a link without."""
    if obj.kind == "primitive":
        return primitive_mass(obj)
    entry = (load_masses() if masses is None else masses).get(mass_key(obj) or "")
    if not entry:
        return float(obj.mass_kg) if obj.mass_kg else None
    sx, sy, sz = (float(v) for v in obj.scale)
    catalog = _catalog() if obj.kind == "simready" else None
    if obj.is_articulated:
        return articulated_mass(entry, object_hint(obj, catalog), sx * sy * sz)
    return entry_mass(entry, object_hint(obj, catalog), sx * sy * sz)
