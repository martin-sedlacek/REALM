"""REALM's one contact-material rule: every object's friction and restitution by its material class (host-only).

One classification with the mass rule (:mod:`realm.assets.mass_rule`): an object's class is decided on the host
from data in ``realm/config/objects/`` and is the same on every engine, never per object:

1. the material its asset's bindings name (``plan_masses.yaml`` groups, the group with the most collider surface;
   a family word such as ``metal`` refined by the hint), the same facts the mass rule weighs;
2. else the class its semantic hint names (``mass_rule.hint_class``: a material word, then a category noun);
3. else a contact noun (``contact_classes.yaml``: furniture and the nouns the mass rule leaves to its contents
   override, e.g. ``bottle``);
4. else :data:`DEFAULT_CLASS` (tests/test_contact_material.py: no object of any list lands there).

The mass rule's contents override (a can is weighed as its liquid) is skipped: friction is the surface's.

Every class steps with one coefficient (static = dynamic: MuJoCo has one sliding coefficient and Newton's USD
import reads the dynamic one), restitution 0 and the combine rule ``max`` on both friction and restitution
(MuJoCo, and so Newton / MuJoCo-Warp, combines a pair by the larger coefficient and has no per-pair average;
PhysX is set to the same through ``physxMaterial:frictionCombineMode``). A value is the coefficient of that
material against a dry wooden / laminate table top; under ``max`` a pair steps with the larger of its two.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from realm.assets.mass_rule import (CLASSES, PRIMITIVE_DEFAULT_CLASS, PhraseTables, hint_class, normalise, object_hint,
                                    phrase_tables, resolve_class, shared_object_hint)
from realm.config.io import load_yaml
from realm.environments.masses import load_masses, mass_key
from realm.environments.task_specs import asset_key

ETB = "Engineering ToolBox, Friction and Friction Coefficients (https://www.engineeringtoolbox.com/friction-coefficients-d_778.html)"
MYRTLE = "Ghasemi et al., myrtle fruit on plywood, Table 6 (https://pmc.ncbi.nlm.nih.gov/articles/PMC3550880/table/Tab6)"
NOUNS_PATH = Path(__file__).resolve().parents[1] / "config" / "objects" / "contact_classes.yaml"

#: The one combine rule of every engine, friction and restitution (MuJoCo's geom-pair rule; PhysX set to it).
COMBINE = "max"
#: Restitution of every class: MuJoCo(-Warp) steps no restitution coefficient (contacts are soft, solref), so any
#: other value would bounce on PhysX only (Simulation-Truth: bag_of_cookies 0.4 rebounds 8-19 % on PhysX, < 0.5 %
#: on Newton).
RESTITUTION = 0.0
#: The class of an object no rule classifies (none of the object lists; tests check it).
DEFAULT_CLASS = "unknown"
#: The coefficient of every shape REALM declares nothing else for: robot links, the DROID Robotiq pads (REALM
#: declares no pad friction for DROID; the shared robots' pads keep ``step_rules.pad_mu``) and the ground planes.
#: Newton's default shape coefficient, which Newton stepped on all of them before (PhysX stepped its scene default
#: 0.5); bound at spawn on both engines (``realm.sim.materials.bind_default_material``, the ground spawners).
DEFAULT_MU = 1.0


class ContactClass(NamedTuple):
    "``mu`` (static = dynamic) of the class against dry wood, where it comes from and why."
    mu: float
    source: Optional[str]
    note: str


#: mass-rule class -> ContactClass. ``source`` None: no published value; the note names the row used instead.
TABLE = {
    "steel": ContactClass(0.4, ETB, "wood on clean metal 0.2-0.6"),
    "aluminium": ContactClass(0.4, ETB, "wood on clean metal 0.2-0.6"),
    "glass": ContactClass(0.5, ETB, "glass on metal 0.5-0.7; no glass-on-wood row"),
    "ceramic": ContactClass(0.5, None, "no ceramic row: a glazed surface takes the glass value"),
    "plastic": ContactClass(0.35, ETB, "polystyrene on steel 0.3-0.35; no plastic-on-wood row"),
    "rubber": ContactClass(0.7, ETB, "rubber on cardboard 0.5-0.8, on dry concrete 0.6-0.85"),
    "wood": ContactClass(0.4, ETB, "wood on clean wood 0.25-0.5"),
    "cork": ContactClass(0.4, None, "no cork row: the wood value"),
    "paper": ContactClass(0.2, ETB, "paper on cast iron 0.20; no paper-on-wood row"),
    "fabric": ContactClass(0.35, ETB, "leather on wood 0.3-0.4 (the only textile-like row)"),
    "foam": ContactClass(0.7, None, "no foam row: the rubber value"),
    "produce": ContactClass(0.3, MYRTLE, "fruit on plywood 0.28-0.33"),
    "baked": ContactClass(0.3, None, "no row: the produce value"),
    "food": ContactClass(0.3, None, "no row: the produce value"),
    "wax": ContactClass(0.35, None, "no row: the plastic value"),
    "stone": ContactClass(0.6, ETB, "wood on brick 0.6, on concrete 0.62"),
    DEFAULT_CLASS: ContactClass(0.4, None, "no material known: the wood / metal value"),
}


def _surface_tables(tables: Optional[PhraseTables] = None) -> PhraseTables:
    "The mass rule's phrase tables without the contents override: what the surface is made of, not what it holds."
    return replace(tables or phrase_tables(), overrides=())


@lru_cache(maxsize=8)
def contact_nouns(path=None, section: str = "noun_classes") -> PhraseTables:
    "One ``contact_classes.yaml`` section (``noun_classes`` or ``override_classes``) as :class:`PhraseTables`, read once."
    with open(path or NOUNS_PATH) as f:
        return PhraseTables.from_dict({"noun_classes": (load_yaml(f) or {}).get(section) or {}})


def _named(hints, tables) -> Optional[str]:
    """The class of the first hint that holds one of ``tables``' nouns (the longest, then the rightmost: the
    mass rule's noun match, without its material words)."""
    for hint in hints:
        words = f" {normalise(hint)} "
        best = None
        for phrase, cls in tables.nouns:
            at = words.rfind(f" {phrase} ")
            if at >= 0 and (best is None or len(phrase) > len(best[0]) or (len(phrase) == len(best[0]) and at > best[2])):
                best = (phrase, cls, at)
        if best:
            return best[1]
    return None


def binding_key(entry: Optional[dict]) -> Optional[str]:
    """The material-group key (``plan_masses.yaml``) covering the most collider surface of an asset's bodies, None
    when no binding names a material."""
    area: dict = {}
    for body in (entry or {}).get("bodies") or ():
        for key, group in (body.get("groups") or {}).items():
            if key:
                area[key] = area.get(key, 0.0) + float(group.get("closed_area_m2") or 0.0) \
                    + float(group.get("open_area_m2") or 0.0)
    if not area:
        return None
    return max(sorted(area), key=lambda k: area[k])          # sorted: ties resolve by name, not dict order


def contact_class(hints: Sequence[str], entry: Optional[dict] = None, tables: Optional[PhraseTables] = None,
                  nouns: Optional[PhraseTables] = None) -> tuple:
    """``(class, source)`` of an object: a contact override noun, else its asset's bindings (``entry``: its
    ``plan_masses.yaml`` entry), else its hint's class, else a contact noun, else :data:`DEFAULT_CLASS`."""
    hints = tuple(h for h in hints if h)
    forced = _named(hints, contact_nouns(section="override_classes"))
    if forced:
        return forced, "contact override"
    surface = _surface_tables(tables)
    key = binding_key(entry)
    if key:
        return resolve_class(key, hints, tables=surface)[0], f"material binding ({key})"
    named = hint_class(hints, surface)
    if named:
        return named, "hint"
    named = hint_class(hints, nouns or contact_nouns())
    if named:
        return named, "contact noun"
    return DEFAULT_CLASS, "default"


def material(cls: str) -> dict:
    """Isaac Lab ``RigidBodyMaterialCfg`` keywords of ``cls``: one coefficient, restitution 0, ``max`` combine.
    Every engine gets these same attributes (``realm.sim.materials.usd_material_attributes``)."""
    return contact_material(TABLE[cls].mu)


def contact_material(mu: float) -> dict:
    "``RigidBodyMaterialCfg`` keywords of one coefficient ``mu`` under the one combine rule (supports, pads too)."
    return dict(static_friction=float(mu), dynamic_friction=float(mu), restitution=RESTITUTION,
                friction_combine_mode=COMBINE, restitution_combine_mode=COMBINE)


def default_material() -> dict:
    "``RigidBodyMaterialCfg`` keywords of every shape without a declared material (:data:`DEFAULT_MU`)."
    return contact_material(DEFAULT_MU)


def entry_of(obj) -> Optional[dict]:
    "An ``ObjectSpec``'s ``plan_masses.yaml`` entry (``realm.environments.masses.mass_key``), None without one."
    if getattr(obj, "kind", None) == "primitive":
        return None
    return load_masses().get(mass_key(obj) or "")


def object_class(obj, catalog=None) -> tuple:
    """``(class, source)`` of a DROID ``ObjectSpec`` (its hint: ``mass_rule.object_hint``). A primitive takes the
    class its mass is weighed with when the task entry names one (``primitive.material``), and the mass rule's
    primitive default (``mass_rule.PRIMITIVE_DEFAULT_CLASS``) where nothing else names one."""
    primitive = getattr(obj, "primitive", None) if getattr(obj, "kind", None) == "primitive" else None
    if primitive and primitive.get("material"):
        return primitive["material"], "task entry"
    cls, source = contact_class(object_hint(obj, catalog), entry_of(obj))
    if primitive is not None and cls == DEFAULT_CLASS:
        return PRIMITIVE_DEFAULT_CLASS, "primitive default"
    return cls, source


def object_material(obj, catalog=None) -> dict:
    "``RigidBodyMaterialCfg`` keywords a DROID ``ObjectSpec`` spawns with, on every engine."
    return material(object_class(obj, catalog)[0])


def shared_class(o: dict) -> tuple:
    "``(class, source)`` of a shared-engine object (``mass_rule.shared_object_hint``; a registry row's facts)."
    asset = o.get("asset") or {}
    key = asset_key(asset) if isinstance(asset, dict) else None
    entry = load_masses().get(f"registry/{key}") if key else None
    return contact_class(shared_object_hint(o), entry)


def shared_material(o: dict) -> dict:
    "``RigidBodyMaterialCfg`` keywords a shared-engine object spawns with, on every engine."
    return material(shared_class(o)[0])


def rows() -> list:
    "The table as rows for docs and tests: class, mu, restitution, combine, source, note."
    return [dict(cls=c, mu=m.mu, restitution=RESTITUTION, combine=COMBINE, source=m.source or "no source",
                 note=m.note) for c, m in TABLE.items()]


assert set(TABLE) >= {c for c, m in CLASSES.items() if m.basis != "contents"}, "every surface class needs a value"
