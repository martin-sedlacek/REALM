"""REALM's one mass rule, the same decision at plan time and at spawn on both engines (host-only).

Per body: the material class of each part (:func:`resolve_class`), the class density over its volume
basis (``mesh`` / ``solid`` / ``contents``) gives the estimate; an authored mass is kept only within
``PLAUSIBLE_MASS_RATIO`` of it (:data:`PIECES_MIN_RATIO` for a convex decomposition). Hint phrases live in
``realm/config/objects/mass_classes.yaml``. Densities in kg/m^3, volumes at scale 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
from typing import Iterable, NamedTuple, Optional, Sequence

from realm.config.shared import PLAUSIBLE_MASS_RATIO

#: A solid-basis part whose closed mesh fills less of its hull than this is a skin over a solid (a loaf
#: whose closed mesh is 63 cm^3): its hull counts.
SOLID_MIN_FILL = 0.3
#: Wall of an open mesh of a class without its own ``wall_m`` (m): the thinnest convex piece REALM's
#: collider ladder keeps (``colliders.MIN_PIECE_THICKNESS_M``).
DEFAULT_WALL_M = 0.003
DEFAULT_CLASS = "unknown"
#: A convex decomposition (at least four hulls) overstates a thin wall's volume, so an authored mass down to
#: this fraction of the estimate is kept (a frying pan: 0.95 kg against 8.2 kg of steel pieces).
PIECES_MIN_RATIO = 0.1
#: Version of this rule; recorded in plan_masses.yaml.
MASS_RULE_VERSION = "2026-11-22"


class MaterialClass(NamedTuple):
    """``density`` kg/m^3 over the volume ``basis``; ``wall_m`` for open meshes; ``sheet``: a closed mesh is walls."""
    density: float
    basis: str
    wall_m: float
    sheet: bool
    family: str


#: class -> MaterialClass: typical material densities; contents classes are effective densities over the hull.
CLASSES = {k: MaterialClass(*v) for k, v in {
    "steel": (7850.0, "mesh", 0.001, False, "metal"),
    "aluminium": (2700.0, "mesh", 0.001, False, "metal"),
    "glass": (2500.0, "mesh", 0.003, False, "glass"),
    "ceramic": (2300.0, "mesh", 0.004, False, "ceramic"),
    "plastic": (1100.0, "mesh", 0.002, False, "plastic"),
    "rubber": (1200.0, "mesh", 0.003, False, "plastic"),
    "wood": (700.0, "mesh", 0.005, False, "wood"),
    "cork": (240.0, "solid", 0.005, False, "wood"),
    "paper": (700.0, "mesh", 0.001, True, "paper"),
    "fabric": (300.0, "mesh", 0.002, True, "fabric"),
    "foam": (50.0, "solid", 0.005, False, "fabric"),
    "produce": (950.0, "solid", 0.003, False, "food"),
    "baked": (300.0, "solid", 0.003, False, "food"),
    "food": (1000.0, "solid", 0.003, False, "food"),
    "wax": (900.0, "solid", 0.003, False, "wax"),
    "stone": (2600.0, "solid", 0.005, False, "stone"),
    "liquid_filled": (1000.0, "contents", 0.001, False, "contents"),
    "packaged": (200.0, "contents", 0.001, False, "contents"),
    "inflated": (80.0, "contents", 0.003, False, "contents"),
    # No material known: walls of DEFAULT_WALL_M at water density, a closed mesh too (sheet), so the fallback
    # cannot weigh an unclassified solid at kilograms (an 18 x 31 x 6 cm part: 0.5 kg, not 2.7 kg as a solid).
    DEFAULT_CLASS: (1000.0, "mesh", DEFAULT_WALL_M, True, "unknown"),
}.items()}

#: Material words (in material binding names and in hints) -> class. ``metal`` / ``organic`` / ``plant`` name
#: a family; the hint refines them (:data:`FAMILY_DEFAULT`).
MATERIAL_WORDS = {
    "metal": "steel", "metallic": "steel", "steel": "steel", "stainless": "steel", "iron": "steel",
    "chrome": "steel", "galvanized": "steel", "brass": "steel", "copper": "steel", "bronze": "steel",
    "aluminum": "aluminium", "aluminium": "aluminium", "tin": "aluminium", "foil": "aluminium",
    "glass": "glass", "crystal": "glass",
    "ceramic": "ceramic", "porcelain": "ceramic", "clay": "ceramic", "mud": "ceramic", "terracotta": "ceramic",
    "stoneware": "ceramic", "earthenware": "ceramic",
    "plastic": "plastic", "vinil": "plastic", "vinyl": "plastic", "nylon": "plastic", "acrylic": "plastic",
    "polymer": "plastic", "bakelite": "plastic", "resin": "plastic", "silicone": "rubber", "rubber": "rubber",
    "wood": "wood", "wooden": "wood", "bamboo": "wood", "wicker": "wood", "rattan": "wood", "cork": "cork",
    "paper": "paper", "cardboard": "paper", "paperboard": "paper",
    "fabric": "fabric", "cloth": "fabric", "textile": "fabric", "cotton": "fabric", "wool": "fabric",
    "felt": "fabric", "leather": "fabric", "linen": "fabric",
    "foam": "foam", "sponge": "foam",
    "organic": "produce", "plant": "produce", "food": "food",
    "wax": "wax", "stone": "stone", "marble": "stone", "granite": "stone", "concrete": "stone",
}
#: Material words that name a family only: the hint's class wins within that family.
FAMILY_WORDS = {"metal", "metallic", "organic", "plant", "food"}

#: What a family word on its own resolves to when the hint names nothing in that family.
FAMILY_DEFAULT = {"metal": "steel", "food": "produce"}

#: The hint phrase tables (override phrases, look-alikes that are not overrides, category nouns -> class).
PHRASES_PATH = Path(__file__).resolve().parents[1] / "config" / "objects" / "mass_classes.yaml"


@dataclass(frozen=True)
class PhraseTables:
    """``mass_classes.yaml`` phrases: ``overrides`` in file order (first wins), ``not_overrides`` masked first,
``nouns`` longest phrase first."""
    overrides: tuple
    not_overrides: tuple
    nouns: tuple
    colours: tuple = ()

    @classmethod
    def from_dict(cls, data: dict) -> "PhraseTables":
        overrides = tuple((c, tuple(p)) for c, p in (data.get("override_phrases") or {}).items())
        nouns = [(p, c) for c, phrases in (data.get("noun_classes") or {}).items() for p in phrases]
        unknown = sorted(({c for c, _ in overrides} | {c for _, c in nouns}) - set(CLASSES))
        if unknown:
            raise ValueError(f"mass phrase tables name unknown classes {unknown} (known: {sorted(CLASSES)})")
        return cls(overrides, tuple(data.get("not_override_phrases") or ()),
                   tuple(sorted(nouns, key=lambda pc: -len(pc[0]))), tuple(data.get("colour_words") or ()))


@lru_cache(maxsize=4)
def phrase_tables(path=None) -> PhraseTables:
    "The :class:`PhraseTables` of ``path`` (default :data:`PHRASES_PATH`), read once."
    from realm.config.io import load_yaml

    with open(path or PHRASES_PATH) as f:
        return PhraseTables.from_dict(load_yaml(f) or {})


def normalise(text: Optional[str]) -> str:
    """Lower-case words of ``text``: ``m_opaque__metal__bottledWater_c01`` -> ``m opaque metal bottled water c01``."""
    if not text:
        return ""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _has(words: str, phrase: str) -> bool:
    return f" {phrase} " in f" {words} "


def material_class(names: Iterable) -> Optional[str]:
    """Material group key of weighted binding names (``family:metal@0.62+plastic@0.38``), None without a material word."""
    votes: dict = {}
    order = []
    for item in names:
        name, weight = (item if isinstance(item, (tuple, list)) else (item, 1.0))
        words = normalise(name).split()
        hit = next((w for w in words if w in MATERIAL_WORDS and w not in FAMILY_WORDS), None)
        hit = hit or next((w for w in words if w in MATERIAL_WORDS), None)
        if hit is None:
            continue
        key = "family:" + _family_of_word(hit) if hit in FAMILY_WORDS else MATERIAL_WORDS[hit]
        if key not in votes:
            order.append(key)
        votes[key] = votes.get(key, 0.0) + float(weight)
    if not votes:
        return None
    total = sum(votes.values())
    ranked = sorted(order, key=lambda k: -votes[k])        # stable: ties keep the first named
    if len(ranked) == 1:
        return ranked[0]
    return "+".join(f"{k}@{votes[k] / total:.2f}" for k in ranked)


def _family_of_word(word: str) -> str:
    return "metal" if word in ("metal", "metallic") else "food"


def override_class(hints: Sequence[str], tables: Optional[PhraseTables] = None) -> Optional[str]:
    "The contents / foam class a hint's override phrase names (``tables``: :func:`phrase_tables`), else None."
    tables = tables or phrase_tables()
    for hint in hints:
        words = normalise(hint)
        if not words:
            continue
        masked = words
        for phrase in tables.not_overrides:
            masked = f" {masked} ".replace(f" {phrase} ", " ").strip()
        for cls, phrases in tables.overrides:
            if any(_has(masked, p) for p in phrases):
                return cls
    return None


def hint_class(hints: Sequence[str], tables: Optional[PhraseTables] = None) -> Optional[str]:
    """Class a hint names without overriding: its material word, then its longest, rightmost noun; first hint wins."""
    tables = tables or phrase_tables()
    for hint in hints:
        words = normalise(hint)
        if not words:
            continue
        for w in words.split():
            if w in MATERIAL_WORDS and w not in FAMILY_WORDS:
                return MATERIAL_WORDS[w]
        # a colour word before another word is an adjective ("orange block"), unless nothing else names a noun
        split = words.split()
        masked = " ".join(w for i, w in enumerate(split) if not (w in tables.colours and i < len(split) - 1))
        best = _noun(masked, tables) if masked != words else None
        best = best or _noun(words, tables)
        if best:
            return best
    return None


def _noun(words: str, tables: PhraseTables) -> Optional[str]:
    "Class of the longest, rightmost noun phrase in ``words``, else None."
    best = None
    for phrase, cls in tables.nouns:
        if _has(words, phrase):
            at = f" {words} ".rfind(f" {phrase} ")
            if best is None or len(phrase) > len(best[0]) or (len(phrase) == len(best[0]) and at > best[2]):
                best = (phrase, cls, at)
    return best[1] if best else None


def resolve_class(stage_class: Optional[str], hints: Sequence[str], authored_density=None,
                  tables: Optional[PhraseTables] = None):
    """``(class, density kg/m^3, source)`` of one part group; a mixed group: heaviest class, weighted mean density."""
    override = override_class(hints, tables)
    if override:
        return override, CLASSES[override].density, "hint override"
    named = hint_class(hints, tables)

    def one(key):
        if key.startswith("family:"):
            family = key.split(":", 1)[1]
            return named if named and CLASSES[named].family == family else FAMILY_DEFAULT[family]
        return key

    if stage_class and "@" in stage_class:
        parts = [(one(k), float(w)) for k, w in (c.rsplit("@", 1) for c in stage_class.split("+"))]
        density = sum(CLASSES[c].density * w for c, w in parts) / sum(w for _, w in parts)
        return parts[0][0], density, "material binding (" + ", ".join(f"{c} {w:.2f}" for c, w in parts) + ")"
    if stage_class and stage_class.startswith("family:"):
        cls = one(stage_class)
        return cls, CLASSES[cls].density, f"material binding ({stage_class.split(':', 1)[1]})"
    if stage_class:
        return stage_class, CLASSES[stage_class].density, "material binding"
    if named:
        return named, CLASSES[named].density, "hint"
    if authored_density and authored_density > 0:
        return DEFAULT_CLASS, float(authored_density), "authored density"
    return DEFAULT_CLASS, CLASSES[DEFAULT_CLASS].density, "default"


def group_volume(group: dict, cls: str) -> float:
    """m^3 one part group contributes under ``cls``'s basis, at scale 1 (``contents`` is per body)."""
    material = CLASSES[cls]
    if material.basis == "solid":
        return float(group.get("solid_m3") or 0.0)
    shell = float(group.get("closed_m3") or 0.0)
    if material.sheet:
        shell = min(shell, float(group.get("closed_area_m2") or 0.0) * material.wall_m)
    return shell + float(group.get("open_area_m2") or 0.0) * material.wall_m


def decide_body(body: dict, hints: Sequence[str], volume_scale: float = 1.0) -> Optional[dict]:
    """The rule for one body's facts at scale 1: ``mass_kg``, ``estimate_kg``, ``authored_kg``, ``decision`` and
per-group detail; None when the body has no volume to weigh."""
    groups = body.get("groups") or {}
    rows, contents = [], None
    for key in sorted(groups):
        cls, density, source = resolve_class(key or None, hints, body.get("authored_density"))
        basis = CLASSES[cls].basis
        if basis == "contents":
            contents = (cls, density, source)
            continue
        volume = group_volume(groups[key], cls) * volume_scale
        rows.append(dict(group=key, **{"class": cls}, density=density, source=source, basis=basis,
                         volume_m3=volume, kg=density * volume))
    if contents is not None:
        # the hint override is the same for every group: the body's hull at the contents' density
        cls, density, source = contents
        volume = float(body.get("hull_m3") or 0.0) * volume_scale
        rows = [dict(group="*", **{"class": cls}, density=density, source=source, basis="contents",
                     volume_m3=volume, kg=density * volume)]
    estimate = sum(r["kg"] for r in rows)
    if not estimate > 0:
        return None
    authored = body.get("authored_kg")
    lo, hi = PLAUSIBLE_MASS_RATIO
    if body.get("convex_pieces"):
        lo = PIECES_MIN_RATIO
    keep = bool(authored and authored > 0 and lo * estimate <= authored <= hi * estimate)
    return dict(mass_kg=float(authored) if keep else estimate, estimate_kg=estimate,
                authored_kg=float(authored) if authored else None,
                decision="authored" if keep else "estimate", groups=rows)


def decide_articulated_body(body: dict, hints: Sequence[str], volume_scale: float = 1.0) -> Optional[dict]:
    """The rule for a link of an articulated object: its authored mass stands (the asset's articulation is kept as
    authored on both engines); a link with none takes :func:`decide_body`'s estimate, the same material-class
    decision every other body gets, instead of the engine's default density by omission."""
    authored = body.get("authored_kg")
    if authored and authored > 0:
        return dict(mass_kg=float(authored), estimate_kg=None, authored_kg=float(authored),
                    decision="authored (articulated)", groups=[])
    return decide_body(body, hints, volume_scale)


def decide(bodies: Sequence[dict], hints: Sequence[str], volume_scale: float = 1.0) -> Optional[float]:
    "Total kg of an asset's movable bodies (:func:`decide_body`), None when none can be weighed."
    total = 0.0
    for body in bodies or ():
        d = decide_body(body, hints, volume_scale)
        if d:
            total += d["mass_kg"]
    return total if total > 0 else None


#: Class of a primitive body (a DROID primitive) whose task entry names no ``material`` and whose hint names no
#: class: declared, not the water-density ``unknown``; the value census lists every body that takes it.
PRIMITIVE_DEFAULT_CLASS = "plastic"
#: Class of a pour task's balls unless its rubric names one (``rubric.ball_material``): solid plastic pellets
#: (a 3 mm ball: 0.12 g). ``foam`` (50 kg/m^3) would give 6 mg.
BALL_DEFAULT_CLASS = "plastic"


def solid_geometry(shape: str, dims) -> tuple:
    """(volume m^3, surface m^2) of a solid primitive: ``cube`` (x, y, z), ``sphere`` (r,), ``cylinder`` (r, h)."""
    shape = shape.lower()
    if shape in ("cube", "box", "cuboid"):
        x, y, z = (float(v) for v in dims)
        return x * y * z, 2.0 * (x * y + y * z + x * z)
    if shape == "sphere":
        (r,) = (float(v) for v in dims)
        return 4.0 / 3.0 * math.pi * r * r * r, 4.0 * math.pi * r * r
    if shape == "cylinder":
        r, h = (float(v) for v in dims)
        return math.pi * r * r * h, 2.0 * math.pi * r * (r + h)
    raise ValueError(f"unknown primitive shape {shape!r}")


def decide_primitive(volume_m3: float, area_m2: float, hints: Sequence[str] = (), material: Optional[str] = None,
                     authored_kg=None, default: str = PRIMITIVE_DEFAULT_CLASS) -> dict:
    """The rule for one solid primitive body (a closed mesh of ``volume_m3`` and ``area_m2``): its class from the task
    entry's ``material``, else what ``hints`` name (:func:`resolve_class`), else ``default``; an ``authored_kg`` is
    kept within :data:`PLAUSIBLE_MASS_RATIO` of the estimate. :func:`decide_body`'s dict, each group's ``source``
    saying which of the three named the class (``task entry`` / the hint's / ``declared default``)."""
    if material is not None and material not in CLASSES:
        raise ValueError(f"unknown material class {material!r} (known: {sorted(CLASSES)})")
    named = material is None and (override_class(hints) or hint_class(hints))
    key = material or ("" if named else default)
    facts = dict(groups={key: dict(closed_m3=float(volume_m3), closed_area_m2=float(area_m2), open_area_m2=0.0,
                                   solid_m3=float(volume_m3))},
                 hull_m3=float(volume_m3), authored_kg=authored_kg, authored_density=None, convex_pieces=False)
    d = decide_body(facts, () if material else tuple(hints), 1.0)
    source = "task entry" if material else (None if named else "declared default")
    if source:
        for g in d["groups"]:
            g["source"] = source
    return d


def ball_decision(spec: dict, radius: float) -> dict:
    """The rule for one pour ball of ``radius`` (m) of a shared task ``spec``: a solid sphere of the class its rubric
    names (``rubric.ball_material``), else :data:`BALL_DEFAULT_CLASS` (``realm.sim.bimanual.scene.foam_balls``)."""
    volume, area = solid_geometry("sphere", (radius,))
    return decide_primitive(volume, area, (), (spec.get("rubric") or {}).get("ball_material"), None,
                            default=BALL_DEFAULT_CLASS)


def object_hint(obj, catalog=None) -> tuple:
    """Semantic hint (noun, catalogue category, name) of a DROID ``ObjectSpec``; a stand-in and its shipped package match."""
    category = None
    if getattr(obj, "kind", None) == "simready" and getattr(obj, "asset", None):
        try:
            if catalog is None:
                from realm.assets.catalog import Catalog

                catalog = Catalog.load()
            category = catalog.get(obj.asset).category
        except Exception:  # noqa: BLE001 - an unknown package has no category
            category = None
    return tuple(h for h in (getattr(obj, "semantic_class", None), category, getattr(obj, "name", None)) if h)


def shared_object_hint(o: dict) -> tuple:
    """Semantic hint of a shared-engine object: its DROID source's (twins), else its asset's noun / category, then name."""
    asset = o.get("asset") or {}
    inner = asset.get("object") if isinstance(asset, dict) else None
    if isinstance(inner, dict):
        return tuple(h for h in (inner.get("semantic_class"), inner.get("name") or o.get("name")) if h)
    if not isinstance(asset, dict):
        return tuple(h for h in (o.get("name"),) if h)
    return tuple(h for h in (asset.get("semantic_class") or asset.get("noun"), asset.get("category"),
                             o.get("name")) if h)
