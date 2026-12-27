"""The noun an instruction uses for an object describes the asset that is rendered (wiki/Tasks-and-Perturbations.md).

A primitive is named by its colour and shape; a stand-in model by a curated noun, its package's catalogue noun,
or its object-list row's ``noun``. A noun that clashes with another object's in the scene is never drawn.
"""
from __future__ import annotations

import colorsys
from typing import TYPE_CHECKING, Optional
from collections.abc import Iterable, Sequence


if TYPE_CHECKING:
    from realm.environments.spec import ObjectSpec

#: A box this thin (m) and at most this fraction of its next side reads as a card, not a block.
CARD_MAX_THICKNESS = 0.005
CARD_MAX_ASPECT = 0.125

SHAPE_NOUNS = {"cube": "block", "cylinder": "cylinder", "sphere": "ball"}

# Upper hue bound (degrees) -> colour word, for saturated colours.
_HUES = ((15, "red"), (40, "orange"), (70, "yellow"), (170, "green"), (200, "cyan"), (260, "blue"),
         (290, "purple"), (335, "pink"), (360, "red"))


def colour_name(rgba: Sequence[float]) -> str:
    """The plain colour word of a display colour (rgb in 0..1; alpha ignored)."""
    r, g, b = (min(1.0, max(0.0, float(v))) for v in rgba[:3])
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if val < 0.2:
        return "black"
    if sat < 0.25:
        return "white" if val > 0.75 else "gray"
    deg = hue * 360.0
    name = next(word for bound, word in _HUES if deg < bound)
    if name == "orange" and val < 0.6:
        return "brown"
    return name


def primitive_noun(shape: str, rgba: Sequence[float], extent: Optional[Sequence[float]] = None) -> str:
    """What a coloured primitive looks like: ``<colour> <shape>``; a thin flat box is a card."""
    if shape not in SHAPE_NOUNS:
        raise KeyError(f"no noun for primitive shape {shape!r} (known: {sorted(SHAPE_NOUNS)})")
    noun = SHAPE_NOUNS[shape]
    if shape == "cube" and extent is not None:
        thin, mid, _ = sorted(float(v) for v in extent)
        if thin <= CARD_MAX_THICKNESS and thin <= CARD_MAX_ASPECT * mid:
            noun = "card"
    return f"{colour_name(rgba)} {noun}"


def standin_noun(registry_key: str, registry_entry: dict, catalog, curated: Optional[str] = None) -> tuple:
    """(noun, source: ``curated`` / ``catalogue:<package>`` / ``registry:<key>``) of an object-list row; raises when
    unknown. A row is named by its package's catalogue noun, else by its own ``noun``."""
    if curated:
        return str(curated), "curated"
    package = registry_entry.get("package")
    try:
        return catalog.get(package).noun, f"catalogue:{package}"
    except KeyError:
        pass
    if registry_entry.get("noun"):
        return str(registry_entry["noun"]), f"registry:{registry_key}"
    raise ValueError(
        f"{registry_key}: the row names neither a catalogue package nor a `noun`, so nothing says what this "
        f"stand-in is -- give the object a `noun:` in realm10_twins.yaml")


def head(noun: str) -> str:
    """The word that names the kind of thing: "cup" of "white cup", "jar" of "jar of puree"."""
    return normalise(noun).split(" of ")[0].split()[-1]


def clash(a: str, b: str) -> bool:
    """Equal nouns, or one the other's bare kind ("the cup" beside a "white cup"); "green" / "blue block" are distinct."""
    a, b = normalise(a), normalise(b)
    return a == b or (head(a) == head(b) and (a == head(a) or b == head(b)))


def is_ambiguous(noun: str, others: Iterable[str]) -> bool:
    """``noun`` clashes with the noun of another object of the scene (``others``: the other objects' nouns)."""
    return any(clash(noun, other) for other in others)


def normalise(noun: str) -> str:
    return " ".join(str(noun).replace("_", " ").lower().split())


def object_noun(obj: ObjectSpec) -> str:
    """``obj``'s instruction noun: its ``semantic_class``, then a primitive's label, then its name."""
    if obj.semantic_class:
        noun = obj.semantic_class
    elif obj.primitive and obj.primitive.get("label"):
        noun = obj.primitive["label"]
    else:
        noun = obj.name
    return str(noun).replace("_", " ")


def entry_noun(entry) -> str:
    """The noun of a catalogue entry (what ``spec_from_entry`` gives the object it makes)."""
    return str(getattr(entry, "noun", None) or entry.label).replace("_", " ")


def scene_nouns(spec, besides=()) -> set:
    """Normalised nouns of the scene's objects, without the objects named in ``besides``."""
    return {normalise(object_noun(o)) for o in spec.objects if o.name not in besides}


def unambiguous(entries, taken: set) -> list:
    """The catalogue entries whose noun clashes with no object of the scene (``taken``: ``scene_nouns``)."""
    return [e for e in entries if not is_ambiguous(entry_noun(e), taken)]
