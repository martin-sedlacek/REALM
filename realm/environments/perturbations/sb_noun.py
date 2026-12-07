"""SB-NOUN: promote an unambiguous distractor to main (one draw); drawers re-point the joint by location."""
from __future__ import annotations

from realm.assets.nouns import is_ambiguous, object_noun
from realm.config.shared import DRAWER_LOCATION_ADJECTIVES, DRAWER_TASK_TYPES
from realm.environments.footprints import env_extent
from realm.environments.perturbations._context import refuse_if_unsupported


#: Numerical slack (m) of "does not rest below ``under``'s bottom" in ``_stands_on``.
_BOTTOM_TOL_M = 1e-6


def sb_noun(spec, rng, ctx) -> None:
    refuse_if_unsupported("SB-NOUN", spec.task_type, ctx.unsupported,
                          "the task has no distractor that could become the main object.")
    base_instruction = ctx.task_cfg["instruction"]

    if spec.task_type in DRAWER_TASK_TYPES:
        adjective = str(rng.choice(list(DRAWER_LOCATION_ADJECTIVES)))
        spec.instruction = base_instruction.replace("top", adjective)
        main = spec.main_object()
        table = (main.articulation or {}).get("joints_by_location") or {}
        if adjective not in table:
            raise KeyError(f"SB-NOUN: {main.name!r} articulation has no joints_by_location[{adjective!r}]")
        main.articulation["joint"] = table[adjective]
        spec.notes.append(f"SB-NOUN: drawer -> {adjective} ({table[adjective]})")
        return

    distractors = spec.distractors()
    if not distractors:
        raise ValueError(f"SB-NOUN: {spec.task} has no distractor to promote")
    candidates = promotable(spec)
    if not candidates:
        raise ValueError(f"SB-NOUN: {spec.task} has no distractor an instruction could ask for "
                         "(each shares its noun with another object or already stands on the target)")
    new_main = candidates[int(rng.integers(len(candidates)))]
    old_main = spec.main_object()
    old_main.role = "distractor"
    new_main.role = "main"
    noun = object_noun(new_main)
    spec.instruction = base_instruction.replace(ctx.task_cfg["instruction_obj_to_replace"], noun).replace("_", " ")
    spec.notes.append(f"SB-NOUN: main {old_main.name} -> {new_main.name} ({noun})")


def promotable(spec) -> list:
    """Distractors whose noun no other object shares and that do not already stand in or on the target."""
    nouns = {o.name: object_noun(o) for o in spec.objects}
    target = spec.target_object()
    return [d for d in spec.distractors()
            if not is_ambiguous(nouns[d.name], (n for name, n in nouns.items() if name != d.name))
            and not (target is not None and _stands_on(d, target))]


def _stands_on(obj, under) -> bool:
    "``obj``'s centre is over ``under``'s footprint and it does not rest below ``under``'s bottom."
    extent = env_extent(under)
    if extent is None or obj.bottom is None or under.bottom is None:
        return False
    over = all(abs(obj.position[i] - under.position[i]) <= extent[i] / 2 for i in (0, 1))
    return over and obj.bottom >= under.bottom - _BOTTOM_TOL_M
