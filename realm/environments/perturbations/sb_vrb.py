"""SB-VRB: draw a compatible task type, then a receiver, then rebuild the instruction (draws in that order)."""
from __future__ import annotations

from functools import lru_cache
from math import sqrt

from realm.assets import semantics
from realm.assets.catalog import RECEIVER_NATIVE_CEILING
from realm.assets.nouns import entry_noun, is_ambiguous, normalise, object_noun, scene_nouns
from realm.config.io import load_yaml
from realm.config.shared import PLACEMENT_TASK_TYPES, RECEIVER_MAX_DIM
from realm.environments.footprints import placement_region, spawn_centre
from realm.environments.legalize import replace_on_support
from realm.environments.resting import CONTAINER_SCALE_MARGIN, PROFILES_PATH
from realm.environments.object_specs import apply_cfg_positions, object_cfgs, spec_from_entry
from realm.environments.perturbations._context import refuse_if_unsupported
from realm.environments.perturbations.object_sampling import candidates, draw
from realm.common.geometry import compose_pose
from realm.common.placement import place_within

RECEIVER_NAME = "receiver"
#: Receivers by category, for packages the semantics inventory does not list (``allowed``).
INSIDE_CATEGORIES = frozenset(("bowl", "box", "basket", "cup", "mug", "glass", "wineglass", "goblet",
                               "paper_cup", "coffee_cup", "teacup", "tray", "frying_pan", "saucepot"))
ON_CATEGORIES = frozenset(("plate", "tray", "cutting_board", "box", "cube", "toy_cube", "block"))


@lru_cache(maxsize=1)
def measured_containers():
    return load_yaml(PROFILES_PATH.read_text())["containers"]


def support_orientation(entry, relation):
    """xyzw quaternion laying an ``on`` support on its broad face; extents stay in the asset frame."""
    if relation == "on":
        thin = min(range(3), key=lambda axis: entry.extent[axis])
        half = sqrt(.5)
        if thin == 0:
            return [0.0, half, 0.0, half]
        if thin == 1:
            return [half, 0.0, 0.0, half]
    return [0.0, 0.0, 0.0, 1.0]


def allowed(package, category, relation, *, max_dim=None):
    """NVIDIA by Q-codes (``inside`` also needs a basin open at the scale cap), others by category; no fallback."""
    if package in semantics.inventory()["packages"]:
        if not semantics.receiver_category(package, relation):
            return False
        if relation == "inside" and max_dim is not None:
            profile = measured_containers().get(package)
            if not profile:
                return False
            scale = min(1.0, RECEIVER_MAX_DIM / max_dim)
            return scale >= profile["open_above_scale"] * CONTAINER_SCALE_MARGIN
        return True
    return category in (INSIDE_CATEGORIES if relation == "inside" else ON_CATEGORIES)


def sb_vrb(spec, rng, ctx) -> None:
    refuse_if_unsupported(
        "SB-VRB", spec.task_type, ctx.unsupported,
        "the drawer configs declare no target object, so the perturbation would inject a "
        "'receiver' object that has no placeable position on a cabinet task. Do not 'fix' this by "
        "making it a no-op.")

    if spec.task_type not in ctx.compatibility_matrix:
        raise KeyError(
            f"SB-VRB: task_type {spec.task_type!r} is not in COMPATIBILITY_MATRIX "
            f"(known: {sorted(ctx.compatibility_matrix)}). Add it -- with an empty list if the "
            f"perturbation genuinely does not apply -- rather than leaving it absent.")
    available = ctx.compatibility_matrix[spec.task_type]
    if not available:
        spec.notes.append(f"SB-VRB: no-op, task_type {spec.task_type!r} is a deliberate opt-out")
        return

    original_task_type = spec.task_type
    new_task_type = available[int(rng.integers(len(available)))]
    relation = "inside" if new_task_type == "put" else "on"
    target_noun = ctx.task_cfg.get("instruction_target_to_replace", "")

    # Every env keeps a receiver slot, even pick/rotate: Newton needs one object topology per wave.
    if spec.target_object() is None:
        target_noun = _spawn_receiver(spec, rng, ctx, relation)
    elif original_task_type in PLACEMENT_TASK_TYPES:
        target_noun = _swap_target(spec, rng, ctx, relation)

    spec.task_type = new_task_type
    spec.instruction = _build_instruction(ctx, new_task_type, target_noun)
    spec.extras["sb_vrb"] = {"original_task_type": original_task_type, "new_task_type": new_task_type}
    spec.notes.append(f"SB-VRB: {original_task_type} -> {new_task_type}: {spec.instruction!r}")


def _sample_receiver(rng, ctx, relation, taken=frozenset(), excluded_codes=frozenset()):
    """Draw only among suitable, unambiguous receivers; fail explicitly when none exist."""
    pool = [e for e in candidates(ctx.catalog)
            if e.extent is not None
            and max(e.extent) <= RECEIVER_NATIVE_CEILING
            and allowed(e.package, e.category, relation, max_dim=max(e.extent))
            and not is_ambiguous(entry_noun(e), taken)
            and not semantics.package_codes(e.package) & excluded_codes]
    drawn = draw(rng, pool, 1)
    if not drawn:
        raise NotImplementedError(f"SB-VRB: no unambiguous {relation!r} receiver with a suitable category/opening")
    return drawn[0]


def _spawn_receiver(spec, rng, ctx, relation) -> str:
    entry = _sample_receiver(rng, ctx, relation, _taken(spec, ctx), _main_codes(spec))
    receiver = spec_from_entry(RECEIVER_NAME, "target", entry, spawn_centre(spec), support_orientation(entry, relation),
                               maximum_dim=RECEIVER_MAX_DIM)
    spec.objects.append(receiver)

    movables = spec.movable_objects() + [o for o in spec.objects if o.role == "immutable"]
    cfgs = object_cfgs(movables)
    existing = [o.name for o in movables if o.name != RECEIVER_NAME]
    # no room in the spawn bbox: a band one receiver wide around it, still within reach
    region, support = placement_region(spec, grow=RECEIVER_MAX_DIM)
    cfgs = place_within(region, cfgs, rng, main_object_names=existing, support=support)
    apply_cfg_positions(spec, cfgs)
    return object_noun(receiver)


def _swap_target(spec, rng, ctx, relation) -> str:
    target = spec.target_object()
    entry = _sample_receiver(rng, ctx, relation, _taken(spec, ctx, besides=(target.name,)), _main_codes(spec))
    orientation = compose_pose([0, 0, 0], target.orientation, [0, 0, 0], support_orientation(entry, relation))[1]
    new_target = spec_from_entry(target.name, "target", entry, target.position, orientation,
                                 maximum_dim=RECEIVER_MAX_DIM)
    replace_on_support(spec, new_target)
    return object_noun(new_target)


def _main_codes(spec):
    return semantics.package_codes(semantics.object_package(spec.main_object()))


def _taken(spec, ctx, besides=()) -> set:
    "Nouns a new receiver may not carry: the scene's objects' and the instruction's own object noun."
    return scene_nouns(spec, besides) | {normalise(ctx.task_cfg["instruction_obj_to_replace"])}


def _build_instruction(ctx, new_task_type: str, target_noun: str) -> str:
    obj = ctx.task_cfg["instruction_obj_to_replace"]
    verb = ctx.verb_phrase
    if new_task_type in ("rotate", "push", "pick", "open_drawer", "close_drawer"):
        instruction = f"{verb[new_task_type]} the {obj}"
    elif new_task_type == "stack":
        instruction = f"stack the {obj} on top of the {target_noun}"
    elif new_task_type == "put":
        instruction = f"put the {obj} into the {target_noun}"
    else:
        raise NotImplementedError(
            f"SB-VRB: no instruction phrasing for task_type {new_task_type!r}. It is reachable "
            f"from COMPATIBILITY_MATRIX, so add a branch here rather than widening the matrix alone.")
    return instruction.replace("_", " ")
