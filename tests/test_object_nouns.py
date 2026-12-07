"""Every noun an instruction uses for an object describes the asset that is rendered (realm.assets.nouns).

Host only: the twin task YAMLs, realm10_twins.yaml and the real SimReady catalogue. The stand-in registry
lives with the assets; where it is on this machine the YAMLs are also checked against it.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.assets.wrappers import REGISTRY_FILE, logical_path  # noqa: E402
from realm.assets.nouns import clash, colour_name, is_ambiguous, normalise, primitive_noun, standin_noun  # noqa: E402
from realm.config.shared import DRAWER_TASK_TYPES, DROID_SUITE  # noqa: E402
from realm.assets.nouns import object_noun  # noqa: E402
from realm.environments.perturbations.sb_noun import promotable  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from tests._sweeps import TYPE_TASKS, cases  # noqa: E402

SUITE_DIR = PROJECT_ROOT / "realm/config/tasks" / DROID_SUITE
TASKS = sorted(d.name for d in SUITE_DIR.iterdir() if (d / "default.yaml").exists())
TWINS = yaml.safe_load((PROJECT_ROOT / "realm/config/twins/realm10_twins.yaml").read_text())["tasks"]
REGISTRY = REGISTRY_FILE
SEEDS = (1234, 1235, 1236)
NUM_ENVS = 8

#: Base instructions whose noun is not the rendered object's, as {(task, role): (said, rendered)}. Empty since
#: put_banana_into_box got a box for its 1.x tray (2026-11-11); an entry here is an open defect, not a waiver.
KNOWN_BASE_MISMATCH = {}


def task_cfg(task):
    return yaml.safe_load((SUITE_DIR / task / "default.yaml").read_text())


def built_objects(task):
    "The objects the twin builder named (not the REALM-authored ones copied from the 2.x source)."
    choices = TWINS[task]["objects"]
    copied = {c["from_2x"] for c in choices.values() if "from_2x" in c}      # they keep their 2.x names
    objects = [o for o in task_cfg(task)["objects"] if o["name"] not in copied]
    assert all(o["name"] in choices for o in objects), task
    return objects


def plans(task, kind, catalog):
    for seed in SEEDS:
        plan = build_plan(f"{DROID_SUITE}/{task}/default.yaml", kind, NUM_ENVS, np.random.default_rng(seed),
                          catalog=catalog, seed=seed)
        for spec in plan.env_specs:
            yield seed, spec


# ------------------------------------------------------------------------------------------------
# the rule
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rgba, name", [
    ([0.1953125, 0.65625, 0.3203125, 1.0], "green"), ([0.8, 0.8, 0.2, 1.0], "yellow"), ([0.0, 0.0, 1.0, 1.0], "blue"),
    ([1.0, 0.5, 0.0, 1.0], "orange"), ([0.92, 0.90, 0.85, 1.0], "white"), ([0.85, 0.80, 0.70, 1.0], "white"),
    ([0.95, 0.85, 0.55, 1.0], "yellow"), ([0.5, 0.5, 0.5, 1.0], "gray"), ([0.05, 0.05, 0.05, 1.0], "black"),
    ([0.9, 0.1, 0.1, 1.0], "red"), ([0.45, 0.25, 0.1, 1.0], "brown"),
])
def test_colour_names(rgba, name):
    assert colour_name(rgba) == name


def test_a_primitive_is_named_by_what_it_shows():
    assert primitive_noun("cube", [0.85, 0.80, 0.70, 1.0], [0.05, 0.04, 0.03]) == "white block"     # the 1.x tea bag slot
    assert primitive_noun("cube", [0.95, 0.85, 0.55, 1.0], [0.08, 0.04, 0.0025]) == "yellow card"   # the 1.x ticket slot
    assert primitive_noun("cube", [0, 0, 1, 1]) == "blue block"
    assert primitive_noun("sphere", [0.9, 0.1, 0.1, 1.0]) == "red ball"
    with pytest.raises(KeyError):
        primitive_noun("cone", [1, 1, 1, 1])


def test_a_stand_in_is_named_by_its_own_asset(catalog):
    chips = {"package": "food_processed_chips_b01", "category": "bag_of_cookies"}
    assert standin_noun("food_processed_chips_b01", chips, catalog) == ("bag of chips",
                                                                        "catalogue:food_processed_chips_b01")
    cup = {"package": "dishware_cup_paper_a01", "noun": "paper cup"}       # the catalogue noun wins
    assert standin_noun("dishware_cup_paper_a01", cup, catalog)[0] == "cup"
    own = {"category": "chocolate_bar", "noun": "chocolate bar"}
    assert standin_noun("palatial_d00127_chocolate", own, catalog) == ("chocolate bar",
                                                                        "registry:palatial_d00127_chocolate")
    bare = {"category": "half_apple"}
    with pytest.raises(ValueError, match="noun:"):            # nothing says what this stand-in is
        standin_noun("palatial_d00489_lemon_half", bare, catalog)
    assert standin_noun("palatial_d00489_lemon_half", bare, catalog, "lemon half") == ("lemon half", "curated")


def test_nouns_that_cannot_tell_two_objects_apart():
    assert clash("white block", "White_block") and clash("cup", "white cup") and clash("water bottle", "bottle")
    assert clash("jar", "jar of puree")
    assert not clash("green block", "blue block") and not clash("orange", "orange block")
    assert not clash("white bottle", "water bottle") and not clash("lemon", "lemon half")
    assert is_ambiguous("cup", ["plate", "white cup"]) and not is_ambiguous("cup", ["plate", "wineglass"])


# ------------------------------------------------------------------------------------------------
# the twin task YAMLs carry the rule's nouns
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_twin_nouns_come_from_the_spawned_asset(task, catalog):
    registry = yaml.safe_load(REGISTRY.read_text()) if REGISTRY.exists() else None
    for o in built_objects(task):
        choice = TWINS[task]["objects"][o["name"]]
        noun, source = o["semantic_class"], o["noun_source"]
        where = f"{task}/{o['name']}"
        if source == "curated":
            assert choice["noun"] == noun, where
        elif source == "primitive":
            assert o["kind"] == "primitive" and "noun" not in choice, where
            assert noun == primitive_noun(o["primitive"]["shape"], o["primitive"]["rgba"], o["bounding_box"]), where
        elif source.startswith("catalogue:"):
            assert noun == catalog.get(source.split(":", 1)[1]).noun, where
        elif source.startswith("registry:"):
            key = source.split(":", 1)[1]
            assert key == choice["registry"] and noun == (registry or {}).get(key, {}).get("noun", noun), where
        else:
            raise AssertionError(f"{where}: unknown noun_source {source!r}")
        if o["kind"] == "primitive":
            assert o["primitive"]["label"] == noun, where
        elif "catalogue" in choice:         # a catalogue package spawned as itself: the noun is the package's
            assert (o["kind"], o["asset"]) == ("simready", choice["catalogue"]), where
            assert source == ("curated" if choice.get("noun") else f"catalogue:{choice['catalogue']}"), where
        elif registry is not None:          # the YAML's model is the object-list row the noun was derived from
            entry = registry[choice["registry"]]
            assert o["usd_path"].endswith(logical_path(choice["registry"])), where
            assert (noun, source) == standin_noun(choice["registry"], entry, catalog, choice.get("noun")), where


def test_a_slot_is_named_by_its_stand_in_not_by_the_1x_object():
    "The slots whose stand-in is another thing are named by the stand-in (the 1.x object's name is the slot's)."
    got = {(t, o["name"]): o["semantic_class"] for t in TASKS for o in built_objects(t)}
    assert got[("rotate_mug", "tea_bag")] == "white block"
    assert got[("rotate_mug", "bag_of_cookies")] == "bag of chips"
    assert got[("rotate_marker", "ticket")] == "yellow card"
    assert got[("pick_spoon", "half_apple")] == "lemon half"
    assert got[("pick_spoon", "beaker")] == "cup"
    assert got[("put_banana_into_box", "toy_dice1")] == "white block"


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_base_instruction_names_the_main_and_target_objects(task):
    cfg = task_cfg(task)
    by_role = {o["role"]: normalise(o["semantic_class"]) for o in cfg["objects"]}
    for role, key in (("main", "instruction_obj_to_replace"), ("target", "instruction_target_to_replace")):
        said = normalise(cfg.get(key) or "")
        if not said or role not in by_role:
            continue
        assert said in normalise(cfg["instruction"]), (task, key)
        agrees = said in by_role[role] or by_role[role] in said       # "spoon" names the teaspoon
        if (task, role) in KNOWN_BASE_MISMATCH:
            assert not agrees and KNOWN_BASE_MISMATCH[(task, role)] == (said, by_role[role]), "fixed: drop the entry"
        else:
            assert agrees, f"{task}: the instruction says {said!r}, the {role} object is a {by_role[role]!r}"


# ------------------------------------------------------------------------------------------------
# plans
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.sweep(*cases(task=TYPE_TASKS))
def test_sb_noun_names_one_object_that_is_there(task, catalog):
    cfg = task_cfg(task)
    if cfg["task_type"] in DRAWER_TASK_TYPES or not any(o["role"] == "distractor" for o in cfg["objects"]):
        pytest.skip("SB-NOUN picks a drawer / is refused here")
    default = {o.name: o for o in next(plans(task, "Default", catalog))[1].objects}
    yaml_noun = {o["name"]: normalise(o["semantic_class"]) for o in cfg["objects"]}
    promoted = set()
    for seed, spec in plans(task, "SB-NOUN", catalog):
        main = spec.main_object()
        noun = normalise(object_noun(main))
        assert noun == yaml_noun[main.name]                                           # the spawned asset's noun
        assert spec.instruction == cfg["instruction"].replace(cfg["instruction_obj_to_replace"], noun)
        assert not is_ambiguous(noun, (object_noun(o) for o in spec.objects if o is not main)), f"{task}: two {noun!r}"
        base_main = next(n for n, o in default.items() if o.role == "main")
        assert default[main.name].role == "distractor" and spec.object(base_main).role == "distractor"
        for o in spec.objects:                                                        # nothing moves, nothing is swapped
            d = default[o.name]
            assert (o.position, o.orientation, o.bounding_box, o.usd_path, o.primitive) == \
                (d.position, d.orientation, d.bounding_box, d.usd_path, d.primitive), (task, seed, o.name)
        promoted.add(main.name)
    eligible = {o.name for o in promotable(next(plans(task, "Default", catalog))[1])}
    assert promoted <= eligible and eligible, task


def test_sb_noun_skips_objects_that_share_a_noun(catalog):
    "Two identical dice: 'the white block' names neither, so neither is promoted."
    for task, twins in (("put_banana_into_box", {"toy_dice1", "toy_dice2"}), ("stack_cubes", {"toy_dice2"})):
        spec = next(plans(task, "Default", catalog))[1]
        distractors = {o.name for o in spec.distractors()}
        assert twins <= distractors and not twins & {o.name for o in promotable(spec)}
    assert {o.name for o in promotable(next(plans("stack_cubes", "Default", catalog))[1])} == {"cube4"}


def test_sb_noun_skips_an_object_that_is_already_in_the_target(catalog):
    "put_banana_into_box: the orange starts in the box, so 'put the orange in the box' is done at reset."
    spec = next(plans("put_banana_into_box", "Default", catalog))[1]
    assert "orange" in {o.name for o in spec.distractors()}
    assert {o.name for o in promotable(spec)} == {"lemon"}
    assert {s.instruction for _, s in plans("put_banana_into_box", "SB-NOUN", catalog)} == {"put the lemon in the box"}
    spec = next(plans("put_green_block_into_bowl", "Default", catalog))[1]     # nothing stands in the bowl
    assert len(promotable(spec)) == len(spec.distractors()) == 5


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("kind", ["SB-VRB", "VSB-NOBJ", "V-SC"])
@pytest.mark.sweep(dict(task="put_green_block_into_bowl", kind="VSB-NOBJ"), dict(task="rotate_mug", kind="VSB-NOBJ"),
                   dict(task="pick_spoon", kind="VSB-NOBJ"), dict(task="stack_cubes", kind="SB-VRB"),
                   *cases(task=["push_switch", "open_drawer", "close_drawer"], kind=["V-SC"]))
def test_a_catalogue_draw_carries_the_catalogue_noun(task, kind, catalog):
    "The objects SB-VRB / VSB-NOBJ / V-SC swap in are named by their own package, and the instruction says so."
    cfg = task_cfg(task)
    try:
        cells = list(plans(task, kind, catalog))
    except NotImplementedError:
        pytest.skip(f"{kind} refuses {task}")
    for _, spec in cells:
        for o in spec.objects:
            if o.kind == "simready":
                assert object_noun(o) == normalise(catalog.get(o.asset).noun), (task, kind, o.name)
        def others(obj):
            return [object_noun(o) for o in spec.objects if o is not obj]
        if kind == "VSB-NOBJ":
            assert spec.main_object().kind == "simready"
            taken = others(spec.main_object()) + [cfg.get("instruction_target_to_replace") or "-"]
            assert not is_ambiguous(object_noun(spec.main_object()), taken), (task, spec.instruction)
            assert spec.instruction == cfg["instruction"].replace(cfg["instruction_obj_to_replace"], object_noun(spec.main_object()))
        if kind == "SB-VRB" and spec.task_type in ("put", "stack") and spec.target_object() is not None \
                and spec.target_object().kind == "simready":
            assert spec.instruction.endswith(f"the {object_noun(spec.target_object())}"), spec.instruction
            taken = others(spec.target_object()) + [cfg["instruction_obj_to_replace"]]
            assert not is_ambiguous(object_noun(spec.target_object()), taken), (task, spec.instruction)
