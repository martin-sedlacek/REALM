"""REALM's one contact-material rule (realm/assets/contact_material.py), host only, plain inputs.

Every object of every list resolves to a material class by rule (no per-object value), a registry stand-in and the
SimReady package PhysX spawns in its place resolve to the same class, and every engine gets the same attributes:
one coefficient, restitution 0, combine ``max``.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from realm.assets import contact_material as C
from realm.assets.mass_rule import CLASSES
from realm.environments.masses import load_masses
from realm.environments.spec import ObjectSpec

ROOT = Path(__file__).resolve().parents[1]
OBJECTS = ROOT / "realm/config/objects/objects.yaml"
#: Task primitives named by their shape only: no material is known, they take the default class.
SHAPE_ONLY = {"cube", "cube2", "cube4", "obj", "cylinder_1", "cylinder_2", "cylinder_3", "cube_1", "cube_2",
              "part_1", "part_2", "part_3"}


def _rows():
    return yaml.safe_load(OBJECTS.read_text())


def _spec(**kw):
    base = dict(name="x", role="distractor", kind="usd", position=[0, 0, 0])
    return ObjectSpec(**{**base, **kw})


def test_every_class_steps_with_one_coefficient_restitution_zero_and_max():
    for cls in C.TABLE:
        m = C.material(cls)
        assert m["static_friction"] == m["dynamic_friction"] == C.TABLE[cls].mu, cls
        assert m["restitution"] == 0.0 and m["friction_combine_mode"] == m["restitution_combine_mode"] == "max"
        assert 0.1 <= C.TABLE[cls].mu <= 1.0, cls
        assert C.TABLE[cls].note, cls             # every value says where it comes from, or which row stands in
    surface = {c for c, m in CLASSES.items() if m.basis != "contents"}
    assert set(C.TABLE) == surface, "one value per surface class of the mass rule"
    assert C.COMBINE == "max"                     # MuJoCo's only pair rule; PhysX set to it


def test_the_rule_order():
    tables_entry = dict(bodies=[dict(groups={"": dict(closed_area_m2=1.0),
                                              "plastic@0.80+family:metal@0.20": dict(closed_area_m2=0.1),
                                              "glass": dict(closed_area_m2=0.5)})])
    # 1. the binding group with the most collider surface (unnamed groups ignored), family refined by the hint
    assert C.contact_class(("teaspoon",), tables_entry) == ("glass", "material binding (glass)")
    metal = dict(bodies=[dict(groups={"family:metal": dict(closed_area_m2=1.0)})])
    assert C.contact_class(("can",), metal)[0] == "steel"
    # 2. the hint's class; the mass rule's contents override is skipped (a can is weighed as its liquid)
    assert C.contact_class(("teaspoon",)) == ("steel", "hint")
    assert C.contact_class(("can of soda",)) == ("aluminium", "contact noun")
    assert C.contact_class(("water bottle",))[0] == "plastic" and C.contact_class(("bottle of wine",))[0] == "glass"
    # 3. contact nouns: furniture
    assert C.contact_class(("breakfast table",)) == ("wood", "contact noun")
    # 4. nothing known
    assert C.contact_class(("thing",)) == (C.DEFAULT_CLASS, "default")


def test_every_object_list_row_resolves():
    masses = load_masses()
    unassigned = {}
    for row, item in _rows().items():
        cls, source = C.contact_class((item["category"].replace("_", " "), row), masses.get(f"registry/{row}"))
        if cls == C.DEFAULT_CLASS:
            unassigned[row] = item["category"]
    assert not unassigned, "add the category to contact_classes.yaml (or mass_classes.yaml)"


def test_a_stand_in_and_its_shipped_package_resolve_to_one_class():
    """PhysX spawns the SimReady package behind a registry stand-in (realm.assets.shipped), Newton the stand-in: the
    class (and so the attributes) must not depend on which one spawns."""
    masses = load_masses()
    pairs = 0
    for row, item in _rows().items():
        pkg = item.get("package")
        if not pkg or pkg not in masses or f"registry/{row}" not in masses:
            continue
        hints = ("semantic noun", item["category"].replace("_", " "))
        wrapper = _spec(usd_path=f"${{REALM_ASSET_ROOT}}/bimanual/assets/objects/{row}/model.usda",
                        semantic_class=hints[1])
        shipped = dataclasses.replace(wrapper, usd_path=f"${{REALM_ASSET_ROOT}}/simready/{pkg}/simready_usd/sm_{pkg}_01.usd")
        assert C.entry_of(wrapper) is masses[f"registry/{row}"] and C.entry_of(shipped) is masses[pkg]
        assert C.object_class(wrapper) == C.object_class(shipped), row
        assert C.object_material(wrapper) == C.object_material(shipped), row
        pairs += 1
    assert pairs > 30


def test_every_catalogue_package_resolves():
    from realm.assets.catalog import Catalog

    masses = load_masses()
    unassigned = [e.package for e in Catalog.load()
                  if C.contact_class((e.noun, e.category, e.package), masses.get(e.package))[0] == C.DEFAULT_CLASS]
    assert not unassigned


def _stage_and_task_objects():
    for path in sorted((ROOT / "realm/config/stages").glob("*.yaml")):
        stage = yaml.safe_load(path.read_text())
        for item in ([stage["surface"]] if stage.get("surface") else []) + (stage.get("backdrop") or []) + \
                (stage.get("objects") or []):
            yield path.name, item
    for path in sorted((ROOT / "realm/config/tasks").rglob("*.yaml")):
        if "_legacy" in path.parts:
            continue
        task = yaml.safe_load(path.read_text())
        if isinstance(task, dict):
            for item in task.get("objects") or []:
                if isinstance(item, dict):
                    yield str(path.relative_to(ROOT)), item


def test_every_stage_and_task_object_resolves():
    unassigned = []
    count = 0
    for where, item in _stage_and_task_objects():
        if isinstance(item.get("asset"), dict):            # a shared-engine task object
            cls, _ = C.shared_class(item)
        else:
            obj = SimpleNamespace(kind=item.get("kind"), asset=item.get("asset"), usd_path=item.get("usd_path"))
            cls, _ = C.contact_class(tuple(h for h in (item.get("semantic_class"), item.get("name")) if h),
                                     C.entry_of(obj))
        count += 1
        if cls == C.DEFAULT_CLASS and item["name"] not in SHAPE_ONLY:
            unassigned.append((where, item["name"]))
    assert count > 300
    assert not unassigned, "give the object a semantic class or add its noun to contact_classes.yaml"


@pytest.mark.parametrize("hints, entry_key, expected", [
    (("teaspoon",), "registry/kitchenware_spoon_b01", "steel"),
    (("mug",), "registry/kitchenware_mug_c01", "ceramic"),
    (("banana",), "registry/food_produce_banana_b01", "produce"),
    (("bag of cookies",), "registry/food_processed_chips_b01", "plastic"),
    (("breakfast table",), None, "wood"),
])
def test_twin_objects(hints, entry_key, expected):
    entry = load_masses()[entry_key] if entry_key else None
    assert C.contact_class(hints, entry)[0] == expected


def test_every_spawn_path_binds_the_class_material():
    "Source checks (the spawners import the simulator): DROID objects, the desk, shared objects and stand-ins."
    objects = (ROOT / "realm/sim/objects.py").read_text()
    assert "material = object_material(spec, catalog)" in objects
    assert "primitive_spawner(spec, material)" in objects and "material=material)" in objects
    assert "material=object_material(spec, catalog)" in (ROOT / "realm/sim/droid_support.py").read_text()
    shared = (ROOT / "realm/sim/shared_scene.py").read_text()
    assert "material=shared_material(o)" in shared
    assert "RigidBodyMaterialCfg(**shared_material(o))" in (ROOT / "realm/sim/assets.py").read_text()
    assert "Set(COMBINE)" in (ROOT / "realm/sim/shared_physics.py").read_text()   # PhysX pads under the one rule


def test_contact_overrides_come_first_and_never_touch_masses():
    "A noun whose mass-rule match names the wrong surface: a colour word read as a fruit, a rack read as its tubes."
    assert C.contact_class(("orange block",)) == ("wood", "contact override")
    assert C.contact_class(("orange",))[0] == "produce"                  # the fruit itself is untouched
    assert C.contact_class(("brick_red_1",))[0] == "plastic"             # toy bricks (sort_lego), not stone
    assert C.contact_class(("test tube rack",))[0] == "plastic"
    assert C.contact_class(("mug_tree",))[0] == "wood"
    golf = dict(bodies=[dict(groups={"family:metal": dict(closed_area_m2=1.0)})])
    assert C.contact_class(("soccer ball", "misc_golfBall_a01"), golf) == ("rubber", "contact override")
    # material words are not override nouns: a glass vase stays with its hint / bindings
    assert C.contact_class(("palatial_d00360_glass_vase",))[0] == "glass"
    mass = (ROOT / "realm/assets/mass_rule.py").read_text()
    assert "contact_classes" not in mass                                  # the mass rule never reads the file


def test_every_unbound_shape_steps_one_declared_default():
    "Robot links, unbound pads and the ground planes: one coefficient on every engine (Newton's 1.0), max, no bounce."
    assert C.DEFAULT_MU == 1.0
    assert C.default_material() == C.contact_material(1.0)
    builder = (ROOT / "realm/sim/scene_builder.py").read_text()
    assert "GroundPlaneCfg(\n        visible=not room_background, physics_material=sim_utils.RigidBodyMaterialCfg(**default_material()))" \
        in builder
    shared = (ROOT / "realm/sim/shared_scene.py").read_text()
    assert shared.count("RigidBodyMaterialCfg(**default_material())") == 2       # the shared floor and its per-env box
    assert "bind_default_material(prim)" in (ROOT / "realm/sim/articulation.py").read_text()   # DROID robot
    backend = (ROOT / "realm/sim/shared_backend.py").read_text()
    assert "cfg = with_default_material(cfg)\n    if backend.family == \"physx\":" in backend  # shared robots, both


def test_a_primitive_takes_the_class_its_mass_is_weighed_with():
    """A task entry's ``primitive.material`` names the class for the mass and the contact alike; else the hint; else
    the mass rule's primitive default, not ``unknown``."""
    from realm.assets.mass_rule import PRIMITIVE_DEFAULT_CLASS

    named = _spec(kind="primitive", primitive={"shape": "cube", "material": "steel"}, bounding_box=[0.03] * 3)
    assert C.object_class(named) == ("steel", "task entry")
    hinted = _spec(kind="primitive", primitive={"shape": "cube"}, bounding_box=[0.03] * 3, semantic_class="green block")
    assert C.object_class(hinted)[0] == "wood"
    bare = _spec(name="cube4", kind="primitive", primitive={"shape": "cube"}, bounding_box=[0.03] * 3)
    assert C.object_class(bare) == (PRIMITIVE_DEFAULT_CLASS, "primitive default")
