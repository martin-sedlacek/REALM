"""P8.2 value census rules on dummy inputs (``tooling/physics/value_census.py``): flags, volumes, B-HOBJ clip, the
mass rule's fallbacks per body, the open-box mirror, the spawn paths' fallback constants, limit comparisons, and that
every mirrored simulator constant still equals its source."""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tooling.physics import value_census as vc

ROOT = Path(__file__).resolve().parents[1]


def _body(groups, hull, authored=None, density=None, pieces=False, name="b"):
    return dict(body=name, groups=groups, hull_m3=hull, authored_kg=authored, authored_density=density,
                convex_pieces=pieces)


def test_flags_name_each_rule():
    assert vc.flags(0.1, 1e-4) == []                                   # 1000 kg/m^3, 100 g
    assert vc.flags(0.1, 1e-2) == ["density<30"]                       # 10 kg/m^3
    assert vc.flags(2.24, 1e-4, mass_clip_kg=2.0) == ["density>12000", "mass>2kg"]
    assert vc.flags(0.0003, 1.13e-7) == ["mass<2g"]
    assert vc.flags(0.05, 1.25e-4, "DEFAULT_PRIMITIVE_MASS") == ["fallback:DEFAULT_PRIMITIVE_MASS"]
    assert vc.flags(None, 1e-4) == ["unmeasured"]
    # A-R7.1: under the 2 g floor only a rule-derived mass fails; an authored one, or a light part of a heavier
    # object, is listed
    assert vc.flags(0.001, None, authored=True) == ["authored_light"]
    assert vc.flags(0.0015, None, object_kg=0.40) == ["light_part"]
    assert vc.flags(0.0015, None, object_kg=0.0015) == ["mass<2g"]
    assert vc.failing(dict(flags=["authored_light", "light_part"])) == []
    assert vc.failing(dict(flags=["authored_light", "mass<2g"])) == ["mass<2g"]
    assert vc.flags(0.1, None) == []                                   # no volume: no density verdict


def test_primitive_volumes():
    assert vc.primitive_volume("cube", (0.05, 0.05, 0.05)) == pytest.approx(1.25e-4)
    assert vc.primitive_volume("sphere", (0.003,)) == pytest.approx(4 / 3 * math.pi * 0.003 ** 3)
    assert vc.primitive_volume("cylinder", (0.075, 0.012)) == pytest.approx(math.pi * 0.075 ** 2 * 0.012)
    with pytest.raises(ValueError):
        vc.primitive_volume("torus", (1, 1))


def test_hobj_masses_scale_then_clip_per_body():
    assert vc.hobj_masses([0.5, 1.5], 2.0, 2.0) == [1.0, 2.0]
    assert vc.hobj_masses([3.0], 0.5, 2.0) == [1.5]
    assert vc.hobj_masses([0.004], math.exp(-1), 2.0)[0] < vc.MIN_MASS_KG     # B-HOBJ can push a body under 2 g


def test_stored_body_rows_report_the_rules_fallbacks():
    steel = _body({"steel": dict(closed_m3=1e-5, closed_area_m2=0.0, open_area_m2=0.0, solid_m3=1e-5)}, 2e-5)
    bare = _body({"": dict(closed_m3=1e-4, closed_area_m2=0.02, open_area_m2=0.0, solid_m3=1e-4)}, 1e-4)
    rows = vc.stored_body_rows(dict(bodies=[steel, bare]), hints=(), volume_scale=8.0)
    assert rows[0]["mass_kg"] == pytest.approx(7850 * 8e-5) and rows[0]["fallback"] is None
    assert rows[0]["solid_m3"] == pytest.approx(8e-5) and rows[0]["hull_m3"] == pytest.approx(1.6e-4)
    assert rows[0]["mass_kg"] / rows[0]["material_m3"] == pytest.approx(7850)
    assert rows[1]["mass_kg"] == pytest.approx(1000 * 0.02 * 0.003 * 8)   # no class: 3 mm walls, not the solid
    assert rows[1]["fallback"].startswith("mass_rule.DEFAULT_CLASS")
    # a hint naming a class removes the fallback
    assert vc.stored_body_rows(dict(bodies=[bare]), hints=("wooden block",), volume_scale=1.0)[0]["fallback"] is None
    # an authored mass inside the band of a class-less estimate is the asset's own number, not a fallback
    kept = vc.stored_body_rows(dict(bodies=[dict(bare, authored_kg=0.06)]), (), 1.0)[0]
    assert kept["decision"] == "authored" and kept["fallback"] is None


def test_open_container_density_is_over_its_walls_not_its_hull():
    box = _body({"paper": dict(closed_m3=0.0, closed_area_m2=0.0, open_area_m2=0.1, solid_m3=0.009)}, 0.009)
    (row,) = vc.stored_body_rows(dict(bodies=[box]), (), 1.0)
    assert row["material_m3"] == pytest.approx(0.1 * 0.001)                  # paper's 1 mm wall
    assert row["mass_kg"] / row["material_m3"] == pytest.approx(700)
    assert vc.flags(row["mass_kg"], row["material_m3"]) == []                 # an empty carton is not "too light"
    assert row["mass_kg"] / row["hull_m3"] < vc.DENSITY_RANGE_KG_M3[0]       # though its envelope is


def test_articulated_bodies_keep_the_authored_mass():
    body = _body({"steel": dict(closed_m3=1e-5, closed_area_m2=0.0, open_area_m2=0.0, solid_m3=1e-5)}, 2e-5,
                 authored=3.0)
    row = vc.stored_body_rows(dict(bodies=[body]), (), 1.0, articulated=True)[0]
    # the asset's own authored mass, not a fallback constant (A-R7.1): real fallbacks count 0 for it
    assert row["mass_kg"] == 3.0 and "articulated" in row["decision"] and row["fallback"] is None


def test_registry_and_repo_assets_use_the_planners_mass_key():
    "An object-list row is stored as ``registry/<key>`` and the switch by its catalogue name."
    from realm.environments.masses import mass_key

    assert vc.registry_mass_key("assets/objects/realm_ticket/model.usda") == "registry/realm_ticket"
    assert vc.registry_mass_key("assets/objects/kitchenware_mug_c01/model.usda") == "registry/kitchenware_mug_c01"
    switch = SimpleNamespace(kind="usd", asset=None, usd_path="/repo/custom_assets/realm_switch/switch.usda")
    assert mass_key(switch) == "realm_switch"
    drawer = SimpleNamespace(kind="usd", asset=None, usd_path="/repo/custom_assets/impact_drawer/usd/cabinet.usd")
    assert mass_key(drawer) == "impact_drawer"


def test_open_box_facts_mirror_the_generated_box():
    facts = vc.open_box_facts((0.2, 0.1, 0.1), wall=0.01)
    walls = 0.2 * 0.1 * 0.01 + 2 * 0.01 * 0.1 * 0.1 + 2 * 0.2 * 0.01 * 0.1
    assert facts["groups"][""]["solid_m3"] == pytest.approx(walls)
    assert facts["hull_m3"] == pytest.approx(0.2 * 0.1 * 0.1)
    assert facts["authored_kg"] == vc.OPEN_BOX_MASS
    assert len(vc.open_box_parts((0.2, 0.1, 0.1), opening=(0.1, 0.05))) == 9
    assert len(vc.open_box_parts((0.2, 0.2, 0.1), flanged=True)) == 3


def test_droid_primitive_is_weighed_by_the_rule():
    "A42.3: a DROID primitive spawns with the rule's mass; the declared default class is a flagged fallback."
    obj = SimpleNamespace(name="die", role="distractor", kind="primitive", fixed_base=False, is_articulated=False,
                          primitive={"shape": "cube"}, bounding_box=[0.05, 0.05, 0.05], mass_kg=None,
                          semantic_class="white block")
    (row,) = vc.droid_object_rows(obj, "physx", {}, set(), {})
    assert row["mass_kg"] / row["solid_m3"] == pytest.approx(700.0) and row["fallback"] is None     # "block": wood
    obj.semantic_class = None
    (row,) = vc.droid_object_rows(obj, "newton", {}, set(), {})
    assert row["fallback"].startswith("declared default class (plastic")
    assert row["mass_kg"] / row["solid_m3"] == pytest.approx(1100.0)
    obj.fixed_base = True
    assert vc.droid_object_rows(obj, "newton", {}, set(), {}) == []          # static scenery has no mass


def test_shared_primitive_stand_ins_use_the_stand_in_density():
    plate = dict(name="plate", role="target", bounding_box=[0.15, 0.15, 0.012],
                 asset=dict(source="primitive", primitive_type="Cylinder"))
    (row,) = vc.shared_object_rows(plate, {})
    assert row["fallback"].startswith("DENSITY") and row["mass_kg"] / row["solid_m3"] == pytest.approx(450.0)
    cube = dict(name="c", role="main", bounding_box=[0.03, 0.03, 0.03],
                asset=dict(source="primitive", primitive_type="Cube", mass=0.02))
    assert vc.shared_object_rows(cube, {})[0]["fallback"] == "primitive's own mass"


def test_foam_balls_are_one_row_with_their_count():
    assert vc.foam_ball_rows(0) == []
    (row,) = vc.foam_ball_rows(6)
    assert row["count"] == 6 and row["fallback"].startswith("declared default class (plastic")
    assert row["mass_kg"] / row["solid_m3"] == pytest.approx(1100.0)
    (foam,) = vc.foam_ball_rows(6, {"rubric": {"ball_material": "foam"}})
    assert foam["fallback"] is None and foam["mass_kg"] / foam["solid_m3"] == pytest.approx(50.0)
    assert vc.foam_ball_count({"rubric": {"n_foam_balls": 6}}) == 6 and vc.foam_ball_count({}) == 0


def test_wider_than_real():
    assert vc.wider_than_real((0.0, 3.665), (0.0, 3.1416)) == ["upper"]
    assert vc.wider_than_real((-1.57, 1.57), (-1.69, 1.57)) == []                     # narrower is fine
    assert vc.wider_than_real((None, 10.0), (None, 7.0)) == ["upper"]
    assert vc.wider_than_real((None, 28.0), (None, 27.0), rel=0.1) == []
    assert vc.wider_than_real((None, None), (None, 7.0)) == ["unbounded"]
    assert vc.wider_than_real((-3.0, 3.0), (None, None)) == []


def test_compare_joints_lists_only_the_wider_fields():
    real = {"j": dict(pos=(-1.0, 1.0), vel=2.0, effort=10.0)}
    (row,) = vc.compare_joints({"j": dict(pos=(-1.2, 1.0), vel=2.05, effort=20.0)}, real)
    assert row["wider"] == {"pos": ["lower"], "effort": ["upper"]}


def test_the_robot_reference_data_is_per_family_and_complete():
    """The published limits are robot data, one file per family this tree carries: DROID's always; every robot names
    its USD dump key, a known override rule and finite published ranges; the overrides apply on a dummy dump."""
    robots = vc.reference_robots()
    assert next(iter(robots)) == "DROID" and set(vc.reference_grippers())
    for robot, entry in robots.items():
        assert entry["usd"] and entry["real"], robot
        assert all(len(row["pos"]) == 2 and row["source"] for row in entry["real"].values()), robot
        rule = entry.get("overrides")
        if rule is not None:
            assert rule["kind"] in vc.OVERRIDES and (vc.PROJECT_ROOT / rule["settings"]).is_file(), robot
        dump = {entry["usd"]: {"joints": {j: dict(lower=row["pos"][0], upper=row["pos"][1], max_velocity=1.0,
                                                  drive_max_force=1.0) for j, row in entry["real"].items()}}}
        table = vc.sim_joint_table(dump, robot)
        assert set(table) == set(entry["real"]) and all(s["where"] for s in table.values()), robot
    droid = vc.sim_joint_table({robots["DROID"]["usd"]: {"joints": {"panda_joint1": dict(
        lower=-1.0, upper=1.0, max_velocity=9.0, drive_max_force=9.0)}}}, "DROID")["panda_joint1"]
    assert droid["where"] == "USD pos; droid.yaml actuators" and droid["vel"] != 9.0


def test_outside_limits_counts_frames():
    values = np.array([[0.0, -2.0], [1.5, 0.5], [-1.2, 0.0]])
    out = vc.outside_limits(values, [-1.0, -1.0], [1.0, 1.0])
    assert out["below"] == [1, 1] and out["above"] == [1, 0]
    assert out["min"] == [-1.2, -2.0] and out["max"] == [1.5, 0.5]


@pytest.mark.parametrize("name", sorted(vc.MIRRORED))
def test_mirrored_constants_match_their_source(name):
    path, symbol, value = vc.MIRRORED[name]
    tree = ast.parse((ROOT / path).read_text())
    found = [ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign)
             for target in node.targets if isinstance(target, ast.Name) and target.id == symbol]
    found += [ast.literal_eval(elt) for node in ast.walk(tree) if isinstance(node, ast.Assign)
              for target in node.targets if isinstance(target, ast.Tuple)
              for t, elt in zip(target.elts, getattr(node.value, "elts", [])) if isinstance(t, ast.Name) and t.id == symbol]
    assert found == [value], f"{path}:{symbol} is {found}, value_census mirrors {value}"
