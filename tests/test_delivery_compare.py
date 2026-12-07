"""P8.1.2-3 declared side and comparison rule (tooling/physics/delivery_compare.py), offline on dummy engine dumps,
including P8.1.5's three planted-defect shapes: friction bound after spawn, mass set after inertia, a joint limit
not delivered (host)."""
from __future__ import annotations

import copy
import re

import pytest

from tooling.physics import delivery_compare as D
from tooling.physics.twin_matrix import plan_cell


@pytest.fixture(scope="module")
def droid_hobj():
    "DROID put_green_block_into_bowl B-HOBJ on PhysX: a primitive main with a B-HOBJ mass scale."
    declared = D.declared_cell(plan_cell("DROID", "put_green_block_into_bowl", "B-HOBJ", 0)["plan"], "physx")
    return declared, D.dummy_dump(declared, dict(robot="DROID", preset="physx"))


def _one(dump, section, entity, name=None):
    return next(r for r in dump[section] if r["entity"] == entity and (name is None or r["name"] == name))


def test_declared_side_names_every_source(droid_hobj):
    declared, _ = droid_hobj
    fields = {(d.entity, d.field) for d in declared}
    assert {("scene", "physics_dt"), ("robot", "velocity_limit"), ("robot", "solver_position_iterations"),
            ("object:cube", "mass_total"), ("object:cube", "inertia_diag"), ("object:cube", "collider")} <= fields
    assert all(d.where for d in declared)
    cube_mass = next(d for d in declared if d.entity == "object:cube" and d.field == "mass_total")
    assert "B-HOBJ mass_scale" in cube_mass.where
    # every object declares its class's material (a cube primitive: hint "block", wood 0.4), combine max
    cube = {d.field: d for d in declared if d.entity == "object:cube"}
    assert cube["static_friction"].value == cube["dynamic_friction"].value == 0.4
    assert cube["friction_combine"].value == "max" and cube["restitution"].value == 0.0
    assert "contact_material.py class wood" in cube["static_friction"].where


def test_a_dump_that_delivers_everything_reports_nothing(droid_hobj):
    declared, dump = droid_hobj
    result = D.compare(declared, dump)
    assert result["rows"] == [] and result["counts"] == {}


def test_planted_mass_set_after_inertia(droid_hobj):
    "A 3.5x heavier cube whose inertia was computed before the mass was set: the inertia is reported."
    declared, dump = droid_hobj
    dump = copy.deepcopy(dump)
    body = _one(dump, "bodies", "object:cube")
    body["mass"] *= 3.5
    rows = D.compare(declared, dump)["rows"]
    assert {(r["field"], r["status"]) for r in rows} == {("mass_total", "mismatch")}
    assert rows[0]["ratio"] == pytest.approx(3.5)
    # and the defect itself: mass right, inertia still that of the lighter body
    dump = copy.deepcopy(droid_hobj[1])
    body = _one(dump, "bodies", "object:cube")
    body["inertia_diag"] = [v / 3.5 for v in body["inertia_diag"]]
    rows = D.compare(declared, dump)["rows"]
    assert [(r["field"], r["status"]) for r in rows] == [("inertia_diag", "mismatch")]
    assert rows[0]["ratio"] == pytest.approx([1 / 3.5] * 3)


def test_planted_joint_limit_not_delivered(droid_hobj):
    "panda_joint4's velocity limit overridden in the definition (2.175) but the asset's 2.62 in effect."
    declared, dump = droid_hobj
    dump = copy.deepcopy(dump)
    _one(dump, "joints", "robot", "panda_joint4")["velocity_limit"] = 2.62
    rows = D.compare(declared, dump)["rows"]
    assert len(rows) == 1
    row = rows[0]
    assert (row["status"], row["name"], row["field"], row["declared"], row["engine"]) == \
        ("mismatch", "panda_joint4", "velocity_limit", 2.175, 2.62)
    assert "droid.yaml actuators.panda_shoulder" in row["where"]


def test_authored_attribute_not_in_effect(droid_hobj):
    "The Robotiq's authored 64/1 iterations, the solver running 16/1 (A33): one row each."
    declared, dump = droid_hobj
    dump = copy.deepcopy(dump)
    for attribute, field, value in (("solverPositionIterationCount", "solver_position_iterations", 64),
                                    ("solverVelocityIterationCount", "solver_velocity_iterations", 1)):
        dump["authored"].append(dict(entity="robot", path="/World/envs/env_0/Robot/Robotiq_2F_85", name=".*",
                                     attribute=f"physxArticulation:{attribute}", value=value,
                                     maps_to=["actors", field]))
    rows = D.compare(declared, dump)["rows"]
    assert [(r["status"], r["field"], r["declared"], r["engine"]) for r in rows] == \
        [("authored_not_in_effect", "solver_position_iterations", 64, 16)]


def test_missing_and_undeclared_fields(droid_hobj):
    declared, dump = droid_hobj
    dump = copy.deepcopy(dump)
    dump["joints"] = [j for j in dump["joints"] if j["name"] != "finger_joint"]
    # a collider stepping the engine default 0.5 instead of the cube's class material (wood 0.4)
    dump["shapes"].append(dict(entity="object:cube", name="/cube/geom", env=0, static_friction=0.5))
    dump["authored"].append(dict(entity="robot", path="/Robot/x", attribute="physics:maxJointVelocity", value=3.0,
                                 name="nonexistent_joint", maps_to=["joints", "velocity_limit"]))
    result = D.compare(declared, dump)
    statuses = {(r["status"], r["field"]) for r in result["rows"]}
    assert ("not_reported", "stiffness") in statuses and ("mismatch", "static_friction") in statuses
    assert ("authored_not_reported", "velocity_limit") in statuses
    assert result["counts"]["not_reported:stiffness"] == 1


def test_dump_format_is_checked():
    with pytest.raises(ValueError, match="realm-delivery-dump/1"):
        D.records(dict(format="something-else"))


def _joint(declared, joint, field):
    return [d for d in declared if d.entity == "robot" and d.field == field and re.fullmatch(d.name, joint)]


def test_newton_collider_names_stand_for_their_approximations():
    "Newton reports GeoType names: a hull or decomposition piece is CONVEX_MESH, a cube BOX (no mismatch)."
    assert D.equal("collider", "convexDecomposition", "CONVEX_MESH")
    assert D.equal("collider", ["boundingCube", "convexHull"], "BOX")
    assert D.equal("collider", "cube", "BOX") and not D.equal("collider", "cube", "CONVEX_MESH")
    assert D.equal("collider", "convexHull", "convexHull") and not D.equal("collider", "sdf", "MESH")


def test_example_names_match_their_patterns():
    for pattern in ("panda_joint[1-4]", ".*_inner_finger_joint", re.escape("left_dex1_finger_joint_1"), ".*"):
        names = D.example_names(pattern)
        assert names and all(re.fullmatch(pattern, n) for n in names)


def _mass_dump(preset, declared_kg, engine_kg):
    d = D.Declared("object:mug", "entity", ".*", "mass_total", declared_kg, "rule")
    dump = D.dummy_dump([d], cell=dict(preset=preset))
    dump["bodies"][0]["mass"] = engine_kg
    return [d], dump


def test_a_physx_mass_total_within_the_explained_band_is_listed_as_explained():
    "A-R13.1: PhysX within 0.2 % of the declared total is 'explained' (listed, with why); Newton keeps 1e-4."
    declared, dump = _mass_dump("physx", 0.0184219, 0.0183993)           # the teaspoon, 0.12 % low
    (row,) = D.compare(declared, dump)["rows"]
    assert row["status"] == "explained" and row["where"].startswith("explained:")
    declared, dump = _mass_dump("newton", 0.0184219, 0.0183993)
    assert [r["status"] for r in D.compare(declared, dump)["rows"]] == ["mismatch"]
    declared, dump = _mass_dump("physx", 0.0184219, 0.0184219 * 1.003)  # outside the band: still a mismatch
    assert [r["status"] for r in D.compare(declared, dump)["rows"]] == ["mismatch"]


def test_planted_articulated_link_mass_shows_in_the_object_total():
    "A-R13.2: an articulated object declares per link; their sum is checked as its mass_total, a fixed base left out."
    links = [D.Declared("object:drawer", "bodies", ".*" + re.escape(f"drawer_{k}"), "mass", 0.3216, "rule")
             for k in range(3)]
    dump = D.dummy_dump(links, cell=dict(preset="physx"))
    dump["bodies"].append(dict(entity="object:drawer", name="/World/envs/env_0/drawer/base_link", env=0, mass=122.0))
    assert D.compare(links, dump)["rows"] == []                          # delivered: nothing, the base not counted
    planted = copy.deepcopy(dump)
    next(b for b in planted["bodies"] if b["name"].endswith("drawer_1"))["mass"] = 17.83
    totals = [r for r in D.compare(links, planted)["rows"] if r["field"] == "mass_total"]
    assert len(totals) == 1 and totals[0]["declared"] == pytest.approx(3 * 0.3216)
    assert totals[0]["engine"] == pytest.approx(2 * 0.3216 + 17.83) and totals[0]["status"] == "mismatch"
