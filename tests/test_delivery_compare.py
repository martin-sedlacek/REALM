"""P8.1.2-3 declared side and comparison rule (tooling/physics/delivery_compare.py), offline on dummy engine dumps,
including P8.1.5's three planted-defect shapes: friction bound after spawn, mass set after inertia, a joint limit
not delivered (host)."""
from __future__ import annotations

import copy
import re

import pytest

from tests._registered import SHARED, needs_shared, profiles
from tooling.physics import delivery_compare as D
from tooling.physics.twin_matrix import plan_cell


@pytest.fixture(scope="module")
def droid_hobj():
    "DROID put_green_block_into_bowl B-HOBJ on PhysX: a primitive main with a B-HOBJ mass scale."
    declared = D.declared_cell(plan_cell("DROID", "put_green_block_into_bowl", "B-HOBJ", 0)["plan"], "physx")
    return declared, D.dummy_dump(declared, dict(robot="DROID", preset="physx"))


@pytest.fixture(scope="module")
def g1d_newton():
    declared = D.declared_cell(plan_cell("G1D", "rotate_mug", "Default", 0)["plan"], "newton")
    return declared, D.dummy_dump(declared, dict(robot="G1D", preset="newton"))


def _one(dump, section, entity, name=None):
    return next(r for r in dump[section] if r["entity"] == entity and (name is None or r["name"] == name))


def test_materials_are_read_from_the_source():
    from realm.assets.contact_material import contact_material

    materials = D.declared_materials()
    values, where = materials["TABLE_MATERIAL_PAD_COMBINE"]
    assert where.startswith("realm/sim/shared_scene.py:")
    # supports keep their declared coefficient under the one rule (one mu, restitution 0, combine max)
    for name, mu in (("TABLE_MATERIAL_PAD_COMBINE", 0.7), ("TABLE_MATERIAL", 0.6), ("CONVEYOR_MATERIAL", 0.9)):
        assert materials[name][0] == contact_material(mu), name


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


@needs_shared
def test_a_shared_robots_declared_side_names_its_support_and_substeps(g1d_newton):
    shared, _ = g1d_newton
    assert {("support:table", "friction_combine"), ("scene", "substeps")} <= {(d.entity, d.field) for d in shared}


def test_a_dump_that_delivers_everything_reports_nothing(request, droid_hobj):
    for declared, dump in (droid_hobj, *([request.getfixturevalue("g1d_newton")] if SHARED else [])):
        result = D.compare(declared, dump)
        assert result["rows"] == [] and result["counts"] == {}


@needs_shared
def test_planted_friction_bound_after_spawn(g1d_newton):
    "The table's material bound after the engine loaded it: the engine steps the default 0.5."
    declared, dump = g1d_newton
    dump = copy.deepcopy(dump)
    table = _one(dump, "shapes", "support:table")
    table.update(static_friction=0.5, dynamic_friction=0.5, friction_combine="average")
    rows = D.compare(declared, dump)["rows"]
    got = {(r["field"], r["status"]) for r in rows}
    assert got == {("static_friction", "mismatch"), ("dynamic_friction", "mismatch"), ("friction_combine", "mismatch")}
    static = next(r for r in rows if r["field"] == "static_friction")
    assert static["ratio"] == pytest.approx(0.5 / 0.7) and "TABLE_MATERIAL_PAD_COMBINE" in static["where"]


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


@needs_shared
@pytest.mark.parametrize("preset", ["physx", "newton"])
def test_g1d_mimic_followers_are_declared_undriven(preset):
    "P8 D6: dex1_finger_joint_2 is the mimic follower (0 / 0 on both engines), finger_joint_1 the driven leader."
    ROBOTS = profiles()
    plan = plan_cell("G1D", "rotate_mug", "Default", 0)["plan"]
    declared = D.declared_cell(plan, preset)
    transfer = plan["env_specs"][0]["transfer"]
    for side in ("left", "right"):
        follower = _joint(declared, f"{side}_dex1_finger_joint_2", "stiffness") + \
            _joint(declared, f"{side}_dex1_finger_joint_2", "damping")
        assert [d.value for d in follower] == [0.0, 0.0] and all("mimic follower" in d.where for d in follower)
        leader = _joint(declared, f"{side}_dex1_finger_joint_1", "stiffness")
        assert [d.value for d in leader] == [float(transfer["provenance"]["dynamics"]["finger_kp"])]
    # Newton with the followers driven: they carry the leaders' gains
    driven = dict(transfer["configuration"], newton_driven_followers=True)
    followers = D.g1_mimic_followers(ROBOTS["G1D"](), driven, preset)
    assert followers == (set() if preset == "newton" else {"left_dex1_finger_joint_2", "right_dex1_finger_joint_2"})


@needs_shared
def test_yam_actuators_are_declared_from_the_profile_data():
    """P8 D5: the YAM gains, effort and finger velocity, as yam.py builds them, are declared (no longer undeclared),
    from the family's actuator data: the settings file the profile's module reads."""
    import sys

    from realm.config.io import load_yaml

    spec = D.actuator_data(profiles()["YAM"]().family)
    data = load_yaml((D.ROOT / spec["settings"]).read_text())
    assert sys.modules[type(profiles()["YAM"]()).__module__].config() == data
    for robot in ("YAM", "YAM_crank_bimanual_aligned_pd_control"):
        declared = D.declared_cell(plan_cell(robot, "rotate_mug", "Default", 0)["plan"], "physx")
        gains = data["gains"][data["profiles"][robot]["gains"]]
        prefix = "left_" if robot != "YAM" else ""
        assert [d.value for d in _joint(declared, f"{prefix}joint1", "stiffness")] == [float(gains["kp"][0])]
        assert [d.value for d in _joint(declared, f"{prefix}joint5", "damping")] == [float(gains["kd"][4])]
        assert [d.value for d in _joint(declared, f"{prefix}joint4", "effort_limit")] == [float(data["arm_effort"][3])]
        finger = f"{prefix}left_finger_joint"
        assert [d.value for d in _joint(declared, finger, "stiffness")] == [float(gains["fingers"][0])]
        assert [d.value for d in _joint(declared, finger, "velocity_limit")] == [float(data["finger_velocity"])]
        assert not [d for d in declared if d.entity == "robot" and d.value is None]
        assert D.compare(declared, D.dummy_dump(declared))["rows"] == []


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


@needs_shared
def test_a_support_without_its_declared_material_fails(g1d_newton):
    """A48: every support surface steps with a REALM-declared material. A twin's surface takes the shared table's
    place and is bound the table's material at build time; at the engine default it fails the comparison."""
    declared, dump = g1d_newton
    assert D.compare(declared, dump)["support_failures"] == []
    table = [d for d in declared if d.entity == "support:table"]
    assert table and all("shared_twins.py configure_scenery" in d.where for d in table)
    dump = copy.deepcopy(dump)
    _one(dump, "shapes", "support:table").update(static_friction=0.5, dynamic_friction=0.5, friction_combine="average")
    failures = D.compare(declared, dump)["support_failures"]
    assert sorted(r["field"] for r in failures) == ["dynamic_friction", "friction_combine", "static_friction"]
    dump["shapes"] = [s for s in dump["shapes"] if s["entity"] != "support:table"]
    assert {r["status"] for r in D.compare(declared, dump)["support_failures"]} == {"not_reported"}


def test_the_twin_builder_binds_the_table_material_on_the_surface():
    "The twin surface's spawner gets the table's material (source check: the builder imports the simulator)."
    import ast
    from pathlib import Path

    root = Path(D.ROOT)
    twins = ast.parse((root / "realm/sim/shared_twins.py").read_text())
    scenery = next(n for n in twins.body if isinstance(n, ast.FunctionDef) and n.name == "configure_scenery")
    calls = {c.func.id for c in ast.walk(scenery) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert "with_support_material" in calls and "support_material" in [a.arg for a in scenery.args.args]
    scene = (root / "realm/sim/shared_scene.py").read_text()
    assert "configure_scenery(self, stage, objects, background, table_material(self.knobs))" in scene
    assert "RigidBodyMaterialCfg(**table_material(self.knobs))" in scene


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
