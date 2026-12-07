"""R2.1 declared reference (tests/golden/r15_delivery_declared.json, tooling/physics/delivery_compare.py ``reference``):
it covers DROID x the ten twins x {Default, B-HOBJ} x both presets, equals this checkout's declared side, and the
comparison rule over it reports nothing on a dump that delivers it and exactly the planted defect otherwise (host;
the asset-authored joint and collider fields are rebuilt only where pxr is importable)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tooling.physics import delivery_compare as D

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests" / "golden" / "r15_delivery_declared.json"
DRAWER = dict(robot="DROID", task="open_drawer", kind="B-HOBJ", seed=1234, preset="physx")


@pytest.fixture(scope="module")
def ref():
    return json.loads(REFERENCE.read_text())


@pytest.fixture(scope="module")
def fresh():
    return D.reference(D.release_cells())


def _pxr() -> bool:
    try:
        import pxr  # noqa: F401
    except ImportError:
        return False
    return True


def _host_rows(ref, key):
    """A cell's rows without what only pxr declares: the asset-authored joint / collider fields of an articulated
    object, its locked joints (named by the asset) and the stand-in ``.*`` collider row they replace."""
    rows = D.reference_rows(ref, key)
    asset = {r[0] for r in rows if r[5].startswith("asset authored") and r[3] == "collider"}
    return [r for r in rows if not (r[5].startswith(("asset authored", "not authored on")) or "pxr not importable" in r[5]
                                    or r[5].endswith("(locked joint)")
                                    or r[3] == "collider" and r[0] in asset or r[3] == "collider" and r[4] is None and
                                    any(x[0] == r[0] and x[3] == "stiffness" for x in rows))]


def test_reference_covers_the_release_cells(ref):
    assert ref["format"] == D.REFERENCE_FORMAT
    expected = {D.cell_key(*c) for c in D.release_cells()}
    assert set(ref["cells"]) == expected and len(expected) == 40
    assert set(ref["common"]) == {"DROID/physx", "DROID/newton"}
    assert all(c["plan_sha256"] for c in ref["cells"].values())


def test_reference_equals_this_checkouts_declared_side(ref, fresh):
    "The committed tables are this checkout's (plans included); regenerate with the reference command otherwise."
    assert {k: c["plan_sha256"] for k, c in fresh["cells"].items()} == \
        {k: c["plan_sha256"] for k, c in ref["cells"].items()}
    if _pxr():
        assert json.loads(json.dumps(fresh)) == ref
        return
    for key in ref["cells"]:
        assert _host_rows(json.loads(json.dumps(fresh)), key) == _host_rows(ref, key), key


def test_reference_names_the_drawer_and_switch_joints(ref):
    rows = {(r[0], r[2], r[3]): r for r in D.reference_rows(ref, D.cell_key(**DRAWER))}
    cap = rows[("object:drawer", "drawer_joint_00", "velocity_limit")]
    assert cap[4] == pytest.approx(0.1 * 2.307226, rel=1e-5) and "cabinet.usd" in cap[5] and "B-HOBJ" in cap[5]
    assert rows[("object:drawer", "drawer_joint_00", "friction")][4] == pytest.approx(0.876206, rel=1e-5)
    assert rows[("object:drawer", "drawer_joint_00", "armature")][4] == pytest.approx(0.1)
    assert rows[("object:drawer", "drawer_joint_00", "effort_limit")][4] == pytest.approx(1e8 * 0.497871, rel=1e-5)
    assert rows[("object:drawer", "drawer_joint_01", "stiffness")][4] == 2000.0
    # the mass rule on a link without an authored mass: wood, 700 kg/m^3 x 459.5 cm^3 = 0.3216 kg (x B-HOBJ mass_scale)
    assert rows[("object:drawer", r".*drawer_blender_cut_00", "mass")][4] == pytest.approx(0.32165 * 0.792948, rel=1e-4)
    assert "mass rule" in rows[("object:drawer", r".*drawer_blender_cut_00", "mass")][5]
    assert rows[("object:drawer", r".*/base_link(/.*)?", "collider")][4] == "convexDecomposition"
    default = {(r[0], r[2], r[3]): r[4] for r in D.reference_rows(ref, D.cell_key(**dict(DRAWER, kind="Default")))}
    assert default[("object:drawer", "drawer_joint_00", "velocity_limit")] == pytest.approx(0.1)
    assert default[("object:drawer", r".*drawer_blender_cut_00", "mass")] == pytest.approx(0.32165)
    assert default[("object:drawer", "drawer_joint_00", "damping")] == pytest.approx(200.0)       # NOTE 109.1
    switch = {(r[0], r[2], r[3]): r[4] for r in D.reference_rows(ref, "DROID/push_switch/Default/seed_1234/physx")}
    assert switch[("object:light_switch", "rocker_joint", "effort_limit")] == 1e8
    assert switch[("object:light_switch", r".*rocker", "mass")] == pytest.approx(0.02)
    assert switch[("object:light_switch", "rocker_joint", "velocity_limit")] is None     # not authored: undeclared


def test_every_reference_cell_is_silent_on_a_dump_that_delivers_it(ref):
    for key in ref["cells"]:
        robot, task, kind, seed, preset = key.split("/")
        cell = dict(robot=robot, task=task, kind=kind, seed=int(seed.split("_")[1]), preset=preset)
        declared = D.reference_declared(ref, cell)
        result = D.compare(declared, D.dummy_dump(declared, cell))
        assert result["rows"] == [] and result["support_failures"] == [], key


def _drawer(ref):
    declared = D.reference_declared(ref, DRAWER)
    return declared, D.dummy_dump(declared, DRAWER)


def _rec(dump, section, entity, name_part):
    return next(r for r in dump[section] if r["entity"] == entity and name_part in r["name"])


PLANTS = {
    # (section, entity, record name part, field, engine value): the expected field of the one mismatch row
    "velocity cap not scaled by B-HOBJ": ("joints", "object:drawer", "drawer_joint_00", "velocity_limit", 0.1),
    "velocity cap dropped (PhysX runs uncapped)": ("joints", "object:drawer", "drawer_joint_00", "velocity_limit", 1e6),
    "joint friction not delivered": ("joints", "object:drawer", "drawer_joint_00", "friction", 0.0),
    "effort not scaled by B-HOBJ": ("joints", "object:drawer", "drawer_joint_00", "effort_limit", 1e8),
    "locked drawer left free": ("joints", "object:drawer", "drawer_joint_03", "stiffness", 0.0),
    "drawer weighed over its hull": ("bodies", "object:drawer", "drawer_blender_cut_02", "mass", 14.03),
    "drawer collider replaced": ("shapes", "object:drawer", "drawer_blender_cut_00", "collider", "convexDecomposition"),
    "class material not bound on the cabinet": ("shapes", "object:drawer", "body", "friction_combine", "average"),
    "robot solver iterations": ("actors", "robot", "", "solver_position_iterations", 64),
}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_each_planted_mismatch_is_one_row(ref, plant):
    section, entity, part, field, value = PLANTS[plant]
    declared, dump = _drawer(ref)
    dump = copy.deepcopy(dump)
    _rec(dump, section, entity, part)[field] = value
    rows = D.compare(declared, dump)["rows"]
    expected = [("mismatch", entity, field)]
    if field == "mass" and section == "bodies":      # an articulated link also moves its object's summed total
        expected.append(("mismatch", entity, "mass_total"))
    assert [(r["status"], r["entity"], r["field"]) for r in rows] == expected, rows
    assert rows[0]["engine"] == value and rows[0]["where"]


def test_a_collider_the_engine_did_not_build_is_not_reported(ref):
    "The cabinet's base_link authors its convexDecomposition on an Xform: no shape there is a reported row."
    declared, dump = _drawer(ref)
    dump = copy.deepcopy(dump)
    dump["shapes"] = [s for s in dump["shapes"] if not (s["entity"] == "object:drawer" and "base_link" in s["name"])]
    rows = D.compare(declared, dump)["rows"]
    assert [(r["status"], r["field"], r["name"]) for r in rows] == [("not_reported", "collider", r".*/base_link(/.*)?")]


def test_newton_names_a_drawer_hull_convex_mesh(ref):
    cell = dict(DRAWER, preset="newton")
    declared = D.reference_declared(ref, cell)
    dump = D.dummy_dump(declared, cell)
    for s in dump["shapes"]:
        if s["entity"] == "object:drawer" and "collider" in s:
            s["collider"] = "CONVEX_MESH"
    assert D.compare(declared, dump)["rows"] == []


def test_a_cell_outside_the_reference_is_refused(ref):
    with pytest.raises(KeyError):
        D.reference_declared(ref, dict(DRAWER, kind="V-SC"))
    with pytest.raises(ValueError):
        D.reference_declared(dict(ref, format="other"), DRAWER)


def test_summary_reads_the_reference_not_the_checkout(ref, tmp_path):
    from tooling.physics.delivery_summary import summarize

    (tmp_path / "dumps").mkdir()
    for kind in ("Default", "B-HOBJ"):
        cell = dict(DRAWER, kind=kind, env0_equals_plan_cell=True)
        declared = D.reference_declared(ref, cell)
        dump = D.dummy_dump(declared, cell)
        for joint in dump["joints"]:      # the census records its PhysX friction getter (delivery_summary.clean)
            joint["friction_source"] = "get_dof_friction_properties"
        (tmp_path / "dumps" / f"open_drawer__{kind}__reset2.json").write_text(json.dumps(dump))

    def no_plans(cell):
        raise AssertionError("the summary planned a cell although a reference was given")

    text = summarize(tmp_path, plan_of=no_plans, reference=ref)
    assert "dumps: 2" in text and "2/2 equal" in text
    rows = text.split("== comparison rows")[1].split("== object mass_total")[0]
    assert rows.strip().splitlines()[1:] == []


def test_repinning_rewrites_only_the_plan_hashes(tmp_path):
    "What the DROID cut runs (its plans record the release version): the hashes change, every declared row stays."
    path = tmp_path / "reference.json"
    path.write_text(REFERENCE.read_text())
    assert D.repin_plans(path, plan_of=lambda robot, task, kind, seed: dict(plan_sha256=f"{task}/{kind}/{seed}")) == 40
    pinned, committed = json.loads(path.read_text()), json.loads(REFERENCE.read_text())
    for key, cell in pinned["cells"].items():
        robot, task, kind, seed, _ = key.split("/")
        assert cell["plan_sha256"] == f"{task}/{kind}/{seed.removeprefix('seed_')}"
        assert cell["declared"] == committed["cells"][key]["declared"]
    assert {k: v for k, v in pinned.items() if k != "cells"} == {k: v for k, v in committed.items() if k != "cells"}
