"""A-R32.3: the delivery census pairs a PhysX rigid-body view's shape slots with ALL of a body's collider prims
(collision-disabled included) in prim-path order, and a collision-disabled shape is never a delivery row (host)."""
from __future__ import annotations

import json

from tooling.physics import delivery_compare as D
from tooling.physics import delivery_census as DC
from tooling.physics import delivery_summary as DS

BODY = "/World/envs/env_0/drawer/drawer_00"
ENT = "object:drawer"
DECLARED_MU = 0.4


def _prim(name, enabled):
    return dict(path=f"{BODY}/Mesh/{name}", prim=name, collider="convexHull", vertices=8, collision_enabled=enabled)


#: stage order, enabled and disabled interleaved (the cabinet's drawers: shell Mesh and handle Cylinders disabled)
STAGE = [_prim("Mesh", False), _prim("Cube", True), _prim("Cylinder", False), _prim("collider_guide", True),
         _prim("Cylinder_01", False), _prim("Cube_08", True), _prim("Cube_07", True)]
#: what the view holds per slot, in prim-path order: disabled shapes keep their own material (0.0 / 0.5)
OWN_MU = {"Cube": DECLARED_MU, "Cube_07": DECLARED_MU, "Cube_08": DECLARED_MU, "collider_guide": DECLARED_MU,
          "Cylinder": 0.0, "Cylinder_01": 0.0, "Mesh": 0.5}


def _view():
    names = sorted(c["prim"] for c in STAGE)       # one directory: path order is name order
    return [[OWN_MU[n], OWN_MU[n], 0.0] for n in names]


def _material(name):
    mu = DECLARED_MU if OWN_MU[name] == DECLARED_MU else OWN_MU[name]
    return "/mat", dict(static_friction=mu, dynamic_friction=mu, restitution=0.0)


def _dump(shapes):
    dump = D.dummy_dump([], dict(robot="DROID", task="open_drawer", kind="Default", seed=0, preset="physx"))
    dump["shapes"] = shapes
    return dump


DECLARED = [D.Declared(ENT, "shapes", ".*", f, DECLARED_MU, "contact_material") for f in
            ("static_friction", "dynamic_friction")]


def test_slots_pair_with_all_prims_in_path_order():
    pairing, paired = DC.pair_view_slots(len(STAGE), STAGE)
    assert pairing == DC.PAIRED_SORTED
    assert [c["prim"] for c in paired] == ["Cube", "Cube_07", "Cube_08", "Cylinder", "Cylinder_01", "Mesh",
                                           "collider_guide"]
    recs = DC.view_shape_records(BODY, ENT, len(STAGE), STAGE, mats=_view(), material_of=_material)
    for r in recs:
        name = r["name"].rsplit("/", 1)[-1]
        assert r["static_friction"] == OWN_MU[name]                      # every slot reads its own prim's value
        assert r["collision_enabled"] is (name not in ("Mesh", "Cylinder", "Cylinder_01"))
        assert r["usd_material_values"]["static_friction"] == r["static_friction"]
    assert DC.sdf_path_key("/a/b") < DC.sdf_path_key("/a/b/c") < DC.sdf_path_key("/a_c")


def test_disabled_shapes_never_produce_a_mismatch_row():
    recs = DC.view_shape_records(BODY, ENT, len(STAGE), STAGE, mats=_view(), material_of=_material)
    rows = [r for r in D.compare(DECLARED, _dump(recs))["rows"] if r["status"] == "mismatch"]
    assert rows == []
    kept, aside = DS.set_aside_shapes(_dump(recs))
    assert len(kept) == 4 and aside == {(DS.COLLISION_DISABLED, "object"): 3}
    # the old rule (slot k = k-th enabled prim in stage order, the rest unnamed) puts disabled values on enabled prims
    enabled = [c for c in STAGE if c["collision_enabled"]]
    old = [dict(entity=ENT, name=enabled[k]["path"] if k < len(enabled) else f"{BODY}#shape{k}", body=BODY, env=0,
                static_friction=m[0], dynamic_friction=m[1]) for k, m in enumerate(_view())]
    assert [r for r in D.compare(DECLARED, _dump(old))["rows"] if r["status"] == "mismatch"]
    # ... and an old dump's body like that is set aside whole, counted, not compared
    kept, aside = DS.set_aside_shapes(_dump(old))
    assert kept == [] and aside == {(DS.OLD_DUMP_PAIRING, "object"): len(old)}


def test_decomposition_and_unknown_counts():
    one = [_prim("Object_Geometry", True)]
    pairing, paired = DC.pair_view_slots(5, one)
    assert pairing == DC.PAIRED_ONE_PRIM and paired == one * 5
    recs = DC.view_shape_records(BODY, ENT, 5, one, mats=[[0.4, 0.4, 0.0]] * 5)
    assert recs[0]["name"] == one[0]["path"] and recs[1]["name"] == f"{one[0]['path']}#shape1"
    assert "collider" in recs[0] and "collider" not in recs[1]
    # more slots than prims with a disabled one among them: no pairing guessed, the slots are set aside
    pairing, paired = DC.pair_view_slots(9, STAGE)
    assert pairing == DC.UNVERIFIED and paired == [None] * 9
    recs = DC.view_shape_records(BODY, ENT, 9, STAGE, mats=[[0.0, 0.0, 0.0]] * 9)
    assert {r["collision_enabled"] for r in recs} == {None} and all(r["name"].startswith(f"{BODY}#shape") for r in recs)
    assert DS.set_aside_shapes(_dump(recs))[1] == {(DS.PAIRING_UNVERIFIED, "object"): 9}
    # ... unless every prim is enabled: any slot is an enabled shape, compared
    enabled = [c for c in STAGE if c["collision_enabled"]]
    recs = DC.view_shape_records(BODY, ENT, 9, enabled, mats=[[0.4, 0.4, 0.0]] * 9)
    assert {r["collision_enabled"] for r in recs} == {True} and len(DS.set_aside_shapes(_dump(recs))[0]) == 9


def test_summary_counts_disabled_shapes_and_reports_no_row(tmp_path, monkeypatch):
    recs = DC.view_shape_records(BODY, ENT, len(STAGE), STAGE, mats=_view(), material_of=_material)
    dump = _dump(recs)
    dump["cell"].update(env0_equals_plan_cell=True)
    (tmp_path / "dumps").mkdir()
    (tmp_path / "dumps/DROID__open_drawer__Default__s0__physx__reset2.json").write_text(json.dumps(dump))
    monkeypatch.setattr(DS, "declared_cell", lambda plan, preset: DECLARED)
    text = DS.summarize(tmp_path, plan_of=lambda c: None)
    assert f"('DROID', 'physx', '{DS.COLLISION_DISABLED}', 'shape', 'object'): 3" in text
    assert "'mismatch'" not in text
