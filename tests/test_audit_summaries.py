"""The P8 GPU audit tools' host halves (tooling/physics/): the delivery census's unit rules, the delivery summary's
triage, the credit table's P8.4.1 rule, and the computation / hand probes' measurements, on synthetic data (host)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from tooling.physics import computation_probe as C
from tooling.physics import credit_table as CT
from tooling.physics import delivery_compare as D
from tooling.physics import delivery_census as DC
from tooling.physics import delivery_summary as DS
from tooling.physics import probe_summary as PS
from tooling.physics.twin_matrix import plan_cell


# ---- delivery census: what an authored attribute maps to, in the engine's units ----------------------------------
def test_authored_attributes_map_to_dump_fields_in_engine_units():
    assert DC.authored_mapping("drive:angular:physics:maxForce") == ("joints", "effort_limit")
    assert DC.authored_mapping("physxJoint:armature") == ("joints", "armature")
    assert DC.authored_mapping("physics:mass") == ("bodies", "mass")
    assert DC.authored_mapping("physics:density") is None
    # revolute limits and velocities are degrees, angular drive gains per degree; a torque limit has no angle
    assert DC.engine_units("physics:upperLimit", 90.0, revolute=True) == pytest.approx(np.pi / 2)
    assert DC.engine_units("physics:upperLimit", 0.04, revolute=False) == 0.04
    assert DC.engine_units("drive:angular:physics:stiffness", 1.0, revolute=True) == pytest.approx(180 / np.pi)
    assert DC.engine_units("drive:linear:physics:stiffness", 1.0, revolute=False) == 1.0
    assert DC.engine_units("drive:angular:physics:maxForce", 1.0, revolute=True) == 1.0
    assert DC.FORMAT == D.FORMAT


# ---- delivery summary -------------------------------------------------------------------------------------------
def test_clean_drops_unattributed_physx_joint_friction_and_newton_visual_shapes():
    dump = dict(cell=dict(preset="physx"), shapes=[dict(name="a"), dict(name="b", flags=1), dict(name="c", flags=3)],
                joints=[dict(name="j1", friction=0.0), dict(name="j2", friction=0.2,
                                                           friction_source="get_dof_friction_properties")])
    out = DS.clean(dump)
    assert [s["name"] for s in out["shapes"]] == ["a", "c"]
    assert "friction" not in out["joints"][0] and out["joints"][1]["friction"] == 0.2
    assert "friction" in dump["joints"][0]           # the input is not modified
    newton = DS.clean(dict(dump, cell=dict(preset="newton")))
    assert newton["joints"][0]["friction"] == 0.0


def test_triage_sets_aside_what_is_no_delivery_defect():
    declared = [D.Declared("robot", "joints", "j1", "stiffness", 800.0, "profiles.yaml")]
    dump = dict(bodies=[dict(name="/link", inertia_eig=[1.0, 2.0, 3.0])])
    rows = [dict(status="authored_not_in_effect", entity="robot", name="j1", field="stiffness", declared=100.0),
            dict(status="authored_not_in_effect", entity="robot", name="/link", field="inertia_diag",
                 declared=[3.0, 1.0, 2.0]),
            dict(status="authored_not_reported", entity="robot", name="/visual", field="mass", declared=0.1),
            dict(status="authored_not_in_effect", entity="object:switch", name="rocker_joint", field="effort_limit",
                 declared=1.0),
            dict(status="mismatch", entity="support:table", name="t", field="static_friction", declared=0.9)]
    kept, aside = DS.triage(rows, declared, dump)
    assert [r["field"] for r in kept] == ["effort_limit", "static_friction"]
    assert aside == {("authored_overridden_by_declaration", "stiffness", "robot"): 1,
                     ("authored_inertia_same_eigenvalues_rotated_frame", "inertia_diag", "robot"): 1,
                     ("authored_on_non_body_prim", "mass", "robot"): 1}


def test_summary_of_a_census_that_delivers_everything_but_the_table(tmp_path):
    plan = plan_cell("G1D", "rotate_mug", "Default", 0)["plan"]
    declared = D.declared_cell(plan, "physx")
    cell = dict(robot="G1D", task="rotate_mug", kind="Default", seed=0, preset="physx", env0_equals_plan_cell=True)
    dump = D.dummy_dump(declared, cell)
    for s in dump["shapes"]:
        if s["entity"] == "support:table":
            s.update(static_friction=0.5, dynamic_friction=0.5, friction_combine="average")
    (tmp_path / "dumps").mkdir()
    (tmp_path / "dumps/G1D__rotate_mug__Default__s0__physx__reset2.json").write_text(json.dumps(dump))
    text = DS.summarize(tmp_path, plan_of=lambda c: plan)
    assert "dumps: 1" in text and "1/1 equal" in text
    assert "('G1D', 'physx', 'mismatch', 'static_friction', 'support'): 1" in text
    assert "'mismatch', 'stiffness'" not in text


# ---- credit table ---------------------------------------------------------------------------------------------
def _wave(path, stages, done):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, done_live=np.asarray(done, bool), stages=np.array(["|".join(stages)] * np.shape(done)[1]),
             run_ids=np.arange(np.shape(done)[1]))


def test_credit_table_applies_the_p8_4_1_rule(tmp_path):
    ladder = ["REACH", "GRASP", "LIFT_SLIGHT"]
    # (S=2 steps, N=2 envs, K=3 stages): env 0 reaches at step 1, env 1 nothing
    reach = [[[0, 0, 0], [0, 0, 0]], [[1, 0, 0], [0, 0, 0]]]
    grasp = [[[1, 1, 0], [0, 0, 0]], [[1, 1, 0], [0, 0, 0]]]
    _wave(tmp_path / "droid/physx/noise/Default/rotate_mug/w0/p8s_droid_0-1.npz", ladder, reach)
    _wave(tmp_path / "droid/physx/sweep/Default/push_switch/w0/p8s_droid_0-1.npz", ladder, reach)
    _wave(tmp_path / "shared/newton/G1D/push/Default/pick_spoon/w0/p8s_shared_0-1.npz", ladder, grasp)
    _wave(tmp_path / "replay/physx/rotate_mug/w0/p8s_droid_0-1.npz", ladder, grasp)
    _wave(tmp_path / "droid/physx/hold/Default/rotate_mug/w0.fail/p8s_droid_0-1.npz", ladder, grasp)
    table, violations = CT.credit_table(tmp_path)
    assert table["DROID physx noise"] == {"REACH": 1, "none": 1}
    assert table["DROID physx sweep"] == {"REACH": 1, "none": 1}
    assert table["G1D newton push"] == {"GRASP": 1, "none": 1}
    assert "DROID physx hold" not in table                          # a .fail directory is skipped
    assert sorted((v[0], v[3]) for v in violations) == [
        ("droid/physx/noise/Default/rotate_mug", ["REACH"]), ("shared/newton/G1D/push/Default/pick_spoon", ["REACH", "GRASP"])]
    assert "rule exceptions" in CT.render(table, violations)
    assert not CT.forbidden("sweep", ["REACH", "TOUCH", "TOGGLED_ON"]) and CT.forbidden("hold", ["TOUCH"])


# ---- computation and hand probes --------------------------------------------------------------------------------
def test_slide_result_against_the_closed_form():
    "A body decelerating at mu g from 0.5 m/s stops in v^2 / (2 mu g); mu_eff gives mu back (to one step's travel)."
    mu, v0, dt = 0.5, 0.5, 1 / 120
    t = np.arange(1, 240) * dt
    v = np.maximum(v0 - mu * C.G * t, 0.0)
    x = np.minimum(v0 * t - 0.5 * mu * C.G * t ** 2, v0 ** 2 / (2 * mu * C.G))
    pos = np.stack([x, np.zeros_like(x), np.full_like(x, 0.8)], axis=1)[:, None, :]
    vel = np.stack([v, np.zeros_like(v), np.zeros_like(v)], axis=1)[:, None, :]
    quat = np.tile([0, 0, 0, 1.0], (len(t), 1, 1))
    (r,) = C.slide_result(pos, vel, quat, np.array([[0, 0, 0.8]]), np.array([[0, 0, 0, 1.0]]), dt)
    assert r["distance_m"] == pytest.approx(v0 ** 2 / (2 * mu * C.G), rel=1e-2)
    assert PS.mu_eff(r["distance_m"]) == pytest.approx(mu, rel=1e-2)
    assert r["stop_time_s"] == pytest.approx(v0 / (mu * C.G), abs=2 * dt) and r["tilt_deg"] == 0.0


def test_drop_result_reads_the_rebound_and_the_energy():
    "Dropped 0.2 m, bouncing to 0.02 m once: rebound ratio 0.1, no energy gained."
    dt, h, rest = 1 / 120, 0.2, 0.8
    t = np.arange(300) * dt
    t_hit, v_up = np.sqrt(2 * h / C.G), np.sqrt(2 * C.G * 0.02)
    s = t - t_hit
    flight = v_up * s - 0.5 * C.G * s * s                      # after the impact, until it lands again
    up = (s >= 0) & (flight > 0)
    z = np.where(s < 0, rest + h - 0.5 * C.G * t * t, rest + np.where(up, flight, 0.0))
    vz = np.where(s < 0, -C.G * t, np.where(up, v_up - C.G * s, 0.0))
    pos = np.stack([np.zeros(300), np.zeros(300), z], axis=1)[:, None, :]
    vel = np.stack([np.zeros(300), np.zeros(300), vz], axis=1)[:, None, :]
    (r,) = C.drop_result(pos, vel, h, np.array([[0, 0, rest]]), np.array([[0, 0, rest + h]]), [0.05])
    assert r["rebound_ratio"] == pytest.approx(0.1, abs=0.01)
    assert r["energy_max_after_J_per_kg"] < r["energy_before_J_per_kg"]
    assert r["settled_offset_m"] == pytest.approx(0.0, abs=1e-9) and r["mass_kg"] == 0.05


def test_rest_and_hand_summaries():
    pos = np.zeros((10, 1, 3))
    pos[5:, 0, 0] = 0.002                                    # a 2 mm creep halfway through
    (r,) = C.rest_result("bottle", pos, np.zeros((10, 1, 3)), np.tile([0, 0, 0, 1.0], (10, 1, 1)),
                         pos[0], np.array([[0, 0, 0, 1.0]]))
    assert r["drift_m"] == pytest.approx(0.002) and r["drift_last_half_m"] == 0.0 and r["peak_ke_J_per_kg"] == 0.0


def test_hand_summary_reports_squeeze_and_carry(tmp_path):
    rows = [dict(tag="squeeze", finger_force=[[30.0, 31.0]], gripper_q=[0.5], obj=[[0, 0, 0.8]]) for _ in range(45)]
    rows += [dict(tag="lift", finger_force=[[30.0, 31.0]], gripper_q=[0.5], obj=[[0, 0, 0.95]])]
    record = dict(main="cube", main_mass=0.019, variants=dict(action=rows, direct=[dict(tag="error", error="x")]))
    path = tmp_path / "cube.json"
    path.write_text(json.dumps(record))
    text = PS.summarize_hand([path])
    assert "max total 61.0 N" in text and "lift   end: object dz [0.15] m" in text and "direct ERROR x" in text
