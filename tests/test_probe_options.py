"""A48 GPU rows 2 and 4, host halves: the computation probe's toggles (--as_box, --one_hull, --pad_friction,
--mj_override) reach the right engine variable, model row or plan object and name their output; the incline maths;
the hand probe's approach aim, pad check, energy monitor and press profile (host, synthetic data)."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from tooling.physics import computation_probe as C
from tooling.physics import hand_probe as H
from tooling.physics import probe_summary as PS


def toggles(*argv):
    parser = argparse.ArgumentParser()
    C.add_toggle_args(parser)
    return parser.parse_args(list(argv))


# ---- --mj_override / --pad_friction: which knob each key reaches ------------------------------------------------
def test_mj_override_splits_shape_rows_substeps_and_solver_fields():
    mj = C.parse_mj_overrides(["condim=6", "torsional=0", "rolling=0.0", "substeps=8", "impratio=10,cone=pyramidal"])
    assert mj == dict(model=dict(condim=6, torsional=0, rolling=0.0), substeps=8,
                      solver=dict(impratio=10, cone="pyramidal"))
    assert C.parse_mj_overrides([]) == dict(model={}, substeps=None, solver={})
    assert C.parse_mj_overrides(["mu=0.5"])["model"] == dict(mu=0.5)      # the pair-combine check (scene scope)


@pytest.mark.parametrize("bad", ["condim=5", "torsional=-1", "mu=-0.1", "substeps=0", "substeps=2.5", "impratio"])
def test_mj_override_refuses_values_the_engine_cannot_take(bad):
    with pytest.raises(ValueError):
        C.parse_mj_overrides([bad])


def test_probe_environment_sets_the_knobs_read_at_build_and_keeps_other_solver_fields():
    args = toggles("--pad_friction", "off", "--mj_override", "substeps=1", "--mj_override", "impratio=1")
    env = C.probe_environment(args, environ={C.OVERRIDES_ENV: "cone=elliptic,impratio=1000"})
    assert env == {C.PAD_ENV: "off", C.SUBSTEPS_ENV: "1", C.OVERRIDES_ENV: "cone=elliptic,impratio=1"}
    # shape rows are not environment knobs; no toggle: nothing set
    assert C.probe_environment(toggles("--mj_override", "condim=3"), environ={}) == {}
    assert C.probe_environment(toggles(), environ={}) == {}
    from realm.config.engine import EngineSettings

    settings = EngineSettings.from_env(env)
    assert settings.newton_pad_friction is False and settings.newton_substeps == 1
    assert dict(settings.mjwarp_overrides) == dict(cone="elliptic", impratio=1)


def test_every_toggle_names_its_output_and_the_base_run_keeps_the_old_name():
    assert C.variant_tag(toggles()) == ""
    tags = {C.variant_tag(toggles(*a)) for a in (
        ["--as_box", "--box_mu", "0.8"], ["--one_hull"], ["--pad_friction", "off"], ["--pad_friction", "on"],
        ["--mj_override", "condim=6"], ["--mj_override", "condim=6", "--mj_scope", "scene"],
        ["--mj_override", "substeps=1"], ["--mj_override", "substeps=8"], ["--mj_override", "impratio=1"],
        ["--mj_override", "impratio=10"], ["--mj_override", "torsional=0", "--mj_override", "rolling=0"])}
    assert len(tags) == 11 and "" not in tags
    assert C.variant_tag(toggles("--as_box", "--box_mu", "0.8")) == "__boxmu0.8"


def test_toggles_are_refused_where_they_cannot_act():
    C.check_toggles(toggles("--one_hull", "--mj_override", "condim=6"), "newton")
    for argv in (["--one_hull"], ["--pad_friction", "off"], ["--mj_override", "impratio=1"]):
        with pytest.raises(SystemExit, match="Newton only"):
            C.check_toggles(toggles(*argv), "physx")
    with pytest.raises(SystemExit, match="--box_mu"):
        C.check_toggles(toggles("--as_box"), "newton")
    C.check_toggles(toggles("--as_box", "--box_mu", "0.8"), "physx")


# ---- --as_box: the plan object becomes a box of its extent and mass ----------------------------------------------
MUG = dict(name="mug", role="main", kind="simready", position=[0.5, 0.1, 0.84], orientation=[0, 0, 0.6, 0.8],
           asset="kitchenware_mug_c01", bounding_box=[0.12, 0.09, 0.1], native_extent=[0.13, 0.1, 0.11],
           native_origin_offset=[0, 0, 0.05], physics={"mass_scale": 1.2}, semantic_class="mug")


def test_box_object_keeps_name_pose_extent_and_physics():
    from realm.environments.spec import ObjectSpec

    box = C.box_object(MUG, 0.3233)
    spec = ObjectSpec(**box)
    assert spec.kind == "primitive" and spec.primitive["shape"] == "cube" and spec.asset is None
    assert spec.extent == MUG["bounding_box"] and spec.position == MUG["position"]
    assert spec.orientation == MUG["orientation"] and spec.mass_kg == pytest.approx(0.3233)
    assert spec.physics == {"mass_scale": 1.2} and spec.name == "mug" and spec.role == "main"
    assert spec.scale == [1.0, 1.0, 1.0]                    # no native extent left to rescale the box by
    with pytest.raises(ValueError):
        C.box_object(dict(MUG, articulation={"joint": "j"}), 1.0)


def test_box_plan_replaces_the_object_in_every_env_with_its_plan_mass():
    from realm.environments.spec import ObjectSpec

    class Spec:
        def __init__(self, objects):
            self.objects = objects

    class Plan:
        env_specs = [Spec([ObjectSpec(**dict(MUG, kind="primitive", primitive={"shape": "cube"}, asset=None,
                                             mass_kg=0.25))])] * 2

        def to_dict(self):
            return dict(env_specs=[dict(objects=[dict(MUG)]) for _ in range(2)])

    data, masses = C.box_plan(Plan(), "mug")
    # the box takes the object's plan mass: here a primitive whose own 0.25 kg is outside the mass rule's band of its
    # 12 x 9 x 10 cm ceramic solid (2.48 kg), so the rule's mass; box_plan reports what the box spawns with
    solid = 0.12 * 0.09 * 0.1 * 2300.0
    assert masses == [pytest.approx(solid), pytest.approx(solid)]
    assert all(s["objects"][0]["kind"] == "primitive" and s["objects"][0]["mass_kg"] == pytest.approx(solid)
               for s in data["env_specs"])


# ---- --one_hull / model rows: which prims and shapes are reached ------------------------------------------------
def test_object_matcher_finds_the_entity_prim_and_its_children_but_not_the_robot():
    probed = C.object_leaf_matcher("mug")
    for path in ("/World/envs/env_0/mug", "/World/envs/env_3/mug/Geometry/mesh_0", "/World/envs/env_0/mug__v1",
                 "/World/template/mug"):
        assert probed(path), path
    for path in ("/World/envs/env_0/mug_tray", "/World/envs/env_0/Robot/mug", "/World/envs/env_0/table/mug",
                 "/World/envs/env_0/tea_bag"):
        assert not probed(path), path


def test_scope_shapes_and_model_rows():
    labels = ["/World/envs/env_0/Robot/left_pad", "/World/envs/env_0/mug", "/World/envs/env_1/mug",
              "/World/envs/env_0/tea_bag"]
    shape_body = np.array([0, 1, 1, 2, 3, -1])        # shape 5: static (the table)
    probed = C.object_leaf_matcher("mug")
    assert C.scope_shapes(labels, shape_body, "probed", probed) == [1, 2, 3]
    assert C.scope_shapes(labels, shape_body, "scene", probed) == [1, 2, 3, 4, 5]
    rows = dict(condim=np.full(6, 3), torsional=np.full(6, 0.005), mu=np.full(6, 1.0))
    out = C.model_rows(rows, [1, 2, 3], dict(condim=6, torsional=0.0))
    assert out["condim"].tolist() == [3, 6, 6, 6, 3, 3] and out["torsional"].tolist() == [0.005, 0, 0, 0, .005, .005]
    assert out["mu"].tolist() == [1.0] * 6 and rows["condim"].tolist() == [3] * 6       # inputs untouched


def test_model_override_wrap_keeps_the_solver_signature_isaac_lab_filters_the_cfg_by(monkeypatch):
    """Isaac Lab passes only the MJWarpSolverCfg fields the solver's __init__ names (newton_manager.py:1441): a bare
    (model, *args, **kwargs) wrapper dropped njmax / cone / impratio / use_mujoco_contacts (Newton pick_spoon NaN)."""
    import inspect
    import sys
    import types

    class Array:
        def __init__(self, values):
            self.values = np.asarray(values)

        def numpy(self):
            return self.values

    class Solver:
        def __init__(self, model, njmax=None, cone="pyramidal", impratio=1.0, use_mujoco_contacts=True):
            self.njmax, self.cone = njmax, cone

    module = types.ModuleType("newton.solvers")
    module.SolverMuJoCo = Solver
    monkeypatch.setitem(sys.modules, "newton", types.ModuleType("newton"))
    monkeypatch.setitem(sys.modules, "newton.solvers", module)
    monkeypatch.setattr(Solver, "__init__", Solver.__init__)       # restored after the test
    record = {}
    C.install_model_overrides(C.object_leaf_matcher("mug"), {}, "probed", record)
    fields = set(inspect.signature(Solver.__init__).parameters) - {"self", "model"}
    assert fields == {"njmax", "cone", "impratio", "use_mujoco_contacts"}
    model = types.SimpleNamespace(body_label=["/World/envs/env_0/mug"], shape_body=Array([0]), mujoco=None,
                                  shape_material_mu=Array([0.8]), shape_material_mu_torsional=Array([0.005]),
                                  shape_material_mu_rolling=Array([1e-4]))
    solver = Solver(model, njmax=4096, cone="elliptic")
    assert (solver.njmax, solver.cone) == (4096, "elliptic") and record["probed_shapes"]["count"] == 1


def test_physx_override_splits_shape_offsets_from_scene_fields_and_names_the_output():
    px = C.parse_physx_overrides(["contact_offset=0.002", "min_velocity_iteration_count=4",
                                  "friction_correlation_distance=0.025,solver_type=0"])
    assert px == dict(shape=dict(contact_offset=0.002),
                      scene=dict(min_velocity_iteration_count=4, friction_correlation_distance=0.025, solver_type=0))
    for bad in (["contact_offset=-1"], ["rest_offset=0.004", "contact_offset=0.002"], ["solver_type"]):
        with pytest.raises(ValueError):
            C.parse_physx_overrides(bad)
    args = toggles("--physx_override", "rest_offset=0.001")
    assert C.variant_tag(args) == "__pxrest_offset0.001"
    C.check_toggles(args, "physx")
    with pytest.raises(SystemExit):
        C.check_toggles(args, "newton")


def test_tilt_direction_turns_and_reverses_the_radial():
    radial = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert C.tilt_direction(radial).tolist() == [[-0.0, 1.0], [-1.0, 0.0]]
    assert C.tilt_direction(radial, "-tangent").tolist() == [[0.0, -1.0], [1.0, -0.0]]
    assert C.tilt_direction(radial, "radial").tolist() == radial.tolist()
    assert C.tilt_direction(radial, "-radial").tolist() == (-radial).tolist()
    assert C.variant_tag(toggles("--tilt_dir=-radial")) == "__dirnegradial"


# ---- tilt / tiltramp ---------------------------------------------------------------------------------------------
def test_tilt_force_is_the_tilted_gravity_in_the_table_frame():
    f = C.tilt_force([0.5], 30.0, [[0.0, 1.0]])
    total = f[0] + [0, 0, -0.5 * C.G]
    assert np.linalg.norm(total[:2]) == pytest.approx(0.5 * C.G * np.sin(np.radians(30)))
    assert -total[2] == pytest.approx(0.5 * C.G * np.cos(np.radians(30)))
    assert C.tilt_force([1.0], 0.0, [[1.0, 0.0]]).tolist() == [[0.0, 0.0, 0.0]]
    np.testing.assert_allclose(C.tilt_angles("tiltramp:30", 3), [10, 20, 30])
    np.testing.assert_allclose(C.tilt_angles("tilt:12", 2), [12, 12])


def test_tilt_result_reads_the_onset_angle_of_a_coulomb_block():
    mu = 0.5
    angles = C.tilt_angles("tiltramp:40", 80)
    # Coulomb: at rest below atan(mu), then accelerating along the slope
    a = np.where(np.tan(np.radians(angles)) > mu, C.G * (np.sin(np.radians(angles)) - mu * np.cos(np.radians(angles))),
                 0.0)
    dt = 1 / 15
    x = np.cumsum(np.cumsum(a) * dt) * dt
    pos = np.zeros((80, 2, 3))
    pos[:, 0, 1] = x                                   # env 0 slides along +y (its slope direction)
    quat = np.tile([0, 0, 0, 1.0], (80, 2, 1))
    res = C.tilt_result(pos, quat, angles, np.zeros((2, 3)), np.tile([0, 0, 0, 1.0], (2, 1)),
                        np.array([[0.0, 1.0], [1.0, 0.0]]))
    assert res[0]["slid"] and abs(res[0]["onset_deg"] - np.degrees(np.arctan(mu))) < 3.0
    assert not res[1]["slid"] and res[1]["onset_deg"] is None and res[1]["along_m"] == 0.0


def test_computation_summary_keeps_toggles_apart_and_reports_tilt(tmp_path):
    slide = [dict(distance_m=0.0128, min_dz_m=0.0, tilt_deg=0.0, first_speed=0.5)]
    tilt = [dict(slid=True, onset_deg=26.0, tan_onset=0.488, along_m=0.1, tilt_deg=0.3)]
    for variant, probes in (("base", dict(slide=slide)), ("hull", dict(slide=slide)),
                            ("base", {"tiltramp:40": tilt})):
        d = dict(task="rotate_mug", preset="newton", num_envs=16, dt_div=1, actual_dt=1 / 120, variant=variant,
                 probes=probes, probed_shapes=dict(count=12 if variant == "base" else 1))
        (tmp_path / f"{variant}_{len(list(tmp_path.iterdir()))}.json").write_text(json.dumps(d))
    text = PS.summarize_computation(tmp_path)
    assert "== rotate_mug / newton ==" in text and "== rotate_mug / newton / hull ==" in text
    assert "slid 1/1" in text and "tan(onset) 0.4880" in text and "'count': 1" in text


# ---- hand probe: approach aim, pad check, energy, press ---------------------------------------------------------
def test_grasp_target_aims_the_pads_midpoint_not_the_ee():
    obj = (np.array([0.585, -0.015, 0.7558]), np.array([0.615, 0.015, 0.7858]))          # 3 cm cube on a table
    pads = (np.array([0.58, -0.04, 0.89]), np.array([0.60, 0.06, 0.95]))                 # pads offset from the EE
    ee = np.array([0.55, 0.0, 1.06])
    goal = H.grasp_target(obj, pads, ee)
    shift = goal - ee
    lo, hi = pads[0] + shift, pads[1] + shift
    np.testing.assert_allclose((lo[:2] + hi[:2]) / 2, [0.6, 0.0])                     # pads centred on the cube
    assert lo[2] == pytest.approx(max(0.7558 + H.TIP_ABOVE_BOTTOM_M, 0.7858 - H.TIP_BELOW_TOP_M))
    assert H.between_pads(obj, (lo, hi))["ok"]
    assert H.grasp_target(obj, pads, ee, grasp_dz=0.005)[2] == pytest.approx(goal[2] + 0.005)
    # the old aim (EE over the cube) leaves the cube outside the pads' xy here
    old = (pads[0] + np.r_[0.6 - ee[0], 0.0 - ee[1], 0.0], pads[1] + np.r_[0.6 - ee[0], 0.0 - ee[1], 0.0])
    assert not H.between_pads(obj, old)["centre_between_pads_xy"]


def test_pad_shapes_and_union_bounds():
    labels = ["/World/envs/env_0/Robot/left_inner_finger/col", "/World/envs/env_0/Robot/right_inner_finger_pad/c",
              "/World/envs/env_0/Robot/left_inner_knuckle/col", "/World/envs/env_1/Robot/left_inner_finger/col"]
    lower = np.array([[0, 0, 1.0], [0.1, 0, 0.9], [0, 0, 0.5], [5, 5, 5]])
    upper = lower + 0.01
    lo, hi = H.union_bounds(labels, lower, upper, lambda lab: H.is_pad(lab, "/World/envs/env_0/Robot"))
    assert lo.tolist() == [0, 0, 0.9] and hi.tolist() == pytest.approx([0.11, 0.01, 1.01])
    assert H.union_bounds(labels, lower, upper, lambda lab: False) is None


def test_body_energy_translation_rotation_and_gravity():
    q = np.array([[[0, 0, np.sin(0.4), np.cos(0.4)]]])          # any rotation about z: I is isotropic in xy here
    e = H.body_energy([[2.0]], [[np.diag([0.1, 0.1, 0.2]).ravel()]], q, [[[1.0, 0.0, 0.0]]], [[[0, 0, 3.0]]],
                      [[0.5]])
    assert e["ke_lin"][0] == pytest.approx(1.0) and e["ke_rot"][0] == pytest.approx(0.5 * 0.2 * 9)
    assert e["pe"][0] == pytest.approx(2.0 * H.G * 0.5)
    assert H.body_energy([[2.0]], [[np.eye(3).ravel()]], q, [[[0, 0, 0]]], [[[0, 0, 0]]], [[0.5]],
                         gravity=False)["pe"][0] == 0.0
    # a body-frame inertia rotated with the body: world spin about x seen about the body's y after 90 deg about z
    q90 = np.array([[[0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]]])
    e = H.body_energy([[1.0]], [[np.diag([1.0, 4.0, 1.0]).ravel()]], q90, [[[0, 0, 0]]], [[[1.0, 0, 0]]], [[0.0]])
    assert e["ke_rot"][0] == pytest.approx(0.5 * 4.0)


def test_energy_balance_flags_only_energy_no_drive_put_in():
    dt = 0.01
    power = np.full((5, 1), 2.0)                                # the drive puts in 2 W
    honest = np.cumsum(power, axis=0) * dt - 0.001 * np.arange(5)[:, None]      # minus a little damping
    assert H.energy_balance(honest, power, dt).max() <= 1e-12 + 0.02            # E(0) counts the first step's work
    made = honest.copy()
    made[3:] += 0.5
    assert H.energy_balance(made, power, dt).max() > 0.4


def test_press_heights_and_result():
    z = H.press_heights(0.0, -0.05, 0.02, 15.0)
    assert z[-1] == pytest.approx(-0.05) and np.all(np.diff(z) < 0)
    assert np.max(-np.diff(np.r_[0.0, z])) <= 0.02 / 15 + 1e-12
    step = dict(phase="press", robot_force=[1.0, 2.0], pads_on_main=[0.0, 0.0], arm_torque_ratio=[0.1, 0.2],
                drive_power=[0.0, 0.0], robot_energy=[1.0, 1.0], object_energy=[0.1, 0.1])
    steps = [step, dict(step, phase="hold", robot_force=[30.0, 40.0], object_energy=[0.1, 0.3])]
    r = H.press_result(steps, 0.01)
    assert r["peak_force_N"] == [30.0, 40.0] and r["held_force_N"] == [30.0, 40.0]
    assert r["object_energy_gain_max_J"] == pytest.approx([0.0, 0.2]) and r["energy_balance_max_J"][1] > 0.19


def test_hand_summary_reports_approach_and_press(tmp_path):
    rows = [dict(tag="squeeze", finger_force=[[30.0, 31.0]], gripper_q=[0.5], obj=[[0, 0, 0.8]]) for _ in range(3)]
    press = dict(summary=dict(peak_force_N=[55.0], energy_balance_max_J=[-0.01]), steps=[])
    record = dict(main="cube", variants=dict(action=rows, press=press), press=dict(on="table"),
                  approach=dict(action=dict(ok=True, z_overlap_m=0.02, centre_between_pads_xy=True)))
    path = tmp_path / "stack.json"
    path.write_text(json.dumps(record))
    text = PS.summarize_hand([path])
    assert "action approach: {'ok': True" in text and "press on table: peak_force_N [55.0]" in text


def test_gripper_override_targets_the_group_that_drives_the_gripper_joint_and_merges_into_the_plan():
    from realm.robots.definition import load_definition

    droid = load_definition("droid")
    assert H.gripper_drive_override(droid) == {}
    assert H.gripper_drive_override(droid, effort=8) == {"gripper_drive": {"effort_limit": 8.0}}
    assert H.gripper_drive_override(droid, 2, 8.5) == {"gripper_drive": {"effort_limit": 2.0, "stiffness": 8.5}}
    robot = {"definition": "droid", "actuator_overrides": {"gripper_drive": {"damping": 0.1}, "panda_forearm": {}}}
    merged = H.with_actuator_overrides(robot, {"gripper_drive": {"effort_limit": 8.0}})
    assert merged["actuator_overrides"] == {"gripper_drive": {"damping": 0.1, "effort_limit": 8.0}, "panda_forearm": {}}
    assert robot["actuator_overrides"]["gripper_drive"] == {"damping": 0.1}           # the plan's dict untouched
    from realm.robots.robot_cfg import physics_actuators

    for family in ("physx", "newton"):                       # the build path both engines share takes it
        groups = physics_actuators(droid, family, merged["actuator_overrides"])
        assert groups["gripper_drive"].effort_limit == 8.0 and groups["gripper_drive"].stiffness == droid.actuators["gripper_drive"].stiffness


def test_hand_summary_states_the_drive_against_its_cap(tmp_path):
    "The bottle row of 8ab926d: PhysX's pads per N m match the cube's only against the PD law, not the 4 N m cap."
    rows = [dict(tag="squeeze", finger_force=[[57.6, 57.6]], gripper_q=[0.371], gripper_torque=[4.0],
                 gripper_dof_force=None, obj=[[0.0, 0.0, 0.0]], obj_quat=[[0, 0, 0, 1]], ee=None)] * 16
    record = dict(main="bottle", gripper_effort_limit=4.0, gripper_stiffness=17.0, closed_target=0.7853982,
                  variants=dict(action=rows))
    (tmp_path / "b.json").write_text(json.dumps(record))
    text = PS.summarize_hand([tmp_path / "b.json"])
    assert "PD law [7.04] N m (cap 4)" in text and "telemetry [4.0] N m, pads per N m [28.8]" in text


# ---- A-R35 hand-probe additions: CoM grasp, closing time, cap drift, contact-material groups ---------------------
def test_grasp_at_com_moves_the_pads_over_the_com_and_keeps_the_height_rule():
    obj = (np.array([0.40, -0.05, 0.78]), np.array([0.60, 0.05, 0.81]))      # a lying banana's collider box
    pads = (np.array([0.29, -0.01, 1.00]), np.array([0.31, 0.01, 1.05]))
    ee = np.array([0.30, 0.0, 1.20])
    plain = H.grasp_target(obj, pads, ee)
    com = H.grasp_target(obj, pads, ee, centre_xy=H.grasp_centre("com", obj, [0.47, 0.02, 0.79]))
    assert np.allclose(com[:2] - plain[:2], [-0.03, 0.02]) and com[2] == pytest.approx(plain[2])
    assert np.allclose(H.grasp_centre("bounds", obj), [0.5, 0.0])
    with pytest.raises(ValueError):
        H.grasp_centre("com", obj)


def test_closing_metrics_on_a_linear_close():
    "85 mm closed at 150 mm/s in physics steps of 1/120 s: 10-90 % at the commanded speed, 95 % at 0.538 s."
    dt = 1 / 120
    t = np.arange(0, 1.0, dt)
    gap = np.clip(0.085 - 0.150 * t, 0.0, None)
    m = H.closing_metrics(t, gap)
    assert m["stroke_mm"] == pytest.approx(85.0, abs=0.01)
    assert m["speed_10_90_mm_s"] == pytest.approx(150.0, rel=0.02)
    assert m["t95_s"] == pytest.approx(0.95 * 0.085 / 0.150, abs=dt)
    assert m["peak_mm_s"] == pytest.approx(150.0, rel=1e-6)
    assert H.closing_metrics(t, np.full_like(t, 0.085))["speed_10_90_mm_s"] is None


def test_body_drift_is_zero_for_a_weld_and_one_body():
    base = np.zeros((5, 1, 3))
    cap = np.tile([[0.0, 0.0, 0.21]], (5, 1))[:, None]
    assert H.body_drift(np.concatenate([base, cap], axis=1)) == 0.0
    moved = cap.copy()
    moved[-1, 0, 2] += 0.003
    assert H.body_drift(np.concatenate([base, moved], axis=1)) == pytest.approx(0.003)
    assert H.body_drift(base) == 0.0


def test_material_groups_collapse_shapes_per_group():
    rows = [dict(group="pads", mu=1.0, torsional=0.005), dict(group="pads", mu=1.0, torsional=0.005),
            dict(group="main", mu=0.4, torsional=0.005), dict(group="main", mu=0.4, torsional=None)]
    g = H.material_groups(rows)
    assert g == {"pads": {"mu": [1.0], "torsional": [0.005]}, "main": {"mu": [0.4], "torsional": [0.005, None]}}


def test_hand_summary_prints_close_metrics_bodies_and_finger_net(tmp_path):
    row = dict(tag="lift", finger_force=[[0.0, 0.0]], gripper_q=[0.7], obj=[[0.5, 0.0, 0.8]], finger_net=[[12.0, 0.0]],
               main_bodies=[[[0, 0, 0.8], [0, 0, 1.0]]])
    rec = dict(main="banana", grasp_at="com", com_env0=[0.47, 0.02, 0.79], main_bodies=2,
               contact_material=dict(engine="newton", groups={"pads": {"torsional": [0.005]}}),
               variants=dict(action=[dict(row, tag="squeeze")] * 3 + [row],
                             close=dict(steps=[], dt=1 / 120, metrics=[dict(stroke_mm=80.0, speed_10_90_mm_s=170.0)])))
    path = tmp_path / "x.json"
    path.write_text(json.dumps(rec))
    text = PS.summarize_hand([path])
    assert "close env 0: {'stroke_mm': 80.0" in text and "grasp at com" in text
    assert "finger net (any contact) [[12.0, 0.0]] N" in text and "main body drift (cap vs body 0) per env [0.0] mm" in text
