"""A-R41.3 drop series, host halves: the receiver rule on the ten twins, the probe's plan, the support height, the per-env
metrics on synthetic series and the summary's verdict on dummy records (no simulator)."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tooling.physics import drop_probe as D
from tooling.physics import drop_summary as S

G = 9.81
PLACEMENT_TWINS = ("put_green_block_into_bowl", "pick_spoon", "pick_water_bottle", "put_banana_into_box", "stack_cubes")


def test_twin_receivers():
    assert D.twin_receivers() == {
        "put_green_block_into_bowl": ["bowl"], "pick_spoon": ["plate"], "pick_water_bottle": ["frying_pan"],
        "put_banana_into_box": ["box"], "stack_cubes": ["cube2"], "rotate_marker": [], "rotate_mug": [],
        "push_switch": [], "open_drawer": [], "close_drawer": []}
    cells = D.drop_cells()
    assert len(cells) == 10 and {o for _, _, o in cells} == {"main", "orange"}


def test_receiver_rule_is_the_plan_not_a_name():
    "A rider makes its support a receiver; a target is one whether or not it carries anything."
    from realm.environments.resting import rest_height

    spec = D.plan_for("rotate_marker").env_specs[0]
    assert D.receivers(spec) == []
    plate, marker = spec.object("plate"), spec.object("marker")
    marker.position = [plate.position[0], plate.position[1], marker.position[2]]
    marker.rest_bottom_at(plate.bottom + rest_height(plate, marker))
    assert D.receivers(spec) == ["plate"]
    spec = D.plan_for("stack_cubes").env_specs[0]
    assert spec.riders("cube2") == [] and D.receivers(spec) == ["cube2"]


def test_orange_key():
    from realm.assets.registry import registry

    key, entry = D.orange_key()
    assert key == "food_produce_orange_a01" and registry()[key]["category"] == "orange"
    assert D.registry_key(entry) == key


@pytest.mark.parametrize("task", PLACEMENT_TWINS)
def test_probe_plan_empties_the_receivers_and_adds_one_orange(task):
    from realm.environments.resting import solid_overlap

    plan = D.plan_for(task, num_envs=2)
    names = D.receivers(plan.env_specs[0])
    before = {o.name for o in plan.env_specs[0].objects}
    D.probe_plan(plan, names)
    key = D.orange_key()[0]
    for spec in plan.env_specs:
        for r in names:
            assert spec.riders(r) == []
        oranges = [o for o in spec.objects if D.registry_key(o) == key]
        assert len(oranges) == 1
        orange = oranges[0]
        assert ("orange" in before) == (orange.name in before)
        for r in names:
            assert not spec.object(r).covers(orange.position)
        free = [o for o in spec.objects if o.role != "surface" and o is not orange and o.extent is not None]
        assert all(solid_overlap(orange, o) == 0.0 for o in free)
        for alias in D.OBJECT_ALIASES:
            assert D.resolve_object(spec, alias, key) in {o.name for o in spec.objects}


def test_support_offsets():
    from realm.config.shared import CONTAINER_REST_CLEARANCE
    from realm.environments.resting import rest_height

    spec = D.plan_for("put_green_block_into_bowl").env_specs[0]
    bowl, cube = spec.object("bowl"), spec.object("cube")
    so = D.support_offsets(bowl, cube)
    assert so["container"] and so["offset_xy"] == [0.0, 0.0] and so["floor_min"] <= so["floor_max"] < so["height"]
    centred = type(cube)(**{**cube.__dict__, "position": [bowl.position[0], bowl.position[1], cube.position[2]]})
    assert rest_height(bowl, centred) == pytest.approx(min(so["floor_max"] + CONTAINER_REST_CLEARANCE, so["height"]))
    # a pan's AABB centre lies between basin and handle: the drop point is its basin
    spec = D.plan_for("pick_water_bottle").env_specs[0]
    so = D.support_offsets(spec.object("frying_pan"), spec.object("bottle_of_water"))
    assert so["offset_xy"] != [0.0, 0.0] and 0.0 < so["floor_max"] < 0.35 * so["height"]
    # a box top: the receiver's height, and the orange does not fit on a 3 cm cube
    spec = D.plan_for("stack_cubes").env_specs[0]
    so = D.support_offsets(spec.object("cube2"), spec.object("cube"))
    assert not so["container"] and so["floor_max"] == pytest.approx(0.03)
    assert D.fits(spec.object("cube2"), spec.object("cube"))


def test_series_rows_and_heights():
    assert D.parse_heights("10,20,50,100") == [10.0, 20.0, 50.0, 100.0]
    with pytest.raises(ValueError):
        D.parse_heights("10,-5")
    assert D.series_rows([10, 20], 0.3, 20) == [(10.0, 0.0), (20.0, 0.0), (20.0, 0.3)]
    assert D.series_rows([10], 0.0, 20) == [(10.0, 0.0)]


# ----------------------------------------------------------------------------------------------------------------
# synthetic series: a 6 cm box dropped into a receiver whose floor is 3 mm above its bottom (z 0.78), on the table
# ----------------------------------------------------------------------------------------------------------------
R_LO, R_HI, FLOOR, HALF = np.array([0.4, -0.1, 0.78]), np.array([0.6, 0.1, 0.92]), 0.003, 0.03


def synthetic(height=0.02, speed=0.0, through=False, receiver_flung=False, leave=False, fault=0, fit=True,
              dt=1 / 120, seconds=1.5):
    support = R_LO[2] + FLOOR
    z0 = support + height                      # the object's collider bottom at the release
    t = np.arange(1, int(seconds / dt) + 1) * dt
    bottom = z0 - speed * t - 0.5 * G * t * t
    floor = (R_LO[2] - 0.02) if through else support
    vz = -(speed + G * t)
    landed = bottom <= floor
    bottom = np.where(landed, floor, bottom)
    vz = np.where(landed, 0.0, vz)
    xy = np.tile([0.5, 0.0], (len(t), 1))
    if leave:
        xy[len(t) // 2:, 0] = 0.75             # rolled out over the rim onto the table
        bottom[len(t) // 2:] = R_LO[2]
    x_root = np.c_[xy, bottom + HALF]
    r_root = np.tile((R_LO + R_HI) / 2, (len(t), 1))
    r_speed = np.zeros(len(t))
    r_lo, r_hi = np.tile(R_LO, (len(t), 1)), np.tile(R_HI, (len(t), 1))
    if receiver_flung:
        k = int(np.argmax(landed))
        rise = np.clip(t - t[k], 0, None) * 2.0
        r_root[:, 2] += rise
        r_lo[:, 2] += rise
        r_hi[:, 2] += rise
        r_speed = np.where(t > t[k], 2.0, 0.0)
    return dict(geometry=dict(container=True, floor_max=FLOOR, floor_min=FLOOR, height=0.14, offset_xy=[0, 0],
                              height_m=height, speed_mps=speed, fit=fit, release_root=[0.5, 0.0, z0 + HALF],
                              receiver_release_root=((R_LO + R_HI) / 2).tolist()),
                t=t.tolist(), x_root=x_root.tolist(), x_speed=np.abs(vz).tolist(), r_root=r_root.tolist(),
                r_speed=r_speed.tolist(), tb=t.tolist(), x_lo=np.c_[xy - HALF, bottom].tolist(),
                x_hi=np.c_[xy + HALF, bottom + 2 * HALF].tolist(), r_lo=r_lo.tolist(), r_hi=r_hi.tolist(), fault=fault)


def test_env_metrics_clean_drop():
    m = D.env_metrics(synthetic(0.05))
    assert m["supported"] and not (m["pass_through"] or m["ejected"] or m["left_receiver"])
    assert m["max_penetration_m"] == pytest.approx(0.0, abs=1e-9)
    assert m["impact_speed"] == pytest.approx(np.sqrt(2 * G * 0.05), rel=0.1)
    assert m["contact_t"] == pytest.approx(np.sqrt(2 * 0.05 / G), abs=1 / 60)
    thrown = D.env_metrics(synthetic(0.02, speed=0.3))
    assert thrown["supported"] and thrown["impact_speed"] > D.env_metrics(synthetic(0.02))["impact_speed"]


def test_env_metrics_failures():
    m = D.env_metrics(synthetic(0.02, through=True))
    assert m["pass_through"] and not m["supported"] and m["max_penetration_m"] == pytest.approx(FLOOR + 0.02)
    m = D.env_metrics(synthetic(0.02, receiver_flung=True))
    assert m["ejected_receiver"] and m["receiver_thrown_up"] and m["ejected"] and not m["supported"]
    m = D.env_metrics(synthetic(0.02, leave=True))
    assert m["left_receiver"] and not m["supported"] and not m["pass_through"]
    assert not D.env_metrics(synthetic(0.02, fault=3))["supported"]
    assert D.env_metrics(synthetic(0.02, fit=False))["fit"] is False
    # R2.3's speed rule on the object: faster than 3 m/s while still at its support
    row = synthetic(0.02)
    row["x_speed"][-1] = 4.0
    assert D.env_metrics(row)["ejected_object"]


# ----------------------------------------------------------------------------------------------------------------
# summary on dummy records
# ----------------------------------------------------------------------------------------------------------------
CELL = [("stack_cubes", "cube2", "main")]


def _record(preset, rows):
    return dict(format=D.FORMAT, task="stack_cubes", kind="Default", seed=1234, num_envs=2, preset=preset,
                floor_rule="measured",
                receivers=["cube2"], objects={"main": "cube"},
                census={"cube2": dict(engine=preset, collider={"sdf": 1}, prims=1, vertices=8, contact_offset=[0.002],
                                      rest_offset=[0.0], sdf={"sdfResolution": [256]}, dynamic=True)},
                rows=[dict(receiver="cube2", object="cube", height_mm=h, speed_mps=v,
                           envs=[dict(env=i, receiver_asset="primitive:cube:yellow block", object_asset="primitive:cube",
                                      **row(h / 1000, v)) for i in range(2)]) for h, v, row in rows])


def _all_clean():
    clean = lambda h, v: synthetic(h, speed=v)  # noqa: E731
    return [(h, 0.0, clean) for h in (10, 20, 50, 100)] + [(20, 0.3, clean)]


def test_summary_verdict(tmp_path):
    records = [_record("physx", _all_clean()), _record("newton", _all_clean())]
    v = S.verdict(records, expected=CELL)
    assert v["verdict"] == "clean at <= 50 mm" and v["cells"] == 6
    # a pass-through at 100 mm is reported but does not judge; at 20 mm it does
    bad100 = _all_clean()
    bad100[3] = (100, 0.0, lambda h, v: synthetic(h, through=True))
    assert S.verdict([_record("physx", bad100), records[1]], expected=CELL)["verdict"] == "clean at <= 50 mm"
    bad20 = _all_clean()
    bad20[1] = (20, 0.0, lambda h, v: synthetic(h, through=True))
    v = S.verdict([_record("physx", bad20), records[1]], expected=CELL)
    assert v["verdict"] == "not clean" and v["failing"] == ["physx stack_cubes cube2<-main 20 mm"]
    v = S.verdict(records[:1], expected=CELL)
    assert v["verdict"] == "incomplete" and len(v["missing"]) == 3
    # files on disk, the table and the census render
    for rec in records:
        (tmp_path / f"drop__stack_cubes__Default__{rec['preset']}__s1234__n2.json").write_text(json.dumps(rec))
    loaded = S.load([tmp_path])
    rows = S.groups(loaded)
    assert len(rows) == 10 and all(g["envs"] == 2 and g["supported"] == 2 for g in rows)
    assert "cube2 (primitive:cube:yellow block)" in S.table(rows) and "sdfResolution [256]" in S.census_table(loaded)


def test_probe_module_is_host_safe():
    code = ("import sys, tooling.physics.drop_probe, tooling.physics.drop_summary; "
            "bad = [m for m in ('isaaclab', 'pxr', 'omni', 'torch', 'warp') if m in sys.modules]; "
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


# ----------------------------------------------------------------------------------------------------------------
# A-R42: per-env heights, landing phase, the measured floor, receiver swap, toggles, compare, floor read
# ----------------------------------------------------------------------------------------------------------------
def test_env_heights_and_landing():
    hs = D.parse_env_heights("5:70:1")
    assert len(hs) == 66 and hs[0] == 5.0 and hs[-1] == 70.0
    assert len(D.parse_env_heights("70:135:1")) == 66
    with pytest.raises(ValueError):
        D.parse_env_heights("10:5:1")
    dt, shell = 1 / 120, 0.0034
    for h in (0.01, 0.02, 0.05, 0.1):
        land = D.landing(h, 0.0, dt, shell)
        assert 0.0 <= land["phase"] < 1.0 and land["gap"] <= shell
        assert land["impact_speed"] == pytest.approx(np.sqrt(2 * G * (h - shell)), abs=G * dt)
        assert land["step_travel"] == pytest.approx(land["impact_speed"] * dt)
    # the phase sweeps through [0, 1) as the height grows by one step's travel
    phases = [D.landing(h / 1000, 0.0, dt, shell)["phase"] for h in np.arange(15, 25, 0.25)]
    assert max(phases) - min(phases) > 0.8
    assert D.landing(0.002, 0.3, dt, shell)["step"] == 0


def test_shell_of():
    physx = D.shell_of(dict(engine="physx", contact_offset=[0.002], rest_offset=[0.001]),
                       dict(engine="physx", contact_offset=[0.00136], rest_offset=[0.0]))
    assert physx["contact"] == pytest.approx(0.00336) and physx["shell"] == pytest.approx(0.00436)
    newton = D.shell_of(dict(engine="newton", contact_offset=[0.0], rest_offset=[0.002]),
                        dict(engine="newton", contact_offset=[0.0], rest_offset=[0.002]))
    assert newton["contact"] == pytest.approx(0.004)
    assert D.shell_of(None, {})["shell"] is None


def test_measured_floor_of_a_tray_the_planner_closes():
    "The SB-VRB tray (scale 0.685 < 0.787 x 1.1): the planner rests on its rim, the probe on its measured floor."
    from realm.environments.resting import container_top

    plan = D.plan_for("put_banana_into_box", "SB-VRB", 16, 2026)
    tray = plan.env_specs[9].object("box")
    assert tray.asset == "dishware_plastic_tray_a01" and container_top(tray) is None
    top, closed = D.measured_top(tray)
    assert top is not None and closed
    so = D.support_offsets(tray, plan.env_specs[9].object("orange"))
    assert so["container"] and so["closed_by_ladder"] and so["floor_min"] < 0.2 * so["height"]


def test_swap_receiver_puts_one_asset_in_every_env():
    plan = D.plan_for("put_banana_into_box", num_envs=3)
    D.swap_receiver(plan, "box", "dishware_plastic_tray_a01")
    assert {s.object("box").asset for s in plan.env_specs} == {"dishware_plastic_tray_a01"}
    D.probe_plan(plan, ["box"])
    assert all(s.riders("box") == [] for s in plan.env_specs)


def test_toggle_label_and_stem():
    assert D.toggle_label({}) == "shipped" and D.toggle_label(dict(ccd=None)) == "shipped"
    assert D.toggle_label(dict(ccd=True, depen_cap=5.0)) == "ccd=True,depen_cap=5.0"
    args, toggles = D.parse_args(launcher=False, argv=["--task", "put_banana_into_box", "--env_heights", "5:70:1", "--probe_ccd",
                                  "--sim_preset", "physx", "--out", "/tmp/x"])
    assert args.num_envs == 66 and toggles["ccd"] is True
    assert D.probe_stem(args, toggles).endswith("__h5-70-1__ccdTrue")
    with pytest.raises(SystemExit):
        D.parse_args(launcher=False, argv=["--task", "put_banana_into_box", "--probe_ccd", "--sim_preset", "newton",
                                           "--out", "/tmp/x"])


def _sweep_record(preset="physx", through_band=(18, 22)):
    envs = []
    for i, h in enumerate(D.parse_env_heights("5:30:1")):
        row = synthetic(h / 1000, through=through_band[0] <= h <= through_band[1])
        row["geometry"]["landing"] = D.landing(h / 1000, 0.0, 1 / 120, 0.0034)
        envs.append(dict(env=i, receiver_asset="box_cardboard_open_a01", object_asset="banana", **row))
    return dict(format=D.FORMAT, task="put_banana_into_box", kind="Default", seed=1234, num_envs=len(envs),
                preset=preset, floor_rule="measured", env_heights="5:30:1", toggle="shipped", receivers=["box"],
                objects={"main": "banana"}, census={},
                rows=[dict(receiver="box", object="banana", height_mm=None, speed_mps=0.0, dt=1 / 120, wall_s=30.0,
                           envs=envs)])


def test_sweeps_and_compare():
    rec = _sweep_record()
    (sw,) = S.sweeps([rec])
    assert len(sw["envs"]) == 26 and sum(e["pass_through"] for e in sw["envs"]) == 5
    text = S.sweep_tables([sw])
    assert "pass-through or ejected at (mm): 18, 19, 20, 21, 22" in text and "landing phase" in text
    assert S.groups([rec]) == []                      # sweeps stay out of the judged table
    assert S.compare(rec, json.loads(json.dumps(rec)))["identical"]
    other = json.loads(json.dumps(rec))
    other["rows"][0]["envs"][3]["x_root"][5][2] += 1e-6
    c = S.compare(rec, other)
    assert not c["identical"] and c["max_diff"] == pytest.approx(1e-6)


def test_floor_read_geometry():
    from tooling.physics import floor_read as F

    def slab(z0, z1, half=0.05):
        "Two horizontal squares (top and underside of a floor plate), two triangles each."
        quad = lambda z: [[[-half, -half, z], [half, -half, z], [half, half, z]],  # noqa: E731
                          [[-half, -half, z], [half, half, z], [-half, half, z]]]
        return np.array(quad(z1) + quad(z0), float)

    pts = np.array([[0.0, 0.0], [0.01, -0.02], [0.2, 0.2]])
    hits = F.vertical_hits(slab(0.001, 0.004), pts)
    assert [len(h) for h in hits] == [2, 2, 0]
    f = F.floor_under(hits)
    assert f["points"] == 2 and f["thickness_median"] == pytest.approx(0.003) and f["floor_top_max"] == 0.004
    sheet = F.floor_under(F.vertical_hits(slab(0.004, 0.004)[:2], pts))
    assert sheet["single_surface_points"] == 2 and sheet["thickness_min"] == 0.0
    # a rib above the floor is skipped under a floor hint
    rib = np.concatenate([slab(0.001, 0.004), slab(0.010, 0.012, half=0.02)])
    assert F.floor_under(F.vertical_hits(rib, pts[:1]), floor_hint=0.005)["floor_top_max"] == pytest.approx(0.004)
    assert F.ratio(0.002, 0.0034, 20) == pytest.approx(0.0054 / (np.sqrt(2 * G * 0.02) / 120))


def test_height_tag_scalar_and_per_env():
    from tooling.physics.drop_probe import height_tag

    assert height_tag(20.0) == "20"
    assert height_tag([5.0, 6.0, 7.0]) == "per_env"


def test_compare_cli_needs_no_paths(tmp_path, capsys):
    rec = _sweep_record()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(rec))
    b.write_text(json.dumps(rec))
    S.main(["--compare", str(a), str(b)])
    assert capsys.readouterr().out.startswith("bit-identical")


# ----------------------------------------------------------------------------------------------------------------
# A-R43: the thin-floor rule, receiver-alone offset, walls and scoring rows
# ----------------------------------------------------------------------------------------------------------------
def _cuboid(lo, hi):
    "12 triangles of the closed box lo..hi."
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return c[np.array(faces)]


def _open_box(floor=0.002, wall=0.003, w=0.2, h=0.1):
    parts = [_cuboid([0, 0, 0], [w, w, floor]),
             _cuboid([0, 0, 0], [wall, w, h]), _cuboid([w - wall, 0, 0], [w, w, h]),
             _cuboid([0, 0, 0], [w, wall, h]), _cuboid([0, w - wall, 0], [w, w, h])]
    return np.concatenate(parts)


def test_thin_floor_rule_is_the_shipped_one():
    "The probe's rule is realm.sim.colliders.thin_floor's (no second copy); the probe adds only a cap override."
    from realm.sim.colliders import thin_floor as R
    from tooling.physics import thin_floor_probe as T

    assert T.receiver_contact_offset is R.receiver_contact_offset and T.floor_wall_thickness is R.floor_wall_thickness
    assert (T.THIN_X_M, T.MARGIN_M, T.V_REF_MPS) == (R.THIN_X_M, R.MARGIN_M, R.V_REF_MPS) == (0.007, 0.0025, R.V_REF_MPS)
    dt = 1 / 120
    assert T.rule_offset(0.00176, dt) == pytest.approx(R.receiver_contact_offset(0.00176, dt)) == \
        pytest.approx(0.01504, abs=1e-5)
    assert T.rule_offset(T.THIN_X_M, dt) is None and T.rule_offset(None, dt) is None
    assert T.rule_offset(0.001, dt, current=0.05) == 0.05                         # never lowered
    fw = T.floor_wall_thickness(_open_box(floor=0.002, wall=0.003))
    assert fw["floor"] == pytest.approx(0.002) and fw["wall"] == pytest.approx(0.003)
    assert T.floor_wall_thickness(_open_box(floor=0.006, wall=0.001))["thickness"] == pytest.approx(0.001)
    assert not (Path(__file__).resolve().parents[1] / "tooling/physics/thin_floor.py").exists()


def test_probe_flags_ar43():
    args, toggles = D.parse_args(launcher=False, argv=[
        "--task", "put_banana_into_box", "--receiver", "box", "--receiver_from", "rotate_mug:mug",
        "--object", "main,orange,block", "--env_heights", "5:135:1", "--probe_receiver_offset_rule",
        "--sim_preset", "physx", "--out", "/tmp/x"])
    assert args.num_envs == 131 and toggles["offset_rule"]["thin_x"] == pytest.approx(0.007)
    assert D.toggle_label(toggles) == "offset_rule=on"
    assert "__rrotate_mug-mug" in D.probe_stem(args, toggles)
    args, toggles = D.parse_args(launcher=False, argv=[
        "--task", "put_banana_into_box", "--probe_contact_offset", "0.012", "--probe_offset_side", "receiver",
        "--check", "walls", "--sim_preset", "physx", "--out", "/tmp/x"])
    assert toggles["offset_side"] == "receiver" and D.probe_stem(args, toggles).count("__walls") == 1


def test_receiver_from_and_block():
    plan = D.plan_for("put_banana_into_box", num_envs=2)
    D.swap_receiver_from(plan, "box", "rotate_mug:mug")
    mug = D.plan_for("rotate_mug").env_specs[0].object("mug")
    for spec in plan.env_specs:
        r = spec.object("box")
        assert r.role == "target" and r.usd_path == mug.usd_path and r.bounding_box == mug.bounding_box
    D.probe_plan(plan, ["box"], ("main", "orange", "block"))
    for spec in plan.env_specs:
        assert D.resolve_object(spec, "block") == "block" and spec.object("block").kind == "primitive"
        assert spec.riders("box") == []


def test_through_wall_metric():
    row = synthetic(0.001)
    n = len(row["t"])
    x_lo, x_hi = np.asarray(row["x_lo"]), np.asarray(row["x_hi"])
    k = n // 3
    x_lo[k:, 0] += 0.2                    # out through the +x wall at floor level (below the rim)
    x_hi[k:, 0] += 0.2
    row["x_lo"], row["x_hi"] = x_lo.tolist(), x_hi.tolist()
    m = D.env_metrics(row)
    assert m["through_wall"] and m["left_receiver"] and not m["supported"]
    assert not D.env_metrics(synthetic(0.02))["through_wall"]


def test_scoring_and_walls_summary():
    preds = dict(TOUCH=[False, False], GRASP=[False, False], PLACE_INTO=[False, True], PLACE_ONTO=[False, False],
                 supported=[False, True], placement_geometry=[True, True], sensor_support=None,
                 ladder={"REACH": [False, False]}, main_force=[0.0, 0.0], target_force=[0.0, 1.5],
                 finger_force=[0.0, 0.0], env_contact=[0.0, 0.0])
    rec = dict(preset="physx", task="put_banana_into_box", kind="Default", toggle="offset_rule=on", check="scoring",
               rows=[dict(receiver="box", object="banana", place="floor", height_mm=5.0,
                          controls=[dict(predicates=preds)] * 3,
                          envs=[dict(x_step=[1e-5, 2e-5]), dict(x_step=[3e-5])]),
                     dict(receiver="box", object=D.PADS, hover=True, gaps_reached=[[0.01, 0.01], [0.0051, 0.0049]],
                          controls=[dict(predicates=preds, receiver_drift=[0.0, 1e-4])], envs=[])])
    (held, hover) = S.scoring([rec])
    assert held["PLACE_INTO"] == 1 and held["TOUCH"] == 0 and held["target_force_max"] == 1.5
    assert held["held_step_max_m"] == pytest.approx(3e-5)
    assert hover["row"] == "hover" and hover["receiver_drift_max_m"] == pytest.approx(1e-4)
    assert hover["hover_gap_m"] == [0.0049, 0.0051]
    text = S.extra_tables([rec])
    assert "Scoring with the larger shell" in text


def test_make_room_for_a_large_receiver_and_an_added_object():
    "The pick_spoon tray (0.29 x 0.48 m) on put_banana's table, and the orange added to the crowded V-SC wave."
    plan = D.plan_for("put_banana_into_box", num_envs=3)
    notes = D.swap_receiver_from(plan, "box", "pick_spoon:tray")
    assert any("removed" in n for n in notes)
    D.probe_plan(plan, ["box"], ("main", "orange", "block"))
    names = [[o.name for o in s.objects] for s in plan.env_specs]
    assert all(n == names[0] for n in names)                       # one object list in every env
    for spec in plan.env_specs:
        assert spec.object("box").usd_path.endswith("kitchenware_tray_a01/model.usda")
        assert {"banana", "box", "block"} <= {o.name for o in spec.objects}
    plan = D.plan_for("put_banana_into_box", "V-SC", 4, 1234)
    D.probe_plan(plan, ["box"], ("main", "orange"))
    names = [[o.name for o in s.objects] for s in plan.env_specs]
    assert all(n == names[0] for n in names) and any(D.registry_key(o) == D.orange_key()[0] for o in plan.env_specs[0].objects)


def test_make_room_keeps_main_and_target():
    from realm.placement import PlacementError

    spec = D.plan_for("put_banana_into_box").env_specs[0]
    calls = []

    def place():
        calls.append(1)
        if sum(o.role == "distractor" for o in spec.objects) > 2:
            raise PlacementError("full")

    before = sum(o.role == "distractor" for o in spec.objects)
    removed = D.make_room(spec, place, spec.object("box").position[:2], {"orange"})
    assert len(removed) == before - 2 and "orange" not in removed
    assert {"banana", "box", "orange"} <= {o.name for o in spec.objects}

    def never():
        raise PlacementError("full")

    with pytest.raises(PlacementError):
        D.make_room(spec, never, (0.0, 0.0), {"orange"})
    assert {"banana", "box", "orange"} <= {o.name for o in spec.objects}


def test_inner_faces_of_an_open_box():
    from tooling.physics import thin_floor_probe as T

    fw = T.probe_reading(_open_box(floor=0.002, wall=0.003, w=0.2))
    assert fw["inner"]["+x"] == pytest.approx(0.1 - 0.003) and fw["inner"]["-y"] == pytest.approx(0.1 - 0.003)


def test_severity_split():
    "A dip deeper than the tolerance that ends on the floor is recovered; one that ends below it fell through."
    row = synthetic(0.02)
    x_lo, x_hi = np.asarray(row["x_lo"]), np.asarray(row["x_hi"])
    k = len(x_lo) // 4
    x_lo[k, 2] -= 0.006                   # one sample 6 mm under the floor, then back on it
    x_hi[k, 2] -= 0.006
    row["x_lo"], row["x_hi"] = x_lo.tolist(), x_hi.tolist()
    m = D.env_metrics(row)
    assert m["pass_through"] and m["recovered_dip"] and not m["fell_through"] and m["supported_end"]
    m = D.env_metrics(synthetic(0.02, through=True))
    assert m["pass_through"] and m["fell_through"] and not m["recovered_dip"] and not m["supported_end"]
    m = D.env_metrics(synthetic(0.05))
    assert not (m["pass_through"] or m["fell_through"] or m["recovered_dip"]) and m["supported_end"]


def test_interior_rib_faces():
    "A divider standing on the floor inside the walls is a rib; the floor and the walls are not."
    from tooling.physics import thin_floor_probe as T

    box = _open_box(floor=0.002, wall=0.003, w=0.2, h=0.02)
    rib = _cuboid([0.099, 0.03, 0.002], [0.101, 0.17, 0.02])
    tris = np.concatenate([box, rib])
    fw = T.probe_reading(box)
    points = tris.reshape(-1, 3)
    faces = np.arange(len(points)).reshape(-1, 3)
    drop = T.interior_rib_faces(points, faces, fw)
    assert drop[len(box):].sum() >= 10 and not drop[:len(box)].any()
    args, toggles = D.parse_args(launcher=False, argv=["--task", "put_banana_into_box", "--probe_strip_ribs",
                                                       "--sim_preset", "physx", "--out", "/tmp/x"])
    assert toggles["strip_ribs"] is True and "strip_ribsTrue" in D.probe_stem(args, toggles)


def test_rule_cap():
    from tooling.physics import thin_floor_probe as T

    dt = 1 / 120
    assert T.rule_offset(0.0007, dt) == pytest.approx(0.0161, abs=2e-4)
    assert T.rule_offset(0.0007, dt, cap=0.015) == 0.015
    assert T.rule_offset(0.0018, dt, cap=0.016) == pytest.approx(0.01500, abs=1e-4)
    args, toggles = D.parse_args(launcher=False, argv=["--task", "put_banana_into_box", "--probe_receiver_offset_rule",
                                                       "--probe_rule_cap", "0.015", "--sim_preset", "physx",
                                                       "--out", "/tmp/x"])
    assert toggles["offset_rule"]["cap"] == 0.015
