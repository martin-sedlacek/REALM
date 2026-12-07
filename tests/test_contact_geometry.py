"""The drawer probe's contact geometry and contact rows (tooling/physics/contact_geometry.py, drawer_probe --keep_steps /
--contact_rows, tooling/physics/sweep_contact_summary.py) on synthetic boxes and a fake env: signed distance and
penetration depth, the handle's roles, the per-pair aggregation, and the probe's rows unchanged with the flags off.
No simulator."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tooling.physics import contact_geometry as cg
from tooling.physics import drawer_probe as dp
from tooling.physics import sweep_contact_summary as scs

I3 = np.eye(3)


def _sd(a, ra, ta, b, rb, tb, **kw):
    return cg.signed_distance(cg.posed(a, ra, ta), cg.posed(b, rb, tb), **kw)


def test_signed_distance_of_two_unit_boxes_face_edge_and_corner():
    box = cg.box_shape([0, 0, 0], [0.5, 0.5, 0.5])
    assert _sd(box, I3, [0, 0, 0], box, I3, [1.02, 0, 0]) == (pytest.approx(0.02), True)
    # edge-edge and corner-corner gaps: the separating-axis bound is refined to the exact distance
    assert _sd(box, I3, [0, 0, 0], box, I3, [1.01, 1.02, 0])[0] == pytest.approx(np.hypot(0.01, 0.02))
    assert _sd(box, I3, [0, 0, 0], box, I3, [1.01, 1.02, 1.015])[0] == pytest.approx(
        np.linalg.norm([0.01, 0.02, 0.015]), abs=1e-6)
    # far apart: a lower bound only
    value, exact = _sd(box, I3, [0, 0, 0], box, I3, [1.2, 1.3, 0])
    assert not exact and value <= np.hypot(0.2, 0.3) + 1e-12
    assert _sd(box, I3, [0, 0, 0], box, I3, [1.0, 0, 0]) == (pytest.approx(0.0), True)


def test_penetration_depth_is_the_smallest_overlap_also_when_rotated():
    box = cg.box_shape([0, 0, 0], [0.5, 0.5, 0.5])
    assert _sd(box, I3, [0, 0, 0], box, I3, [0.9, 0.05, 0])[0] == pytest.approx(-0.1)
    r = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    gap = 1.3 - 0.5 - np.sqrt(0.5)          # the rotated box's edge toward the face
    assert _sd(box, I3, [0, 0, 0], box, r, [1.3, 0, 0], refine_m=0.2)[0] == pytest.approx(gap)
    assert _sd(box, I3, [0, 0, 0], box, r, [1.15, 0, 0])[0] == pytest.approx(1.15 - 0.5 - np.sqrt(0.5))


def test_a_finger_slab_through_a_post_and_beside_it():
    post = cg.box_shape([0, 0, 0], [0.005, 0.01, 0.01])                 # a 1 x 2 x 2 cm post
    pad = cg.box_shape([0, 0, 0], [0.002, 0.011, 0.02])                  # a 4 mm pad
    assert _sd(pad, I3, [0.004, 0, 0], post, I3, [0, 0, 0])[0] == pytest.approx(-0.003)
    assert _sd(pad, I3, [0.010, 0, 0], post, I3, [0, 0, 0])[0] == pytest.approx(0.003)


def test_primitive_points_cover_the_primitive():
    cyl = cg.primitive_points(dict(type="cylinder", radius=0.01, height=0.04, axis=0))
    assert np.allclose(cyl.max(0), [0.02, 0.01, 0.01]) and np.allclose(cyl.min(0), [-0.02, -0.01, -0.01])
    assert np.allclose(np.linalg.norm(cg.primitive_points(dict(type="sphere", radius=0.03)), axis=1), 0.03)


def _drawer_boxes():
    "A drawer front, its bar 2.7 cm in front and two posts (body frame: y out of the face, x along the bar)."
    return [cg.box_shape([0, 0, 0], [0.195, 0.0025, 0.045], name="plate"),
            cg.box_shape([0, 0.027, 0.0], [0.075, 0.01, 0.01], name="bar"),
            cg.box_shape([-0.07, 0.0135, 0.0], [0.005, 0.0135, 0.01], name="post_a"),
            cg.box_shape([0.07, 0.0135, 0.0], [0.005, 0.0135, 0.01], name="post_b"),
            cg.box_shape([0.19, -0.15, 0.0], [0.005, 0.15, 0.04], name="side")]


def test_handle_roles_by_geometry():
    roles = cg.handle_roles(_drawer_boxes(), [0.0, 0.027, 0.0], [0.15, 0.015, 0.015])
    assert roles == ["drawer", "bar", "post", "post", "drawer"]
    assert cg.handle_roles(_drawer_boxes(), [1.0, 1.0, 1.0], [0.15, 0.015, 0.015]) == ["drawer"] * 5


def test_nearest_shape_names_the_collider_under_a_contact_point():
    shapes = _drawer_boxes()
    assert shapes[cg.nearest_shape(shapes, [-0.07, 0.008, 0.0105])]["name"] == "post_a"
    assert shapes[cg.nearest_shape(shapes, [0.0, 0.037, 0.0])]["name"] == "bar"


def test_aggregate_contacts_sums_per_pair_with_axial_and_weighted_point():
    out = np.array([0.0, 1.0, 0.0])
    rows = cg.aggregate_contacts([
        dict(link="f", shape="post", force=[3.0, -4.0, 0.0], point=[0.0, 0.0, 0.0], sep=-0.001),
        dict(link="f", shape="post", force=[0.0, -5.0, 0.0], point=[1.0, 0.0, 0.0], sep=0.0),
        dict(link="g", shape="bar", force=[1.0, 0.0, 0.0], point=[2.0, 2.0, 2.0])], out)
    assert [(r["link"], r["shape"], r["n"]) for r in rows] == [("f", "post", 2), ("g", "bar", 1)]
    assert rows[0]["force"] == [3.0, -9.0, 0.0] and rows[0]["axial"] == -9.0 and rows[0]["sep_min"] == -0.001
    assert rows[0]["point"] == [0.5, 0.0, 0.0] and rows[1]["sep_min"] is None


def test_credit_runs_drop_their_steps_unless_kept():
    rec = dict(steps=[1], envs=[])
    dp.drop_steps(rec, "credit")
    assert "steps" not in rec
    for mode, keep in (("credit", True), ("arm", False)):
        rec = dict(steps=[1])
        dp.drop_steps(rec, mode, keep)
        assert rec["steps"] == [1]


def _fake_run(extra=None):
    n = 2
    state = dict(q=np.zeros(n), openness=np.zeros(n), main_force=np.zeros(n), finger_force=np.zeros((n, 2)),
                 gripper_q=np.zeros(n), bar=np.zeros((n, 3)), env_contact=np.zeros(n, bool),
                 self_contact=np.zeros(n, bool), carcass_force=np.zeros(n), out=np.tile([0.0, 1.0, 0.0], (n, 1)))
    drawer = SimpleNamespace(read=lambda: state, ROW=dp.Drawer.ROW, finite=dp.Drawer.finite)
    result = SimpleNamespace(obs=SimpleNamespace(ee_pos=np.zeros((n, 3))), stages=np.zeros((n, 1), bool),
                             success=np.zeros(n, bool))
    env = SimpleNamespace(step=lambda action: result, to_robot_frame=lambda i, x: x, divergence=np.zeros(n, bool),
                          h=SimpleNamespace(robot=SimpleNamespace(data=SimpleNamespace(joint_pos=np.zeros((n, 7)))),
                                            arm_joint_ids=list(range(7))))
    run = object.__new__(dp.Run)
    run.env, run.drawer, run.n = env, drawer, n
    run.limits = np.tile([-1.0, 1.0], (n, 7, 1))
    run.rows, run.stage_rows, run.success_rows, run.tags = [], [], [], []
    run.cmd, run.cmd_rot, run.grip = np.zeros((n, 3)), np.zeros((n, 3)), np.ones(n)
    run.extra = extra
    run.step("sweep")
    return run.rows[0]


def test_step_rows_are_unchanged_without_contact_rows_and_extended_with_them():
    plain = _fake_run()
    assert set(plain) == {"tag", *dp.Drawer.ROW, "joint_margin", "joint_margins", "cmd", "ee", "divergence", "finite"}
    extended = _fake_run(lambda run: dict(contact_rows=[[], []], finger_sd=[[[0.1]], [[0.2]]], finger_pose=[{}, {}]))
    assert {k: v for k, v in extended.items() if k in plain} == plain
    assert set(extended) - set(plain) == {"contact_rows", "finger_sd", "finger_pose"}


def _record():
    "A two-env sweep: env 0's finger passes 3 mm into post_a on the forward stroke, then drags the drawer back."
    tags = ["sweep"] * 3 + ["sweep_back"] * 4
    opening = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.05, 0.0], [0.13, 0.0], [0.10, 0.0], [0.08, 0.0]]
    steps = []
    for k, (tag, o) in enumerate(zip(tags, opening)):
        sd0 = [[0.02, -0.003 if k == 1 else 0.01, 0.03, 0.05]]
        rows0 = []
        if tag == "sweep_back" and k < 5:
            rows0 = [dict(link="left_inner_finger", shape="post_b", force=[0.0, 40.0, 0.0], axial=40.0,
                          point=[0.0, 0.0, 0.0], n=1, sep_min=-0.001)]
        if k == 6:
            rows0 = [dict(link="left_outer_finger", shape="plate", force=[0.0, -5.0, 0.0], axial=-5.0,
                          point=[0.0, 0.0, 0.0], n=1, sep_min=0.0)]
        steps.append(dict(tag=tag, openness=o, contact_rows=[rows0, []],
                          finger_sd=[sd0, [[0.1, 0.1, 0.1, 0.1]]]))
    geo = dict(fingers=[dict(name="left_inner_finger")],
               drawer=[dict(name="plate", role="drawer"), dict(name="post_a", role="post"),
                       dict(name="post_b", role="post"), dict(name="bar", role="bar")],
               thresholds=[[0.004, 0.002, 0.002, 0.002]], shape_by="engine", error=None)
    return dict(preset="newton", contact_geometry=geo, runs=dict(sweep=dict(tags=tags, steps=steps)))


def test_sweep_summary_names_the_penetration_the_drag_and_the_closing():
    s = scs.summarize(_record())
    fwd, back = s["phases"]
    assert (fwd["tag"], fwd["steps"], back["tag"], back["steps"]) == ("sweep", [0, 2], "sweep_back", [3, 6])
    post = fwd["envs"][0]["min_sd"]["post:post_a"]
    assert post["sd_m"] == -0.003 and post["step"] == 1 and post["beyond_margin"] is True
    assert fwd["envs"][0]["min_sd"]["bar"]["sd_m"] == 0.05 and fwd["envs"][0]["peak_contact"] is None
    peak = back["envs"][0]["peak_contact"]
    assert (peak["force_n"], peak["axial_n"], peak["shape"], peak["peak_inward_axial_n"]) == (40.0, 40.0, "post_b", -5.0)
    cl = back["envs"][0]["closing"]
    assert cl["from_step"] == 4 and cl["closing_steps"] == 2 and cl["closing_steps_without_contact"] == 1
    assert list(cl["inward_pairs"]) == ["left_outer_finger x plate"]
    assert back["envs"][0]["openness_trace"] == [0.05]
    assert any("BEYOND" in line for line in scs.report(s))
    with pytest.raises(ValueError, match="keep_steps"):
        scs.summarize(dict(preset="physx", runs=dict(sweep=dict(tags=[]))))


# --contact_bodies all: every non-robot body (A-R37)
def test_face_edge_and_force_split():
    plate = cg.box_shape([0, 0, 0], [0.195, 0.0025, 0.045])
    face, edge, value = cg.face_of(plate, [0.0, 0.0026, 0.0])
    assert edge is None and value == pytest.approx(0.0001)
    assert cg.face_label(plate["planes"][face, :3], [0, 1, 0], [0, 0, 1]) == "front"
    face, edge, _ = cg.face_of(plate, [0.0, 0.0025, 0.045])
    assert {cg.face_label(plate["planes"][f, :3], [0, 1, 0], [0, 0, 1]) for f in (face, edge)} == {"front", "top"}
    assert cg.split_force([3.0, 4.0, 0.0], [0.0, 2.0, 0.0]) == (pytest.approx(4.0), pytest.approx(3.0))
    pts = np.array([[0, 0, 0], [1, 1, 1.0]])
    assert cg.best_frame(dict(a=pts + 1, b=pts + 0.001), pts) == ("b", pytest.approx(0.001))


def test_finger_names_number_a_link_with_several_colliders():
    from tooling.physics.drawer_contacts import finger_names

    assert finger_names(["a", "b", "b", "c"]) == ["a", "b#0", "b#1", "c"]


def _all_probe():
    "A ContactProbe in --contact_bodies all mode on fakes: a finger through a drawer plate, a carcass box."
    from tooling.physics import drawer_contacts as dc

    n, drawer = 2, "/World/envs/env_0/cab/d"
    boxes = [cg.box_shape([0, 0.027, 0], [0.075, 0.01, 0.01], path=drawer + "/bar", rel="bar", piece=0, source="t"),
             cg.box_shape([0, 0, 0], [0.195, 0.0025, 0.045], path=drawer + "/plate", rel="plate", piece=0, source="t")]
    for s, name, role in zip(boxes, ["bar", "plate"], ["bar", "drawer"]):
        s.update(name=name, role=role)
    carcass = [cg.box_shape([0, -0.1, 0.06], [0.2, 0.1, 0.01], path="/World/envs/env_0/cab/base/m", piece=k,
                            source="physx_cooked") for k in range(2)]
    finger = cg.box_shape([0, 0, 0], [0.002, 0.01, 0.02], path="/World/envs/env_0/Robot/lf/c", rel="Robot/lf/c",
                          link="lf", link_id=1, name="lf")
    pos = np.zeros((n, 3, 3))
    origins = np.array([[0.0, 0, 0], [5.0, 0, 0]])
    pos[:, 1] = [0.0, 0.004, 0.0]
    pos += origins[:, None, :]
    quat = np.tile([0, 0, 0, 1.0], (n, 3, 1))
    env = SimpleNamespace(h=SimpleNamespace(robot=SimpleNamespace(
        data=SimpleNamespace(body_link_pos_w=pos, body_link_quat_w=quat), body_names=["a", "lf", "b"])),
        _origins=origins, num_envs=n)
    asset = SimpleNamespace(data=SimpleNamespace(body_link_pos_w=np.zeros((n, 4, 3)) + origins[:, None, :],
                                                 body_link_quat_w=np.tile([0, 0, 0, 1.0], (n, 4, 1))))
    p = object.__new__(dc.ContactProbe)
    p.fingers, p.drawer_shapes, p.finger_links, p.n, p.family = [finger], boxes, ["lf"], n, "physx"
    p.margins, p.error, p.notes, p.every, p.drawer_path, p.raw, p.env = {}, None, [], True, drawer, None, env
    p.drawer = SimpleNamespace(handles=[SimpleNamespace(asset=asset, inst=i) for i in range(n)], body_ids=[2, 2],
                               geo=[dict(axis=[0, 1, 0])])
    eb = object.__new__(dc.EnvBodies)
    eb.env, eb.n, eb.family, eb.notes = env, n, "physx", []
    eb.bodies = [dict(path=drawer, static=False, pieces=boxes, rel="cab/d"),
                 dict(path="/World/envs/env_0/cab/base", static=False, pieces=carcass, rel="cab/base")]
    eb.poses = lambda: {(i, b["path"]): (np.eye(3), origins[i]) for i in range(n) for b in eb.bodies}
    p.env_bodies = eb
    p.pairs = SimpleNamespace(read=lambda: [
        dict(env=0, link="lf", body=drawer, shape=None, force=np.array([0, 25.0, 0]), point=np.array([0, 0.0026, 0]),
             sep=-0.0003, n_out=np.array([0, 1.0, 0]), fn=25.0, ft=1.0),
        dict(env=1, link="lf", body="/World/envs/env_1/cab/base", shape=None, force=np.array([0, 0, -30.0]),
             point=np.array([5.0, -0.1, 0.07]), sep=0.0, n_out=np.array([0, 0, -1.0]), fn=30.0, ft=None)])
    return p


def test_every_body_rows_name_body_piece_face_and_frame():
    p = _all_probe()
    row = p(SimpleNamespace(state={"out": np.tile([0, 1.0, 0], (2, 1))}))
    assert p.error is None
    (front,), (lid,) = row["contacts"]
    assert (front["body"], front["piece"], front["face"], front["fn"], front["ft"]) == ("cab/d", "plate#0", "front",
                                                                                          25.0, 1.0)
    assert front["normal_drawer"] == [0.0, -1.0, 0.0] and front["face_normal_drawer"] == [0.0, 1.0, 0.0]
    assert lid["body"] == "cab/base" and lid["point_drawer"] == [0.0, -0.1, 0.07] and lid["face"] == "top"
    assert row["contact_rows"][0][0]["shape"] == "plate" and row["contact_rows"][1] == []
    assert row["body_sd"][0][0] == [pytest.approx(-0.0085), 0, 1] and row["body_sd"][0][1][2] in (0, 1)


def _body_record():
    "Two phases with --contact_bodies all rows: a carcass contact on the forward stroke, an outward pull after."
    bodies = [dict(path="/e/cab/d", rel="cab/d", source="t"), dict(path="/e/cab/base", rel="cab/base",
                                                                    source="physx_cooked (32 pieces)")]
    fwd = dict(link="lf", body="cab/base", piece="m#4", face="front", fn=60.0, force=[0, -60.0, 0], axial=-60.0,
               point_drawer=[0, 0.06, 0.05], sep=-0.001)
    pull = dict(link="lf", body="cab/d", piece="Cube#0", face="front", fn=20.0, ft=0.5, force=[0, 20.0, 0], axial=20.0,
                point_drawer=[0, 0.0026, 0], normal_drawer=[0, -1.0, 0], face_normal_drawer=[0, 1.0, 0])
    steps = [dict(tag="sweep", openness=[0.0], contacts=[[fwd]], body_sd=[[None, [-0.001, 0, 4]]]),
             dict(tag="sweep_back", openness=[0.05], contacts=[[pull]], body_sd=[[[0.0, 0, 0], [0.04, 0, 4]]])]
    geo = dict(fingers=[dict(name="lf")], drawer=[], bodies=bodies, drawer_body="/e/cab/d", drawer_axis_body=[0, 1, 0])
    return dict(preset="physx", contact_geometry=geo, runs=dict(sweep=dict(steps=steps)))


def test_summary_names_the_blocker_and_reads_an_outward_front_face_force_as_a_defect():
    rec = _body_record()
    b = scs.blocker(rec, "sweep", "sweep")
    assert (b["body"], b["piece"], b["force_n"], b["finger_sd_m"], b["step"]) == ("cab/base", "m#4", 60.0, -0.001, 0)
    assert scs.body_distance(rec, "sweep", "sweep_back", "cab/base") == {0: [0.04, "lf", 4, 1]}
    (key, g), = scs.outward(rec, "sweep", "sweep_back").items()
    assert key == "lf x Cube#0 [front]" and g["axial_from_normal_n"] == 20.0
    assert g["reading"].startswith("contact defect") and "1/1" in g["reading"]


def test_carcass_overhang_and_approach_clearance_on_a_lip():
    from tooling.physics import carcass_overhang as co

    def box(lo, hi):
        return [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]

    drawer = [dict(points=box([-0.195, -0.045, -0.0025], [0.195, 0.045, 0.0])),        # the front, face at z = 0
              dict(points=box([-0.075, -0.01, 0.017], [0.075, 0.01, 0.037]))]          # the bar
    lip = dict(points=box([-0.25, 0.04, -0.3], [0.25, 0.2, 0.002]))                       # 2 mm over the face's top
    wall = dict(points=box([0.3, -0.2, -0.3], [0.31, 0.2, 0.0]))
    out = co.overhangs(dict(bodies={"/c/base_link": [lip, wall], "/c/d0": drawer}), margin=0.005)
    d = out["drawers"]["d0"]
    assert d["max_overhang_m"] == pytest.approx(0.002) and [r["piece"] for r in d["pieces_in_front"]] == [0]
    assert d["approach_min_clearance_m"] < 0 and d["approach_worst_piece"] == 0 and not d["approach_passes"]
