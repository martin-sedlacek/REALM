"Twin builder: two 1.x objects dropped on one spot get separate supported spots; built twins carry no such pair."

import glob

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

bt = pytest.importorskip("tooling.twins.build_twins")
from realm.environments.planner import load_camera_extrinsics  # noqa: E402
from realm.environments.resting import rest_height  # noqa: E402

YAW0 = [0.0, 0.0, 0.0, 1.0]
TABLE = {"name": "table", "position": [0.6, 0.0, 0.4], "bounding_box": [0.8, 1.2, 0.8], "orientation": YAW0}
SPAWN = {"x_min": 0.4, "x_max": 0.8, "y_min": -0.3, "y_max": 0.3, "z": 0.8}


def obj(name, role, xy, size=0.05):
    return {"name": name, "role": role, "position": [xy[0], xy[1], 0.8 + size / 2], "bounding_box": [size] * 3,
            "orientation": YAW0}


def test_the_distractor_moves_off_the_immutable_and_keeps_clear_of_everything():
    dice2, dice1 = obj("toy_dice2", "distractor", (0.5, -0.2)), obj("toy_dice1", "immutable", (0.5, -0.2))
    cube = obj("cube", "main", (0.6, 0.0), 0.03)
    placed = [dice2, dice1, cube]
    assert bt.separate_duplicates("t", placed, SPAWN, TABLE, set()) == ["toy_dice2"]
    assert dice1["position"][:2] == [0.5, -0.2] and cube["position"][:2] == [0.6, 0.0]
    x, y, z = dice2["position"]
    assert z == pytest.approx(0.825) and 0.4 + 0.025 <= x <= 0.8 - 0.025 and -0.3 + 0.025 <= y <= 0.3 - 0.025
    for other in (dice1, cube):   # the planner's 5 cm separation
        assert not bt.footprints_overlap(bt.footprint_corners(dice2, pad=0.05 - 1e-6), bt.footprint_corners(other))


def test_among_equals_the_later_one_moves_and_resting_or_offset_objects_stay():
    a, b = obj("toy_dice1", "distractor", (0.45, -0.14)), obj("toy_dice2", "distractor", (0.45, -0.14))
    box = obj("box", "target", (0.42, 0.31), 0.39)
    orange = obj("orange", "distractor", (0.42, 0.31), 0.09)          # stacked on the box: shares its spot
    knife = obj("knife", "distractor", (0.6, 0.0), 0.2)
    bowl = obj("bowl", "distractor", (0.55, -0.05), 0.2)              # a partial overlap: 1.x layout, kept
    placed = [box, knife, bowl, orange, a, b]
    assert bt.separate_duplicates("t", placed, SPAWN, TABLE, {"orange"}) == ["toy_dice2"]
    assert a["position"][:2] == [0.45, -0.14] and orange["position"][:2] == [0.42, 0.31]
    assert knife["position"][:2] == [0.6, 0.0] and bowl["position"][:2] == [0.55, -0.05]


def test_two_scored_objects_on_one_spot_fail_the_build():
    with pytest.raises(ValueError, match="neither is a distractor"):
        bt.separate_duplicates("t", [obj("cube", "main", (0.5, 0.0)), obj("cube2", "target", (0.5, 0.0))],
                               SPAWN, TABLE, set())


def _aabb(o):
    m = np.abs(Rotation.from_quat(o.get("orientation", YAW0)).as_matrix())
    e = m @ np.asarray(o.get("bounding_box") or o["native_extent"], float)
    c = np.asarray(o["position"], float)
    return c - e / 2, c + e / 2


@pytest.mark.parametrize("path", sorted(glob.glob("realm/config/tasks/REALM_DROID10_TWIN/*/default.yaml")))
def test_built_twins_plan_no_two_free_objects_at_one_spot_unless_stacked(path):
    cfg = yaml.safe_load(open(path))
    free = [o for o in cfg["objects"] if not o.get("fixed_base")]
    for i, a in enumerate(free):
        for b in free[:i]:
            if not np.allclose(a["position"][:2], b["position"][:2], atol=1e-3):
                continue
            alo, blo = _aabb(a)[0], _aabb(b)[0]
            # standing on the other one: on its box top, or in an open container on its measured floor
            sa, sb = bt.as_spec(a), bt.as_spec(b)
            stacked = (abs(alo[2] - (blo[2] + rest_height(sb, sa))) < 1e-3
                       or abs(blo[2] - (alo[2] + rest_height(sa, sb))) < 1e-3)
            assert stacked, f"{path}: {a['name']} and {b['name']} are planned at one spot without standing on each other"


# ---- 2.x assets at their 1.x pose (the drawer cabinet) and the support built under them -------------------------

def test_cabinet_aabb_centre_is_the_1x_root_pose_plus_the_rotated_asset_offset():
    # 1.x Drawers_Near_Table open_drawer: cabinet root at (0.3584, -0.6632, 0.5) env, world quat re-expressed in the
    # env frame; the cabinet's AABB centre sits 0.341 m along asset y (its up) from the root prim's origin
    q = [0.061628, -0.704416, -0.704416, 0.061628]
    offset = [0.0199, 1.1508 - 0.8097584, -0.0088]          # native_origin_offset minus the authored root translate
    position, orientation = bt.pose_1x([0.3584, -0.6632, 0.5], q, offset)
    assert position == pytest.approx([0.3403, -0.6753, 0.841], abs=1e-3)   # the 1.x parity analysis of 2026-11-04
    assert orientation == q


@pytest.mark.parametrize("task", ["open_drawer", "close_drawer"])
def test_built_drawer_twin_stands_the_cabinet_at_its_1x_height_on_a_table_cut_to_it(task):
    cfg = yaml.safe_load(open(f"realm/config/tasks/REALM_DROID10_TWIN/{task}/default.yaml"))
    stage = yaml.safe_load(open(f"realm/config/stages/twin_{task}.yaml"))
    cab = next(o for o in cfg["objects"] if o["name"] == "drawer")
    lo, hi = _aabb(cab)
    top = stage["surface"]["position"][2] + stage["surface"]["bounding_box"][2] / 2
    assert lo[2] == pytest.approx(top, abs=1e-3)                       # the cabinet stands on the table
    assert cab["position"][2] == pytest.approx({"open_drawer": 0.841, "close_drawer": 0.891}[task], abs=2e-3)
    assert stage["spawn_bbox"]["z"] == pytest.approx(top, abs=1e-3)   # distractors are placed on that table
    # the 1.x camera poses clear the cabinet (on a full-height table its top rose 0.18 m into them)
    ext = load_camera_extrinsics()
    base = stage["robot"]["position"][2] + stage["robot"]["base_height"]
    for key in cfg["camera_extrinsics"].values():
        cam_z = base + ext[key]["pos"][2]
        assert cam_z > hi[2] + 0.015, f"{task}: camera {key} at z {cam_z:.3f} against the cabinet top {hi[2]:.3f}"


# ------------------------------------------------------------------------------------------------
# Round tops (2.5.3): measured from the furniture piece, declared in the stage entry, collided as drawn
# ------------------------------------------------------------------------------------------------
ROUND = {"name": "round", "position": [0.6156, 0.1007, 0.5574], "bounding_box": [0.7461, 0.7461, 0.4456],
         "orientation": [0.0, 0.0, 0.274211, 0.96167], "top_shape": "disc"}       # the banana twin's coffee table
ROUND_SPAWN = {"x_min": 0.25, "x_max": 0.85, "y_min": -0.14, "y_max": 0.36, "z": 0.7802}


def test_the_top_shape_is_measured_from_the_piece():
    furniture = pytest.importorskip("tooling.twins.furniture")
    assert furniture.top_shape(furniture.table_round((0.75, 0.75, 0.45))) == "disc"
    for kind, size in (("table_rect", (0.84, 0.79, 0.78)), ("counter", (0.6, 1.2, 0.9)), ("cabinet", (0.5, 0.5, 0.6))):
        assert furniture.top_shape(furniture.BUILDERS[kind](size)) == "box", kind
    oval = furniture.table_round((0.75, 0.75, 0.45))
    oval.size = (0.75, 0.9, 0.45)                    # a round top narrower than the piece: no description yet
    with pytest.raises(ValueError, match="not the disc inscribed"):
        furniture.top_shape(oval)


def test_a_cylinder_part_collides_as_the_prism_around_it():
    furniture = pytest.importorskip("tooling.twins.furniture")
    points, counts, idx = furniture.prism_mesh(0.7461, 0.03)
    pts, faces = np.asarray(points), np.asarray(idx).reshape(-1, 3)
    assert len(pts) <= 64 and set(counts) == {3}     # under both engines' hull vertex limit; triangles only
    radius = np.hypot(pts[:, 0], pts[:, 1])
    assert radius.min() == pytest.approx(radius.max())
    assert radius.max() * np.cos(np.pi / furniture.PRISM_SIDES) == pytest.approx(0.7461 / 2)   # flats touch the cylinder
    assert radius.max() - 0.7461 / 2 < 0.004         # corners 3 mm past the drawn rim
    assert pts[:, 2].min() == pytest.approx(-0.015) and pts[:, 2].max() == pytest.approx(0.015)
    volume = sum(np.dot(pts[a], np.cross(pts[b], pts[c])) for a, b, c in faces) / 6          # closed, facing out
    assert volume == pytest.approx(furniture.PRISM_SIDES * np.tan(np.pi / furniture.PRISM_SIDES) * (0.7461 / 2) ** 2 * 0.03)


def test_a_duplicate_on_a_round_table_gets_a_spot_on_its_disc():
    """Regression: the builder drew toy_dice2's spot in the round table's bounding box (the turned box's AABB,
    1.03 m across a 0.75 m table) and put it at (0.2975, -0.1076), past the rim."""
    a, b = obj("toy_dice1", "distractor", (0.45, -0.14)), obj("toy_dice2", "distractor", (0.45, -0.14))
    a["position"][2] = b["position"][2] = 0.8052
    assert bt.separate_duplicates("t", [a, b], ROUND_SPAWN, ROUND, set()) == ["toy_dice2"]
    x, y = b["position"][:2]
    far = np.hypot(abs(x - ROUND["position"][0]) + 0.025, abs(y - ROUND["position"][1]) + 0.025)
    assert far <= 0.7461 / 2 - 0.05 + 1e-9           # every corner on the disc, 5 cm from the rim
    from realm.placement import support_region
    _, square = support_region(ROUND_SPAWN, ROUND["position"], bt.env_extent(ROUND))            # the 2.5.1 top
    _, disc = support_region(ROUND_SPAWN, ROUND["position"], ROUND["bounding_box"], disc=True)
    assert square.holds(0.2975, -0.1076, 0.025, 0.025) and not disc.holds(0.2975, -0.1076)     # where it was


def test_the_built_round_table_twin_declares_its_disc():
    stage = yaml.safe_load(open(bt.REPO / "realm/config/stages/twin_put_banana_into_box.yaml"))
    assert stage["surface"]["top_shape"] == "disc"
    others = [f for f in glob.glob(str(bt.REPO / "realm/config/stages/twin_*.yaml")) if "put_banana_into_box" not in f]
    assert others and all("top_shape" not in yaml.safe_load(open(f))["surface"] for f in others)


def test_pull_into_reach_keeps_the_moved_footprint_on_a_round_top():
    far = {"name": "cup", "role": "main", "position": [0.92, 0.1007, 0.8], "bounding_box": [0.06, 0.06, 0.05],
           "orientation": YAW0}
    bt.pull_into_reach("t", [far], ROUND, {})
    x, y = far["position"][:2]
    assert np.hypot(x, y) <= bt.REACH_MAX_M
    assert np.hypot(abs(x - ROUND["position"][0]) + 0.03, abs(y - ROUND["position"][1]) + 0.03) <= 0.7461 / 2
    corner = {"name": "cup", "role": "main", "position": [0.86, 0.34, 0.8], "bounding_box": [0.06, 0.06, 0.05],
              "orientation": YAW0}                         # on the bounding square's corner, off the disc and out of reach
    bt.pull_into_reach("t", [corner], ROUND, {})
    x, y = corner["position"][:2]
    assert np.hypot(abs(x - ROUND["position"][0]) + 0.03, abs(y - ROUND["position"][1]) + 0.03) <= 0.7461 / 2


# ------------------------------------------------------------------------------------------------
# Turned rectangular tops: measured from the furniture piece and its yaw, declared in the stage entry
# ------------------------------------------------------------------------------------------------
TURNED = {"name": "turned", "position": [1.1593, -0.3118, 0.3787], "bounding_box": [1.8639, 1.115, 0.7147],
          "orientation": [0.0, 0.0, 0.91941, 0.3933],                       # pick_water_bottle's table, yaw 133.68 deg
          "top_rectangle": {"extent": [1.8639, 1.115], "yaw_deg": 133.68}}
BOX_CORNER = {"x_min": 1.6, "x_max": 2.2, "y_min": 0.0, "y_max": 0.7, "z": 0.736}   # in the table's bounding box, off the table


def on_turned(xy, half, margin=0.0):
    "All four corners of the axis-aligned footprint on TURNED's own rectangle inset by ``margin``."
    pts = np.array([[xy[0] + sx * half - TURNED["position"][0], xy[1] + sy * half - TURNED["position"][1], 0.0]
                    for sx in (-1, 1) for sy in (-1, 1)])
    local = Rotation.from_quat(TURNED["orientation"]).inv().apply(pts)[:, :2]
    return bool((np.abs(local) <= np.asarray(TURNED["bounding_box"][:2]) / 2 - margin + 1e-9).all())


def test_the_top_extent_is_measured_from_the_piece():
    furniture = pytest.importorskip("tooling.twins.furniture")
    assert furniture.top_extent(furniture.table_rect((1.8639, 1.115, 0.7147))) == [1.8639, 1.115]
    assert furniture.top_extent(furniture.counter((0.6, 1.2, 0.9))) == [0.6, 1.2]
    with pytest.raises(ValueError, match="not centred"):
        furniture.top_extent(furniture.chair((0.46, 0.41, 0.83)))            # its highest part is a leg of the back


def test_a_duplicate_on_a_turned_table_gets_a_spot_on_the_table_not_on_its_bounding_box():
    def moved(surface):
        a, b = obj("toy_dice1", "distractor", (1.2, -0.3)), obj("toy_dice2", "distractor", (1.2, -0.3))
        assert bt.separate_duplicates("t", [a, b], BOX_CORNER, surface, set()) == ["toy_dice2"]
        return b["position"][:2]
    assert on_turned(moved(TURNED), 0.025, margin=0.05)                     # every corner on the table, 5 cm from its edge
    undeclared = {k: v for k, v in TURNED.items() if k != "top_rectangle"}
    assert not on_turned(moved(undeclared), 0.025)                          # the bounding-box rule: a spot in the air


def test_only_a_support_turned_off_the_env_axes_declares_its_rectangle():
    from realm.placement import off_axes
    stages = {f: yaml.safe_load(open(f))["surface"] for f in glob.glob(str(bt.REPO / "realm/config/stages/*.yaml"))}
    assert len(stages) >= 10
    declared = {}
    for path, surface in stages.items():
        yaw = float(Rotation.from_quat(surface.get("orientation") or YAW0).as_euler("xyz", degrees=True)[2])
        turned = off_axes(yaw) and surface.get("top_shape") != "disc"
        assert ("top_rectangle" in surface) == turned, f"{path}: surface yaw {yaw:.2f} deg"
        if turned:
            declared[path.split("/")[-1]] = surface["top_rectangle"]
            assert abs((surface["top_rectangle"]["yaw_deg"] - yaw + 90) % 180 - 90) < 0.01
    assert declared == {"twin_pick_water_bottle.yaml": {"extent": [1.8639, 1.115], "yaw_deg": 133.68}}
