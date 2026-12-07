"""An object planned on another one rests on the surface under its footprint (realm.environments.resting).

The box top for every ordinary support; on an open container the measured inner surface: the floor when the
footprint fits between the walls, the rim when it does not. Host only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import CONTAINER_REST_CLEARANCE  # noqa: E402
from realm.environments.resting import (  # noqa: E402
    CONTAINER_SCALE_MARGIN,
    PROFILES_PATH,
    container_top,
    is_round,
    load_profiles,
    profile_key,
    registry_axes,
    rest_height,
    turn_top,
)
from realm.environments.spec import EnvSpec, ObjectSpec, RobotSpec  # noqa: E402
from realm.environments.footprints import crossing  # noqa: E402

CUBE = dict(kind="primitive", primitive={"shape": "cube"})
SPHERE = dict(kind="primitive", primitive={"shape": "sphere"})
YAW45 = [0.0, 0.0, float(np.sin(np.pi / 8)), float(np.cos(np.pi / 8))]


def _box_profile(n=20, wall=2, floor=0.1, open_above_scale=0.0):
    "A square tray: ``wall`` cells of rim at full height around a floor at ``floor`` of the height."
    heights = np.full((n, n), floor)
    heights[:wall], heights[-wall:], heights[:, :wall], heights[:, -wall:] = 1.0, 1.0, 1.0, 1.0
    return {"containers": {"tub": (heights, open_above_scale)}, "round": frozenset({"ball"})}


def _tub(**kw):
    "A 0.20 x 0.20 x 0.05 m tub (2 cm walls, floor 5 mm up) standing on z = 0.8."
    return ObjectSpec(name="tub", role="target", kind="simready", asset="tub", position=[0.5, 0.0, 0.825],
                      native_extent=[0.2, 0.2, 0.05], **kw)


def _block(x=0.5, y=0.0, size=0.04, **kw):
    kw = kw or CUBE
    return ObjectSpec(name="block", role="distractor", position=[x, y, 0.9], bounding_box=[size, size, 0.03], **kw)


def test_an_ordinary_support_holds_an_object_on_its_box_top():
    under = ObjectSpec(name="u", role="target", position=[0.5, 0.0, 0.83], bounding_box=[0.1, 0.1, 0.06], **CUBE)
    assert rest_height(under, _block()) == under.height            # the same float: plans without a container are unchanged
    assert container_top(under) is None


def test_an_object_that_fits_between_the_walls_rests_on_the_floor_with_the_clearance():
    profiles = _box_profile()
    assert rest_height(_tub(), _block(), profiles) == pytest.approx(0.005 + CONTAINER_REST_CLEARANCE)
    # anywhere on the floor, up to the walls (inner half-width 8 cm, the block's 2 cm)
    assert rest_height(_tub(), _block(x=0.5 + 0.059, y=-0.059), profiles) == pytest.approx(0.007)


def test_a_footprint_over_a_wall_rests_on_the_rim():
    profiles = _box_profile()
    assert rest_height(_tub(), _block(x=0.5 + 0.065), profiles) == pytest.approx(0.05)     # 5 mm into the wall
    assert rest_height(_tub(), _block(size=0.19), profiles) == pytest.approx(0.05)         # wider than the floor
    assert rest_height(_tub(), _block(x=0.5 + 0.3), profiles) == pytest.approx(0.05)       # not over it at all: its top


def test_a_round_footprint_is_the_inscribed_ellipse_not_the_rectangle():
    """The banana twin's case: a 9 cm orange 45 degrees to the tray, near a wall. Its bounding square's corner
    is over the wall, the orange is not."""
    profiles = _box_profile()
    tub = _tub(orientation=YAW45)
    at = 0.5 + 0.03 * np.cos(np.pi / 4), 0.03 * np.sin(np.pi / 4)        # 3 cm along the tub's own x
    square = _block(x=at[0], y=at[1], size=0.09)
    ball = _block(x=at[0], y=at[1], size=0.09, **SPHERE)
    asset = ObjectSpec(name="block", role="distractor", kind="simready", asset="ball", position=[at[0], at[1], 0.9],
                       native_extent=[0.09, 0.09, 0.07])
    assert is_round(ball, profiles) and is_round(asset, profiles) and not is_round(square, profiles)
    assert rest_height(tub, square, profiles) == pytest.approx(0.05)
    assert rest_height(tub, ball, profiles) == pytest.approx(0.007)
    assert rest_height(tub, asset, profiles) == pytest.approx(0.007)


def test_a_scaled_tilted_or_closed_container_is_measured_as_it_stands():
    profiles = _box_profile()
    half = _tub(bounding_box=[0.1, 0.1, 0.025])                          # scaled by 0.5: floor 2.5 mm, walls 1 cm
    half.position = [0.5, 0.0, 0.8125]
    assert rest_height(half, _block(size=0.03), profiles) == pytest.approx(0.0025 + CONTAINER_REST_CLEARANCE)
    assert rest_height(half, _block(size=0.09), profiles) == pytest.approx(0.025)
    on_its_side = _tub(orientation=[float(np.sin(np.pi / 4)), 0.0, 0.0, float(np.cos(np.pi / 4))])
    assert container_top(on_its_side, profiles) is None
    assert rest_height(on_its_side, _block(), profiles) == on_its_side.height
    # the collider ladder closes this asset with one hull below scale 0.6: at 0.5 objects stand on that hull
    closing = _box_profile(open_above_scale=0.6)
    assert container_top(half, closing) is None and rest_height(half, _block(size=0.03), closing) == half.height
    assert container_top(_tub(), closing) is not None
    just_above = _tub(bounding_box=[0.2 * 0.6 * CONTAINER_SCALE_MARGIN * 0.99] * 2 + [0.05])
    assert container_top(just_above, closing) is None                    # inside the margin: still closed


def test_profile_keys_name_the_asset_not_the_path_spelling():
    def usd(path):
        return ObjectSpec(name="o", role="distractor", kind="usd", usd_path=path, position=[0, 0, 0])
    assert profile_key(usd("${REALM_ASSET_ROOT}/bimanual/assets/objects/kitchenware_tray_a01/model.usda")) \
        == "registry/kitchenware_tray_a01"
    assert profile_key(usd("/data/realm_assets/simready/kitchenware_tray_a01/simready_usd/sm_kitchenware_tray_a01_01.usd")) \
        == "kitchenware_tray_a01"
    assert profile_key(usd("${REALM_REPO}/custom_assets/impact_drawer/usd/cabinet.usd")) is None
    assert profile_key(ObjectSpec(name="o", role="distractor", kind="simready", asset="kitchenware_bowl_c01",
                                  position=[0, 0, 0])) == "kitchenware_bowl_c01"
    assert profile_key(_block()) is None


def test_a_rows_profile_turns_with_the_axes_its_size_gives():
    """An object-list row is measured in source axes; the object's wrapper permutes them by the axes rule at its
    size, and the planner turns the measured map with it (a quarter turn about z: transpose, then flip)."""
    heights = np.arange(16.0).reshape(4, 4)
    assert (turn_top(heights, (0, 1, 2)) == heights).all()
    turned = turn_top(heights, (1, 0, 2))        # new x = -source y, new y = source x
    assert all(turned[a, b] == heights[b, 3 - a] for a in range(4) for b in range(4))
    assert turn_top(heights, (0, 2, 1)) is None   # a new up axis: no top map

    def tray(box):
        return ObjectSpec(name="t", role="target", kind="usd", position=[0, 0, 0], bounding_box=box,
                          usd_path="${REALM_ASSET_ROOT}/bimanual/assets/objects/"
                                   "palatial_d00820_storage_container_tray/model.usda")
    assert registry_axes(tray([0.1089, 0.1595, 0.0539])) == (0, 1, 2)
    assert registry_axes(tray([0.235, 0.251, 0.057])) == (1, 0, 2)
    assert registry_axes(_block()) == (0, 1, 2)


def test_the_recorded_profiles_are_well_formed():
    assert PROFILES_PATH.exists()
    profiles = load_profiles()
    assert {"registry/kitchenware_tray_a01", "kitchenware_tray_a01"} <= set(profiles["containers"])
    assert "registry/food_produce_orange_a01" in profiles["round"]
    assert "registry/kitchenware_tray_a01" not in profiles["round"]
    for key, (heights, open_above_scale) in profiles["containers"].items():
        assert heights.shape[0] == heights.shape[1] >= 8, key
        assert heights.min() >= 0.0 and heights.max() <= 1.0, key
        assert 0.0 <= open_above_scale < 1.0, key          # a container at scale 1 is open at scale 1
    tray, _ = profiles["containers"]["registry/kitchenware_tray_a01"]
    assert tray[8:16, 8:16].max() <= 0.10 and tray[0, 4:20].min() == 1.0      # floor in the middle, rim at the edge


# ------------------------------------------------------------------------------------------------
# EnvSpec: riders and replace_object use the same rule (the real tray profile)
# ------------------------------------------------------------------------------------------------
TRAY = dict(kind="usd", usd_path="${REALM_ASSET_ROOT}/bimanual/assets/objects/kitchenware_tray_a01/model.usda",
            native_extent=[0.26731, 0.44968, 0.07136])


def _spec(objects):
    table = ObjectSpec(name="table", role="surface", position=[0.6, 0.0, 0.4], bounding_box=[0.8, 1.2, 0.8], **CUBE)
    main = ObjectSpec(name="main", role="main", position=[0.4, -0.4, 0.815], bounding_box=[0.03] * 3, **CUBE)
    return EnvSpec(task="t", task_type="put", instruction="", robot=RobotSpec(definition="droid"),
                   objects=[table, main] + objects, cameras=[], lights=[],
                   spawn_bbox={"x_min": 0.3, "x_max": 0.9, "y_min": -0.4, "y_max": 0.4, "z": 0.8})


def _in_tray(name="ball", size=0.06, **kw):
    kw = kw or SPHERE
    tray = ObjectSpec(name="tray", role="target", position=[0.6, 0.0, 0.8 + 0.07136 / 2], **TRAY)
    o = ObjectSpec(name=name, role="distractor", position=[0.6, 0.05, 0.9], bounding_box=[size, size, 0.05], **kw)
    o.rest_bottom_at(tray.bottom + rest_height(tray, o))
    return tray, o


def test_an_object_on_the_tray_floor_is_its_rider_and_one_on_its_box_top_is_not():
    tray, ball = _in_tray()
    spec = _spec([tray, ball])
    assert tray.bottom + 0.002 < ball.bottom < tray.bottom + 0.01          # on the floor, not on the rim plane
    assert spec.riders("tray") == [ball]
    ball.rest_bottom_at(tray.bottom + tray.height)                         # the pre-fix plan: 6 cm above the floor
    assert spec.riders("tray") == []


def test_riders_move_with_the_tray_and_follow_a_swapped_support():
    tray, ball = _in_tray()
    spec = _spec([tray, ball])
    spec.move_object("tray", 0.5, -0.1)
    assert ball.position[:2] == pytest.approx([0.5, -0.05]) and spec.riders("tray") == [ball]
    # an ordinary block in the tray's place: the ball stands on its box top
    block = ObjectSpec(name="tray", role="target", position=list(tray.position), bounding_box=[0.2, 0.3, 0.04], **CUBE)
    spec.replace_object("tray", block)
    assert block.bottom == pytest.approx(0.8) and ball.bottom == pytest.approx(0.84)
    assert spec.riders("tray") == [ball]
    # and a tray swapped back in: on its floor again, not on the top of its box
    again = ObjectSpec(name="tray", role="target", position=list(block.position), **TRAY)
    spec.replace_object("tray", again)
    assert again.bottom == pytest.approx(0.8) and again.bottom + 0.002 < ball.bottom < again.bottom + 0.01
    assert spec.riders("tray") == [ball]


def test_a_replacement_for_an_object_in_a_container_finds_its_own_level():
    tray, ball = _in_tray()
    spec = _spec([tray, ball])
    small = ObjectSpec(name="ball", role="distractor", position=list(ball.position), bounding_box=[0.04, 0.04, 0.1], **CUBE)
    spec.replace_object("ball", small)
    assert small.bottom == pytest.approx(tray.bottom + rest_height(tray, small)) and small.bottom < tray.bottom + 0.01
    wide = ObjectSpec(name="ball", role="distractor", position=list(small.position), bounding_box=[0.3, 0.3, 0.02], **CUBE)
    spec.replace_object("ball", wide)                                      # wider than the tray: across its rim
    assert wide.bottom == pytest.approx(tray.bottom + tray.height)
    assert spec.riders("tray") == [wide]


# ------------------------------------------------------------------------------------------------
# the twins
# ------------------------------------------------------------------------------------------------
def _plan(task, perturbation, seed, catalog, num_envs=8):
    from realm.environments.planner import build_plan
    return build_plan(f"REALM_DROID10_TWIN/{task}/default.yaml", perturbation, num_envs, np.random.default_rng(seed),
                      catalog=catalog, seed=seed)


@pytest.mark.parametrize("perturbation", ["Default", "VB-POSE", "VSB-NOBJ", "B-HOBJ"])
def test_the_banana_twins_orange_is_planned_on_the_box_floor(perturbation, catalog):
    for spec in _plan("put_banana_into_box", perturbation, 1234, catalog).env_specs:
        box, orange = spec.object("box"), spec.object("orange")
        assert spec.riders("box") == [orange]
        assert box.bottom + 0.002 <= orange.bottom <= box.bottom + 0.01, (orange.bottom, box.bottom)
        assert orange.bottom < box.bottom + box.height - 0.04              # 5 cm below the plane it was planned on


@pytest.mark.parametrize("seed", [1234, 1235, 1236])
def test_the_orange_stands_beside_a_swapped_receiver_that_cannot_hold_it(seed, catalog):
    """SB-VRB swaps the box for a catalogue receiver and the orange keeps its xy, 5 cm from the receiver's
    centre. No catalogue bowl holds a 9 cm orange there: the 10 cm bowl does not reach under its centre, and
    on the 15-18 cm bowls its footprint reaches over the rim. So it stands on the table, where the box stood,
    and the bowl moves clear of it (``EnvSpec.replace_object``, ``keep_on_support``) -- never planned on a rim.
    A receiver that is not a measured container holds it on its box top, like any block."""
    from realm.environments.legalize import keep_on_support
    from realm.environments.object_specs import spec_from_entry

    # Exercise a receiver that cannot hold the rider directly; the SB-VRB sampler now uses
    # different receiver categories for 'put' and 'stack', and does not swap targets for 'pick'.
    beside = 0
    for spec in _plan("put_banana_into_box", "Default", seed, catalog).env_specs:
        old = spec.target_object()
        before = crossing(spec, old)
        replacement = spec_from_entry(old.name, "target", catalog.get("kitchenware_bowl_c01"),
                                      old.position, old.orientation, maximum_dim=.185)
        spec.replace_object(old.name, replacement)
        keep_on_support(spec, replacement, before)
        box, orange = spec.target_object(), spec.object("orange")
        if container_top(box) is None:
            assert [o.name for o in spec.riders(box.name)] == ["orange"]
            assert orange.bottom == pytest.approx(box.bottom + box.height)
            continue
        beside += 1
        assert spec.riders(box.name) == [] and not crossing(spec, box)
        assert orange.bottom == pytest.approx(box.bottom, abs=1e-9)                    # both on the table
        assert orange.bottom == pytest.approx(spec.spawn_bbox["z"], abs=1e-3)
    assert beside


def test_a_rider_follows_a_swapped_container_only_onto_its_floor():
    "replace_object: onto the floor of a container that holds it; beside one whose rim its footprint reaches over."
    for size, held in ((0.06, True), (0.3, False)):
        tray, ball = _in_tray(size=size)
        spec = _spec([tray, ball])
        assert (rest_height(tray, ball) < tray.height) == held and spec.riders("tray") == [ball]
        again = ObjectSpec(name="tray", role="target", position=list(tray.position), **TRAY)
        spec.replace_object("tray", again)
        assert again.covers(ball.position)
        if held:
            assert spec.riders("tray") == [ball] and again.bottom + 0.002 < ball.bottom < again.bottom + 0.01
        else:
            assert spec.riders("tray") == [] and ball.bottom == pytest.approx(again.bottom)


def test_v_sc_places_every_distractor_on_the_table_not_in_the_box(catalog):
    for spec in _plan("put_banana_into_box", "V-SC", 1234, catalog).env_specs:
        assert spec.riders("box") == []
        for o in spec.distractors():
            assert o.bottom == pytest.approx(spec.spawn_bbox["z"], abs=1e-6)


@pytest.mark.parametrize("task", ["stack_cubes", "rotate_mug", "rotate_marker", "put_green_block_into_bowl", "push_switch"])
def test_twins_without_an_object_in_a_container_have_no_container_rider(task, catalog):
    for spec in _plan(task, "Default", 1234, catalog).env_specs:
        for under in spec.objects:
            if container_top(under) is not None:
                assert spec.riders(under.name) == [], (task, under.name)
