"""A Newton matrix pass must prove its perturbation was applied and its task object is in view."""
from __future__ import annotations

import copy
from functools import lru_cache

import numpy as np
import pytest

from tooling.physics import twin_checks
from tooling.physics.twin_matrix import plan_cell
from tests._sweeps import TYPE_TASKS, cases  # noqa: E402

TASKS = ("put_green_block_into_bowl", "put_banana_into_box", "rotate_marker", "rotate_mug", "pick_spoon",
         "pick_water_bottle", "stack_cubes", "push_switch")      # pick_water_bottle: a yawed, rounded quaternion


@lru_cache(maxsize=None)
def spec(robot, task, kind, seed=0):
    "The env spec of a twin-matrix cell, planned once per module; callers read it."
    cell = plan_cell(robot, task, kind, seed)
    if cell["status"] != "ready":
        return None
    plan = cell["plan"]
    return plan["env_specs"][0]          # every robot's twin plan is a ScenePlan


@pytest.mark.parametrize("robot", ["DROID", "YAM"])
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.sweep(*cases(robot=["DROID"], task=TYPE_TASKS), dict(robot="YAM", task="put_green_block_into_bowl"))
def test_every_runnable_setting_changes_the_field_it_owns_and_default_changes_nothing(robot, task):
    from tooling.gallery.cells import kinds

    base = spec(robot, task, "Default")
    assert set(kinds()) == {"Default", *twin_checks.SEMANTIC, *twin_checks.KIND_CHECKS, "V-SC", "SB-NOUN",
                            "SB-VRB", "VB-POSE", "VB-MOBJ", "VSB-NOBJ"}
    for kind in kinds():
        cell = spec(robot, task, kind)
        if cell is None:        # declared refusal or opt-out: never simulated, never a pass
            continue
        effect = twin_checks.plan_effect(kind, base, cell)
        assert effect["applied"], (robot, task, kind, effect)
        if kind == "Default":
            assert effect["changed"] == []
        else:
            # The same plan presented as another setting, or as Default, is not an applied perturbation.
            assert not twin_checks.plan_effect("Default", base, cell)["applied"]
            assert not twin_checks.plan_effect(kind, base, base)["applied"]


def test_plan_effect_is_specific_to_the_owning_setting():
    base = spec("DROID", "pick_spoon", "Default")
    moved = spec("DROID", "pick_spoon", "VB-POSE")
    for other in ("VB-MOBJ", "VSB-NOBJ", "S-LANG", "V-SC", "V-LIGHT", "V-BG", "B-HOBJ", "SB-NOUN"):
        assert not twin_checks.plan_effect(other, base, moved)["applied"], other
    with pytest.raises(KeyError):
        twin_checks.plan_effect("V-UNKNOWN", base, moved)


def camera(position=(0., 0., 1.), forward=(1., 0., 0.), size=(320, 240), focal=200., crop=None):
    """OpenGL camera at ``position`` looking along ``forward`` with world z up."""
    forward = np.asarray(forward, float)/np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    matrix = np.stack([right, up, -forward], 1)
    w = np.sqrt(1+np.trace(matrix))/2
    quat = [(matrix[2, 1]-matrix[1, 2])/(4*w), (matrix[0, 2]-matrix[2, 0])/(4*w), (matrix[1, 0]-matrix[0, 1])/(4*w), w]
    return dict(position=list(position), orientation=quat,
                intrinsics=[[focal, 0, size[0]/2], [0, focal, size[1]/2], [0, 0, 1]],
                crop=list(crop or (0, 0, size[1], size[0])))


def test_projection_follows_the_opengl_camera_convention():
    view = camera()
    pixels, depth = twin_checks.camera_pixels([[2., 0., 1.], [2., -.5, 1.], [2., 0., 1.5], [-2., 0., 1.]],
                                              view["position"], view["orientation"], view["intrinsics"])
    np.testing.assert_allclose(depth, [2., 2., 2., -2.], atol=1e-9)
    np.testing.assert_allclose(pixels[0], [160., 120.], atol=1e-9)          # optical axis: principal point
    assert pixels[1][0] > 160 and abs(pixels[1][1]-120) < 1e-9             # world -y is image right
    assert pixels[2][1] < 120 and abs(pixels[2][0]-160) < 1e-9             # world +z is image up


def box(centre, half=.02, role="main"):
    centre = np.asarray(centre, float)
    return dict(role=role, lower=(centre-half).tolist(), upper=(centre+half).tolist())


def test_object_behind_beside_or_cropped_out_of_the_camera_is_not_visible():
    view = camera()
    seen = twin_checks.box_visibility(**{k: v for k, v in box([1., 0., 1.]).items() if k != "role"}, camera=view)
    assert seen["centre_in_view"] and seen["fraction"] == 1.
    for centre in ([-1., 0., 1.], [1., 3., 1.], [1., 0., 3.]):
        hidden = twin_checks.box_visibility(**{k: v for k, v in box(centre).items() if k != "role"}, camera=view)
        assert not hidden["centre_in_view"] and hidden["fraction"] == 0.
    # The delivered image is a crop of the sensor image: an object in the cropped-away margin is not seen.
    margin = box([1., -1.3, 1.])
    full = twin_checks.box_visibility(margin["lower"], margin["upper"], camera(size=(640, 240)))
    cropped = twin_checks.box_visibility(margin["lower"], margin["upper"], camera(size=(640, 240), crop=(0, 160, 240, 320)))
    assert full["centre_in_view"] and not cropped["centre_in_view"]
    partly = twin_checks.box_visibility([1., .7, .9], [1., .9, 1.1], view)
    assert 0. < partly["fraction"] < 1.


def test_main_object_must_be_inside_at_least_one_policy_camera():
    cameras = dict(head=camera(), wrist=camera(forward=(-1., 0., 0.)))
    seen = twin_checks.task_visibility(dict(spoon=box([1., 0., 1.]), bowl=box([1., 5., 1.], role="target")), cameras)
    assert seen["main_visible"] and seen["cameras_seeing"] == dict(main=["head"], target=[])
    assert len(seen["rows"]) == 4
    missed = twin_checks.task_visibility(dict(switch=box([0., 0., 3.]), bowl=box([1., 0., 1.], role="target")), cameras)
    assert not missed["main_visible"] and missed["cameras_seeing"]["target"] == ["head"]
    assert not twin_checks.task_visibility({}, cameras)["main_visible"]     # no measured main: never visible


def built(**changes):
    row = dict(name="spoon", role="main", prim=True, identity_ok=True, physical=True, shapes=2, scale_error=0.,
               authored_position_error_m=0., authored_orientation_error=0., reset_centre_error=[.001, 0., -.002])
    row.update(changes)
    return row


@pytest.mark.parametrize("change", [dict(prim=False), dict(identity_ok=False), dict(shapes=0),
                                    dict(scale_error=.05), dict(authored_position_error_m=.01),
                                    dict(authored_orientation_error=.01), dict(primitive_extent_error_m=.004)])
def test_object_not_built_as_planned_is_reported(change):
    assert twin_checks.object_verdict(built()) == (True, [])
    ok, problems = twin_checks.object_verdict(built(**change))
    assert not ok and len(problems) == 1


def test_only_task_objects_that_left_their_planned_pose_count_as_displaced():
    assert not twin_checks.displaced(built())
    assert twin_checks.displaced(built(reset_centre_error=[.06, 0., 0.]))
    assert twin_checks.displaced(built(reset_centre_error=[0., 0., -.035]))        # tipped over or sunk
    assert twin_checks.displaced(built(role="target", reset_centre_error=[.04, .04, 0.]))
    assert not twin_checks.displaced(built(role="distractor", reset_centre_error=[.2, 0., 0.]))
    assert not twin_checks.displaced(built(reset_centre_error=None))


def test_sorted_extent_error_ignores_axis_order_only():
    assert twin_checks.sorted_extent_error([.1, .2, .3], [.3, .1, .2]) == 0.
    assert twin_checks.sorted_extent_error([.1, .2, .3], [.1, .2, .36]) == pytest.approx(.2)


def test_light_draw_must_move_image_brightness_in_its_direction():
    dark = dict(scale=.4, color=[1., .9, .8])
    assert twin_checks.light_image_effect(dark, [100, 100, 100], [70, 68, 66])["agrees"] is True
    assert twin_checks.light_image_effect(dark, [100, 100, 100], [100.5, 100, 100])["agrees"] is False
    # A warm tint can darken the image although the scale is above one: the prediction includes it.
    warm = dict(scale=1.142, color=[1., .76, .56])
    effect = twin_checks.light_image_effect(warm, [100, 100, 100], [102, 97, 91])
    assert effect["predicted_factor"] < 1 and effect["agrees"] is True
    neutral = twin_checks.light_image_effect(dict(scale=1.01, color=[1., 1., 1.]), [100, 100, 100], [99, 99, 99])
    assert neutral["decisive"] is False and neutral["agrees"] is None


def test_required_checks_cover_every_setting():
    from tooling.gallery.cells import kinds

    for kind in kinds():
        required = twin_checks.required_checks(kind)
        assert set(twin_checks.COMMON_CHECKS) <= set(required)
        assert (kind in twin_checks.KIND_CHECKS) == (len(required) == len(twin_checks.COMMON_CHECKS)+1)


def test_plan_effect_does_not_mutate_plans():
    base, cell = spec("DROID", "pick_spoon", "Default"), spec("DROID", "pick_spoon", "V-SC")
    before = copy.deepcopy((base, cell))
    twin_checks.plan_effect("V-SC", base, cell)
    assert (base, cell) == before


def test_rendered_depth_tightens_the_visibility_rule():
    view = camera()
    boxes = dict(spoon=box([1., 0., 1.]))
    clear = twin_checks.task_visibility(boxes, dict(head=view), dict(head=np.full((240, 320), 4.0)))
    assert clear["rule"] == "frustum+depth" and clear["main_visible"] and clear["rows"][0]["unoccluded_fraction"] == 1.0
    blocked = twin_checks.task_visibility(boxes, dict(head=view), dict(head=np.full((240, 320), 0.2)))
    assert blocked["rows"][0]["centre_in_view"] and not blocked["main_visible"]
    assert twin_checks.task_visibility(boxes, dict(head=view))["rule"] == "frustum"


def test_a_fixed_body_integrated_as_free_is_reported():
    env = "/World/envs/env_0/"
    bodies = [dict(body=env + "Robot/link1", peak_level_mps=0.4), dict(body=env + "banana", peak_level_mps=0.63),
              dict(body=env + "box/Geometry/part", peak_level_mps=0.61), dict(body=env + "table", peak_level_mps=0.0),
              dict(body=env + "Desk/Geometry/part", peak_level_mps=0.0204)]
    found = twin_checks.fixed_body_motion(bodies, {env + "banana": "banana", env + "box": "box"})
    assert [row["body"] for row in found] == [env + "Desk/Geometry/part"]


def test_what_the_robot_hides_counts_as_shown_and_scenery_does_not():
    view = camera()
    boxes = dict(spoon=box([1., 0., 1.]))
    depth = dict(head=np.full((240, 320), 0.2))
    surface = twin_checks.task_visibility(boxes, dict(head=view), depth)["rows"][0]
    assert not surface["shown"] and not surface["behind_robot"]
    # the rendered surface 0.2 m in front of the camera lies in a robot body's box
    position = np.asarray(view["position"], float)
    target = np.array([1., 0., 1.])
    hit = position + (target - position) / np.linalg.norm(target - position) * 0.2
    arm = [((hit - 0.15).tolist(), (hit + 0.15).tolist())]
    hidden = twin_checks.task_visibility(boxes, dict(head=view), depth, arm)
    assert hidden["main_visible"] and hidden["behind_robot"]["main"] == ["head"]
    assert not hidden["rows"][0]["centre_unoccluded"]


def test_a_slender_rescaled_object_lying_on_its_side_is_tipped_not_displaced():
    row = dict(role="main", planned_lower=[0.637, 0.039, 0.754], planned_upper=[0.707, 0.069, 0.929],
               reset_lower=[0.534, -0.052, 0.75], reset_upper=[0.686, 0.087, 0.825],
               reset_centre_error=[-0.062, -0.057, -0.054])
    assert twin_checks.slender([0.069, 0.030, 0.175]) and not twin_checks.slender([0.0603, 0.0603, 0.17])
    assert twin_checks.tipped(row) and not twin_checks.displaced(row)
    stocky = dict(row, planned_upper=[0.707, 0.109, 0.929])
    assert not twin_checks.tipped(stocky) and twin_checks.displaced(stocky)
    # turned 45 degrees about the vertical its planned AABB is square; the collider extent is not
    turned = dict(stocky, collider_extent=[0.0686, 0.0304, 0.175])
    assert twin_checks.tipped(turned) and not twin_checks.displaced(turned)
    far = dict(row, reset_centre_error=[-0.30, -0.057, -0.054])
    assert not twin_checks.tipped(far) and twin_checks.displaced(far)



def test_unenforced_velocity_limit_only_matters_where_the_asset_authors_one():
    from tooling.physics.twin_checks import velocity_limit_limitations

    assert velocity_limit_limitations(['rocker_joint'], {'world_joint': None, 'rocker_joint': None}) == []
    capped = velocity_limit_limitations(['drawer_joint_00'], {'drawer_joint_00': 0.1, 'drawer_joint_01': 0.1})
    assert len(capped) == 1 and 'drawer_joint_00' in capped[0] and 'partial' in capped[0]
    unread = velocity_limit_limitations(['rocker_joint'], {})
    assert len(unread) == 1 and 'could not be read' in unread[0]


def test_drawer_sb_noun_owns_the_scored_joint_and_a_draw_of_default_drawer_is_declared():
    """Drawer SB-NOUN keeps the cabinet and re-points the joint (1.x's coin over middle / top): a middle draw is
    applied; a top draw is Default's plan, declared not_applicable before any GPU time (the r41 seed-1234 cells)."""
    from tooling.physics.twin_matrix import declare_no_effect

    for task in ("open_drawer", "close_drawer"):
        base = spec("DROID", task, "Default", 2026)
        middle = spec("DROID", task, "SB-NOUN", 2026)
        assert middle["objects"] != base["objects"] and middle["instruction"] != base["instruction"]
        effect = twin_checks.plan_effect("SB-NOUN", base, middle)
        assert effect["applied"] and effect["changed"] == ["instruction", "main_joint"], effect
        assert declare_no_effect(plan_cell("DROID", task, "SB-NOUN", 2026),
                                 plan_cell("DROID", task, "Default", 2026))["status"] == "ready"
        top = plan_cell("DROID", task, "SB-NOUN", 1234)
        assert top["plan"]["env_specs"][0]["notes"] == ["SB-NOUN: drawer -> top (drawer_joint_00)"]
        declared = declare_no_effect(top, plan_cell("DROID", task, "Default", 1234))
        assert declared["status"] == "not_applicable" and "plan" not in declared
        assert "reproduces Default" in declared["reason"] and "drawer -> top" in declared["reason"]


def test_close_drawer_view_is_its_default_pair_and_declared_at_every_seed():
    "close_drawer's cameras are the pinned drawer V-VIEW pair (1.x): V-VIEW there never changes the plan."
    from tooling.physics.twin_matrix import declare_no_effect

    for seed in (0, 1234, 2026):
        declared = declare_no_effect(plan_cell("DROID", "close_drawer", "V-VIEW", seed),
                                     plan_cell("DROID", "close_drawer", "Default", seed))
        assert declared["status"] == "not_applicable", declared
    view = plan_cell("DROID", "open_drawer", "V-VIEW", 1234)
    assert declare_no_effect(view, plan_cell("DROID", "open_drawer", "Default", 1234)) is view
