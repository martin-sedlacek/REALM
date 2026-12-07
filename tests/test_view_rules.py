"""Plan-time view rules: one predicate for DROID's cameras."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.environments import view_rules, view_setup
from realm.environments.capabilities import UnsupportedCell
from realm.environments.perturbations import v_view
from realm.environments.planner import build_plan as droid_plan

TWINS = Path("realm/config/tasks/REALM_DROID10_TWIN")


def camera(position=(0.0, 0.0, 1.0), size=(320, 240), focal=150.0, **extra):
    """Looks along +x with z up (OpenGL axes: x right = -y world, y up = z world, -z forward)."""
    rotation = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return dict(position=np.asarray(position, float), orientation=Rotation.from_matrix(rotation).as_quat(),
                intrinsics=[[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]],
                crop=(0, 0, size[1], size[0]), near=0.01, **extra)


def task(centre=(1.0, 0.0, 1.0), half=0.03, role="main"):
    centre = np.asarray(centre, float)
    return dict(cube=dict(role=role, lower=centre - half, upper=centre + half))


def test_segments_enter_boxes_and_measured_cells():
    box = view_rules.aligned_box("wall", [1.0, -1.0, 0.0], [2.0, 1.0, 2.0])
    entry = view_rules.ray_entry(box, [0.0, 0.0, 1.0], np.array([[3.0, 0.0, 1.0], [0.0, 3.0, 1.0], [0.5, 0.0, 1.0]]))
    np.testing.assert_allclose(entry[[0, 2]], [1 / 3, 2.0])
    assert np.isinf(entry[1])
    assert view_rules.ray_entry(box, [1.5, 0.0, 1.0], np.array([[3.0, 0.0, 1.0]]))[0] == 0.0
    assert view_rules.box_distance(box, [0.0, 0.0, 1.0]) == pytest.approx(1.0)
    # The same bound with one occupied 2 cm cube: a frame, not a block.
    hollow = dict(box, cells=np.array([[1.5, 0.0, 1.0]]), cell_m=0.02)
    through, beside = view_rules.ray_entry(hollow, [0.0, 0.0, 1.0], np.array([[3.0, 0.0, 1.0], [3.0, 0.6, 1.0]]))
    assert through == pytest.approx(1.49 / 3) and np.isinf(beside)
    assert view_rules.box_distance(hollow, [1.5, 0.0, 1.5]) == pytest.approx(0.49)
    assert view_rules.box_distance(hollow, [1.5, 0.005, 1.0]) == 0.0


def test_view_problems_name_what_is_wrong():
    view = camera()
    clear = view_rules.view_report(view, task())
    assert view_rules.view_problems(clear) == [] and clear["objects"]["cube"]["visible_fraction"] == 1.0
    behind = view_rules.view_report(view, task((-1.0, 0.0, 1.0)))
    assert "outside the frame" in view_rules.view_problems(behind)[0]
    wall = [view_rules.aligned_box("wall", [0.5, -1.0, 0.0], [0.6, 1.0, 2.0])]
    assert "hidden" in view_rules.view_problems(view_rules.view_report(view, task(), scene=wall))[0]
    # A box that contains the object (its container, its support) cannot hide it.
    pan = [view_rules.aligned_box("pan", [0.9, -0.1, 0.9], [1.1, 0.1, 1.1])]
    assert view_rules.view_problems(view_rules.view_report(view, task(), scene=pan)) == []
    arm = [dict(view_rules.aligned_box("forearm", [0.02, -0.5, 0.5], [0.12, 0.5, 1.5]))]
    problems = view_rules.view_problems(view_rules.view_report(view, task(), robot=arm))
    assert any("m from forearm" in p for p in problems) and any("the robot fills" in p for p in problems)
    # A mounted camera is not hidden by the assembly that carries it.
    mounted = dict(view, attached=frozenset({"forearm"}))
    assert view_rules.view_problems(view_rules.view_report(mounted, task(), robot=arm)) == []
    # Only the main object is required; a hidden target is reported, not a problem.
    target = view_rules.view_report(view, task(role="target"), scene=wall)
    assert view_rules.view_problems(target) == [] and not view_rules.visible_in_any({"head": target})


def test_rendered_depth_decides_occlusion():
    view, box = camera(), task()["cube"]
    far = np.full((240, 320), 5.0)
    seen = view_rules.depth_visibility(box["lower"], box["upper"], view, far)
    assert seen == dict(centre_unoccluded=True, unoccluded_fraction=1.0, centre_behind_own=False, own_fraction=0.0)
    own = view_rules.depth_visibility(box["lower"], box["upper"], view, np.full((240, 320), 0.97))
    assert own["centre_unoccluded"]                         # the object's own front face
    near = np.full((240, 320), 0.04)
    hidden = view_rules.depth_visibility(box["lower"], box["upper"], view, near)
    assert hidden == dict(centre_unoccluded=False, unoccluded_fraction=0.0, centre_behind_own=False, own_fraction=0.0)
    assert view_rules.near_field_fraction(view, near) == 1.0 and view_rules.near_field_fraction(view, far) == 0.0
    assert view_rules.near_field_fraction(view, np.full((240, 320), np.inf)) == 0.0


@pytest.mark.parametrize("task_name", ["rotate_marker", "pick_spoon", "push_switch", "put_green_block_into_bowl"])
@pytest.mark.parametrize("seed", [0, 1234])
def test_droid_views_use_the_same_rule_and_keep_admissible_draws(task_name, seed, monkeypatch):
    cfg = str(TWINS / task_name / "default.yaml")
    spec = droid_plan(cfg, "V-VIEW", 1, np.random.default_rng(seed)).env_specs[0]
    external = next(c for c in spec.cameras if c.name == "external_0")
    assert v_view.admissible(spec, [(external.position, external.orientation)], view_setup.droid_rig(spec, False)) == []
    monkeypatch.setattr(v_view, "admissible", lambda *args, **kwargs: [])
    unfiltered = droid_plan(cfg, "V-VIEW", 1, np.random.default_rng(seed)).env_specs[0]
    if not any("redrawn" in note for note in spec.notes):
        assert asdict(spec) == asdict(unfiltered)                # an admissible first draw is the old plan
    else:
        assert asdict(spec)["cameras"] != asdict(unfiltered)["cameras"]


def test_repeated_misses_refuse_the_cell_after_a_bounded_number_of_draws(monkeypatch):
    draws = []

    class Counting:
        def __init__(self, rng):
            self.rng = rng

        def integers(self, *args, **kwargs):
            draws.append(args)
            return self.rng.integers(*args, **kwargs)

    monkeypatch.setattr(v_view, "admissible", lambda *args, **kwargs: ["nothing to see"])
    source = droid_plan(str(TWINS / "rotate_mug/default.yaml"), "Default", 1, np.random.default_rng(0))
    spec = source.env_specs[0]
    from realm.environments.planner import load_camera_extrinsics
    from realm.environments.perturbations._context import PlanContext

    ctx = PlanContext(catalog=None, task_cfg={}, stage_cfg={}, camera_extrinsics=load_camera_extrinsics())
    with pytest.raises(UnsupportedCell, match="nothing to see"):
        v_view.v_view(spec, Counting(np.random.default_rng(0)), ctx)
    assert len(draws) == v_view.V_VIEW_TRIES
