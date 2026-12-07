"""ScenePlan (de)serialisation and the ObjectSpec invariants the builder relies on. Host only."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tests.fakes.catalog import FakeCatalog  # noqa: E402
from realm.environments.planner import build_plan  # noqa: E402
from realm.environments.spec import CameraSpec, EnvSpec, LightSpec, ObjectSpec, RobotSpec, ScenePlan  # noqa: E402
from tests._paths import droid_task_cfg  # noqa: E402


def _plan(perturbation="Default", task="put_green_block_into_bowl", num_envs=2, seed=7, **kw):
    return build_plan(droid_task_cfg(task), perturbation, num_envs,
                      np.random.default_rng(seed), catalog=FakeCatalog(), seed=seed, **kw)


def test_plan_json_roundtrip_is_lossless():
    plan = _plan("V-SC", multi_view=True)
    text = plan.to_json()
    back = ScenePlan.from_json(text)
    assert back.to_dict() == plan.to_dict()
    assert back.to_json() == text
    assert back.num_envs == 2 and back.perturbation == "V-SC" and back.task == "put_green_block_into_bowl"
    assert [c.name for c in back[0].cameras] == ["external_0", "external_1", "wrist"]


def test_plan_dict_is_plain_json_types():
    import json
    plan = _plan("VB-POSE")
    json.loads(plan.to_json())        # would raise on numpy scalars / arrays
    assert all(isinstance(v, float) for v in plan[0].main_object().position)


def test_from_dict_does_not_alias_input():
    plan = _plan()
    data = plan.to_dict()
    snapshot = copy.deepcopy(data)
    back = ScenePlan.from_dict(data)
    back[0].objects[0].position[0] += 1.0
    assert data == snapshot


def test_object_spec_validation():
    with pytest.raises(ValueError):
        ObjectSpec(name="x", role="hero", kind="primitive", position=[0, 0, 0],
                   primitive={"shape": "cube"}, bounding_box=[0.1] * 3)
    with pytest.raises(ValueError):
        ObjectSpec(name="x", role="main", kind="simready", position=[0, 0, 0])          # no asset
    with pytest.raises(ValueError):
        ObjectSpec(name="x", role="main", kind="primitive", position=[0, 0, 0],
                   primitive={"shape": "cube"})                                            # no bbox
    with pytest.raises(ValueError):
        ObjectSpec(name="x", role="main", kind="usd", position=[0, 0], usd_path="a.usd")  # bad position


def test_scale_and_extent_properties():
    o = ObjectSpec(name="o", role="main", kind="simready", asset="a", position=[0, 0, 0],
                   native_extent=[0.2, 0.4, 0.1], bounding_box=[0.1, 0.1, 0.1])
    assert o.scale == pytest.approx([0.5, 0.25, 1.0])
    assert o.extent == [0.1, 0.1, 0.1]
    o.bounding_box = None
    assert o.scale == [1.0, 1.0, 1.0] and o.extent == [0.2, 0.4, 0.1]
    o.native_extent = None
    assert o.extent is None and o.scale == [1.0, 1.0, 1.0]


def _min_spec(objects):
    return EnvSpec(task="t", task_type="pick", instruction="pick up the x",
                   robot=RobotSpec(definition="droid", reset_joint_pos=[0] * 7),
                   objects=objects,
                   cameras=[CameraSpec(name="wrist", width=8, height=8, focal_length=1, horizontal_aperture=1,
                                       mount_link="panda_link8")],
                   lights=[LightSpec(name="d", kind="dome", intensity=1.0)],
                   spawn_bbox={"x_min": 0, "x_max": 1, "y_min": 0, "y_max": 1, "z": 0})


def test_env_spec_requires_exactly_one_main_and_unique_names():
    cube = dict(kind="primitive", position=[0, 0, 0], primitive={"shape": "cube"}, bounding_box=[0.1] * 3)
    with pytest.raises(ValueError):
        _min_spec([ObjectSpec(name="a", role="distractor", **cube)])
    with pytest.raises(ValueError):
        _min_spec([ObjectSpec(name="a", role="main", **cube), ObjectSpec(name="b", role="main", **cube)])
    with pytest.raises(ValueError):
        _min_spec([ObjectSpec(name="a", role="main", **cube), ObjectSpec(name="a", role="target", **cube)])
    spec = _min_spec([ObjectSpec(name="a", role="main", **cube), ObjectSpec(name="b", role="target", **cube),
                      ObjectSpec(name="c", role="distractor", **cube)])
    assert spec.main_object().name == "a" and spec.target_object().name == "b"
    assert [d.name for d in spec.distractors()] == ["c"]
    spec.replace_object("c", ObjectSpec(name="c", role="distractor", **cube))
    assert spec.object("c").role == "distractor"


def test_camera_spec_external_needs_pose():
    with pytest.raises(ValueError):
        CameraSpec(name="external_0", width=8, height=8, focal_length=1, horizontal_aperture=1)
    with pytest.raises(ValueError):
        CameraSpec(name="side", width=8, height=8, focal_length=1, horizontal_aperture=1, mount_link="l")
