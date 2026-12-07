"""The handheld device spec loader (realm/robots/handheld/spec.py): the fake example loads, every device spec in the
tree loads, and each rule refuses a bad value with the key it names. Host only."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from realm.config.io import load_yaml
from realm.robots.handheld import spec as S

EXAMPLE = S.spec_path(S.EXAMPLE_DEVICE)


def _raw():
    return load_yaml(EXAMPLE.read_text())


def _parse(data, device=S.EXAMPLE_DEVICE):
    return S.parse_spec(data, source_path=str(Path("/specs") / device / S.SPEC_FILE))


def test_the_fake_example_loads_and_says_it_is_fake():
    spec = S.example_spec()
    assert spec.example and spec.device == S.EXAMPLE_DEVICE and "FAKE" in spec.profile
    assert "FAKE" in EXAMPLE.read_text().splitlines()[0]
    assert spec.jaw.min_opening_m == 0.0 and spec.jaw.stroke_m == pytest.approx(0.09)
    assert spec.total_mass_kg == pytest.approx(0.7)
    assert set(spec.links) == {"base_link", "left_finger", "right_finger"}
    assert spec.jaw.pad_links == ("left_finger", "right_finger")
    # one camera for both hands, the right unit's own principal point merged over it
    left, right = spec.wrist_camera["left"], spec.wrist_camera["right"]
    assert (left.lens.cx, left.lens.cy) == (320.0, 240.0) and (right.lens.cx, right.lens.cy) == (321.5, 238.5)
    assert right.lens.k == left.lens.k and right.size == (640, 480)
    assert left.stream == dict(rate_hz=30.0, latency=0.05)
    assert spec.dataset.mirror["left"] == S.Mirror("y", "y") and spec.dataset.mirror["right"] is None
    assert spec.embodiment.head_camera is not None


def test_the_example_is_never_listed_as_a_device():
    assert S.EXAMPLE_DEVICE not in S.list_devices()
    assert S.EXAMPLE_DEVICE in S.list_devices(include_example=True)


def test_every_device_spec_in_the_tree_loads():
    "Each device lane's spec (none until they land: the loop is then empty, not skipped)."
    for device in S.list_devices():
        spec = S.load_spec(device)
        assert not spec.example and spec.device == device and spec.provenance, device


def test_the_mesh_root_expands_its_variable(monkeypatch):
    data = _raw()
    data["mesh_root"] = "${REALM_HANDHELD_MESH_ROOT}/_example"
    spec = _parse(data)
    monkeypatch.setenv(S.MESH_ROOT_VARIABLE, "/meshes")
    assert spec.mesh_path("finger.obj") == "/meshes/_example/finger.obj"
    assert spec.mesh_path("/abs/finger.obj") == "/abs/finger.obj"
    with pytest.raises(S.SpecError, match="mesh_root is null"):
        S.example_spec().mesh_path("finger.obj")


def _edit(path, value):
    data = _raw()
    node = data
    for key in path[:-1]:
        node = node[key]
    if value is _DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return data


_DELETE = object()
REFUSALS = [
    (("schema",), "realm.handheld/0", "schema"),
    (("colour",), "red", "unknown keys"),
    (("tcp", "quat_xyzw"), [0, 0, 0, 2], "unit xyzw quaternion"),
    (("links", "base_link", "mass_kg"), 0.0, "mass_kg: must be positive"),
    (("links", "base_link", "inertia"), [1e-3, 1e-3, 3e-3, 0, 0, 0], "triangle inequality"),
    (("links", "base_link", "inertia"), [1e-3, -1e-3, 1e-3, 0, 0, 0], "positive definite"),
    (("links", "base_link", "collision"), [], "at least one shape"),
    (("links", "left_finger", "collision", 0, "kind"), "cone", "kind"),
    (("jaw", "map"), [[0.0, 0.0, 0.0]], "at least two rows"),
    (("jaw", "map"), [[0.09, 0.045, 0.045], [0.0, 0.0, 0.0]], "increase strictly"),
    (("jaw", "map"), [[0.0, 0.0, 0.0], [0.04, 0.03, 0.02], [0.09, 0.02, 0.045]], "monotonically"),
    (("jaw", "map"), [[0.0, 0.0, 0.0], [0.12, 0.06, 0.06]], "leave its joint limit"),
    (("jaw", "joints", "left", "axis"), [0.0, -1.0, 0.0], "left finger opens towards TCP \\+y"),
    (("jaw", "joints", "left", "axis"), [0.0, 0.5, 0.0], "unit vector"),
    (("jaw", "coupling"), "rigid", "coupling"),
    (("jaw", "force_limit_n"), -1.0, "force_limit_n: must be positive"),
    (("wrist_camera", "lens", "k"), [0.1, 0.0], "four coefficients"),
    (("wrist_camera", "lens", "cx"), 700.0, "cx: must lie in"),
    (("wrist_camera", "lens", "model"), "mei", "model"),
    (("controller", "position", "damping_ratio"), 0.7, "damping_ratio: must lie in"),
    (("dataset", "world_rotation"), [[1, 0, 0], [0, -1, 0], [0, 0, 1]], "reflection"),
    (("dataset", "tcp_rotation"), [[1, 0, 0], [0, 1, 0], [0, 1, 0]], "not orthonormal"),
    (("dataset", "mirror"), {"left": {"world": "w", "tcp": "y"}}, "name an axis"),
    (("dataset", "quat_order"), "zyxw", "quat_order"),
    (("embodiment", "start", "left", "position"), [2.0, 0.0, 0.0], "outside the workspace"),
    (("embodiment", "start_opening_m"), 0.2, "start_opening_m"),
    (("embodiment", "start"), {"left": {"position": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1]}}, "missing"),
    (("example",), _DELETE, "fake test device"),
]


@pytest.mark.parametrize("path, value, message", REFUSALS, ids=[".".join(map(str, r[0])) for r in REFUSALS])
def test_each_rule_refuses_with_the_key_it_checks(path, value, message):
    with pytest.raises(S.SpecError, match=message):
        _parse(_edit(path, value))


def test_a_device_must_live_in_its_own_directory_and_only_the_example_is_fake():
    data = _raw()
    with pytest.raises(S.SpecError, match="its directory's name"):
        _parse(data, device="xtac_umi_g1")
    real = copy.deepcopy(data)
    real.update(device="xtac_umi_g1", example=False)
    assert not _parse(real, device="xtac_umi_g1").example
    real["example"] = True
    with pytest.raises(S.SpecError, match="fake test device"):
        _parse(real, device="xtac_umi_g1")


def test_a_per_side_override_may_only_name_camera_keys():
    data = _raw()
    data["wrist_camera"]["sides"]["right"]["size"] = [320, 240]
    with pytest.raises(S.SpecError, match="unknown keys"):
        _parse(data)


def test_pose_matrix_is_the_quaternion_rotation():
    pose = S.Pose((1.0, 2.0, 3.0), (0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)))
    np.testing.assert_allclose(pose.matrix()[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(pose.matrix()[:3, 3], [1, 2, 3])
