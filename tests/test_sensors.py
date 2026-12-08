"""The optional depth / mask sensors: label encoding, observation slicing and the flags' defaults."""

from __future__ import annotations

import numpy as np

from realm.environments.spec import CameraSpec, Observation
from realm.run.rollout import CameraSetup
from realm.sim.camera_rules import camera_prim_path, data_types, mask_labels, object_masks


def test_object_masks_index_the_label_table_and_zero_everything_else():
    labels = mask_labels(["banana", "box"])
    assert labels == ["background", "banana", "box", "robot"]
    ids = np.array([[[0, 1, 7], [9, 12, 3]]], dtype=np.int32)
    id_to_labels = {"0": {"class": "BACKGROUND"}, "1": {"class": "UNLABELLED"}, 7: {"class": "box"},
                    "9": {"class": "robot"}, "12": {"class": "banana"}, "3": {"class": "table"}}
    masks = object_masks(ids, id_to_labels, labels)
    assert masks.dtype == np.uint8
    np.testing.assert_array_equal(masks, [[[0, 0, 2], [3, 1, 0]]])
    assert object_masks(np.zeros((2, 2), np.int32), {}, labels).sum() == 0


def test_data_types_follow_the_flags():
    assert data_types() == ["rgb"]
    assert data_types(depth=True) == ["rgb", "distance_to_image_plane"]
    assert data_types(segmentation=True) == ["rgb", "semantic_segmentation"]
    setup = CameraSetup()
    assert (setup.depth, setup.segmentation) == (False, False)


def test_observation_member_slices_the_sensor_dicts():
    n, h, w = 2, 4, 3
    obs = Observation(
        base_im=np.zeros((n, h, w, 3), np.uint8), base_im_second=None, wrist_im=np.zeros((n, h, w, 3), np.uint8),
        joint_pos=np.zeros((n, 7)), gripper=np.zeros(n), ee_pos=np.zeros((n, 3)), ee_quat=np.zeros((n, 4)),
        images_fresh=True, depth={"external_0": np.full((n, h, w), 0.5, np.float32)},
        masks={"external_0": np.ones((n, h, w), np.uint8)}, mask_labels=["background", "cube", "robot"],
    )
    one = obs.member(1)
    assert one.depth["external_0"].shape == (h, w) and one.masks["external_0"].shape == (h, w)
    assert one.mask_labels == obs.mask_labels
    bare = Observation(obs.base_im, None, obs.wrist_im, obs.joint_pos, obs.gripper, obs.ee_pos, obs.ee_quat, False)
    assert bare.depth is None and bare.member(0).masks is None and bare.member(0).mask_labels is None



def test_object_masks_decode_colour_keyed_segmentation():
    "Kit RTX (Isaac Lab 3.0.0) returns RGBA words in an int32 image keyed by '(r, g, b, a)' strings."
    labels = mask_labels(["cube", "fork"])
    id_to_labels = {"(0, 0, 0, 0)": {"class": "BACKGROUND"}, "(0, 0, 0, 255)": {"class": "UNLABELLED"},
                    "(224, 52, 69, 255)": {"class": "cube"}, "(97, 5, 127, 255)": {"class": "fork"},
                    "(33, 243, 3, 255)": {"class": "robot"}}
    word = lambda r, g, b, a: np.array(r | g << 8 | b << 16 | a << 24, np.uint32).view(np.int32)
    ids = np.array([[word(224, 52, 69, 255), word(97, 5, 127, 255)],
                    [word(33, 243, 3, 255), word(0, 0, 0, 255)]], np.int32)
    assert ids.min() < 0   # the captured words are negative as int32
    masks = object_masks(ids, id_to_labels, labels)
    assert masks.tolist() == [[labels.index("cube"), labels.index("fork")], [labels.index("robot"), 0]]

def test_camera_prim_paths_keep_the_env_namespace_placeholder():
    spec = dict(width=8, height=8, focal_length=1, horizontal_aperture=1)
    external = CameraSpec(name="external_1", position=[0, 0, 1], orientation=[0, 0, 0, 1], **spec)
    assert camera_prim_path(external) == "{ENV_REGEX_NS}/ExternalCam1"
    wrist = CameraSpec(name="wrist", mount_link="base_link", **spec)
    assert camera_prim_path(wrist) == "{ENV_REGEX_NS}/Robot/base_link/WristCam"
