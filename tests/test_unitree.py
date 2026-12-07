"""Official G1 controller, policy layout and recorded provenance without a simulator."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from realm.inference.policy import PolicyOptions, make_policy
from realm.environments.shared_planner import KINDS, build_plan
from realm.environments.shared_scoring import (
    LinkContactInputs,
    ObjectFacts,
    RobotFacts,
    SharedSnapshot,
    WaveFacts,
)
from realm.environments.ladder import STAGE_CHECKS
from realm.robots.joints import JointLayout
from realm.robots.unitree_g1 import ASSETS, ROBOTS, config, measured
from tooling.assets.fetch_unitree_g1 import extract_entry


@pytest.mark.parametrize("key", ROBOTS)
def test_official_joint_mapping_and_gripper_limits(key):
    robot = ROBOTS[key]()
    names = measured()["joints"][::-1]
    layout = JointLayout(robot, names)
    commands = np.tile(robot.start_canonical(), (3, 1))
    commands[:, [7, 15]] = np.asarray([0, 0.5, 1])[:, None]
    targets = layout.targets(commands)
    positions = np.zeros((3, len(names)))
    positions[:, layout.target_ids] = targets
    np.testing.assert_allclose(layout.state(positions), commands, atol=1e-6)
    for side, column in zip(robot.sides, (7, 15)):
        for name in robot.finger_joints[side]:
            # command 0 = closed = the upper limit, 1 = open = the lower limit (official Dex1 frames)
            np.testing.assert_allclose(
                positions[:, names.index(name)],
                np.linspace(*measured()["finger_limits"][name][::-1], 3),
            )
    assert robot.floor_z == 0
    assert robot.action_dim == 16
    assert set(robot.camera_specs()) == {"head_left", "left_wrist", "right_wrist"}
    with pytest.raises(ValueError, match="one front camera"):
        robot.camera_specs(head_stereo=True)


def test_parameters_are_pinned_to_unitree_not_claimed_as_identified():
    cfg = config()
    assert cfg["arm_kp"] == [25, 25, 25, 50, 40, 40, 40]
    assert cfg["arm_kd"] == [2] * 7
    assert (cfg["hand_kp"], cfg["hand_kd"], cfg["hand_friction_coefficient"]) == (
        800,
        3,
        200,
    )
    standard, native = ROBOTS["G1_unitree"](), ROBOTS["G1_unitree_native"]()
    assert (standard.control_hz, standard.physics_hz) == (30, 120)
    assert (native.control_hz, native.physics_hz) == (100, 200)
    assert standard.provenance["controller"].endswith("not identified")


@pytest.mark.parametrize("key", ROBOTS)
@pytest.mark.parametrize("kind", KINDS)
def test_official_plans_are_reproducible_and_record_the_controller(key, kind):
    robot = ROBOTS[key]()
    from realm.environments.perturbations.structural import STRUCTURAL

    if kind in STRUCTURAL:
        with pytest.raises(ValueError, match="one environment"):
            build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(11), [0, 1], kind)
        try:
            one = build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(11), [0], kind)
        except NotImplementedError:
            return
        assert one == build_plan("DROID10/put_banana_into_box", robot, np.random.default_rng(11), [0], kind)
        return
    whole = build_plan(
        "DROID10/put_banana_into_box", robot, np.random.default_rng(11), [0, 1], kind
    )
    rng = np.random.default_rng(11)
    pieces = [
        build_plan("DROID10/put_banana_into_box", robot, rng, [i], kind)["episodes"][0]
        for i in range(2)
    ]
    assert whole["episodes"] == pieces
    assert whole["robot_provenance"] == robot.provenance
    assert json.loads(json.dumps(whole)) == whole
    assert len(robot.planning_hand_positions()) == 6


def test_multisegment_fingers_need_contact_on_both_opposing_fingers():
    "The Unitree hand's grasp input (LinkContactInputs): every finger needs one of its links in contact."
    robot = ROBOTS["G1_unitree"]()
    wave = WaveFacts(RobotFacts.of(robot), ObjectFacts(1, contact_cols={"object": [0]}), main="object")
    contact = {
        link: np.zeros((1, 1), dtype=bool)
        for links in robot.hand_links.values()
        for link in links
    }

    closed = {side: np.asarray(q, float)[None] for side, q in robot.finger_closed_positions.items()}

    def inputs():  # a new sensor frame, both hands closed (the closure term holds; this pins the contact term)
        return LinkContactInputs(SharedSnapshot(contact={k: v.copy() for k, v in contact.items()}, finger_q=closed),
                                 wave)

    contact["left_hand_Link1_1"][:] = True
    contact["left_hand_Link1_2"][:] = True
    assert not inputs().grasped("object")[0]
    contact["left_hand_Link2_3"][:] = True
    assert inputs().grasped("object")[0]
    assert not STAGE_CHECKS["GRASP_BOTH"](inputs(), None, None, None)[0]
    contact["right_hand_Link1_3"][:] = True
    contact["right_hand_Link2_1"][:] = True
    assert STAGE_CHECKS["GRASP_BOTH"](inputs(), None, None, None)[0]


def test_profile_rejects_incompatible_calibrated_policy_clients():
    for model in ("lbm", "unifolm"):
        with pytest.raises(ValueError, match="calibrated Dex1-1"):
            make_policy(model, ROBOTS["G1_unitree"](), PolicyOptions(host="localhost", port=0, horizon=8))


def test_partial_archive_extraction_verifies_name_and_payload():
    content = b"unitree asset payload"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as stream:
        stream.writestr("assets/robot.usd", content)
    with zipfile.ZipFile(archive) as stream:
        info = stream.getinfo("assets/robot.usd")
    manifest = dict(
        member=info.filename,
        compressed_size=info.compress_size,
        sha256=hashlib.sha256(content).hexdigest(),
    )
    assert extract_entry(archive.getvalue(), manifest) == content
    with pytest.raises(ValueError, match="member changed"):
        extract_entry(archive.getvalue(), dict(manifest, member="other.usd"))
    with pytest.raises(ValueError, match="checksum"):
        extract_entry(archive.getvalue(), dict(manifest, sha256="invalid"))


def test_vendored_asset_matches_the_pinned_public_archive():
    source = json.loads((ASSETS / "SOURCE.json").read_text())
    assert (
        hashlib.sha256((ASSETS / config()["asset"]).read_bytes()).hexdigest()
        == source["sha256"]
    )
    assert source["sha256"] == measured()["asset_sha256"]
