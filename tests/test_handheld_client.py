"""The handheld pairs' policy client (realm/inference/handheld_client.py): the wire format against a fake openpi
websocket, the dataset-convention round trip (a policy answering what it observes holds the hands), both quaternion
orders and the mirrored left hand, the registry, and one query through the shared env on the simulator stand-ins
(the dummy driver path). Host only."""
from __future__ import annotations

import dataclasses
import sys
from types import ModuleType

import numpy as np
import pytest

from realm.config.knobs import BimanualKnobs
from realm.inference.policy import PolicyOptions, make_policy
from realm.robots import manipulators
from realm.robots.handheld.frames import DatasetFrames, joints_tcp, pose_from_wire, tcp_joints
from realm.robots.handheld.spec import Mirror
from realm.robots.handheld.robot import HandheldRobot

KEY = "UMI_example_FAKE"


class _Server:
    "A fake openpi websocket: answers ``reply(request)`` and keeps every request."

    reply = None
    requests = []
    metadata = {}

    def __init__(self, host, port):
        self.address = (host, port)

    def get_server_metadata(self):
        return dict(type(self).metadata)

    def infer(self, request):
        type(self).requests.append(request)
        if "batch" in request:
            return dict(batch=[dict(actions=type(self).reply(r)) for r in request["batch"]])
        return dict(actions=type(self).reply(request))

    def close(self):
        pass


@pytest.fixture
def websocket(monkeypatch):
    package = ModuleType("openpi_client")
    transport = ModuleType("openpi_client.websocket_client_policy")
    transport.WebsocketClientPolicy = _Server
    package.websocket_client_policy = transport
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", transport)
    monkeypatch.setattr(_Server, "requests", [])
    monkeypatch.setattr(_Server, "metadata", {})
    return _Server


def _hold(request, rows=6):
    "A policy that answers its observation: every row the observed poses and openings."
    return np.tile(request["observation/state"].astype(float), (rows, 1))


def _robot(**dataset):
    robot = HandheldRobot(knobs=BimanualKnobs())
    if dataset:
        robot.__dict__["spec"] = dataclasses.replace(robot.spec, dataset=dataclasses.replace(robot.spec.dataset,
                                                                                             **dataset))
    return robot


def _observation(robot, num_envs=2):
    rng = np.random.default_rng(0)
    state = np.tile(robot.start_canonical(), (num_envs, 1))
    state[:, 0] += np.linspace(0.0, 0.05, num_envs)
    images = {f"{s}_wrist": rng.integers(0, 255, (num_envs, 480, 640, 3), dtype=np.uint8) for s in robot.sides}
    images["head_left"] = rng.integers(0, 255, (num_envs, 240, 320, 3), dtype=np.uint8)
    return dict(state=state, images=images, prompt=["pick the spoon"] * num_envs)


def test_the_request_carries_raw_wrist_images_and_dataset_convention_poses(websocket):
    robot = _robot()
    websocket.reply = _hold
    websocket.metadata = {"head_image": True}   # this policy asks for the head view
    client = make_policy("openpi_handheld", robot, PolicyOptions(host="policy", port=8123, horizon=4, num_envs=2))
    obs = _observation(robot)
    client.act(obs)
    request = websocket.requests[0]
    assert request["prompt"] == "pick the spoon" and request["observation/quat_order"] == "xyzw"
    assert request["observation/dataset"] == robot.spec.dataset.name
    for side in robot.sides:
        image = request[f"observation/{side}/wrist_image"]
        assert image.dtype == np.uint8 and image.shape == (480, 640, 3)
        np.testing.assert_array_equal(image, obs["images"][f"{side}_wrist"][0])      # raw: no resize, no JPEG
        assert request[f"observation/{side}/tcp_pose"].shape == (7,)
        assert request[f"observation/{side}/tcp_pose"].dtype == np.float32
        assert request[f"observation/{side}/opening"].shape == (1,)
    np.testing.assert_array_equal(request["observation/head_image"], obs["images"]["head_left"][0])
    websocket.metadata = {}
    quiet = make_policy("openpi_handheld", robot, PolicyOptions(horizon=4, num_envs=2))
    quiet.act(obs)
    assert "observation/head_image" not in websocket.requests[-1]     # not asked: wrist views only
    quiet.close()
    assert request["observation/state"].shape == (16,)
    # the sim-world pose: the REALM TCP of the state, moved by the torso (root at the env origin), scalar last
    sim = pose_from_wire(request["observation/right/tcp_pose_sim"], "xyzw")
    expected = robot.torso_in_base() @ joints_tcp(obs["state"][0, 7:13])
    np.testing.assert_allclose(sim, expected, atol=1e-6)
    assert request["observation/right/opening"][0] == pytest.approx(robot.spec.embodiment.start_opening_m, abs=1e-6)
    client.close()


@pytest.mark.parametrize("order", ["xyzw", "wxyz"])
def test_a_policy_that_answers_its_observation_holds_the_hands(websocket, order):
    robot = _robot(quat_order=order)
    websocket.reply = _hold
    client = make_policy("openpi_handheld", robot, PolicyOptions(horizon=4, num_envs=2))
    obs = _observation(robot)
    actions = client.act(obs)
    np.testing.assert_allclose(actions, obs["state"], atol=1e-6)    # chain values continuous with the state
    assert client.steps_to_query() == 4
    request = websocket.requests[0]
    quat = request["observation/left/tcp_pose"][3:]
    assert (quat[0] if order == "wxyz" else quat[3]) >= 0           # the order the dataset writes, scalar >= 0
    client.close()


def test_the_mirrored_left_hand_is_reflected_on_the_wire_and_back(websocket):
    robot = _robot(mirror={"left": Mirror("y", "y"), "right": None})
    websocket.reply = _hold
    client = make_policy("openpi_handheld", robot, PolicyOptions(horizon=2, num_envs=1))
    obs = _observation(robot, 1)
    left, right = (DatasetFrames(robot.spec.dataset, side) for side in ("left", "right"))
    # the right hand where the dataset would write the mirrored left hand: the same wire pose for both
    mirrored = right.to_realm(left.from_realm(joints_tcp(obs["state"][0, 0:6])))
    obs["state"][0, 7:13] = tcp_joints(mirrored, obs["state"][0, 7:13])
    np.testing.assert_allclose(client.act(obs), obs["state"], atol=1e-6)
    request = websocket.requests[0]
    np.testing.assert_allclose(request["observation/left/tcp_pose"], request["observation/right/tcp_pose"], atol=1e-6)
    sim_left, sim_right = (request[f"observation/{s}/tcp_pose_sim"] for s in ("left", "right"))
    assert sim_left[1] == pytest.approx(-sim_right[1], abs=1e-6) and sim_left[1] > 0   # the hands on opposite sides
    client.close()


def test_absolute_targets_and_openings_become_canonical_rows(websocket):
    robot = _robot()

    def reply(request):
        rows = np.tile(request["observation/state"].astype(float), (5, 1))
        rows[:, 0] += 0.01 * np.arange(5)          # the left hand stepping forward, in the dataset frame
        rows[:, 7] = 0.02                          # the left jaw closing to 2 cm
        return rows

    websocket.reply = reply
    client = make_policy("openpi_handheld", robot, PolicyOptions(horizon=3, num_envs=1))
    obs = _observation(robot, 1)
    actions = np.stack([client.act(obs)[0] for _ in range(3)])
    np.testing.assert_allclose(actions[:, 0] - obs["state"][0, 0], [0.0, 0.01, 0.02], atol=1e-6)   # float32 wire
    np.testing.assert_allclose(actions[:, 6], robot.jaw.fraction(0.02))
    np.testing.assert_allclose(actions[:, 7:], np.tile(obs["state"][0, 7:], (3, 1)), atol=1e-6)
    assert len(websocket.requests) == 1                             # one query per chunk of horizon rows
    client.close()


def test_a_malformed_reply_is_refused(websocket):
    robot = _robot()
    websocket.reply = lambda request: np.zeros((4, 9))
    client = make_policy("openpi_handheld", robot, PolicyOptions(horizon=4, num_envs=1))
    with pytest.raises(ValueError, match="expected"):
        client.act(_observation(robot, 1))
    websocket.reply = lambda request: np.full((4, 16), np.nan)
    with pytest.raises(ValueError, match="invalid action chunk"):
        client.act(_observation(robot, 1))


def test_a_batched_server_gets_one_request_per_env(websocket):
    robot = _robot()
    websocket.reply = _hold
    client = make_policy("openpi_handheld", robot, PolicyOptions(horizon=2, num_envs=3, batched=True))
    obs = _observation(robot, 3)
    np.testing.assert_allclose(client.act(obs), obs["state"], atol=1e-6)
    assert len(websocket.requests) == 1 and len(websocket.requests[0]["batch"]) == 3
    client.close()


def test_the_registry_pairs_the_client_with_handheld_robots_only(websocket):
    from realm.inference.chunks import HoldPolicy

    robot = _robot()
    assert isinstance(make_policy("debug", robot, PolicyOptions(num_envs=2)), HoldPolicy)
    with pytest.raises(ValueError, match="handheld gripper pair"):
        make_policy("openpi_handheld", manipulators.ROBOTS["G1D"](knobs=BimanualKnobs()), PolicyOptions())
    with pytest.raises(ValueError):
        make_policy("openpi_yam", robot, PolicyOptions())


def test_one_query_through_the_shared_env_on_the_stand_ins(monkeypatch, websocket):
    "The dummy driver path: the env's observation -> the client -> the env's step, with the fake simulator."
    from tests.fakes import task_env as harness

    monkeypatch.setitem(manipulators.ROBOTS, KEY, lambda knobs=None: HandheldRobot(knobs=knobs))
    module, journal = harness.load(monkeypatch)
    env, _ = harness.open_env(monkeypatch, module, journal, "REALM_DROID10_TWIN/pick_spoon/default.yaml", robot=KEY)
    obs = env.reset()
    websocket.reply = _hold
    client = make_policy("openpi_handheld", env.robot, PolicyOptions(horizon=4, num_envs=1))
    actions = client.act(obs)
    assert actions.shape == (1, env.robot.action_dim) and np.isfinite(actions).all()
    request = websocket.requests[0]
    assert request["observation/left/wrist_image"].shape == (480, 640, 3)
    np.testing.assert_allclose(actions, obs["state"], atol=1e-5)
    env.step(actions, render=True, passes=1)
    client.close()


def test_every_registered_device_acts_through_its_own_wire(websocket):
    "Each device spec in the tree (XTac's 29-D 6D head view, Daimon's quaternions): a held query holds the hands."
    from realm.robots.handheld.robot import ROBOTS as HANDHELD

    websocket.reply = _hold
    for name, factory in HANDHELD.items():
        robot = factory(knobs=BimanualKnobs())
        client = make_policy("openpi_handheld", robot, PolicyOptions(horizon=2, num_envs=1))
        obs = _observation(robot, 1)
        actions = client.act(obs)
        assert actions.shape == (1, robot.action_dim) and np.isfinite(actions).all(), name
        np.testing.assert_allclose(actions[0, :6], obs["state"][0, :6], atol=1e-5, err_msg=name)
        assert websocket.requests[-1]["observation/state"].shape == (client.wire.width,), name
        client.close()
