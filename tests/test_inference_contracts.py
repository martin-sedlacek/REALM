"""Active policy wire contracts and connection ownership, without a server.

The shared engine's clients are reached through the policy registry by name (``realm.inference.policy.client``) and
its robots through the robot registry (tests/_registered.py): in a tree without them (the DROID release cut) their
cases skip and the registry's own contract (lazy, refusing an absent client) still runs.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realm.config.knobs import BimanualKnobs, ClientSettings
from realm.geometry import rot6
from realm.inference import policy as registry_of_policies
from realm.inference.policy import CLIENTS, POLICIES, PolicyOptions, client, client_module, make_policy
from tests._registered import needs_shared, profiles
from tests.test_inference_contracts_droid import connections  # noqa: F401  (the fixture)
from realm.policy_conventions import DEFAULT_UNNORM_KEY

ROOT = Path(__file__).resolve().parents[1]
#: The shared engine's robot profiles (empty in a tree without it).
ROBOTS = profiles()


def test_importing_the_registry_imports_no_client():
    "The policy registry names its clients; a client's module is imported when a model type that uses it is built."
    probe = ("import json, sys; import realm.inference.policy as p; "
             "print(json.dumps(sorted(m for m in sys.modules if m.startswith('realm.inference.'))))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, check=True, capture_output=True, text=True)
    loaded = set(json.loads(out.stdout.strip().splitlines()[-1]))
    assert "realm.inference.policy" in loaded
    assert not loaded & {f"realm.inference.{module}" for module, _ in CLIENTS.values()}


def test_a_client_is_imported_on_selection_and_an_absent_one_refuses(monkeypatch):
    for name, (module, cls) in CLIENTS.items():
        if registry_of_policies.carries(name):
            assert client(name).__name__ == cls and client_module(name).__name__ == f"realm.inference.{module}"
        else:
            with pytest.raises(ValueError, match=f"this tree carries no {name!r} policy client"):
                client(name)
    monkeypatch.setitem(CLIENTS, "absent", ("no_such_client", "NoSuchClient"))
    assert not registry_of_policies.carries("absent")
    with pytest.raises(ValueError, match="this tree carries no 'absent' policy client"):
        client("absent")
    with pytest.raises(ValueError, match="unknown policy client 'nonexistent'"):
        client("nonexistent")


@needs_shared
@pytest.mark.parametrize("kind", ["g1", "yam", "lbm"])
@pytest.mark.parametrize("batched", [False, True])
def test_shared_policy_connections_and_queues_belong_to_each_client(connections, kind, batched):  # noqa: F811
    factories = dict(g1=client("openpi_g1"), lbm=client("lbm"),
                     yam=lambda **kwargs: client("yam")(ROBOTS["YAM_crank_bimanual_aligned_pd_control"](), **kwargs))
    built = factories[kind](host="policy", port=8123, num_envs=3, batched=batched)
    assert len(connections) == (1 if batched else 3)
    assert all((c.host, c.port) == ("policy", 8123) for c in connections)
    built.queues[0].append(np.ones(16))
    assert not built.queues[1] and not built.queues[2]
    built.reset()
    assert all(not queue for queue in built.queues)
    built.close()
    assert all(c.closed for c in connections)


@needs_shared
def test_lbm_chunk_retains_horizon_ownership_gripper_units_and_waist(connections):  # noqa: F811
    lbm = client("lbm")(horizon=3, action_dim=17)
    prediction = np.ones((50, 17), dtype=np.float32)
    prediction[:3, 7] = [-1., .5, 2.]
    prediction[:3, 15] = [2., .75, -1.]
    prediction[:3, 16] = [-.2, 0., .2]
    chunk = np.asarray(lbm.chunk(dict(actions=prediction)))
    assert chunk.shape == (3, 17) and chunk.dtype == np.float64
    np.testing.assert_array_equal(chunk[:, [7, 15]], [[0., 1.], [.5, .75], [1., 0.]])
    np.testing.assert_array_equal(chunk[:, 16], prediction[:3, 16].astype(float))
    prediction[:] = 99
    assert chunk.max() <= 1. and not np.shares_memory(chunk, prediction)


# ---- the policy registry --------------------------------------------------------------------------------

#: The robot each registry entry is exercised on.
REGISTRY_ROBOT = {"g1": "G1D", "unitree": "G1_unitree", "yam": "YAM_crank_bimanual_aligned_pd_control",
                  ("yam", "airoa0"): "YAM_crank_bimanual_yubi", ("yam", "yubi_real2sim"): "YAM_crank_bimanual_yubi",
                  ("g1", "yubi_real2sim"): "G1D_yubi"}
MODEL_TYPES = ("debug", "openpi", "openpi_g1", "openpi_yam", "yamlab", "lbm", "unifolm", "airoa0", "dreamzero")


def _wire_width(model_type, robot) -> int:
    """Action columns a fake policy answers: the robot's canonical ones, or a handheld device's own wire (16 with
    quaternions, 29 for TacVerse's 6D head view)."""
    if model_type == "openpi_handheld":
        from realm.inference.handheld_client import HandheldWire

        return HandheldWire(robot).width
    return robot.action_dim


def _registry_robot(entry):
    """The robot a registry entry is exercised on: its family's profile; the handheld family's is the fake example
    spec until a device spec registers one (realm/robots/handheld/robot.py)."""
    family = entry[0]
    if family == "handheld" and not any(name.startswith("UMI_") for name in ROBOTS):
        from realm.robots.handheld.robot import HandheldRobot

        return HandheldRobot(knobs=BimanualKnobs())
    name = REGISTRY_ROBOT.get(entry) or REGISTRY_ROBOT.get(family) or next(k for k in ROBOTS if k.startswith("UMI_"))
    return ROBOTS[name](knobs=BimanualKnobs())
VIEWS = ("head_left", "head_right", "left_wrist", "right_wrist")


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _TipChain:
    "A stand-in for usd_kinematics.UsdChain: the first three joints translate the link, the rest rotate it."

    def __init__(self, path, link):
        self.limits = defaultdict(lambda: (-10.0, 10.0))

    def pose(self, positions):
        q = np.asarray(list(positions.values()), float)
        out = np.eye(4)
        out[:3, :3] = Rotation.from_rotvec(q[3:6]).as_matrix()
        out[:3, 3] = q[:3]
        return out


class _DualArmIK:
    "A stand-in for unitree_ik.G1DualArmIK (casadi): the hands at the torso origin, the arms at zero."

    def __init__(self, model):
        self.model = model

    def fk(self, q):
        return np.eye(4), np.eye(4)

    def solve(self, left, right, q_now):
        return np.zeros(14), True


@pytest.fixture
def registry_transport(monkeypatch):
    """Every transport the registry's clients open, faked: openpi websockets answering ``width``-wide chunks,
    AIRoA-0's and UnifoLM's HTTP servers, the USD chains and the casadi IK. Returns the mutable settings."""
    import urllib.request

    from realm.assets import usd_kinematics

    unifolm_client, yubi_real2sim_client = client_module("unifolm"), client_module("yubi_real2sim")
    settings = dict(width=16)

    class Server:
        def __init__(self, host, port):
            self.closed = False

        def get_server_metadata(self):
            return dict(realm_batch_size=3, action_horizon=30, yubi_real2sim=dict(config="pi05_cup"))

        def infer(self, request):
            if "observation.image.left" in request:  # YUBI-Real2Sim: per hand a zero pose delta, the jaws half open
                return dict(actions=np.c_[np.zeros((32, 14)), np.full((32, 2), 0.39)])
            actions = dict(actions=np.full((6, settings["width"]), 0.5))
            return dict(batch=[actions] * len(request["batch"])) if "batch" in request else actions

        def close(self):
            self.closed = True

    def urlopen(request, timeout=None):
        url = request if isinstance(request, str) else request.full_url
        identity = list(rot6(np.eye(3)))
        if url.endswith("/metadata"):
            return _Response(dict(state_dim=11, action_dim=20, action_hz=20.0))
        if url.endswith("/infer"):
            return _Response(dict(actions=[[0.0] * 3 + identity + [0.0] * 3 + identity + [0.5, 0.5]] * 4))
        return _Response([[0.0] * 3 + identity + [0.0] * 3 + identity + [2.25, 2.25]] * 25)

    package = ModuleType("openpi_client")
    package.image_tools = SimpleNamespace(resize_with_pad=lambda image, w, h: image)
    transport = ModuleType("openpi_client.websocket_client_policy")
    transport.WebsocketClientPolicy = Server
    package.websocket_client_policy = transport
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, "openpi_client.websocket_client_policy", transport)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(usd_kinematics, "UsdChain", _TipChain)
    monkeypatch.setattr(unifolm_client, "G1DualArmIK", _DualArmIK)
    # the stand-in chain is no arm: YUBI-Real2Sim's start pose need not be reachable on it
    monkeypatch.setattr(yubi_real2sim_client, "START_TOLERANCE", (np.inf, np.inf))
    return settings


def _observation(robot, num_envs):
    images = {view: np.full((num_envs, 8, 8, 3), 100, np.uint8) for view in VIEWS}
    return dict(state=np.tile(robot.start_canonical(), (num_envs, 1)), images=images, prompt=["pick"] * num_envs)


def _outcome(build):
    "The policy class a factory builds, or the message it refuses with."
    try:
        policy = build()
    except (ValueError, NotImplementedError) as error:
        return str(error)
    policy.close()
    return type(policy)


@needs_shared
@pytest.mark.parametrize("entry", sorted(POLICIES))
def test_every_registered_policy_acts_through_a_fake_transport(registry_transport, entry):
    family, model_type = entry
    robot = _registry_robot(entry)
    registry_transport["width"] = _wire_width(model_type, robot)
    policy = make_policy(model_type, robot, PolicyOptions(host="policy", port=8123, horizon=4, num_envs=2,
                                                          parallel=True))
    obs = _observation(robot, 2)
    policy.reset()
    actions = policy.act(obs)
    assert actions.shape == (2, robot.action_dim) and np.isfinite(actions).all()
    assert policy.steps_to_query() >= 1
    hold = np.full((2, robot.action_dim), 0.25)
    actions = policy.act(obs, active=np.array([True, False]), hold=hold)
    np.testing.assert_array_equal(actions[1], hold[1])
    assert actions.shape == (2, robot.action_dim) and np.isfinite(actions[0]).all()
    assert policy.steps_to_query(np.array([True, False])) >= 1
    policy.reset()
    assert policy.steps_to_query() == 1
    policy.close()


def _driver_make_policy_before(model_type, robot, host, port, horizon, num_envs, *, batched=False, jpeg=True,
                               unnorm_key=DEFAULT_UNNORM_KEY):
    "realm.shared_eval.make_policy before the registry."
    if robot.family == "yam" and model_type in ("openpi", "openpi_yam", "yamlab"):
        return client("yam")(robot, model_type, host, port, horizon, num_envs, batched)
    if model_type == "airoa0":
        return client("airoa0")(robot, host, port, horizon, num_envs)
    if model_type in ("lbm", "unifolm") and (robot.family != "g1" or getattr(robot, "gripper", None)):
        raise ValueError(f"{model_type} requires the calibrated Dex1-1 G1 profile")
    if model_type in ("openpi", "openpi_g1") and robot.family not in ("g1", "unitree"):
        raise ValueError("use openpi_yam for the YAM policy contract")
    if model_type in ("openpi", "openpi_g1"):
        return client("openpi_g1")(host, port, horizon, jpeg, num_envs, batched, robot.action_dim)
    if model_type == "lbm":
        return client("lbm")(host, port, horizon, num_envs, batched=True, action_dim=robot.action_dim)
    if model_type == "unifolm":
        return client("unifolm")(host, port, horizon, num_envs, unnorm_key=unnorm_key, model=robot.model)
    if model_type == "debug":
        from realm.inference.chunks import HoldPolicy

        return HoldPolicy(np.tile(robot.start_canonical(), (num_envs, 1)), horizon)
    raise ValueError(f"unsupported bimanual policy {model_type!r}")


@needs_shared
@pytest.mark.parametrize("robot_name", sorted(ROBOTS))
def test_the_registry_builds_what_make_policy_builds(registry_transport, robot_name):
    "Each (robot, model type): the same client class, or the same refusal, as shared_eval.make_policy did."
    robot = ROBOTS[robot_name](knobs=BimanualKnobs())
    for model_type in MODEL_TYPES:
        old = _outcome(lambda: _driver_make_policy_before(model_type, robot, "policy", 8123, 4, 2))
        new = _outcome(lambda: make_policy(model_type, robot, PolicyOptions(host="policy", port=8123, horizon=4,
                                                                            num_envs=2)))
        assert new == old, (robot_name, model_type)


@needs_shared
def test_parallel_inference_reaches_every_chunk_client(registry_transport):
    robot = ROBOTS["G1D"](knobs=BimanualKnobs())
    for parallel in (False, True):
        for model_type in ("debug", "openpi", "lbm"):
            policy = make_policy(model_type, robot, PolicyOptions(num_envs=2, parallel=parallel))
            assert policy.parallel is parallel
            policy.close()


def test_policy_options_without_client_settings_read_no_variable(monkeypatch):
    monkeypatch.setenv("REALM_A0_READY_X", "0.25")
    monkeypatch.setenv("UNIFOLM_DUMP", "/tmp/dump.npy")
    assert PolicyOptions().clients == ClientSettings()


@needs_shared
@pytest.mark.parametrize("ready", [ClientSettings(), ClientSettings(a0_ready_x=0.25, a0_ready_y=0.1)])
def test_airoa0_ready_pose_follows_its_settings(registry_transport, monkeypatch, ready):
    airoa0 = client_module("airoa0")
    READY_TIP_Y, READY_X, AIRoA0Client = airoa0.READY_TIP_Y, airoa0.READY_X, airoa0.AIRoA0Client

    monkeypatch.setenv("REALM_A0_READY_X", "0.3")              # constructor settings win over the environment
    robot = ROBOTS["YAM_crank_bimanual_yubi"](knobs=BimanualKnobs())
    kin = AIRoA0Client.kinematics(robot, ready)
    joints = kin.tips(robot.start_canonical())[1]
    for side, q in kin.ready_joints(joints).items():
        tip = (kin.chains[side].pose(q) @ kin.tip)[:3, 3]
        y = abs(READY_TIP_Y[side]) if ready.a0_ready_y is None else ready.a0_ready_y
        np.testing.assert_allclose(tip[:2], [READY_X if ready.a0_ready_x is None else ready.a0_ready_x,
                                             y * np.sign(READY_TIP_Y[side])], atol=2e-3)
    assert AIRoA0Client.kinematics(robot).settings.a0_ready_x == 0.3


@needs_shared
def test_unifolm_dumps_env_zero_queries_where_its_settings_say(registry_transport, tmp_path):
    robot = ROBOTS["G1D"](knobs=BimanualKnobs())
    path = tmp_path / "dump.npy"
    policy = make_policy("unifolm", robot, PolicyOptions(num_envs=2, clients=ClientSettings(unifolm_dump=str(path))))
    policy.act(_observation(robot, 2))
    dump = np.load(path, allow_pickle=True)
    assert len(dump) == 1 and dump[0]["chunk"].shape == (25, 20)
    make_policy("unifolm", robot, PolicyOptions(num_envs=2, clients=ClientSettings())).act(_observation(robot, 2))
    assert len(np.load(path, allow_pickle=True)) == 1
