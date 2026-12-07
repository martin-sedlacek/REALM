"""R3.5 what a DROID policy receives (host): a dummy policy server per adapter records every request.

    uv run python -m tooling.policies.policy_inputs [--out wiki/r15/policy-inputs.md]

No simulator: a twin plan (the planner, ``multi_view`` on or off), an ``Observation`` built from the plan's cameras
(one constant pixel value per view, so the order is visible), and the driver's own request path
(``rollout.DroidPolicy`` -> ``inference.client.PolicyChunks`` -> ``InferenceClient`` -> the adapter). The policy
servers are recording stand-ins installed as the adapters' transports: openpi's ``WebsocketClientPolicy`` (with the
vendored ``openpi_client.image_tools``, ``packages/openpi-client``, so the letterbox is the real one) and the same
transport under DreamZero's session client (``realm_policy_clients.dreamzero``); the debug adapter has none, its
record is the request the adapter is handed.

Also checked here: the cameras the plan hands the renderer against ``config/env/cameras.yaml`` (size, focal length,
aperture, clipping; observation size 320 x 180) and ``config/env/camera_extrinsics.yaml`` (read by its line reader,
``realm.config.io.load_pose_table``) composed here onto the robot's arm base (positions, xyzw), and the renderer configuration ``realm.sim.cameras.camera_cfg`` builds from them (Isaac
Lab stubbed: the keyword arguments it is given). What the renderer then draws (a read-back) needs the GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ADAPTERS = ("debug", "openpi", "dreamzero")
SEMANTIC = ("Default", "S-PROP", "S-LANG", "S-MO", "S-AFF", "S-INT")
#: The views in observation order, with the constant pixel value each fake frame carries.
VIEWS = (("external_0", 10), ("external_1", 20), ("wrist", 30))
SEED = 1234


# ------------------------------------------------------------------------------------------------
# the recording policy servers
# ------------------------------------------------------------------------------------------------
class RecordingServer:
    """A policy server stand-in: keeps every request, answers a chunk of zero actions (8 rows): openpi's reply under
    ``actions``, DreamZero's (a request with a ``session_id``) as the array itself."""
    requests: list = []

    def __init__(self, host="127.0.0.1", port=0):
        self.host, self.port = host, port

    def get_server_metadata(self):
        return {}

    def infer(self, request):
        RecordingServer.requests.append(request)
        if request.get("endpoint") == "reset":
            return {}
        return np.zeros((8, 8)) if "session_id" in request else {"actions": np.zeros((8, 8))}

    def reset(self, *args):
        pass


@contextlib.contextmanager
def recording_transports():
    "``openpi_client`` (vendored image tools, recording websocket client) in ``sys.modules`` for the block."
    names = ("openpi_client", "openpi_client.image_tools", "openpi_client.websocket_client_policy",
             "eval_utils", "eval_utils.policy_client")
    saved = {name: sys.modules.get(name) for name in names}
    spec = importlib.util.spec_from_file_location(
        "openpi_client.image_tools", ROOT / "packages/openpi-client/src/openpi_client/image_tools.py")
    image_tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(image_tools)
    package, transport = ModuleType("openpi_client"), ModuleType("openpi_client.websocket_client_policy")
    transport.WebsocketClientPolicy = RecordingServer
    package.image_tools, package.websocket_client_policy = image_tools, transport
    RecordingServer.requests = []
    sys.modules.update({"openpi_client": package, "openpi_client.image_tools": image_tools,
                        "openpi_client.websocket_client_policy": transport, "eval_utils": None})
    try:
        yield RecordingServer.requests
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


# ------------------------------------------------------------------------------------------------
# a plan, its observation and the driver's request path
# ------------------------------------------------------------------------------------------------
def plan(task, kind="Default", seed=SEED, multi_view=True, run_id=0, control=None):
    "The one-env DROID plan ``realm.eval`` builds for rollout ``run_id`` of the twin ``task``."
    from realm.environments.planner import build_plan
    from tooling.common import twin_config

    rng = np.random.default_rng(seed)
    for k in range(run_id):   # one draw per env per rollout: rollout k's stream follows k earlier ones
        build_plan(twin_config(task), kind, 1, rng, seed=seed, run_ids=[k], multi_view=multi_view, control=control)
    return build_plan(twin_config(task), kind, 1, rng, seed=seed, run_ids=[run_id], multi_view=multi_view,
                      control=control)


def observation(plan_, joints=(0.1, -0.6, 0.05, -2.4, 0.02, 1.9, 0.3), finger_q=0.2,
                ee=((0.45, -0.05, 1.2), (1.0, 0.0, 0.0, 0.0))):
    """An ``Observation`` of one env as ``Env.observe`` lays it out: each view at its planned size with its constant
    value (:data:`VIEWS`), the arm joints (rad), the gripper as ``definition.gripper_fraction`` of the Robotiq drive
    joint ``finger_q`` (rad), the EE pose (env frame, xyzw)."""
    from realm.environments.spec import Observation
    from realm.robots.definition import load_definition

    cams = {c.name: c for c in plan_.env_specs[0].cameras}

    def view(name, value):
        cam = cams.get(name)
        return None if cam is None else np.full((1, cam.height, cam.width, 3), value, np.uint8)

    images = {name: view(name, value) for name, value in VIEWS}
    definition = load_definition(plan_.env_specs[0].robot.definition)
    return Observation(base_im=images["external_0"], base_im_second=images["external_1"], wrist_im=images["wrist"],
                       joint_pos=np.array([joints], float), gripper=np.array([definition.gripper_fraction(finger_q)]),
                       ee_pos=np.array([ee[0]], float), ee_quat=np.array([ee[1]], float), images_fresh=True)


class PlanEnv:
    "What ``rollout.DroidPolicy`` reads of a DROID env, on a plan: the real ``to_robot_frame`` (env_logic)."

    def __init__(self, plan_):
        from realm.environments.env_logic import DroidWaveLogic
        from realm.robots.definition import load_definition

        self.plan, self.definition = plan_, load_definition(plan_.env_specs[0].robot.definition)
        self.ee_control = plan_.env_specs[0].robot.control != "joint"
        self._frame = DroidWaveLogic.to_robot_frame

    def to_robot_frame(self, i, pose6):
        return self._frame(self, i, pose6)


def received(model_type, plan_, obs=None) -> dict:
    """What the policy of ``model_type`` receives for env 0's first query: ``payload`` (the request the server got;
    for debug the one the adapter got), and the request the driver built (``request``)."""
    from realm.inference.client import InferenceClient, PolicyChunks
    from realm.rollout import DroidPolicy, DroidReads

    obs = observation(plan_) if obs is None else obs
    env = PlanEnv(plan_)
    with recording_transports() as sent:
        client = InferenceClient(model_type, 8000)
        seen = []
        adapter_infer = client._adapter.infer

        def infer(*args, **kwargs):   # the adapter's own arguments, then the adapter
            seen.append(dict(zip(("instruction", "base_im", "base_im_second", "wrist_im", "robot_state",
                                  "gripper_state"), args), **kwargs))
            return adapter_infer(*args, **kwargs)

        client._adapter.infer = infer
        policy = DroidPolicy(PolicyChunks([client], 1, 8), DroidReads(env))
        policy.act(obs, active=np.ones(1, bool), hold=np.zeros((1, 8)))
        payloads = [r for r in sent if r.get("endpoint") != "reset"]
    return dict(payload=payloads[0] if payloads else seen[0], request=seen[0])


def describe(payload: dict) -> dict:
    """Per key: an image's (H, W, C) and its pixel value, an array's shape, dtype and values, a scalar or string as is
    (DreamZero's session id by what it is)."""
    out = {}
    for key, value in payload.items():
        if isinstance(value, np.ndarray) and value.ndim == 3:
            out[key] = dict(image=list(value.shape), value=int(np.median(value)), dtype=str(value.dtype))
        elif isinstance(value, np.ndarray):
            out[key] = dict(shape=list(value.shape), dtype=str(value.dtype), values=value.round(6).tolist())
        elif key == "session_id":
            out[key] = "a uuid4, renewed on reset"
        else:
            out[key] = value
    return out


# ------------------------------------------------------------------------------------------------
# cameras against their configuration
# ------------------------------------------------------------------------------------------------
def _yaml(name):
    "A camera config: ``cameras.yaml`` as YAML; the 141k-entry extrinsics table through its line reader (``io``)."
    from realm.config.io import load_pose_table

    path = ROOT / "realm/config/env" / name
    if name == "camera_extrinsics.yaml":
        return load_pose_table(path)
    import yaml

    return yaml.safe_load(path.read_text())


def expected_cameras(task, plan_, full_res=False) -> dict:
    """Each camera as ``cameras.yaml`` and ``camera_extrinsics.yaml`` say it should reach the renderer, composed
    independently of the planner: the arm base at the robot pose raised by ``base_height``, the extrinsic after it."""
    from scipy.spatial.transform import Rotation

    import yaml

    from realm.config.shared import DEFAULT_CAM1_KEY, DEFAULT_CAM2_KEY
    from realm.robots.definition import load_definition
    from realm.sim.camera_rules import observation_size
    from tooling.common import twin_config

    intrinsics, extrinsics = _yaml("cameras.yaml"), _yaml("camera_extrinsics.yaml")
    task_cfg = yaml.safe_load((ROOT / "realm/config/tasks" / twin_config(task)).read_text())
    keys = task_cfg.get("camera_extrinsics") or {}
    cam1 = keys.get("cam1", DEFAULT_CAM1_KEY)
    cam2 = keys.get("cam2") or (DEFAULT_CAM1_KEY if cam1 == DEFAULT_CAM2_KEY else DEFAULT_CAM2_KEY)
    robot = plan_.env_specs[0].robot
    base = np.asarray(robot.position, float) + [0.0, 0.0, robot.base_height]
    r_base = Rotation.from_quat(robot.orientation)
    out = {}
    for name, key in (("external_0", cam1), ("external_1", cam2)):
        ext, cfg = extrinsics[key], intrinsics["external"]
        out[name] = dict(key=key, size=observation_size(cfg["width"], cfg["height"], full_res),
                         focal_length=cfg["focal_length"], horizontal_aperture=cfg["horizontal_aperture"],
                         clipping_range=list(cfg["clipping_range"]),
                         position=base + r_base.apply(ext["pos"]),
                         orientation=(r_base * Rotation.from_quat(ext["rot"])).as_quat())
    wrist, cfg = load_definition(robot.definition).wrist_camera, intrinsics["wrist"]
    out["wrist"] = dict(size=observation_size(cfg["width"], cfg["height"], full_res), focal_length=cfg["focal_length"],
                        horizontal_aperture=cfg["horizontal_aperture"], clipping_range=list(cfg["clipping_range"]),
                        mount_link=wrist.mount_link, offset_pos=list(wrist.offset_pos),
                        offset_rot=list(wrist.offset_rot))
    return out


def camera_problems(task, plan_, full_res=False) -> list:
    "Every way a planned camera differs from :func:`expected_cameras` (1e-6), as text; [] when none does."
    problems = []
    expected = expected_cameras(task, plan_, full_res)
    for cam in plan_.env_specs[0].cameras:
        want = expected[cam.name]
        got = dict(size=(cam.width, cam.height), focal_length=cam.focal_length,
                   horizontal_aperture=cam.horizontal_aperture, clipping_range=cam.clipping_range)
        if cam.is_wrist:
            got.update(mount_link=cam.mount_link, offset_pos=cam.offset_pos, offset_rot=cam.offset_rot)
        else:
            q = np.asarray(cam.orientation, float)
            sign = 1.0 if np.dot(q, want["orientation"]) >= 0 else -1.0
            got.update(position=cam.position, orientation=sign * q)
        for key, value in got.items():
            ok = value == want[key] if isinstance(value, str) else np.allclose(
                np.asarray(value, float), np.asarray(want[key], float), atol=1e-6, rtol=0)
            if not ok:
                problems.append(f"{task} {cam.name} {key}: planned {value}, configured {want[key]}")
    return problems


def renderer_configs(plan_) -> dict:
    "``realm.sim.cameras.camera_cfg`` of each planned camera with Isaac Lab stubbed: the keyword arguments it gets."
    class Cfg(SimpleNamespace):
        OffsetCfg = SimpleNamespace

    stubs = {"isaaclab": ModuleType("isaaclab"), "isaaclab.sensors": ModuleType("isaaclab.sensors"),
             "isaaclab.sim": ModuleType("isaaclab.sim"), "isaaclab.sim.utils": ModuleType("isaaclab.sim.utils"),
             "isaaclab.sim.utils.semantics": ModuleType("isaaclab.sim.utils.semantics")}
    stubs["isaaclab.sensors"].CameraCfg = Cfg
    stubs["isaaclab.sim"].PinholeCameraCfg = stubs["isaaclab.sim"].FisheyeCameraCfg = SimpleNamespace
    stubs["isaaclab.sim.utils.semantics"].add_labels = None
    saved = {name: sys.modules.get(name) for name in (*stubs, "realm.sim.cameras")}
    sys.modules.update(stubs)
    sys.modules.pop("realm.sim.cameras", None)
    try:
        from realm.sim.cameras import camera_cfg

        return {cam.name: camera_cfg(cam, renderer_cfg=None) for cam in plan_.env_specs[0].cameras}
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


# ------------------------------------------------------------------------------------------------
# the page
# ------------------------------------------------------------------------------------------------
def instructions(tasks, kinds=SEMANTIC, seed=SEED, repeats=25) -> dict:
    "{(task, kind): distinct instructions in first-seen order over rollouts 0..repeats-1}."
    from tooling.physics.layout_diversity import eval_stream

    out = {}
    for task in tasks:
        for kind in kinds:
            seen = []
            for spec in eval_stream("DROID", task, kind, repeats, seed):
                if spec["instruction"] not in seen:
                    seen.append(spec["instruction"])
            out[task, kind] = seen
    return out


def page() -> str:
    from realm.eval import SUPPORTED_TASKS

    lines = ["## What each adapter receives", "",
             "First query of rollout 0, `put_green_block_into_bowl` Default and `open_drawer` Default (seed 1234), "
             "`--multi-view` on; images: (H, W, C) and the constant value of the view they came from "
             "(external_0 10, external_1 20, wrist 30).", ""]
    for task in ("put_green_block_into_bowl", "open_drawer"):
        p = plan(task)
        for model in ADAPTERS:
            got = describe(received(model, p)["payload"])
            lines += [f"### {model}: {task}", "", "| key | received |", "|---|---|"]
            lines += [f"| `{k}` | {v} |" for k, v in got.items()]
            lines.append("")
    lines += ["## Cameras", "", "Planned (and handed to `camera_cfg`) against `cameras.yaml` / `camera_extrinsics.yaml`, "
              "every twin x Default and S-*, `--multi-view` on:", ""]
    problems = [x for t in SUPPORTED_TASKS for k in SEMANTIC for x in camera_problems(t, plan(t, k))]
    lines += [f"- {x}" for x in problems] or ["- no difference (60 plans, three cameras each)"]
    lines += ["", "## Instruction per setting (seed 1234, 25 rollouts: every distinct prompt)", "",
              "| task | " + " | ".join(SEMANTIC) + " |", "|---" * (len(SEMANTIC) + 1) + "|"]
    table = instructions(SUPPORTED_TASKS)
    for task in SUPPORTED_TASKS:
        lines.append(f"| {task} | " + " | ".join("<br>".join(table[task, k]) for k in SEMANTIC) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    text = page()
    if args.out:
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
