"""ABC-DiT (amazon-far/abc d0832d1) through ABC's own policy server, ``deploy/serve_policy.py``.

The server speaks the openpi websocket protocol (msgpack-numpy; deploy/websocket_server.py) and
answers one observation with ``{"actions": (chunk_length, 14)}``. ABC's bimanual YAM contract
(abc_sim/env.py, ``project_policy_state_batch`` and ``BatchedWarpYAMEnv.step``): state and action are
14 values, per arm (left first) six joint angles in rad and the gripper as finger travel over
0.0475 m clipped to [0, 1], 1 = open, which is REALM's canonical YAM layout, so both pass through.
The images are ABC's three 640 x 480 views ``top``, ``left``, ``right`` (CHW uint8; the policy
resizes and pads them to 224). REALM renders the same intrinsics stretched to its own sizes
(``realm.robots.yam.YamRobot.camera_specs`` scales fx, cx by width / 640 and fy, cy by height /
480), so resizing each view back to 640 x 480 recovers ABC's camera.

Chunking follows ABC's sim evaluation (abc_minimal/eval_policy.py ``RTCManager``, SimEvalConfig
defaults): a chunk is 30 actions, 15 are executed, and the next query is made ``PREFIX`` (4) steps
before they run out, conditioned on those 4 still-to-execute actions (``action_prefix``) and
dropping the 4 rows of its answer that reproduce them. REALM queries when an env's queue runs dry,
so each cycle queues the 4 held-back actions plus the next 11 and keeps the following 4: the query
falls on the same step with the same prefix. ``rtc=False`` executes the first ``horizon`` rows of
each chunk instead.

ABC's arms start every episode at ``init_q`` (abc_sim/config.py ``_base_config``, also the deploy start
through DEPLOY_INIT_Q), raised over the workspace; REALM's crank profile starts folded at [0, 1.047,
1.047, 0, 0, 0], a pose and wrist view the policy rarely saw (it held still there, 2026-11-15). As
the AIRoA-0 client does with its ready pose, each env's first chunk is a ramp to ``INIT_Q`` and a
settle, made here without a query; the first query sees ABC's own starting state.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from realm.config.knobs import ClientSettings
from realm.inference.chunks import ChunkClient

CAMERAS = {"top": "head_left", "left": "left_wrist", "right": "right_wrist"}
SIZE = (640, 480)  # ABC's RealSense views, width x height (abc_sim/config.py CameraConfig)
PREFIX = 4  # SimEvalConfig.rtc_prefix_length == rtc_inference_lead_steps
# abc_sim/config.py _base_config, d0832d1: left then right, six joints and the gripper (1 = open)
INIT_Q = np.array([
    -0.20656902, 0.47283894, 0.99431604, -0.7043946, -0.30842298, -0.32864118, 0.9987507,
    0.20160982, 0.39005876, 1.1182956, -0.8726253, 0.13332571, 0.42629892, 0.9895317])
RAMP_STEPS, SETTLE_STEPS = 60, 15  # 2 s to INIT_Q at the 30 Hz control rate, then 0.5 s held


def abc_image(image):
    "A REALM view, (H, W, 3) uint8, as ABC's 640 x 480 CHW uint8 frame."
    image = np.asarray(image, dtype=np.uint8)
    if image.shape[1::-1] != SIZE:
        image = np.asarray(Image.fromarray(image).resize(SIZE, Image.BILINEAR))
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def abc_observation(state, images, prompt):
    "One ABC policy query from a REALM YAM state (14,) and its views by REALM camera name."
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (14,):
        raise ValueError(f"ABC-DiT reads a bimanual YAM state of 14 values, got {state.shape}")
    return {
        "state": state,
        "images": {key: abc_image(images[view]) for key, view in CAMERAS.items()},
        "prompt": prompt,
    }


def abc_actions(actions):
    "An ABC chunk, (N, 14), checked."
    actions = np.atleast_2d(np.asarray(actions, dtype=np.float32))
    if actions.ndim != 2 or actions.shape[1] != 14:
        raise ValueError(f"expected (N, 14) ABC actions, got {actions.shape}")
    return actions


def ramp_to_init(state):
    "Actions that move a REALM YAM state (14,) to ``INIT_Q`` in ``RAMP_STEPS`` and hold it ``SETTLE_STEPS``."
    blend = np.r_[np.linspace(0.0, 1.0, RAMP_STEPS + 1)[1:], np.ones(SETTLE_STEPS)][:, None]
    return (1.0 - blend) * np.asarray(state, dtype=float) + blend * INIT_Q


def realm_actions(actions):
    "ABC actions as REALM canonical YAM actions: the grippers clipped to [0, 1]."
    actions = np.asarray(actions, dtype=float).copy()
    actions[:, [6, 13]] = np.clip(actions[:, [6, 13]], 0.0, 1.0)
    return actions


def dump_query(directory, request):
    "Diagnostics (REALM_ABC_DUMP): one query's views as PNG at ABC's 640 x 480, its state and prompt as JSON."
    directory.mkdir(parents=True, exist_ok=True)
    for key, image in request["images"].items():
        Image.fromarray(np.ascontiguousarray(image.transpose(1, 2, 0))).save(directory / f"{key}.png")
    (directory / "query.json").write_text(json.dumps(dict(state=np.asarray(request["state"]).tolist(),
                                                          prompt=request["prompt"])))
    print(f"abc: first query saved to {directory}", flush=True)


class AbcClient(ChunkClient):
    #: Sent instead of each episode's prompt when set: a checkpoint trained under a prompt of its own.
    prompt = ""
    #: Diagnostics: the directory env 0's first policy query is saved to, its views as rendered ("": none).
    dump = ""
    _dumped = False

    def __init__(self, robot, host="localhost", port=8000, horizon=15, num_envs=1, rtc=True, start=True,
                 settings: ClientSettings = ClientSettings()):
        "``settings``: ``abc_prompt`` (REALM_ABC_PROMPT) and ``abc_dump`` (REALM_ABC_DUMP)."
        if robot.family != "yam" or robot.action_dim != 14:
            raise ValueError("ABC-DiT requires a bimanual YAM profile (14 actions)")
        if horizon <= (PREFIX if rtc else 0):
            raise ValueError(f"horizon must exceed the RTC prefix ({PREFIX})" if rtc else "horizon must be positive")
        prompt = settings.abc_prompt
        self.horizon, self.rtc, self.start, self.prompt, self.dump = horizon, rtc, start, prompt, settings.abc_dump
        if prompt:
            print(f"abc: every query is prompted {prompt!r}, not the episode's", flush=True)
        self._connect(host, port, num_envs, batched=False)
        self.prefixes = [None] * num_envs
        self.started = [not start] * num_envs

    def reset(self):
        super().reset()
        self.prefixes = [None] * len(self.queues)
        self.started = [not self.start] * len(self.queues)

    def request(self, i, obs, prompt):
        images = {view: obs["images"][view][i] for view in CAMERAS.values()}
        if self.dump and i == 0 and self.started[0] and not self._dumped:
            self._dump_views(images)
        return abc_observation(obs["state"][i], images, self.prompt or prompt)

    def _dump_views(self, images):
        "REALM_ABC_DUMP: env 0's first query, each view as rendered and as sent (640 x 480), lossless PNG."
        folder = Path(self.dump)
        folder.mkdir(parents=True, exist_ok=True)
        for key, view in CAMERAS.items():
            Image.fromarray(np.asarray(images[view], dtype=np.uint8)).save(folder / f"{key}_rendered.png")
            Image.fromarray(abc_image(images[view]).transpose(1, 2, 0)).save(folder / f"{key}_sent.png")
        self._dumped = True
        print(f"abc: first query's views saved to {folder}", flush=True)

    def infer_one(self, i, request):
        if not self.started[i]:
            self.started[i] = True
            return {"actions": ramp_to_init(request["state"])}
        prefix = self.prefixes[i]
        if self.dump and i == 0 and prefix is None:
            dump_query(Path(self.dump) / f"query_{self.dumped:03d}", request)
            self.dumped += 1
        if self.rtc and prefix is not None:
            request = dict(request, action_prefix=prefix, prefix_length=PREFIX)
        actions = abc_actions(self.clients[i].infer(request)["actions"])
        if not self.rtc:
            return {"actions": actions[: self.horizon]}
        if prefix is None:  # the first chunk: no prefix to condition on
            run, self.prefixes[i] = actions[: self.horizon - PREFIX], actions[self.horizon - PREFIX : self.horizon]
            return {"actions": run}
        new = actions[PREFIX:]  # its first rows reproduce the prefix
        run = np.concatenate([prefix, new[: self.horizon - PREFIX]])
        self.prefixes[i] = new[self.horizon - PREFIX : self.horizon]
        return {"actions": run}

    def chunk(self, result):
        return realm_actions(result["actions"])
