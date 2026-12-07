"""Serve an AIRoA YUBI-Real2Sim pi0.5 checkpoint over openpi's websocket protocol, for REALM's client.

YUBI-Real2Sim (airoa-org/yubi-real2sim c1d5d41, Apache-2.0) loads its checkpoints with its own openpi
deploy configs (``robosuite_env/policy/yubi_openpi/config_yubi.py``: ``pi05_cup``, ``pi05_box_bs``,
``pi05_box_ct``) through ``openpi.policies.policy_config.create_trained_policy`` (its
``robosuite_env/policy/policy_batch_infer.py`` ``load_openpi_policy``) and runs them in its own batch
server. This script loads the same config and checkpoint the same way and serves the policy with openpi's
``WebsocketPolicyServer`` (msgpack-numpy), which ``realm.inference.yubi_real2sim_client`` speaks.
The policy's own input and output transforms (``YubiInputs`` / ``YubiOutputs``) run here, so a request
carries YUBI-Real2Sim's raw observation keys.

Runs in openpi at YUBI-Real2Sim's pin (e6b0441, the ``openpi`` source in its pyproject.toml), with the
YUBI-Real2Sim checkout on the path for the config:

    cd /path/to/openpi-e6b0441 && PYTHONPATH=/path/to/yubi-real2sim uv run --no-sync \\
        python /path/to/REALM_v2/tooling/policies/yubi_real2sim/serve_policy.py \\
        --config pi05_cup --checkpoint /path/to/yubi-real2sim-policies/pi05_cup --port 8000

The checkpoints are under the Gemma Terms of Use (huggingface.co/airoa-org/yubi-real2sim-policies).
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
from pathlib import Path

import numpy as np


# How a checkpoint was fed an instruction where that differs from the default wording (YUBI-Real2Sim
# robosuite_env/tasks/box_pack.py BOX_PACK_INSTRUCTIONS_BY_CHECKPOINT): pi05_box_ct saw the article.
PROMPTS_BY_CHECKPOINT = {
    "pi05_box_ct": {
        "Pick up the ball point pen on the table with right gripper and put it in the box.":
            "Pick up the ball point pen on the table with the right gripper and put it in the box.",
        "Pick up the tape on the table with right gripper and put it in the box.":
            "Pick up the tape on the table with the right gripper and put it in the box.",
    },
}


class PromptWording:
    "The policy with requests' prompts reworded as its checkpoint was trained (``PROMPTS_BY_CHECKPOINT``)."

    def __init__(self, policy, wording):
        self.policy, self.wording = policy, wording

    def infer(self, obs):
        prompt = obs.get("prompt")
        return self.policy.infer(dict(obs, prompt=self.wording.get(prompt, prompt)) if prompt else obs)

    @property
    def metadata(self):
        return self.policy.metadata


def state_quat_hemisphere(checkpoint):
    """YUBI-Real2Sim's ``policy_state_quat_hemisphere_from_norm_stats`` (policy_io.py), reduced: the sign
    of qw (state index 6) the checkpoint was trained with, from its single norm_stats.json."""
    paths = sorted(Path(checkpoint).glob("assets/**/norm_stats.json"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one norm_stats.json under {checkpoint}/assets, found {len(paths)}")
    stats = json.loads(paths[0].read_text())["norm_stats"]["state"]
    q01, q99 = stats["q01"][6], stats["q99"][6]
    return ("negative" if q99 < 0 else "positive"), paths[0], (q01, q99)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, choices=("pi05_cup", "pi05_box_bs", "pi05_box_ct"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default=None, help="default prompt when a request carries none")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, force=True)

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from robosuite_env.policy.yubi_openpi import config_yubi

    hemisphere, stats_path, (q01, q99) = state_quat_hemisphere(args.checkpoint)
    train_config = config_yubi.get_config(args.config)
    policy = policy_config.create_trained_policy(train_config, args.checkpoint.resolve(), default_prompt=args.prompt)
    metadata = dict(policy.metadata or {}, yubi_real2sim=dict(
        config=args.config, checkpoint=str(args.checkpoint), action_horizon=train_config.model.action_horizon,
        state_quat_hemisphere=hemisphere, norm_stats=str(stats_path), qw_q01=q01, qw_q99=q99))
    # a first inference compiles the model, so the client's first query does not time out
    dummy = {
        "observation.image.left": np.zeros((480, 640, 3), np.uint8),
        "observation.image.right": np.zeros((480, 640, 3), np.uint8),
        "observation.pose.left_hand_root_to_right_hand_root.absolute": np.array([0, -0.2, 0, 0, 0, 0, 1], np.float32),
        "observation.joint_states": np.zeros(2, np.float32),
        "prompt": args.prompt or "Pick up the cup with your right hand and set it on the plate.",
    }
    actions = np.asarray(policy.infer(dummy)["actions"])
    logging.info("warm-up chunk %s; serving %s on %s:%d (state qw %s)", actions.shape, args.config,
                 socket.gethostname(), args.port, hemisphere)
    # no server keepalive: a client solving IK for a whole chunk can hold its GIL past the 20 s ping timeout
    import functools

    websocket_policy_server._server.serve = functools.partial(websocket_policy_server._server.serve, ping_interval=None)
    wording = PROMPTS_BY_CHECKPOINT.get(args.config)
    served = PromptWording(policy, wording) if wording else policy
    websocket_policy_server.WebsocketPolicyServer(served, host="0.0.0.0", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
