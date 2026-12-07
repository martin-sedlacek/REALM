"""DreamZero's websocket session client: one session id per episode, renewed on reset."""

from __future__ import annotations

import inspect
import logging
import uuid

log = logging.getLogger("realm")


class DreamZeroClient:
    def __init__(self, host="localhost", port=5000):
        try:
            from eval_utils.policy_client import WebsocketClientPolicy
        except ImportError:
            from openpi_client.websocket_client_policy import WebsocketClientPolicy

        log.info(f"Connecting to DreamZero server at {host}:{port}...")
        self.client = WebsocketClientPolicy(host=host, port=port)
        self.session_id = str(uuid.uuid4())

        try:
            metadata = self.client.get_server_metadata()
            log.info(f"Connected to DreamZero! Server metadata: {metadata}")
        except Exception as e:
            log.info(f"Warning: Could not fetch DreamZero metadata: {e}")

    def infer(self, obs_dict):
        obs_dict["session_id"] = self.session_id
        obs_dict["endpoint"] = "infer"   # openpi_client expects the endpoint in the flat payload
        return self.client.infer(obs_dict)

    def reset(self):
        reset_obs = {"session_id": self.session_id}
        try:
            if hasattr(self.client, "reset"):
                if inspect.signature(self.client.reset).parameters:
                    self.client.reset(reset_obs)
                else:
                    self.client.reset()
            else:
                reset_obs["endpoint"] = "reset"
                self.client.infer(reset_obs)
        except Exception as e:
            log.info(f"Warning: DreamZero reset failed: {e}")
        self.session_id = str(uuid.uuid4())

    def close(self):
        if getattr(self.client, "_ws", None) is not None:
            self.client._ws.close()
