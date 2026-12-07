from __future__ import annotations

import logging
import time

import websockets.sync.client
from typing_extensions import override

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy

log = logging.getLogger(__name__)

class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8000, *,
                 connect_timeout: float = 300, request_timeout: float = 1800) -> None:
        if min(connect_timeout, request_timeout) <= 0:
            raise ValueError("policy timeouts must be positive")
        self._uri = f"ws://{host}:{port}"
        self.connect_timeout, self.request_timeout = connect_timeout, request_timeout
        self._packer = msgpack_numpy.Packer()
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> dict:
        return self._server_metadata

    def _wait_for_server(self) -> tuple[websockets.sync.client.ClientConnection, dict]:
        log.info(f"Waiting for server at {self._uri}...")
        deadline = time.monotonic() + self.connect_timeout
        while True:
            conn = None
            try:
                remaining = max(.001, deadline-time.monotonic())
                conn = websockets.sync.client.connect(self._uri, compression=None, max_size=None,
                                                       open_timeout=min(30, remaining))
                metadata = msgpack_numpy.unpackb(conn.recv(timeout=max(.001, deadline-time.monotonic())))
                return conn, metadata
            except (OSError, TimeoutError) as exc:
                if conn is not None:
                    conn.close()
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Policy server did not become ready at {self._uri}") from exc
                log.info("Still waiting for server...")
                time.sleep(min(5, max(0, deadline-time.monotonic())))

    @override
    def infer(self, obs: dict) -> dict:
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv(timeout=self.request_timeout)
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")  # noqa: TRY004
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass

    def close(self) -> None:
        self._ws.close()
