"""The shared engine's policy interface and ``POLICIES``: (robot family, model type) -> factory.

The policy clients are reached by name (:data:`CLIENTS`): a client's module is imported when a model type that uses
it is built, never at import, and a client this tree does not carry refuses with the reason (:func:`client`).
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from typing import Callable, Optional, Protocol

import numpy as np

from realm.config.knobs import ClientSettings
from realm.inference.chunks import ChunkClient, HoldPolicy
from realm.policy_conventions import DEFAULT_UNNORM_KEY

#: The policy clients by name: (module of this package, client class), imported on first use (:func:`client`).
CLIENTS = {
    "openpi_g1": ("openpi_g1_client", "OpenPIG1Client"),
    "yam": ("yam_client", "YamClient"),
    "lbm": ("lbm_client", "LBMClient"),
    "unifolm": ("unifolm_client", "UnifoLMClient"),
    "airoa0": ("airoa0_client", "AIRoA0Client"),
    "yubi_real2sim": ("yubi_real2sim_client", "YubiRealToSimClient"),
    "abc": ("abc_client", "AbcClient"),
    "handheld": ("handheld_client", "HandheldClient"),
}


def _module_name(name: str) -> str:
    if name not in CLIENTS:
        raise ValueError(f"unknown policy client {name!r}; registered: {sorted(CLIENTS)}")
    return f"{__package__}.{CLIENTS[name][0]}"


def carries(name: str) -> bool:
    "Whether this tree carries policy client ``name`` (its module exists; nothing is imported)."
    return importlib.util.find_spec(_module_name(name)) is not None


def client_module(name: str):
    "The module of policy client ``name``, imported now; a client this tree does not carry raises ValueError."
    module = _module_name(name)
    if not carries(name):
        raise ValueError(f"this tree carries no {name!r} policy client ({module})")
    return importlib.import_module(module)


def client(name: str):
    "The class of policy client ``name`` (:func:`client_module`)."
    return getattr(client_module(name), CLIENTS[name][1])


class Policy(Protocol):
    def reset(self) -> None:
        "Forget every queued action (a new episode on every env)."

    def act(self, obs: dict, prompt: Optional[str] = None, *, active: Optional[np.ndarray] = None,
            hold: Optional[np.ndarray] = None) -> np.ndarray:
        "One action row per env; an env not ``active`` (None: every env) gets ``hold[i]`` without a query."

    def steps_to_query(self, active: Optional[np.ndarray] = None) -> int:
        "1 when some active env queries at its next step; more when every active env still has actions queued."

    def close(self) -> None:
        "Close the connections."


@dataclass(frozen=True)
class PolicyOptions:
    "What a factory needs besides the robot: the server, the chunking and the fan-out."
    host: str = "127.0.0.1"
    port: int = 8000
    horizon: int = 15
    num_envs: int = 1
    batched: bool = False
    jpeg: bool = True
    unnorm_key: str = DEFAULT_UNNORM_KEY
    parallel: bool = False  # --perf parallel_inference: one worker thread per env connection
    clients: ClientSettings = ClientSettings()  # realm.shared_eval passes ClientSettings.from_env()


Factory = Callable[..., Policy]
FAMILIES = ("g1", "unitree", "yam", "handheld")


def _dex1(robot, model_type):
    if robot.gripper is not None:
        raise ValueError(f"{model_type} requires the calibrated Dex1-1 G1 profile")


def _hold(robot, options):
    return HoldPolicy(np.tile(robot.start_canonical(), (options.num_envs, 1)), options.horizon)


def _openpi_g1(robot, options):
    return client("openpi_g1")(options.host, options.port, options.horizon, options.jpeg, options.num_envs,
                               options.batched, robot.action_dim)


def _yam(model_type):
    def factory(robot, options):
        return client("yam")(robot, model_type, options.host, options.port, options.horizon, options.num_envs,
                             options.batched)
    return factory


def _lbm(robot, options):
    _dex1(robot, "lbm")
    return client("lbm")(options.host, options.port, options.horizon, options.num_envs, batched=True,
                         action_dim=robot.action_dim)


def _unifolm(robot, options):
    _dex1(robot, "unifolm")
    return client("unifolm")(options.host, options.port, options.horizon, options.num_envs,
                             unnorm_key=options.unnorm_key, model=robot.model, settings=options.clients)


def _airoa0(robot, options):
    return client("airoa0")(robot, options.host, options.port, options.horizon, options.num_envs,
                            settings=options.clients)


def _yubi_real2sim(robot, options):
    "AIRoA's YUBI-Real2Sim pi0.5 (UMI) on any bimanual robot with YUBI grippers, through IK; its own chunking."
    return client("yubi_real2sim")(robot, options.host, options.port, None, options.num_envs,
                                   settings=options.clients)


def _abc(robot, options):
    "ABC's sim chunking (RTC) needs a horizon past its 4-action prefix; a shorter one executes chunks plainly."
    return client("abc")(robot, options.host, options.port, options.horizon, options.num_envs,
                         rtc=options.horizon > client_module("abc").PREFIX, settings=options.clients)


def _handheld(robot, options):
    "A handheld pair's openpi-style policy: raw wrist fisheyes, dataset-convention TCP poses and openings in metres."
    return client("handheld")(robot, options.host, options.port, options.horizon, options.num_envs, options.batched)


POLICIES: dict = {
    **{(family, "debug"): _hold for family in FAMILIES},
    **{(family, model_type): _openpi_g1 for family in ("g1", "unitree") for model_type in ("openpi", "openpi_g1")},
    **{("yam", model_type): _yam(model_type) for model_type in ("openpi", "openpi_yam", "yamlab")},
    ("g1", "lbm"): _lbm,
    ("g1", "unifolm"): _unifolm,
    ("yam", "airoa0"): _airoa0,
    **{(family, "yubi_real2sim"): _yubi_real2sim for family in ("yam", "g1")},
    ("yam", "abc"): _abc,
    ("handheld", "openpi_handheld"): _handheld,
}

#: Why a model type is refused on a family the registry does not pair it with.
REFUSALS = {
    "lbm": "lbm requires the calibrated Dex1-1 G1 profile",
    "unifolm": "unifolm requires the calibrated Dex1-1 G1 profile",
    "openpi": "use openpi_yam for the YAM policy contract",
    "openpi_g1": "use openpi_yam for the YAM policy contract",
    "yubi_real2sim": "yubi_real2sim needs a bimanual robot with YUBI grippers",
    "abc": "abc (ABC-DiT / ABC-VLA) requires a bimanual YAM profile",
    "airoa0": "airoa0 needs the bimanual YAM with YUBI grippers (YAM_crank_bimanual_yubi)",
    "openpi_handheld": "openpi_handheld needs a handheld gripper pair (a UMI_* profile)",
}


def make_policy(model_type: str, robot, options: PolicyOptions) -> Policy:
    "The registered policy for ``robot``'s family; ``options.parallel`` sets a chunk client's fan-out."
    factory = POLICIES.get((robot.family, model_type))
    if factory is None:
        raise ValueError(REFUSALS.get(model_type, f"unsupported bimanual policy {model_type!r}"))
    policy = factory(robot, options)
    if isinstance(policy, ChunkClient):
        policy.parallel = options.parallel
    return policy
