"""PhysX heterogeneous waves: a source whose only target env is its own is parsed from USD, not replicated
onto itself (realm/sim/scene_plan.py, realm/sim/physx_worlds.py). Host-side selection only; the two-bodies defect and the fix are
measured on a GPU (support_probe, REALM_PHYSX_SELF_COPY=1 for Isaac Lab's behaviour)."""

from __future__ import annotations

import numpy as np

from realm.sim.scene_plan import split_self_copies

TEMPLATE = "/World/envs/env_{}"
ENV_IDS = np.arange(8)


def copy(name, source_env, worlds):
    return ((f"/World/envs/env_{source_env}/{name}", f"{TEMPLATE}/{name}"), np.asarray(worlds, dtype=np.int64))


def names(copies):
    return [src.rsplit("/", 1)[-1] for (src, _), _ in copies]


def test_a_single_env_variant_is_not_replicated_onto_itself():
    robot = copy("Robot", 0, range(8))                    # every env: a real replication
    v3 = copy("distractor_2__v3", 3, [3])                 # env 3 only, authored in env 3
    v0 = copy("distractor_0__v0", 0, [0])                 # env 0 only: the same defect in the first env
    shared = copy("distractor_1__v4", 4, [4, 5])          # two envs: env 5 is a real copy
    copied, own = split_self_copies([robot, v3, v0, shared], ENV_IDS)
    assert names(own) == ["distractor_2__v3", "distractor_0__v0"]
    assert names(copied) == ["Robot", "distractor_1__v4"]


def test_a_single_target_in_another_env_is_a_real_copy():
    moved = copy("mug__v1", 0, [1])                       # authored in env 0, used in env 1 only
    copied, own = split_self_copies([moved], ENV_IDS)
    assert names(copied) == ["mug__v1"] and own == []


def test_homogeneous_wave_is_untouched():
    wave = [copy("Robot", 0, range(8)), copy("mug", 0, range(8)), copy("table", 0, range(8))]
    copied, own = split_self_copies(wave, ENV_IDS)
    assert own == [] and names(copied) == ["Robot", "mug", "table"]


def test_world_indices_map_through_env_ids_and_unused_sources_stay():
    env_ids = np.asarray([10, 11, 12])                    # world index -> env id
    own_env = (("/World/envs/env_12/cup__v2", f"{TEMPLATE}/cup__v2"), np.asarray([2]))
    unused = (("/World/envs/env_0/spare", f"{TEMPLATE}/spare"), np.asarray([-1]))   # Isaac Lab skips it
    empty = (("/World/envs/env_0/none", f"{TEMPLATE}/none"), np.asarray([], dtype=np.int64))
    copied, own = split_self_copies([own_env, unused, empty], env_ids)
    assert names(own) == ["cup__v2"] and names(copied) == ["spare", "none"]
