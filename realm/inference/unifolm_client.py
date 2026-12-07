"""UnifoLM-WMA on the Dex1-1 G1: end-effector pose chunks over HTTP, solved to joints by casadi IK.

Wire state per env: each hand's xyz + 6D rotation (left, right), the two gripper widths (right, left; 0 closed,
GRIPPER_FULL_OPEN open) and the waist; an action row has the same layout without the waist. The wire protocol is
``realm_policy_clients.unifolm`` (packages/realm-policy-clients)."""

from __future__ import annotations

import numpy as np

from realm.config.knobs import ClientSettings
from realm.geometry import from_rot6, rot6, transform
from realm.inference.chunks import queue_steps_to_query
from realm.inference.unitree_ik import G1DualArmIK, WeightedMovingFilter
from realm.inference.utils import split_bimanual_state
from realm.policy_conventions import DEFAULT_UNNORM_KEY

GRIPPER_FULL_OPEN = 4.5
CHUNK = 25
#: Action row: two hand poses (xyz + 6D) and the two gripper widths.
ACTION_WIDTH = 20
#: Canonical action row: [left arm 7, left gripper, right arm 7, right gripper].
ACTION_DIM = 16
#: A canonical state of this width carries the waist yaw as its last column.
WAIST_STATE_DIM = 17
#: The wire state's waist (yaw, pitch, height) when the state carries none.
WAIST = (0.0, -0.015, 0.19)


def _pose(xyz, rotation6):
    return transform(from_rot6(rotation6), xyz)


class UnifoLMClient:
    def __init__(
        self,
        host="localhost",
        port=8777,
        horizon=CHUNK,
        num_envs=1,
        unnorm_key=DEFAULT_UNNORM_KEY,
        timeout=120,
        model="g1s",
        settings: ClientSettings = ClientSettings(),
    ):
        from realm_policy_clients.unifolm import UnifoLMTransport

        self.transport = UnifoLMTransport(host, port, timeout)
        self.horizon, self.unnorm_key = horizon, unnorm_key
        self.waist = np.asarray(WAIST, np.float32)
        self.dump = settings.unifolm_dump
        self._dump = []
        self.ik = G1DualArmIK(model=model)
        self.queues = [[] for _ in range(num_envs)]
        self.filters = [WeightedMovingFilter() for _ in range(num_envs)]
        self.ik_fail = 0
        self.ik_calls = 0
        self._active = None

    def reset(self):
        self.queues = [[] for _ in self.queues]
        self._active = None
        for f in self.filters:
            f.reset()

    def close(self):
        pass

    def steps_to_query(self, active=None):
        "Actions left in the shortest active queue plus one; ``active`` defaults to the last :meth:`act` mask."
        return queue_steps_to_query(self.queues, self._active if active is None else active)

    @staticmethod
    def _arms(s):
        "(arm joints [left 7, right 7], gripper openings [left, right], 1 = open) of a canonical state."
        return split_bimanual_state(np.asarray(s, float), 7)

    def state(self, s):
        q, opening = self._arms(s)
        Tl, Tr = self.ik.fk(q)
        g = GRIPPER_FULL_OPEN * np.clip(opening[::-1], 0.0, 1.0)  # right, left
        waist = self.waist.copy()
        if len(s) == WAIST_STATE_DIM:
            waist[0] = s[-1]
        return np.concatenate([Tl[:3, 3], rot6(Tl[:3, :3]), Tr[:3, 3], rot6(Tr[:3, :3]), g, waist]).astype(np.float32)

    def query(self, i, obs, prompt):
        ob = {
            "full_image": np.asarray(obs["images"]["head_left"][i], np.uint8),
            "left_wrist": np.asarray(obs["images"]["left_wrist"][i], np.uint8),
            "right_wrist": np.asarray(obs["images"]["right_wrist"][i], np.uint8),
            "instruction": prompt,
            "state": self.state(obs["state"][i]),
            "task_name": self.unnorm_key,
        }
        a = self.transport.act([ob])
        assert a.ndim == 2 and a.shape[1] >= ACTION_WIDTH, a.shape
        if self.dump and i == 0:
            self._dump_query(self.dump, ob, a)
        return list(a[: self.horizon])

    def _dump_query(self, path, ob, chunk):
        "Diagnostics (UNIFOLM_DUMP): append env 0's state, chunk and half-size images to the dump at ``path``."
        self._dump.append({"state": ob["state"], "chunk": chunk, "head": ob["full_image"][::2, ::2],
                           "lw": ob["left_wrist"][::2, ::2], "rw": ob["right_wrist"][::2, ::2]})
        np.save(path, np.array(self._dump, dtype=object), allow_pickle=True)

    def act(self, obs, prompt=None, *, active=None, hold=None):
        "(num_envs, 16) joint + gripper targets (17 with the waist held); an env not ``active`` gets ``hold``."
        self._active = active
        prompts = obs["prompt"] if prompt is None else [prompt] * len(self.queues)
        out = []
        for i, q in enumerate(self.queues):
            if active is not None and not active[i]:
                out.append(np.asarray(hold[i], float)[:ACTION_DIM])
                continue
            if not q:
                q.extend(self.query(i, obs, prompts[i]))
            a = q.pop(0)
            q_now, _ = self._arms(obs["state"][i])
            sol, ok = self.ik.solve(_pose(a[0:3], a[3:9]), _pose(a[9:12], a[12:18]), q_now)
            self.ik_calls += 1
            self.ik_fail += not ok
            sol = self.filters[i](sol)
            g_right, g_left = np.clip(np.asarray(a[18:20], float) / GRIPPER_FULL_OPEN, 0.0, 1.0)
            out.append(np.r_[sol[:7], g_left, sol[7:], g_right])
        actions = np.stack(out)
        if obs["state"].shape[1] == WAIST_STATE_DIM:   # hold the waist where it is
            return np.c_[actions, obs["state"][:, -1]]
        return actions
