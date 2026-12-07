"""The arm and hand contact readers of the shared scene: Newton partner reorder, self / environment flags."""

from __future__ import annotations

import torch

from realm.config.shared import COLLISION_FORCE_EPS
from realm.sim.arrays import N, T


def reorder_partners(matrix, order):
    "(..., F_newton, 3) -> (..., len(order), 3) in configured order; -1 columns are zero."
    return PartnerOrder(order, matrix.device)(matrix)


class PartnerOrder:
    """Scene-owned device indices; constructing them is not part of a contact read."""

    def __init__(self, order, device):
        self.size = len(order)
        self.identity = list(order) == list(range(self.size))
        self.index = torch.tensor([max(k, 0) for k in order], device=device, dtype=torch.long)
        self.missing = torch.tensor([i for i, k in enumerate(order) if k < 0], device=device, dtype=torch.long)

    def __call__(self, matrix):
        if self.identity and matrix.shape[-2] == self.size:
            return matrix
        if not matrix.shape[-2]:
            return matrix.new_zeros((*matrix.shape[:-2], self.size, matrix.shape[-1]))
        result = matrix.index_select(-2, self.index)
        if self.missing.numel():
            result.index_fill_(-2, self.missing, 0)
        return result


class ContactForces:
    "A contact sensor's (N, S, F, 3) normal force matrix with partner columns in configured order."

    def __init__(self, scene, orders):
        "``orders``: {sensor key: :class:`PartnerOrder`} (Newton); a sensor without one reads as configured."
        self.scene, self.orders = scene, orders

    def __call__(self, key):
        matrix = T(self.scene[key].data.normal_force_matrix_w)
        order = self.orders.get(key)
        return matrix if order is None else order(matrix)


class CollisionMonitor:
    def __init__(self, scene, keys, mask, robot_columns, forces=None, *, environment_columns=None):
        self.sensors = [scene[key] for key in keys]
        self.keys = list(keys)
        # forces(key) -> (N, S, F, 3) in configured partner order (SharedReader.contact_forces).
        self._forces = forces or (lambda key: T(scene[key].data.normal_force_matrix_w))
        device = T(self.sensors[0].data.normal_force_matrix_w).device
        self.mask = torch.as_tensor(mask, device=device)
        self.robot_columns = robot_columns
        self.environment_columns = environment_columns

    def flags(self):
        "(self, environment) contact flags, (N,) bool each."
        self_flags, env_flags, _ = self.read()
        return self_flags, env_flags

    def read(self):
        """(self flags, environment flags, (N,) environment force [N]): the largest force on a robot link from
        anything but the robot and the task objects, what the environment flag thresholds."""
        vectors = torch.stack([self._forces(key)[:, 0] for key in self.keys], dim=1)
        force = torch.linalg.vector_norm(vectors, dim=-1)
        self_force = (force[:, :, :self.robot_columns] * self.mask).amax(dim=(1, 2))
        end = None if self.environment_columns is None else self.robot_columns + self.environment_columns
        env_force = force[:, :, self.robot_columns:end].amax(dim=(1, 2))
        if self.environment_columns is not None:
            # Isaac Lab 3.0.0 isaaclab_newton/sensors/contact_sensor/contact_sensor.py:392: total_force includes
            # static contacts before counterpart filtering, so the unexplained force is static-obstacle contact.
            # VERIFY-IN-CONTAINER: arm/table positive and intended-object negative cases.
            total = torch.stack([T(sensor.data.net_normal_forces_w)[:, 0]
                                 for sensor in self.sensors], dim=1)
            residual = torch.linalg.vector_norm(total - vectors.sum(dim=2), dim=-1).amax(dim=1)
            env_force = torch.maximum(env_force, residual)
        # one device -> host copy of both forces; the flags compare in the forces' own precision, as on the device
        forces = N(torch.stack((self_force, env_force), dim=1))
        flags = forces > forces.dtype.type(COLLISION_FORCE_EPS)
        return flags[:, 0], flags[:, 1], forces[:, 1]
