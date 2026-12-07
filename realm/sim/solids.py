"""Rigid pill/foam-ball pouring using ordinary PhysX rigid objects."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from realm.sim.arrays import N, T

BALL_RADIUS = .003  # m
BALL_CONTACT_OFFSET = .001  # m
BALL_RGB = (.85, .05, .05)
#: Spacing (m) of the 2 x 2 x n stack the balls start in, inside the source vessel.
BALL_PITCH = .007
#: Where the balls wait before their first reset: below the floor, 1 cm apart.
PARKED_Z, PARKED_DZ = -5, .01


class SolidPour:
    #: Foam-ball pours succeed once any ball lands in the target (REALM pour protocol).
    min_in_target = 1

    def __init__(self, env, source, target, count):
        self.env, self.source, self.target, self.n = env, source, target, count
        self.particles = [env.scene[f"pour_particle_{i}"] for i in range(count)]

    def reset(self, position=None, quat=None):
        pos, rot = self.env.object_pose(self.source)
        source = self.env.objects[self.source]
        offset = np.asarray(source.centre_offset)
        height = source.spec["bounding_box"][2]
        for i, particle in enumerate(self.particles):
            local = offset + np.array([((i % 2) - .5) * BALL_PITCH, ((i // 2) % 2 - .5) * BALL_PITCH,
                                       -height * .25 + (i // 4) * BALL_PITCH])
            world = pos + Rotation.from_quat(rot[:, [1,2,3,0]]).apply(np.tile(local, (len(pos), 1)))
            pose = torch.as_tensor(np.c_[world, np.tile([0,0,0,1], (self.env.num_envs,1))],
                                   device=self.env.device, dtype=torch.float32)
            # Isaac Lab 3.0.0: base_rigid_object.py:185,355. VERIFY-IN-CONTAINER.
            particle.write_root_pose_to_sim_index(root_pose=pose)
            particle.write_root_velocity_to_sim_index(root_velocity=torch.zeros((self.env.num_envs,6), device=self.env.device))

    def counts(self):
        # Isaac Lab 3.0.0: base_rigid_object_data.py:685. VERIFY-IN-CONTAINER: same live pill positions.
        positions = N(torch.stack([T(particle.data.root_pos_w) for particle in self.particles], dim=1))
        counts = []
        for name in (self.target, self.source):
            box = self.env.object_aabb(name)
            inside = ((positions >= box[:, :1]) & (positions <= box[:, 1:])).all(axis=2)
            counts.append(inside.sum(axis=1))
        return tuple(counts)
