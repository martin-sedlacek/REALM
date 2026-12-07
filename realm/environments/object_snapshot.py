"""Host construction of DROID object states from an already-owned simulator snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from realm.environments.scoring import Body
from realm.environments.spec import ObjectState
from realm.geometry import transformed_bounds
from realm.sim.frames import aabb_bounds, aabb_centre, articulation_prim_pose, prim_origin, scaled_offset


@dataclass(frozen=True)
class ObjectRows:
    """Every (env, object) of a plan, one row each: env-frame AABB centre, xyzw, corners, joint position."""

    centres: np.ndarray
    quats: np.ndarray
    low: np.ndarray
    high: np.ndarray
    joints: np.ndarray
    has_joint: np.ndarray


def _xyzw_to_wxyz(q):
    q = np.asarray(q, float)
    return np.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def geometry_offsets(points, quats_xyzw) -> tuple:
    """((R, 3) low, (R, 3) high) of box-frame ``points`` (P, 3) turned by each of ``quats_xyzw`` (R, 4), relative to
    the box centre: what an object's world box is made of when its geometry is known (``geometry.transformed_bounds``,
    the shared engine's ``object_aabb``)."""
    bounds = transformed_bounds(np.asarray(points, float), np.zeros((len(quats_xyzw), 3)), _xyzw_to_wxyz(quats_xyzw))
    return bounds[:, 0], bounds[:, 1]


class ObjectStateReader:
    """Compile immutable geometry once per plan; keep returned arrays owned by one frame.

    An object's box is its planned extent turned with the body, unless ``geometry`` gives its points ({(env, name):
    (P, 3) in the spawned prim's frame at spawn scale, ``realm.sim.object_poses.geometry_points``}): then the world
    box of those points, so its bottom is the object's real lowest point (P8 S8: the shared engine's boxes)."""

    def __init__(self, env_objects, geometry=None):
        self.num_envs = len(env_objects)
        self.records = [(i, name, h) for i, objects in enumerate(env_objects) for name, h in objects.items()]
        self.row_of = {(env_i, name): row for row, (env_i, name, _) in enumerate(self.records)}
        size = len(self.records)
        self.centres = np.zeros((size, 3))
        self.quats = np.zeros((size, 4))
        self.low = np.zeros((size, 3))
        self.high = np.zeros((size, 3))
        self.extents = np.zeros((size, 3))
        self.offsets = np.zeros((size, 3))
        has_offset = np.zeros(size, bool)
        dynamic_rows = []
        groups = {}
        self.body_offsets = []
        for row, (env_i, name, h) in enumerate(self.records):
            spec = h.spec
            self.extents[row] = spec.extent if spec.extent is not None else [0., 0., 0.]
            if h.has_view and not spec.fixed_base:
                dynamic_rows.append(row)
                groups.setdefault(h.key, []).append((row, h.inst, env_i))
                offset = spec.native_origin_offset if h.origin_offset is None else h.origin_offset
                if offset is not None:
                    self.offsets[row] = np.asarray(spec.scale, float) * np.asarray(offset, float)
                    has_offset[row] = True
                if h.root_link_offset is not None:   # body off the prim (articulation root link, SimReady Geometry/)
                    self.body_offsets.append((row, h))
            else:
                quat = np.asarray(spec.orientation, float)
                centre = aabb_centre(spec, prim_origin(spec, h.origin_offset), quat, h.origin_offset)
                self.centres[row], self.quats[row] = centre, quat
                self.low[row], self.high[row] = aabb_bounds(centre, self.extents[row], quat)
        self.dynamic_rows = np.array(dynamic_rows, dtype=int)
        self.groups = [(key, *np.asarray(records, dtype=int).T) for key, records in groups.items()]
        self.offset_rows = np.flatnonzero(has_offset)
        self._valid = np.zeros(size, bool)
        self._previous_quats = np.empty((size, 4))
        self._half = np.zeros((size, 3))
        self._rotated_offsets = np.zeros((size, 3))
        self._has_offset = has_offset
        #: row -> (P, 3) the object's points in its box frame (centred on the planned box centre).
        self.geometry = {}
        for (env_i, name), points in (geometry or {}).items():
            if points is None:
                continue
            row = self.row_of[env_i, name]
            _, _, h = self.records[row]
            offset = scaled_offset(h.spec, h.origin_offset)
            self.geometry[row] = np.asarray(points, float) - (0.0 if offset is None else offset)
        self._low_offsets, self._high_offsets = np.zeros((size, 3)), np.zeros((size, 3))
        self._geometry_rows = np.array(sorted(self.geometry), dtype=int)
        for row in sorted(set(self.geometry) - set(dynamic_rows)):
            low, high = geometry_offsets(self.geometry[row], self.quats[row][None])
            self.low[row], self.high[row] = self.centres[row] + low[0], self.centres[row] + high[0]

    def read_arrays(self, asset_pose, asset_joints, origins) -> ObjectRows:
        centres, quats = self.centres.copy(), self.quats.copy()
        low, high = self.low.copy(), self.high.copy()
        if len(self.dynamic_rows):
            for key, rows, instances, env_ids in self.groups:
                pos, quat = asset_pose[key]
                centres[rows] = pos[instances] - origins[env_ids]
                quats[rows] = quat[instances]
            for row, h in self.body_offsets:
                centres[row], quats[row] = articulation_prim_pose(
                    h.spec, centres[row], quats[row], h.root_link_offset)
            ids = self.dynamic_rows
            # Compare bits, including signed zero. Geometry reuse is exact, with no pose tolerance.
            changed = (~self._valid[ids] | np.any(
                quats[ids].view(np.uint64) != self._previous_quats[ids].view(np.uint64), axis=1))
            rows = ids[changed]
            if len(rows):
                rotation = Rotation.from_quat(quats[rows])
                self._half[rows] = (np.abs(rotation.as_matrix()) @ (.5 * self.extents[rows])[..., None])[..., 0]
                self._low_offsets[rows], self._high_offsets[rows] = -self._half[rows], self._half[rows]
                for row in np.intersect1d(rows, self._geometry_rows):
                    low_off, high_off = geometry_offsets(self.geometry[row], quats[row][None])
                    self._low_offsets[row], self._high_offsets[row] = low_off[0], high_off[0]
                for k in np.flatnonzero(self._has_offset[rows]):
                    row = rows[k]
                    # Scalar apply preserves SciPy's rounding order; batch apply can differ by one ULP.
                    self._rotated_offsets[row] = rotation[k].apply(self.offsets[row])
                self._previous_quats[rows] = quats[rows]
                self._valid[rows] = True
            centres[self.offset_rows] += self._rotated_offsets[self.offset_rows]
            low[ids], high[ids] = centres[ids] + self._low_offsets[ids], centres[ids] + self._high_offsets[ids]
        joints, has_joint = np.zeros(len(self.records)), np.zeros(len(self.records), bool)
        for row, (_, _, h) in enumerate(self.records):
            if h.articulated and h.key in asset_joints:
                joints[row], has_joint[row] = float(asset_joints[h.key][h.inst, h.joint_id]), True
        return ObjectRows(centres, quats, low, high, joints, has_joint)

    def read(self, asset_pose, asset_joints, origins):
        """``read_arrays`` as one ``{name: ObjectState}`` per env (row views of the arrays)."""
        return self.states(self.read_arrays(asset_pose, asset_joints, origins))

    def states(self, rows: ObjectRows) -> list:
        "One ``{name: ObjectState}`` per env, row views of ``rows``."
        result = [{} for _ in range(self.num_envs)]
        for row, (env_i, name, h) in enumerate(self.records):
            joint = float(rows.joints[row]) if rows.has_joint[row] else None
            result[env_i][name] = ObjectState(
                name=name, position=rows.centres[row], orientation=rows.quats[row],
                aabb_min=rows.low[row], aabb_max=rows.high[row], joint_pos=joint, joint_limits=h.joint_limits)
        return result

    def body(self, rows: ObjectRows, names: Sequence[str]) -> Body:
        """One task object across the envs, ``names[i]`` being its name in env ``i``."""
        index = np.array([self.row_of[env_i, name] for env_i, name in enumerate(names)], dtype=int)
        limits = [self.records[row][2].joint_limits for row in index]
        jointed = bool(rows.has_joint[index].all())
        return Body(name=names[0], position=rows.centres[index], orientation=rows.quats[index],
                    aabb_min=rows.low[index], aabb_max=rows.high[index],
                    joint_pos=rows.joints[index] if jointed else None,
                    joint_limits=(np.array(limits, float) if jointed and all(lim is not None for lim in limits)
                                  else None))
