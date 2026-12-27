"""Read-only GPU physics diagnostics recorded inside production CUDA graphs (solver_mujoco.py:4157); no state changes."""
from __future__ import annotations

import numpy as np
import warp as wp

from realm.sim.newton.math import monitor_report

#: Fall below the spawn height (m) after which an object is off its support and its speed no peak.
FALL_DEPTH_M = wp.constant(0.10)
#: ``spawn_depth`` / ``spawn_partner`` before any contact (``partner`` -1 is the static world).
NO_DEPTH, NO_PARTNER = -1.0e30, -2


@wp.kernel
def _sample(
    pose: wp.array[wp.transform], velocity: wp.array[wp.spatial_vector],
    objects: wp.array[int], initial_z: wp.array[float], peaks: wp.array[float],
    invalid: wp.array[int], ticks: wp.array[int],
):
    i = wp.tid()
    if i == 0:
        wp.atomic_add(ticks, 0, 1)
    q = wp.transform_get_rotation(pose[i])
    p = wp.transform_get_translation(pose[i])
    finite = wp.isfinite(p[0]) and wp.isfinite(p[1]) and wp.isfinite(p[2])
    for j in range(4):
        finite = finite and wp.isfinite(q[j])
    for j in range(6):
        finite = finite and wp.isfinite(velocity[i][j])
    finite = finite and wp.dot(q, q) > 1.0e-12
    if not finite:
        invalid[i] = 1
    elif objects[i] != 0 and p[2] >= initial_z[i] - FALL_DEPTH_M:
        linear = wp.vec3(velocity[i][0], velocity[i][1], velocity[i][2])
        peaks[i] = wp.max(peaks[i], wp.length(linear))


@wp.kernel
def _spawn_contacts(
    pose: wp.array[wp.transform], shape_body: wp.array[int], count: wp.array[int],
    shape0: wp.array[int], shape1: wp.array[int], point0: wp.array[wp.vec3], point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3], margin0: wp.array[float], margin1: wp.array[float],
    ticks: wp.array[int], depth: wp.array[float], partner: wp.array[int],
):
    """Deepest penetration of every body in the first monitored step's contacts (differentiable_contacts.py:56,89)."""
    i = wp.tid()
    if ticks[0] != 0 or i >= count[0]:
        return
    a = shape_body[shape0[i]]
    b = shape_body[shape1[i]]
    pa = point0[i]
    pb = point1[i]
    if a >= 0:
        pa = wp.transform_point(pose[a], pa)
    if b >= 0:
        pb = wp.transform_point(pose[b], pb)
    d = wp.dot(normal[i], pa - pb) + margin0[i] + margin1[i]
    if a >= 0:
        if wp.atomic_max(depth, a, d) < d:
            partner[a] = b
    if b >= 0:
        if wp.atomic_max(depth, b, d) < d:
            partner[b] = a


class NewtonMonitor:
    """Attach after model construction, before reset/first CUDA capture; restore before closing."""

    def __init__(self, model, solver):
        self.model, self.solver = model, solver
        self.original = solver.step
        self.labels = list(model.body_label)
        # Every body, robot included, still gets the finite / quaternion gate.
        objects = np.array(["/Robot" not in str(name) for name in self.labels], dtype=np.int32)
        self.objects = wp.array(objects, dtype=int, device=model.device)
        self.initial_z = wp.array(model.body_q.numpy()[:, 2], dtype=float, device=model.device)
        self.peaks = wp.zeros(model.body_count, dtype=float, device=model.device)
        self.invalid = wp.zeros(model.body_count, dtype=int, device=model.device)
        self.ticks = wp.zeros(1, dtype=int, device=model.device)
        # Contacts the bodies are written into: attach before the reset whose poses are to be checked.
        self.spawn_depth = wp.full(model.body_count, NO_DEPTH, dtype=float, device=model.device)
        self.spawn_partner = wp.full(model.body_count, NO_PARTNER, dtype=int, device=model.device)
        # Clamp ticks per DOF; kept after close because captured graphs hold its address.
        self.velocity_clamps = wp.zeros(model.joint_dof_count, dtype=wp.int32, device=model.device)
        solver.realm_velocity_clamps = self.velocity_clamps

        def step(state_in, state_out, *args, **kwargs):
            contacts = args[1] if len(args) > 1 else kwargs.get("contacts")
            if contacts is not None:
                wp.launch(_spawn_contacts, contacts.rigid_contact_max,
                          inputs=[state_in.body_q, model.shape_body, contacts.rigid_contact_count,
                                  contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                                  contacts.rigid_contact_point0, contacts.rigid_contact_point1,
                                  contacts.rigid_contact_normal, contacts.rigid_contact_margin0,
                                  contacts.rigid_contact_margin1, self.ticks, self.spawn_depth,
                                  self.spawn_partner], device=model.device)
            result = self.original(state_in, state_out, *args, **kwargs)
            wp.launch(_sample, model.body_count,
                      inputs=[state_out.body_q, state_out.body_qd, self.objects, self.initial_z,
                              self.peaks, self.invalid, self.ticks], device=model.device)
            return result

        solver.step = step

    def result(self):
        "The verdict (``realm.sim.newton.math.monitor_report``) from the read-back counters."
        return monitor_report(self.ticks.numpy()[0], self.labels, self.peaks.numpy(), self.invalid.numpy(),
                              self.spawn_depth.numpy(), self.spawn_partner.numpy(), self.velocity_clamps.numpy(),
                              self.model.joint_qd_start.numpy(), self.model.joint_label,
                              self.model.joint_velocity_limit.numpy())

    def close(self):
        self.solver.step = self.original
