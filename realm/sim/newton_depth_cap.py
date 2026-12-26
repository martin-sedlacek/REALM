"""Bounded penetration recovery for Newton contacts: cap the depth the solver sees (PhysX: maxDepenetrationVelocity)."""
from __future__ import annotations

from realm.sim import newton_access
import warp as wp

from realm.config.engine import DEPTH_CAP


@wp.kernel(enable_backward=False)
def cap_contact_depth(  # a port of realm.sim.newton_math.cap_contact_depth
    count: wp.array(dtype=int),
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    point0: wp.array(dtype=wp.vec3),
    point1: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    margin0: wp.array(dtype=float),
    margin1: wp.array(dtype=float),
    shape_margin: wp.array(dtype=float),
    shape_body: wp.array(dtype=int),
    body_q: wp.array(dtype=wp.transform),
    cap: float,
):
    tid = wp.tid()
    if tid >= count[0]:
        return
    s0 = shape0[tid]
    s1 = shape1[tid]
    if s0 < 0 or s1 < 0:
        return
    x0 = wp.transform_identity()
    x1 = wp.transform_identity()
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    if b0 >= 0:
        x0 = body_q[b0]
    if b1 >= 0:
        x1 = body_q[b1]
    n = normal[tid]
    w0 = wp.transform_point(x0, point0[tid])
    w1 = wp.transform_point(x1, point1[tid])
    # Newton -> MuJoCo separation (solver_mujoco kernels.py contact_surface_separation): along n, less radii.
    radii = (margin0[tid] - shape_margin[s0]) + (margin1[tid] - shape_margin[s1])
    separation = wp.dot(n, w1 - w0) - radii
    if separation < -cap:
        moved = w1 + n * (-cap - separation)
        point1[tid] = wp.transform_point(wp.transform_inverse(x1), moved)


def _make_callback(cap: float):
    def callback(state):
        contacts = newton_access.contacts()
        model = newton_access.model()
        if contacts is None or model is None or contacts.rigid_contact_max == 0:
            return
        wp.launch(cap_contact_depth, dim=contacts.rigid_contact_max, device=model.device, inputs=[
            contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
            contacts.rigid_contact_point0, contacts.rigid_contact_point1, contacts.rigid_contact_normal,
            contacts.rigid_contact_margin0, contacts.rigid_contact_margin1, model.shape_margin,
            model.shape_body, state.body_q, float(cap)])

    callback._realm_depth_cap = True
    return callback


def install_newton_depth_cap() -> None:
    """Register :data:`DEPTH_CAP` before every solver initialisation (before CUDA graph capture), once per process."""

    def register() -> None:
        if not any(getattr(c, "_realm_depth_cap", False) for c in newton_access.state_force_callbacks()):
            newton_access.add_state_force_callback(_make_callback(DEPTH_CAP))

    newton_access.run_before_solver_init("depth_cap", register)
