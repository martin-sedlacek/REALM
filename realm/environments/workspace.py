"""Conservative hand-workspace sampling envelopes (full footprint, not centre) for the twins' VB-POSE plans."""
from __future__ import annotations


#: (robot family, hands) -> (x_min, x_max, half width in y) in front of the torso.
SHARED_WORKSPACES = {
    ("g1", 1): (0.22, 0.48, 0.32), ("g1", 2): (0.22, 0.48, 0.32),
    ("yam", 1): (0.10, 0.62, 0.30), ("yam", 2): (0.10, 0.62, 0.55),
}


def _envelope(robot, x0, x1, y, dx=0.0, dy=0.0):
    return dict(robot=robot, frame="source_env", x_min=x0 + dx, x_max=x1 + dx, y_min=-y + dy, y_max=y + dy)


def shared_workspace(robot, translation):
    # a robot whose reach no arm bounds states its envelope itself (``twin_workspace``)
    bounds = getattr(robot, "twin_workspace", None) or SHARED_WORKSPACES.get(
        (robot.family, 1 if len(robot.sides) == 1 else 2))
    if bounds is None:
        raise NotImplementedError(f"no twin workspace for {robot.key}")
    torso = robot.torso_in_base()[:3, 3]
    dx, dy = float(torso[0] - translation[0]), float(torso[1] - translation[1])
    return _envelope(robot.key, *bounds, dx, dy)
