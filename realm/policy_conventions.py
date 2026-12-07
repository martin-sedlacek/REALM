"""Host-only policy wire conventions, independent of transports and simulator imports."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyConvention:
    state_gripper: str
    action_gripper: str


#: Square input size (px) of openpi's image encoders; views are letterboxed to it.
OPENPI_IMAGE_SIZE = 224

# DROID-trained checkpoints (openpi, GR00T, GR00T_N16, dreamzero) read and write the DROID gripper
# position: 1 = closed in the state and in the action. molmoact is the exception: its action 1 means open.
DROID_CONVENTIONS = {
    name: PolicyConvention("closure", "closure")
    for name in ("openpi", "GR00T", "GR00T_N16", "dreamzero")
}
# The debug adapter holds the pose and answers 1 to keep the gripper open.
DROID_CONVENTIONS["debug"] = PolicyConvention("closure", "opening")
DROID_CONVENTIONS["molmoact"] = PolicyConvention("closure", "opening")


def policy_convention(model_type):
    try:
        return DROID_CONVENTIONS[model_type]
    except KeyError:
        raise NotImplementedError(f"no policy convention for {model_type}") from None


GRIPPER_OPEN_ABOVE_HALF = tuple(name for name, p in DROID_CONVENTIONS.items() if p.action_gripper == "opening")
GRIPPER_OPEN_BELOW_HALF = tuple(name for name, p in DROID_CONVENTIONS.items() if p.action_gripper == "closure")
