"""Host-only policy wire conventions, independent of transports and simulator imports."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PolicyConvention:
    state_gripper: str
    action_gripper: str
    image_keys: tuple = ()


#: Square input size (px) of openpi's image encoders; views are letterboxed to it.
OPENPI_IMAGE_SIZE = 224
#: UnifoLM's normalisation statistics (the dataset its G1 checkpoint was trained on).
DEFAULT_UNNORM_KEY = "g1_stack_block"

# DROID-trained checkpoints (openpi, GR00T, GR00T_N16, dreamzero) read and write the DROID gripper
# position: 1 = closed in the state and in the action. molmoact is the exception: its action 1 means open.
DROID_CONVENTIONS = {
    name: PolicyConvention("closure", "closure")
    for name in ("openpi", "GR00T", "GR00T_N16", "dreamzero")
}
# The debug adapter holds the pose and answers 1 to keep the gripper open.
DROID_CONVENTIONS["debug"] = PolicyConvention("closure", "opening")
DROID_CONVENTIONS["molmoact"] = PolicyConvention("closure", "opening")

SHARED_CONVENTIONS = {
    "debug": PolicyConvention("opening", "opening"),
    "openpi_g1": PolicyConvention("opening", "opening", (
        "observation/image_high", "observation/image_left_wrist", "observation/image_right_wrist")),
    "openpi_yam": PolicyConvention("opening", "opening", ("top", "left", "right")),
    "abc": PolicyConvention("opening", "opening", ("top", "left", "right")),
    "yamlab": PolicyConvention("finger_m", "finger_m", (
        "observation.images.top_rgb", "observation.images.left_rgb", "observation.images.right_rgb")),
    "lbm": PolicyConvention("opening", "opening"),
    "yubi_real2sim": PolicyConvention("opening", "opening", ("observation.image.left", "observation.image.right")),
    "unifolm": PolicyConvention("dex1_0_to_4.5", "dex1_0_to_4.5"),
}


def policy_convention(model_type, family="droid"):
    choices = DROID_CONVENTIONS if family == "droid" else SHARED_CONVENTIONS
    if family != "droid" and model_type == "openpi":
        model_type = "openpi_yam" if family == "yam" else "openpi_g1"
    try:
        return choices[model_type]
    except KeyError:
        raise NotImplementedError(f"no policy convention for {family}/{model_type}") from None


GRIPPER_OPEN_ABOVE_HALF = tuple(name for name, p in DROID_CONVENTIONS.items() if p.action_gripper == "opening")
GRIPPER_OPEN_BELOW_HALF = tuple(name for name, p in DROID_CONVENTIONS.items() if p.action_gripper == "closure")
