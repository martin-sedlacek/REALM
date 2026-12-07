"""The plan's layout rules in the one order ``legalize`` applies them; no draw, and the order is part of the plan."""
from __future__ import annotations

from typing import Callable, NamedTuple

from realm.environments import view_setup
from realm.environments.legalize import clear_robot, keep_authored_on_support, separate_light_bodies, separate_solids
from realm.environments.rest_poses import rest_authored, settle_rests

AUTHORED, PERTURBED = "authored", "perturbed"


class LayoutRule(NamedTuple):
    name: str
    stages: tuple[str, ...]
    apply: Callable          # (spec, robot_boxes) -> what the rule moved / turned


def _clear_robot(spec, robot_boxes):
    if robot_boxes is None:            # the plan's own DROID arm
        robot_boxes = view_setup.droid_robot_boxes(spec.robot)
    return clear_robot(spec, robot_boxes)


LAYOUT_RULES = (
    # the twin authors extent boxes at rest: rest the planned boxes (the delivered collider's bound) there instead
    LayoutRule("collider_rest", (AUTHORED,), lambda spec, boxes: rest_authored(spec)),
    # authored objects past the support's edge onto the usable top; the layout's own overlaps stay
    LayoutRule("support", (AUTHORED,), lambda spec, boxes: keep_authored_on_support(spec)),
    # once, on the final layout: a swap inherits the AUTHORED orientation, never a turn made for another shape
    LayoutRule("rest_poses", (PERTURBED,), lambda spec, boxes: settle_rests(spec)),
    # perturbed layout too: a swapped or rescaled object keeps the box crossings of the one it replaced
    LayoutRule("solids", (AUTHORED, PERTURBED), lambda spec, boxes: separate_solids(spec)),
    LayoutRule("light_bodies", (AUTHORED, PERTURBED), lambda spec, boxes: separate_light_bodies(spec)),
    LayoutRule("robot", (PERTURBED,), _clear_robot),
)


def legalize(spec, stage: str, robot_boxes=None) -> dict:
    """Apply ``stage``'s ``LAYOUT_RULES`` to ``spec`` in order; ``{rule: result}``; ``PlacementError`` propagates."""
    if stage not in (AUTHORED, PERTURBED):
        raise ValueError(f"layout stage {stage!r} is not {AUTHORED!r} or {PERTURBED!r}")
    return {rule.name: rule.apply(spec, robot_boxes) for rule in LAYOUT_RULES if stage in rule.stages}
