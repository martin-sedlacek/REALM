"""Extract the YAM reset hand positions from its USD joint frames; CPU-only."""

from __future__ import annotations

import hashlib
import json

STOCK_HANDS = ("left_finger", "right_finger", "link_6")


def hand_positions(path, positions, links=STOCK_HANDS):
    from realm.assets.usd_kinematics import link_poses

    poses = link_poses(path, positions)
    return [poses[link][:3, 3].tolist() for link in links]


def snapshot_inputs(model):
    "(single-arm USD path, joint positions at the home pose with open fingers, hand links) of a variant."
    from realm.robots.grippers import GRIPPERS
    from realm.robots.yam import ASSETS, config

    variant = config()["variants"][model]
    positions = dict(zip((f"joint{i}" for i in range(1, 7)), variant["home"]))
    gripper = GRIPPERS.get(variant.get("gripper"))
    if gripper is None:
        positions.update(zip(("left_finger_joint", "right_finger_joint"), variant["finger_open"]))
        return ASSETS / f"{variant.get('asset', model)}.usd", positions, STOCK_HANDS
    positions.update(zip(gripper.joints(), gripper.open_positions))
    return gripper.usd_path(ASSETS / f"{variant['arm']}.usd"), positions, gripper.links()


def main():
    from realm.robots.yam import ASSETS, config

    result = {}
    for model, variant in config()["variants"].items():
        path, positions, links = snapshot_inputs(model)
        result[model] = dict(
            sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
            home=variant["home"],
            hands=hand_positions(path, positions, links),
        )
    (ASSETS / "planning.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
