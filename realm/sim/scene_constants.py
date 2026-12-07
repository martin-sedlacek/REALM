"Scene constants: the shared engine's table, look and default object box; the studio look rooms and DROID use too."

from __future__ import annotations

import math

TABLE_SIZE = (0.80, 1.40, 0.04)  # depth (x), width (y), thickness
LOOK_ARM_RGB = (0.62, 0.63, 0.65)
LOOK_TABLE_RGB = (0.66, 0.63, 0.58)
TABLE_FRONT_IN_TORSO = 0.12  # the table's front edge, metres ahead of the torso
#: Box (m) of a task object whose spec gives no bounding_box.
DEFAULT_OBJECT_BOX = (0.05, 0.05, 0.05)

# The studio look: light intensities before a room's light_scale; the key light's rotation is wxyz.
STUDIO_DOME = dict(intensity=700.0, color=(0.97, 0.97, 1.0))
STUDIO_KEY = dict(intensity=1500.0, angle=12.0, color=(1.0, 0.97, 0.92))
STUDIO_KEY_QUAT_WXYZ = (0.9763, 0.1531, 0.1531, 0.0)
STUDIO_FLOOR = dict(diffuse_color=(0.42, 0.41, 0.40), roughness=0.85)
STUDIO_TABLE = dict(diffuse_color=(0.62, 0.47, 0.33), roughness=0.6)

# BIMAN_LOOK=abc_sim, a diagnostic and never a default: the scene drawn the way abc_sim renders its cell
# (amazon-far/abc abc_sim/models/yam_*_scene.xml), to measure what appearance alone does to an ABC policy. Colours are
# the linear values of abc_sim's display rgba: its play table 0.97, its arm material "black" 0.30.
ABC_SIM_LOOK = "abc_sim"
ABC_SIM_TABLE_RGB = (0.9331, 0.9331, 0.9331)
ABC_SIM_ARM_RGB = (0.0732, 0.0732, 0.0732)
#: abc_sim's lights: the headlight's ambient 0.4 as an even dome (its radiance L lights an open upward surface as
#: pi * L), its one directional light (diffuse 0.3, straight down) a distant light of illuminance pi * L * 0.3 / 0.4,
#: at the sun's angle (hard shadows). The dome keeps the studio dome's level.
ABC_SIM_DOME_INTENSITY = 700.0
ABC_SIM_KEY = dict(intensity=ABC_SIM_DOME_INTENSITY * math.pi * 0.3 / 0.4, angle=0.53)


def table_rgb(scene, look):
    """The table top's linear RGB: abc_sim's white under ``BIMAN_LOOK=abc_sim``, else the task's ``scene.table_rgba``,
    else the look's (``real``: LOOK_TABLE_RGB, else the studio table)."""
    if look == ABC_SIM_LOOK:
        return ABC_SIM_TABLE_RGB
    default = LOOK_TABLE_RGB if look == "real" else STUDIO_TABLE["diffuse_color"]
    return tuple(float(v) for v in (scene or {}).get("table_rgba", default)[:3])
