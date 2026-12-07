"Scene constants: the studio look rooms and DROID use."

from __future__ import annotations


# The studio look: light intensities before a room's light_scale; the key light's rotation is wxyz.
STUDIO_DOME = dict(intensity=700.0, color=(0.97, 0.97, 1.0))
STUDIO_KEY = dict(intensity=1500.0, angle=12.0, color=(1.0, 0.97, 0.92))
STUDIO_KEY_QUAT_WXYZ = (0.9763, 0.1531, 0.1531, 0.0)
STUDIO_FLOOR = dict(diffuse_color=(0.42, 0.41, 0.40), roughness=0.85)
STUDIO_TABLE = dict(diffuse_color=(0.62, 0.47, 0.33), roughness=0.6)
