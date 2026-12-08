"""V-LIGHT: one log-uniform brightness, then one colour temperature (uniform in mired), on every light."""
from __future__ import annotations

import numpy as np

from realm.common import plan_math as pm
from realm.config.shared import LIGHT_SCALE_RANGE, LIGHT_TEMPERATURE_RANGE_K


def blackbody_rgb(kelvin: float) -> list:
    """RGB of a blackbody at ``kelvin`` (1000-40000 K), largest channel 1 (Tanner Helland's CIE 1964 fit)."""
    t = float(np.clip(kelvin, 1000.0, 40000.0)) / 100.0
    if t <= 66.0:
        red = 255.0
        green = 99.4708025861 * pm.log(t) - 161.1195681661
        blue = 0.0 if t <= 19.0 else 138.5177312231 * pm.log(t - 10.0) - 305.0447927307
    else:
        red = 329.698727446 * pm.power(t - 60.0, -0.1332047592)
        green = 288.1221695283 * pm.power(t - 60.0, -0.0755148492)
        blue = 255.0
    rgb = np.clip([red, green, blue], 0.0, 255.0)
    return [float(v) for v in rgb / rgb.max()]


def draw_light(rng) -> dict:
    """The V-LIGHT draw both engines record: ``scale`` then ``kelvin`` (two uniform draws)."""
    scale = pm.exp(rng.uniform(pm.log(LIGHT_SCALE_RANGE[0]), pm.log(LIGHT_SCALE_RANGE[1])))
    lo, hi = (1e6 / k for k in LIGHT_TEMPERATURE_RANGE_K)
    kelvin = float(1e6 / rng.uniform(hi, lo))
    return {"scale": scale, "kelvin": kelvin, "color": blackbody_rgb(kelvin)}


def v_light(spec, rng, ctx) -> None:
    light = draw_light(rng)
    if not spec.lights:
        raise RuntimeError("V-LIGHT found no LightSpec on the stage -- the scene would be unperturbed")
    for entry in spec.lights:
        entry.intensity = float(entry.intensity) * light["scale"]
        entry.color = list(light["color"])
    spec.extras["light"] = dict(scale=light["scale"], kelvin=light["kelvin"], color=list(light["color"]))
    spec.notes.append(f"V-LIGHT: intensity x{light['scale']:.2f} colour {light['kelvin']:.0f} K "
                      f"{[round(c, 3) for c in light['color']]}")
