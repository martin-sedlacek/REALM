"""B-HOBJ: six log-uniform physics factors of the main object from ONE draw, in PHYSICS_KEYS order."""
from __future__ import annotations

from realm.common import plan_math as pm
from realm.config.shared import MASS_CLIP_KG

PHYSICS_KEYS = ("mass_scale", "max_velocity_scale", "max_effort_scale",
                "stiffness_scale", "damping_scale", "friction_scale")


def draw_physics_factors(rng) -> dict:
    """The B-HOBJ draw both engines record: one ``uniform(-1, 1, 6)``, exponentiated, keyed by PHYSICS_KEYS."""
    factors = pm.exp(rng.uniform(-1, 1, size=(6,))).tolist()
    return dict(zip(PHYSICS_KEYS, factors))


def b_hobj(spec, rng, ctx) -> None:
    factors = draw_physics_factors(rng)
    main = spec.main_object()
    main.physics.update(factors)
    main.physics["mass_clip_kg"] = MASS_CLIP_KG
    spec.notes.append("B-HOBJ: " + " ".join(f"{k}={v:.3f}" for k, v in factors.items()))
