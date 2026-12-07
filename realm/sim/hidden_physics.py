"""B-HOBJ on the simulator, both engines: absolute values from the post-build baseline, so resets do not compound."""
from __future__ import annotations

import numpy as np

from realm.config.shared import MASS_CLIP_KG
from realm.sim.arrays import T

#: (asset.data attribute, plan factor, ``write_joint_<method>_to_sim_index``, its keyword).
#: Isaac Lab 3.0.0 base_articulation.py:1109,1425,1494,1593.
JOINT_FACTORS = (
    ("joint_stiffness", "stiffness_scale", "stiffness", "stiffness"),
    ("joint_damping", "damping_scale", "damping", "damping"),
    ("joint_friction_coeff", "friction_scale", "friction_coefficient", "joint_friction_coeff"),
    ("joint_effort_limits", "max_effort_scale", "effort_limit", "limits"),
    ("joint_vel_limits", "max_velocity_scale", "velocity_limit", "limits"),
)
_TINY_KG = 1e-12


def _copy(x):
    return x.clone() if hasattr(x, "clone") else x.copy()


def _column(values, like):
    "Per-instance ``values`` as a column that broadcasts over ``like`` (instances, bodies or joints)."
    if hasattr(like, "new_tensor"):
        return like.new_tensor(values).reshape(-1, 1)
    return np.asarray(values, dtype=like.dtype).reshape(-1, 1)


def capture(asset, articulated: bool = False) -> dict:
    """The built mass (and joint) properties of ``asset``, copied: the baseline. Call once after build, before any write."""
    data = asset.data
    baseline = {"mass": _copy(T(data.body_mass)), "inertia": _copy(T(data.body_inertia))}
    if articulated:
        for attribute, _, _, _ in JOINT_FACTORS:
            baseline[attribute] = _copy(T(getattr(data, attribute)))
    return baseline


def scaled_mass_properties(base_mass, base_inertia, mass_scale, mass_clip_kg):
    """(mass, inertia) under per-instance ``mass_scale``, clipped per body at ``mass_clip_kg``; inertia by the mass ratio."""
    mass = (base_mass * _column(mass_scale, base_mass)).clip(max=_column(mass_clip_kg, base_mass))
    ratio = mass / base_mass.clip(min=_TINY_KG)
    return mass, base_inertia * ratio[..., None]


def apply(asset, baseline: dict, ids, factors, joint_ids=None) -> None:
    """Write B-HOBJ ``factors`` (one dict per instance in ``ids``) as absolute values from ``baseline``; absent ones kept."""
    ids = [int(i) for i in ids]

    def carrying(key):
        pairs = [(i, f) for i, f in zip(ids, factors) if key in f]
        return [i for i, _ in pairs], [f for _, f in pairs]

    sel, rows = carrying("mass_scale")
    if sel:
        mass, inertia = scaled_mass_properties(
            baseline["mass"][sel], baseline["inertia"][sel], [float(f["mass_scale"]) for f in rows],
            [float(f.get("mass_clip_kg", MASS_CLIP_KG)) for f in rows])
        # Isaac Lab 3.0.0 base_rigid_object.py:545,643 (base_articulation.py: the same pair per link).
        asset.set_masses_index(masses=mass, env_ids=sel)
        asset.set_inertias_index(inertias=inertia, env_ids=sel)
    for attribute, factor, method, argument in JOINT_FACTORS:
        if attribute not in baseline:
            continue
        sel, rows = carrying(factor)
        if not sel:
            continue
        base = baseline[attribute][sel]
        kwargs = {}
        if joint_ids is not None:
            base, kwargs = base[:, list(joint_ids)], {"joint_ids": list(joint_ids)}
        values = base * _column([float(f[factor]) for f in rows], base)
        getattr(asset, f"write_joint_{method}_to_sim_index")(**{argument: values}, env_ids=sel, **kwargs)
