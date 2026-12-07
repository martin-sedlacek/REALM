"""Names Isaac Lab 3.0.0 reads from Newton that Newton 1.9 renamed.

Installed by ``realm.sim.launcher.install_newton_patches`` on every Newton run; every alias is added only when the
name is missing, so the image's Newton 1.6.1 is untouched.
"""
from __future__ import annotations

import newton.actuators as actuators
from newton import ModelBuilder


def install_newton_compat() -> list:
    """Names Isaac Lab 3.0.0 imports from Newton that Newton 1.9 renamed (deprecated aliases since 1.6, removed):
    ``newton.actuators.Clamping`` / ``Controller*``. Added only when missing, so Newton 1.6.1 is untouched."""
    aliases = dict(Clamping="ClampingBase", Controller="DriveBase", ControllerPD="DrivePD", ControllerPID="DrivePID",
                   ControllerNeuralLSTM="DriveNeuralLSTM", ControllerNeuralMLP="DriveNeuralMLP")
    added = []
    for old, new in aliases.items():
        if not hasattr(actuators, old) and hasattr(actuators, new):
            setattr(actuators, old, getattr(actuators, new))
            added.append(old)
    # ModelBuilder's deformable records: ``_cloth_*`` / ``_soft_*`` became ``surface_*`` / ``volume_*`` (Isaac Lab
    # 3.0.0 isaaclab_newton/cloner/replicate.py:274 reads ``_{family}_label`` / ``_{family}_particle_start``).
    probe = ModelBuilder()
    for old_family, new_family in (("cloth", "surface"), ("soft", "volume")):
        for suffix in ("label", "world", "particle_start", "particle_end", "tri_start", "tri_end", "edge_start",
                       "edge_end", "tet_start", "tet_end"):
            old = f"_{old_family}_{suffix}"
            new = next((name for name in (f"{new_family}_{suffix}", f"_{new_family}_{suffix}")
                        if hasattr(probe, name)), None)
            if new is None or hasattr(probe, old):
                continue
            setattr(ModelBuilder, old, property(lambda self, n=new: getattr(self, n)))
            added.append(f"ModelBuilder.{old}")
    return added
