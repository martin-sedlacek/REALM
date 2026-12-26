"""The running Newton simulation's solver, contacts and substep force hooks, on either Isaac Lab Newton layer.

isaaclab_newton 9.1.4 (Isaac Lab 3.0.0) keeps them on ``NewtonManager`` itself; 18.x (Isaac Lab main, Newton 1.9)
keeps them on its backend (``SimulationContext.instance().backend_manager.backend``). Every reader goes through here,
and :func:`install_newton_compat` gives Isaac Lab 3.0.0 the Newton names Newton 1.9 renamed, so one tree runs in both
images.
"""
from __future__ import annotations

import inspect
import sys


def manager():
    "Isaac Lab's ``NewtonManager`` class."
    from isaaclab_newton.physics import NewtonManager

    return NewtonManager


def backend():
    """The 18.x backend that owns the solver (the running simulation's manager instance's ``backend``), or None on
    9.1.4 (a class-level manager) or before the simulation exists. ``NewtonManager.get_backend()`` names it on 18.x."""
    cls = manager()
    module = sys.modules.get("isaaclab.sim.simulation_context")     # loaded with any simulation
    context = getattr(module, "SimulationContext", None)
    if not isinstance(cls, type) or not isinstance(context, type) or not hasattr(context, "instance"):
        return None
    instance = getattr(context.instance(), "backend_manager", None)
    return getattr(instance, "backend", None) if type(instance) is not type and isinstance(instance, cls) else None


def physics_cfg():
    """The running simulation's physics config (``PhysicsCfg``: ``use_cuda_graph``, ``num_substeps``, ``solver_cfg``).

    9.1.4 keeps it on the manager class (``NewtonManager._cfg``); 18.x keeps it per instance on ``backend_manager``."""
    module = sys.modules.get("isaaclab.sim.simulation_context")
    context = getattr(module, "SimulationContext", None)
    instance = context.instance() if isinstance(context, type) and hasattr(context, "instance") else None
    owner = getattr(instance, "backend_manager", None)
    if owner is not None and type(owner) is not type:
        return getattr(owner, "_cfg", None)
    return getattr(manager(), "_cfg", None)


def solver():
    "Newton's solver (``SolverMuJoCo``: ``mjw_model``, ``mjw_data``, ``model``)."
    b = backend()
    return b.solver if b is not None else manager()._solver


def contacts():
    "The contacts the collision pipeline (or the solver) produced."
    b = backend()
    return b.contacts if b is not None else manager()._contacts


def state_force_callbacks() -> list:
    "The graph-safe callbacks that add forces before every solver substep."
    b = backend()
    return b.state_force_callbacks if b is not None else manager()._state_force_callbacks


def add_state_force_callback(callback) -> None:
    "Register ``callback(state)`` among the substep force hooks (NewtonManager.register_state_force_callback, both layers)."
    callbacks = state_force_callbacks()
    if callback not in callbacks:
        callbacks.append(callback)


def run_before_solver_init(tag: str, before) -> bool:
    """Run ``before()`` ahead of every ``NewtonManager.initialize_solver`` (before the step's CUDA graph is captured),
    installed once per ``tag``; a classmethod on 9.1.4, a method of the manager instance on 18.x. Whether it was new."""
    cls = manager()
    static = inspect.getattr_static(cls, "initialize_solver")
    is_classmethod = isinstance(static, classmethod)
    original = static.__func__ if is_classmethod else static
    mark = f"_realm_{tag}"
    if getattr(original, mark, False):
        return False

    def initialize_solver(owner, *args, **kwargs):
        before()
        return original(owner, *args, **kwargs)

    for name in dir(original):          # earlier REALM wrappers stay recognisable through this one
        if name.startswith("_realm_"):
            setattr(initialize_solver, name, getattr(original, name))
    setattr(initialize_solver, mark, True)
    cls.initialize_solver = classmethod(initialize_solver) if is_classmethod else initialize_solver
    return True


def model():
    "The finalized Newton model (the backend's on 18.x, ``NewtonManager.get_model()`` on 9.1.4)."
    b = backend()
    return b.model if b is not None else manager().get_model()


def state_0():
    "The current Newton state (the backend's ``state_0`` on 18.x, ``NewtonManager.get_state_0()`` on 9.1.4)."
    b = backend()
    return b.state_0 if b is not None else manager().get_state_0()


def install_newton_compat() -> list:
    """Alias the Newton names Isaac Lab 3.0.0 imports that Newton 1.9 renamed (``newton.actuators.Clamping`` /
    ``Controller*``, ModelBuilder's deformable records), only where missing: the image's Newton 1.6.1 is untouched."""
    import newton.actuators as actuators
    from newton import ModelBuilder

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
