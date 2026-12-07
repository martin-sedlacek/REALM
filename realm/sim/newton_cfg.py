"""Newton + MuJoCo-Warp configuration of both engines; host-importable: only the adapters import isaaclab_newton.

Isaac Lab 3.0.0 references (SCRATCH/refs/IsaacLab/source):
  isaaclab_newton/physics/newton_manager_cfg.py  NewtonCfg(solver_cfg, num_substeps, ...)
  isaaclab_newton/physics/mjwarp_manager_cfg.py  MJWarpSolverCfg(njmax, nconmax, cone, integrator, impratio)
"""
from __future__ import annotations

from realm.sim import newton_access
import numpy as np

from realm.config.engine import NEWTON_SUBSTEPS, EngineSettings, settings_or_env
from realm.sim.newton_pad_friction import apply_pad_impedance

#: Contact / constraint capacities per world (MuJoCo-Warp 3.12.0 io.py put_data): overflow drops rows and can NaN the state.
MJWARP_NJMAX = 4096
MJWARP_NCONMAX = 2048

#: Newton's mesh-contact reducer is one buffer for all worlds (collide.py): overflow costs minutes per step, then CUDA error 700.
NEWTON_TRIANGLE_PAIRS_DEFAULT = 1_000_000
DROID_TRIANGLE_PAIRS_PER_WORLD = 16_384


def newton_triangle_pairs(num_envs: int, per_world: int = DROID_TRIANGLE_PAIRS_PER_WORLD) -> int | None:
    """``max_triangle_pairs`` for ``num_envs`` worlds, or None when Newton's default suffices."""
    need = int(per_world) * max(1, int(num_envs))
    return need if need > NEWTON_TRIANGLE_PAIRS_DEFAULT else None


def set_mjwarp_model_rows(**values) -> dict:
    """Overwrite every world's rows of the named MuJoCo-Warp model arrays after ``sim.reset()``; {name: written array}."""

    model = newton_access.solver().mjw_model
    written = {}
    for name, value in values.items():
        arr = None if value is None else getattr(model, name, None)
        if arr is None or not arr.size:
            continue
        rows = arr.numpy()
        rows[..., :] = np.asarray(value, rows.dtype)
        arr.assign(rows)
        written[name] = rows
    return written


#: MuJoCo contact impedance (solimp) of every geom on Newton, DROID and the shared engine alike.
NEWTON_GEOM_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)

#: (timeconst s, dampratio) and solimp of task-object joint limits on Newton; ``REALM_NEWTON_LIMIT_SOLREF`` overrides.
NEWTON_LIMIT_SOLREF = (EngineSettings.newton_limit_solref, 1.0)
NEWTON_LIMIT_SOLIMP = NEWTON_GEOM_SOLIMP


def newton_limit_solref_values(settings: EngineSettings) -> tuple | None:
    "(timeconst, dampratio) the task-object joint limits get on Newton, or None to keep Newton's own mapping."
    timeconst = settings.newton_limit_solref
    return None if timeconst is None else (float(timeconst), NEWTON_LIMIT_SOLREF[1])


def asset_contact_rows(solmix) -> np.ndarray:
    "Geoms whose asset authors its own contact: a mixing weight (``mjc:solmix``) other than MuJoCo's default 1."
    return np.asarray(solmix) != 1.0


def tune_newton_contacts(geom_timeconst: float, eq_timeconst: float | None = None) -> dict:
    """Every geom at solref (geom_timeconst, 1) and NEWTON_GEOM_SOLIMP, equality rows at eq_timeconst; written arrays.

    A collider whose asset authors its own contact (``mjc:solmix``, with its ``mjc:solref`` / ``mjc:solimp``: a hand's
    pad material, realm.robots.grippers) keeps it: the one rule for every robot."""
    model = newton_access.solver().mjw_model
    solmix = getattr(model, "geom_solmix", None)
    keep = asset_contact_rows(solmix.numpy()) if solmix is not None else np.zeros(0, bool)
    own = {name: getattr(model, name).numpy() for name in ("geom_solref", "geom_solimp")} if keep.any() else {}
    written = set_mjwarp_model_rows(geom_solref=(float(geom_timeconst), 1.0), geom_solimp=NEWTON_GEOM_SOLIMP,
                                    eq_solref=None if eq_timeconst is None else (float(eq_timeconst), 1.0))
    for name, rows in own.items():
        array = getattr(model, name)
        current = array.numpy()
        current[keep] = rows[keep]
        array.assign(current)
        written[name] = current
    if own:
        print(f"newton: {int(keep[0].sum())} geoms keep their asset's contact (mjc:solmix)", flush=True)
    apply_pad_impedance()      # the finger pads' own impedance on top (realm/sim/newton_pad_friction.py)
    return written


def _deterministic_mjwarp_cfg_class():
    """``MJWarpSolverCfg`` plus ``jacobian`` pinned dense: Isaac Lab forwards it (newton_manager.py:1441); sparse overflows the deterministic sort."""
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import MJWarpSolverCfg

    @configclass
    class DeterministicMJWarpSolverCfg(MJWarpSolverCfg):
        jacobian: str = "dense"

    return DeterministicMJWarpSolverCfg


def newton_substeps(robot: int | None = None, override: int | None = None) -> int:
    """MuJoCo-Warp substeps per physics tick: ``override``, else the robot's own, else ``NEWTON_SUBSTEPS``.

    One count for both engines: the 0.004 s equality / pad rows need >= 2 solver steps (refsafe) or go NaN."""
    if override is not None:
        return int(override)
    return int(robot or NEWTON_SUBSTEPS)


def mjwarp_overrides(settings: EngineSettings | None = None) -> dict:
    """Probe knob ``REALM_MJWARP_OVERRIDES`` (e.g. ``cone=elliptic,impratio=3``): MJWarpSolverCfg fields over the preset."""
    out = dict(settings_or_env(settings).mjwarp_overrides)
    if out:
        print(f"newton: REALM_MJWARP_OVERRIDES -> {out}", flush=True)
    return out


#: Contact refresh rate (Hz), both engines: a prop at 1 m/s is first seen up to 1 m/s / rate - gaps deep.
#: Isaac Lab collides once per tick otherwise (isaaclab_newton/physics/newton_manager.py:1687, newton_manager_cfg.py:174).
NEWTON_COLLIDE_HZ = int(EngineSettings.newton_collide_hz)


def newton_collision_decimation(physics_hz: float, num_substeps: int, collide_hz: float | None = None,
                                settings: EngineSettings | None = None) -> int:
    """``NewtonCfg.collision_decimation`` refreshing contacts at ``collide_hz`` or faster (0: once per physics tick)."""
    if collide_hz is None:
        collide_hz = settings_or_env(settings).newton_collide_hz
        if collide_hz != NEWTON_COLLIDE_HZ:
            print(f"newton: REALM_NEWTON_COLLIDE_HZ -> {collide_hz:g}", flush=True)
    if physics_hz <= 0 or num_substeps < 1 or collide_hz <= 0:
        raise ValueError(f"need positive rates and substeps, got {physics_hz=}, {num_substeps=}, {collide_hz=}")
    every = max(1, int(physics_hz * num_substeps / collide_hz + 1e-9))
    return 0 if every >= num_substeps else every


#: Contact detection gap (m) of every shape, both engines: no force (margins are 0); pairs are found 4 mm ahead.
#: ``REALM_NEWTON_CONTACT_GAP`` overrides (``authored`` keeps the per-asset values).
NEWTON_CONTACT_GAP = EngineSettings.newton_contact_gap


def set_newton_contact_gap(settings: EngineSettings | None = None):
    """Write one detection gap on every shape of the built Newton model after ``sim.reset()``; the gap (m) or None."""
    gap = settings_or_env(settings).newton_contact_gap
    if gap is None:
        return None

    newton_access.model().shape_gap.fill_(gap)
    print(f"newton: contact detection gap {gap * 1e3:g} mm on every shape", flush=True)
    return gap


#: Friction-to-normal impedance ratio (elliptic cones): MuJoCo friction rows creep under load, less at a higher ratio.
NEWTON_IMPRATIO = 1000


def mjwarp_solver_fields(njmax: int = MJWARP_NJMAX, nconmax: int = MJWARP_NCONMAX,
                         overrides: dict | None = None) -> dict:
    """The ``MJWarpSolverCfg`` fields of both engines, ``overrides`` (``REALM_MJWARP_OVERRIDES``) on top."""
    solver = dict(
        njmax=njmax,
        nconmax=nconmax,
        # Elliptic cones (MuJoCo's advice for grasping): held objects chattered under pyramidal cones.
        cone="elliptic",
        integrator="implicitfast",
        impratio=NEWTON_IMPRATIO,
        # Newton's collision pipeline: MuJoCo's reduces each mesh to one hull with one contact per pair.
        use_mujoco_contacts=False,
    )
    solver.update(overrides or {})
    return solver


def droid_newton_fields(physics_dt: float, num_envs: int = 1, settings: EngineSettings | None = None) -> dict:
    """DROID's :func:`newton_mjwarp_cfg` keywords for ``physics_dt`` and the wave's world count."""
    settings = settings_or_env(settings)
    substeps = newton_substeps(override=settings.newton_substeps)
    return dict(max_triangle_pairs=newton_triangle_pairs(num_envs), num_substeps=substeps,
                collision_decimation=newton_collision_decimation(1.0 / physics_dt, substeps, settings=settings))


def newton_mjwarp_cfg(deterministic: bool = False, njmax: int = MJWARP_NJMAX,
                      nconmax: int = MJWARP_NCONMAX, num_substeps: int = 1,
                      max_triangle_pairs: int | None = None, collision_decimation: int = 0,
                      settings: EngineSettings | None = None):
    """Newton + MuJoCo-Warp with Newton's collision pipeline, both engines; ``max_triangle_pairs`` None keeps defaults."""
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    collision = {}
    if max_triangle_pairs is not None:
        # Isaac Lab 3.0.0 physics/newton_collision_cfg.py:74,130. VERIFY-IN-CONTAINER: fresh camera acceptance.
        from isaaclab_newton.physics import NewtonCollisionPipelineCfg

        collision["collision_cfg"] = NewtonCollisionPipelineCfg(max_triangle_pairs=int(max_triangle_pairs))
    solver = mjwarp_solver_fields(njmax, nconmax, mjwarp_overrides(settings))
    return NewtonCfg(
        solver_cfg=(_deterministic_mjwarp_cfg_class() if deterministic else MJWarpSolverCfg)(**solver),
        num_substeps=num_substeps,
        # Isaac Lab 3.0.0 isaaclab_newton/physics/newton_manager_cfg.py:174.
        collision_decimation=int(collision_decimation),
        debug_mode=False,
        deterministic=deterministic,
        **collision,
    )
