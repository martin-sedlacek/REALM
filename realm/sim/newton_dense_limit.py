"""MuJoCo-Warp's dense-Jacobian DOF limit, checked before ``SolverMuJoCo`` builds: a readable refusal, not its traceback.

Under ``--deterministic``, ``newton_cfg._deterministic_mjwarp_cfg_class`` pins ``jacobian="dense"`` (sparse overflows
the deterministic sort; without the flag the solver keeps MuJoCo's ``auto`` and has no such limit), and
MuJoCo-Warp's ``put_model`` refuses a dense model above ``DENSE_NV_MAX`` DOF (mujoco_warp/_src/io.py, the ``nv_max``
check). The scene's DOF count is known from the Newton model before the solver converts it: this module counts it the
way ``SolverMuJoCo`` selects joints (solver_mujoco.py ``_convert_to_mjc``: world 0 and the global world -1 when worlds
are separate) and raises :class:`DenseDofLimitError` naming the cell first. Cells at or under the limit are unchanged.
Host-importable: ``newton_velocity_limit``'s ``SolverMuJoCo.__init__`` wrapper calls :func:`require_dense_nv` first.
"""
from __future__ import annotations

import re

#: MuJoCo-Warp 3.12.0 io.py put_model: ``nv_max = 60`` for ``mjJAC_DENSE``.
DENSE_NV_MAX = 60
#: The Jacobian setting the limit applies to (MJWarpSolverCfg.jacobian).
DENSE = "dense"

_ENV_PREFIX = re.compile(r"^/World/envs/env_\d+/")
_cell: str = ""


class DenseDofLimitError(ValueError):
    """A scene over MuJoCo-Warp's dense-Jacobian DOF limit: not runnable on Newton (raised before the solver builds)."""


def set_cell(label: str) -> None:
    """Name the cell the next Newton model belongs to (before ``sim.reset()``); empty: unnamed."""
    global _cell
    _cell = str(label or "")


def cell_label(robot, task, kind, seed=None, run_ids=()) -> str:
    """``robot task kind seed N rollouts a-b``: the cell as an error message names it."""
    parts = [str(robot), str(task), str(kind)]
    if seed is not None:
        parts.append(f"seed {seed}")
    ids = [int(i) for i in run_ids]
    if ids:
        parts.append(f"rollout {ids[0]}" if len(ids) == 1 else f"rollouts {ids[0]}-{ids[-1]}")
    return " ".join(parts)


def template_joints(joint_world) -> list:
    """Indices of the joints MuJoCo-Warp converts: world 0 (the template of every world) and the global world -1."""
    worlds = [int(w) for w in joint_world]
    first = min((w for w in worlds if w >= 0), default=0)
    return [j for j, w in enumerate(worlds) if w == first or w < 0]


def dof_breakdown(joint_world, joint_dofs, joint_group) -> dict:
    """{group: DOF} over :func:`template_joints`, in first-seen order; ``joint_group`` names each joint's owner."""
    out: dict = {}
    for j in template_joints(joint_world):
        dofs = int(joint_dofs[j])
        if dofs:
            name = _ENV_PREFIX.sub("", str(joint_group[j]))
            out[name] = out.get(name, 0) + dofs
    return out


def breakdown_text(breakdown: dict) -> str:
    """``Robot 19, obj_bowl 6, ...``, the largest group first."""
    return ", ".join(f"{name} {dofs}" for name, dofs in sorted(breakdown.items(), key=lambda kv: -kv[1]))


def check_dense_nv(breakdown: dict, jacobian, cell: str = "", limit: int = DENSE_NV_MAX) -> int:
    """The scene's DOF count; raises :class:`DenseDofLimitError` when ``jacobian`` is dense and the count is over ``limit``."""
    nv = sum(breakdown.values())
    if str(jacobian).lower() == DENSE and nv > limit:
        where = f"cell {cell}" if cell else "this scene"
        raise DenseDofLimitError(
            f"{where} has nv = {nv} degrees of freedom per world ({breakdown_text(breakdown)}); Newton's dense "
            f"MuJoCo-Warp solver (jacobian=\"dense\", which --deterministic pins) is limited to nv <= {limit}, so "
            f"this cell is not runnable on Newton with --deterministic. Run it without --deterministic, or with "
            f"--sim_preset physx.")
    return nv


def model_breakdown(model) -> dict:
    """:func:`dof_breakdown` of a Newton ``Model``: each joint grouped under its articulation, else its own label."""
    dims = model.joint_dof_dim.numpy()
    articulation = model.joint_articulation.numpy()
    labels, articulations = list(model.joint_label), list(model.articulation_label)
    groups = [articulations[a] if 0 <= a < len(articulations) else labels[j] for j, a in enumerate(articulation)]
    return dof_breakdown(model.joint_world.numpy(), dims.sum(axis=1), groups)


def require_dense_nv(model, jacobian) -> int:
    """Before ``SolverMuJoCo(model, jacobian=...)`` converts ``model``: refuse it over the dense limit, naming the cell
    :func:`set_cell` named last; else log its DOF count (one ``newton: nv = ...`` line per build) and return it."""
    breakdown = model_breakdown(model)
    nv = check_dense_nv(breakdown, jacobian, _cell)
    print(f"newton: nv = {nv} per world ({breakdown_text(breakdown)}); dense limit {DENSE_NV_MAX}", flush=True)
    return nv


#: Warp's refusal of an array over int32 indices (warp/types.py); MuJoCo-Warp's deterministic workspace hits it at the
#: first solver step of some scenes under the limit above (G1D DROID10/put_banana_into_box: nv 55, 2 worlds).
INDEX_RANGE_TEXT = "Array shapes must not exceed the maximum representable value of a signed 32-bit integer"


class IndexRangeError(DenseDofLimitError):
    """A ``--deterministic`` Newton scene whose solver workspace exceeds Warp's int32 index range (first step)."""


def index_range_refusal(exc: BaseException, jacobian, nv: int, num_envs: int, cell: str | None = None):
    """:class:`IndexRangeError` for Warp's int32 overflow ``exc`` under the dense (deterministic) Jacobian, else None;
    ``cell`` None: the one :func:`set_cell` named last."""
    if str(jacobian).lower() != DENSE or INDEX_RANGE_TEXT not in str(exc):
        return None
    cell = _cell if cell is None else cell
    where = f"cell {cell}" if cell else "this scene"
    return IndexRangeError(
        f"{where} (nv = {int(nv)} per world, {int(num_envs)} env(s)): deterministic mode exceeds the solver's index "
        f"range; run without --deterministic or with fewer envs. ({exc})")
