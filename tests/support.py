"""Helpers shared by the host tests: the DROID twin tasks, one plan cell as the plan golden hashes it, and the mass
rule's review of a stored ``plan_masses.yaml`` entry. Not a test module (no ``test_`` prefix)."""
from __future__ import annotations

import hashlib
import json

TWIN_SUITE = "REALM_DROID10_TWIN"
TWIN_TASKS = ("put_green_block_into_bowl", "pick_spoon", "pick_water_bottle", "put_banana_into_box",
              "rotate_marker", "rotate_mug", "stack_cubes", "push_switch", "open_drawer", "close_drawer")
#: The robots and seeds the plan golden covers (tests/golden/plan_hashes.json).
ROBOTS = ("DROID",)
SEEDS = (0, 1234, 2026)
#: Significant digits of a reviewed mass decision (as stored in plan_masses.yaml).
DIGITS = 7


def twin_config(task: str) -> str:
    return f"{TWIN_SUITE}/{task}/default.yaml"


def parked_tasks() -> tuple:
    "Drawer task types DROID does not accept."
    from realm.config.shared import DRAWER_TASK_TYPES
    from realm.environments.availability import accepted_task_types

    return tuple(t for t in DRAWER_TASK_TYPES if t not in accepted_task_types("DROID"))


def kinds() -> list:
    "Every perturbation kind, in id order; the eval table and the planner registry must agree."
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.run.eval import SUPPORTED_PERTURBATIONS

    if set(SUPPORTED_PERTURBATIONS) != set(PERTURBATION_FNS) or len(set(SUPPORTED_PERTURBATIONS)) != len(SUPPORTED_PERTURBATIONS):
        raise RuntimeError(f"realm.run.eval.SUPPORTED_PERTURBATIONS {SUPPORTED_PERTURBATIONS} and the planner registry "
                           f"{list(PERTURBATION_FNS)} differ")
    return list(SUPPORTED_PERTURBATIONS)


def tasks(parked=None) -> tuple:
    "(active tasks, parked tasks), both in task-id order."
    from realm.run.eval import SUPPORTED_TASKS

    parked = parked_tasks() if parked is None else parked
    return [t for t in SUPPORTED_TASKS if t not in parked], [t for t in SUPPORTED_TASKS if t in parked]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plan_cell(robot, task, kind, seed, multi_view=False):
    """One cell's plan row; ``multi_view`` adds ``external_1`` to DROID plans (default: the pinned plan)."""
    import numpy as np

    from realm.config.shared import COMPATIBILITY_MATRIX, UNSUPPORTED_BY_PERTURBATION
    from realm.environments.stream_preflight import UnsupportedCell
    from realm.environments.planner import build_plan, default_background, load_task_config

    cfg = twin_config(task)
    task_type = load_task_config(cfg)["task_type"]
    cell = dict(robot=robot, task=task, kind=kind, seed=int(seed),
                key=f"{robot}/{task}/{kind}/seed_{seed}")
    if task_type in UNSUPPORTED_BY_PERTURBATION.get(kind, ()):
        return dict(cell, status="refused", reason=f"declared {kind}/{task_type} incompatibility")
    if kind == "SB-VRB" and not COMPATIBILITY_MATRIX[task_type]:
        return dict(cell, status="not_applicable", reason=f"declared verb opt-out for {task_type}")
    try:
        rng = np.random.default_rng(seed)
        if robot not in ROBOTS:
            raise ValueError(f"robot {robot!r}: this tree plans {ROBOTS}")
        sampled = build_plan(cfg, kind, 1, rng, seed=seed, run_ids=[0], **({"multi_view": True} if multi_view else {}))
        for spec in sampled.env_specs:
            spec.extras.setdefault("background", default_background(cfg))
        plan = sampled.to_dict()
        return dict(cell, status="ready", plan=plan, plan_sha256=digest(plan))
    except UnsupportedCell as exc:
        # A measured incompatibility of this plan with this embodiment: declared, never simulated.
        return dict(cell, status="refused", reason=str(exc))
    except Exception as exc:
        return dict(cell, status="error", reason=f"{type(exc).__name__}: {exc}")


def _round(value):
    if isinstance(value, float):
        return float(f"{value:.{DIGITS}g}")
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    return value


def review(bodies: list, hints) -> dict:
    "The mass rule's decision at scale 1 under ``hints`` (a plan_masses.yaml entry's ``decision`` block)."
    from realm.assets.mass_rule import decide_body

    rows, total = [], 0.0
    for body in bodies:
        d = decide_body(body, hints, 1.0)
        if d is None:
            rows.append(dict(body=body["body"], decision="not weighed (no volume)"))
            continue
        total += d["mass_kg"]
        rows.append(dict(body=body["body"], mass_kg=d["mass_kg"], decision=d["decision"],
                         authored_kg=d["authored_kg"], estimate_kg=d["estimate_kg"],
                         classes=[dict(material=g["group"] or None, **{"class": g["class"]}, density=g["density"],
                                       source=g["source"], basis=g["basis"], volume_m3=g["volume_m3"])
                                  for g in d["groups"]]))
    return _round(dict(hint=list(hints), mass_kg=total if total > 0 else None, bodies=rows))
