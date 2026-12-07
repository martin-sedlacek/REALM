"""Which cells need one env per wave, per engine; plans never depend on the wave size, so serial runs equal waves."""
from __future__ import annotations

import dataclasses
import logging

from realm.environments.perturbations.structural import STRUCTURAL

log = logging.getLogger("realm")

ENGINES = ("droid", "shared")

#: Isaac Sim rooms carry infinite (dome / distant) lights: each env's copy lights every env of the wave.
ROOM_LIGHTS = "an Isaac Sim room's dome / distant lights would light every env of the wave"
#: RTX renders one dome (a second is ignored even light-linked) and one ambient term: V-LIGHT cannot vary per env.
GLOBAL_LIGHT = ("V-LIGHT rescales and tints the dome light and the renderer's ambient term, which are global "
                "(they light every env of the wave)")


def serial_required(kind: str, engine: str, background: str = "studio") -> str | None:
    """Why a ``kind`` cell runs one env per wave on ``engine`` (``droid`` | ``shared``), or None."""
    if engine not in ENGINES:
        raise ValueError(f"engine {engine!r}: {' | '.join(ENGINES)}")
    if kind == "V-BG" or background.startswith("room:"):
        return ROOM_LIGHTS
    if engine == "droid" and kind == "V-LIGHT":
        return GLOBAL_LIGHT
    if engine == "shared":
        if kind in STRUCTURAL:
            return f"{kind} rewrites the task spec per episode, and one scene holds one spec"
        if kind == "V-LIGHT":
            return ("V-LIGHT rescales and turns the studio dome and distant key light, which are global "
                    "(a distant light per env would light every env)")
    return None


def wave_size(kind: str, engine: str, num_envs: int, background: str = "studio") -> int:
    "``num_envs``, or 1 with a logged warning when ``serial_required``."
    reason = serial_required(kind, engine, background)
    if reason is None or num_envs == 1:
        return num_envs
    log.warning(f"[{engine}] {kind} runs one env per wave, not --num_envs {num_envs}: {reason}")
    return 1


def plan_serial_required(plan, physics: str, body_count) -> str | None:
    """Why a planned DROID wave cannot be one scene on ``physics`` (the layout refusal its build would raise), or None."""
    from realm.sim.layout import build_layout, check_global_lights, check_uniform_body_counts, merge_view_variants

    if plan.num_envs == 1:
        return None
    try:
        check_global_lights(plan)
        layout = build_layout(plan)
        if physics == "newton":
            layout = merge_view_variants(layout)
        spec0 = plan.env_specs[0]
        for obj in (spec0.main_object(), spec0.target_object()):
            if obj is not None:
                check_uniform_body_counts(layout, obj.name, body_count)
    except NotImplementedError as exc:
        return str(exc)
    return None


def one_env_plans(plan) -> list:
    """One one-env plan per env, in order, with the same specs and run ids."""
    run_ids = list(plan.run_ids) or [None] * plan.num_envs
    return [dataclasses.replace(plan, env_specs=[spec], run_ids=[] if run_id is None else [run_id])
            for spec, run_id in zip(plan.env_specs, run_ids)]


def wave_plans(plan, physics: str, body_count) -> list:
    """``[plan]``, or :func:`one_env_plans` with a logged warning when :func:`plan_serial_required`."""
    reason = plan_serial_required(plan, physics, body_count)
    if reason is None:
        return [plan]
    log.warning(f"[droid] {plan.perturbation} rollouts {plan.run_ids} run one env per wave, not "
                f"{plan.num_envs}: {reason}")
    return one_env_plans(plan)
