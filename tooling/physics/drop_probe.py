"""A-R41.3 drop series (GPU, measurement only): an object released over a receiver of a DROID twin, at rest from a
set of heights and once thrown down, on either engine. Does it stay in / on the receiver, or go into or through its
floor, and does anything get flung?

    ./scripts/run_apptainer.sh python -u -m tooling.physics.drop_probe --task put_banana_into_box \
        --sim_preset physx --num_envs 16 --object main,orange --heights 10,20,50,100 --throw_speed 0.3 --out <dir>
    uv run python -m tooling.physics.drop_summary <dir> [<dir> ...]      # host: the table and the verdict

**Receivers** (:func:`receivers`, the same rule for every twin, no object names): the plan's target (the receiver of a
put / stack stage, ``EnvSpec.target_object``) and every non-surface object that carries a planned rider
(``EnvSpec.riders``: a tray or plate something stands on, the box the orange starts in). On the ten twins' Default
plans that is put_green_block_into_bowl ``bowl``, pick_spoon ``plate``, pick_water_bottle ``frying_pan``,
put_banana_into_box ``box`` and stack_cubes ``cube2`` (``tests/test_drop_series.py`` pins it). ``--receiver`` names
others. **Objects** (``--object``): ``main`` (the plan's main object), ``orange`` (the twins' orange, the R2.3 body:
the one ``objects.yaml`` key the twins spawn with category ``orange``, :func:`orange_key`; added to a twin that has
none, :func:`probe_plan`) or any object name of the plan.

**The probe's plan** (:func:`probe_plan`, tooling only, the benchmark's plans are untouched): the twin's plan for
``--kind`` / ``--seed``; every rider of a receiver is moved off it to the nearest free spot on the table (the layout
rules' ``legalize.move_to_nearest_free``), so the receiver is empty; the orange is added at a free spot where the twin
has none. Built through ``droid_env`` (the benchmark's spawn path, collider rules, shipped PhysX packages), the robot
holding its reset pose with the gripper open, cameras off.

**One row** (receiver R, object X, drop height h, downward speed v): reset and warm-up (the benchmark's own), then X's
root is written so that the box of its delivered colliders (the engine's shapes at their live poses) is centred over
R's collider box in xy, with its bottom h above R's support surface; its orientation is the one it settled in on the
table (its rest); velocity (0, 0, -v). Then ``--drop_s`` of control steps. Support surface (:func:`support_offsets`):
for an open container of measured top profile (``environments/resting.py``, what the planner rests riders on) the
highest floor point under X's footprint centred on R, above R's delivered collider bottom; else R's delivered collider
top. Recorded every physics step: X's and R's root positions and speeds; X's and R's collider boxes every physics step
for the first ``FINE_S`` seconds after release, then every ``COARSE_EVERY`` steps, and at the end. Per env: the
divergence verdict (a parked env is a simulator fault). Metrics: :func:`env_metrics` (the summary recomputes them from
the series).

**Per receiver and object** (env 0): the colliders as delivered. PhysX: each collider prim's approximation
(``physics:approximation``: sdf / convexDecomposition / convexHull / none ...), vertex count, the authored contact /
rest offsets and SDF attributes (``physxSDFMeshCollision:*``), and the contact / rest offsets the engine reports
(rigid-body view ``get_contact_offsets`` / ``get_rest_offsets``; a static collider has none there). Newton: every
shape's ``GeoType`` (pieces), ``shape_margin`` and ``shape_gap`` / ``shape_thickness``. The prim readers are
``delivery_census.collision_prims``'.

**A-R42 additions.** ``--env_heights LO:HI:STEP`` (mm): one row per object in which every env has its own height
(``--num_envs`` follows), so pass-through can be read against height and against the landing phase: each env records
:func:`landing` (the physics step and the fraction of it at which the object first enters the contact shell, the
impact speed and its travel per step) with the shell of the pair as delivered (:func:`shell_of`, from the census).
``--receiver_asset PKG``: the receiver replaced by a catalogue package in every env, as SB-VRB swaps it (the tray in
all envs). The floor is the measured top profile (:func:`measured_top`) also for a container the planner's scale rule
closes (``closed_by_ladder`` recorded). Probe-only toggles (:data:`TOGGLES`, never defaults; PhysX unless noted):
``--probe_ccd``, ``--probe_receiver_collider``, ``--probe_sdf_resolution`` / ``--probe_sdf_margin``,
``--probe_contact_offset``, ``--probe_depen_cap``, ``--probe_physics_hz`` (both engines); authored on the receivers'
and dropped objects' prims just before ``sim.reset()`` (:func:`install_toggles`, counts in ``events``); each row
records its wall time.

VERIFY-IN-CONTAINER: the root pose / velocity writes on both engines (as ``touch_probe.drop_onto``), the PhysX view's
offset getters (as ``delivery_census``), the per-physics-step ``scene.update`` hook (as ``hand_probe``'s press) and
Newton's ``shape_bounds`` per sample.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tooling.common import TWIN_TASKS, add_preset_args, twin_config  # noqa: E402
from tooling.physics.rest_credit_summary import OFF_SUPPORT_DROP_M, ejection_split  # noqa: E402

FORMAT = "realm-drop-series/2"
HEIGHTS_MM = (10, 20, 50, 100)
THROW_SPEED_MPS, THROW_HEIGHT_MM = 0.3, 20
DROP_S = 2.5
#: Collider boxes every physics step for this long after the release, then every COARSE_EVERY physics steps.
FINE_S, COARSE_EVERY = 0.6, 4
#: Through the floor: penetration below the lowest floor point under the object deeper than half the floor's
#: thickness (the receiver's collider bottom to that floor point; a box top: its height), and at least this much.
PASS_MIN_M = 0.003
#: Ends supported: inside the receiver's footprint, not through its floor, its bottom at most this far above the
#: support surface (an object leaning on a wall, or lying in a pan, still has its bottom on the floor).
SUPPORT_TOL_M = 0.02
#: First contact: the object's bottom within this of the support surface while over the receiver.
CONTACT_GAP_M = 0.003
#: Thrown up: after the first contact the object's root rises this far above its release height, or the receiver's
#: above its height at the release (the drop's complement of R2.3's speed rule, rest_credit_summary.ejection_split).
THROWN_UP_M = OFF_SUPPORT_DROP_M
OBJECT_ALIASES = ("main", "orange")
#: ``--object block``: a 30 mm cube (stack_cubes' main object as planned), added where the plan has no ``block``: the
#: object that fits a narrow receiver (a mug, a wine glass) where the banana and the orange do not.
BLOCK_NAME, BLOCK_TEMPLATE = "block", ("stack_cubes", "main")
ORANGE_CATEGORY = "orange"
TWIN_SUITE = "REALM_DROID10_TWIN"


# ----------------------------------------------------------------------------------------------------------------
# host: receivers, the probe's plan, support heights (no simulator)
# ----------------------------------------------------------------------------------------------------------------
def receivers(spec) -> list:
    """Names of ``spec``'s receivers in plan order: the target, and every non-surface object carrying a rider."""
    target = spec.target_object()
    return [o.name for o in spec.objects
            if o.role != "surface" and o.extent is not None
            and ((target is not None and o is target) or spec.riders(o.name))]


def plan_for(task: str, kind: str = "Default", num_envs: int = 1, seed: int = 1234):
    "The twin's ScenePlan as the probes build it (``hand_probe`` / ``touch_probe``)."
    from realm.environments.planner import build_plan

    return build_plan(twin_config(task), kind, num_envs, np.random.default_rng(seed), seed=seed,
                      run_ids=list(range(num_envs)))


def twin_receivers(tasks=TWIN_TASKS, kind: str = "Default", seed: int = 1234) -> dict:
    "``{task: [receiver, ...]}`` on env 0 of each twin's plan (drawer twins and others without one: [])."
    return {task: receivers(plan_for(task, kind, 1, seed).env_specs[0]) for task in tasks}


def drop_cells(tasks=TWIN_TASKS, kind: str = "Default", seed: int = 1234, objects=OBJECT_ALIASES) -> list:
    "Every (task, receiver, object alias) the series covers: the enumerated receivers x ``objects``."
    return [(task, r, o) for task, names in twin_receivers(tasks, kind, seed).items() for r in names for o in objects]


def _twin_objects():
    "Every object entry of the ten twins' default.yaml (dicts), in task order."
    from realm.config.io import load_yaml

    root = PROJECT_ROOT / "realm/config/tasks" / TWIN_SUITE
    for task in TWIN_TASKS:
        for entry in load_yaml((root / task / "default.yaml").read_text()).get("objects") or []:
            yield task, entry


def registry_key(entry) -> str | None:
    "The ``objects.yaml`` row key an object entry / ObjectSpec spawns (its wrapper path), or None."
    from realm.assets.registry import registry
    from realm.assets.wrappers import key_of

    path = entry.get("usd_path") if isinstance(entry, dict) else getattr(entry, "usd_path", None)
    return key_of(path, registry()) if path else None


def orange_key() -> tuple:
    """(``objects.yaml`` key, the twin entry it is spawned with): the one key of category ``orange`` the twins use."""
    from realm.assets.registry import registry

    rows = registry()
    found = {}
    for _, entry in _twin_objects():
        key = registry_key(entry)
        if key is not None and rows[key].get("category") == ORANGE_CATEGORY:
            found.setdefault(key, entry)
    if len(found) != 1:
        raise ValueError(f"the twins spawn {len(found)} objects.yaml keys of category {ORANGE_CATEGORY!r}: "
                         f"{sorted(found)}; name the object with --object")
    (key, entry), = found.items()
    return key, entry


def asset_label(obj) -> str:
    "What an ObjectSpec spawns: the SimReady package, the objects.yaml key, or the primitive's shape and label."
    if obj.kind == "simready":
        return str(obj.asset)
    if obj.kind == "primitive":
        p = obj.primitive or {}
        return f"primitive:{p.get('shape')}:{p.get('label', '')}"
    path = str(obj.usd_path)
    parts = path.rsplit("/", 3)
    if len(parts) == 4 and parts[2] == "simready_usd":          # a shipped package (PhysX spawns registry rows so)
        return parts[1]
    return registry_key(obj) or path.rsplit("/", 2)[-2]


def resolve_object(spec, alias: str, key=None) -> str:
    "The object name ``alias`` means in ``spec``: ``main``, ``orange`` (by objects.yaml key) or a name."
    if alias == "main":
        return spec.main_object().name
    if alias == BLOCK_NAME:
        spec.object(BLOCK_NAME)
        return BLOCK_NAME
    if alias == "orange":
        key = key or orange_key()[0]
        names = [o.name for o in spec.objects if registry_key(o) == key]
        if not names:
            raise KeyError(f"no object spawns {key!r} in this plan (probe_plan adds one)")
        return names[0]
    spec.object(alias)
    return alias


def _table_z(spec) -> float:
    from realm.environments.footprints import placement_region

    return float(placement_region(spec)[0]["z"])


def probe_plan(plan, receiver_names, objects=OBJECT_ALIASES) -> list:
    """In place, every env: the riders of the receivers moved off to the nearest free spot on the table, and the
    orange added at a free spot where an alias asks for it and the plan has none. Returns the notes."""
    from realm.environments.legalize import move_to_nearest_free
    from realm.environments.spec import ObjectSpec

    notes, cleared = [], set()
    key, template = orange_key() if "orange" in objects else (None, None)
    for i, spec in enumerate(plan.env_specs):
        for r in receiver_names:
            under = spec.object(r)
            for rider in spec.riders(r):
                rider.rest_bottom_at(under.bottom)
                moved = move_to_nearest_free(spec, rider, None, kept=rider.name)
                notes.append(f"env {i}: {rider.name} moved off {r}" + ("" if moved else " (no free spot: kept)"))
        if key is not None and not any(registry_key(o) == key for o in spec.objects):
            names = {o.name for o in spec.objects}
            name = next(n for n in ("orange", "drop_orange", "drop_orange_1") if n not in names)
            main = spec.main_object()
            obj = ObjectSpec(name=name, role="distractor", kind=template.get("kind", "usd"),
                             position=list(main.position), orientation=list(template.get("orientation") or
                                                                            [0.0, 0.0, 0.0, 1.0]),
                             usd_path=template.get("usd_path"), bounding_box=template.get("bounding_box"),
                             native_extent=template.get("native_extent"),
                             semantic_class=template.get("semantic_class"))
            obj.rest_bottom_at(_table_z(spec))
            spec.objects.append(obj)
            removed = make_room(spec, lambda spec=spec, obj=obj: move_to_nearest_free(spec, obj, None),
                                obj.position[:2], _keep_names(spec) | set(receiver_names))
            notes.append(f"env {i}: added {name} ({key}) at {[round(v, 3) for v in obj.position]}"
                         + (f"; removed to make room: {removed}" if removed else ""))
            cleared |= set(removed)
        if BLOCK_NAME in objects and not any(o.name == BLOCK_NAME for o in spec.objects):
            task, alias = BLOCK_TEMPLATE
            tpl = plan_for(task).env_specs[0]
            obj = copy.deepcopy(tpl.object(resolve_object(tpl, alias)))
            obj.name, obj.role = BLOCK_NAME, "distractor"
            obj.position = list(spec.main_object().position)
            obj.rest_bottom_at(_table_z(spec))
            spec.objects.append(obj)
            removed = make_room(spec, lambda spec=spec, obj=obj: move_to_nearest_free(spec, obj, None),
                                obj.position[:2], _keep_names(spec) | set(receiver_names))
            notes.append(f"env {i}: added {BLOCK_NAME} ({asset_label(obj)}) at {[round(v, 3) for v in obj.position]}"
                         + (f"; removed to make room: {removed}" if removed else ""))
            cleared |= set(removed)
    return notes + remove_everywhere(plan, cleared)


def measured_top(under):
    """(top map or None, closed_by_ladder): the measured top profile of an upright container of known size, as
    ``resting.container_top`` reads it but WITHOUT its scale rule. That rule (``open_above_scale``: below it the
    Newton collider ladder may close the part into one hull) makes the planner rest riders on the box top; the
    shipped PhysX colliders are never closed, and a container scaled below it can still be open in the engine (the
    SB-VRB tray at 0.685 of 0.787 x 1.1 has its floor 13 mm below its rim). ``closed_by_ladder``: the planner treats
    it as closed (reported beside the drop; the probe's floor is the measured one)."""
    from realm.environments.resting import (
        _rotation,
        _upright,
        container_top,
        load_profiles,
        profile_key,
        registry_axes,
        turn_top,
    )

    key = profile_key(under)
    entry = load_profiles()["containers"].get(key) if key is not None else None
    if entry is None or under.extent is None or not _upright(_rotation(under.orientation)):
        return None, False
    perm = registry_axes(under)
    top = entry[0] if tuple(perm) == (0, 1, 2) else turn_top(entry[0], perm)
    return top, top is not None and container_top(under) is None


def support_offsets(under, rider) -> dict:
    """Where ``rider`` is dropped onto ``under`` (plan geometry): ``offset_xy`` (env frame, from ``under``'s AABB
    centre) of the drop point, ``floor_max`` (the highest floor point under ``rider``'s footprint there: where it
    rests, ``resting.rest_height`` without the planner's clearance) and ``floor_min`` (the lowest), metres above
    ``under``'s AABB bottom. An open container of measured top profile (:func:`measured_top`): the drop point is the
    cell centre of its top map with the lowest ``floor_max`` whose footprint lies over the container (a cell of
    height > 0; ties: the nearest to the centre), so a pan is aimed at its basin, not at its AABB centre between basin
    and handle; anything else: the centre and its box top."""
    from realm.environments.resting import _rotation, footprint_points

    top, closed = measured_top(under)
    height = float(under.height)
    if top is None or rider.extent is None:
        return dict(container=False, floor_max=height, floor_min=height, height=height, offset_xy=[0.0, 0.0],
                    closed_by_ladder=False)
    moved = copy.deepcopy(rider)
    moved.position = [under.position[0], under.position[1], moved.position[2]]
    rot2 = _rotation(under.orientation)[:2, :2]
    extent = np.asarray(under.extent, float)
    n = top.shape[0]
    base = (footprint_points(moved) - np.asarray(under.position[:2], float)) @ rot2       # (P, 2) under's frame
    grid = ((np.arange(n) + 0.5) / n - 0.5)
    cand = np.stack(np.meshgrid(grid * extent[0], grid * extent[1], indexing="ij"), -1).reshape(-1, 2)
    cand = np.vstack([[0.0, 0.0], cand])                                                   # the centre first
    local = base[None] + cand[:, None]                                                    # (K, P, 2)
    i = np.floor((local[..., 0] / extent[0] + 0.5) * n).astype(int)
    j = np.floor((local[..., 1] / extent[1] + 0.5) * n).astype(int)
    on_map = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    floors = top[np.clip(i, 0, n - 1), np.clip(j, 0, n - 1)] * extent[2]                 # (K, P)
    over = (on_map & (floors > 0)).all(axis=1)          # every footprint point over the container (0: nothing there)
    over[0] = over[0] or not over.any()
    high = np.where(over, floors.max(axis=1), np.inf)
    best = np.flatnonzero(high <= high.min() + 1e-9)
    k = int(best[np.argmin(np.linalg.norm(cand[best], axis=1))])
    return dict(container=True, floor_max=float(high[k]), floor_min=float(floors[k].min()), height=height,
                offset_xy=(cand[k] @ rot2.T).round(6).tolist(), closed_by_ladder=bool(closed))


def fits(under, rider) -> bool:
    "Whether ``rider``'s env-frame footprint fits in ``under``'s (sorted sides): else 'ends supported' is not asked."
    from realm.environments.footprints import env_extent

    a, b = sorted(env_extent(rider)[:2]), sorted(env_extent(under)[:2])
    return bool(a[0] <= b[0] + 1e-9 and a[1] <= b[1] + 1e-9)


def parse_heights(text: str) -> list:
    "``10,20,50`` (mm) -> [10.0, 20.0, 50.0]; positive."
    out = [float(v) for v in str(text).split(",") if v.strip()]
    if not out or any(h <= 0 for h in out):
        raise ValueError(f"--heights takes positive millimetres, got {text!r}")
    return out


def series_rows(heights_mm, throw_speed, throw_height_mm) -> list:
    "(height mm, downward speed m/s) of a series: each height at rest, then the thrown row when the speed is > 0."
    rows = [(float(h), 0.0) for h in heights_mm]
    if throw_speed and throw_speed > 0:
        rows.append((float(throw_height_mm), float(throw_speed)))
    return rows


def parse_env_heights(text: str) -> list:
    """``--env_heights LO:HI:STEP`` (mm, HI included) -> one release height per env, e.g. ``5:70:1`` -> 66 envs."""
    lo, hi, step = (float(v) for v in str(text).split(":"))
    if not (0 < lo <= hi and step > 0):
        raise ValueError(f"--env_heights takes LO:HI:STEP mm with 0 < LO <= HI and STEP > 0, got {text!r}")
    n = int(np.floor((hi - lo) / step + 1e-9)) + 1
    return [round(lo + k * step, 6) for k in range(n)]


def swap_receiver(plan, name: str, package: str, relation: str = "inside") -> list:
    """In place, every env: receiver ``name`` replaced by the catalogue package ``package`` as SB-VRB swaps a target
    (``sb_vrb._swap_target``: same slot and support, the relation's orientation, shrunk to RECEIVER_MAX_DIM), so a
    cell holds one receiver asset in every env. Returns the notes."""
    from realm.config.shared import RECEIVER_MAX_DIM
    from realm.environments.legalize import replace_on_support
    from realm.environments.object_specs import spec_from_entry
    from realm.environments.perturbations.receivers import support_orientation
    from realm.environments.planner import default_catalog
    from realm.geometry import compose_pose

    entry = default_catalog().get(package)
    notes = []
    for i, spec in enumerate(plan.env_specs):
        old = spec.object(name)
        orientation = compose_pose([0, 0, 0], old.orientation, [0, 0, 0], support_orientation(entry, relation))[1]
        new = spec_from_entry(old.name, old.role, entry, old.position, orientation, maximum_dim=RECEIVER_MAX_DIM)
        moved = replace_on_support(spec, new)
        notes.append(f"env {i}: {name} is {package} ({relation})" + (" (moved to stay on the support)" if moved else ""))
    return notes


def make_room(spec, place, near_xy, keep=()) -> list:
    """``place()`` (a layout move that raises ``realm.placement.PlacementError`` when the table has no free spot), and
    while it raises, the distractor nearest ``near_xy`` removed from ``spec`` and ``place()`` tried again: the probe's
    plan makes room for a large receiver or an added object by clearing distractors, nearest first, never the main
    object, a target, a surface or a name in ``keep``. Returns the names removed (re-raises when none is left)."""
    from realm.placement import PlacementError

    removed = []
    while True:
        try:
            place()
            return removed
        except PlacementError:
            spare = [o for o in spec.objects if o.role == "distractor" and o.name not in set(keep)]
            if not spare:
                raise
            far = min(spare, key=lambda o: float(np.hypot(o.position[0] - near_xy[0], o.position[1] - near_xy[1])))
            spec.objects.remove(far)
            removed.append(far.name)


def remove_everywhere(plan, names) -> list:
    """Remove ``names`` from every env (what :func:`make_room` cleared in any env), so every env keeps one object list
    (Newton steps one topology per wave). Returns notes."""
    names = sorted(set(names))
    if not names:
        return []
    for spec in plan.env_specs:
        spec.objects = [o for o in spec.objects if o.name not in names]
    return [f"removed from every env to make room: {names}"]


def _keep_names(spec) -> set:
    "What :func:`make_room` never removes: the main object, a target, the orange and the block (dropped objects)."
    key = None
    try:
        key = orange_key()[0]
    except ValueError:
        pass
    return {o.name for o in spec.objects if o.role in ("main", "target") or o.name == BLOCK_NAME
            or (key is not None and registry_key(o) == key)}


def swap_receiver_from(plan, name: str, source: str) -> list:
    """In place, every env: receiver ``name`` replaced by a twin's object (``source`` = ``TASK:OBJECT``, as planned
    in that twin's Default env 0: kind, asset, size, orientation, fixed base), standing in the receiver's slot on the
    table (``legalize.replace_on_support``). The registry receivers the catalogue has no package row for (a mug, a
    wine glass, a tray of the twins). Returns the notes."""
    from realm.environments.legalize import replace_on_support

    task, obj = source.split(":", 1)
    tpl = plan_for(task).env_specs[0].object(obj)
    notes, cleared = [], set()
    for i, spec in enumerate(plan.env_specs):
        old = spec.object(name)
        new = copy.deepcopy(tpl)
        new.name, new.role = old.name, old.role
        new.position = [old.position[0], old.position[1], new.position[2]]
        new.rest_bottom_at(old.bottom)
        moved = []
        removed = make_room(spec, lambda spec=spec, new=new: moved.append(replace_on_support(spec, copy.deepcopy(new))),
                            old.position[:2], _keep_names(spec))
        notes.append(f"env {i}: {name} is {source} ({asset_label(new)})"
                     + (" (moved to stay on the support)" if moved and moved[-1] else "")
                     + (f"; removed to make room: {removed}" if removed else ""))
        cleared |= set(removed)
    return notes + remove_everywhere(plan, cleared)


def landing(height: float, speed: float, dt: float, shell: float, g: float = 9.81) -> dict:
    """When a body released ``height`` above the floor at downward ``speed`` first comes within ``shell`` of it, on
    a fixed step ``dt`` integrated as both engines do (velocity, then position: semi-implicit Euler):
    ``step`` (physics steps after the release), ``phase`` (the fraction of that step at which the straight path
    between the two step poses crosses the shell: 0 just after the previous step, -> 1 just before this one),
    ``impact_speed`` (at that step), ``step_travel`` (impact speed x dt: how far it moves per step there),
    ``gap`` (its distance to the floor at that step; < 0: already below the floor top when the shell is first
    entered) and ``travel_over_shell`` (step_travel / shell)."""
    gap_prev, k, v = float(height), 0, float(speed)
    if gap_prev <= shell:
        return dict(step=0, phase=0.0, impact_speed=v, step_travel=v * dt, gap=gap_prev, shell=shell,
                    travel_over_shell=(v * dt / shell) if shell > 0 else None)
    while True:
        k += 1
        v = speed + g * k * dt
        gap = gap_prev - v * dt
        if gap <= shell:
            break
        gap_prev = gap
    return dict(step=k, phase=float((gap_prev - shell) / (gap_prev - gap)), impact_speed=float(v),
                step_travel=float(v * dt), gap=float(gap), shell=float(shell),
                travel_over_shell=float(v * dt / shell) if shell > 0 else None)


def shell_of(census_receiver: dict, census_object: dict) -> dict:
    """The contact shell of a receiver / object pair from the census as delivered: ``contact`` the sum of both
    contact offsets (PhysX ``contactOffset``; Newton ``shape_margin``) plus both rest offsets / gaps (PhysX
    ``restOffset``; Newton ``shape_gap``), the distance at which the pair first generates a contact (Newton: margin +
    gap; PhysX: contact offsets; the rest offsets are where it comes to rest, given separately)."""
    def one(c, key):
        vals = (c or {}).get(key)
        if isinstance(vals, list) and vals:
            return float(max(vals))
        auth = (c or {}).get("authored_" + key)
        return float(max(auth)) if isinstance(auth, list) and auth else None

    cr, cx, rr, rx = (one(census_receiver, "contact_offset"), one(census_object, "contact_offset"),
                      one(census_receiver, "rest_offset"), one(census_object, "rest_offset"))
    if None in (cr, cx, rr, rx):
        return dict(contact=None, rest=None, shell=None, parts=[cr, cx, rr, rx])
    newton = (census_receiver or {}).get("engine") == "newton"
    contact = (cr + cx + rr + rx) if newton else (cr + cx)
    return dict(contact=contact, rest=rr + rx, shell=cr + cx + rr + rx, parts=[cr, cx, rr, rx])


#: Probe-only toggles (A-R42.3): flag -> what it authors before the physics reset, PhysX only unless noted.
TOGGLES = {
    "ccd": "physxRigidBody:enableCCD on the dropped object's bodies + PhysxCfg.enable_ccd on the scene",
    "receiver_collider": "physics:approximation on the receiver's colliders (e.g. convexDecomposition)",
    "sdf_resolution": "physxSDFMeshCollision:sdfResolution on the receiver's (and object's) SDF colliders",
    "sdf_margin": "physxSDFMeshCollision:sdfMargin on the receiver's (and object's) SDF colliders",
    "contact_offset": "physxCollision:contactOffset on the receiver's and the object's colliders",
    "depen_cap": "physxRigidBody:maxDepenetrationVelocity on the dropped object and the receiver",
    "physics_hz": "the physics step rate (both engines; 240 = substeps x2, decimation 16): diagnostic",
    "strip_ribs": "A-R45.4, probe only: the receiver's collider triangles that stand inside its walls above its floor "
                  "(ribs, dividers) removed from the stage's collision mesh before sim.reset (thin_floor_probe.interior_rib_faces)",
    "offset_rule": "the A-R43 thin-floor rule: the receiver's contact offset = v_ref x dt - thickness + margin where "
                   "its measured thickness < thin_x (the shipped realm.sim.colliders.thin_floor, its constants unless overridden)",
}


def toggle_label(toggles: dict) -> str:
    "``shipped`` or ``key=value,...`` of the toggles set."
    on = {k: (v if not isinstance(v, dict) else "on") for k, v in (toggles or {}).items() if v is not None}
    return ",".join(f"{k}={v}" for k, v in sorted(on.items())) or "shipped"


# ----------------------------------------------------------------------------------------------------------------
# host: per-env metrics from a row's series (the summary's source of truth)
# ----------------------------------------------------------------------------------------------------------------
def _arr(x, shape=None):
    a = np.asarray(x if x is not None else [], float)
    return a.reshape(shape) if shape is not None and a.size else a


def env_metrics(env_row: dict) -> dict:
    """One env of a row (module docstring). ``env_row``: ``geometry`` (floor_max / floor_min offsets, container,
    height_m, release_root, receiver_release_root or None, fit) and the series: ``t``, ``x_root`` (S, 3), ``x_speed``,
    ``r_root`` / ``r_speed`` (None for a receiver without a dynamic body); ``tb``, ``x_lo`` / ``x_hi`` / ``r_lo`` /
    ``r_hi`` (B, 3) collider boxes, env frame; ``fault`` (divergence code, 0 none)."""
    g = env_row["geometry"]
    t, tb = _arr(env_row["t"]), _arr(env_row["tb"])
    x_root, x_speed = _arr(env_row["x_root"], (-1, 3)), _arr(env_row["x_speed"])
    x_lo, x_hi = _arr(env_row["x_lo"], (-1, 3)), _arr(env_row["x_hi"], (-1, 3))
    r_lo, r_hi = _arr(env_row["r_lo"], (-1, 3)), _arr(env_row["r_hi"], (-1, 3))
    height = float(g["height_m"])
    release = np.asarray(g["release_root"], float)
    finite_b = np.isfinite(x_lo).all(1) & np.isfinite(x_hi).all(1) & np.isfinite(r_lo).all(1) & np.isfinite(r_hi).all(1)
    if g["container"]:
        floor_max, floor_min = r_lo[:, 2] + g["floor_max"], r_lo[:, 2] + g["floor_min"]
    else:
        floor_max = floor_min = r_hi[:, 2]
    thickness = floor_min - r_lo[:, 2]
    through_tol = np.maximum(PASS_MIN_M, 0.5 * thickness)
    centre = (x_lo[:, :2] + x_hi[:, :2]) / 2
    inside = finite_b & (centre >= r_lo[:, :2]).all(1) & (centre <= r_hi[:, :2]).all(1)
    pen = np.where(inside, floor_min - x_lo[:, 2], -np.inf)
    deep = inside & (pen > through_tol)
    contact = np.flatnonzero(inside & (x_lo[:, 2] <= floor_max + CONTACT_GAP_M))
    tc = float(tb[contact[0]]) if contact.size else None
    finite_x = bool(np.isfinite(x_root).all() and np.isfinite(x_speed).all())
    after = t > tc if tc is not None else np.zeros(len(t), bool)
    before = (t <= tc + 1e-9) if tc is not None else np.zeros(len(t), bool)
    impact = float(np.nan_to_num(x_speed[before], nan=np.inf).max()) if before.any() else None   # approach speed
    # R2.3's ejection rule (rest_credit_summary.ejection_split): the object's settle height is where it rests, h
    # below its release; the receiver's is its height at the release
    rest = release - np.array([0.0, 0.0, height])
    end_x = x_root[-1] if len(x_root) else np.full(3, np.nan)
    ej_x, fell_x = ejection_split([rest[2]], x_root[:, 2:3], x_speed[:, None], [float(np.linalg.norm(end_x - rest))],
                                  [finite_x])
    rose_x = bool(after.any() and np.nan_to_num(x_root[after, 2], nan=np.inf).max() > release[2] + THROWN_UP_M)
    r_root = env_row.get("r_root")
    ej_r = fell_r = rose_r = False
    r_moved = r_peak = None
    if r_root is not None and g.get("receiver_release_root") is not None:
        r_root, r_speed = _arr(r_root, (-1, 3)), _arr(env_row["r_speed"])
        r0 = np.asarray(g["receiver_release_root"], float)
        finite_r = bool(np.isfinite(r_root).all() and np.isfinite(r_speed).all())
        r_moved = float(np.linalg.norm(r_root[-1] - r0)) if finite_r else float("inf")
        e, f = ejection_split([r0[2]], r_root[:, 2:3], r_speed[:, None], [r_moved], [finite_r])
        ej_r, fell_r = bool(e[0]), bool(f[0])
        rose_r = bool(np.nan_to_num(r_root[:, 2], nan=np.inf).max() > r0[2] + THROWN_UP_M)
        r_peak = float(np.nan_to_num(r_speed, nan=np.inf).max()) if len(r_speed) else None
    fault = int(env_row.get("fault") or 0)
    end = len(tb) - 1
    inside_end = bool(end >= 0 and inside[end])
    pen_end = float(pen[end]) if inside_end else None
    gap_end = float(x_lo[end, 2] - floor_max[end]) if end >= 0 and finite_b[end] else None
    pass_through = bool(deep.any())
    # through a wall (``--check walls``): outside the receiver's footprint while wholly below its rim, at any sample
    below_rim = finite_b & (x_hi[:, 2] < r_hi[:, 2] - CONTACT_GAP_M)
    through_wall = bool((~inside & below_rim & finite_b).any()) if len(tb) else False
    ejected_object = bool(ej_x[0]) or rose_x
    ejected_receiver = ej_r or fell_r or rose_r
    supported = bool(finite_x and fault == 0 and inside_end and not pass_through and gap_end is not None
                     and gap_end <= SUPPORT_TOL_M and not ejected_receiver)
    # A-R43 severity split of a pass-through: ``fell_through`` -- it ends below the floor (by more than the tolerance)
    # or out of the receiver, or is flung; ``recovered_dip`` -- it went deeper than the tolerance below the floor at
    # some sample but ends resting on the floor inside (``supported_end``: supported ignoring that transient dip)
    end_ok = bool(finite_x and fault == 0 and inside_end and gap_end is not None and gap_end <= SUPPORT_TOL_M
                  and (pen_end is None or pen_end <= float(through_tol[-1])) and not ejected_receiver)
    fell_through = bool(pass_through and not (end_ok and not ejected_object))
    recovered_dip = bool(pass_through and not fell_through)
    return dict(max_penetration_m=max(0.0, float(pen[inside].max())) if inside.any() else None,
                end_penetration_m=pen_end, end_gap_m=gap_end, through_tol_m=float(through_tol[0]) if len(tb) else None,
                pass_through=pass_through, through_wall=through_wall, left_receiver=not inside_end, contact_t=tc, impact_speed=impact,
                peak_speed=float(np.nan_to_num(x_speed, nan=np.inf).max()) if len(x_speed) else None,
                peak_speed_after_contact=(float(np.nan_to_num(x_speed[after], nan=np.inf).max())
                                          if after.any() else None),
                ejected_object=ejected_object, object_fell_off_support=bool(fell_x[0]) and not ejected_object,
                object_thrown_up=rose_x, ejected_receiver=ejected_receiver, receiver_thrown_up=rose_r,
                receiver_fell_off_support=fell_r, receiver_moved_m=r_moved, receiver_peak_speed=r_peak,
                ejected=ejected_object or ejected_receiver, fault=fault, finite=finite_x,
                supported=supported, fit=bool(g.get("fit", True)), fell_through=fell_through,
                recovered_dip=recovered_dip, supported_end=bool(end_ok and not ejected_object))


# ----------------------------------------------------------------------------------------------------------------
# GPU: collider boxes, census, one row
# ----------------------------------------------------------------------------------------------------------------
def _np(x):
    from tooling.physics.drawer_probe import _np as host

    return host(x)


def _leaf(env, i, name):
    hd = env.h.env_objects[i][name]
    leaf = hd.asset.cfg.prim_path.rsplit("/", 1)[-1] if hd.asset is not None else name
    return f"/World/envs/env_{i}/{leaf}"


#: :class:`Colliders` pseudo-name: the robot's inner-finger colliders (``hand_probe.is_pad``: pads and tips).
PADS = "robot_pads"


class Colliders:
    """Env-frame boxes of the delivered colliders of named objects in every env, read from the engine: PhysX the
    stage's colliders under each object's prim carried by one rigid-body view's transforms (``rest_credit_probe``'s
    step-0 read), Newton the model's shape bounds at ``state_0`` (``twin_engines.shape_bounds``). :data:`PADS`: the
    robot's finger pads (VERIFY-IN-CONTAINER: a rigid-body view over articulation links)."""

    def __init__(self, env, family, names):
        from tooling.physics.hand_probe import is_pad

        self.env, self.family, self.names, self.n = env, family, list(names), env.num_envs
        self.origins = np.asarray(env._origins, float)
        self.prefix = {(i, name): (f"/World/envs/env_{i}/Robot" if name == PADS else _leaf(env, i, name))
                       for i in range(self.n) for name in self.names}
        keep = {k: ((lambda lab, p=p: is_pad(lab, p)) if k[1] == PADS else (lambda lab: True))
                for k, p in self.prefix.items()}
        if family == "newton":
            from realm.sim import newton_access
            from tooling.physics.twin_engines import under

            labels = [str(v) for v in newton_access.model().shape_label]
            self.labels = labels
            self.rows = {k: np.array([s for s, lab in enumerate(labels) if under(lab, p) and keep[k](lab)], int)
                         for k, p in self.prefix.items()}
            return
        from isaaclab_physx.physics import PhysxManager

        from tooling.physics.twin_engines import usd_colliders

        stage = env.h.scene.stage
        bodies, self.shapes = [], {}
        for k, p in self.prefix.items():
            (b, _), shapes, _ = usd_colliders(stage, root=p, extra_roots=())
            self.shapes[k] = [dict(s, body_path=b[s["body"]] if s["body"] >= 0 else None) for s in shapes
                              if keep[k](s["path"])]
            used = {s["body_path"] for s in self.shapes[k] if s["body_path"] is not None}
            bodies += [x for x in b if x in used and x not in bodies]
        self.bodies = bodies
        self.view = PhysxManager.get_physics_sim_view().create_rigid_body_view(bodies) if bodies else None
        paths = [str(v) for v in getattr(self.view, "prim_paths", [])]
        self.order = {b: paths.index(b) for b in bodies}

    def bounds(self) -> dict:
        "``{name: (lower (N, 3), upper (N, 3))}`` env frame; NaN where an env has no collider of it."
        out = {name: (np.full((self.n, 3), np.nan), np.full((self.n, 3), np.nan)) for name in self.names}
        if self.family == "newton":
            from realm.sim import newton_access
            from tooling.physics.twin_engines import shape_bounds

            lower, upper = shape_bounds(newton_access.model(), newton_access.state_0().body_q)
            for (i, name), rows in self.rows.items():
                rows = rows[lower[rows, 0] <= upper[rows, 0]] if rows.size else rows
                if rows.size:
                    out[name][0][i] = lower[rows].min(0) - self.origins[i]
                    out[name][1][i] = upper[rows].max(0) - self.origins[i]
            return out
        from tooling.physics.twin_engines import primitive_bounds, quat_matrix

        poses = _np(self.view.get_transforms()).reshape(-1, 7) if self.view is not None else None
        for (i, name), shapes in self.shapes.items():
            lo, hi = [], []
            for s in shapes:
                if s["body_path"] is None:
                    a, b = primitive_bounds(s)
                else:
                    pose = poses[self.order[s["body_path"]]]
                    a, b = primitive_bounds(s, quat_matrix(pose[3:]), pose[:3])
                lo.append(a)
                hi.append(b)
            if lo:
                out[name][0][i] = np.min(lo, 0) - self.origins[i]
                out[name][1][i] = np.max(hi, 0) - self.origins[i]
        return out


SDF_ATTRS = ("physxSDFMeshCollision:sdfResolution", "physxSDFMeshCollision:sdfSubgridResolution",
             "physxSDFMeshCollision:sdfMargin", "physxSDFMeshCollision:sdfNarrowBandThickness")


def _values(values, digits=5):
    return sorted({round(float(v), digits) for v in values if v is not None and np.isfinite(float(v))})


def collider_census(env, family, colliders, name) -> dict:
    "Env 0's delivered colliders of ``name`` (module docstring); errors are recorded, never raised."
    prefix = colliders.prefix[(0, name)]
    out = dict(engine=family, prim=prefix)
    try:
        if family == "newton":
            import newton

            from realm.sim import newton_access
            from tooling.physics.delivery_census import _arr as field

            model = newton_access.model()
            rows = colliders.rows[(0, name)]
            stype, flags = field(model, "shape_type"), field(model, "shape_flags")
            margin = field(model, "shape_contact_margin", "shape_margin")
            gap = field(model, "shape_thickness", "shape_gap")
            bodies = field(model, "shape_body")
            kinds = Counter(newton.GeoType(int(stype[s])).name for s in rows)
            out.update(collider=dict(kinds), shapes=int(len(rows)),
                       colliding=int(sum(1 for s in rows if flags is not None and int(flags[s]) & 2)),
                       dynamic=bool(bodies is not None and (bodies[rows] >= 0).any()),
                       contact_offset=_values(margin[rows]) if margin is not None else None,
                       rest_offset=_values(gap[rows]) if gap is not None else None,
                       offset_fields="shape_margin / shape_gap (or shape_contact_margin / shape_thickness)")
            return out
        from tooling.physics.delivery_census import collision_prims

        stage = env.h.scene.stage
        prims = collision_prims(stage, [prefix])
        out.update(collider=dict(Counter(c["collider"] for c in prims)), prims=len(prims),
                   vertices=int(sum(c["vertices"] or 0 for c in prims)),
                   authored_contact_offset=_values(c["contact_offset"] for c in prims) or "unauthored",
                   authored_rest_offset=_values(c["rest_offset"] for c in prims) or "unauthored")
        sdf = {}
        for c in prims:
            owner = stage.GetPrimAtPath(c["owner"])
            for attr in SDF_ATTRS:
                a = owner.GetAttribute(attr) if owner else None
                if a and a.HasAuthoredValue():
                    sdf.setdefault(attr.split(":")[1], set()).add(a.Get())
        out["sdf"] = {k: sorted(v) for k, v in sdf.items()}
        mine = [b for b in colliders.bodies if b == prefix or b.startswith(prefix + "/")]
        out["dynamic"] = bool(mine)
        if mine and colliders.view is not None:
            view = colliders.view
            offsets = _np(view.get_contact_offsets()).reshape(len(colliders.bodies), -1)
            rests = _np(view.get_rest_offsets()).reshape(len(colliders.bodies), -1)
            rows = [colliders.order[b] for b in mine]
            real = offsets[rows] > 0          # the view pads every body to its widest with zero slots
            out.update(engine_shapes=int(real.sum()), contact_offset=_values(offsets[rows][real]),
                       rest_offset=_values(rests[rows][real]))
        else:
            out["engine_offsets"] = "static collider: not in the rigid-body view (authored or PhysX's default)"
    except Exception as exc:  # noqa: BLE001 - a census records what it cannot read
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def install_toggles(toggles: dict, receiver_names, object_names, events: dict, dt: float | None = None) -> None:
    """Probe-only (:data:`TOGGLES`): wrap ``scene_builder._reset_physics`` so that, just before ``sim.reset()``, the
    receivers' and the dropped objects' prims under every env (an env child named after the object, or a per-env
    variant of it) get the toggled attributes; ``events`` gets the counts per attribute and the instance proxies
    that could not be edited. Installed inside the launched app (``scene_builder`` imports pxr at module scope).
    ``contact_offset`` goes on the receiver alone with ``offset_side`` = receiver (PhysX sums both shapes' offsets).
    ``offset_rule`` ({v_ref, margin, thin_x}): per env, the receiver's delivered colliders are read from the stage
    (the shipped ``spawn_normalize.thin_floor_triangles``), their thickness measured (``thin_floor.floor_wall_thickness``) and
    the rule's contact offset (``thin_floor_probe.rule_offset``: the shipped rule, overrides applied) authored on the
    receiver's colliders where it applies; ``events["offset_rule"]`` lists env, thickness, offset.
    VERIFY-IN-CONTAINER: each attribute reaches the engine (PhysX parses them at ``sim.reset()``)."""
    attrs = {k: v for k, v in toggles.items() if v is not None and k not in ("physics_hz", "scope", "offset_side")}
    if not attrs:
        return
    from realm.sim import presets, scene_builder
    from realm.sim.layout import VARIANT_SEP

    if attrs.get("ccd"):
        presets.DROID_PHYSX["enable_ccd"] = True       # PhysxCfg(enable_ccd=...), this process only
    reset_physics = scene_builder._reset_physics
    receivers_, objects_ = set(receiver_names), set(object_names)
    if toggles.get("scope") == "none":
        receivers_, objects_ = set(), set()
    both = (toggles.get("offset_side") or "both") == "both"
    rule = attrs.get("offset_rule")

    def _reset_physics(sim, scene, provider):
        from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

        from realm.sim.spawn_normalize import thin_floor_triangles
        from tooling.physics.thin_floor_probe import floor_wall_thickness, rule_offset

        counts, rule_rows = Counter(), []
        for e, env_path in enumerate(scene.env_prim_paths):
            for child in scene.stage.GetPrimAtPath(env_path).GetChildren():
                base = child.GetName().split(VARIANT_SEP)[0]
                role = "receiver" if base in receivers_ else "object" if base in objects_ else None
                if role is None:
                    continue
                if attrs.get("strip_ribs") and role == "receiver":
                    rule_rows.append(strip_ribs(child, e))
                rule_offset_m = None
                if rule and role == "receiver":
                    colliders = [p for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies())
                                 if p.HasAPI(UsdPhysics.CollisionAPI)]
                    current = [p.GetAttribute("physxCollision:contactOffset").Get() for p in colliders
                               if p.GetAttribute("physxCollision:contactOffset")
                               and p.GetAttribute("physxCollision:contactOffset").HasAuthoredValue()]
                    try:
                        fw = floor_wall_thickness(thin_floor_triangles(child))
                    except Exception as exc:  # noqa: BLE001 - a side record; the rule then does not apply
                        fw = dict(thickness=None, error=f"{type(exc).__name__}: {exc}")
                    rule_offset_m = rule_offset(fw.get("thickness"), float(dt), rule["v_ref"], rule["margin"],
                                                rule["thin_x"], current=max(current) if current else None,
                                                cap=rule.get("cap"))
                    rule_rows.append(dict(env=e, prim=str(child.GetPath()), floor=fw.get("floor"),
                                          wall=fw.get("wall"), thickness=fw.get("thickness"),
                                          authored_contact_offset=max(current) if current else None,
                                          offset=rule_offset_m, error=fw.get("error")))
                for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies()):
                    body = p.HasAPI(UsdPhysics.RigidBodyAPI)
                    coll = p.HasAPI(UsdPhysics.CollisionAPI)
                    if not (body or coll):
                        continue
                    if p.IsInstanceProxy():
                        counts[f"{role}:instance_proxy_skipped"] += 1
                        continue
                    if body and role == "object" and attrs.get("ccd"):
                        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateEnableCCDAttr(True)
                        counts["object:enableCCD"] += 1
                    if body and attrs.get("depen_cap") is not None:
                        PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateMaxDepenetrationVelocityAttr(
                            float(attrs["depen_cap"]))
                        counts[f"{role}:maxDepenetrationVelocity"] += 1
                    if not coll:
                        continue
                    if attrs.get("contact_offset") is not None and (both or role == "receiver"):
                        PhysxSchema.PhysxCollisionAPI.Apply(p).CreateContactOffsetAttr(float(attrs["contact_offset"]))
                        counts[f"{role}:contactOffset"] += 1
                    if rule_offset_m is not None:
                        PhysxSchema.PhysxCollisionAPI.Apply(p).CreateContactOffsetAttr(float(rule_offset_m))
                        counts["receiver:contactOffset(rule)"] += 1
                    approx = p.GetAttribute("physics:approximation")
                    approx = str(approx.Get()) if approx and approx.Get() is not None else None
                    if role == "receiver" and attrs.get("receiver_collider"):
                        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr().Set(attrs["receiver_collider"])
                        counts[f"receiver:approximation={attrs['receiver_collider']}"] += 1
                        approx = attrs["receiver_collider"]
                    if approx == "sdf" and (attrs.get("sdf_resolution") or attrs.get("sdf_margin") is not None):
                        api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(p)
                        if attrs.get("sdf_resolution"):
                            api.CreateSdfResolutionAttr(int(attrs["sdf_resolution"]))
                            counts[f"{role}:sdfResolution"] += 1
                        if attrs.get("sdf_margin") is not None:
                            p.CreateAttribute("physxSDFMeshCollision:sdfMargin", Sdf.ValueTypeNames.Float).Set(
                                float(attrs["sdf_margin"]))
                            counts[f"{role}:sdfMargin"] += 1
        events["toggle_counts"] = dict(counts)
        if attrs.get("strip_ribs"):
            events["strip_ribs"] = [r for r in rule_rows if "stripped" in r]
            rule_rows[:] = [r for r in rule_rows if "stripped" not in r]
        if rule:
            events["offset_rule"] = dict(rule, dt=dt, envs=rule_rows)
        return reset_physics(sim, scene, provider)

    scene_builder._reset_physics = _reset_physics


def strip_ribs(child, env_index) -> dict:
    """``--probe_strip_ribs``: remove :func:`thin_floor_probe.interior_rib_faces` from every collision mesh under the
    receiver prim ``child`` on the stage (its topology rewritten as triangles; the asset file is untouched). Returns
    what was stripped. VERIFY-IN-CONTAINER: PhysX cooks the receiver's SDF from the edited mesh at sim.reset()."""
    from pxr import Usd, UsdGeom, UsdPhysics, Vt

    from realm.sim.spawn_normalize import thin_floor_triangles
    from tooling.physics.thin_floor_probe import interior_rib_faces, probe_reading
    from tooling.placement.top_profiles import _mesh_triangles

    fw = probe_reading(thin_floor_triangles(child))
    cache = UsdGeom.XformCache()
    out = dict(env=env_index, prim=str(child.GetPath()), stripped=0, kept=0, meshes=0,
               floor_top_min=fw.get("floor_top_min"))
    for p in Usd.PrimRange(child, Usd.TraverseInstanceProxies()):
        if not (p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)) or p.IsInstanceProxy():
            continue
        points, faces = _mesh_triangles(p, cache, 1.0)
        if points is None:
            continue
        drop = interior_rib_faces(points, faces, fw)
        keep = faces[~drop]
        mesh = UsdGeom.Mesh(p)
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(keep)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(v) for v in keep.reshape(-1)]))
        out["stripped"] += int(drop.sum())
        out["kept"] += int(len(keep))
        out["meshes"] += 1
    return out


def roots(handles, origins):
    """(positions (N, 3) env frame, speeds (N,)) of one object handle per env, one host copy per asset; NaN for a
    handle without a dynamic body."""
    pos, speed, cache = np.full((len(handles), 3), np.nan), np.full(len(handles), np.nan), {}
    for i, hd in enumerate(handles):
        if hd.asset is None or hd.inst < 0:
            continue
        key = id(hd.asset)
        if key not in cache:
            k = hd.asset.num_instances
            cache[key] = (_np(hd.asset.data.root_pos_w).reshape(k, 3), _np(hd.asset.data.root_lin_vel_w).reshape(k, 3))
        p, v = cache[key]
        pos[i], speed[i] = p[hd.inst] - origins[i], float(np.linalg.norm(v[hd.inst]))
    return pos, speed


def height_tag(height_mm) -> str:
    "Label part for one drop height (mm) or a per-env height list (``--env_heights``)."
    return f"{float(height_mm):g}" if np.ndim(height_mm) == 0 else "per_env"


def drop_row(env, run, colliders, receiver, obj, height_mm, speed, drop_s=DROP_S, shell=None, lateral=None,
             hold=False, beside_wall=None, wall_m=None, stats=False) -> dict:
    """One row of the series (module docstring): release, record, metrics per env. ``height_mm``: one height, or
    one per env (``--env_heights``); ``shell``: :func:`shell_of` of the pair, for each env's :func:`landing`.
    ``lateral`` (m/s, ``--check walls``): released ``height_mm`` above the floor and sent along the receiver's own +x
    axis into its wall. ``hold`` (``--check scoring``): the object is put back at its release pose at rest after every
    physics step (held still, as a gripper would; no gripper, so a placement predicate that ignores the release is
    exercised too); each physics step records how far the step moved it before it is put back (``x_step``), each
    control step the scorer's predicates (:func:`predicates`). ``beside_wall`` (m): the object's +x face that far
    from the receiver's inner +x wall face (``wall_m``: that face's distance from the collider box centre, measured
    on the colliders, ``thin_floor_probe.inner_faces``) instead of centred. ``stats``: PhysX's
    scene statistics every control step (:func:`physx_scene_stats`)."""
    import torch

    from realm.sim.arrays import N as host

    h, n = env.h, env.num_envs
    origins = np.asarray(env._origins, float)
    hx = [h.env_objects[i][obj] for i in range(n)]
    hr = [h.env_objects[i][receiver] for i in range(n)]
    box = colliders.bounds()
    (xlo, xhi), (rlo, rhi) = box[obj], box[receiver]
    heights = np.broadcast_to(np.asarray(height_mm, float), (n,)) / 1000.0
    r_pos, _ = roots(hr, origins)
    dt = float(h.dt)
    envs, held = [], []
    for i in range(n):
        spec = env.plan.env_specs[i]
        height = float(heights[i])
        so = support_offsets(spec.object(receiver), spec.object(obj))
        support = (rlo[i, 2] + so["floor_max"]) if so["container"] else rhi[i, 2]
        aim = (rlo[i, :2] + rhi[i, :2]) / 2 + np.asarray(so["offset_xy"], float)
        if beside_wall is not None:   # ``wall_m``: the inner +x face's distance from the collider box centre
            aim[0] = (rlo[i, 0] + rhi[i, 0]) / 2 + float(wall_m) - float(beside_wall) - (xhi[i, 0] - xlo[i, 0]) / 2
        shift = np.r_[aim - (xlo[i, :2] + xhi[i, :2]) / 2, support + height - xlo[i, 2]]
        pose = host(hx[i].asset.data.root_pose_w)[hx[i].inst].astype(float).copy()
        pose[:3] = pose[:3] + shift
        ids = torch.tensor([hx[i].inst], device=h.device)
        hx[i].asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose[None], dtype=torch.float32,
                                                                           device=h.device), env_ids=ids)
        vel = torch.zeros(1, 6, device=h.device)
        vel[0, 2] = -float(speed)
        if lateral is not None:
            from realm.geometry import quat_rows_xyzw

            axis = np.array(quat_rows_xyzw(tuple(spec.object(receiver).orientation)))[:, 0]   # its own x, env frame
            axis[2] = 0.0
            vel[0, :3] = torch.as_tensor(float(lateral) * axis / max(np.linalg.norm(axis), 1e-9), device=h.device)
        hx[i].asset.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        held.append(pose.copy())
        dynamic = hr[i].asset is not None and hr[i].inst >= 0
        envs.append(dict(env=i, receiver_asset=asset_label(spec.object(receiver)), object_asset=asset_label(
            spec.object(obj)), geometry=dict(so, height_m=height, speed_mps=float(speed), fit=fits(
                spec.object(receiver), spec.object(obj)), release_root=(pose[:3] - origins[i]).tolist(),
                receiver_release_root=r_pos[i].tolist() if dynamic else None,
                support_z=float(support), receiver_lower=rlo[i].tolist(), receiver_upper=rhi[i].tolist(),
                object_lower_before=xlo[i].tolist(), object_upper_before=xhi[i].tolist(), dt=dt,
                shell=shell, landing=None if not shell or shell.get("shell") is None else landing(
                    height, float(speed), dt, shell["shell"])),
            t=[], x_root=[], x_speed=[], r_root=[] if dynamic else None, r_speed=[] if dynamic else None,
            tb=[], x_lo=[], x_hi=[], r_lo=[], r_hi=[], x_step=[] if hold else None))
    controls = []
    k = [0]
    original = h.scene.update

    def sample_boxes(t):
        b = colliders.bounds()
        for i, e in enumerate(envs):
            e["tb"].append(t)
            e["x_lo"].append(b[obj][0][i].round(6).tolist())
            e["x_hi"].append(b[obj][1][i].round(6).tolist())
            e["r_lo"].append(b[receiver][0][i].round(6).tolist())
            e["r_hi"].append(b[receiver][1][i].round(6).tolist())

    def update(step_dt):
        original(step_dt)
        k[0] += 1
        t = k[0] * dt
        xp, xs = roots(hx, origins)
        rp, rs = roots(hr, origins)
        for i, e in enumerate(envs):
            e["t"].append(round(t, 5))
            e["x_root"].append(xp[i].round(6).tolist())
            e["x_speed"].append(round(float(xs[i]), 5))
            if e["r_root"] is not None:
                e["r_root"].append(rp[i].round(6).tolist())
                e["r_speed"].append(round(float(rs[i]), 5))
        if t <= FINE_S + 1e-9 or k[0] % COARSE_EVERY == 0:
            sample_boxes(round(t, 5))
        if hold:
            for i, e in enumerate(envs):
                e["x_step"].append(round(float(np.linalg.norm(xp[i] - (held[i][:3] - origins[i]))), 7))
                ids = torch.tensor([hx[i].inst], device=h.device)
                hx[i].asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(
                    held[i][None], dtype=torch.float32, device=h.device), env_ids=ids)
                hx[i].asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=h.device),
                                                             env_ids=ids)

    h.scene.update = update
    tag = f"drop_{receiver}_{obj}_{height_tag(height_mm)}"
    try:
        for _ in range(int(np.ceil(drop_s / float(h.control_dt)))):
            t0 = time.time()
            run.step(tag)
            c = dict(step_s=round(time.time() - t0, 4))
            if hold:
                c["predicates"] = predicates(env)
            if stats:
                c["physx"] = physx_scene_stats()
            controls.append(c)
    finally:
        h.scene.update = original
    if not envs[0]["tb"] or envs[0]["tb"][-1] != round(k[0] * dt, 5):
        sample_boxes(round(k[0] * dt, 5))
    faults = np.asarray(env.divergence).astype(int).tolist()
    for i, e in enumerate(envs):
        e["fault"] = faults[i]
        e["metrics"] = env_metrics(e)
    return dict(receiver=receiver, object=obj, height_mm=(float(height_mm) if np.ndim(height_mm) == 0 else None),
                speed_mps=float(speed), dt=dt, steps=k[0], envs=envs, lateral_mps=lateral, hold=hold,
                beside_wall_m=beside_wall, controls=controls)


def predicates(env) -> dict:
    """The scorer's own predicates on this step's inputs (``ladder.STAGE_CHECKS`` TOUCH / GRASP / PLACE_INTO /
    PLACE_ONTO, ``ladder._supported``, PLACE_INTO's geometry, the main object's sensor support where the engine reads
    it), the ladder's stage flags, and the contact forces the reader holds (main / target / finger force, robot-env
    contact). Per env lists; an unreadable entry is recorded as its error."""
    from realm.environments import ladder as L

    out = {}
    try:
        sc = env.reader.scorer.one
        x, n = sc.inputs, env.num_envs
        ones = np.ones(n, bool)
        for stage in ("TOUCH", "GRASP", "PLACE_INTO", "PLACE_ONTO"):
            try:
                out[stage] = np.asarray(L.STAGE_CHECKS[stage](x, sc.reference, sc.rules, ones), bool).tolist()
            except Exception as exc:  # noqa: BLE001
                out[stage] = f"error: {type(exc).__name__}: {exc}"
        for name, fn in (("supported", lambda: L._supported(x)),
                         ("placement_geometry", lambda: L.PLACEMENT_GEOMETRY["PLACE_INTO"](x, sc.rules)),
                         ("sensor_support", lambda: x.supported() if "support" in x.PROVIDES else None)):
            try:
                v = fn()
                out[name] = None if v is None else np.broadcast_to(np.asarray(v, bool), (n,)).tolist()
            except Exception as exc:  # noqa: BLE001
                out[name] = f"error: {type(exc).__name__}: {exc}"
        names, done = env.reader.scorer.flags()
        out["ladder"] = {name: done[:, k].tolist() for k, name in enumerate(names)}
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    snap = getattr(env.reader, "_snapshot", None)
    for field in ("main_force", "target_force", "finger_force", "env_contact"):
        v = getattr(snap, field, None)
        if v is not None:
            a = np.asarray(v, float)
            out[field] = (a.reshape(a.shape[0], -1).max(axis=1) if a.ndim > 1 else a).round(6).tolist()
    return out


def physx_scene_stats() -> dict:
    """PhysX's scene statistics now (``omni.physx`` statistics interface: contact pairs, constraints, GPU memory),
    numeric fields only; ``error`` when unreadable. VERIFY-IN-CONTAINER: the interface and its field names."""
    try:
        import omni.usd
        from omni.physx import get_physx_statistics_interface
        from pxr import PhysicsSchemaTools, UsdPhysics, UsdUtils

        stage = omni.usd.get_context().get_stage()
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        scene = next(p for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
        from omni.physx.bindings._physx import PhysicsSceneStats

        # IPhysxStatistics.get_physx_scene_statistics(stage_id, path, stats) -> bool fills ``stats`` (the A-R43 cells
        # called it with two arguments: TypeError, no counts)
        st = PhysicsSceneStats()
        ok = get_physx_statistics_interface().get_physx_scene_statistics(
            stage_id, PhysicsSchemaTools.sdfPathToInt(scene.GetPath()), st)
        out = {k: getattr(st, k) for k in dir(st) if not k.startswith("_")
               and isinstance(getattr(st, k, None), (int, float))}
        return out if ok else dict(out, error="get_physx_scene_statistics returned False")
    except Exception as exc:  # noqa: BLE001
        return dict(error=f"{type(exc).__name__}: {exc}")


def hover_row(env, run, colliders, receiver, gap=0.005, hold_s=2.0) -> dict:
    """A-R43.3: the closed hand's finger pads ``gap`` above the top of the receiver's -x wall (its delivered collider
    box), held ``hold_s``: per control step the predicates (:func:`predicates`) and the receiver's root (drift). The
    gap reached is read from the pads' delivered colliders after the approach (two corrections)."""
    from tooling.physics import drawer_probe as dp

    n = env.num_envs
    origins = np.asarray(env._origins, float)
    hr = [env.h.env_objects[i][receiver] for i in range(n)]
    run.hold(dp.GRIP_STEPS, "hover_close", grip=-1.0)
    gaps = []
    for k in range(3):
        b = colliders.bounds()
        (rlo, rhi), (plo, phi) = b[receiver], b[PADS]
        target = np.c_[rlo[:, 0] + 0.004, (rlo[:, 1] + rhi[:, 1]) / 2, rhi[:, 2] + gap]
        pad = np.c_[(plo[:, :2] + phi[:, :2]) / 2, plo[:, 2]]
        gaps.append((plo[:, 2] - rhi[:, 2]).tolist())
        if k == 2:
            break
        ee = np.asarray(run.obs.ee_pos, float)
        goal = ee + (target - pad)
        if k == 0:
            run.move(goal + np.array([0, 0, 0.06]), "hover_above", max_steps=90)
        run.move(goal, f"hover_{k}", step=0.004, max_steps=60)
    r0, _ = roots(hr, origins)
    controls = []
    for _ in range(int(np.ceil(hold_s / float(env.h.control_dt)))):
        run.step("hover_hold")
        p, _ = roots(hr, origins)
        controls.append(dict(predicates=predicates(env), receiver_drift=np.linalg.norm(p - r0, axis=1).round(7).tolist()))
    return dict(receiver=receiver, object=PADS, hover=True, gap_m=gap, gaps_reached=gaps, controls=controls,
                envs=[], speed_mps=0.0, height_mm=None)


def row_line(stem, row) -> str:
    m = [e["metrics"] for e in row["envs"]]
    pen = max((x["max_penetration_m"] or 0.0) for x in m)
    h = "per-env" if row["height_mm"] is None else f"{row['height_mm']:g}mm"
    return (f"DROP {stem} {row['receiver']}<-{row['object']} h{h} v{row['speed_mps']:g}: "
            f"pass {sum(x['pass_through'] for x in m)} ejected {sum(x['ejected'] for x in m)} "
            f"faults {sum(bool(x['fault']) for x in m)} supported {sum(x['supported'] for x in m)}/{len(m)} "
            f"max pen {pen * 1000:.1f} mm")


def probe_stem(args, toggles) -> str:
    "The record's file stem: the cell, the receiver asset, the height sweep and the toggles when set."
    stem = f"drop__{args.task}__{args.kind}__{args.sim_preset}__s{args.seed}__n{args.num_envs}"
    if args.receiver_asset:
        stem += f"__r{args.receiver_asset}"
    if getattr(args, "receiver_from", None):
        stem += "__r" + args.receiver_from.replace(":", "-")
    if getattr(args, "check", "drop") != "drop":
        stem += f"__{args.check}"
    if args.env_heights:
        stem += "__h" + args.env_heights.replace(":", "-")
    label = toggle_label(toggles)
    return stem + ("" if label == "shipped" else "__" + label.replace("=", "").replace(",", "_"))


def parse_args(argv=None, launcher: bool = True):
    "(args, toggles); ``launcher`` False leaves Isaac Lab's launcher flags out (host tests)."
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if launcher:
        from realm.sim.launcher import add_realm_launcher_args

        add_realm_launcher_args(parser)
    if "--sim_preset" not in parser._option_string_actions:
        add_preset_args(parser)
    parser.add_argument("--task", choices=TWIN_TASKS, required=True)
    parser.add_argument("--kind", default="Default")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--receiver", default="all", help="comma list of receiver names, or all (module docstring)")
    parser.add_argument("--receiver_asset", default=None,
                        help="catalogue package that replaces the (one) receiver in every env, as SB-VRB swaps it")
    parser.add_argument("--receiver_relation", default="inside", choices=("inside", "on"))
    parser.add_argument("--object", default="main,orange", help="comma list: main, orange or object names")
    parser.add_argument("--heights", default=",".join(str(v) for v in HEIGHTS_MM),
                        help="drop heights (mm): the object's collider bottom above the receiver's support surface")
    parser.add_argument("--env_heights", default=None,
                        help="LO:HI:STEP mm: one row per object with its own height per env (sets --num_envs; "
                             "replaces --heights and the thrown row)")
    parser.add_argument("--throw_speed", type=float, default=THROW_SPEED_MPS,
                        help="downward speed (m/s) of the thrown row; 0 drops it")
    parser.add_argument("--throw_height", type=float, default=THROW_HEIGHT_MM, help="the thrown row's height (mm)")
    parser.add_argument("--drop_s", type=float, default=DROP_S, help="seconds recorded after each release")
    parser.add_argument("--probe_ccd", action="store_true", help=TOGGLES["ccd"])
    parser.add_argument("--probe_receiver_collider", default=None, help=TOGGLES["receiver_collider"])
    parser.add_argument("--probe_sdf_resolution", type=int, default=None, help=TOGGLES["sdf_resolution"])
    parser.add_argument("--probe_sdf_margin", type=float, default=None, help=TOGGLES["sdf_margin"] + " (m)")
    parser.add_argument("--probe_contact_offset", type=float, default=None, help=TOGGLES["contact_offset"] + " (m)")
    parser.add_argument("--probe_depen_cap", type=float, default=None, help=TOGGLES["depen_cap"] + " (m/s)")
    parser.add_argument("--probe_physics_hz", type=float, default=None, help=TOGGLES["physics_hz"])
    parser.add_argument("--probe_offset_side", default="both", choices=("both", "receiver"),
                        help="--probe_contact_offset on the receiver and the dropped object, or on the receiver alone")
    parser.add_argument("--probe_receiver_offset_rule", action="store_true", help=TOGGLES["offset_rule"])
    parser.add_argument("--probe_strip_ribs", action="store_true", help=TOGGLES["strip_ribs"])
    parser.add_argument("--probe_rule_vref", type=float, default=None, help="the rule's reference speed (m/s)")
    parser.add_argument("--probe_rule_margin", type=float, default=None, help="the rule's margin (m)")
    parser.add_argument("--probe_rule_x", type=float, default=None, help="the rule's thickness threshold (m)")
    parser.add_argument("--probe_rule_cap", type=float, default=None, help="the rule's maximum written offset (m)")
    parser.add_argument("--receiver_from", default=None,
                        help="TASK:OBJECT: a twin's object replaces the (one) receiver in every env (registry receivers)")
    parser.add_argument("--check", default="drop", choices=("drop", "walls", "scoring"),
                        help="drop (the series), walls (thrown into the +x wall from inside at --wall_speeds), "
                             "scoring (the main object held above the floor and beside the wall, and the hand hovering "
                             "over the wall: the scorer's predicates and contact forces)")
    parser.add_argument("--wall_speeds", default="0.25,0.5,1.0", help="--check walls: lateral speeds (m/s)")
    parser.add_argument("--contact_stats", action="store_true",
                        help="PhysX scene statistics every control step (the contact-buffer headroom check)")
    parser.add_argument("--probe_scope", default="pair", choices=("pair", "none"),
                        help="pair: the toggles' attributes on the receiver and the dropped object; none: on no prim "
                             "(only a toggle's scene-level part: CCD's scene flag) -- the bit-identity control")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    toggles = dict(ccd=True if args.probe_ccd else None, receiver_collider=args.probe_receiver_collider,
                   sdf_resolution=args.probe_sdf_resolution, sdf_margin=args.probe_sdf_margin,
                   contact_offset=args.probe_contact_offset, depen_cap=args.probe_depen_cap,
                   physics_hz=args.probe_physics_hz, scope=None if args.probe_scope == "pair" else args.probe_scope,
                   offset_side=None if args.probe_offset_side == "both" else args.probe_offset_side,
                   offset_rule=rule_constants(args) if args.probe_receiver_offset_rule else None,
                   strip_ribs=True if args.probe_strip_ribs else None)
    if args.sim_preset != "physx" and any(v is not None for k, v in toggles.items()
                                          if k not in ("physics_hz", "scope", "offset_side")):
        parser.error("the attribute toggles are PhysX's; on Newton only --probe_physics_hz applies")
    if args.env_heights:
        args.num_envs = len(parse_env_heights(args.env_heights))
    return args, toggles


def rule_constants(args) -> dict:
    "The rule's constants: the shipped ``realm.sim.colliders.thin_floor`` values unless a probe flag overrides one."
    from realm.sim.colliders import thin_floor as T

    return dict(v_ref=args.probe_rule_vref if args.probe_rule_vref is not None else T.V_REF_MPS,
                margin=args.probe_rule_margin if args.probe_rule_margin is not None else T.MARGIN_M,
                thin_x=args.probe_rule_x if args.probe_rule_x is not None else T.THIN_X_M,
                cap=args.probe_rule_cap)


def toggled_preset(preset, hz):
    "``preset`` stepped at ``hz`` (the control rate kept: decimation hz / 15)."
    import dataclasses

    from realm.config.shared import CONTROL_HZ

    if hz is None:
        return preset
    decimation = int(round(hz / CONTROL_HZ))
    return dataclasses.replace(preset, physics_dt=1.0 / (decimation * CONTROL_HZ), decimation=decimation)


def main(argv=None):
    from realm.sim.launcher import launch
    from realm.sim.presets import resolve_preset

    args, toggles = parse_args(argv)
    if args.env_heights:
        rows = [(parse_env_heights(args.env_heights), 0.0)]
    else:
        rows = series_rows(parse_heights(args.heights), args.throw_speed, args.throw_height)
    aliases = ["main"] if args.check == "scoring" else [a for a in args.object.split(",") if a]
    preset = toggled_preset(resolve_preset(args.sim_preset), toggles["physics_hz"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = probe_stem(args, toggles)
    started = time.time()
    if args.check == "walls":
        rows = [(1.0, float(v)) for v in args.wall_speeds.split(",") if v]     # (height above the floor mm, m/s)
    elif args.check == "scoring":
        rows = [(5.0, "floor"), (10.0, "floor"), (10.0, "wall"), (None, "hover")]
    record = dict(format=FORMAT, check=args.check, receiver_from=args.receiver_from, task=args.task, kind=args.kind, seed=args.seed, num_envs=args.num_envs,
                  preset=args.sim_preset, commit=os.environ.get("R15_COMMIT"), heights_mm=rows[0][0] if
                  args.env_heights else [r[0] for r in rows if r[1] == 0.0], env_heights=args.env_heights,
                  receiver_asset=args.receiver_asset, toggles=toggles, toggle=toggle_label(toggles),
                  floor_rule="measured", physics_dt=preset.physics_dt,
                  throw_speed_mps=args.throw_speed, throw_height_mm=args.throw_height, drop_s=args.drop_s,
                  thresholds=dict(pass_min_m=PASS_MIN_M, support_tol_m=SUPPORT_TOL_M, contact_gap_m=CONTACT_GAP_M,
                                  thrown_up_m=THROWN_UP_M), rows=[], census={}, events={})
    plan = plan_for(args.task, args.kind, args.num_envs, args.seed)
    names = receivers(plan.env_specs[0]) if args.receiver == "all" else args.receiver.split(",")
    if not names:
        raise SystemExit(f"{args.task}: no receiver in the plan (no target, nothing carries a rider)")
    if args.receiver_asset or args.receiver_from:
        if len(names) != 1:
            raise SystemExit(f"--receiver_asset / --receiver_from replace one receiver; name it with --receiver "
                             f"(have {names})")
        record["swap_notes"] = (swap_receiver(plan, names[0], args.receiver_asset, args.receiver_relation)
                                if args.receiver_asset else swap_receiver_from(plan, names[0], args.receiver_from))
    record["receivers"] = names
    record["plan_notes"] = probe_plan(plan, names, aliases)
    key = orange_key()[0] if "orange" in aliases else None
    objects = []
    for alias in aliases:
        name = resolve_object(plan.env_specs[0], alias, key)
        objects += [name] if name not in objects else []
    record["objects"] = {alias: resolve_object(plan.env_specs[0], alias, key) for alias in aliases}
    bad = True
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.environments.planner import default_background
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup
        from tooling.physics import drawer_probe as dp
        from tooling.physics.touch_probe import MainBody

        install_toggles(toggles, names, objects, record["events"], dt=preset.physics_dt)
        cfg = twin_config(args.task)
        data = plan.to_dict()
        for spec in data["env_specs"]:
            spec.setdefault("extras", {}).setdefault("background", default_background(cfg))
            spec["robot"]["control"] = "ee_absolute"
        env = droid_env(ScenePlan.from_dict(data), preset, CameraSetup(render=False, record=False), args.device)
        record["build_s"] = time.time() - started
        try:
            family = preset.physics_family
            tracked = names + [o for o in objects if o not in names] + ([PADS] if args.check == "scoring" else [])
            colliders = Colliders(env, family, tracked)
            for name in colliders.names:
                if name != PADS:
                    record["census"][name] = collider_census(env, family, colliders, name)
            wall_m = None
            if args.check == "scoring":
                from realm.sim.spawn_normalize import thin_floor_triangles
                from tooling.physics.thin_floor_probe import probe_reading

                fw = probe_reading(thin_floor_triangles(env.h.scene.stage.GetPrimAtPath(
                    colliders.prefix[(0, names[0])])))
                record["receiver_thickness_env0"] = fw
                # the inner +x face, from the colliders' box centre (a box's flaps make its box wider than its walls)
                inner = (fw.get("inner") or {}).get("+x")
                if inner is None:
                    raise RuntimeError("--check scoring: the receiver has no inner +x wall face at mid height")
                wall_m = inner
            for receiver in names:
                for obj in objects:
                    if obj == receiver:
                        continue
                    shell = shell_of(record["census"].get(receiver), record["census"].get(obj))
                    for height_mm, speed in rows:
                        t0 = time.time()
                        try:
                            run = dp.Run(env, MainBody(env))           # reset + warm-up, the robot holding
                            if args.check == "walls":
                                row = drop_row(env, run, colliders, receiver, obj, height_mm, 0.0, args.drop_s, shell,
                                               lateral=speed, stats=args.contact_stats)
                            elif args.check == "scoring" and speed == "hover":
                                row = hover_row(env, run, colliders, receiver)
                            elif args.check == "scoring":
                                row = drop_row(env, run, colliders, receiver, obj, height_mm, 0.0, args.drop_s,
                                               shell, hold=True, beside_wall=0.005 if speed == "wall" else None,
                                               wall_m=wall_m)
                                row["place"] = speed
                            else:
                                row = drop_row(env, run, colliders, receiver, obj, height_mm, speed, args.drop_s,
                                               shell, stats=args.contact_stats)
                        except Exception as exc:  # noqa: BLE001 - a failed row is a result
                            traceback.print_exc()
                            row = dict(receiver=receiver, object=obj, height_mm=None if np.ndim(height_mm) else
                                       height_mm, speed_mps=speed, error=f"{type(exc).__name__}: {exc}", envs=[])
                        row["wall_s"] = time.time() - t0
                        record["rows"].append(row)
                        if "error" not in row and row.get("envs"):
                            print(row_line(stem, row), flush=True)
                        (out / f"{stem}.json").write_text(json.dumps(record, default=dp._json))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["wall_s"] = time.time() - started
        (out / f"{stem}.json").write_text(json.dumps(record, default=dp._json))
        bad = "error" in record or any("error" in r for r in record["rows"])
        print(f"DROP {stem} {'error' if bad else 'ok'} rows={len(record['rows'])} wall={record['wall_s']:.0f}s",
              flush=True)
        env.close()
    sys.stdout.flush()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
