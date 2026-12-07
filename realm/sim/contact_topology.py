"""Arm contact metrics on plain values: the arm topology and self mask, and the Newton partner order."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def arm_topology(usd_path, arm_joints):
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    root = stage.GetDefaultPrim()
    bodies, edges, seeds = [], [], set()
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(str(prim.GetPath().MakeRelativePath(root.GetPath())))
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if a and b:
                edge = tuple(str(p.MakeRelativePath(root.GetPath())) for p in (a[0], b[0]))
                edges.append(edge)
                if prim.GetName() in arm_joints:
                    seeds.add(edge[1])
    selected = set(seeds)
    while True:
        children = {b for a, b in edges if a in selected}
        if children <= selected:
            break
        selected |= children
    sensing = [body for body in bodies if body in selected]
    if not sensing:
        raise ValueError(f"no arm rigid bodies found in {usd_path}")
    return sensing, bodies, edges


def self_mask(sensing, bodies, edges):
    adjacent = {frozenset(pair) for pair in edges}
    return np.array([[a != b and frozenset((a, b)) not in adjacent for b in bodies]
                     for a in sensing], bool)


ENV_NS = "{ENV_REGEX_NS}"
ENV_NS_PATTERN = r"/World/envs/env_[^/]+"


def partner_labels(sensor):
    """Full Newton body labels of the sensor's counterpart columns (environment 0), or None without a view."""
    # isaaclab_newton contact_sensor.py:377 keeps only the last path element in filter_object_names.
    try:
        view = sensor.contact_view
        rows = view.counterpart_indices
        labels = sensor._get_model_labels(view.counterpart_type)
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return []
    return [str(labels[int(i)]) for i in rows[0]]


def _filter_pattern(expr):
    "The configured filter expression as the regular expression Newton matched its bodies with."
    expr = expr.rstrip("/")
    return expr.replace(ENV_NS, ENV_NS_PATTERN) if ENV_NS in expr else expr


def partner_order(sensor, filter_exprs):
    """Newton: for each configured filter (in order), its column in the sensor's force matrix, or -1."""
    # Newton has its own partner order (isaaclab_newton contact_sensor.py:377); -1 (e.g. the static table) reads zero.
    names = list(sensor.filter_object_names or [])
    labels = partner_labels(sensor)
    if labels is not None and len(labels) == len(names):
        patterns = [re.compile(_filter_pattern(expr)) for expr in filter_exprs]
        order, taken = [], {}
        for expr, pattern in zip(filter_exprs, patterns):
            hits = [k for k, label in enumerate(labels) if pattern.fullmatch(label)]
            if len(hits) > 1:
                raise RuntimeError(f"contact filter {expr} matches several Newton bodies: {[labels[k] for k in hits]}")
            if hits and hits[0] in taken:
                raise RuntimeError(f"Newton body {labels[hits[0]]} matches filters {taken[hits[0]]} and {expr}")
            if hits:
                taken[hits[0]] = expr
            order.append(hits[0] if hits else -1)
        unexpected = [label for k, label in enumerate(labels) if k not in taken]
        if unexpected:
            raise RuntimeError(f"Newton contact partners {unexpected} were not configured: {list(filter_exprs)}")
        return order
    wanted = [expr.rstrip("/").split("/")[-1] for expr in filter_exprs]
    if len(set(wanted)) != len(wanted) or len(set(names)) != len(names):
        raise RuntimeError(f"contact partners are not unique by body name: {wanted} / {names}")
    index = {name: k for k, name in enumerate(names)}
    unexpected = sorted(set(names) - set(wanted))
    if unexpected:
        raise RuntimeError(f"Newton contact partners {unexpected} were not configured: {wanted}")
    return [index.get(name, -1) for name in wanted]
