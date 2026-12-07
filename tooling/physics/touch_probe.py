"""Per-env robot contact check of one twin wave (B1, Known-Issues): does the robot collide in every env?

    ./scripts/run_apptainer.sh python -u -m tooling.physics.touch_probe --task put_green_block_into_bowl \
        --kind SB-VRB --sim_preset physx --num_envs 8 --seed 1234 --checks table,press --require_contact --out <dir>

Per env, after reset, the closed hand's tips are pressed 3 cm into a surface from 5 cm above: ``table`` the bare
support beside the main object, ``press`` the top of the main object's AABB (then the target's, when the task has
one; a container's verdict is not meaningful: the tips enter its cavity). A surface the robot collides with stops
the tips (``penetration_m`` about 0, or a contact force); one it does not lets them reach the command (about 3 cm,
0 N). ``--require_contact`` exits non-zero unless the support and the main collide in every env.

Further checks: ``push`` (a slow side push of the main: its displacement), ``drop`` (a distractor dropped onto the
main: object-object contact), ``cycle`` (the gripper opened and closed in free space: self-contact steps and the
gripper's range per env, the self-contact unit's exclusion), ``census`` (per env, the main's and the robot's
colliders, collision groups and filtered-pairs targets on the stage), ``swap`` / ``swapinv`` (each env's main moved to the
env the PhysX world-order rule of Q-R26 pairs it with, or its inverse, then pressed: which direction a robot-to-scene
mix-up runs; the B1 diagnostic for a new image). Writes ``touch__<cell>.json``; prints
``TOUCH <cell> ok | FAIL <check>:[envs] | error``. Tooling only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tooling.common import TWIN_TASKS, add_preset_args, twin_config  # noqa: E402

TOUCH_DEPTH_M, TOUCH_STEP_M, OFF_M = 0.03, 0.003, 0.05
STEP_M = 0.01              # free-space EE step per control step (0.15 m/s)
GRIP_STEPS = 15            # control steps the gripper takes to close / open (1 s)


def _np(x):
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):    # a warp array (the PhysX tensor views' getters)
        return x.numpy()
    return np.asarray(x)


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return str(value)


def pad_midpoint(run):
    "Per env, the midpoint of the two finger pads (env frame)."
    return np.asarray(run.env.reader._snapshot.finger_points, float).mean(axis=1)


class Run:
    """One wave: steps the env with EE commands (env frame) and records every control step. ``drawer``: the object read
    every step (:class:`MainBody`: ``read()``, ``ROW`` and ``finite(state)``)."""

    def __init__(self, env, drawer):
        from scipy.spatial.transform import Rotation

        self.env, self.drawer, self.n = env, drawer, env.num_envs
        h = env.h
        self.limits = _np(h.robot.data.joint_pos_limits)[:, h.arm_joint_ids]
        self.rows, self.stage_rows, self.success_rows, self.tags = [], [], [], []
        env.reset()
        self.obs = env.warmup()
        self.rot0 = Rotation.from_quat(np.asarray(self.obs.ee_quat, float))
        self.pos0 = np.asarray(self.obs.ee_pos, float).copy()
        self.cmd = self.pos0.copy()
        self.cmd_rot = self.rot0
        self.grip = np.ones(self.n)
        self.state = drawer.read()
        self.extra = None           # ``extra(run)`` -> more fields of every step row (``--contact_rows``)

    def action(self):
        from scipy.spatial.transform import Rotation

        out = np.zeros((self.n, 7))
        euler = self.cmd_rot.as_euler("xyz") if isinstance(self.cmd_rot, Rotation) else self.cmd_rot
        for i in range(self.n):
            out[i, :6] = self.env.to_robot_frame(i, np.r_[self.cmd[i], euler[i]])
        out[:, 6] = self.grip
        return out

    def step(self, tag):
        result = self.env.step(self.action())
        self.obs = result.obs
        self.state = self.drawer.read()
        h = self.env.h
        q = _np(h.robot.data.joint_pos)[:, h.arm_joint_ids]
        margins = np.minimum(q - self.limits[..., 0], self.limits[..., 1] - q)          # (N, 7)
        margin = margins.min(axis=1)
        finite = np.isfinite(q).all(axis=1) & self.drawer.finite(self.state)
        s = self.state
        self.rows.append(dict(tag=tag, **{k: np.asarray(s[k]).tolist() for k in self.drawer.ROW},
                              joint_margin=margin.tolist(), joint_margins=margins.tolist(),
                              cmd=np.asarray(self.cmd, float).tolist(), ee=np.asarray(self.obs.ee_pos, float).tolist(),
                              divergence=np.asarray(self.env.divergence).tolist(), finite=finite.tolist()))
        if self.extra is not None:
            self.rows[-1].update(self.extra(self))
        self.stage_rows.append(np.asarray(result.stages, bool))
        self.success_rows.append(np.asarray(result.success, bool))
        self.tags.append(tag)
        return result

    def hold(self, steps, tag, grip=None):
        if grip is not None:
            self.grip = np.full(self.n, float(grip))
        for _ in range(int(steps)):
            self.step(tag)

    def move(self, target, tag, step=STEP_M, tol=0.004, max_steps=80, active=None):
        """Command the EE toward ``target`` (N, 3) in steps of at most ``step``; envs not ``active`` keep theirs."""
        target = np.asarray(target, float)
        active = np.ones(self.n, bool) if active is None else np.asarray(active, bool)
        for _ in range(max_steps):
            d = target - self.cmd
            dist = np.linalg.norm(d, axis=1, keepdims=True)
            self.cmd = np.where(active[:, None], self.cmd + d * np.minimum(1.0, step / np.maximum(dist, 1e-9)), self.cmd)
            self.step(tag)
            err = np.linalg.norm(np.asarray(self.obs.ee_pos, float) - target, axis=1)
            if (np.linalg.norm(target - self.cmd, axis=1)[active] < 1e-9).all() and (err[active] < tol).all():
                break


class MainBody:
    "The scorer's main object every step."

    ROW = ("position", "main_force", "finger_force", "gripper_q", "env_contact", "self_contact")

    def __init__(self, env):
        self.env = env

    def read(self) -> dict:
        snap = self.env.reader._snapshot
        return dict(position=np.asarray(snap.main.position, float), main_force=np.asarray(snap.main_force, float),
                    finger_force=np.asarray(snap.finger_force, float), gripper_q=np.asarray(snap.gripper_q, float),
                    env_contact=np.asarray(snap.env_contact, bool), self_contact=np.asarray(snap.self_contact, bool))

    @staticmethod
    def finite(state) -> np.ndarray:
        return np.isfinite(state["position"]).all(axis=1)


def press_down(run, top, read_force, read_position, name) -> dict:
    "Press the closed hand's tips from ``OFF_M`` above ``top`` (N, 3) to ``TOUCH_DEPTH_M`` below it; per-env result."
    up = np.array([0.0, 0.0, 1.0])
    tips = pad_midpoint(run) - np.asarray(run.obs.ee_pos, float)
    start = read_position().copy()
    run.move(top + up * (OFF_M + 0.08) - tips, f"{name}_above", max_steps=90)
    run.move(top + up * OFF_M - tips, f"{name}_off", step=0.006, max_steps=60)
    peak = np.zeros(run.n)
    for _ in range(int((OFF_M + TOUCH_DEPTH_M) / TOUCH_STEP_M) + 15):
        deeper = (top[:, 2] - (run.cmd + tips)[:, 2]) < TOUCH_DEPTH_M
        run.cmd = run.cmd - up * TOUCH_STEP_M * deeper[:, None]
        run.step(name)
        peak = np.maximum(peak, read_force())
    pads = pad_midpoint(run)
    out = dict(top=top.tolist(), penetration_m=(top[:, 2] - pads[:, 2]).tolist(), peak_force_n=peak.tolist(),
               moved_m=np.linalg.norm(read_position() - start, axis=1).tolist(),
               ee_residual_m=np.linalg.norm(run.cmd - np.asarray(run.obs.ee_pos, float), axis=1).tolist())
    run.move(run.cmd + up * 0.12, f"{name}_back", max_steps=40)
    return out


def push_side(run, centre, half_x, read_force, read_position, step_m=0.001) -> dict:
    """The closed hand's tips driven slowly (``step_m`` per control step) along +x (away from the robot) from 5 cm short
    of the main object's near face to 2 cm past its centre, at the centre's height: the main's displacement and the
    peak contact force. A collision pushes the body (moved ~ the overrun) or stops the tips; none leaves it unmoved."""
    up = np.array([0.0, 0.0, 1.0])
    ex = np.array([1.0, 0.0, 0.0])
    tips = pad_midpoint(run) - np.asarray(run.obs.ee_pos, float)
    start_pt = centre - ex * (half_x[:, None] + 0.05)
    start = read_position().copy()
    run.move(start_pt + up * 0.10 - tips, "push_above", max_steps=90)
    run.move(start_pt - tips, "push_down", step=0.004, max_steps=60)
    end = centre + ex * 0.02
    peak = np.zeros(run.n)
    for _ in range(int(np.max(half_x + 0.07) / step_m) + 15):
        short = ((end - (run.cmd + tips)) @ ex) > 0
        run.cmd = run.cmd + ex * step_m * short[:, None]
        run.step("push_side")
        peak = np.maximum(peak, read_force())
    out = dict(moved_m=np.linalg.norm(read_position() - start, axis=1).tolist(),
               moved_x_m=(read_position() - start)[:, 0].tolist(), peak_force_n=peak.tolist(),
               tips_x_minus_centre_m=((pad_midpoint(run) - centre) @ ex).tolist(),
               ee_residual_m=np.linalg.norm(run.cmd - np.asarray(run.obs.ee_pos, float), axis=1).tolist())
    run.move(run.cmd - ex * 0.06 + up * 0.12, "push_back", max_steps=40)
    return out


def drop_onto(env, name, top, height=0.10, settle_steps=45, step=None) -> dict:
    """Engine pose write: ``name`` (a free body of every env) placed ``height`` above ``top`` (N, 3, env frame) at rest,
    then ``settle_steps`` control steps; its root z before and after, and the after minus the main's top."""
    import torch

    from realm.sim.arrays import N as host

    origins = np.asarray(env._origins, float)
    rows = []
    for i in range(env.num_envs):
        hd = env.h.env_objects[i][name]
        pose = host(hd.asset.data.root_pose_w)[hd.inst].astype(float).copy()
        pose[:3] = top[i] + origins[i] + [0.0, 0.0, height]
        ids = torch.tensor([hd.inst], device=env.h.device)
        hd.asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose[None], dtype=torch.float32,
                                                                        device=env.h.device), env_ids=ids)
        hd.asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.h.device), env_ids=ids)
        rows.append(hd)
    for _ in range(settle_steps):
        step()
    z = np.array([host(hd.asset.data.root_pos_w)[hd.inst][2] - origins[i][2] for i, hd in enumerate(rows)])
    xy = np.array([host(hd.asset.data.root_pos_w)[hd.inst][:2] - origins[i][:2] for i, hd in enumerate(rows)])
    return dict(body=name, released_z=(top[:, 2] + height).tolist(), settled_z=z.tolist(),
                settled_minus_top_m=(z - top[:, 2]).tolist(),
                settled_xy_off_m=np.linalg.norm(xy - top[:, :2], axis=1).tolist())


def robot_group_census(env) -> list:
    """Per env, every collider of the robot and of the main object on the stage, traversed WITH instance proxies:
    whether it is an instance proxy, its prototype, and which collision groups' collections include it
    (UsdCollectionAPI membership query, the rule PhysX's parser applies). A collider no group includes is ungrouped."""
    import omni.usd
    from pxr import Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    queries = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.CollisionGroup):
            queries.append((str(prim.GetPath()), Usd.CollectionAPI.Get(prim, "colliders").ComputeMembershipQuery()))
    rows = []
    for i in range(env.num_envs):
        main = env.plan.env_specs[i].main_object().name
        hd = env.h.env_objects[i][main]
        root_main = str(hd.asset.cfg.prim_path)
        for token in ("{ENV_REGEX_NS}", "/World/envs/env_[^/]+", "/World/envs/env_.*"):
            root_main = root_main.replace(token, f"/World/envs/env_{i}")
        row = dict(env=i)
        for label, root in (("robot", f"/World/envs/env_{i}/Robot"), ("main", root_main)):
            prim = stage.GetPrimAtPath(root)
            out = []
            if prim and prim.IsValid():
                for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                    if not p.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    groups = [g for g, q in queries if q.IsPathIncluded(p.GetPath())]
                    out.append(dict(path=str(p.GetPath())[-70:], proxy=p.IsInstanceProxy(),
                                    prototype=str(p.GetPrimInPrototype().GetPath()) if p.IsInstanceProxy() else None,
                                    groups=groups))
            row[label] = dict(colliders=len(out), proxies=sum(o["proxy"] for o in out),
                              ungrouped=sum(not o["groups"] for o in out),
                              group_sets=sorted({",".join(o["groups"]) for o in out}), sample=out[:3])
        rows.append(row)
    return rows


def filtered_pairs_census(env) -> list:
    """Per env, every UsdPhysics.FilteredPairsAPI and every joint body relationship under the robot: how many targets
    point inside that env's own robot, into another env (which), or nowhere (a missing prim)."""
    import re

    import omni.usd
    from pxr import Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    rows = []
    for i in range(env.num_envs):
        root = f"/World/envs/env_{i}/Robot"
        prim = stage.GetPrimAtPath(root)
        counts = dict(own=0, other_env={}, missing=0, outside=0)
        samples = []
        if prim and prim.IsValid():
            for p in Usd.PrimRange(prim):
                rels = []
                if p.HasAPI(UsdPhysics.FilteredPairsAPI):
                    rels.append(("filteredPairs", UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()))
                if p.IsA(UsdPhysics.Joint):
                    j = UsdPhysics.Joint(p)
                    rels.append(("body0", j.GetBody0Rel().GetTargets()))
                    rels.append(("body1", j.GetBody1Rel().GetTargets()))
                for kind, targets in rels:
                    for t in targets:
                        t = str(t)
                        m = re.match(r"/World/envs/env_(\d+)/", t)
                        if t.startswith(root + "/") or t == root:
                            counts["own"] += 1
                        elif m:
                            counts["other_env"][m.group(1)] = counts["other_env"].get(m.group(1), 0) + 1
                            if len(samples) < 3:
                                samples.append(f"{kind}: {str(p.GetPath())[-50:]} -> {t[-60:]}")
                        else:
                            counts["outside"] += 1
                        if not stage.GetPrimAtPath(t):
                            counts["missing"] += 1
        rows.append(dict(env=i, **counts, samples=samples))
    return rows


def robot_finger_census(env) -> list:
    "Per env, the robot's pad / finger colliders on the stage: path, enabled, contact / rest offset (as above)."
    import omni.usd
    from pxr import Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    rows = []
    for i in range(env.num_envs):
        prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot")
        shapes = []
        if prim and prim.IsValid():
            for p in Usd.PrimRange(prim):
                if p.HasAPI(UsdPhysics.CollisionAPI) and "finger" in str(p.GetPath()).lower():
                    a = p.GetAttribute("physics:collisionEnabled")
                    shapes.append(dict(path=str(p.GetPath())[-80:], enabled=a.Get() if a else None))
        rows.append(dict(env=i, prim_exists=bool(prim and prim.IsValid()), finger_shapes=len(shapes),
                         disabled=[s["path"] for s in shapes if s["enabled"] is False]))
    return rows


def collider_census(env, name) -> list:
    """Per env, ``name``'s colliders as the stage and the PhysX view hold them: every prim under the env's object with
    a CollisionAPI (enabled, approximation, SDF / convex APIs, contact / rest offset), and the view's instance row
    (prim path, contact / rest offsets per shape). Simulation filter words are not exposed by Isaac Lab or the PhysX
    tensor API; the collision-group membership (UsdPhysics.CollisionGroup includes) stands in for them."""
    import omni.usd
    from pxr import Usd, UsdPhysics

    stage = omni.usd.get_context().get_stage()
    groups = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.CollisionGroup):
            inc = Usd.CollectionAPI.Get(prim, "colliders").GetIncludesRel().GetTargets()
            groups.append((str(prim.GetPath()), [str(t) for t in inc]))
    rows = []
    for i in range(env.num_envs):
        hd = env.h.env_objects[i][name]
        root = str(hd.asset.cfg.prim_path)
        for token in ("{ENV_REGEX_NS}", "/World/envs/env_[^/]+", "/World/envs/env_.*"):
            root = root.replace(token, f"/World/envs/env_{i}")
        prim = stage.GetPrimAtPath(root)
        shapes = []
        if prim and prim.IsValid():
            for p in Usd.PrimRange(prim):
                if not p.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                attr = lambda n: (p.GetAttribute(n).Get() if p.GetAttribute(n) else None)  # noqa: E731
                shapes.append(dict(path=str(p.GetPath()), type=str(p.GetTypeName()),
                                   enabled=attr("physics:collisionEnabled"), approximation=attr("physics:approximation"),
                                   apis=[str(a) for a in p.GetAppliedSchemas() if "Collision" in str(a) or "SDF" in str(a)
                                         or "Convex" in str(a)],
                                   contact_offset=attr("physxCollision:contactOffset"),
                                   rest_offset=attr("physxCollision:restOffset")))
        row = dict(env=i, key=hd.key, inst=int(hd.inst), prim=root, prim_exists=bool(prim and prim.IsValid()),
                   usd_shapes=shapes, groups=[g for g, inc in groups if any(root.startswith(t) for t in inc)])
        view = getattr(hd.asset, "root_view", None) or getattr(hd.asset, "_root_physx_view", None)
        for attr_name in ("prim_paths",):
            try:
                row["view_prim"] = str(list(getattr(view, attr_name))[hd.inst])
            except Exception as exc:  # noqa: BLE001
                row["view_prim"] = f"error: {type(exc).__name__}: {exc}"
        for fn in ("get_contact_offsets", "get_rest_offsets"):
            try:
                row[fn] = np.round(_np(getattr(view, fn)())[hd.inst], 5).tolist()
            except Exception as exc:  # noqa: BLE001
                row[fn] = f"error: {type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def gripper_cycle(run, cycles: int = 2) -> dict:
    """NOTE 106.2: the gripper opened and closed ``cycles`` times in free space; per env the steps with robot
    self-contact (the self-contact sensor, every robot body pair outside the adjacent and filtered ones) and the
    gripper joint's range. The self-contact unit's exclusion holds when no env reports any self-contact step."""
    start = len(run.rows)
    for _ in range(cycles):
        run.hold(15, "cycle_open", grip=1.0)
        run.hold(15, "cycle_close", grip=-1.0)
    rows = run.rows[start:]
    self_c = np.array([r["self_contact"] for r in rows], bool)
    grip = np.array([r["gripper_q"] for r in rows], float)
    return dict(self_contact_steps=self_c.sum(axis=0).tolist(), gripper_q_min=grip.min(axis=0).tolist(),
                gripper_q_max=grip.max(axis=0).tolist())


#: A main object whose AABB bottom is this far above the support's top does not rest on it (a wall switch).
RESTS_ON_SUPPORT_M = 0.05


def support_top(plan, main_low) -> np.ndarray | None:
    """(N,) the support's top z per env under the main object, or None when the main does not rest on a support.
    The plan's ``surface`` object's top where its extent is known; else the main's AABB bottom (it rests on the
    support). A wall-mounted main (task type ``push``: the light switch) or one whose bottom is more than
    ``RESTS_ON_SUPPORT_M`` above the known top rests on nothing the hand can press beside it."""
    tops = []
    for spec, low in zip(plan.env_specs, np.asarray(main_low, float)):
        if spec.task_type == "push":
            return None
        surface = next((o for o in spec.objects if o.role == "surface" and o.extent is not None), None)
        if surface is None:
            tops.append(float(low[2]))
            continue
        top = float(surface.position[2]) + float(surface.extent[2]) / 2
        if low[2] - top > RESTS_ON_SUPPORT_M:
            return None
        tops.append(top)
    return np.asarray(tops)


def touch_status(record, require_contact: bool) -> str:
    "``ok``, ``error`` or ``FAIL <check>:[envs]`` over the gated checks (the support and the main; not the target)."
    if "error" in record:
        return "error"
    failed = {k: [i for i, v in enumerate(record[k]["verdict"]) if v != "collides"]
              for k in ("table", "main") if "verdict" in record.get(k, {})}
    failed = {k: envs for k, envs in failed.items() if envs}
    if failed and require_contact:
        return "FAIL " + ",".join(f"{k}:{envs}" for k, envs in failed.items())
    return "ok"


def verdict_lines(stem, status) -> list:
    "The probe's ``TOUCH`` line and the suite's ``PASSED -- ...`` / ``FAILED -- N problem(s)`` verdict."
    if status == "ok":
        return [f"TOUCH {stem} ok", f"PASSED -- {stem}: the robot collides in every env"]
    problems = [status] if status == "error" else status.removeprefix("FAIL ").split(",")
    return [f"TOUCH {stem} {status}", f"FAILED -- {len(problems)} problem(s):",
            *(f"  - {p}" for p in problems)]


def world_order(layout) -> list:
    """The PhysX replicator's world order of a heterogeneous wave (Q-R26 rule, host-fitted on six waves): one source env
    per combination in first-seen order, then each combination's replicas, by combination."""
    groups = {}
    for env, k in enumerate(layout.env_layout):
        groups.setdefault(k, []).append(env)
    ks = sorted(groups, key=lambda k: groups[k][0])
    return [groups[k][0] for k in ks] + [e for k in ks for e in groups[k][1:]]


def swap_mains(env, name, mapping) -> dict:
    """Engine pose write: the main of env ``mapping[i]`` moved to env ``i``'s spot (same env-frame pose), every env at
    once, at rest. If the robot of env i collides only with the scene of env ``mapping[i]``, every press then
    collides; if the rule's direction is the inverse, the presses miss where ``mapping`` is not an involution."""
    import torch

    from realm.sim.arrays import N as host

    origins = np.asarray(env._origins, float)
    handles = [env.h.env_objects[i][name] for i in range(env.num_envs)]
    poses = [host(hd.asset.data.root_pose_w)[hd.inst].astype(float).copy() for hd in handles]
    for i, j in enumerate(mapping):
        hd = handles[j]
        pose = poses[i].copy()
        pose[:3] = poses[i][:3] - origins[i] + origins[i]          # env i's spot, world frame
        ids = torch.tensor([hd.inst], device=env.h.device)
        hd.asset.write_root_pose_to_sim_index(root_pose=torch.as_tensor(pose[None], dtype=torch.float32,
                                                                        device=env.h.device), env_ids=ids)
        hd.asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.h.device), env_ids=ids)
    return dict(mapping=list(map(int, mapping)))


def verdict(penetration, force) -> list:
    "Per env: 'collides' (tips stopped or a contact force), 'passes through' (tips at depth, no force)."
    return ["collides" if (f > 1.0 or p < TOUCH_DEPTH_M - 0.01) else "passes through"
            for p, f in zip(penetration, force)]


def main(argv=None):
    from realm.sim.launcher import add_realm_launcher_args, launch
    from realm.sim.presets import resolve_preset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_realm_launcher_args(parser)
    if "--sim_preset" not in parser._option_string_actions:
        add_preset_args(parser)
    parser.add_argument("--task", choices=TWIN_TASKS, required=True)
    parser.add_argument("--kind", default="Default")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checks", default="press",
                        help="comma list: press (down on main and target), push (slow side push of the main), "
                             "table (press on the bare support beside the main), drop (a distractor onto the main), cycle, census, "
                             "swap / swapinv (mains moved by the Q-R26 world-order rule, then pressed)")
    parser.add_argument("--step_m", type=float, default=TOUCH_STEP_M, help="press / push step per control step (m)")
    parser.add_argument("--drop_body", default=None, help="drop: the free body to drop (default: first distractor)")
    parser.add_argument("--require_contact", action="store_true",
                        help="exit non-zero unless every env's press on the support (table) and on the main collides")
    args = parser.parse_args(argv)
    checks = set(args.checks.split(","))
    preset = resolve_preset(args.sim_preset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"touch__{args.task}__{args.kind}__{args.sim_preset}__s{args.seed}__n{args.num_envs}" + \
        ("" if checks == {"press"} else "__" + "-".join(sorted(checks)))
    started = time.time()
    record = dict(task=args.task, kind=args.kind, seed=args.seed, num_envs=args.num_envs, preset=args.sim_preset,
                  commit=os.environ.get("R15_COMMIT"))
    with launch(preset, args, cameras=False):
        from realm.environments.env import droid_env
        from realm.environments.planner import build_plan, default_background
        from realm.environments.spec import ScenePlan
        from realm.rollout import CameraSetup
        from realm.sim.layout import build_layout

        cfg = twin_config(args.task)
        plan = build_plan(cfg, args.kind, args.num_envs, np.random.default_rng(args.seed), seed=args.seed,
                          run_ids=list(range(args.num_envs))).to_dict()
        for spec in plan["env_specs"]:
            spec.setdefault("extras", {}).setdefault("background", default_background(cfg))
            spec["robot"]["control"] = "ee_absolute"
        scene_plan = ScenePlan.from_dict(plan)
        layout = build_layout(scene_plan, split_varying=preset.physics_family == "physx")   # as the build lays it out
        record["prototypes"] = {p.key: p.env_ids for p in layout.objects if p.num_variants > 1 or
                                len(p.env_ids) < scene_plan.num_envs}
        env = droid_env(scene_plan, preset, CameraSetup(render=False, record=False), args.device)
        record["build_s"] = time.time() - started
        try:
            run = Run(env, MainBody(env))
            run.hold(GRIP_STEPS, "close_hand", grip=-1.0)
            snap = lambda: env.reader._snapshot  # noqa: E731
            globals()["TOUCH_STEP_M"] = args.step_m
            lo, hi = snap().main.aabb_min.copy(), snap().main.aabb_max.copy()
            main_top = np.c_[(lo[:, :2] + hi[:, :2]) / 2, hi[:, 2]]
            record["main_aabb"] = dict(min=lo.tolist(), max=hi.tolist())
            record["main_engine_root"] = [(_np(env.h.env_objects[i][scene_plan.env_specs[i].main_object().name]
                                                  .asset.data.root_pos_w)[env.h.env_objects[i][
                                                      scene_plan.env_specs[i].main_object().name].inst]
                                           - np.asarray(env._origins, float)[i]).tolist() for i in range(env.num_envs)]
            record["robot_root"] = (_np(env.h.robot.data.root_pos_w) - np.asarray(env._origins, float)).tolist()
            record["ee_at_reset"] = np.asarray(run.obs.ee_pos, float).tolist()
            force = lambda: np.asarray(snap().main_force, float)  # noqa: E731
            position = lambda: np.asarray(snap().main.position, float)  # noqa: E731
            if "census" in checks:
                main_name = scene_plan.env_specs[0].main_object().name
                record["census"] = dict(main=collider_census(env, main_name))
                try:
                    record["census"]["filtered_pairs"] = filtered_pairs_census(env)
                except Exception as exc:  # noqa: BLE001
                    record["census"]["filtered_pairs"] = f"error: {type(exc).__name__}: {exc}"
                try:
                    record["census"]["groups"] = robot_group_census(env)
                except Exception as exc:  # noqa: BLE001
                    record["census"]["groups"] = f"error: {type(exc).__name__}: {exc}"
                try:
                    record["census"]["robot_fingers"] = robot_finger_census(env)
                except Exception as exc:  # noqa: BLE001
                    record["census"]["robot_fingers"] = f"error: {type(exc).__name__}: {exc}"
            if "table" in checks:
                support = support_top(scene_plan, lo)
                if support is None:
                    record["table"] = dict(skipped="the main does not rest on a support (e.g. a wall switch)")
                else:
                    spot = np.c_[main_top[:, 0] - (hi[:, 0] - lo[:, 0]) / 2 - 0.06, main_top[:, 1], support]
                    record["table"] = press_down(run, spot, lambda: np.asarray(snap().env_contact, float) * 2.0,
                                                 position, "touch_table")
                    record["table"]["verdict"] = verdict(record["table"]["penetration_m"], [0.0] * run.n)
                    record["table"]["note"] = "top = the support's top beside the main; force = env_contact"
            if "push" in checks:
                centre = (lo + hi) / 2
                record["push"] = push_side(run, centre, (hi[:, 0] - lo[:, 0]) / 2, force, position, args.step_m)
            if "drop" in checks:
                name = args.drop_body or next(o.name for o in scene_plan.env_specs[0].objects if o.role == "distractor")
                record["drop"] = drop_onto(env, name, main_top, step=lambda: run.step("drop"))
            if "cycle" in checks:
                record["cycle"] = gripper_cycle(run)
            if "swap" in checks or "swapinv" in checks:
                order = world_order(layout)
                mapping = order if "swap" in checks else [order.index(i) for i in range(len(order))]
                main_name = scene_plan.env_specs[0].main_object().name
                record["swap"] = swap_mains(env, main_name, mapping)
                record["swap"]["world_order"] = order
                run.hold(10, "swap_settle")
                # the press reads the env's own main (snapshot row i), which is now elsewhere: press at env i's spot
                # and judge by the tips (penetration) only
                record["swap"]["press"] = press_down(run, main_top, lambda: np.zeros(run.n),
                                                     lambda: np.zeros((run.n, 3)), "touch_swapped")
                record["swap"]["press"]["verdict"] = verdict(record["swap"]["press"]["penetration_m"], [0.0] * run.n)
            if "press" not in checks:
                raise StopIteration
            record["main"] = press_down(run, main_top, force, position, "touch_main")
            record["main"]["verdict"] = verdict(record["main"]["penetration_m"], record["main"]["peak_force_n"])
            if snap().target is not None and snap().target_force is not None:
                t = snap().target
                top = np.c_[(t.aabb_min[:, :2] + t.aabb_max[:, :2]) / 2, t.aabb_max[:, 2]]
                record["target"] = press_down(run, top, lambda: np.asarray(snap().target_force, float),
                                              lambda: np.asarray(snap().target.position, float), "touch_target")
                record["target"]["verdict"] = verdict(record["target"]["penetration_m"],
                                                      record["target"]["peak_force_n"])
        except StopIteration:
            pass
        except Exception as exc:  # noqa: BLE001 - a failed run is a result
            traceback.print_exc()
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["wall_s"] = time.time() - started
        try:
            record["steps"] = len(run.rows)
            record["step_s"] = (record["wall_s"] - record["build_s"]) / max(len(run.rows), 1)
        except Exception:  # noqa: BLE001
            pass
        (out / f"{stem}.json").write_text(json.dumps(record, default=_json))
        status = touch_status(record, args.require_contact)
        for line in verdict_lines(stem, status):
            print(line, flush=True)
        env.close()
    sys.stdout.flush()
    os._exit(1 if args.require_contact and not status.startswith("ok") else 0)


if __name__ == "__main__":
    main()
