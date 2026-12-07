"""Compare a parking-probe fault run (tooling/physics/parking_probe.py) with its no-fault run (host).

    python tooling/physics/parking_compare.py <no-fault run dir> <fault run dir> [--env 3] [--bound 25] [--steps]

Prints one JSON line: which other envs' frames differ (sha1 of the uint8 image) and from which capture, the largest
change of an env's mean pixel, the largest state difference of the other envs (joints, links, objects), and whether
the faulted env's bodies stayed finite and inside the bound from two steps after the fault on. ``--steps`` adds, per
capture, the number of other envs whose frames differ and the largest mean change.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def frames(run):
    out = {}
    for line in open(f"{run}/probe/frames.jsonl"):
        record = json.loads(line)
        if "cameras" in record:
            out.setdefault(record["step"], []).append(record["cameras"])
    return out


def frame_differences(ref, run, env):
    "{capture step: (other envs whose frames differ, largest mean change)}."
    fa, fb, out = frames(ref), frames(run), {}
    for step in sorted(set(fa) & set(fb)):
        envs, worst = set(), 0.0
        for ca, cb in zip(fa[step], fb[step]):
            for cam in ca:
                for e, (sa, sb) in enumerate(zip(ca[cam]["sha"], cb[cam]["sha"])):
                    if e != env and sa != sb:
                        envs.add(e)
                        worst = max(worst, abs(ca[cam]["mean"][e] - cb[cam]["mean"][e]))
        out[step] = (envs, worst)
    return out


def _worst(a, b):
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    return float(d.max()) if np.isfinite(d).all() else float("inf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ref")
    parser.add_argument("run")
    parser.add_argument("--env", type=int, default=3)
    parser.add_argument("--bound", type=float, default=25.0)
    parser.add_argument("--fault_step", type=int, default=10)
    parser.add_argument("--steps", action="store_true")
    args = parser.parse_args()
    diffs = frame_differences(args.ref, args.run, args.env)
    differing = sorted(set().union(*(envs for envs, _ in diffs.values())))
    first = min((s for s, (envs, _) in diffs.items() if envs), default=None)
    a, b = np.load(f"{args.ref}/probe/states.npz"), np.load(f"{args.run}/probe/states.npz")
    n = min(len(a["step"]), len(b["step"]))
    others, obj_others = np.arange(a["q"].shape[1]) != args.env, a["owner"] != args.env
    state = {k: _worst(a[k][:n][:, others], b[k][:n][:, others]) for k in ("q", "qd", "body")}
    state["obj"] = _worst(a["obj"][:n][:, obj_others], b["obj"][:n][:, obj_others])
    later = b["step"] >= args.fault_step + 2
    origin, own = b["origins"][args.env], b["owner"] == args.env
    obj, links, q = b["obj"][later][:, own], b["body"][later][:, args.env], b["q"][later][:, args.env]
    finite = bool(np.isfinite(obj).all() and np.isfinite(links).all() and np.isfinite(q).all())
    with np.errstate(invalid="ignore", over="ignore"):
        obj_m = float(np.nanmax(np.linalg.norm(obj[..., :3] - origin, axis=-1)))
        link_m = float(np.nanmax(np.linalg.norm(links - origin, axis=-1)))
    out = dict(run=args.run.rstrip("/").split("/")[-1], ref=args.ref.rstrip("/").split("/")[-1],
               other_envs_frames_differ=differing, first_differing_capture=first,
               max_mean_change=round(max((w for _, w in diffs.values()), default=0.0), 3),
               other_envs_state_maxdiff=state,
               fault_env_after=dict(finite=finite, max_object_m=obj_m, max_link_m=link_m,
                                    max_joint_speed=float(np.nanmax(np.abs(b["qd"][later][:, args.env]))),
                                    inside_bound=finite and max(obj_m, link_m) <= args.bound))
    if args.steps:
        out["per_capture"] = {s: [len(envs), round(w, 3)] for s, (envs, w) in diffs.items()}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
