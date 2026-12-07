"""R3.4 render-on-demand fidelity on GPU (measurement only): ``examples/02_evaluate.py`` with the debug policy, its
query frames and physics state recorded, and the host comparison of three such runs.

    # in the container, from the repo root (/app); <args> are 02_evaluate.py's (--model_type debug ...)
    ROD_OUT=/logs/rod/steps.jsonl ROD_FRAMES=/logs/rod/frames [ROD_WIGGLE=1] python -u tooling/render/rod_shim.py <args>
    # host: on-demand run against two every-step runs (--no-render_on_demand) of the same plan
    python -m tooling.render.rod_shim compare --every A --every2 B --od C --preset physx

What the run records (``ROD_FRAMES``):

* ``q<t>_e<i>.npz`` at every policy query of envs 0 and N-1: the policy's images (``base``, ``wrist``) and the robot
  state handed to the query; ``t`` is the policy step the query's chunk starts at;
* ``s<t>.npz`` at every rendered step: every env's object positions / quaternions and the step index (the physics
  state the on-demand and the every-step run must share);
* ``ROD_OUT``: one JSON line per control step (duration, render flag, passes).

``ROD_WIGGLE=1`` sweeps the seven arm joints (0.25 rad, period 64 steps) so the scene moves between queries.

What it wraps, in its own process only (a ``sys.meta_path`` finder installed by :func:`run`, never at import):
``realm.inference.client._DebugAdapter.__init__`` / ``infer`` (the debug policy: records the query, keeps the first
``--horizon`` rows, applies the sweep) and ``realm.environments.env.Env.step`` (times the step and records the
physics state on rendered steps; the step itself runs unchanged). Importing this module patches nothing
(``tests/test_rod_shim.py``), and no REALM code path imports it.

The comparison (A-R72.1): per camera, the largest mean absolute pixel difference over the common query steps of
``od`` against ``every`` must not exceed that of ``every2`` against ``every`` (the noise floor of two every-step
renders); the physics state at every query step equal at atol 0 on PhysX (the runs use ``--deterministic``), and on
Newton the outcomes (per rollout stage and success in the reports) equal.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

#: The arm joints the sweep moves and its amplitude (rad) / period (policy steps).
SWEEP_JOINTS, SWEEP_RAD, SWEEP_PERIOD = tuple(range(7)), 0.25, 64.0


def consumed_rows(rows: int, horizon: int) -> int:
    "Rows of one answer the rollout executes: the first ``horizon`` (realm.inference.client.PolicyChunks)."
    return min(rows, horizon)


def query_steps(max_steps: int, horizon: int) -> list:
    "The policy steps a chunked policy queries at: 0, horizon, 2 horizon, ... below ``max_steps``."
    return list(range(0, max_steps, horizon))


def sweep(base, t, joints=SWEEP_JOINTS):
    import numpy as np

    out = np.array(base, float, copy=True)
    out[..., list(joints)] += SWEEP_RAD * np.sin(2 * np.pi * t / SWEEP_PERIOD)
    return out


class Recorder:
    "The run's outputs: step lines (``ROD_OUT``) and frame / state files (``ROD_FRAMES``)."

    def __init__(self, out_path, frames, wiggle, horizon, num_envs):
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        self.out = open(out_path, "a", buffering=1) if out_path else None
        self.frames = Path(frames) if frames else None
        if self.frames:
            self.frames.mkdir(parents=True, exist_ok=True)
        self.wiggle, self.horizon, self.num_envs, self.t0 = wiggle, horizon, num_envs, time.time()
        self.adapters = 0

    def emit(self, kind, **kw):
        if self.out:
            self.out.write(json.dumps(dict(kind=kind, t=round(time.time() - self.t0, 4), **kw)) + "\n")

    def save(self, tag, arrays):
        import numpy as np

        if self.frames:
            np.savez_compressed(self.frames / f"{tag}.npz", **{k: np.asarray(v) for k, v in arrays.items()})


def patch_client(module, rec: Recorder):
    "Wrap ``module._DebugAdapter``: one adapter per env (built in env order per wave), each records its own queries."
    A = module._DebugAdapter
    init0, infer0 = A.__init__, A.infer

    def init(self, host, port):
        init0(self, host, port)
        self._rod_env = rec.adapters % max(rec.num_envs, 1)
        self._rod_t = 0
        rec.adapters += 1

    def infer(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state, **kw):
        import numpy as np

        a = np.asarray(infer0(self, instruction, base_im, base_im_second, wrist_im, robot_state, gripper_state, **kw),
                       float)
        if not hasattr(self, "_rod_base"):
            self._rod_base = a[0].copy()
        if self._rod_env in {0, rec.num_envs - 1}:
            rec.save(f"q{self._rod_t:04d}_e{self._rod_env}",
                     {"base": base_im, "wrist": wrist_im, "q": np.asarray(robot_state, float)})
        n = consumed_rows(a.shape[0], rec.horizon)
        chunk = np.tile(self._rod_base, (n, 1))
        if rec.wiggle:
            for k in range(n):
                chunk[k] = sweep(self._rod_base, self._rod_t + k)
        self._rod_t += n
        return chunk

    A.__init__, A.infer = init, infer


def patch_env(module, rec: Recorder):
    "Wrap ``module.Env.step``: its duration and render flag; on a rendered step, every env's object poses."
    E = module.Env
    step0 = E.step

    def step(self, actions, render=False, passes=1, ended=None):
        import numpy as np

        t = time.perf_counter()
        result = step0(self, actions, render=render, passes=passes, ended=ended)
        rec.emit("step", step=int(self.t), dur=round(time.perf_counter() - t, 5), render=bool(render),
                 passes=int(passes))
        if render:
            poses = self.object_poses()
            names = sorted(poses[0]) if poses else []
            rec.save(f"s{int(self.t):04d}", {"pos": np.array([[p[n][0] for n in names] for p in poses], float),
                                              "quat": np.array([[p[n][1] for n in names] for p in poses], float),
                                              "names": np.array(names)})
        return result

    E.step = step


PATCHES = {"realm.inference.client": patch_client, "realm.environments.env": patch_env}


def install(rec: Recorder):
    "A meta-path finder that applies :data:`PATCHES` as those modules load (this process only)."
    import importlib.abc
    import importlib.machinery

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in PATCHES:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None:
                return None
            exec0 = spec.loader.exec_module

            def exec_module(module):
                exec0(module)
                PATCHES[name](module, rec)

            spec.loader.exec_module = exec_module
            return spec

    finder = Finder()
    sys.meta_path.insert(0, finder)
    return finder


def _arg(argv, flag, default):
    return int(argv[argv.index(flag) + 1]) if flag in argv else default


def run(argv):
    import runpy

    rec = Recorder(os.environ.get("ROD_OUT"), os.environ.get("ROD_FRAMES"), os.environ.get("ROD_WIGGLE") == "1",
                   _arg(argv, "--horizon", 8), _arg(argv, "--num_envs", 1))
    install(rec)
    rec.emit("start", argv=list(argv))
    sys.argv = ["examples/02_evaluate.py", *argv]
    runpy.run_path("examples/02_evaluate.py", run_name="__main__")


# ----- host comparison ----------------------------------------------------------------------------------------------

def pixel_mad(a, b) -> float:
    import numpy as np

    return float(np.abs(a[..., :3].astype(float) - b[..., :3].astype(float)).mean())


def frame_diffs(run_a: Path, run_b: Path) -> dict:
    """{camera: [MAD per common query file]} between two runs' ``frames`` (the reset query q0000 excluded: both runs
    render it the same way)."""
    import numpy as np

    out = {}
    common = sorted({p.name for p in run_a.glob("q*.npz")} & {p.name for p in run_b.glob("q*.npz")})
    for name in common:
        if name.startswith("q0000_"):
            continue
        fa, fb = np.load(run_a / name), np.load(run_b / name)
        for cam in fa.files:
            if cam != "q":
                out.setdefault(cam, []).append(pixel_mad(fa[cam], fb[cam]))
    return out


def state_diff(run_a: Path, run_b: Path) -> dict:
    "Largest |difference| of the robot state at the queries and of the object poses at the common rendered steps."
    import numpy as np

    q = pos = quat = 0.0
    files = 0
    for p in sorted(run_a.glob("q*.npz")):
        if (run_b / p.name).exists():
            q = max(q, float(np.abs(np.load(p)["q"] - np.load(run_b / p.name)["q"]).max()))
            files += 1
    for p in sorted(run_a.glob("s*.npz")):
        if (run_b / p.name).exists():
            a, b = np.load(p), np.load(run_b / p.name)
            pos = max(pos, float(np.abs(a["pos"] - b["pos"]).max(initial=0.0)))
            quat = max(quat, float(np.abs(a["quat"] - b["quat"]).max(initial=0.0)))
            files += 1
    return dict(q=q, obj_pos=pos, obj_quat=quat, files=files)


def outcomes(cell: Path) -> list:
    "[(run_id, stage, binary_SR)] from the cell's report CSVs."
    import csv

    rows = []
    for f in sorted(cell.glob("**/reports/*.csv")):
        with open(f, newline="") as fh:
            rows += [(r["run_id"], r["stage"], r["binary_SR"]) for r in csv.DictReader(fh)]
    return sorted(rows)


def compare(every: Path, every2: Path, od: Path, preset: str, frames="rod/frames") -> dict:
    """The A-R72.1 verdict of one preset's three cells (each a lane-A cell directory, frames under ``frames``)."""
    fa, fb, fc = (Path(d) / frames for d in (every, every2, od))
    floor, ondemand = frame_diffs(fa, fb), frame_diffs(fa, fc)
    cams = {}
    for cam in sorted(set(floor) | set(ondemand)):
        f, o = floor.get(cam, []), ondemand.get(cam, [])
        cams[cam] = dict(floor_max=max(f, default=None), od_max=max(o, default=None), n=len(o),
                         ok=bool(f) and bool(o) and max(o) <= max(f))
    state = state_diff(fa, fc)
    if preset == "physx":
        physics_ok = state["files"] > 0 and state["q"] == state["obj_pos"] == state["obj_quat"] == 0.0
    else:
        physics_ok = bool(outcomes(Path(every))) and outcomes(Path(every)) == outcomes(Path(od))
    ok = bool(cams) and all(c["ok"] for c in cams.values()) and physics_ok
    return dict(preset=preset, cameras=cams, state=state, physics_equal=physics_ok, verdict="pass" if ok else "fail")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["compare"]:
        return run(argv)
    import argparse

    p = argparse.ArgumentParser(description="R3.4: on-demand frames against the every-step noise floor")
    p.add_argument("compare")
    p.add_argument("--every", type=Path, required=True)
    p.add_argument("--every2", type=Path, required=True)
    p.add_argument("--od", type=Path, required=True)
    p.add_argument("--preset", choices=("physx", "newton"), required=True)
    a = p.parse_args(argv)
    result = compare(a.every, a.every2, a.od, a.preset)
    print(json.dumps(result, indent=1))
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
