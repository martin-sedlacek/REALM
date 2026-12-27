"""Isolated DM Robotics processes: binary float64 frames in/out, one batch per DROID EE re-solve.

One stateless solver per env, envs in fixed contiguous shards, exact float64 frames: the result does not
depend on the shard count or the transport."""

from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

#: Request header: kind (b"S" solve, b"Z" reset) and env count; a solve then carries per env
#: q (7), qd (7) and the normalised Cartesian velocity (6) as float64; the reply is 7 float64 per env.
HEADER = struct.Struct("<cI")
REQUEST_WIDTH, REPLY_WIDTH = 20, 7
READY, RESET_DONE = b"R", b"Z"


def default_shards(num_envs):
    """One worker per few CPUs of this task (Slurm allocation or affinity), never more than envs."""
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or len(os.sched_getaffinity(0))
    return max(1, min(num_envs, cpus // 4, 8))


class _Process:
    def __init__(self, python, env):
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen([python, "-u", "-m", "realm.robots.ik_worker"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)

    def write(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def read(self, size):
        data = self.process.stdout.read(size)
        if len(data) != size:
            self.log.seek(0)
            raise RuntimeError(f"DROID IK worker failed: {self.log.read().decode(errors='replace')[-4000:]}")
        return data

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self.log.close()


class IKWorker:
    def __init__(self, num_envs=None, shards=1):
        python = os.environ.get("REALM_CONTROL_PYTHON", "/opt/realm-control-venv/bin/python")
        if not Path(python).is_file():
            raise FileNotFoundError(f"DROID EE control needs {python}; build the control venv or set REALM_CONTROL_PYTHON")
        if shards > 1 and not num_envs:
            raise ValueError("sharded IK workers need the fixed env count")
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]),
                   MUJOCO_GL="disable", PYTHONNOUSERSITE="1", VIRTUAL_ENV=str(Path(python).parents[1]))
        env.pop("PYTHONHOME", None)
        self.num_envs = num_envs
        self.bounds = np.linspace(0, num_envs, shards + 1).round().astype(int) if shards > 1 else None
        self.processes = []
        try:
            for _ in range(shards):
                self.processes.append(_Process(python, env))
            for process in self.processes:
                if process.read(1) != READY:
                    raise RuntimeError("DROID IK worker sent an unexpected handshake")
        except Exception:
            self.close()
            raise

    def solve(self, q, qd, velocity):
        request = np.concatenate([np.asarray(q, np.float64), np.asarray(qd, np.float64),
                                  np.asarray(velocity, np.float64)], axis=1)
        n = len(request)
        if self.bounds is None:
            slices = [(0, n)]
        elif n != self.num_envs:
            raise ValueError(f"sharded IK worker was built for {self.num_envs} envs, got {n}")
        else:
            slices = list(zip(self.bounds[:-1], self.bounds[1:]))
        for process, (a, b) in zip(self.processes, slices):
            process.write(HEADER.pack(b"S", b - a) + request[a:b].tobytes())
        reply = [np.frombuffer(process.read(8 * REPLY_WIDTH * (b - a)), np.float64)
                 for process, (a, b) in zip(self.processes, slices)]
        return np.concatenate(reply).reshape(n, REPLY_WIDTH)

    def reset(self):
        for process in self.processes:
            process.write(HEADER.pack(b"Z", 0))
        for process in self.processes:
            if process.read(1) != RESET_DONE:
                raise RuntimeError("DROID IK worker did not acknowledge reset")

    def close(self):
        for process in self.processes:
            process.close()
        self.processes = []


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


def main():
    import sys

    from realm.robots.robot_ik.robot_ik_solver import RobotIKSolver

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    solvers = [RobotIKSolver()]
    stdout.write(READY)
    stdout.flush()
    while True:
        try:
            kind, count = HEADER.unpack(_read_exact(stdin, HEADER.size))
        except EOFError:
            return
        if kind == b"Z":
            solvers.clear()
            stdout.write(RESET_DONE)
            stdout.flush()
            continue
        request = np.frombuffer(_read_exact(stdin, 8 * REQUEST_WIDTH * count), np.float64).reshape(count, REQUEST_WIDTH)
        while len(solvers) < count:
            solvers.append(RobotIKSolver())
        delta = np.zeros((count, REPLY_WIDTH))
        for i, (solver, row) in enumerate(zip(solvers, request)):
            q, qd, velocity = row[:7].copy(), row[7:14].copy(), row[14:].copy()
            if not np.linalg.norm(velocity) < 1e-4:   # `not <` keeps the original NaN semantics; NaN is refused earlier (finite_actions)
                speed = solver.cartesian_velocity_to_joint_velocity(velocity,
                            dict(joint_positions=q, joint_velocities=qd))
                delta[i] = solver.joint_velocity_to_delta(speed)
        stdout.write(delta.tobytes())
        stdout.flush()


if __name__ == "__main__":
    main()
