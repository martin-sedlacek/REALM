"""Arm dynamics presets x engine in REALM_v2: replay RMSE of G1D to the real G1-D per probe segment kind, and G1 step
responses (controller_response). Real reference: mean of the thesis' three runs; their spread is the floor.

    python tooling/robots/arm_replay/compare.py OUT_DIR [--real MASTER_THESIS/data/sim2real]

OUT_DIR holds run.sbatch's reports. The real runs (segment boundaries and the run-to-run floor) come from the
master-thesis sim2real data (default: $REALM_SIM2REAL, else ~/projects/master-thesis/data/sim2real)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARM = [*range(7), *range(8, 15)]  # canonical arm columns
KINDS = ("hold", "step", "sine", "sweep")
REAL_RUNS = ("20261026-124755", "20261026-133450", "20261026-134141")


def rmse(a, b):
    "Root mean square difference in mrad."
    return 1000 * float(np.sqrt(((a - b) ** 2).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="run.sbatch's report directory")
    parser.add_argument("--real", type=Path, default=Path(os.environ.get(
        "REALM_SIM2REAL", Path.home() / "projects/master-thesis/data/sim2real")))
    args = parser.parse_args()
    segments = json.loads((args.real / f"{REAL_RUNS[0]}_real.json").read_text())["segments"]
    real = np.load(HERE / "probe_states.npy")[:, ARM]
    runs = [np.load(args.real / f"{run}_real.npz")["q_meas"] for run in REAL_RUNS]

    def aligned(sim, segment):
        "A segment's sim states after step k against the real states measured before step k + 1."
        return rmse(sim[segment["start"]:segment["end"] - 1], real[segment["start"] + 1:segment["end"]])

    def by_kind(values):
        "Mean per segment kind (KINDS order), NaN for a kind without segments."
        return [np.mean([v for v, s in zip(values, segments) if s["kind"] == kind] or [np.nan]) for kind in KINDS]

    print("G1D replay of the real probe, table out of reach, RMSE to the real robot [mrad] (thesis on PhysX: sweep 9.1 nominal -> 5.6 fitted)")
    print(f"{'':26s}" + "".join(f"{k:>8s}" for k in KINDS))
    floor = [np.mean([rmse(r[s["start"]:s["end"]], real[s["start"]:s["end"]]) for r in runs]) for s in segments]
    print(f"{'real run-to-run':26s}" + "".join(f"{v:8.2f}" for v in by_kind(floor)))
    for engine in ("physx", "newton"):
        for dyn in ("nominal", "g1d_sysid"):
            path = args.out / f"G1D_replay_free_{engine}_{dyn}.states.npy"
            if path.exists():
                sim = np.load(path)[:, ARM]
                values = [aligned(sim, s) for s in segments]
                print(f"{engine + ' ' + dyn:26s}" + "".join(f"{v:8.2f}" for v in by_kind(values)))

    print("\nG1 step responses (0.2 rad): 90 % rise [ms] / overshoot [%], arm joints 0-6 of the first arm")
    for engine in ("physx", "newton"):
        for dyn in ("nominal", "g1d_sysid", "g1d_sysid_all"):
            path = args.out / f"G1_step_{engine}_{dyn}.json"
            if path.exists():
                arms = json.loads(path.read_text())["arms"]
                cells = [f"{1000 * (m['rise_s'] or np.nan):4.0f}/{100 * m['overshoot']:4.1f}" for m in list(arms.values())[:7]]
                print(f"{engine:6s} {dyn:14s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
