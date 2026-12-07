"""Compare UnifoLM responses to recorded and simulated observations.

Three recorded frames and the first three observations of a simulator dump (``--dump``: a pickled array of
dicts with half-resolution ``head``, ``lw``, ``rw`` images and the ``state``) are fed in every combination of
images and state; per combination it prints how far the chunk moves each hand and the lowest gripper command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.policies.unifolm.offline_check import CAMS, frame_at, load_recordings, load_server, vec

SAMPLES = 3


def full_resolution(image):
    "The dump keeps half resolution."
    return np.repeat(np.repeat(image, 2, 0), 2, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--vlm", required=True)
    args = parser.parse_args()
    root = Path(args.data)
    data, episodes, task = load_recordings(root)
    server = load_server(args.ckpt, args.vlm)

    sim = [({"full_image": full_resolution(q["head"]), "left_wrist": full_resolution(q["lw"]),
             "right_wrist": full_resolution(q["rw"])}, np.asarray(q["state"], np.float32))
           for q in np.load(args.dump, allow_pickle=True)[:SAMPLES]]
    real = []
    for _, episode in episodes.iloc[np.linspace(0, len(episodes) - 1, SAMPLES).astype(int)].iterrows():
        start, length = int(episode["dataset_from_index"]), int(episode["length"])
        t = int(0.05 * length)
        rows = data.iloc[start + t: start + t + 1]
        real.append(({key: frame_at(root, camera, episode, t) for key, camera in CAMS.items()},
                     vec(rows, "observation.state", "torso")[0].astype(np.float32)))

    def run(images, state):
        reply = server.get_server_action({"observations": [dict(images, instruction=task, state=state)]})
        chunk = np.asarray(json.loads(reply.body), np.float64)
        return {
            "left_cm": float(100 * np.linalg.norm(chunk[-1, 0:3] - state[0:3])),
            "right_cm": float(100 * np.linalg.norm(chunk[-1, 9:12] - state[9:12])),
            "min_grip": float(chunk[:, 18:20].min()),
        }

    for name, (image_source, state_source) in {
        "real images + real state": (real, real),
        "sim images + sim state": (sim, sim),
        "real images + sim state": (real, sim),
        "sim images + real state": (sim, real),
    }.items():
        results = [run(images, state) for images, _ in image_source for _, state in state_source]
        print(f"SWAP {name:26s} hand moves over the chunk: left {np.mean([r['left_cm'] for r in results]):5.1f} cm, "
              f"right {np.mean([r['right_cm'] for r in results]):5.1f} cm; lowest gripper command "
              f"{np.min([r['min_grip'] for r in results]):.2f}", flush=True)


if __name__ == "__main__":
    main()
