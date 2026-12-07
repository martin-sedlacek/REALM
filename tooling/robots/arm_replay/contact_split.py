"""R3.2 in the bare replay scene, split by contact (NOTE 116; host; reads ``droid_replay replay --scene bare --trace``
npz files).

    uv run python -m tooling.robots.arm_replay.contact_split <bare runs dir> [--hosted <hosted runs dir>] [--md <file>]

Per replay: whether the arm or fingers touched the main object (``trace_main_force`` or ``trace_finger_force``
above :data:`CONTACT_N`) or anything else (``trace_env_force``: in the bare scene that is the support, since the
scene holds only the support and the main), and the first step of each. Then the R3.2 statistics of
``tooling.robots.arm_replay.alignment`` (aligned pairing: sim_t against real row t + ``REAL_OFFSET``; and with the
episode's best fixed lag), over three sets per (preset, control):

* ``all``: every episode, whole and free (steps before the first gripper-close command);
* ``no_contact``: only the episodes in which the robot touched nothing;
* ``before_contact``: every episode up to its first contact step (the whole episode when there is none).

**Headline rule** (NOTE 116): ``no_contact`` when at least :data:`HEADLINE_MIN` episodes touch nothing, otherwise
``before_contact`` over all episodes, and the report says which. If more than :data:`CUBE_TOUCH_MAX` episodes touch
the main object, the report says so (a rule parking the main outside reach is then to be proposed, not built here).
``--hosted`` adds the hosted-scene numbers of the same episodes (aligned, whole / free) side by side.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from tooling.robots.arm_replay import alignment as A
from tooling.robots.arm_replay.droid_replay import REAL_OFFSET, best_lag

#: A force above this [N] is contact.
CONTACT_N = 0.1
HEADLINE_MIN = 15
CUBE_TOUCH_MAX = 5
SETS = ("all", "no_contact", "before_contact")


def first(mask) -> int | None:
    idx = np.flatnonzero(np.asarray(mask, bool))
    return int(idx[0]) if len(idx) else None


def contacts(z, threshold: float = CONTACT_N) -> dict:
    "First contact steps of one traced replay: main (incl. fingers on it), support / other, any; and step counts."
    main = (np.asarray(z["trace_main_force"], float) > threshold) | (
        np.asarray(z["trace_finger_force"], float).reshape(len(z["trace_main_force"]), -1).max(axis=1) > threshold)
    other = np.asarray(z["trace_env_force"], float) > threshold
    target = np.nan_to_num(np.asarray(z["trace_target_force"], float)) > threshold
    other = other | target
    anyc = main | other
    return dict(main_first=first(main), support_first=first(other), first=first(anyc),
                main_steps=int(main.sum()), support_steps=int(other.sum()), steps=len(anyc))


def stats(sim, real, cmd, stop=None, chain=None) -> dict:
    "aligned and lag errors over sim steps [0, stop), and their free-space parts (before the first close)."
    k = A.free_end(cmd)
    lag = best_lag(sim, real)
    out = {}
    for name, d in (("aligned", 0), ("lag", lag)):
        out[name] = dict(whole=A.errors(sim, real, d, REAL_OFFSET, stop=stop, chain=chain),
                         free=A.errors(sim, real, d, REAL_OFFSET, stop=k if stop is None else min(k, stop),
                                       chain=chain))
    return out


def _runs(directory):
    for path in sorted(glob.glob(str(Path(directory) / "droid_ep*_*.npz"))):
        stem = Path(path).stem
        tail = stem[len("droid_ep000000_"):]
        control = (tail.split("+", 1)[1] if "+" in tail else tail).split("_", 1)[1]
        yield int(stem[8:14]), A.preset_of(path), control, path


def analyze(bare_dir, hosted_dir=None, threshold: float = CONTACT_N) -> dict:
    "{(preset, control): {episodes: {ep: contacts}, sets: {set: [stats]}, headline, cube_touch, hosted}}."
    from realm.robots.droid_control import panda_chain

    chain = panda_chain()
    groups = {}
    for ep, preset, control, path in _runs(bare_dir):
        z = np.load(path, allow_pickle=False)
        c = contacts(z, threshold)
        g = groups.setdefault(f"{preset}/{control}", dict(episodes={}, sets={s: {} for s in SETS}))
        g["episodes"][ep] = c
        g["sets"]["all"][ep] = stats(z["sim"], z["real"], z["cmd"], chain=chain)
        if c["first"] is None:
            g["sets"]["no_contact"][ep] = g["sets"]["all"][ep]
        if c["first"] is None:
            g["sets"]["before_contact"][ep] = g["sets"]["all"][ep]
        elif c["first"] > 0:   # an episode touching at its first step has no contact-free steps
            g["sets"]["before_contact"][ep] = stats(z["sim"], z["real"], z["cmd"], stop=c["first"], chain=chain)
    for key, g in groups.items():
        free = len(g["sets"]["no_contact"])
        g["headline"] = "no_contact" if free >= HEADLINE_MIN else "before_contact"
        g["cube_touch"] = sum(c["main_first"] is not None for c in g["episodes"].values())
        g["propose_main_parking"] = g["cube_touch"] > CUBE_TOUCH_MAX
    if hosted_dir is not None:
        for ep, preset, control, path in _runs(hosted_dir):
            g = groups.get(f"{preset}/{control}")
            if g is not None and ep in g["episodes"]:
                z = np.load(path, allow_pickle=False)
                g.setdefault("hosted", {})[ep] = stats(z["sim"], z["real"], z["cmd"], chain=chain)
    return groups


def _agg(rows, pairing, span):
    if not rows:
        return "-"
    v = {k: np.array([r[pairing][span][k] for r in rows.values()]) for k in ("joint", "worst", "ee")}
    inside = int(((v["joint"] < 1) & (v["ee"] < 10)).sum())
    return (f"{np.median(v['joint']):.2f} / {np.median(v['worst']):.2f} deg, {np.median(v['ee']):.1f} mm "
            f"(n={len(rows)}, inside 1 deg & 1 cm {inside})")


def report(groups) -> list:
    lines = []
    for key, g in sorted(groups.items()):
        eps = g["episodes"]
        touch = sorted(e for e, c in eps.items() if c["first"] is not None)
        lines.append(f"## {key}: {len(eps)} episodes; {len(eps) - len(touch)} touch nothing; main touched in "
                     f"{g['cube_touch']}, support / other in {sum(c['support_first'] is not None for c in eps.values())}")
        lines.append(f"headline set: **{g['headline']}** (rule: no_contact if >= {HEADLINE_MIN} episodes touch nothing)"
                     + (f"; main touched in more than {CUBE_TOUCH_MAX} episodes: propose parking the main outside reach"
                        if g["propose_main_parking"] else ""))
        lines.append("| episode | first contact | main first | support first | main steps | support steps |")
        lines.append("|---|---|---|---|---|---|")
        for e in sorted(eps):
            c = eps[e]
            lines.append(f"| {e} | {c['first']} | {c['main_first']} | {c['support_first']} | {c['main_steps']} | "
                         f"{c['support_steps']} |")
        lines.append("| set | aligned whole (median joint / worst joint, EE) | aligned free | lag whole | lag free |")
        lines.append("|---|---|---|---|---|")
        for name in SETS + (("hosted",) if g.get("hosted") else ()):
            rows = g["sets"][name] if name in g["sets"] else g["hosted"]
            lines.append(f"| {name} | " + " | ".join(_agg(rows, p, s) for p in ("aligned", "lag") for s in ("whole", "free"))
                         + " |")
        lines.append("")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("bare", type=Path)
    parser.add_argument("--hosted", type=Path)
    parser.add_argument("--threshold", type=float, default=CONTACT_N)
    parser.add_argument("--md", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    groups = analyze(args.bare, args.hosted, args.threshold)
    lines = report(groups)
    print("\n".join(lines))
    if args.md:
        args.md.write_text("\n".join(lines) + "\n")
    if args.json:
        args.json.write_text(json.dumps(groups, indent=1, default=float))
    return 0 if groups else 1


if __name__ == "__main__":
    raise SystemExit(main())
