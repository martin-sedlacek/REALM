"""P8.4.1 credit table (host): what the live ladder credits the probe policies, and every credit P8.4.1 forbids.

    uv run python -m tooling.physics.credit_table <out root>

Reads the scoring probe's per-wave ``p8s_*.npz`` (``done_live`` (S, N, K) per step / env / stage, ``stages`` per env
'|'-joined, ``run_ids``) under ``<root>/droid/<preset>/<policy>/<kind>/<task>/...``,
``<root>/shared/<preset>/<robot>/<policy>/<kind>/<task>/...`` and ``<root>/replay/<preset>/<task>/...``; a directory
whose name holds ``.fail`` is skipped. The ladder is monotone, so a stage counts once it is ever credited. The
probe that writes them runs the P5c probe policies with the scoring package's shadow ladders beside the live one
(branch ``p8-scoring``, not on ``main``); only ``done_live`` is read here.

Rules (P8.4.1): ``hold`` and ``noise`` earn no stage; ``sweep`` and ``push`` earn no stage naming a grasp, a lift
or a placement into or onto a target. Every other policy (the pi0.5 replay) is listed, never an exception.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

#: Stages a policy that never closes on the object must not earn (prefix match).
FORBIDDEN_MOVING = ("GRASP", "LIFT", "PLACE_INTO", "PLACE_ONTO")
IDLE = ("hold", "noise")
MOVING = ("sweep", "push")
#: The drawers (R1.6, A-R20): the stages a no-skill moving probe (the drawer probe's ``sweep`` / ``push``) may earn,
#: and never one beyond. A brushing hand moves an open drawer by tens of mm (R1.6 at 54fec1a: openness 1.0 -> 0.71-
#: 0.77), so close_drawer's first joint stage is allowed; open_drawer's TOUCH_AND_MOVE_JOINT is met by touch (the 1.x
#: rule). The drawer probe's ``push`` on close_drawer is a deliberate push along the axis (the task's own skill) and is
#: listed in the summary, not held to this set (it is a reference, not a no-skill probe).
DRAWER_PROBE_ALLOWED = {
    "close_drawer": dict(sweep=("REACH", "TOUCH_AND_MOVE_JOINT", "CLOSE_JOINT_SMALL")),
    "open_drawer": dict(sweep=("REACH", "TOUCH_AND_MOVE_JOINT"), push=("REACH", "TOUCH_AND_MOVE_JOINT")),
}
#: Positive references, not negative tests (A-R21.1): probes that perform the task's own skill and are expected to
#: earn its full ladder, listed so no allowed set is applied to them.
REFERENCES = {
    "close_drawer": ("push",),       # the drawer probe's push along the axis closes the drawer (R1.6: 16/16 success)
    "push_switch": ("push",),        # the scripted press turns the switch on (R5.3)
}


def drawer_credit_violations(task: str, policy: str, credited) -> list:
    """The stages ``policy`` earned on drawer ``task`` beyond :data:`DRAWER_PROBE_ALLOWED` (empty: none, or no rule);
    a reference (:data:`REFERENCES`) is never held to a set."""
    if policy in REFERENCES.get(task, ()):
        return []
    allowed = DRAWER_PROBE_ALLOWED.get(task, {}).get(policy)
    if allowed is None:
        return [] if policy not in IDLE else list(credited)
    return [s for s in credited if s not in allowed]


def cell_of(rel_parts):
    "(group, policy, kind, cell) of an npz's path parts relative to the root."
    cell = "/".join(rel_parts[:-2])
    if rel_parts[0] == "droid":
        _, preset, policy, kind, _task = rel_parts[:5]
        return f"DROID {preset} {policy}", policy, kind, cell
    if rel_parts[0] == "shared":
        _, preset, robot, policy, kind, _task = rel_parts[:6]
        return f"{robot} {preset} {policy}", policy, kind, cell
    _, preset, _task = rel_parts[:3]
    return f"DROID {preset} replay(pi0.5)", "replay", "Default", cell


def forbidden(policy: str, credited: list) -> bool:
    "Whether ``credited`` (stage names) breaks P8.4.1 for ``policy``."
    if policy in IDLE:
        return bool(credited)
    if policy in MOVING:
        return any(s.startswith(FORBIDDEN_MOVING) for s in credited)
    return False


def credit_table(root):
    "({group: Counter(last stage credited)}, [(cell, kind, run id, stages credited)] breaking P8.4.1)."
    root = Path(root)
    table = collections.defaultdict(collections.Counter)
    violations = []
    for f in sorted(root.rglob("p8s_*.npz")):
        if any(".fail" in p for p in f.parts):
            continue
        group, policy, kind, cell = cell_of(f.relative_to(root).parts)
        d = np.load(f, allow_pickle=True)
        final = d["done_live"].any(axis=0)        # (N, K): stage ever credited
        for i in range(final.shape[0]):
            names = str(d["stages"][i]).split("|")
            got = [names[k] for k in range(len(names)) if final[i, k]]
            table[group][got[-1] if got else "none"] += 1
            if forbidden(policy, got):
                violations.append((cell, kind, int(d["run_ids"][i]), got))
    return table, violations


def render(table, violations) -> str:
    lines = [f"{g:34s} episodes {sum(table[g].values()):5d}  last stage credited: " +
             ", ".join(f"{k} {v}" for k, v in table[g].most_common()) for g in sorted(table)]
    lines += ["", f"P8.4.1 rule exceptions (hold/noise any stage; sweep/push grasp, lift or placement): {len(violations)}"]
    lines += [f"   {v}" for v in violations]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the scoring probe's output root")
    print(render(*credit_table(parser.parse_args().root)), end="")


if __name__ == "__main__":
    main()
