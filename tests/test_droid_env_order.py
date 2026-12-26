"""DROID's env (``env.droid_env``): every simulator read and write, in order, and every value written, pinned.

The env runs over the recording fakes of ``tests/fakes/droid_env.py`` (real plan, robot definition, layout,
``DroidController`` and ``EEControl``; fake assets, sensors, cameras, scene, simulation context, PhysX / Newton
managers and IK worker), for a twin wave of two envs on PhysX and on Newton, in joint and in ``ee_absolute`` control.
Each case journals, phase by phase: construction, reset (with its settle), warm-up (renders and 30 steps), a blind
step, a rendered step (two passes), a step whose state read parks an env (a non-finite object pose), the next step
(the parked env held at the step's start), a rebind and the teardown. The journal is the ordered list of reads (a
``data.<field>`` of an articulation, a sensor's or camera's ``data``), writes (``write_*`` / ``set_*``, buffer writes,
steps, renders, forwards, captures, manager calls) and timer scopes (``Timings`` push / pop); every write's arguments
are hashed (``sim_data.value_digest``: float64 rounded to 1e-9, float32 exact, computed on host-independent kernels),
so a restructuring that adds, drops, reorders or changes a simulator call or a written value fails here.

Pinned in ``tests/droid_env_order.json``: per case and phase, the journal (run-length encoded: ``{"repeat": n,
"of": [...]}``) and the written values' digests in order. Regenerate (only for a deliberate change, stated in the
commit) with::

    uv run python -m tests.test_droid_env_order --write
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.fakes import droid_env as harness
from tests.fakes.sim_data import value_digest

PINS = Path(__file__).with_name("droid_env_order.json")
TASK = "put_green_block_into_bowl"
MAIN = "cube"
CASES = tuple(f"{family}/{control}" for family in ("physx", "newton") for control in ("joint", "ee_absolute"))
PARKED_ENV = 1
#: Digests per line of the JSON.
DIGESTS_PER_LINE = 8


def entry(call) -> str:
    "One journal entry as text: ``label.member`` and its recorded arguments."
    label, member, *args = call
    return f"{label}.{member}" + (f"({', '.join(repr(a) if not isinstance(a, str) else a for a in args)})"
                                  if args else "")


def actions(env, control, t):
    "The command of step ``t``: joint targets or an EE pose near the start, gripper open / closed in turn."
    gripper = np.full((env.num_envs, 1), 1.0 if t % 2 else -1.0)
    offsets = 0.01 * (t + 1) * np.arange(1, 8) / 7
    if control == "joint":
        arm = env._hold_q[:, env.handles.arm_joint_ids].numpy().astype(np.float64) + offsets
        return np.concatenate([arm, gripper], axis=1)
    pose = np.tile([0.45, 0.02, 0.32, np.pi, 0.05, -0.1], (env.num_envs, 1)) + offsets[:6]
    return np.concatenate([pose, gripper], axis=1)


def _object_pose(env, name):
    "The main object's root pose rows (not through the journalled read)."
    key = env.handles.env_objects[PARKED_ENV][name].key
    return vars(env.handles.objects[key].data)["root_pose_w"].torch, env.handles.env_objects[PARKED_ENV][name].inst


def run(monkeypatch, case):
    """``{phase: (journal entries, value digests, the writes' label.member)}`` of one case."""
    family, control = case.split("/")
    module, journal = harness.load(monkeypatch)
    plan = harness.plan_of(TASK, control)
    phases = {}

    def phase(name):
        phases[name] = ([entry(call) for call in journal], [value_digest(a, k) for *_, a, k in journal.values],
                        [f"{label}.{member}" for label, member, *_ in journal.values])
        journal.clear()

    env = harness.open_env(monkeypatch, module, journal, plan, family)
    phase("construction")
    env.reset()
    phase("reset")
    env.warmup()
    phase("warmup")
    env.step(actions(env, control, 0), render=False)
    phase("blind_step")
    env.step(actions(env, control, 1), render=True, passes=2)
    phase("rendered_step")
    pose, row = _object_pose(env, MAIN)
    good = pose[row].copy()
    pose[row, 0] = np.nan                                  # the next state read finds env 1's object non-finite
    env.step(actions(env, control, 2), render=True)
    assert env._parking.parked.tolist() == [i == PARKED_ENV for i in range(env.num_envs)]
    phase("parking_step")
    pose[row] = good
    env.step(actions(env, control, 3), render=False)       # parked from the step's start
    phase("parked_step")
    env.rebind(harness.plan_of(TASK, control, run_ids=(2, 3)))
    phase("rebind")
    env.close()
    phase("close")
    return phases


def compress(entries, longest=512):
    """Run-length encoding: the longest-covering block repeated back to back becomes ``{"repeat": n, "of": block}``
    (blocks compressed in turn)."""
    out, i, size = [], 0, len(entries)
    while i < size:
        best = (1, 1)
        for width in range(1, min(longest, (size - i) // 2) + 1):
            if entries[i + width] != entries[i] or entries[i:i + width] != entries[i + width:i + 2 * width]:
                continue
            repeats = 2
            while entries[i:i + width] == entries[i + repeats * width:i + (repeats + 1) * width]:
                repeats += 1
            if width * repeats > best[0] * best[1]:
                best = (width, repeats)
        width, repeats = best
        if repeats == 1:
            out.append(entries[i])
        else:
            out.append({"repeat": repeats, "of": compress(entries[i:i + width], longest)})
        i += width * repeats
    return out


def expand(encoded):
    out = []
    for item in encoded:
        out.extend(expand(item["of"]) * item["repeat"] if isinstance(item, dict) else [item])
    return out


def pins_of(phases):
    "The JSON form of one case: per phase the encoded journal, its length and the digests, a line per eight."
    return {name: dict(calls=len(entries), writes=len(values), journal=compress(entries),
                       values=[" ".join(values[k:k + DIGESTS_PER_LINE]) for k in range(0, len(values), DIGESTS_PER_LINE)])
            for name, (entries, values, _) in phases.items()}


def first_difference(got, want):
    k = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    return k, got[max(0, k - 3):k + 3], want[max(0, k - 3):k + 3]


@pytest.fixture(scope="module")
def pins():
    return json.loads(PINS.read_text())


@pytest.mark.parametrize("case", CASES)
def test_droid_env_reads_writes_and_written_values_are_the_pinned_ones(monkeypatch, pins, case):
    got = run(monkeypatch, case)
    pinned = pins[case]
    assert list(got) == list(pinned)
    for name, (entries, values, writes) in got.items():
        want = expand(pinned[name]["journal"])
        if entries != want:
            k, around, expected = first_difference(entries, want)
            pytest.fail(f"{case} {name}: call {k} of {len(entries)} (pinned {len(want)}) differs:\n"
                        f"  now    {around}\n  pinned {expected}")
        want = " ".join(pinned[name]["values"]).split()
        if values != want:
            k, around, expected = first_difference(values, want)
            write = writes[k] if k < len(writes) else "(none)"
            pytest.fail(f"{case} {name}: written value {k} of {len(values)} (pinned {len(want)}), {write}, differs: "
                        f"now {around}, pinned {expected}")


def test_each_case_covers_what_the_pins_claim(pins):
    "The journal reaches every part of the env the pins are meant to hold (not an empty or truncated run)."
    for case in CASES:
        family, control = case.split("/")
        calls = {name: set(expand(phase["journal"])) for name, phase in pins[case].items()}
        assert "robot.set_joint_effort_target_index" in calls["warmup"]            # the control law, every substep
        assert "timings.push(REALM/control)" in calls["blind_step"]
        assert "robot.write_joint_position_to_sim_index" in calls["parking_step"]  # the park
        assert "sim.forward" in calls["parking_step"]
        assert "robot.write_joint_position_to_sim_index" in calls["parked_step"]
        assert ("ik.solve" in calls["blind_step"]) == (control != "joint")
        assert ("NewtonManager.invalidate_fk" in calls["rebind"]) == (family == "newton")
        assert ("PhysxManager.invalidate_transforms" in calls["rebind"]) == (family == "physx")
        assert "SimulationContext.clear_instance" in calls["close"]
        assert pins[case]["warmup"]["writes"] > 30 * 8


def write():
    "Rewrite the pins from today's code."
    with pytest.MonkeyPatch.context() as monkeypatch:
        cases = {}
        for case in CASES:
            with monkeypatch.context() as patch:
                cases[case] = pins_of(run(patch, case))
    PINS.write_text(json.dumps(cases, indent=1) + "\n")
    print(f"wrote {PINS}: " + ", ".join(f"{case} {sum(p['calls'] for p in phases.values())} calls / "
                                        f"{sum(p['writes'] for p in phases.values())} writes"
                                        for case, phases in cases.items()))


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.test_droid_env_order --write")
    write()
