"""The shared engine's simulator reads and writes per reset and per control step, in order.

The shared robots' env (``env.shared_env``) runs over the recording fakes of ``tests/fakes/task_env.py``: every write and step of the scene, the
simulation context, the articulations and the cameras, and every read of their data, lands in one journal. The
expected journals below are what the env does today on PhysX (a native task, two envs) and on Newton (a DROID twin,
one env): construction, reset (also of perturbed waves), and blind, filmed and query steps. A simulator
call added, removed or reordered by a restructuring fails here.

The values written are pinned too (d2 commit 0): the same runs record the arguments of every articulation, sensor
and camera write (``journal.values``), hashed by ``sim_data.value_digest`` (floats rounded to 1e-9, so the same on
every host) and compared with ``tests/shared_env_values.json``. Regenerate (only for a deliberate change, stated in
the commit) with::

    uv run python -m tests.test_shared_env_order --write
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.fakes import task_env as harness
from tests.fakes.sim_data import value_digest

H = 1.0 / 120                          # G1D's physics step (s); four substeps per 30 Hz control step
WRITE = ("scene", "write_data_to_sim")
UPDATE = ("scene", "update", H)
TARGET = ("robot", "set_joint_position_target_index")
RENDER = ("sim", "render")
FIRST = ("cameras", "update_batch", 3, 1.0 / 30)   # the three cameras together, their clock advanced a control step
CAPTURE = ("cameras", "update_batch", 3, 0.0)      # a further pass of the same capture
COMMAND = ("robot", "data.default_joint_pos")   # joint targets start from the default joint positions
IMAGES = [("cam_head_left", "data"), ("cam_left_wrist", "data"), ("cam_right_wrist", "data")]
HANDS = [f"contact_{side}_dex1_{link}" for side in ("left", "right")
         for link in ("finger_link_1", "finger_link_2", "base_link")]


def physics():
    "Four substeps; none renders (a rendered step captures after the state read, d2b)."
    return [entry for k in range(4) for entry in (WRITE, ("sim", "step", False), UPDATE)]


def slewed():
    "Newton: the joint target moves toward the command before every substep."
    return [entry for k in range(4) for entry in (TARGET, WRITE, ("sim", "step", False), UPDATE)]


def defaults(objects):
    "Each object's default (or planned) root pose and zero velocity, then the robot at its start."
    return [*(entry for name in objects for entry in ((name, "data.default_root_pose"),
                                                     (name, "write_root_pose_to_sim_index"),
                                                     (name, "data.default_root_vel"),
                                                     (name, "write_root_velocity_to_sim_index"))),
            COMMAND, ("robot", "write_joint_position_to_sim_index"), ("robot", "write_joint_velocity_to_sim_index"),
            TARGET, WRITE]


def packed(objects):
    """The score's one packed read: tracked hand links, robot joint positions and velocities (P1f: the velocities are
    the buffer Isaac Lab refreshes at every scene.update, no new simulator query), then every object's root pose."""
    return [("robot", "data.body_pos_w"), ("robot", "data.joint_pos"), ("robot", "data.joint_vel"),
            *((name, "data.root_pose_w") for name in objects)]


def first_rendered_observation(objects):
    """The poses written at reset reach the renderer; the settled state read and judged (the score's read, d2b: as
    DROID's reset), which the scorer's reference and the first observation's state then read from; two converged
    captures; the first observation's frames."""
    hands = [(link, "data") for link in HANDS]
    main = [("contact_main", "data")] if objects == NATIVE_OBJECTS else []
    return [("sim", "forward"), *packed(objects), *hands, *main, RENDER, FIRST, RENDER, CAPTURE, *IMAGES]


NATIVE = "G1/put_fruit_on_plate"
NATIVE_OBJECTS = ("apple", "plate", "water_glass", "corkscrew")
TWIN = "REALM_DROID10_TWIN/pick_spoon/default.yaml"
TWIN_OBJECTS = ("teaspoon", "can_of_soda", "half_apple", "beaker", "plate", "tray")


@pytest.fixture
def env_module(monkeypatch):
    return harness.load(monkeypatch)


@pytest.mark.parametrize("family", ["physx", "newton"])
def test_construction_reads_and_writes_the_simulator_in_order(monkeypatch, env_module, family):
    module, journal = env_module
    task, main = (NATIVE, "apple") if family == "physx" else (TWIN, "teaspoon")
    harness.open_env(monkeypatch, module, journal, task, family=family)
    newton = family == "newton"
    assert journal == [*[("newton", "before_reset")] * newton, ("sim", "reset"), *[("newton", "after_reset")] * newton,
                       ("scene", "update", 0.0),                                  # DROID's reset bracket
                       (main, "data.body_mass"), (main, "data.body_inertia"),     # the B-HOBJ baseline
                       ("collision_arm_0", "data"),                               # the collision monitor's device
                       ("robot", "data.joint_vel_limits")]          # once: divergence bound and Newton slew rate


def test_physx_reset_and_steps_read_and_write_the_simulator_in_order(monkeypatch, env_module):
    module, journal = env_module
    env, _ = harness.build(monkeypatch, module, journal, NATIVE, family="physx", run_ids=(0, 1))
    score = [*packed(NATIVE_OBJECTS), *((link, "data") for link in HANDS), ("contact_main", "data")]

    env.reset()
    assert journal == [("scene", "reset"), *defaults(NATIVE_OBJECTS),
                       *[TARGET, *physics()] * 15,                       # 0.5 s settle at 30 Hz, arms held
                       *first_rendered_observation(NATIVE_OBJECTS)]
    journal.clear()
    env.step(harness.actions(env), render=False, passes=1)               # blind
    assert journal == [COMMAND, TARGET, *physics(), *score]
    journal.clear()
    env.step(harness.actions(env), render=True, passes=1)                # filmed: rendered after the read
    assert journal == [COMMAND, TARGET, *physics(), *score, RENDER, FIRST, *IMAGES]
    journal.clear()
    env.step(harness.actions(env), render=True, passes=2)                # a policy query, two passes deep
    assert journal == [COMMAND, TARGET, *physics(), *score, RENDER, FIRST, RENDER, CAPTURE, *IMAGES]


def test_newton_twin_reset_and_steps_read_and_write_the_simulator_in_order(monkeypatch, env_module):
    module, journal = env_module
    env, _ = harness.build(monkeypatch, module, journal, TWIN, family="newton")
    score = [*packed(TWIN_OBJECTS), *((link, "data") for link in HANDS)]

    env.reset()
    zero_velocities = [entry for name in TWIN_OBJECTS
                       for entry in ((name, "data.default_root_vel"), (name, "write_root_velocity_to_sim_index"))]
    assert journal == [("scene", "reset"), *defaults(TWIN_OBJECTS),
                       *slewed() * 60,                                   # slew rate from the limits read at build                                   # DROID's 2 s settle at 30 Hz
                       *zero_velocities, WRITE,
                       *first_rendered_observation(TWIN_OBJECTS)]
    journal.clear()
    env.step(harness.actions(env), render=False, passes=1)
    assert journal == [COMMAND, *slewed(), *score]
    journal.clear()
    env.step(harness.actions(env), render=True, passes=2)
    assert journal == [COMMAND, *slewed(), *score, RENDER, FIRST, RENDER, CAPTURE, *IMAGES]


MASS = [("set_masses_index",), ("set_inertias_index",)]


def test_physx_resets_of_perturbed_waves_read_and_write_in_order(monkeypatch, env_module):
    """P6s2c2: a perturbed wave writes everything its plan says at one point, before the one settle (DROID's
    ``apply_initial_state``): VB-POSE's planned poses are the objects' reset writes, B-HOBJ follows them; no
    second settle, no reads of the settled scene."""
    module, journal = env_module
    env, _ = harness.build(monkeypatch, module, journal, NATIVE, family="physx", run_ids=(0, 1), perturbation="VB-POSE")
    env.reset()
    assert journal == [("scene", "reset"), *defaults(NATIVE_OBJECTS),        # the apple's write carries its plan
                       *[TARGET, *physics()] * 15,                            # the one 0.5 s settle
                       *first_rendered_observation(NATIVE_OBJECTS)]

    journal.clear()
    env, _ = harness.build(monkeypatch, module, journal, NATIVE, family="physx", run_ids=(0, 1), perturbation="B-HOBJ")
    env.reset()
    assert journal == [("scene", "reset"), *defaults(NATIVE_OBJECTS),
                       *(("apple", *call) for call in MASS),                      # the main object's mass
                       *[TARGET, *physics()] * 15,
                       *first_rendered_observation(NATIVE_OBJECTS)]


def test_newton_twin_resets_of_perturbed_waves_read_and_write_in_order(monkeypatch, env_module):
    module, journal = env_module
    zero_velocities = [entry for name in TWIN_OBJECTS
                       for entry in ((name, "data.default_root_vel"), (name, "write_root_velocity_to_sim_index"))]
    settle = [*slewed() * 60, *zero_velocities, WRITE]
    env, _ = harness.build(monkeypatch, module, journal, TWIN, family="newton", perturbation="V-VIEW")
    env.reset()
    rig = [("cam_head_left", "data"), ("cam_head_left", "data"),               # the calibrated rig, once
           ("cam_head_left", "set_world_poses")]
    assert journal == [("scene", "reset"), *defaults(TWIN_OBJECTS), *rig, *settle,
                       *first_rendered_observation(TWIN_OBJECTS)]
    journal.clear()
    env.reset()                                                                   # placed again, not read again
    assert journal == [("scene", "reset"), *defaults(TWIN_OBJECTS), ("cam_head_left", "set_world_poses"), *settle,
                       *first_rendered_observation(TWIN_OBJECTS)]

    journal.clear()
    env, _ = harness.build(monkeypatch, module, journal, TWIN, family="newton", perturbation="B-HOBJ")
    env.reset()
    assert journal == [("scene", "reset"), *defaults(TWIN_OBJECTS), *(("teaspoon", *call) for call in MASS),
                       *settle, *first_rendered_observation(TWIN_OBJECTS)]


# ----- the values written ---------------------------------------------------------------------------------------------

VALUES = Path(__file__).with_name("shared_env_values.json")
DIGESTS_PER_LINE = 8


def written_values(monkeypatch):
    """``{run: [(label.member, digest) per write]}`` of the runs above: construction, reset and steps on both
    engines, and the resets of perturbed waves."""
    module, journal = harness.load(monkeypatch)
    runs = {}

    def take(name):
        runs[name] = [(f"{label}.{member}", value_digest(args, kwargs)) for label, member, args, kwargs in journal.values]
        journal.clear()

    for family, task in (("physx", NATIVE), ("newton", TWIN)):
        journal.clear()
        harness.open_env(monkeypatch, module, journal, task, family=family)
        take(f"{family}/construction")
    env, _ = harness.build(monkeypatch, module, journal, NATIVE, family="physx", run_ids=(0, 1))
    env.reset()
    take("physx/reset")
    for name, render, passes in (("blind", False, 1), ("filmed", True, 1), ("query", True, 2)):
        env.step(harness.actions(env), render=render, passes=passes)
        take(f"physx/{name}_step")
    env, _ = harness.build(monkeypatch, module, journal, TWIN, family="newton")
    env.reset()
    take("newton/reset")
    for name, render, passes in (("blind", False, 1), ("query", True, 2)):
        env.step(harness.actions(env), render=render, passes=passes)
        take(f"newton/{name}_step")
    for family, task, run_ids, kinds in (("physx", NATIVE, (0, 1), ("VB-POSE", "B-HOBJ")),
                                         ("newton", TWIN, (0,), ("V-VIEW", "B-HOBJ"))):
        for kind in kinds:
            env, _ = harness.build(monkeypatch, module, journal, task, family=family, run_ids=run_ids, perturbation=kind)
            env.reset()
            take(f"{family}/reset {kind}")
    return runs


def test_the_values_written_are_the_pinned_ones(monkeypatch):
    pinned = json.loads(VALUES.read_text())
    runs = written_values(monkeypatch)
    assert list(runs) == list(pinned)
    for name, writes in runs.items():
        want = " ".join(pinned[name]["values"]).split()
        got = [digest for _, digest in writes]
        if got != want:
            k = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            write = writes[k][0] if k < len(writes) else "(none)"
            pytest.fail(f"{name}: written value {k} of {len(got)} (pinned {len(want)}), {write}, differs")
    assert sum(len(writes) for writes in runs.values()) > 0


def write():
    "Rewrite ``tests/shared_env_values.json`` from today's code."
    with pytest.MonkeyPatch.context() as monkeypatch:
        runs = written_values(monkeypatch)
    pins = {name: dict(writes=len(writes), values=[" ".join(d for _, d in writes[k:k + DIGESTS_PER_LINE])
                                                   for k in range(0, len(writes), DIGESTS_PER_LINE)])
            for name, writes in runs.items()}
    VALUES.write_text(json.dumps(pins, indent=1) + "\n")
    print(f"wrote {VALUES}: {sum(len(w) for w in runs.values())} writes over {len(runs)} runs")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.test_shared_env_order --write")
    write()
