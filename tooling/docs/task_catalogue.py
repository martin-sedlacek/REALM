"""Write wiki/Tasks.md, the task catalogue, from the task YAMLs, the stage ladders and the compiled
shared matrix (refusals; run ``python -m realm validate --matrix --out tmp/verification/matrix.json`` first).

    uv run python tooling/docs/task_catalogue.py [--matrix tmp/verification/matrix.json] [--out wiki/Tasks.md]

Every number on the page is derived here; edit this script, not the page."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from realm.config.shared import DRAWER_TASK_TYPES, DROID_SUITE, UNSUPPORTED_BY_PERTURBATION  # noqa: E402
from realm.environments.availability import accepted_task_types  # noqa: E402
from realm.environments.scoring import droid_ladders  # noqa: E402
from realm.environments.task_specs import SHARED_SUITES  # noqa: E402
from realm.eval import SUPPORTED_TASKS  # noqa: E402

DROID_TASKS = ROOT / "realm/config/tasks" / DROID_SUITE
SHARED_TASKS = ROOT / "realm/config/tasks"
SHARED_LADDERS = yaml.safe_load((ROOT / "realm/config/tasks/task_progressions.yaml").read_text())
DROID_LADDERS = droid_ladders(SHARED_LADDERS)
PARKED_DROID = tuple(t for t in DRAWER_TASK_TYPES if t not in accepted_task_types("DROID"))   # DROID's robot data
#: What a policy without the skill can earn on the drawers (R1.6; tooling/physics/credit_table.DRAWER_PROBE_ALLOWED).
DRAWER_CREDIT_NOTES = {
    "open_drawer": "touching the cabinet earns REACH and TOUCH_AND_MOVE_JOINT (the stage needs no joint motion: the "
                   "1.x rule); a push across the front earns nothing beyond. A sweep across the front earns nothing "
                   "beyond on PhysX (the hand is stopped at the carcass, so this is path-dependent) and "
                   "OPEN_JOINT_SMALL in 16/16 on Newton (R1.6, measured; a stated property like close_drawer's sweep: "
                   "the fingers hook behind the handle posts and drag the drawer 40-45 mm; "
                   "[Known issues](Known-Issues.md)). Stated limitations (R1.4, "
                   "PhysX at 200 N s/m): the end of the pull brings j4 to the EE controller's 0.3 rad joint-limit "
                   "keep-out, and a slow pull (0.02-0.028 m/s) reaches FULL only at steps 417-483 of 500.",
    "close_drawer": "a hand brushing the open drawer can push it in by tens of mm and earn up to CLOSE_JOINT_SMALL "
                    "(openness < 0.875); never a later stage or success.",
}
DROID_ORDER = SUPPORTED_TASKS   # --task_id order; a task without a built twin (the parked drawers) gets a stub card
SUITES = {
    "DROID10": "The ten DROID tasks on the humanoid table (REALM 1.x geometry, SimReady / Palatial stand-ins for the 1.x props), so the same skills can be compared across embodiments.",
    "G1": "The original REALM G1 tasks: put tasks with several distractors on a cluttered table.",
    "G1_ST": "Single-target G1 tasks: put, pick, stack, pour and switch tasks with colour-coded targets.",
    "G1_B": "Articulated and reorientation tasks: lids, doors, ovens, racks, pegs and pyramids.",
    "GRASP_BENCH": "Isolated grasps of calibrated primitives and small props, one object and no distractors; a gripper benchmark rather than a manipulation task.",
    "BIMANUAL": "Tasks that need both hands: a two-hand carry, a mid-air handover and capping a pen.",
    "UNIFOLM": "Multi-object sorting and stacking tasks from the UnifoLM evaluation set.",
    "G1D_DATA": "Tasks reconstructed from G1-D teleoperation recordings: conveyor sorting and cube/cylinder sorting.",
    "SPECIALIST": "The Specialist makers' two tasks (specialist-ai/specialist_sim): a cube onto a tape mark and LEGO sorting into colour bins, scored with REALM's protocol.",
}
#: Shared suites in page order.
SUITE_ORDER = ("DROID10", "G1", "G1_ST", "G1_B", "BIMANUAL", "UNIFOLM", "G1D_DATA", "SPECIALIST", "GRASP_BENCH")
#: Task types whose ladders the stage table leaves out.
UNLISTED_TASK_TYPES = ("pour", "turn_faucet", "arrange", "put_and_close")
LADDER_DOC = {
    "REACH": "a finger comes within reach of the main object", "GRASP": "both fingers touch it and the gripper has closed on it",
    "GRASP_BOTH": "both hands hold it", "LIFT_SLIGHT": "lifted a few centimetres", "LIFT_LARGE": "lifted clear of the table",
    "LIFT_POUR": "lifted to pouring height", "MOVE_CLOSE": "carried next to the target", "MOVE_CLOSE_XY": "over the target",
    "PLACE_INTO": "released on or inside the target (held for the task's hold steps)", "PLACE_ONTO": "released on top of the target",
    "PLACE_ALL": "every listed object placed", "POURED_PROXY": "at least one foam ball lands in the target",
    "ROTATED": "rotated past the threshold", "TOUCH": "touched", "TOGGLED_ON": "the switch or lamp is on",
    "ON_TARGET": "pushed into the goal area", "HUNG": "hangs on the peg", "UPRIGHT": "stands upright", "PYRAMID": "rests on both lower cups",
    "CAPPED": "the cap sits on the pen", "TOUCH_AND_MOVE_JOINT": "touched (1.x rule: touch alone earns it; the joint need not move)",
    "OPEN_JOINT_SMALL": "opened a little", "OPEN_JOINT_LARGE": "opened most of the way", "OPEN_JOINT_FULL": "fully open",
    "CLOSE_JOINT_SMALL": "closed a little", "CLOSE_JOINT_LARGE": "closed most of the way", "CLOSE_JOINT_FULL": "fully closed",
}


def load(path):
    return yaml.safe_load(path.read_text())


def objects(spec, role):
    return [o["name"] for o in spec.get("objects", []) if o.get("role") == role]


def refusals(matrix_path):
    """task -> {setting: number of shared profiles refusing it}; a count equal to all profiles is a task-level refusal."""
    if matrix_path is None or not Path(matrix_path).exists():
        return {}, 0
    data = json.loads(Path(matrix_path).read_text())
    cells = data.get("refused_cells", [])
    profiles = {c["robot"] for c in cells}
    out = collections.defaultdict(collections.Counter)
    for c in cells:
        out[c["task"]][c["perturbation"]] += 1
    return out, len(profiles)


def success(ladder):
    "The success condition of a ladder: its last stage, in words."
    return LADDER_DOC.get(ladder[-1], ladder[-1].lower().replace("_", " "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="tmp/verification/matrix.json")
    ap.add_argument("--out", default="wiki/Tasks.md")
    a = ap.parse_args()
    refused, n_profiles = refusals(a.matrix)
    shared = [load(p) for p in sorted(q for suite in SHARED_SUITES for q in (SHARED_TASKS / suite).glob("*.yaml"))]
    by_suite = collections.defaultdict(list)
    for s in shared:
        by_suite[s["suite"]].append(s)
    L = []
    w = L.append
    w("# Task catalogue")
    w("")
    w("This page lists every task: the DROID tasks (the REALM10 twins, on the Franka) and the shared task")
    w("specifications (G1D, YAM and the parked G1 profiles), with each task's skill, success condition, objects and")
    w("refused settings. A task runs under any of the [17 settings](Tasks-and-Perturbations.md#settings) it does not")
    w("refuse. Generated by `tooling/docs/task_catalogue.py` from the task YAMLs, the stage ladders and the compiled")
    w("matrix (`python -m realm validate --matrix`); edit the script, not this page.")
    w("")
    w("```sh")
    w("python -u examples/02_evaluate.py --task_id 4 --perturbation_id 0 ...                     # DROID task by ID")
    w(f"python -u examples/02_evaluate.py --task_cfg_path {DROID_SUITE}/pick_spoon/default.yaml ...  # or by path")
    w("python -u examples/02_evaluate.py --robot G1D --task G1_ST/pour_into_goblet ...         # shared task")
    w("```")
    w("")
    w("A task succeeds (`binary_SR` = 1) when the last stage of its ladder holds; `task_progression` is the fraction")
    w("of stages reached ([How an episode runs](Simulation-101.md#score)).")
    w("")
    w("## Stage ladders")
    w("")
    w("| Task type | Ladder |")
    w("|---|---|")
    seen = set()
    for ladders in (DROID_LADDERS, SHARED_LADDERS):
        for t, stages in ladders.items():
            if t in seen or t in UNLISTED_TASK_TYPES:
                continue
            seen.add(t)
            w(f"| `{t}` | {' → '.join(stages)} |")
    w("")
    w("| Stage | Reached when |")
    w("|---|---|")
    for k, v in LADDER_DOC.items():
        w(f"| `{k}` | {v} |")
    w("")
    w("Both engines score with one ladder (`realm/environments/ladder.py`; [predicates](Tasks-and-Perturbations.md#one-set-of-predicates-for-both-engines)); thresholds live in `realm/config/shared.py`")
    w("and `ladder.py`. Shared-engine hold durations scale with the profile's control rate; DROID holds every stage once.")
    w("")
    w("## DROID tasks")
    w("")
    w(f"The REALM10 twins (`realm/config/tasks/{DROID_SUITE}/<task>/default.yaml`), each on its own rebuilt 1.x stage")
    w("([REALM10 twins](REALM10-Twins.md)); robot `DROID`, 15 Hz control. IDs are the `--task_id` values. Tasks 8 and")
    w("9 (the drawers) run on DROID only; other robots refuse them. Refusals come from")
    w("`UNSUPPORTED_BY_PERTURBATION` (keyed by task type).")
    w("")
    w("| ID | Task | Skill | Success when | Refused settings |")
    w("|---:|---|---|---|---|")
    for i, name in enumerate(DROID_ORDER):
        path = DROID_TASKS / name / "default.yaml"
        if not path.exists():
            w(f"| {i} | `{name}` | - | not built | - |")
            continue
        spec = load(path)
        gated = sorted(st for st, types in UNSUPPORTED_BY_PERTURBATION.items() if spec["task_type"] in types)
        parked = " (parked)" if name in PARKED_DROID else ""
        w(f"| {i} | [`{name}`](#{i}-{name}){parked} | `{spec['task_type']}` | "
          f"{success(DROID_LADDERS[spec['task_type']])} | {', '.join('`' + g + '`' for g in gated) or 'none'} |")
    w("")
    for i, name in enumerate(DROID_ORDER):
        if not (DROID_TASKS / name / "default.yaml").exists():
            w(f"### {i}. `{name}`")
            w("")
            w(f"- **Parked:** the twin is not built yet (`realm/config/twins/realm10_twins.yaml`); `--task_id {i}` fails at config lookup.")
            w("")
            continue
        spec = load(DROID_TASKS / name / "default.yaml")
        gated = sorted(st for st, types in UNSUPPORTED_BY_PERTURBATION.items() if spec["task_type"] in types)
        main, target = objects(spec, "main"), objects(spec, "target")
        dis, imm = objects(spec, "distractor"), objects(spec, "immutable")
        w(f"### {i}. `{name}`")
        w("")
        w(f"- **Prompt:** \"{spec['instruction']}\"")
        w(f"- **Ladder:** `{spec['task_type']}`: {' → '.join(DROID_LADDERS[spec['task_type']])}")
        line = f"- **Objects:** {', '.join(main)}" + (f" → {', '.join(target)}" if target else "")
        if dis:
            line += f"; distractors: {', '.join(dis)}"
        if imm:
            line += f"; immutable: {', '.join(imm)}"
        w(line)
        w(f"- **Refused settings:** {', '.join('`' + s + '`' for s in gated) if gated else 'none'}")
        if spec["task_type"] in DRAWER_CREDIT_NOTES:
            w(f"- **No-skill credit:** {DRAWER_CREDIT_NOTES[spec['task_type']]}")
        w(f"- **Config:** `realm/config/tasks/{DROID_SUITE}/{name}/default.yaml`")
        w("")
    w("## Shared tasks")
    w("")
    w(f"{len(shared)} specifications in {len(by_suite)} suites under `realm/config/tasks/<SUITE>/<task>.yaml`,")
    w("runnable on every shared profile unless a refusal is listed (the three BIMANUAL tasks also refuse the")
    w("single-arm YAM profiles). Objects come from the object list")
    w("`realm/config/objects/objects.yaml` (one row per source mesh: SimReady, Palatial, ForgeCAD or REALM's own,")
    w("measured extents). Pour tasks use rigid foam balls, so they run on Newton and PhysX alike.")
    w("")
    for suite in SUITE_ORDER:
        specs = by_suite.get(suite, [])
        if not specs:
            continue
        w(f"### {suite}")
        w("")
        w(SUITES.get(suite, ""))
        w("")
        w("| Task | Prompt | Type | Success when | Objects | Refused settings |")
        w("|---|---|---|---|---|---|")
        for s in sorted(specs, key=lambda s: s["name"]):
            key = f"{suite}/{s['name']}"
            main, target, dis = objects(s, "main"), objects(s, "target"), objects(s, "distractor")
            obj = ", ".join(main) + (" → " + ", ".join(target) if target else "") + (f" (+{len(dis)})" if dis else "")
            ref = sorted(st for st, n in refused.get(key, {}).items() if n_profiles and n == n_profiles and st != "Default")
            w(f"| `{key}` | {s['prompt']} | `{s['task_type']}` | {success(SHARED_LADDERS[s['task_type']])} | {obj} | "
              f"{', '.join('`' + r + '`' for r in ref) or 'none'} |")
        w("")
    w("Refusal reasons are printed by the planner (for example `VSB-NOBJ: no replacement model in the")
    w("category`, `SB-NOUN: the task requires a specific mechanism or multi-object affordance`, `V-SC: no")
    w("replaceable distractors`). `(+n)` is the number of authored distractors. The ladder for each type is")
    w("in the table above; `put` tasks additionally carry `place_check` (`on`, `inside`, `seated_strict`).")
    w("")
    w("## Legacy and archived definitions")
    w("")
    w("`realm/config/tasks/_legacy_1x/` holds the paper's DROID100 set and the 1.x schema. They are archived,")
    w("not executable 2.5 tasks; see [Benchmark parity](Benchmark-Parity.md). To add a task, follow")
    w("[Adding tasks and robots](Adding-a-Task.md).")
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"wrote {a.out}: {len(shared)} shared specs, {len(DROID_ORDER)} DROID tasks, "
          f"matrix profiles {n_profiles}")


if __name__ == "__main__":
    main()
