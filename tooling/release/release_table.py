"""R8 release table (host): one row per (preset, task, setting) from the release run's outputs.

    uv run python -m tooling.release.release_table --matrix wiki/r15/matrix.json \\
        --twin physx=tmp/r8/tm_physx --twin newton=tmp/r8/tm_newton \\
        --hold <laneA>/r8/ho --hold800 <laneA>/r8/ho800 --ref <laneA>/r8/ref \\
        --np <laneA>/r8/np [--r23 <R2.3 hold root>] [--r42 r42_verdicts.json] --commit F --md table.md --json table.json

Inputs (all host files; nothing here starts a simulator):

- ``--matrix``: ``tooling.release.droid_matrix`` output, the ready / refused decision per (task, setting), the same
  for both presets.
- ``--twin PRESET=DIR``: a ``tooling.physics.twin_matrix`` output; its ``summary.json`` (written by
  ``twin_matrix report``) gives each cell's verdict and ``wall_s``.
- ``--hold`` / ``--hold800``: ``rest_credit_probe`` cells in ``rest_credit_summary``'s layout,
  ``<root>/<preset>/hold/<setting>/s<seed>/<task>/``; ``--hold800`` holds the benchmark-length Default cells (A-R54).
- ``--np``: the no-skill probe cells (R5.1's probe half, A-R71) in the same layout, ``<root>/<preset>/<probe>/...``
  with probe ``noise`` / ``sweep`` / ``push``: per cell the forbidden credits against ``tooling.physics.credit_table``.
  Scope :data:`NP_TWINS` x :data:`REF_KINDS` on PhysX, :data:`NP_NEWTON_KINDS` on Newton; the other kinds inherit
  Default through R4.2 as the reference does; a cell outside the scope reads ``-``.
- ``--ref``: ``reference_rollouts`` records (``reference__*.json``) anywhere under the root.
- ``--r23``: the R2.3 hold root (same layout): each hold cell is compared with its own R2.3 row (A-R54 Q5).
- ``--r42``: JSON ``{setting: verdict}`` of R4.2 ("only what it says"); a setting outside :data:`REF_KINDS` inherits
  Default's reference result only when its verdict is ``pass`` (A-R54 Q4).

Every family's cell gets one status:

- ``pass``: the outputs exist and the gate holds;
- ``flag``: the outputs exist, no stop condition, but the cell needs a cause row (off support over 2 %, worse than
  R2.3 by more than :data:`R23_WORSE_OBJECTS` objects, an object moving more than ``MOVED_M`` after step 150, a
  perturbed reference under half its Default rate);
- ``fail``: the gate does not hold (a fault, a non-finite pose, an ejection, off support over 10 %, a run that did not
  finish OK, a twin verdict other than pass, a reference fault or a Default reference under its bar);
- ``refused``: a declared refusal in the matrix (never a pass);
- ``not_applicable``: the setting's draw reproduces Default (matrix ``not_applicable``, or a ready cell whose
  ``twin_matrix`` field declares it: the benchmark seed's draw is Default's, e.g. drawer SB-NOUN drawing the task's own
  drawer). Every family, never run, never a pass (A-R69.2);
- ``known issue``: a Default reference read against its accepted rate below the 14/16 bar (``--ref-min``), marked
  with the Known-Issues link; under that rate it fails (a row and a Q-R). Never a pass;
- ``inherited (R4.2)``: a reference cell of a visual or instruction-only setting, Default's value;
- ``missing``: no output, a partial output, or an inheritance whose R4.2 verdict is not ``pass``. Missing is never
  shown blank and never counted as a pass.

The stop conditions of the R8 Q-R (A-R54 Q5) are evaluated on the PhysX hold cells and printed with the counts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: Settings whose reference rollout is run (they change physics or the task); every other ready setting inherits
#: Default's reference result through R4.2 (R8 Q-R 3c, A-R54 Q4).
REF_KINDS = ("Default", "V-SC", "B-HOBJ", "SB-NOUN", "SB-VRB", "VB-POSE", "VB-MOBJ", "VSB-NOBJ")
PRESETS = ("physx", "newton")
GATE = "physx"
SEED = 1234
#: Off-support rate bars per hold cell (the maintainer's "7/400 fine, 200/400 bad", A-R54 Q5).
FLAG_RATE, STOP_RATE = 0.02, 0.10
#: Cells above FLAG_RATE that stop the tier.
STOP_FLAGGED_CELLS = 3
#: A hold cell worse than its R2.3 row by more than this many off-support objects gets a cause row.
R23_WORSE_OBJECTS = 2
#: The benchmark-length hold: the step after which late motion is measured (index of the step-150 record).
LATE_FROM_STEP = 150
#: Default reference bar on the gate preset (R1.4 / A-R40.6: >= 14 of 16).
REF_DEFAULT_MIN = 14 / 16
#: The no-skill probe family (A-R71): the probes, the twins (the drawers' probe half is R1.6) and Newton's kinds.
NP_PROBES = ("noise", "sweep", "push")
NP_TWINS_EXCLUDED = ("open_drawer", "close_drawer")
NP_NEWTON_KINDS = ("Default", "SB-VRB")
FAMILIES = ("twin", "hold", "hold800", "reference", "np")
#: Where a task's reference accepted below the bar is stated (A-R72.3).
KNOWN_ISSUES_LINK = "wiki/Known-Issues.md#limitations"
#: A push row whose main object moved under 2 cm is invalid (rest_credit_summary.PUSH_MIN_M); a cell with more than
#: this fraction of its push rows invalid is listed (A-R72.2).
PUSH_INVALID_LIST = 0.25
STATUSES = ("pass", "flag", "fail", "refused", "not_applicable", "known issue", "inherited (R4.2)", "missing")


def matrix_cells(matrix: dict) -> dict:
    "{(task, setting): (status, reason)} from droid_matrix output."
    return {(c["task"], c["setting"]): (c["status"], c.get("reason", "")) for c in matrix["cells"]}


def twin_declared(matrix: dict) -> dict:
    "{(task, setting): reason} of the ready cells whose twin-matrix cell is declared ``not_applicable``."
    return {(c["task"], c["setting"]): c["twin_matrix"] for c in matrix["cells"]
            if c["status"] == "ready" and str(c.get("twin_matrix", "")).startswith("not_applicable")}


# ----- twin cells ---------------------------------------------------------------------------------------------------

def twin_rows(twin_dir) -> dict | None:
    "{(task, setting): row} from ``summary.json``, or None when the matrix has no report."
    path = Path(twin_dir) / "summary.json"
    if not path.is_file():
        return None
    out = {}
    for row in json.loads(path.read_text()).get("cells", []):
        if row.get("seed") == SEED:
            out[(row["task"], row["kind"])] = row
    return out


def twin_status(row, refused: bool, declared: str | None = None) -> dict:
    """``refused``: the matrix refuses the cell (``"not_applicable"`` when the matrix says so); ``declared``: the
    matrix's reason when the twin matrix declares this ready cell ``not_applicable``."""
    if row is None:
        return dict(status="missing", reason="no twin_matrix row")
    status = row.get("status")
    if refused:
        if status in ("refused", "not_applicable"):
            return dict(status="not_applicable" if refused == "not_applicable" else "refused",
                        reason=row.get("reason", ""))
        return dict(status="fail", reason=f"declared {refused or 'refusal'} in the matrix, twin status {status}")
    if declared is not None:
        if status == "not_applicable":
            return dict(status="not_applicable", reason=row.get("reason", ""))
        return dict(status="fail", reason=f"the matrix declares the twin cell not_applicable, twin {status}")
    if status in ("refused", "not_applicable"):
        return dict(status="fail", reason=f"ready in the matrix, twin {status}: {row.get('reason', '')}")
    if status == "pending":
        return dict(status="missing", reason="no completed evidence")
    wall = (row.get("result") or {}).get("wall_s")
    if status == "pass":
        return dict(status="pass", reason="", wall_s=wall)
    return dict(status="fail", reason=f"{status}: {row.get('reason', '')}"[:200], wall_s=wall)


# ----- hold cells ---------------------------------------------------------------------------------------------------

def _int_arg(cmd: str, flag: str):
    m = re.search(rf"--{flag}[ =](\d+)", cmd)
    return int(m.group(1)) if m else None


def hold_records(root, policies=("hold",)) -> dict:
    """{(preset, task, setting): record} of every hold cell under ``root`` (rest_credit_summary records + extras);
    with other ``policies`` the key is (preset, task, setting, policy)."""
    if root is None or not Path(root).is_dir():
        return {}
    from tooling.physics import rest_credit_summary as R

    out = {}
    for rec in R.summarise(Path(root)):
        if rec["policy"] not in policies or rec["seed"] != SEED:
            continue
        cell = Path(root) / rec["preset"] / rec["policy"] / rec["kind"] / f"s{rec['seed']}" / rec["task"]
        cmd = (cell / "cmd.txt").read_text() if (cell / "cmd.txt").is_file() else ""
        rec["expected"] = _int_arg(cmd, "repeats")
        rec["max_steps"] = _int_arg(cmd, "max_steps")
        rec["waves"] = sorted(str(p) for p in cell.glob("probe/wave_*.npz"))
        rec["perf"] = performance(cell, rec)
        key = (rec["preset"], rec["task"], rec["kind"])
        out[key if policies == ("hold",) else key + (rec["policy"],)] = rec
    return out


def np_records(root) -> dict:
    "{(preset, task, setting, probe): record} of the no-skill probe cells."
    return hold_records(root, NP_PROBES)


def np_status(recs: dict) -> dict:
    """One (preset, task, setting)'s probe cells ``{probe: record or None}``: ``fail`` on any forbidden credit (or a run
    that did not finish OK), ``missing`` when a probe has no complete output, ``flag`` when more than
    :data:`PUSH_INVALID_LIST` of the push rows are invalid (listed), else ``pass``. Invalid push rows (main moved under
    2 cm) are never counted: the cell states valid / invalid (A-R72.2)."""
    bad, missing, forbidden, listed = [], [], {}, []
    for probe in NP_PROBES:
        rec = recs.get(probe)
        if rec is None:
            missing.append(f"{probe}: no cell")
        elif not rec["ok"]:
            bad.append(f"{probe}: run did not finish OK")
        elif not rec["envs"] or (rec["expected"] and rec["envs"] < rec["expected"]):
            missing.append(f"{probe}: {rec['envs']} of {rec['expected']} rollouts")
        else:
            forbidden[probe] = len(rec["forbidden"])
            if probe == "push" and rec["push_invalid"] > PUSH_INVALID_LIST * rec["envs"]:
                listed.append(f"push: {rec['push_invalid']}/{rec['envs']} rows invalid (main moved < 2 cm)")
            if rec["forbidden"]:
                bad.append(f"{probe}: {len(rec['forbidden'])} forbidden credits "
                           f"({sorted({tuple(f['stages']) for f in rec['forbidden']})[:3]})")
    push = recs.get("push") or {}
    base = dict(forbidden=forbidden, push_invalid=push.get("push_invalid"), push_rows=push.get("envs"))
    if bad:
        return dict(base, status="fail", reason="; ".join(bad + listed))
    if missing:
        return dict(base, status="missing", reason="; ".join(missing))
    if listed:
        return dict(base, status="flag", reason="; ".join(listed))
    return dict(base, status="pass", reason="")


def np_in_scope(preset, task, setting) -> bool:
    if task in NP_TWINS_EXCLUDED or setting not in REF_KINDS:
        return False
    return preset == GATE or setting in NP_NEWTON_KINDS


def performance(cell: Path, rec: dict) -> dict | None:
    "Build s, run s and env-steps/s from the cell's ``performance.json`` (None when absent)."
    files = sorted(cell.glob("run/**/performance.json"))
    if not files:
        return None
    build = run = 0.0
    for f in files:
        d = json.loads(f.read_text())
        phases = d.get("phases", {})
        b = phases.get("build", {}).get("seconds", 0.0) + phases.get("reset", {}).get("seconds", 0.0)
        build += b
        run += max(d.get("elapsed_s", 0.0) - b, 0.0)
    steps = rec["envs"] * (rec.get("max_steps") or 0)
    return dict(build_s=round(build, 1), run_s=round(run, 1),
                env_steps_per_s=round(steps / run, 1) if run and steps else None)


def hold_status(rec, r23=None) -> dict:
    if rec is None:
        return dict(status="missing", reason="no hold cell")
    if not rec["ok"]:
        return dict(status="fail", reason="run did not finish OK (see eval.log)")
    if not rec["waves"] or not rec["objects"] or (rec["expected"] and rec["envs"] < rec["expected"]):
        return dict(status="missing", reason=f"partial output: {rec['envs']} of {rec['expected']} rollouts, "
                                             f"{len(rec['waves'])} wave records")
    faults = sum(rec["faults"].values())
    rate = rec["off_support"] / rec["objects"]
    base = dict(off_support=rec["off_support"], objects=rec["objects"], rate=rate, faults=faults,
                nonfinite=rec["nonfinite"], ejected=rec["ejected"], perf=rec.get("perf"))
    hard = []
    if faults:
        hard.append(f"faults {dict(rec['faults'])}")
    if rec["nonfinite"]:
        hard.append(f"{rec['nonfinite']} non-finite objects")
    if rec["ejected"]:
        hard.append(f"ejected {rec['ejected']} (envs {rec['ejected_envs']})")
    if rate > STOP_RATE:
        hard.append(f"off support {rate:.1%} > {STOP_RATE:.0%}")
    if hard:
        return dict(base, status="fail", reason="; ".join(hard))
    cause = []
    if rate > FLAG_RATE:
        cause.append(f"off support {rate:.1%} > {FLAG_RATE:.0%}")
    if r23 is not None and r23.get("ok") and rec["off_support"] - r23["off_support"] > R23_WORSE_OBJECTS:
        cause.append(f"worse than R2.3 by {rec['off_support'] - r23['off_support']} objects "
                     f"({rec['off_support']} vs {r23['off_support']})")
    return dict(base, status="flag" if cause else "pass", reason="; ".join(cause))


def late_motion_m(npz_paths, from_step=LATE_FROM_STEP) -> float | None:
    "Largest object displacement after ``from_step`` measured from the step-``from_step`` pose (one record per step)."
    import numpy as np

    worst = None
    for p in npz_paths:
        d = np.load(p, allow_pickle=True)
        pos = d["obj_pos"]
        if pos.shape[0] <= from_step:
            return None
        ref = pos[from_step - 1]
        disp = np.linalg.norm(pos[from_step - 1:] - ref, axis=2)
        finite = np.isfinite(disp).all(0)
        value = float(np.where(finite, disp, 0).max(initial=0.0))
        worst = value if worst is None else max(worst, value)
    return worst


def hold800_status(rec) -> dict:
    from tooling.physics.rest_credit_summary import MOVED_M

    if rec is None:
        return dict(status="missing", reason="no benchmark-length hold cell")
    if not rec["ok"]:
        return dict(status="fail", reason="run did not finish OK (see eval.log)")
    late = late_motion_m(rec["waves"]) if rec["waves"] else None
    if late is None or (rec["expected"] and rec["envs"] < rec["expected"]):
        return dict(status="missing", reason="partial output (no records past step 150)")
    faults = sum(rec["faults"].values())
    base = dict(late_motion_m=late, faults=faults, nonfinite=rec["nonfinite"])
    if faults or rec["nonfinite"]:
        return dict(base, status="fail", reason=f"faults {dict(rec['faults'])}, non-finite {rec['nonfinite']}")
    if late > MOVED_M:
        return dict(base, status="flag", reason=f"an object moved {1000 * late:.0f} mm after step {LATE_FROM_STEP}")
    return dict(base, status="pass", reason="")


# ----- reference cells ----------------------------------------------------------------------------------------------

def ref_cells(root) -> dict:
    "{(preset, task, setting): reference_summary.cell} for seed 1234."
    if root is None or not Path(root).is_dir():
        return {}
    from tooling.physics import reference_summary as RS

    groups = {}
    for r in RS.load(root):
        if r.get("seed") == SEED:
            groups.setdefault((r["preset"], r["task"], r.get("kind", "Default")), []).append(r)
    return {k: RS.cell(v) for k, v in groups.items()}


def ref_status(c, preset, default=None, minimum=REF_DEFAULT_MIN, is_default=False) -> dict:
    if c is None:
        return dict(status="missing", reason="no reference record")
    if not c["envs"]:
        return dict(status="missing" if not c["errors"] else "fail",
                    reason="; ".join(c["errors"]) or "no env results")
    rate = c["success"] / c["envs"]
    base = dict(success=c["success"], envs=c["envs"], faulted=c["faulted"], rate=rate)
    if c["faulted"]:
        return dict(base, status="fail", reason=f"{c['faulted']} faulted envs")
    if is_default and preset == GATE and rate < minimum:
        accepted = "its accepted rate" if minimum < REF_DEFAULT_MIN else "the 14/16 bar"
        return dict(base, status="fail", reason=f"Default {c['success']}/{c['envs']} under {accepted} "
                                                f"({minimum * c['envs']:.3g}/{c['envs']}): row and Q-R")
    if is_default and preset == GATE and minimum < REF_DEFAULT_MIN:
        # accepted below the bar (A-R72.3): read against its accepted rate, never shown as a plain pass
        return dict(base, status="known issue", reason=f"below the 14/16 bar; Known-Issues ({KNOWN_ISSUES_LINK}), "
                                                       f"accepted {minimum * c['envs']:.3g}/{c['envs']}")
    if not is_default and default and default.get("envs") and rate < 0.5 * default["success"] / default["envs"]:
        return dict(base, status="flag", reason="under half the task's Default rate")
    return dict(base, status="pass", reason="")


# ----- the table ----------------------------------------------------------------------------------------------------

def build(matrix: dict, twins: dict, holds: dict, holds800: dict, refs: dict, r23: dict, r42: dict,
          ref_min: dict | None = None, commit: str = "", nps: dict | None = None) -> dict:
    """The release table: ``rows`` (one per preset x task x setting), per-family status counts, the stop conditions
    and ``complete`` (no missing cell in any family)."""
    cells = matrix_cells(matrix)
    declared = twin_declared(matrix)
    ref_min = ref_min or {}
    nps = nps or {}
    rows = []
    for preset in PRESETS:
        twin = twins.get(preset)
        for task in matrix["tasks"]:
            ref_default = refs.get((preset, task, "Default"))
            for setting in matrix["settings"]:
                mstatus, mreason = cells[(task, setting)]
                twin_na = (task, setting) in declared
                refused = mstatus != "ready" or twin_na
                row = dict(preset=preset, task=task, setting=setting, commit=commit, matrix=mstatus,
                           matrix_reason=mreason)
                if refused:
                    # a declared refusal, or a setting whose draw is Default's in every env: never run, never a pass
                    state = "not_applicable" if mstatus == "not_applicable" or twin_na else "refused"
                    mreason = mreason or declared.get((task, setting), "")
                    for fam in ("twin", "hold", "reference"):
                        row[fam] = dict(status=state, reason=mreason)
                    if twin is not None:
                        row["twin"] = twin_status(twin.get((task, setting)), state)
                    row["hold800"] = dict(status="-") if setting != "Default" else dict(status=state, reason=mreason)
                    row["np"] = dict(status=state, reason=mreason) if np_in_scope(preset, task, setting) \
                        else dict(status="-")
                    rows.append(row)
                    continue
                if twin is None:
                    row["twin"] = (dict(status="not_applicable", reason=declared[(task, setting)])
                                   if (task, setting) in declared else dict(status="missing", reason="no twin_matrix report"))
                else:
                    row["twin"] = twin_status(twin.get((task, setting)), False, declared.get((task, setting)))
                row["hold"] = hold_status(holds.get((preset, task, setting)), r23.get((preset, task, setting)))
                row["hold800"] = hold800_status(holds800.get((preset, task, setting))) if setting == "Default" \
                    else dict(status="-")
                if setting in REF_KINDS:
                    row["reference"] = ref_status(refs.get((preset, task, setting)), preset, ref_default,
                                                  ref_min.get(task, REF_DEFAULT_MIN), setting == "Default")
                elif r42.get(setting) == "pass":
                    base = ref_status(ref_default, preset, None, ref_min.get(task, REF_DEFAULT_MIN), True)
                    if base["status"] == "missing":
                        row["reference"] = dict(status="missing", reason="inherits Default, and Default is missing")
                    else:
                        row["reference"] = dict(base, status="inherited (R4.2)",
                                                reason=f"= Default ({base['status']}); R4.2 pass for {setting}")
                else:
                    row["reference"] = dict(status="missing",
                                            reason=f"not run, and R4.2 is {r42.get(setting, 'not read')} for {setting}")
                if np_in_scope(preset, task, setting):
                    row["np"] = np_status({p: nps.get((preset, task, setting, p)) for p in NP_PROBES})
                elif task in NP_TWINS_EXCLUDED or (preset != GATE and setting in REF_KINDS):
                    row["np"] = dict(status="-")
                elif r42.get(setting) == "pass":
                    row["np"] = dict(status="inherited (R4.2)", reason=f"= Default (no-skill probes read neither images "
                                                                       f"nor the instruction); R4.2 pass for {setting}")
                elif preset != GATE:
                    row["np"] = dict(status="-")
                else:
                    row["np"] = dict(status="missing", reason=f"not run, and R4.2 is {r42.get(setting, 'not read')} "
                                                              f"for {setting}")
                rows.append(row)
    counts = {fam: {s: sum(r[fam]["status"] == s for r in rows) for s in STATUSES}
              for fam in FAMILIES}
    gate_holds = [r["hold"] for r in rows if r["preset"] == GATE and r["hold"]["status"] in ("pass", "flag", "fail")]
    stops = []
    over_stop = [h for h in gate_holds if h.get("rate", 0) > STOP_RATE]
    over_flag = [h for h in gate_holds if h.get("rate", 0) > FLAG_RATE]
    if over_stop:
        stops.append(f"{len(over_stop)} PhysX hold cells over {STOP_RATE:.0%} off support")
    if len(over_flag) >= STOP_FLAGGED_CELLS:
        stops.append(f"{len(over_flag)} PhysX hold cells over {FLAG_RATE:.0%} off support")
    if any(h.get("faults") or h.get("nonfinite") for h in gate_holds):
        stops.append("a PhysX hold cell with a fault or a non-finite pose")
    np_fail = [r for r in rows if r["preset"] == GATE and r["np"]["status"] == "fail"]
    if np_fail:
        # a forbidden credit on PhysX is a row and a Q-R; 3+ with one signature stop the NP family, not the run (A-R71)
        sig = {}
        for r in np_fail:
            for part in r["np"]["reason"].split("; "):
                sig.setdefault(part.split(" (")[-1] if "forbidden" in part else part.split(": ", 1)[-1], []).append(r)
        if any(len(v) >= 3 for v in sig.values()):
            stops.append("NP family: 3 or more PhysX cells with one forbidden-credit signature (stops NP, not the run)")
    if any(r["hold"]["status"] == "fail" and "did not finish" in r["hold"]["reason"]
           for r in rows if r["preset"] == GATE):
        stops.append("a PhysX hold run that did not finish OK (crash class until read)")
    complete = not any(r[fam]["status"] == "missing" for r in rows for fam in FAMILIES)
    return dict(commit=commit, rows=rows, counts=counts, stops=stops, complete=complete)


def _cell_text(fam, c) -> str:
    s = c["status"]
    if s == "-":
        return "-"
    if fam == "hold" and "objects" in c:
        detail = f"{c['off_support']}/{c['objects']} off, {c['faults']} faults, {c['ejected']} ej"
    elif fam == "hold800" and "late_motion_m" in c:
        detail = f"late {1000 * c['late_motion_m']:.1f} mm"
    elif fam == "np" and c.get("forbidden"):
        detail = "forbidden " + "/".join(str(c["forbidden"].get(p, "?")) for p in NP_PROBES)
        if c.get("push_rows"):
            detail += f", push valid {c['push_rows'] - (c['push_invalid'] or 0)}/{c['push_rows']}"
    elif fam == "reference" and "envs" in c:
        detail = f"{c['success']}/{c['envs']}"
    else:
        detail = ""
    out = s.upper() if s in ("missing", "fail") else s
    return " ".join(x for x in (out, detail) if x)


def markdown(table: dict) -> str:
    head = ["preset", "task", "setting", "matrix", "twin", "hold", "hold 800", "reference", "no-skill probes",
            "build s", "run s",
            "env-steps/s", "cause / reason"]
    lines = [f"# R8 release table (commit {table['commit'] or '?'})", "",
             f"complete: {'yes' if table['complete'] else 'NO (missing cells below)'}; "
             f"stop conditions: {'; '.join(table['stops']) or 'none'}", ""]
    for fam, c in table["counts"].items():
        lines.append(f"- {fam}: " + ", ".join(f"{k} {v}" for k, v in c.items() if v))
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in table["rows"]:
        perf = r["hold"].get("perf") or {}
        reasons = [f"{fam}: {r[fam]['reason']}" for fam in FAMILIES
                   if r[fam].get("reason") and r[fam]["status"] not in ("pass", "-")]
        lines.append("| " + " | ".join(str(x) for x in (
            r["preset"], r["task"], r["setting"], r["matrix"],
            _cell_text("twin", r["twin"]), _cell_text("hold", r["hold"]), _cell_text("hold800", r["hold800"]),
            _cell_text("reference", r["reference"]), _cell_text("np", r["np"]), perf.get("build_s", "-"), perf.get("run_s", "-"),
            perf.get("env_steps_per_s", "-"), "; ".join(reasons).replace("|", "/") or "-")) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--twin", action="append", default=[], metavar="PRESET=DIR")
    p.add_argument("--hold", type=Path)
    p.add_argument("--hold800", type=Path)
    p.add_argument("--ref", type=Path)
    p.add_argument("--np", type=Path, help="no-skill probe root (noise / sweep / push cells, A-R71)")
    p.add_argument("--r23", type=Path)
    p.add_argument("--r42", type=Path, help="JSON {setting: verdict} of R4.2")
    p.add_argument("--ref-min", action="append", default=[], metavar="TASK=FRACTION",
                   help="a task's accepted Default reference rate (R5.3), instead of 14/16")
    p.add_argument("--commit", default="")
    p.add_argument("--md", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args(argv)
    twins = {}
    for item in a.twin:
        preset, _, d = item.partition("=")
        if preset not in PRESETS:
            p.error(f"--twin {item}: preset must be one of {PRESETS}")
        twins[preset] = twin_rows(d)
    table = build(json.loads(a.matrix.read_text()), twins, hold_records(a.hold), hold_records(a.hold800),
                  ref_cells(a.ref), hold_records(a.r23), json.loads(a.r42.read_text()) if a.r42 else {},
                  {t: float(v) for t, _, v in (x.partition("=") for x in a.ref_min)}, a.commit, np_records(a.np))
    text = markdown(table)
    if a.md:
        a.md.write_text(text)
    if a.json:
        a.json.write_text(json.dumps(table, indent=1, default=str) + "\n")
    print(text if not a.md else f"{a.md}: {len(table['rows'])} rows, complete {table['complete']}, "
                                f"stops {table['stops'] or 'none'}")
    return 0 if table["complete"] and not table["stops"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
