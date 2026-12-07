"""Write the generated tables of the reference pages from the code that defines them.

    uv run python tooling/docs/reference_tables.py           # rewrite the tables in place
    uv run python tooling/docs/reference_tables.py --check   # exit 1 when a page is stale

A page holds hand-written prose and generated blocks between ``<!-- BEGIN GENERATED: name -->`` and
``<!-- END GENERATED: name -->``; only the blocks are rewritten. Sources:

* ``wiki/CLI-Reference.md``: the parser of ``examples/02_evaluate.py`` / ``04_vector_evaluate.py``
  (``realm.evaluation_cli.build_evaluation_parser``, Isaac Lab launcher flags as the host copy) and
  ``realm.config.perf.PERF_FLAGS``.
* ``wiki/Environment-Variables.md``: the knob dataclasses of ``realm/config/engine.py`` and
  ``realm/config/knobs.py`` (variable, default, the field's ``#:`` comment).
* ``wiki/Result-Columns.md``: ``realm.metrics.RESULT_COLUMNS`` with the descriptions below.

``tests/test_doc_reference.py`` fails when a page differs from what this script writes, when a CLI flag
has no description, or when a report column has none.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

#: Descriptions of CLI flags whose argparse definition has no help text.
FLAG_HELP = {
    "--max_steps": "control steps per episode before it ends unsuccessfully",
    "--horizon": "actions consumed from each action chunk before the policy is queried again",
    "--task_id": "DROID task index into `realm.eval.SUPPORTED_TASKS` (0-9)",
    "--perturbation_id": "setting index into `realm.eval.SUPPORTED_PERTURBATIONS` (0-16)",
    "--model_type": "policy adapter: `debug`, `openpi`, `dreamzero` (DROID); see Evaluating policies for the shared robots",
    "--model_name": "label of the output directory; does not select the server's checkpoint",
    "--port": "policy server port (unused by `debug`, but required)",
    "--experiment_name": "output directory under `--log_dir`",
    "--run_id": "output subdirectory under the model name; required to resume",
    "--device": "simulation device: `cpu`, `cuda` or `cuda:N`",
    "--visualizer": "visualizer backends as CSV, or `none` (headless)",
    "--livestream": "Isaac Sim livestream mode",
    "--experience": "Kit experience file",
    "--kit_args": "extra Kit command-line arguments",
    "--deterministic": "run-to-run deterministic physics (`PhysicsCfg.deterministic`); slower",
    "--verbose": "verbose launcher output",
    "--info": "informational launcher output",
}

#: One line per report column (realm.metrics.RESULT_COLUMNS), in column order.
COLUMN_HELP = {
    "run_id": "rollout identifier within the cell",
    "task": "task name",
    "perturbation": "setting name (`Default`, `V-AUG`, ...)",
    "instruction": "the instruction the policy received, after semantic settings",
    "model": "`--model_type`",
    "robot": "robot profile",
    "real2sim": "always `Simulated`",
    "env": "always `REALM`",
    "binary_SR": "1.0 when every stage of the ladder held, else 0.0",
    "task_progression": "fraction of the ladder's stages reached",
    "task_progression_timestamps": "control step at which each stage was first reached",
    "stage": "first stage not reached, `SUCCESS`, or a simulator-fault verdict",
    "steps": "control steps recorded",
    "placed_fraction": "fraction of objects placed (multi-object shared tasks; blank on DROID)",
    "joint_vel_var": "joint velocity variance (forward differences; duration-dependent)",
    "joint_acc_var": "joint acceleration variance (forward differences; duration-dependent)",
    "joint_jerk": "mean joint jerk-vector norm (forward differences)",
    "joint_path_length": "summed joint displacement norms",
    "joint_isj": "integrated squared joint jerk (central differences, not normalised by duration)",
    "joint_sparc_mean": "per-joint SPARC smoothness, averaged",
    "joint_rmse_mean": "per-joint RMS error of command t against state t+1, averaged (blank for DROID Cartesian control)",
    "cart_path_length": "end-effector path length",
    "cart_jerk": "mean end-effector jerk norm (forward differences)",
    "ee_isj": "integrated squared end-effector jerk",
    "ee_sparc": "SPARC of the end-effector speed profile",
    "ee_speed_max": "maximum end-effector speed",
    "ee_speed_mean": "mean end-effector speed",
    "collisions_self": "robot self-contact onsets while the episode is active",
    "collisions_env": "robot contact onsets with the table, ground and props (main and target excluded)",
    "env_contact_force_peak": "largest robot contact force [N] with the table, ground and props (the force "
                              "`collisions_env` thresholds; largest over robot links, sampled at control steps); "
                              "empty without collision sensors",
    "env_contact_impulse": "that force summed over the episode's control steps times the control period [N s]",
    "object_drops": "grasp losses while the object is not placed",
    "main_out_of_scene": "main object ends more than 5 cm below the support top (or below its start, if that is lower)",
    "main_tipped": "main object's up axis ends tilted more than 60 deg",
    "distractors_moved": "distractors displaced more than 2 cm in the table plane",
    "placeholders": "shared-engine objects spawned as stand-in primitives",
    "unsupported": "shared-engine ladder stages the rubric cannot evaluate for this task",
    "sim_fault_reason": "`distance`, `joint_speed` or `rows_dropped` (Steel) for a `PHYSICS_DIVERGED` row; empty otherwise",
    "constraint_rows_dropped": "MuJoCo-Warp dropped constraint rows (nefc over njmax) or contacts (over nconmax), "
                               "or Steel flagged the world for dropped rows, in this episode; empty on PhysX",
    "nefc_peak": "largest MuJoCo-Warp constraint-row count of the episode's world (njmax: MJWARP_NJMAX; Steel: articulation + free-body rows at the high-water mark of all worlds)",
    "nefc_overflow_substeps": "substeps of the episode's world with more constraint rows than njmax (Steel: 1 if the world dropped rows)",
    "ncon_peak": "largest MuJoCo-Warp contact count, all worlds of the wave",
    "ncon_overflow_substeps": "substeps of the wave with more contacts than nconmax",
}

PAGES = {
    "CLI-Reference.md": ("evaluate-flags", "entry-defaults", "launcher-flags", "perf-switches"),
    "Environment-Variables.md": ("engine-knobs", "collider-knobs", "render-knobs", "shared-engine-knobs",
                                 "biman-knobs"),
    "Result-Columns.md": ("report-columns",),
}


def _cell(text) -> str:
    text = str(text).replace("``", "`").replace("|", "\\|").replace("\n", " ").strip()
    return text or "-"


def _flags(action) -> str:
    return ", ".join(f"`{s}`" for s in action.option_strings)


def _default(action) -> str:
    if action.required:
        return "required"
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "off" if action.default is False else "on"
    if isinstance(action, argparse.BooleanOptionalAction):
        return "on" if action.default else "off"
    if action.default in (None, "", frozenset()):
        return "unset"
    return f"`{action.default}`"


def _help(action) -> str:
    text = action.help or FLAG_HELP.get(action.option_strings[0], "")
    if action.choices and "choices" not in text:
        text = (text + "; " if text else "") + "one of " + ", ".join(f"`{c}`" for c in action.choices)
    return _cell(text)


def _parsers():
    "The DROID-CLI and vector-CLI parsers with the host copy of Isaac Lab's launcher flags (deterministic output)."
    from realm import evaluation_cli
    from realm.sim import launcher

    def host_launcher(parser):
        group = parser.add_argument_group("launcher arguments")
        for flags, kwargs in launcher.HOST_LAUNCHER_FLAGS:
            group.add_argument(*flags, **kwargs)
        return False

    real = launcher.add_launcher_flags
    launcher.add_launcher_flags = host_launcher
    try:
        return (evaluation_cli.build_evaluation_parser(vectorized=False),
                evaluation_cli.build_evaluation_parser(vectorized=True))
    finally:
        launcher.add_launcher_flags = real


def _launcher_dests():
    from realm.sim import launcher

    return {flags[0] for flags, _ in launcher.HOST_LAUNCHER_FLAGS}


def _actions(parser):
    return [a for a in parser._actions if a.option_strings and not isinstance(a, argparse._HelpAction)]


def missing_flag_help():
    "Flags with no description anywhere (argparse help or FLAG_HELP)."
    single, _ = _parsers()
    return [a.option_strings[0] for a in _actions(single) if not (a.help or FLAG_HELP.get(a.option_strings[0]))]


def evaluate_flags() -> str:
    single, vector = _parsers()
    launcher = _launcher_dests()
    vec = {a.dest: a for a in _actions(vector)}
    rows = ["| Flag | Default | Description |", "|---|---|---|"]
    for a in _actions(single):
        if a.option_strings[0] in launcher:
            continue
        default = "per entry" if a.dest in single.per_entry else _default(a)
        other = "per entry" if a.dest in vector.per_entry else _default(vec[a.dest])
        if other != default:
            default = f"{default} (vector: {other})"
        rows.append(f"| {_flags(a)} | {default} | {_help(a)} |")
    return "\n".join(rows)


def launcher_flags() -> str:
    single, _ = _parsers()
    launcher = _launcher_dests()
    rows = ["| Flag | Default | Description |", "|---|---|---|"]
    for a in _actions(single):
        if a.option_strings[0] in launcher:
            rows.append(f"| {_flags(a)} | {_default(a)} | {_help(a)} |")
    return "\n".join(rows)


def entry_defaults() -> str:
    """``realm.run_config.entry_defaults``: one column per (entry, engine), one row per value; a shared column is any
    shared robot's (G1D), with no task given (its default is a twin, so the twin defaults apply)."""
    from realm.run_config import DEFAULT_ROBOT, ENTRY_DEFAULTS, engine_of, entry_defaults as resolve

    columns = list(ENTRY_DEFAULTS)
    table = {(entry, engine): resolve(entry, DEFAULT_ROBOT[entry] if engine_of(DEFAULT_ROBOT[entry]) == engine
                                      else "G1D") for entry, engine in columns}
    keys = sorted({key for row in table.values() for key in row} - {"robot"})
    rows = ["| Value | " + " | ".join(f"{entry} / {engine}" for entry, engine in columns) + " |",
            "|---|" + "---|" * len(columns)]
    rows.append("| robot | " + " | ".join(f"`{DEFAULT_ROBOT[entry]}`" for entry, _ in columns) + " |")
    for key in keys:
        cells = []
        for column in columns:
            value = table[column].get(key, "-")
            cells.append(", ".join(value) if isinstance(value, tuple) else ("-" if value == "-" else f"`{value}`"))
        rows.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def perf_switches() -> str:
    from realm.config.perf import PERF_FLAGS, RETIRED_PERF_FLAGS

    rows = ["| Switch | Risk and effect |", "|---|---|"]
    rows += [f"| `{name}` | {_cell(PERF_FLAGS[name])} |" for name in sorted(PERF_FLAGS)]
    rows += ["", "Retired (naming one is an error): " + ", ".join(f"`{n}`" for n in sorted(RETIRED_PERF_FLAGS)) + "."]
    return "\n".join(rows)


def _field_comments(path: Path, class_name: str) -> dict:
    "field name -> the ``#:`` comment lines directly above it (or a trailing ``#`` comment) in ``class_name``."
    lines = path.read_text().splitlines()
    tree = ast.parse("\n".join(lines))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    doc, i = [], stmt.lineno - 2
                    while i >= 0 and lines[i].strip().startswith("#"):
                        doc.insert(0, lines[i].strip().lstrip("#:").strip())
                        i -= 1
                    tail = lines[stmt.end_lineno - 1].partition("  # ")[2]
                    out[stmt.target.id] = " ".join(doc) or tail.strip()
    return out


def _knob_default(value) -> str:
    if value is None:
        return "unset"
    if value == "" or value == ():
        return "empty"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, tuple):
        return "`" + ",".join(str(v) for v in value) + "`"
    return f"`{value}`"


def _metadata_knobs(cls, path: Path) -> str:
    notes = _field_comments(path, cls.__name__)
    rows = ["| Variable | Default | Meaning |", "|---|---|---|"]
    for f in dataclasses.fields(cls):
        rows.append(f"| `{f.metadata['env']}` | {_knob_default(f.default)} | {_cell(notes.get(f.name, ''))} |")
    return "\n".join(rows)


def engine_knobs() -> str:
    "The engine knobs, then those of every solver the engine registry's presets add (``realm.sim.solvers``)."
    import importlib

    from realm.config import engine
    from realm.robots import registry

    table = _metadata_knobs(engine.EngineSettings, ROOT / "realm/config/engine.py")
    for entry in registry.solver_presets().values():
        module = importlib.import_module(entry["settings"])
        table += "\n" + _metadata_knobs(module.SETTINGS, Path(module.__file__)).split("\n", 2)[2]
    return table


def collider_knobs() -> str:
    from realm.config import engine

    return _metadata_knobs(engine.ColliderSettings, ROOT / "realm/config/engine.py")


def render_knobs() -> str:
    from realm.config import engine

    return _metadata_knobs(engine.RenderSettings, ROOT / "realm/config/engine.py")


def shared_engine_knobs() -> str:
    from realm.config import engine

    return _metadata_knobs(engine.SharedEngineSettings, ROOT / "realm/config/engine.py")


def biman_knobs() -> str:
    from realm.config import knobs

    path = ROOT / "realm/config/knobs.py"
    rows = ["| Variable | Group | Default | Meaning |", "|---|---|---|---|"]
    for group in (knobs.PlanKnobs, knobs.RobotKnobs, knobs.RenderKnobs, knobs.DebugKnobs):
        notes = _field_comments(path, group.__name__)
        name = group.__name__.replace("Knobs", "").lower()
        for f in dataclasses.fields(group):
            if f.name not in group.__annotations__ or f.name in knobs.RETIRED:
                continue
            rows.append(f"| `BIMAN_{f.name.upper()}` | {name} | {_knob_default(f.default)} | "
                        f"{_cell(notes.get(f.name, ''))} |")
    return "\n".join(rows)


def missing_column_help():
    from realm.metrics import RESULT_COLUMNS

    return sorted(set(RESULT_COLUMNS) ^ set(COLUMN_HELP))


def report_columns() -> str:
    from realm.metrics import RESULT_COLUMNS

    rows = ["| Column | Meaning |", "|---|---|"]
    rows += [f"| `{c}` | {_cell(COLUMN_HELP.get(c, ''))} |" for c in RESULT_COLUMNS]
    return "\n".join(rows)


BLOCKS = {
    "evaluate-flags": evaluate_flags, "entry-defaults": entry_defaults, "launcher-flags": launcher_flags,
    "perf-switches": perf_switches,
    "engine-knobs": engine_knobs, "collider-knobs": collider_knobs, "render-knobs": render_knobs,
    "shared-engine-knobs": shared_engine_knobs, "biman-knobs": biman_knobs, "report-columns": report_columns,
}


def update(text: str, names) -> str:
    "``text`` with every named generated block rewritten; a missing block is an error."
    for name in names:
        begin, end = f"<!-- BEGIN GENERATED: {name} -->", f"<!-- END GENERATED: {name} -->"
        pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
        if not pattern.search(text):
            raise ValueError(f"no generated block {name!r}")
        body = BLOCKS[name]()
        text = pattern.sub(lambda _: f"{begin}\n{body}\n{end}", text)
    return text


def stale_pages(wiki: Path = ROOT / "wiki"):
    "Pages whose generated blocks differ from the code."
    return [page for page, names in PAGES.items()
            if (wiki / page).read_text() != update((wiki / page).read_text(), names)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="report stale pages; write nothing")
    args = ap.parse_args()
    if args.check:
        stale = stale_pages()
        for page in stale:
            print(f"stale: wiki/{page} (run tooling/docs/reference_tables.py)")
        return 1 if stale else 0
    for page, names in PAGES.items():
        path = ROOT / "wiki" / page
        path.write_text(update(path.read_text(), names))
        print(f"wrote wiki/{page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
