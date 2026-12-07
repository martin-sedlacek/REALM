"""A-R41.3 drop series summary (host): the table and the verdict from ``drop_probe`` JSONs of both engines.

    uv run python -m tooling.physics.drop_summary <dir or json> [...] [--out table.md] [--json summary.json]

Every ``drop__*.json`` under the arguments is read; each env of each row is judged again from its series
(``drop_probe.env_metrics``, so the rule lives in one place). One table row per (engine, task, kind, seed, receiver
and its asset, object and its asset, drop height, downward speed): envs, the largest penetration below the floor,
pass-through (through the floor at any sample), left (ends outside the receiver's footprint), ejected (object /
receiver: R2.3's rule plus thrown up), simulator faults (a parked env), ends supported (n/a when the object's footprint
does not fit the receiver's), impact speed, the peak speed after the first contact and overall. Then the receivers'
colliders as delivered per engine.

**Verdict** (A-R41.3): "clean at <= 50 mm" when, for every (twin, receiver, object) the series enumerates on the
Default plans (``drop_probe.drop_cells``) and on both engines, the rows at 10 / 20 / 50 mm released at rest have no
pass-through, no ejection, no fault, and every env ends supported (or the object does not fit). A missing or failed
cell makes it "incomplete"; rows of other kinds (the SB-VRB receivers) are reported, not judged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.physics.drop_probe import (
    OBJECT_ALIASES,
    drop_cells,
    env_metrics,
    landing,
    plan_for,
    probe_plan,
    shell_of,
    support_offsets,
    swap_receiver,
)

VERDICT_HEIGHTS_MM = (10.0, 20.0, 50.0)
ENGINES = ("physx", "newton")
KEY = ("preset", "task", "kind", "seed", "toggle", "receiver", "receiver_asset", "object", "object_asset",
       "height_mm", "speed_mps")
#: Sweep bins (A-R42.1): release height (mm) and landing phase (fraction of a physics step).
HEIGHT_BIN_MM, PHASE_BINS = 5.0, 10


def load(paths) -> list:
    "Every drop-series record under ``paths`` (files or directories, searched recursively), sorted by path."
    files = []
    for p in map(Path, paths):
        files += sorted(p.rglob("drop__*.json")) if p.is_dir() else [p]
    out = []
    for f in files:
        rec = json.loads(f.read_text())
        rec["_path"] = str(f)
        out.append(rec)
    return out


def _max(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def measured_geometry(rec) -> None:
    """In place: a record written before the probe's floor rule was ``measured`` (13d73af3) gets each env's
    ``container`` / ``floor_max`` / ``floor_min`` recomputed from its plan with ``drop_probe.support_offsets`` (the
    measured top profile, whatever the ladder's scale rule says); the probe's own values are kept as
    ``probe_floor``. The release is unchanged: only the judging floor moves."""
    if rec.get("floor_rule") == "measured" or not rec.get("rows"):
        return
    plan = plan_for(rec["task"], rec["kind"], rec["num_envs"], rec["seed"])
    if rec.get("receiver_asset"):
        swap_receiver(plan, rec["receivers"][0], rec["receiver_asset"])
    probe_plan(plan, rec["receivers"], list(rec.get("objects") or OBJECT_ALIASES))
    cache = {}
    for row in rec["rows"]:
        for env in row.get("envs", []):
            spec = plan.env_specs[env["env"]]
            g = env["geometry"]
            key = (env["env"], row["receiver"], row["object"])
            if key not in cache:
                cache[key] = support_offsets(spec.object(row["receiver"]), spec.object(row["object"]))
            so = cache[key]
            g["probe_floor"] = dict(container=g["container"], floor_max=g["floor_max"], floor_min=g["floor_min"])
            g.update(container=so["container"], floor_max=so["floor_max"], floor_min=so["floor_min"],
                     closed_by_ladder=so["closed_by_ladder"])
    rec["floor_rule"] = "measured (re-judged on the host)"


def env_landing(rec, row, env) -> dict | None:
    "The env's :func:`drop_probe.landing` (recorded, or from the row's dt and the census's shell)."
    g = env["geometry"]
    if g.get("landing"):
        return g["landing"]
    shell = shell_of((rec.get("census") or {}).get(row["receiver"]), (rec.get("census") or {}).get(row["object"]))
    if shell["shell"] is None:
        return None
    return landing(float(g["height_m"]), float(g.get("speed_mps") or row["speed_mps"]), float(row["dt"]),
                   shell["shell"])


def env_rows(records):
    "(record, row, env, metrics, landing) for every env of every row (records re-judged on the measured floor)."
    for rec in records:
        measured_geometry(rec)
        for row in rec.get("rows", []):
            for env in row.get("envs", []):
                yield rec, row, env, env_metrics(env), env_landing(rec, row, env)


def _key(rec, row, env):
    speed = row.get("lateral_mps") if row.get("lateral_mps") is not None else row["speed_mps"]
    return (rec["preset"], rec["task"], rec["kind"], rec["seed"], rec.get("toggle", "shipped"), row["receiver"],
            env["receiver_asset"], row["object"], env["object_asset"],
            round(float(env["geometry"]["height_m"]) * 1000, 1), float(speed))


def _judged(rec) -> bool:
    "A drop-series record of the main table (not a height sweep, a wall or a scoring check)."
    return not rec.get("env_heights") and rec.get("check", "drop") == "drop"


def groups(records) -> list:
    "One dict per table row (module docstring), in record order; height sweeps (``--env_heights``) excluded."
    out, index = [], {}
    for rec in records:
        if not _judged(rec):
            continue
        for row in rec.get("rows", []):
            if "error" in row:
                key = (rec["preset"], rec["task"], rec["kind"], rec["seed"], rec.get("toggle", "shipped"),
                       row["receiver"], "?", row["object"], "?", float(row["height_mm"] or 0), float(row["speed_mps"]))
                out.append(dict(zip(KEY, key), envs=0, error=row["error"]))
    for rec, row, env, m, _ in env_rows([r for r in records if _judged(r)]):
        key = _key(rec, row, env)
        if key not in index:
            index[key] = len(out)
            out.append(dict(zip(KEY, key), envs=0, metrics=[]))
        g = out[index[key]]
        g["envs"] += 1
        g["metrics"].append(m)
    for g in out:
        ms = g.pop("metrics", [])
        if not ms:
            continue
        g.update(max_penetration_m=_max(m["max_penetration_m"] for m in ms),
                 pass_through=sum(m["pass_through"] for m in ms), left=sum(m["left_receiver"] for m in ms),
                 ejected_object=sum(m["ejected_object"] for m in ms),
                 ejected_receiver=sum(m["ejected_receiver"] for m in ms), ejected=sum(m["ejected"] for m in ms),
                 faults=sum(bool(m["fault"]) for m in ms), supported=sum(m["supported"] for m in ms),
                 fit=all(m["fit"] for m in ms), impact_speed=_max(m["impact_speed"] for m in ms),
                 peak_speed_after_contact=_max(m["peak_speed_after_contact"] for m in ms),
                 peak_speed=_max(m["peak_speed"] for m in ms),
                 receiver_peak_speed=_max(m["receiver_peak_speed"] for m in ms),
                 receiver_moved_m=_max(m["receiver_moved_m"] for m in ms))
    return out


def clean(g) -> bool:
    "A row passes the verdict's rule: no pass-through, ejection or fault; every env supported unless it does not fit."
    return ("error" not in g and g["envs"] > 0 and g["pass_through"] == 0 and g["ejected"] == 0 and g["faults"] == 0
            and (g["supported"] == g["envs"] or not g["fit"]))


def verdict(records, rows=None, expected=None) -> dict:
    """``{"verdict": clean at <= 50 mm | not clean | incomplete, "failing": [...], "missing": [...]}`` over the
    expected (task, receiver, object alias) cells x both engines x the verdict heights at rest."""
    rows = groups(records) if rows is None else rows
    expected = drop_cells(objects=OBJECT_ALIASES) if expected is None else expected
    names = {}      # (preset, task) -> {alias: object name} from the records
    for rec in records:
        if rec.get("kind") == "Default" and _judged(rec) and rec.get("toggle", "shipped") == "shipped":
            names.setdefault((rec["preset"], rec["task"]), {}).update(rec.get("objects") or {})
    failing, missing = [], []
    for preset in ENGINES:
        for task, receiver, alias in expected:
            obj = names.get((preset, task), {}).get(alias)
            for h in VERDICT_HEIGHTS_MM:
                cell = f"{preset} {task} {receiver}<-{alias} {h:g} mm"
                found = [g for g in rows if g["preset"] == preset and g["task"] == task and g["kind"] == "Default"
                         and g["toggle"] == "shipped"
                         and g["receiver"] == receiver and g["object"] == obj and g["height_mm"] == h
                         and g["speed_mps"] == 0.0]
                if not found or any("error" in g or g["envs"] == 0 for g in found):
                    missing.append(cell)
                elif not all(clean(g) for g in found):
                    failing.append(cell)
    word = "incomplete" if missing else ("not clean" if failing else "clean at <= 50 mm")
    return dict(verdict=word, failing=failing, missing=missing, cells=len(expected) * len(ENGINES) *
                len(VERDICT_HEIGHTS_MM))


def _mm(v):
    return "-" if v is None else f"{v * 1000:.1f}"


def _ms(v):
    return "-" if v is None else f"{v:.2f}"


def table(rows) -> str:
    head = ("| engine | task | kind | toggle | receiver (asset) | object (asset) | drop | envs | max pen mm | pass-through | left | "
            "ejected obj / recv | faults | supported | impact m/s | peak after contact m/s | peak m/s |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for g in rows:
        drop = f"{g['height_mm']:g} mm" + ("" if not g["speed_mps"] else f" @ {g['speed_mps']:g} m/s")
        who = f"{g['receiver']} ({g['receiver_asset']})", f"{g['object']} ({g['object_asset']})"
        if "error" in g:
            lines.append(f"| {g['preset']} | {g['task']} | {g['kind']} | {g['toggle']} | {who[0]} | {who[1]} | {drop} | 0 | "
                         f"error: {g['error'][:60]} |" + " |" * 9)
            continue
        sup = f"{g['supported']} / {g['envs']}" if g["fit"] else f"n/a ({g['supported']}; does not fit)"
        lines.append(f"| {g['preset']} | {g['task']} | {g['kind']} | {g['toggle']} | {who[0]} | {who[1]} | {drop} | "
                     f"{g['envs']} | "
                     f"{_mm(g['max_penetration_m'])} | {g['pass_through']} | {g['left']} | "
                     f"{g['ejected_object']} / {g['ejected_receiver']} | {g['faults']} | {sup} | "
                     f"{_ms(g['impact_speed'])} | {_ms(g['peak_speed_after_contact'])} | {_ms(g['peak_speed'])} |")
    return "\n".join(lines)


def census_table(records) -> str:
    "The receivers' (and dropped objects') colliders as delivered, per engine and task (env 0)."
    head = ("| engine | task | object | role | collider kind | shapes | vertices | contact offset | rest offset | "
            "SDF | dynamic |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for rec in records:
        receivers = set(rec.get("receivers") or [])
        for name, c in (rec.get("census") or {}).items():
            if "error" in c:
                lines.append(f"| {rec['preset']} | {rec['task']} | {name} | | error: {c['error'][:80]} |" + " |" * 6)
                continue
            kinds = ", ".join(f"{k} x{v}" for k, v in sorted((c.get("collider") or {}).items()))
            shapes = c.get("shapes", c.get("prims"))
            if c.get("engine_shapes") is not None:
                shapes = f"{shapes} prims / {c['engine_shapes']} engine"
            contact = c.get("contact_offset") or c.get("authored_contact_offset")
            rest = c.get("rest_offset") if c.get("rest_offset") is not None else c.get("authored_rest_offset")
            sdf = ", ".join(f"{k} {v}" for k, v in (c.get("sdf") or {}).items()) or "-"
            lines.append(f"| {rec['preset']} | {rec['task']} | {name} | "
                         f"{'receiver' if name in receivers else 'object'} | {kinds} | {shapes} | "
                         f"{c.get('vertices', '-')} | {contact} | {rest} | {sdf} | {c.get('dynamic')} |")
    return "\n".join(lines)


def sweeps(records) -> list:
    """A-R42.1: per height-sweep record and row, every env's release height, landing (:func:`drop_probe.landing`) and
    verdict fields."""
    out, index = [], {}
    for rec, row, env, m, land in env_rows([r for r in records if r.get("env_heights")
                                            and rec_check(r) == "drop"]):
        key = (rec["preset"], rec["task"], rec["kind"], rec.get("toggle", "shipped"), row["receiver"],
               env["receiver_asset"], row["object"], env["object_asset"], rec["env_heights"])
        if key not in index:
            index[key] = len(out)
            out.append(dict(zip(("preset", "task", "kind", "toggle", "receiver", "receiver_asset", "object",
                                 "object_asset", "env_heights"), key), envs=[], wall_s=row.get("wall_s"),
                            build_s=rec.get("build_s"), physics_dt=rec.get("physics_dt"),
                            toggle_counts=(rec.get("events") or {}).get("toggle_counts")))
        out[index[key]]["envs"].append(dict(
            height_mm=round(float(env["geometry"]["height_m"]) * 1000, 2), pass_through=m["pass_through"],
            fell_through=m["fell_through"], recovered_dip=m["recovered_dip"], supported_end=m["supported_end"],
            ejected=m["ejected"], supported=m["supported"], fault=m["fault"], max_penetration_m=m["max_penetration_m"],
            impact_speed=m["impact_speed"], **({} if land is None else dict(
                phase=land["phase"], step=land["step"], step_travel_m=land["step_travel"], shell_m=land["shell"],
                gap_at_shell_m=land["gap"], travel_over_shell=land["travel_over_shell"]))))
    return out


def _bins(envs, value, edges, label):
    lines = [f"| {label} | envs | pass-through | ejected | supported | max pen mm |", "|---|---|---|---|---|---|"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = [e for e in envs if e.get(value) is not None and lo <= e[value] < hi]
        if not sel:
            continue
        lines.append(f"| {lo:g}-{hi:g} | {len(sel)} | {sum(e['pass_through'] for e in sel)} | "
                     f"{sum(e['ejected'] for e in sel)} | {sum(e['supported'] for e in sel)} | "
                     f"{_mm(_max(e['max_penetration_m'] for e in sel))} |")
    return "\n".join(lines)


def sweep_tables(sw) -> str:
    "Pass-through against release height (HEIGHT_BIN_MM bins) and against the landing phase (PHASE_BINS bins)."
    parts = []
    for s in sw:
        envs = sorted(s["envs"], key=lambda e: e["height_mm"])
        hs = [e["height_mm"] for e in envs]
        failed = [e["height_mm"] for e in envs if e["pass_through"] or e["ejected"]]
        wall = "" if s["wall_s"] is None else f", row {s['wall_s']:.0f} s, build {s['build_s'] or 0:.0f} s"
        parts.append(f"### {s['preset']} {s['task']} {s['kind']} [{s['toggle']}] {s['receiver']} "
                     f"({s['receiver_asset']}) <- {s['object']} ({s['object_asset']}), {len(envs)} envs "
                     f"{min(hs):g}-{max(hs):g} mm{wall}")
        parts.append(f"pass-through or ejected at (mm): {', '.join(f'{h:g}' for h in failed) or 'none'}")
        if s.get("toggle_counts"):
            parts.append(f"toggle authored: {s['toggle_counts']}")
        lo = np.floor(min(hs) / HEIGHT_BIN_MM) * HEIGHT_BIN_MM
        parts.append(_bins(envs, "height_mm", list(np.arange(lo, max(hs) + HEIGHT_BIN_MM + 1e-9, HEIGHT_BIN_MM)),
                           "height mm"))
        if any("phase" in e for e in envs):
            parts.append(_bins(envs, "phase", list(np.linspace(0, 1.0 + 1e-9, PHASE_BINS + 1).round(3)),
                               "landing phase"))
            rows = ["| height mm | phase | impact m/s | v x dt mm | shell mm | gap at shell mm | pass | ejected |",
                    "|---|---|---|---|---|---|---|---|"]
            rows += [f"| {e['height_mm']:g} | {e['phase']:.2f} | {_ms(e['impact_speed'])} | "
                     f"{e['step_travel_m'] * 1000:.1f} | {e['shell_m'] * 1000:.1f} | {e['gap_at_shell_m'] * 1000:.1f} | "
                     f"{int(e['pass_through'])} | {int(e['ejected'])} |" for e in envs if "phase" in e]
            parts.append("\n".join(rows))
    return "\n\n".join(parts)


def rec_check(rec) -> str:
    return rec.get("check", "drop")


def walls(records) -> list:
    "A-R43.4: per wall record and row (lateral speed), pass-through (floor), through-wall, ejected, supported."
    out = []
    for rec, row, env, m, _ in env_rows([r for r in records if rec_check(r) == "walls"]):
        key = (rec["preset"], rec["task"], rec.get("toggle", "shipped"), env["receiver_asset"], row["object"],
               row.get("lateral_mps"))
        if not out or out[-1]["key"] != key:
            out.append(dict(key=key, envs=0, pass_through=0, through_wall=0, ejected=0, supported=0, left=0))
        g = out[-1]
        g["envs"] += 1
        for k, f in (("pass_through", "pass_through"), ("through_wall", "through_wall"), ("ejected", "ejected"),
                     ("supported", "supported"), ("left", "left_receiver")):
            g[k] += int(bool(m.get(f)))
    return out


def _any(values) -> int:
    "Envs for which a per-step per-env bool list is ever True (an error string counts as -1)."
    if any(isinstance(v, str) for v in values):
        return -1
    vals = [v for v in values if v is not None]
    if not vals:
        return 0
    return int(np.asarray(vals, bool).any(axis=0).sum())


def scoring(records) -> list:
    """A-R43.3: per scoring record and row (held at 5 / 10 mm above the floor, beside the wall; the hand hovering):
    envs in which each predicate ever fired, the largest contact forces, the largest per-step displacement of the
    held object and the receiver's drift (hover)."""
    out = []
    for rec in [r for r in records if rec_check(r) == "scoring"]:
        for row in rec.get("rows", []):
            ctl = row.get("controls") or []
            preds = [c.get("predicates") or {} for c in ctl]
            g = dict(preset=rec["preset"], task=rec["task"], toggle=rec.get("toggle", "shipped"),
                     row=("hover" if row.get("hover") else f"{row.get('place')} {row.get('height_mm')} mm"),
                     steps=len(ctl), error=row.get("error"))
            for k in ("TOUCH", "GRASP", "PLACE_INTO", "PLACE_ONTO", "supported", "placement_geometry",
                      "sensor_support"):
                g[k] = _any([p.get(k) for p in preds])
            for k in ("main_force", "target_force", "finger_force", "env_contact"):
                vals = [v for p in preds for v in (p.get(k) or [])]
                g[k + "_max"] = max(vals) if vals else None
            ladders = [p.get("ladder") or {} for p in preds]
            g["ladder_any"] = {name: _any([lad.get(name) for lad in ladders]) for name in (ladders[0] if ladders else {})}
            steps = [v for e in row.get("envs", []) for v in (e.get("x_step") or [])]
            g["held_step_max_m"] = max(steps) if steps else None
            drift = [v for c in ctl for v in (c.get("receiver_drift") or [])]
            g["receiver_drift_max_m"] = max(drift) if drift else None
            if row.get("gaps_reached"):
                g["hover_gap_m"] = [round(float(np.nanmin(x)), 4) for x in row["gaps_reached"][-1:]] + \
                    [round(float(np.nanmax(x)), 4) for x in row["gaps_reached"][-1:]]
            out.append(g)
    return out


def stats(records) -> list:
    "Contact-buffer headroom: per record with ``--contact_stats``, the largest of each PhysX statistic and step time."
    out = []
    for rec in records:
        ctl = [c for row in rec.get("rows", []) for c in (row.get("controls") or []) if "physx" in c]
        if not ctl:
            continue
        fields = {}
        for c in ctl:
            for k, v in (c["physx"] or {}).items():
                if isinstance(v, (int, float)):
                    fields[k] = max(fields.get(k, v), v)
        errs = sorted({c["physx"].get("error") for c in ctl if c["physx"].get("error")})
        steps = [c["step_s"] for c in ctl if "step_s" in c]
        out.append(dict(preset=rec["preset"], task=rec["task"], kind=rec["kind"], toggle=rec.get("toggle", "shipped"),
                        max=fields, errors=errs, step_s_mean=float(np.mean(steps)) if steps else None,
                        step_s_max=float(np.max(steps)) if steps else None))
    return out


def extra_tables(records) -> str:
    parts = []
    w = walls(records)
    if w:
        lines = ["| engine | task | toggle | receiver | object | lateral m/s | envs | pass-through | through wall | "
                 "ejected | supported | left |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {' | '.join(str(k) for k in g['key'])} | {g['envs']} | {g['pass_through']} | {g['through_wall']} | "
                  f"{g['ejected']} | {g['supported']} | {g['left']} |" for g in w]
        parts += ["## Walls (A-R43.4)", "\n".join(lines)]
    sc = scoring(records)
    if sc:
        keys = ("TOUCH", "GRASP", "PLACE_INTO", "PLACE_ONTO", "supported", "placement_geometry", "sensor_support")
        lines = ["| engine | task | toggle | row | steps | " + " | ".join(keys) + " | main / target / finger force max "
                 "N | env contact max | held step max mm | receiver drift max mm | hover gap mm | ladder (envs) |",
                 "|" + "---|" * (11 + len(keys))]
        for g in sc:
            gap = "-" if not g.get("hover_gap_m") else "/".join(f"{v * 1000:.1f}" for v in g["hover_gap_m"])
            lines.append(f"| {g['preset']} | {g['task']} | {g['toggle']} | {g['row']} | {g['steps']} | "
                         + " | ".join(str(g[k]) for k in keys) +
                         f" | {g['main_force_max']} / {g['target_force_max']} / {g['finger_force_max']} | "
                         f"{g['env_contact_max']} | {_mm(g['held_step_max_m'])} | {_mm(g['receiver_drift_max_m'])} | "
                         f"{gap} | {g['ladder_any']} |" + (f" error: {g['error']}" if g.get("error") else ""))
        parts += ["## Scoring with the larger shell (A-R43.3): envs in which each predicate ever fired",
                  "\n".join(lines)]
    st = stats(records)
    if st:
        lines = ["| engine | task | kind | toggle | step s mean / max | PhysX statistics (max) | errors |",
                 "|---|---|---|---|---|---|---|"]
        lines += [f"| {g['preset']} | {g['task']} | {g['kind']} | {g['toggle']} | {_ms(g['step_s_mean'])} / "
                  f"{_ms(g['step_s_max'])} | {g['max']} | {g['errors']} |" for g in st]
        parts += ["## Contact-buffer headroom (A-R43.2); grep each cell's eval.log for 'overflow' / 'buffer'",
                  "\n".join(lines)]
    return "\n\n".join(parts)


SERIES = ("x_root", "x_speed", "r_root", "r_speed", "x_lo", "x_hi", "r_lo", "r_hi")


def compare(a, b) -> dict:
    """Bit-identity of two records of the same cell (a toggle scoped to nothing in one of them, A-R42.3): the
    largest absolute difference of every recorded series per row; ``identical`` when every one is exactly 0."""
    rows_b = {(r["receiver"], r["object"], r.get("height_mm"), r["speed_mps"]): r for r in b.get("rows", [])}
    out, worst = [], 0.0
    for ra in a.get("rows", []):
        rb = rows_b.get((ra["receiver"], ra["object"], ra.get("height_mm"), ra["speed_mps"]))
        if rb is None or len(rb["envs"]) != len(ra["envs"]):
            out.append(dict(row=(ra["receiver"], ra["object"], ra.get("height_mm")), diff=None))
            worst = float("inf")
            continue
        d = 0.0
        for ea, eb in zip(ra["envs"], rb["envs"]):
            for k in SERIES:
                if ea.get(k) is None and eb.get(k) is None:
                    continue
                x, y = np.asarray(ea[k], float), np.asarray(eb[k], float)
                d = max(d, float("inf") if x.shape != y.shape else float(np.nanmax(np.abs(x - y), initial=0.0)))
        out.append(dict(row=(ra["receiver"], ra["object"], ra.get("height_mm")), diff=d))
        worst = max(worst, d)
    return dict(identical=worst == 0.0, max_diff=worst, rows=out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--out", default=None, help="write the markdown here too")
    parser.add_argument("--json", default=None, help="write the rows and the verdict as JSON")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None,
                        help="two record JSONs of one cell: are their series bit-identical? (then exits)")
    args = parser.parse_args(argv)
    if args.compare:
        a, b = (json.loads(Path(p).read_text()) for p in args.compare)
        c = compare(a, b)
        print(f"{'bit-identical' if c['identical'] else 'DIFFERENT'}: max |diff| {c['max_diff']}")
        for r in c["rows"]:
            print(f"  {r['row']}: {r['diff']}")
        return
    if not args.paths:
        parser.error("give record paths (or --compare A B)")
    records = load(args.paths)
    rows = groups(records)
    v = verdict(records, rows)
    text = "\n\n".join([
        f"# Drop series ({len(records)} records)",
        f"**Verdict: {v['verdict']}** ({v['cells']} judged cells; failing {len(v['failing'])}, "
        f"missing {len(v['missing'])})",
        *([("Failing:\n" + "\n".join(f"- {c}" for c in v["failing"]))] if v["failing"] else []),
        *([("Missing:\n" + "\n".join(f"- {c}" for c in v["missing"]))] if v["missing"] else []),
        table(rows), "## Height sweeps (A-R42.1)", sweep_tables(sweeps(records)) or "none",
        extra_tables(records) or "", "## Colliders as delivered (env 0)", census_table(records)])
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(verdict=v, rows=rows, sweeps=sweeps(records), walls=walls(records),
                                                   scoring=scoring(records), stats=stats(records)), indent=1,
                                              default=float))


if __name__ == "__main__":
    np.seterr(invalid="ignore")
    main()
