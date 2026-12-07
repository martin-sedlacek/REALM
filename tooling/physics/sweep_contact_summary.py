"""Host summary of ``drawer_probe --keep_steps --contact_rows`` results (one JSON per engine), per stroke phase:

* the smallest signed distance of any finger collider to the handle's bar and to each post (``contact_geometry``
  roles), the pair and step that reach it, and whether the penetration is beyond the pair's engine contact margin;
* the peak contact force on the drawer, its component along the opening axis, the (robot link, drawer collider) pair
  carrying it, and the peak inward / outward axial force;
* over the return stroke (``--return_tag``): the openness trace; and after the largest opening, every step the drawer
  closes: what touches it (inward axial force per pair, summed) and the closing steps with no robot contact at all.

    uv run python -m tooling.physics.sweep_contact_summary newton.json physx.json [--run sweep] [--json out.json]

Phases are the runs' step tags in order (``sweep_above``, ``sweep_down``, ``sweep``, ``sweep_back``, ...).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TRACE_EVERY = 5


def phases(tags) -> list:
    "(tag, first step, last step + 1) of every contiguous run of one tag, in order."
    out = []
    for k, t in enumerate(tags):
        if out and out[-1][0] == t and out[-1][2] == k:
            out[-1][2] = k + 1
        else:
            out.append([t, k, k + 1])
    return [tuple(p) for p in out]


def min_distance(sd, thresholds, fingers, shapes, cols, first: int) -> dict | None:
    """Smallest signed distance over steps x fingers x the drawer colliders ``cols``: value, pair, step, the pair's
    margin and whether the penetration is beyond it. ``sd``: (S, F, D) (NaN where a step has no row)."""
    if not cols or sd.size == 0 or np.all(np.isnan(sd[:, :, cols])):
        return None
    sub = sd[:, :, cols]
    s, f, c = np.unravel_index(np.nanargmin(sub), sub.shape)
    d = cols[c]
    value, margin = float(sub[s, f, c]), thresholds[f][d] if thresholds else None
    return dict(sd_m=round(value, 5), finger=fingers[f], shape=shapes[d], step=int(first + s),
                margin_m=margin, beyond_margin=None if margin is None else bool(value < -margin))


def peak_contact(rows, first: int) -> dict | None:
    "The largest |force| row over the steps, with the peak inward (axial < 0) and outward axial force."
    best, inward, outward = None, 0.0, 0.0
    for k, step_rows in enumerate(rows):
        for r in step_rows or []:
            mag = float(np.linalg.norm(r["force"]))
            inward, outward = min(inward, r["axial"]), max(outward, r["axial"])
            if best is None or mag > best["force_n"]:
                best = dict(force_n=round(mag, 3), axial_n=r["axial"], link=r["link"], shape=r["shape"],
                            step=first + k, point=r["point"], sep_min=r.get("sep_min"))
    if best is not None:
        best.update(peak_inward_axial_n=round(inward, 3), peak_outward_axial_n=round(outward, 3))
    return best


def closing(openness, rows, start: int, end: int) -> dict:
    """After the largest opening in [start, end): every step the drawer closes (openness falls): the inward axial force
    per (link, shape) summed over those steps, the largest single one, and the closing steps with no robot contact."""
    o = np.asarray(openness[start:end], float)
    if len(o) < 2:
        return {}
    top = start + int(np.argmax(o))
    pairs, quiet, steps, drop = {}, 0, 0, 0.0
    for k in range(top + 1, end):
        delta = openness[k] - openness[k - 1]
        if delta >= 0:
            continue
        steps += 1
        drop += -delta
        step_rows = rows[k] or []
        if not step_rows:
            quiet += 1
        for r in step_rows:
            if r["axial"] < 0:
                key = f"{r['link']} x {r['shape']}"
                p = pairs.setdefault(key, dict(sum_inward_n=0.0, peak_inward_n=0.0, steps=0))
                p["sum_inward_n"] += r["axial"]
                p["peak_inward_n"] = min(p["peak_inward_n"], r["axial"])
                p["steps"] += 1
    for p in pairs.values():
        p["sum_inward_n"] = round(p["sum_inward_n"], 3)
    return dict(from_step=top, openness_max=round(float(openness[top]), 4), openness_end=round(float(openness[end - 1]), 4),
                closing_steps=steps, closed_by=round(drop, 4), closing_steps_without_contact=quiet,
                inward_pairs=dict(sorted(pairs.items(), key=lambda kv: kv[1]["sum_inward_n"])))


def _rel(path, header) -> str | None:
    "A drawer_probe body path (env 0) as its env-relative name, as the header's bodies list it."
    for b in header:
        if path in (b["path"], b["rel"]):
            return b["rel"]
    return path


def blocker(record: dict, run: str, tag: str) -> dict | None:
    """The largest contact with a body other than the driven drawer over the phase ``tag`` (``--contact_bodies all``
    rows): body, piece, face, force, step, env, drawer-frame point, and the closest finger to that body then."""
    geo = record.get("contact_geometry") or {}
    header, drawer = geo.get("bodies") or [], _rel(geo.get("drawer_body"), geo.get("bodies") or [])
    steps = record["runs"][run]["steps"]
    best = None
    for k, st in enumerate(steps):
        if st["tag"] != tag or not st.get("contacts"):
            continue
        for env, rows in enumerate(st["contacts"]):
            for c in rows:
                if c["body"] == drawer:
                    continue
                mag = abs(c["fn"]) if c.get("fn") is not None else float(np.linalg.norm(c["force"]))
                if best is None or mag > best["force_n"]:
                    best = dict(force_n=round(mag, 3), body=c["body"], piece=c.get("piece"), face=c.get("face"),
                                step=k, env=env, link=c["link"], point_drawer=c.get("point_drawer"), sep=c.get("sep"))
    if best is None:
        return None
    names = [b["rel"] for b in header]
    if best["body"] in names and steps[best["step"]].get("body_sd"):
        sd = steps[best["step"]]["body_sd"][best["env"]][names.index(best["body"])]
        if sd:
            best["finger_sd_m"], best["finger"] = sd[0], geo["fingers"][sd[1]]["name"]
    source = next((b["source"] for b in header if b["rel"] == best["body"]), None)
    best["piece_source"] = source
    return best


def body_distance(record: dict, run: str, tag: str, body: str) -> dict | None:
    "The closest any finger comes to ``body`` (env-relative) over the phase ``tag``, per env: [sd m, finger, piece, step]."
    geo = record.get("contact_geometry") or {}
    names = [b["rel"] for b in geo.get("bodies") or []]
    if body not in names:
        return None
    j = names.index(body)
    out = {}
    for k, st in enumerate(record["runs"][run]["steps"]):
        if st["tag"] != tag or not st.get("body_sd"):
            continue
        for env, rows in enumerate(st["body_sd"]):
            v = rows[j]
            if v and (env not in out or v[0] < out[env][0]):
                out[env] = [v[0], geo["fingers"][v[1]]["name"], v[2], k]
    return out


def outward(record: dict, run: str, tag: str, top: int = 3) -> dict:
    """Drawer-body contacts pushing the drawer open (axial > 0) over the phase ``tag``, grouped by (link, piece, face):
    count, peak axial force, the part of it from the normal force and from the tangential force, a mean drawer-frame
    point and outward normal, and a reading: an outward normal force on a ``front`` face whose contact normal points
    into the face is a contact defect; on a ``back`` face or an edge with one, the finger is behind it (hooking);
    otherwise tangential (friction)."""
    geo = record.get("contact_geometry") or {}
    drawer = _rel(geo.get("drawer_body"), geo.get("bodies") or [])
    axis = np.asarray(geo.get("drawer_axis_body") or [0.0, 0.0, 1.0], float)
    axis /= np.linalg.norm(axis)
    groups = {}
    for k, st in enumerate(record["runs"][run]["steps"]):
        if st["tag"] != tag or not st.get("contacts"):
            continue
        for env, rows in enumerate(st["contacts"]):
            for c in rows:
                if c["body"] != drawer or c["axial"] <= 0 or c.get("normal_drawer") is None:
                    continue
                normal = np.asarray(c["normal_drawer"], float)
                axial_n = (c["fn"] or 0.0) * float(-normal @ axis)
                g = groups.setdefault((c["link"], c.get("piece"), c.get("face")), dict(
                    n=0, peak_axial_n=0.0, axial_from_normal_n=0.0, axial_from_tangential_n=0.0, points=[], normals=[],
                    inverted=0, steps=[]))
                g["n"] += 1
                if c["axial"] > g["peak_axial_n"]:
                    g.update(peak_axial_n=c["axial"], axial_from_normal_n=round(axial_n, 3),
                             axial_from_tangential_n=round(c["axial"] - axial_n, 3), fn=c["fn"], ft=c.get("ft"),
                             env=env, step=k, point_drawer=c.get("point_drawer"))
                g["points"].append(c.get("point_drawer"))
                g["normals"].append(c["normal_drawer"])
                fnorm = c.get("face_normal_drawer")
                if fnorm is not None and float(np.asarray(fnorm) @ normal) < 0:
                    g["inverted"] += 1
                g["steps"].append(k)
    out = {}
    for (link, piece, face), g in sorted(groups.items(), key=lambda kv: -kv[1]["peak_axial_n"])[:top]:
        pts = np.array([p for p in g.pop("points") if p is not None], float)
        g["mean_point_drawer"] = np.round(pts.mean(0), 4).tolist() if len(pts) else None
        g["mean_normal_drawer"] = np.round(np.mean(g.pop("normals"), axis=0), 3).tolist()
        g["steps"] = [min(g["steps"]), max(g["steps"])]
        face = face or ""
        if g["axial_from_normal_n"] > 0 and face.startswith("front") and "edge" not in face:
            reading = "contact defect: outward normal force on the front face"
        elif g["axial_from_normal_n"] > 0:
            reading = f"hooking: the finger is behind the {face} of {piece}"
        else:
            reading = "tangential (friction) outward"
        g["reading"] = reading + (f"; contact normal against the face normal in {g['inverted']}/{g['n']}"
                                  if g["inverted"] else "")
        out[f"{link} x {piece} [{face}]"] = g
    return out


def summarize(record: dict, run: str = "sweep", return_tag: str = "sweep_back") -> dict:
    "Per phase and env of one engine's run (see the module doc)."
    geo = record.get("contact_geometry") or {}
    rec = record["runs"][run]
    steps = rec.get("steps")
    if not steps:
        raise ValueError(f"{record.get('preset')}: run {run!r} has no step rows (run the probe with --keep_steps)")
    fingers = [f["name"] for f in geo.get("fingers", [])]
    shapes = [d["name"] for d in geo.get("drawer", [])]
    roles = [d["role"] for d in geo.get("drawer", [])]
    thresholds = geo.get("thresholds")
    n = len(steps[0]["openness"])
    tags = [s["tag"] for s in steps]
    openness = np.array([s["openness"] for s in steps], float)                    # (S, N)
    groups = dict(bar=[d for d, r in enumerate(roles) if r == "bar"])
    for d, r in enumerate(roles):
        if r == "post":
            groups[f"post:{shapes[d]}"] = [d]
    out = dict(engine=record.get("preset"), run=run, envs=n, header_error=geo.get("error"), shape_by=geo.get("shape_by"),
               phases=[])
    for tag, a, b in phases(tags):
        phase = dict(tag=tag, steps=[a, b - 1], envs=[])
        for i in range(n):
            sd = np.array([np.asarray(s["finger_sd"][i], float) if s.get("finger_sd") else
                           np.full((len(fingers), len(shapes)), np.nan) for s in steps[a:b]])
            rows = [s["contact_rows"][i] if s.get("contact_rows") else [] for s in steps[a:b]]
            env = dict(env=i, openness=[round(float(openness[a, i]), 4), round(float(openness[b - 1, i]), 4)],
                       min_sd={g: min_distance(sd, thresholds, fingers, shapes, cols, a) for g, cols in groups.items()},
                       peak_contact=peak_contact(rows, a))
            if tag == return_tag:
                env["openness_trace"] = [round(float(v), 4) for v in openness[a:b:TRACE_EVERY, i]]
                env["closing"] = closing(openness[:, i], [s["contact_rows"][i] if s.get("contact_rows") else []
                                                          for s in steps], a, len(steps))
            phase["envs"].append(env)
        out["phases"].append(phase)
    if geo.get("bodies"):
        out["blocker"] = {tag: blocker(record, run, tag) for tag, _, _ in phases(tags)}
        out["outward"] = outward(record, run, return_tag)
    return out


def cross(summaries, records, run: str, tag: str = "sweep") -> list:
    "Each engine's blocker on ``tag`` and every other engine's closest finger distance to that body over ``tag``."
    lines = []
    for s in summaries:
        b = (s.get("blocker") or {}).get(tag)
        if not b:
            continue
        lines.append(f"== {s['engine']} blocker on {tag}: {b['body']} piece {b['piece']} ({b['piece_source']}) "
                     f"face {b['face']} {b['force_n']:.1f} N by {b['link']} env {b['env']} step {b['step']}, "
                     f"finger sd {b.get('finger_sd_m', float('nan')) * 1e3:+.1f} mm ({b.get('finger')}), "
                     f"point_drawer {b['point_drawer']}")
        for other, rec in zip(summaries, records):
            if other is s:
                continue
            d = body_distance(rec, run, tag, b["body"])
            lines.append(f"   {other['engine']}: closest finger to {b['body']} on {tag}: " +
                         ("not in its bodies" if d is None else
                          ", ".join(f"env {e} {v[0] * 1e3:+.1f} mm ({v[1]}, piece {v[2]}, step {v[3]})"
                                    for e, v in sorted(d.items()))))
    return lines


def _fmt_sd(m) -> str:
    if not m:
        return "-"
    flag = "" if m["beyond_margin"] is None else (" BEYOND" if m["beyond_margin"] else " ok")
    return f"{m['sd_m'] * 1e3:+.1f}mm {m['finger']}~{m['shape']}@{m['step']}{flag}"


def report(summary: dict) -> list:
    "Text lines: per phase, the envs' worst distances and peak contacts."
    lines = [f"== {summary['engine']} run={summary['run']} envs={summary['envs']} shape_by={summary['shape_by']}"
             + (f" ERROR {summary['header_error']}" if summary["header_error"] else "")]
    for p in summary["phases"]:
        lines.append(f"  {p['tag']} [{p['steps'][0]}-{p['steps'][1]}]")
        for e in p["envs"]:
            sd = "  ".join(f"{g}={_fmt_sd(m)}" for g, m in e["min_sd"].items())
            c = e["peak_contact"]
            pk = "no contact" if not c else (f"peak {c['force_n']:.1f}N axial {c['axial_n']:+.1f}N {c['link']} x "
                                             f"{c['shape']}@{c['step']} (in {c['peak_inward_axial_n']:+.1f} / out "
                                             f"{c['peak_outward_axial_n']:+.1f})")
            lines.append(f"    env {e['env']} open {e['openness'][0]:.3f}->{e['openness'][1]:.3f}  {sd}  {pk}")
            if "closing" in e:
                cl = e["closing"]
                lines.append(f"      trace(every {TRACE_EVERY}) {e['openness_trace']}")
                if cl:
                    top = list(cl["inward_pairs"].items())[:3]
                    lines.append(f"      closes from step {cl['from_step']} ({cl['openness_max']:.3f} -> "
                                 f"{cl['openness_end']:.3f}): {cl['closing_steps']} closing steps, "
                                 f"{cl['closing_steps_without_contact']} without robot contact; inward by "
                                 + (", ".join(f"{k} sum {v['sum_inward_n']:+.0f}N peak {v['peak_inward_n']:+.1f}N "
                                              f"({v['steps']} st)" for k, v in top) or "nothing"))
    for g, v in (summary.get("outward") or {}).items():
        lines.append(f"  outward on the return stroke: {g}: {v['n']} contacts, peak {v['peak_axial_n']:+.1f} N "
                     f"(normal {v['axial_from_normal_n']:+.1f} / tangential {v['axial_from_tangential_n']:+.1f}) "
                     f"at {v.get('point_drawer')} (drawer frame), normal {v['mean_normal_drawer']}: {v['reading']}")
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="drawer_probe result JSONs (one per engine)")
    parser.add_argument("--run", default="sweep", help="the run (credit policy) to read")
    parser.add_argument("--return_tag", default="sweep_back", help="the return stroke's step tag")
    parser.add_argument("--json", default=None, help="write the full summary here")
    args = parser.parse_args(argv)
    records = [json.loads(Path(p).read_text()) for p in args.results]
    summaries = [summarize(r, args.run, args.return_tag) for r in records]
    for s in summaries:
        print("\n".join(report(s)))
    print("\n".join(cross(summaries, records, args.run)))
    if args.json:
        Path(args.json).write_text(json.dumps(summaries, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
