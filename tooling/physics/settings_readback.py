"""R4.1 "settings applied" from twin matrix outputs (host): per cell, the read-back that proves its setting was
applied, against the saved plan; and the drift of a rerun against an earlier matrix of the same cells.

    uv run python -m tooling.physics.settings_readback table --out <matrix> [<matrix> ...] [--md <file>]
    uv run python -m tooling.physics.settings_readback compare <new matrix> <reference matrix> [--md <file>]
    uv run python -m tooling.physics.settings_readback frames --out <page dir> <matrix> [<matrix> ...]

The twin cell (``tooling.physics.twin_cell``) reads every setting back on the GPU and records it in
``result.json``; this module is the map from setting to the evidence that proves it (:data:`READBACK`), applied
to one ``result.json`` and its ``input.json`` (the saved plan). Every kind needs the common evidence (the plan
saved and executed, finite images, the runtime instruction equal to the plan's, the scorer bound to the plan's
task / main / target, every planned object built as planned); each kind adds its own:

========  ====================================================================================================
Default   the plan changes nothing against the unperturbed plan
V-AUG     the delivered frames equal the plan's image op applied to the raw render (``checks.image_aug``)
V-VIEW    external_0's pose read back from the renderer equals the plan's (``checks.view_pose``; re-measured)
V-LIGHT   every textured dome's intensity = HDRI intensity x the drawn scale, its colour the drawn colour
          (``lights``); on OVRTX the ambient term built with the draw (``ambient``)
V-BG      the drawn room, and only it, composed on the stage (``room``)
V-SC      the added / swapped scenery built with its planned asset, scale and pose (scene rows)
B-HOBJ    the main's engine mass = min(baseline x scale, clip) (``hidden_physics``; re-measured); joints read back
VB-POSE   the main built at its planned pose (``authored_position_error_m`` / orientation)
VB-MOBJ   the main built at its planned size (scale / primitive extent errors)
VSB-NOBJ  the main built from its planned model, and the instruction
SB-NOUN   the planned main bound by the scorer, and the instruction
SB-VRB    the planned task type and target bound by the scorer, and the instruction
S-*       only the instruction changes (the plan diff) and the runtime prompt equals it
========  ====================================================================================================

``compare`` takes two matrices of the same cells (e.g. 610566fc against v19's a57b989) and reports, per common
cell, whether the plans are byte-equal and the largest change of the numeric read-back (camera poses and
intrinsics, objects' reset centres, the main's mass, dome intensities). A change above :data:`DRIFT_TOL` is a
finding: stop and ask before widening the slice (A-R36).

``frames`` writes the R4.6 gallery page: per (task, setting) the first and last policy frames of the newest matrix
that has them (``--frames`` cells write ``images/first_<camera>.jpg``; earlier cells only the last frames),
labelled with the matrix's commit; the cells no matrix covers are listed, not hidden.
"""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

import numpy as np

#: Tolerances of the re-measured read-back (the twin cell asserts the same quantities on the GPU).
VIEW_POSE_M, VIEW_QUAT = 1e-4, 1e-4
MASS_RTOL = 1e-6
AUTHORED_POSE_M, AUTHORED_ORIENTATION, SCALE_RTOL = 1e-4, 1e-4, 1e-6
#: Largest change against a reference matrix of the same cells that is still "the same" (compare).
DRIFT_TOL = dict(camera_position_m=1e-4, camera_quat=1e-4, intrinsics_px=1e-3, reset_centre_m=2e-3, mass_rel=1e-6,
                 dome_intensity_rel=1e-6)
SEMANTIC = ("S-AFF", "S-INT", "S-LANG", "S-MO", "S-PROP")
COMMON_CHECKS = ("saved_plan", "finite_images", "instruction", "task_binding", "scene_objects")


def _main_row(result, plan):
    main = next(o for o in plan["objects"] if o["role"] == "main")
    return main, next((r for r in result.get("scene", []) if r["name"] == main["name"]), None)


def _row_problems(row, what):
    problems = []
    if row is None:
        return [f"{what}: no scene row"]
    if not row.get("prim") or not row.get("identity_ok"):
        problems.append(f"{what}: not built from its planned asset")
    if (row.get("authored_position_error_m") or 0) > AUTHORED_POSE_M:
        problems.append(f"{what}: built {row['authored_position_error_m']:.2e} m from its planned pose")
    if (row.get("authored_orientation_error") or 0) > AUTHORED_ORIENTATION:
        problems.append(f"{what}: built off its planned orientation")
    if (row.get("scale_error") or 0) > SCALE_RTOL or (row.get("primitive_extent_error_m") or 0) > AUTHORED_POSE_M:
        problems.append(f"{what}: built off its planned size")
    return problems


def check_default(result, plan):
    changed = result.get("plan_effect", {}).get("changed")
    return [] if changed == [] else [f"Default plan changes {changed}"]


def check_view(result, plan):
    if not result.get("checks", {}).get("view_pose"):
        return ["no external_0 pose read-back"]
    camera = next(c for c in plan["cameras"] if c["name"] == "external_0")
    seen = result["cameras"]["external_0"]
    dp = float(np.abs(np.asarray(seen["position"][0]) - camera["position"]).max())
    dq = 1 - abs(float(np.dot(seen["orientation"][0], camera["orientation"])))
    return ([f"external_0 {dp:.2e} m from its planned position"] if dp > VIEW_POSE_M else []) + \
           ([f"external_0 orientation off by {dq:.2e}"] if dq > VIEW_QUAT else [])


def check_light(result, plan):
    lights = result.get("lights") or []
    if not result.get("checks", {}).get("light_draw") or not lights:
        return ["no dome read-back"]
    draw = plan["extras"]["light"]
    problems = [f"{row['path']}: intensity {row['intensity']} != {row['expected']}" for row in lights
                if abs(row["intensity"] - row["expected"]) > MASS_RTOL * abs(row["expected"])]
    problems += [f"{row['path']}: colour {row['color']} != {draw['color']}" for row in lights
                 if np.abs(np.asarray(row["color"]) - draw["color"]).max() > 2e-5]
    if result.get("runtime", {}).get("renderer") == "ovrtx" and "ambient" not in result:
        problems.append("OVRTX ambient term not read back")
    return problems


def check_room(result, plan):
    room = result.get("room") or {}
    if not result.get("checks", {}).get("room") or room.get("background") != plan["extras"]["background"]:
        return [f"room read-back {room.get('background')} != planned {plan['extras']['background']}"]
    return []


def check_image_aug(result, plan):
    return [] if result.get("checks", {}).get("image_aug") == plan["image_aug"] else ["no image-op read-back"]


def check_scenery(result, plan):
    added = set(result.get("plan_effect", {}).get("detail", {}).get("objects_added") or []) | set(
        result.get("plan_effect", {}).get("detail", {}).get("objects_swapped") or [])
    rows = {r["name"]: r for r in result.get("scene", [])}
    problems = []
    for o in plan["objects"]:
        if o["role"] in ("distractor", "immutable", "surface") or o["name"] in added:
            problems += _row_problems(rows.get(o["name"]), o["name"])
    return problems


def check_hidden_physics(result, plan):
    evidence = result.get("hidden_physics")
    if not result.get("checks", {}).get("native_mass") or not evidence:
        return ["no engine mass read-back"]
    main, _ = _main_row(result, plan)
    factors = main["physics"]
    expected = np.minimum(np.asarray(evidence["baseline_mass"], float) * float(factors["mass_scale"]),
                          float(factors["mass_clip_kg"]))
    actual = np.sort(np.asarray(evidence["native_mass"], float))
    if actual.shape != expected.shape or np.any(np.abs(actual - np.sort(expected)) > MASS_RTOL * np.abs(expected) + 1e-9):
        return [f"engine mass {actual.tolist()} != {np.sort(expected).tolist()}"]
    if main.get("articulation") and not evidence.get("joints"):
        return ["articulated main without a joint read-back"]
    return []


def check_main_built(result, plan):
    main, row = _main_row(result, plan)
    return _row_problems(row, f"main {main['name']}")


def check_binding(result, plan):
    target = next((o["name"] for o in plan["objects"] if o["role"] == "target"), None)
    main, _ = _main_row(result, plan)
    want = dict(task_type=plan["task_type"], main=main["name"], target=target)
    got = result.get("task_binding") or {}
    return [] if all(got.get(k) == v for k, v in want.items()) else [f"scorer binds {got}, plan {want}"]


def check_semantic(result, plan):
    changed = result.get("plan_effect", {}).get("changed")
    problems = [] if changed == ["instruction"] else [f"semantic plan changes {changed}"]
    if result.get("prompt") != plan["instruction"]:
        problems.append("runtime prompt differs from the plan's instruction")
    return problems


READBACK = {
    "Default": (check_default,), "V-AUG": (check_image_aug,), "V-VIEW": (check_view,), "V-LIGHT": (check_light,),
    "V-BG": (check_room,), "V-SC": (check_scenery,), "B-HOBJ": (check_hidden_physics,),
    "VB-POSE": (check_main_built,), "VB-MOBJ": (check_main_built,), "VSB-NOBJ": (check_main_built, check_binding),
    "SB-NOUN": (check_main_built, check_binding), "SB-VRB": (check_binding,),
    **{kind: (check_semantic,) for kind in SEMANTIC},
}


def cell_readback(result: dict, payload: dict) -> dict:
    """One cell's R4.1 verdict: ``applied`` (bool), ``problems`` and the evidence names it rests on."""
    kind = result.get("kind") or payload["kind"]
    plan = payload["plan"]["env_specs"][0]
    problems = []
    if not result.get("complete") or result.get("status") in (None, "error", "timeout", "running", "inconclusive"):
        problems.append(f"cell {result.get('status')}: {result.get('reason')}")
    else:
        checks = result.get("checks", {})
        problems += [f"common check {name} missing or false" for name in COMMON_CHECKS if not checks.get(name)]
        if kind != "Default" and not checks.get("plan_effect"):
            problems.append("the plan does not change the field its setting owns")
        for check in READBACK[kind]:
            problems += check(result, plan)
    return dict(key=result.get("key") or payload["key"], task=payload["task"], kind=kind, seed=payload["seed"],
                status=result.get("status"), applied=not problems, problems=problems,
                evidence=[c.__name__ for c in READBACK[kind]])


def cells(matrix) -> list:
    "(result, payload, cell dir) of every executed cell of a matrix output."
    out = []
    for path in sorted(Path(matrix).glob("*/*/*/seed_*/result.json")):
        inp = path.with_name("input.json")
        if inp.exists():
            out.append((json.loads(path.read_text()), json.loads(inp.read_text()), path.parent))
    return out


def table(matrices) -> list:
    rows = []
    for matrix in matrices:
        commit = (json.loads((Path(matrix) / "manifest.json").read_text())["source"].get("commit") or "")[:8]
        preset = json.loads((Path(matrix) / "manifest.json").read_text())["preset"]
        for result, payload, _ in cells(matrix):
            rows.append(dict(cell_readback(result, payload), commit=commit, preset=preset))
    return rows


def readback_numbers(result) -> dict:
    "The numeric read-back of one cell, for compare."
    out = {}
    for name, cam in (result.get("cameras") or {}).items():
        out[f"camera:{name}"] = (np.asarray(cam["position"][0], float), np.asarray(cam["orientation"][0], float),
                                 np.asarray(cam["intrinsics"][0], float))
    for row in result.get("scene") or []:
        if row.get("reset_lower") is not None:
            out[f"centre:{row['name']}"] = (np.asarray(row["reset_lower"]) + np.asarray(row["reset_upper"])) / 2
    if result.get("hidden_physics"):
        out["mass"] = np.sort(np.asarray(result["hidden_physics"]["native_mass"], float))
    for row in result.get("lights") or []:
        out[f"dome:{row['path']}"] = float(row["intensity"])
    return out


def compare(new, reference) -> list:
    "Per cell both matrices ran: plan equality, status pair and the largest change per read-back quantity."
    ref = {payload["key"]: (result, payload) for result, payload, _ in cells(reference)}
    rows = []
    for result, payload, _ in cells(new):
        if payload["key"] not in ref:
            continue
        old, old_payload = ref[payload["key"]]
        a, b = readback_numbers(result), readback_numbers(old)
        drift = dict(camera_position_m=0.0, camera_quat=0.0, intrinsics_px=0.0, reset_centre_m=0.0, mass_rel=0.0,
                     dome_intensity_rel=0.0)
        missing = sorted(set(a) ^ set(b))
        for key in set(a) & set(b):
            if key.startswith("camera:"):
                drift["camera_position_m"] = max(drift["camera_position_m"], float(np.abs(a[key][0] - b[key][0]).max()))
                drift["camera_quat"] = max(drift["camera_quat"], 1 - abs(float(np.dot(a[key][1], b[key][1]))))
                drift["intrinsics_px"] = max(drift["intrinsics_px"], float(np.abs(a[key][2] - b[key][2]).max()))
            elif key.startswith("centre:"):
                drift["reset_centre_m"] = max(drift["reset_centre_m"], float(np.abs(a[key] - b[key]).max()))
            elif key == "mass" and a[key].shape == b[key].shape:
                drift["mass_rel"] = float(np.max(np.abs(a[key] - b[key]) / np.maximum(np.abs(b[key]), 1e-12)))
            elif key.startswith("dome:"):
                drift["dome_intensity_rel"] = max(drift["dome_intensity_rel"], abs(a[key] - b[key]) / max(abs(b[key]), 1e-12))
        beyond = sorted(k for k, v in drift.items() if v > DRIFT_TOL[k])
        rows.append(dict(key=payload["key"], plan_equal=payload["plan_sha256"] == old_payload["plan_sha256"],
                         status=[result.get("status"), old.get("status")], drift=drift, beyond=beyond,
                         missing=missing, same=not beyond and payload["plan_sha256"] == old_payload["plan_sha256"]))
    return rows


def frames_page(out, matrices) -> dict:
    """The R4.6 page: per (task, setting) the frames of the first matrix in ``matrices`` (newest first) that ran the
    cell; images are linked by relative path. Returns {shown: n, missing: [task:kind, ...]}."""
    from tooling.gallery.cells import kinds, tasks

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    found = {}
    for matrix in matrices:
        commit = (json.loads((Path(matrix) / "manifest.json").read_text())["source"].get("commit") or "")[:8]
        preset = json.loads((Path(matrix) / "manifest.json").read_text())["preset"]
        for result, payload, cell_dir in cells(matrix):
            key = (payload["task"], payload["kind"], preset)
            if key in found or payload["robot"] != "DROID":
                continue
            images = [(i["camera"], "first", i["path"]) for i in result.get("first_images") or []]
            images += [(i["camera"], "last", i["path"]) for i in result.get("images") or []]
            if images:
                found[key] = dict(commit=commit, dir=cell_dir, images=images, status=result.get("status"))
    active, presets = tasks(parked=())[0], sorted({k[2] for k in found}) or ["physx"]
    missing, parts = [], ["<!doctype html><meta charset=utf-8><title>R4.6 gallery</title>",
                          "<style>body{font:13px sans-serif;margin:16px}img{width:240px;margin:2px}"
                          "td{vertical-align:top;padding:4px;border-bottom:1px solid #ccc}</style>",
                          "<h1>R4.6 gallery: first / last policy frames per cell</h1>"]
    for preset in presets:
        parts.append(f"<h2>{html.escape(preset)}</h2><table>")
        for task in active:
            for kind in kinds():
                cell = found.get((task, kind, preset))
                if cell is None:
                    missing.append(f"{preset}/{task}:{kind}")
                    parts.append(f"<tr><td>{task}<br>{kind}</td><td><b>missing</b></td></tr>")
                    continue
                imgs = "".join(f"<figure style='display:inline-block'><img src='{html.escape(os.path.relpath(cell['dir'] / p, out))}'>"
                               f"<figcaption>{cam} {when}</figcaption></figure>" for cam, when, p in cell["images"])
                parts.append(f"<tr><td>{task}<br>{kind}<br>{cell['commit']} ({cell['status']})</td><td>{imgs}</td></tr>")
        parts.append("</table>")
    parts.append("<h2>Missing cells</h2><ul>" + "".join(f"<li>{m}</li>" for m in missing) + "</ul>")
    (out / "index.html").write_text("\n".join(parts))
    return dict(shown=len(found), missing=missing)


def _markdown(rows, columns) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(c)) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--out", nargs="+", type=Path, required=True)
    t.add_argument("--md", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("new", type=Path)
    c.add_argument("reference", type=Path)
    c.add_argument("--md", type=Path)
    f = sub.add_parser("frames")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("matrices", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "table":
        rows = table(args.out)
        bad = [r for r in rows if not r["applied"]]
        for r in bad:
            print(f"R41 {r['preset']} {r['key']}: " + "; ".join(r["problems"]))
        if args.md:
            args.md.write_text(_markdown(rows, ("commit", "preset", "task", "kind", "seed", "status", "applied",
                                                "problems")))
        print(f"R41 {'PASSED' if rows and not bad else 'FAILED'} -- {len(rows)} cells, {len(bad)} not shown applied")
        return 0 if rows and not bad else 1
    if args.cmd == "compare":
        rows = compare(args.new, args.reference)
        if args.md:
            args.md.write_text(_markdown(rows, ("key", "plan_equal", "status", "beyond", "missing", "drift")))
        differ = [r for r in rows if not r["same"]]
        for r in differ:
            print(f"R41 drift {r['key']}: plan_equal={r['plan_equal']} beyond={r['beyond']} {r['drift']}")
        print(f"R41 compare -- {len(rows)} common cells, {len(differ)} differ")
        return 0 if rows and not differ else 1
    result = frames_page(args.out, args.matrices)
    print(f"R46 page {args.out / 'index.html'}: {result['shown']} cells shown, {len(result['missing'])} missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
