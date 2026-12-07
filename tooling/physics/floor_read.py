"""A-R42.2 host read (no simulator; usd-core): each drop receiver's floor under the release footprint, from the
authored collider meshes, against the contact shell and the distance a dropped object moves in one physics step.

    uv run --with usd-core python -m tooling.physics.floor_read [--drops <drop record dirs>] [--out table.md]

Receivers: the drop series' Default ones (``drop_probe.drop_cells``) and every receiver SB-VRB draws in the
put_banana_into_box s2026 wave (the incident wave), each with the twin's main object and the orange. Per pair:

- the release footprint: the dropped object's planned footprint at the probe's drop point
  (``drop_probe.support_offsets``), taken into the receiver asset's frame (the frame its top profile is measured in:
  the SimReady package or the registry wrapper, ``tooling.placement.top_profiles.assets``) at the plan's scale;
- the floor there, by vertical rays through the asset's collision meshes as authored (a mesh collider as the mesh,
  a hull-approximated one as its hull, as ``top_profiles.surfaces`` treats them): ``floor_top`` (the highest surface
  under each footprint point; max and min over the footprint), the surface under it, and the ``thickness`` between
  them (0 when the ray meets one surface only: a single-sided sheet). Metres at the plan's scale, above the
  receiver's AABB bottom;
- the probe's floor estimate (``support_offsets``: the measured top profile) and what the planner's
  ``resting.container_top`` gives (its scale rule closes a container scaled below ``open_above_scale``: the box top);
- the collider kind and the authored contact / rest offsets of the collision prims, and the delivered offsets
  (``--drops``: the drop records' census, env 0, per engine);
- the ratio ``(thickness + shell) / (v x dt)`` at 10 / 20 / 50 / 100 mm with ``v = sqrt(2 g h)``, ``dt`` 1/120 s and
  the delivered shell (``drop_probe.shell_of``) of that engine; and, with ``--drops``, the drop table's
  pass-through count per height on that engine (re-judged on the measured floor, ``drop_summary``), so the ranking can
  be compared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.physics import drop_probe as D
from tooling.physics.thin_floor_probe import (  # noqa: F401 - the shipped rule and reading, re-exported
    floor_under,
    floor_wall_thickness,
    receiver_contact_offset,
    vertical_hits,
)

G = 9.81
DT = 1.0 / 120.0
HEIGHTS_MM = (10, 20, 50, 100)
SBVRB = ("put_banana_into_box", "SB-VRB", 16, 2026)


def ratio(thickness: float, shell: float, height_mm: float, dt: float = DT) -> float:
    "(floor thickness + shell) / (v x dt), v the speed after falling ``height_mm`` from rest (thickness: the median)."
    v = np.sqrt(2 * G * height_mm / 1000.0)
    return float((thickness + shell) / (v * dt))


def collision_meshes(usd_path: Path):
    """(triangles (T, 3, 3) metres in the default prim's frame, [(prim, approximation, authored contact / rest
    offset, vertices)]) of every enabled collision mesh: hull-approximated ones as their hull (``top_profiles``)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from realm.sim.colliders import COARSE_APPROXIMATIONS, hull_mesh
    from tooling.placement.top_profiles import _mesh_triangles

    stage = Usd.Stage.Open(str(usd_path))
    cache = UsdGeom.XformCache()
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    tris, prims = [], []
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        points, faces = _mesh_triangles(prim, cache, mpu)
        if points is None:
            continue
        attr = prim.GetAttribute("physics:approximation")
        approx = (attr.Get() if attr and attr.HasValue() else None) or "none"

        def authored(name):
            a = prim.GetAttribute(name)
            return float(a.Get()) if a and a.HasAuthoredValue() else None

        prims.append(dict(prim=str(prim.GetPath()), approximation=str(approx), vertices=len(points),
                          contact_offset=authored("physxCollision:contactOffset"),
                          rest_offset=authored("physxCollision:restOffset")))
        if approx in COARSE_APPROXIMATIONS:
            hull = hull_mesh(points)
            if hull is not None:
                tris.append(hull[0][hull[1]])
                continue
        tris.append(points[faces])
    return (np.concatenate(tris) if tris else np.zeros((0, 3, 3))), prims


def render_box(usd_path: Path):
    "(lo, hi) of the render meshes (the frame ``ObjectSpec.extent`` and the top profile are in)."
    from tooling.placement.top_profiles import surfaces

    tris = surfaces(usd_path)[0].reshape(-1, 3)
    return tris.min(0), tris.max(0)


def pairs():
    """(label, task, kind, seed, env, receiver spec, object alias, object spec) of every receiver / object pair read:
    the Default receivers on env 0 and SB-VRB s2026's receivers, one env per distinct asset."""
    out = []
    for task, receiver, alias in D.drop_cells():
        plan = D.plan_for(task)
        D.probe_plan(plan, [receiver])
        spec = plan.env_specs[0]
        out.append((f"{task} Default", task, "Default", 1234, 0, spec.object(receiver), alias,
                    spec.object(D.resolve_object(spec, alias))))
    task, kind, n, seed = SBVRB
    plan = D.plan_for(task, kind, n, seed)
    D.probe_plan(plan, ["box"])
    seen = set()
    for i, spec in enumerate(plan.env_specs):
        r = spec.object("box")
        if r.asset in seen:
            continue
        seen.add(r.asset)
        for alias in D.OBJECT_ALIASES:
            out.append((f"{task} SB-VRB s{seed} env {i}", task, kind, seed, i, r, alias,
                        spec.object(D.resolve_object(spec, alias))))
    return out


def read_pair(receiver, obj, usd_files) -> dict:
    "The floor read of one pair (module docstring), metres at plan scale above the receiver's AABB bottom."
    from realm.environments.resting import _rotation, container_top, footprint_points, profile_key

    key = profile_key(receiver)
    so = D.support_offsets(receiver, obj)
    planner_closed = container_top(receiver) is None
    rec = dict(receiver_asset=D.asset_label(receiver), profile_key=key, scale=[round(v, 4) for v in receiver.scale],
               probe_floor_max=so["floor_max"], probe_floor_min=so["floor_min"], container=so["container"],
               closed_by_ladder=so.get("closed_by_ladder"),
               planner_floor=(receiver.height if planner_closed else so["floor_max"]), height=receiver.height)
    if receiver.kind == "primitive":
        rec.update(collider="primitive box (solid)", thickness_min=receiver.height, thickness_median=receiver.height,
                   floor_top_max=receiver.height, floor_top_min=receiver.height, rule_floor=receiver.height,
                   rule_wall=None, rule_thickness=receiver.height, rule_offset=None)
        return rec
    usd = usd_files.get(key)
    if usd is None or not Path(usd[0]).exists():
        rec["error"] = f"no USD for {key}"
        return rec
    tris, prims = collision_meshes(Path(usd[0]))
    lo, hi = render_box(Path(usd[0]))
    rec.update(usd=str(usd[0]).split("/assets/")[-1], collider=sorted({p["approximation"] for p in prims}),
               collision_prims=len(prims), vertices=sum(p["vertices"] for p in prims),
               authored_contact_offset=sorted({p["contact_offset"] for p in prims if p["contact_offset"] is not None})
               or "unauthored",
               authored_rest_offset=sorted({p["rest_offset"] for p in prims if p["rest_offset"] is not None})
               or "unauthored")
    if not len(tris):
        rec["error"] = "no collision mesh"
        return rec
    from realm.environments.resting import registry_axes

    if tuple(registry_axes(receiver)) != (0, 1, 2):
        rec["error"] = f"registry axes {registry_axes(receiver)}: not read (the wrapper turns the source axes)"
        return rec
    scale = np.asarray(receiver.scale, float)
    # the collider triangles at the plan's pose: scaled about the render box centre, turned by the orientation;
    # heights above the turned triangles' bottom (the receiver's AABB bottom up to the render / collider gap)
    rot = _rotation(receiver.orientation)
    tz = ((tris - (lo + hi) / 2) * scale) @ rot.T
    render = ((np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
               - (lo + hi) / 2) * scale) @ rot.T
    tz[..., 2] -= render[:, 2].min()
    moved = obj.__class__(**{**obj.__dict__})
    centre = np.asarray(receiver.position[:2], float) + np.asarray(so["offset_xy"], float)
    moved.position = [float(centre[0]), float(centre[1]), obj.position[2]]
    local = footprint_points(moved) - np.asarray(receiver.position[:2], float)              # env axes, from its centre
    hint = so["floor_max"] if so["container"] else None
    f = floor_under(vertical_hits(tz, local), hint)
    fw = floor_wall_thickness(tz)                  # the rule's reading: central floor and walls of the posed collider
    rec.update(rule_floor=fw["floor"], rule_wall=fw["wall"], rule_thickness=fw["thickness"],
               rule_offset=receiver_contact_offset(fw["thickness"], DT))
    rec.update(f)
    return rec


def _asset(kind, label):
    """The receiver asset a lookup keys on: none for Default (one receiver per name; PhysX records of 13d73af3 label
    a shipped package ``simready_usd``), the asset where the kind draws one per env (SB-VRB)."""
    return None if kind == "Default" else label


def delivered(drop_dirs):
    "{(engine, task, kind, receiver asset, object name): (census receiver, census object)} from drop records (env 0)."
    from tooling.physics.drop_summary import load

    out = {}
    for rec in load(drop_dirs):
        census = rec.get("census") or {}
        assets = {}
        for row in rec.get("rows", []):
            for env in row.get("envs", [])[:1]:
                assets[row["receiver"]] = env["receiver_asset"]
        for r in rec.get("receivers", []):
            for obj in (rec.get("objects") or {}).values():
                if r in census and obj in census:
                    out[(rec["preset"], rec["task"], rec["kind"], r, _asset(rec["kind"], assets.get(r)), obj)] = (
                        census[r], census[obj])
    return out


def outcomes(drop_dirs):
    "{(engine, task, kind, receiver asset, object name, height mm): (pass-through, envs)} at rest, measured floor."
    from tooling.physics.drop_summary import groups, load

    out = {}
    for g in groups(load(drop_dirs)):
        if g.get("speed_mps") == 0.0 and g.get("toggle") == "shipped" and "error" not in g:
            out[(g["preset"], g["task"], g["kind"], g["receiver"], _asset(g["kind"], g["receiver_asset"]), g["object"],
                 g["height_mm"])] = (
                g["pass_through"], g["envs"], g["ejected"])
    return out


#: PhysX's contact offset of an unauthored shipped collider as delivered (census: the SB-VRB tray and big plate, the
#: banana 1.36 mm, the orange 1.43 mm); rest offset 0. The pool read assumes it where no census row exists.
UNAUTHORED_CONTACT_M = 0.00136
OBJECT_CONTACT_M = {"banana": 0.00136, "orange": 0.00143}


def physx_usd(spec, usd_files=None):
    """The USD PhysX spawns for ``spec`` (the SimReady package, also behind a registry row), or None (a registry
    wrapper without a package: its colliders are the collider ladder's, decided at spawn)."""
    from realm.assets.registry import registry
    from realm.assets.shipped import package_usd

    if spec.kind == "simready":
        hit = (usd_files or {}).get(spec.asset)
        return Path(hit[0]) if hit else package_usd(spec.asset)[0]
    key = D.registry_key(spec)
    pkg = registry().get(key, {}).get("package") if key else None
    if not pkg:
        return None
    hit = (usd_files or {}).get(pkg)           # the host asset root (top_profiles.assets), not the container's
    return Path(hit[0]) if hit else package_usd(pkg)[0]


def pool_pairs():
    """(source, relation, receiver spec, object alias, object spec): every receiver SB-VRB can draw (the catalogue
    entries ``sb_vrb._sample_receiver`` filters, both relations, as ``spec_from_entry`` sizes and turns them), and
    every non-surface object of the ten twins' Default plans with a measured top profile (a container a policy can
    release into), each with put_banana_into_box's banana and orange (the twin's main and orange for twin objects)."""
    from realm.assets.catalog import RECEIVER_NATIVE_CEILING
    from realm.config.shared import RECEIVER_MAX_DIM
    from realm.environments.object_specs import spec_from_entry
    from realm.environments.perturbations.object_sampling import candidates
    from realm.environments.perturbations.receivers import allowed, support_orientation
    from realm.environments.planner import default_catalog

    plan = D.plan_for("put_banana_into_box")
    D.probe_plan(plan, ["box"])
    base = plan.env_specs[0]
    objs = {a: base.object(D.resolve_object(base, a)) for a in D.OBJECT_ALIASES}
    out = []
    for entry in candidates(default_catalog()):
        if entry.extent is None or max(entry.extent) > RECEIVER_NATIVE_CEILING:
            continue
        for relation in ("inside", "on"):
            if not allowed(entry.package, entry.category, relation, max_dim=max(entry.extent)):
                continue
            r = spec_from_entry("receiver", "target", entry, [0.5, 0.0, 0.85], support_orientation(entry, relation),
                                maximum_dim=RECEIVER_MAX_DIM)
            r.rest_bottom_at(0.8)
            for alias, o in objs.items():
                out.append((f"SB-VRB pool ({relation})", relation, r, alias, o))
    seen = {(t, n) for t, n, _ in D.drop_cells()}
    for task in D.TWIN_TASKS:
        spec = D.plan_for(task).env_specs[0]
        for o in spec.objects:
            if o.role == "surface" or (task, o.name) in seen or D.measured_top(o)[0] is None:
                continue
            p2 = D.plan_for(task)
            try:
                D.probe_plan(p2, [o.name])
            except Exception:  # noqa: BLE001 - no free spot to clear it: read it as planned
                p2 = D.plan_for(task)
            s2 = p2.env_specs[0]
            for alias in D.OBJECT_ALIASES:
                try:
                    x = s2.object(D.resolve_object(s2, alias))
                except KeyError:
                    x = objs[alias]
                if x.name != o.name:
                    out.append((f"{task} Default ({o.role})", "inside", s2.object(o.name), alias, x))
    return out


def pool_read(usd_files) -> list:
    "The floor read of every :func:`pool_pairs` pair, with the PhysX-delivered collider kind and an assumed shell."
    from tooling.physics.drop_probe import fits

    rows, kinds = [], {}
    for source, relation, r, alias, o in pool_pairs():
        rec = read_pair(r, o, usd_files)
        usd = physx_usd(r, usd_files)
        if usd is not None and str(usd) not in kinds:
            try:
                kinds[str(usd)] = sorted({p["approximation"] for p in collision_meshes(Path(usd))[1]})
            except Exception as exc:  # noqa: BLE001
                kinds[str(usd)] = [f"error: {exc}"]
        rec.update(source=source, relation=relation, object=o.name, alias=alias, fit=fits(r, o),
                   physx_kind=kinds.get(str(usd)) if usd is not None else ["primitive" if r.kind == "primitive"
                                                                           else "collider ladder (wrapper)"])
        auth = rec.get("authored_contact_offset")
        cr = max(auth) if isinstance(auth, list) and auth else UNAUTHORED_CONTACT_M
        rest = rec.get("authored_rest_offset")
        rr = max(rest) if isinstance(rest, list) and rest else 0.0
        shell = cr + OBJECT_CONTACT_M.get(alias if alias != "main" else "banana", UNAUTHORED_CONTACT_M) + rr
        rec["assumed_physx_shell"] = shell
        th = rec.get("thickness_median")
        for h in HEIGHTS_MM:
            rec[f"ratio_{h}"] = None if th is None else ratio(th, shell, h)
        rows.append(rec)
    return rows


def pool_table(rows) -> str:
    head = ("| source | receiver (asset, scale) | object | fits | PhysX collider | floor true max / min mm | "
            "thickness min / median mm | assumed PhysX shell mm | ratio 10 / 20 / 50 / 100 | rule: floor / wall / "
            "thickness mm | rule contact offset mm |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in sorted(rows, key=lambda x: (x.get("thickness_median") is None, x.get("thickness_median") or 0)):
        ratios = " / ".join("-" if r.get(f"ratio_{h}") is None else f"{r[f'ratio_{h}']:.2f}" for h in HEIGHTS_MM)
        lines.append(f"| {r['source']} | {r['receiver_asset']} ({r['scale'][0]:g}) | {r['object']} | {r['fit']} | "
                     f"{r.get('physx_kind')} | {_mm(r.get('floor_top_max'))} / {_mm(r.get('floor_top_min'))} | "
                     f"{_mm(r.get('thickness_min'))} / {_mm(r.get('thickness_median'))} | "
                     f"{_mm(r['assumed_physx_shell'])} | {ratios} | {_mm(r.get('rule_floor'))} / "
                     f"{_mm(r.get('rule_wall'))} / {_mm(r.get('rule_thickness'))} | {_mm(r.get('rule_offset'))} |"
                     + (f" {r['error']}" if r.get("error") else ""))
    return "\n".join(lines)


def main(argv=None):
    from tooling.placement.top_profiles import assets

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drops", nargs="*", default=[], help="drop record dirs: delivered offsets and outcomes")
    parser.add_argument("--out", default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument("--pool", action="store_true",
                        help="instead: every receiver SB-VRB can draw and every container of the ten twins (no drops)")
    args = parser.parse_args(argv)
    usd_files = assets()
    if args.pool:
        rows = pool_read(usd_files)
        text = pool_table(rows)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n")
        if args.json:
            Path(args.json).write_text(json.dumps(rows, indent=1, default=str))
        return
    census = delivered(args.drops) if args.drops else {}
    seen = outcomes(args.drops) if args.drops else {}
    rows = []
    for label, task, kind, seed, env, receiver, alias, obj in pairs():
        r = read_pair(receiver, obj, usd_files)
        r.update(cell=label, task=task, kind=kind, env=env, receiver=receiver.name, object=obj.name, alias=alias,
                 object_asset=D.asset_label(obj))
        for engine in ("physx", "newton"):
            c = census.get((engine, task, kind, receiver.name, _asset(kind, r["receiver_asset"]), obj.name))
            shell = D.shell_of(*c) if c else dict(shell=None, parts=None)
            r[f"{engine}_shell"] = shell["shell"]
            r[f"{engine}_offsets"] = shell.get("parts")
            if c:
                r[f"{engine}_collider"] = c[0].get("collider")
            th = r.get("thickness_median")
            for h in HEIGHTS_MM:
                r[f"{engine}_ratio_{h}"] = (None if th is None or shell["shell"] is None
                                            else ratio(th, shell["shell"], h))
                o = seen.get((engine, task, kind, receiver.name, _asset(kind, r["receiver_asset"]), obj.name, float(h)))
                r[f"{engine}_pass_{h}"] = None if o is None else f"{o[0]}/{o[1]}" + (f" ej{o[2]}" if o[2] else "")
        rows.append(r)
    text = table(rows)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1, default=str))


def _mm(v):
    return "-" if v is None else f"{v * 1000:.1f}"


def table(rows) -> str:
    head = ("| cell | receiver (asset, scale) | object | collider (authored) | floor: probe max / min, planner, "
            "true top max / min mm | thickness min / median mm | single-surface pts | authored contact / rest | "
            "engine | delivered offsets cR cX rR rX mm | shell mm | ratio 10 / 20 / 50 / 100 | pass-through 10 / 20 / "
            "50 / 100 |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        for engine in ("physx", "newton"):
            parts = r.get(f"{engine}_offsets")
            offs = "-" if not parts else " ".join("-" if p is None else f"{p * 1000:.2f}" for p in parts)
            ratios = " / ".join("-" if r.get(f"{engine}_ratio_{h}") is None else f"{r[f'{engine}_ratio_{h}']:.2f}"
                                for h in HEIGHTS_MM)
            passes = " / ".join(r.get(f"{engine}_pass_{h}") or "-" for h in HEIGHTS_MM)
            floor = (f"{_mm(r['probe_floor_max'])} / {_mm(r['probe_floor_min'])}, {_mm(r['planner_floor'])}, "
                     f"{_mm(r.get('floor_top_max'))} / {_mm(r.get('floor_top_min'))}")
            lines.append(
                f"| {r['cell']} | {r['receiver']} ({r['receiver_asset']}, {r['scale'][0]:g}) | {r['object']} | "
                f"{r.get('collider')} | {floor} | {_mm(r.get('thickness_min'))} / {_mm(r.get('thickness_median'))} | "
                f"{r.get('single_surface_points', '-')} / {r.get('points', '-')} | "
                f"{r.get('authored_contact_offset', '-')} / {r.get('authored_rest_offset', '-')} | {engine} "
                f"{r.get(engine + '_collider') or ''} | {offs} | {_mm(r.get(engine + '_shell'))} | {ratios} | "
                f"{passes} |" + (f" error: {r['error']}" if r.get("error") else ""))
    return "\n".join(lines)


if __name__ == "__main__":
    main()
