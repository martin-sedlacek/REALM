"""Host: how far each convex piece of the cabinet carcass reaches in front of each drawer's front face, and whether
the handle approach volume (``collider_authoring.approach_box``: where the fingers go for a pinch or a push, the
R1.4 reference's approach included) clears every piece by the contact margin.

    uv run python -m tooling.physics.carcass_overhang tmp/r15/cabinet_physx_vhacd_approx.json [--drawer NAME] \
        [--margin 0.005] [--json out.json]

Input: a ``collider_authoring newton`` / ``bays --physx-approx`` result (bodies -> shapes with ``points``, the cabinet
file's frame: x across the front, y up, z out of the drawers). Its pieces are what that file holds: Newton's own
pieces, or the host V-HACD approximation of PhysX's (same library and settings, not PhysX's cooked build: the GPU
``drawer_probe --contact_rows --contact_bodies all`` header records the cooked pieces when PhysX returns them).

Per drawer and piece: the overhang (m) is the largest z of the piece inside the drawer front's footprint (its x / y
span) less the front face's z; > 0 is in front of the face. The approach clearance is the signed distance from the
piece to the approach volume (< 0: overlap). Nothing is changed; no collider is proposed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tooling.physics import contact_geometry as cg

#: PhysX contact offsets of the pair (m): the robot's links (realm.robots.robot_cfg ROBOT_CONTACT_OFFSET 0.001) and an
#: object collider (realm.sim.assets CONTACT_OFFSET 0.004).
PAIR_MARGIN_M = 0.005


def clipped_max_z(piece, lo_xy, hi_xy):
    """The largest z of the convex hull of ``piece`` inside the vertical prism x in [lo, hi], y in [lo, hi]
    (None when the hull misses the prism): the halfspace intersection's vertices."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull

    hs = ConvexHull(np.asarray(piece, float)).equations
    box = np.array([[-1, 0, 0, lo_xy[0]], [1, 0, 0, -hi_xy[0]], [0, -1, 0, lo_xy[1]], [0, 1, 0, -hi_xy[1]]], float)
    a = np.vstack([hs, box])
    lp = linprog([0, 0, -1], A_ub=a[:, :3], b_ub=-a[:, 3], bounds=[(None, None)] * 3)
    return float(lp.x[2]) if lp.success else None


def overhangs(result: dict, carcass: str = "base_link", margin: float = PAIR_MARGIN_M) -> dict:
    "Per drawer of ``result``: every piece's overhang in front of its face and its clearance to the approach volume."
    from tooling.physics.collider_authoring import approach_box

    bodies = result["bodies"]
    key = next(k for k in bodies if k.endswith("/" + carcass))
    pieces = [np.asarray(s["points"], float) for s in bodies[key] if s.get("points")]
    hulls = [cg.convex_shape(p) for p in pieces]
    out = dict(pieces=len(pieces), source=result.get("decomposition", "newton"), margin_m=margin, drawers={})
    for name in sorted(k for k in bodies if k != key and any(s.get("points") for s in bodies[k])):
        boxes = [np.asarray(s["points"], float) for s in bodies[name] if s.get("points")]
        plate = min(boxes, key=lambda b: np.ptp(b[:, 2]) / max(np.ptp(b[:, 0]) * np.ptp(b[:, 1]), 1e-9))
        face_z, lo, hi = float(plate[:, 2].max()), plate.min(0)[:2], plate.max(0)[:2]
        approach = cg.convex_shape(approach_box(boxes))
        rows = []
        for k, (p, h) in enumerate(zip(pieces, hulls)):
            z = clipped_max_z(p, lo, hi)
            clearance, _ = cg.signed_distance(cg.posed(h, np.eye(3), np.zeros(3)),
                                              cg.posed(approach, np.eye(3), np.zeros(3)), refine_m=0.05)
            rows.append(dict(piece=k, overhang_m=None if z is None else round(z - face_z, 5),
                             approach_clearance_m=round(clearance, 5)))
        worst = min(rows, key=lambda r: r["approach_clearance_m"])
        over = [r for r in rows if r["overhang_m"] is not None and r["overhang_m"] > 0]
        out["drawers"][name.rsplit("/", 1)[-1]] = dict(
            face_z=round(face_z, 5), max_overhang_m=max((r["overhang_m"] for r in over), default=0.0),
            pieces_in_front=sorted(over, key=lambda r: -r["overhang_m"]),
            approach_min_clearance_m=worst["approach_clearance_m"], approach_worst_piece=worst["piece"],
            approach_passes=bool(worst["approach_clearance_m"] >= margin))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result", help="collider_authoring JSON with the carcass pieces' points")
    parser.add_argument("--drawer", default=None, help="only this drawer body (e.g. drawer_blender_cut_00)")
    parser.add_argument("--margin", type=float, default=PAIR_MARGIN_M)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    out = overhangs(json.loads(Path(args.result).read_text()), margin=args.margin)
    print(f"{out['pieces']} pieces ({out['source']}), margin {args.margin * 1e3:.1f} mm")
    for name, d in out["drawers"].items():
        if args.drawer and name != args.drawer:
            continue
        front = ", ".join(f"#{r['piece']} {r['overhang_m'] * 1e3:+.1f}" for r in d["pieces_in_front"][:6]) or "none"
        print(f"  {name}: max overhang {d['max_overhang_m'] * 1e3:+.1f} mm (pieces in front, mm: {front}); approach "
              f"clearance {d['approach_min_clearance_m'] * 1e3:+.1f} mm (piece #{d['approach_worst_piece']}) -> "
              f"{'passes' if d['approach_passes'] else 'FAILS'} the margin")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
