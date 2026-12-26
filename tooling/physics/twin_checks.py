"""Host-testable rules that decide whether a saved perturbation plan took effect in a twin cell (numpy only).

Every rule is driven by the plan diff against the same task's unperturbed plan; nothing names an object, task or scene.
"""
from __future__ import annotations

import numpy as np

from realm.environments import view_rules
from tooling.physics.twin_engines import under

SEMANTIC = ("S-PROP", "S-LANG", "S-MO", "S-AFF", "S-INT")
#: Roles whose planned pose defines the task; a displaced one is reviewed, never passed.
TASK_ROLES = ("main", "target")
#: Checks every cell needs, and the ones a setting adds. validate_result requires all of them.
COMMON_CHECKS = ("saved_plan", "finite_images", "plan_effect", "instruction", "task_binding",
                 "scene_objects", "task_visible")
KIND_CHECKS = {"V-VIEW": "view_pose", "B-HOBJ": "native_mass", "V-LIGHT": "light_draw",
               "V-BG": "room", "V-AUG": "image_aug"}
#: Settle tolerance of a task object against its planned AABB centre (5 cm reset drop included).
DISPLACED_XY_M = 0.05
DISPLACED_Z_M = 0.03
#: Base width over height below which a standing shape tips within 15 degrees of upright (tan 15).
SLENDER_RATIO = 0.268
#: Tolerances of a delivered object against its authored pose, its planned scale and a primitive's extent.
AUTHORED_POSE_M = 1e-4
AUTHORED_ORIENTATION = 1e-5
SCALE_RTOL = 1e-4
PRIMITIVE_EXTENT_M = 1e-3
#: A tipped slender object rests below this share of its planned height.
TIPPED_HEIGHT_FRACTION = 0.75
#: Plans round poses: two planned poses within this differ only by serialisation.
PLAN_POSE_ATOL = 1e-9
#: sRGB luminance weights; a light draw is expected to change image brightness by scale x luma(colour).
LUMA = (0.2126, 0.7152, 0.0722)
LIGHT_EFFECT_MARGIN = 0.05
#: Share of a V-VIEW-placed camera's image that may be nearer than 0.10 m (more: the camera is in a body).
#: Wrist cameras are exempt: DROID's sees its gripper over 10 % of the frame.
NEAR_FIELD_LIMIT = 0.10
#: Speed (m/s) above which a body the plan holds fixed is integrated as free (one 480 Hz gravity step reads 0.02).
FIXED_BODY_SPEED_MPS = 1.0e-3


def required_checks(kind):
    return COMMON_CHECKS + ((KIND_CHECKS[kind],) if kind in KIND_CHECKS else ())


def _identity(obj):
    return obj.get("kind"), obj.get("asset"), obj.get("usd_path"), obj.get("primitive")


def _pose_differs(a, b):
    # Plans store rounded, not exactly unit, quaternions: compare components, not a dot product with 1.
    p, q = np.asarray(a["orientation"], float), np.asarray(b["orientation"], float)
    return (not np.allclose(a["position"], b["position"], rtol=0, atol=PLAN_POSE_ATOL)
            or not (np.allclose(p, q, rtol=0, atol=PLAN_POSE_ATOL) or np.allclose(p, -q, rtol=0, atol=PLAN_POSE_ATOL)))


def _role(spec, role):
    return next((o for o in spec["objects"] if o["role"] == role), None)


def plan_effect(kind, base, cell):
    """What the saved plan ``cell`` changes against ``base`` (EnvSpec dicts) and whether it is its setting's change.

    Returns ``dict(applied, changed, detail)``; a draw that reproduces the unperturbed plan is not applied.
    """
    old, new = {o["name"]: o for o in base["objects"]}, {o["name"]: o for o in cell["objects"]}
    main, new_main = _role(base, "main"), _role(cell, "main")
    target, new_target = _role(base, "target"), _role(cell, "target")
    shared = sorted(set(old) & set(new))
    facts = dict(
        instruction=base["instruction"] != cell["instruction"],
        task_type=base["task_type"] != cell["task_type"],
        main_name=main["name"] != new_main["name"],
        # drawer SB-NOUN keeps the cabinet and re-points the scored joint (perturbations/sb_noun.py)
        main_joint=(main.get("articulation") or {}).get("joint") != (new_main.get("articulation") or {}).get("joint"),
        main_asset=_identity(main) != _identity(new_main),
        main_pose=_pose_differs(main, new_main),
        main_size=main.get("bounding_box") != new_main.get("bounding_box"),
        main_physics=bool(new_main.get("physics")) and new_main.get("physics") != main.get("physics"),
        target=(target or {}).get("name") != (new_target or {}).get("name")
        or (target is not None and new_target is not None and _identity(target) != _identity(new_target)),
        objects_added=sorted(set(new) - set(old)), objects_removed=sorted(set(old) - set(new)),
        objects_swapped=[n for n in shared if _identity(old[n]) != _identity(new[n])],
        objects_moved=[n for n in shared if _pose_differs(old[n], new[n])],
        image_aug=cell.get("image_aug") is not None and cell.get("image_aug") != base.get("image_aug"),
        camera=[c["name"] for c in cell["cameras"]
                if c != next((d for d in base["cameras"] if d["name"] == c["name"]), None)],
        light=cell["extras"].get("light") is not None and cell["extras"].get("light") != base["extras"].get("light"),
        background=cell["extras"].get("background") != base["extras"].get("background"),
    )
    changed = sorted(k for k, v in facts.items() if v)
    owned = {
        "Default": not changed,
        "V-AUG": facts["image_aug"], "V-VIEW": bool(facts["camera"]), "V-LIGHT": facts["light"],
        "V-BG": facts["background"],
        "V-SC": bool(facts["objects_added"]) or any(old[n]["role"] == "distractor" for n in facts["objects_swapped"]),
        "B-HOBJ": facts["main_physics"],
        "SB-NOUN": facts["instruction"] and (facts["main_name"] or facts["main_joint"]),
        "SB-VRB": facts["instruction"] and (facts["task_type"] or facts["target"]),
        "VB-POSE": facts["main_pose"], "VB-MOBJ": facts["main_size"],
        "VSB-NOBJ": facts["main_asset"] and facts["instruction"],
    }
    for name in SEMANTIC:
        owned[name] = facts["instruction"]
    if kind not in owned:
        raise KeyError(f"no plan-effect rule for setting {kind!r}")
    return dict(applied=bool(owned[kind]), changed=changed,
                detail={k: v for k, v in facts.items() if v})


# The projection and frustum rule are the planners' (one implementation for plan time and run time).
camera_pixels, box_visibility = view_rules.camera_pixels, view_rules.box_visibility


def task_visibility(boxes, cameras, depths=None, own=()):
    """Per task object and policy camera coverage; the cell passes when some policy camera shows the main object.

    ``boxes``: {name: dict(role, lower, upper)}; ``depths``: {camera: depth image (m)} when rendered; ``own``: the robot's
    world boxes. With depth, ``view_rules.depth_visibility`` must also agree; what the robot hides counts as shown.
    """
    depths = depths or {}
    rows = []
    for name, box in boxes.items():
        for camera_name, camera in cameras.items():
            row = dict(object=name, role=box["role"], camera=camera_name,
                       **box_visibility(box["lower"], box["upper"], camera))
            row["shown"] = row["centre_in_view"]
            if depths.get(camera_name) is not None:
                row.update(view_rules.depth_visibility(box["lower"], box["upper"], camera, depths[camera_name],
                                                       own=own))
                clear = bool(row["centre_in_view"] and row["centre_unoccluded"]
                             and row["unoccluded_fraction"] >= view_rules.MIN_VISIBLE_FRACTION)
                row["behind_robot"] = bool(
                    not clear and row["centre_in_view"] and (row["centre_unoccluded"] or row["centre_behind_own"])
                    and row["unoccluded_fraction"] + row["own_fraction"] >= view_rules.MIN_VISIBLE_FRACTION)
                row["shown"] = clear or row["behind_robot"]
            rows.append(row)
    roles = [role for role in TASK_ROLES if any(r["role"] == role for r in rows)]
    seen = {role: sorted({r["camera"] for r in rows if r["role"] == role and r["shown"]}) for role in roles}
    behind = {role: sorted({r["camera"] for r in rows if r["role"] == role and r.get("behind_robot")}) for role in roles}
    return dict(rows=rows, cameras_seeing=seen, behind_robot=behind, main_visible=bool(seen.get("main")),
                rule="frustum+depth" if depths else "frustum")


def sorted_extent_error(planned, measured):
    """Largest relative mismatch of two full extents, ignoring axis order."""
    a, b = np.sort(np.asarray(planned, float)), np.sort(np.asarray(measured, float))
    return float(np.max(np.abs(a - b) / np.maximum(a, 1e-6)))


def object_verdict(row):
    """(built, problems) of one planned object: built as planned, and still at its planned pose."""
    problems = []
    if not row.get("prim"):
        problems.append("no prim on the stage")
    if not row.get("identity_ok"):
        problems.append("spawned asset differs from the plan")
    if row.get("physical") and not row.get("shapes"):
        problems.append("no collision shape in the Newton model")
    if row.get("scale_error") is not None and row["scale_error"] > SCALE_RTOL:
        problems.append(f"authored scale differs from the plan by {row['scale_error']:.3g}")
    if row.get("authored_position_error_m") is not None and row["authored_position_error_m"] > AUTHORED_POSE_M:
        problems.append(f"authored position differs from the plan by {row['authored_position_error_m']:.4f} m")
    if row.get("authored_orientation_error") is not None and row["authored_orientation_error"] > AUTHORED_ORIENTATION:
        problems.append("authored orientation differs from the plan")
    if row.get("primitive_extent_error_m") is not None and row["primitive_extent_error_m"] > PRIMITIVE_EXTENT_M:
        problems.append(f"primitive collider extent differs from the plan by {row['primitive_extent_error_m']:.4f} m")
    return not problems, problems


def slender(extent) -> bool:
    """Whether a planned extent's base is narrower than ``SLENDER_RATIO`` of its height (it may tip at the reset drop)."""
    extent = np.asarray(extent, float)
    return bool(extent[2] > 0 and min(extent[0], extent[1]) / extent[2] < SLENDER_RATIO)


def displaced(row):
    """A task object whose collision AABB centre left its planned centre after the settle; a slender one lying
    down is its expected rest (``tipped``), not a displacement."""
    error = row.get("reset_centre_error")
    if row.get("role") not in TASK_ROLES or error is None or tipped(row):
        return False
    return bool(np.hypot(error[0], error[1]) > DISPLACED_XY_M or abs(error[2]) > DISPLACED_Z_M)


def tipped(row) -> bool:
    """A slender planned object that rests lower than planned within its own height of its place."""
    if not all(key in row for key in ("planned_lower", "planned_upper", "reset_lower", "reset_upper")):
        return False
    planned = np.asarray(row["planned_upper"], float) - np.asarray(row["planned_lower"], float)
    # The planned AABB of a shape turned about the vertical hides how thin it is: judge the shape by
    # its own-frame collider extent where one was measured (it equals the planned extent, checked).
    shape = np.asarray(row.get("collider_extent", planned), float)
    rest = np.asarray(row["reset_upper"], float) - np.asarray(row["reset_lower"], float)
    error = np.asarray(row["reset_centre_error"], float)
    return bool(slender(shape) and rest[2] < TIPPED_HEIGHT_FRACTION * planned[2]
                and np.hypot(error[0], error[1]) < planned[2])


def light_image_effect(draw, default_rgb, cell_rgb):
    """Whether the head image brightens or darkens with a light draw as predicted (scale x luma of the colour).

    Tone mapping compresses the response, so only its direction is checked, and only when the prediction is clear of 1.
    """
    predicted = float(draw["scale"]) * float(np.dot(LUMA, draw["color"]))
    measured = float(np.dot(LUMA, cell_rgb) / max(float(np.dot(LUMA, default_rgb)), 1e-6))
    decisive = abs(np.log(predicted)) > LIGHT_EFFECT_MARGIN
    agrees = (np.log(predicted) * np.log(max(measured, 1e-6)) > 0) if decisive else None
    return dict(predicted_factor=predicted, measured_factor=measured, decisive=bool(decisive),
                agrees=None if agrees is None else bool(agrees))


def velocity_limit_limitations(joint_names, authored):
    """Limitations of an articulated B-HOBJ cell on an engine that ignores the task joint's velocity limit.

    Newton's SolverMuJoCo ignores it (Newton 1.6.1 solver_mujoco.py:396) unless realm.sim.newton_velocity_limit is
    installed. A joint with no authored cap is not a limitation (nothing reaches the bound on either engine); an authored
    cap (the drawer cabinet's 0.1 m/s) is, and the cell stays partial. ``authored``: {joint: cap or None}.
    """
    missing = sorted(name for name in joint_names if name not in authored)
    capped = {name: authored[name] for name in joint_names if authored.get(name) is not None}
    out = []
    if capped:
        out.append(f'Newton does not enforce the authored joint velocity limit {capped}; '
                   'articulated B-HOBJ is partial')
    if missing:
        out.append(f'authored joint velocity limit of {missing} could not be read from the source asset; '
                   'Newton enforces none, articulated B-HOBJ is partial')
    return out


def body_owner(body, prefixes):
    """Plan object owning a simulated body path (``prefixes``: {body path prefix: object name})."""
    return next((name for prefix, name in prefixes.items() if under(body, prefix)), None)


def fixed_body_motion(bodies, movable, robot="/Robot"):
    """Monitor rows of bodies that move although the plan leaves them fixed (neither robot nor movable object)."""
    return [dict(body=row["body"], peak_level_mps=row["peak_level_mps"]) for row in bodies
            if robot not in row["body"] and body_owner(row["body"], movable) is None
            and row["peak_level_mps"] > FIXED_BODY_SPEED_MPS]
