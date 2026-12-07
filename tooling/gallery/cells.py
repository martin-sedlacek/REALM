"""The cells of the perturbation gallery, the examples drawn for each and what a plan changed. Host side.

    uv run python tooling/gallery/cells.py list                    # task:KIND, one per line (every cell)
    uv run python tooling/gallery/cells.py manifest --out DIR      # DIR/gallery.json (what the index lists)

A cell is one DROID twin task under one perturbation kind. The kinds are ``realm.eval``'s
``SUPPORTED_PERTURBATIONS``, checked against the planner registry, so a kind added to either shows up here
(or fails loudly); the tasks are ``SUPPORTED_TASKS``, the parked ones listed as parked, never dropped.

Examples are rollouts of the evaluation itself. ``realm.eval.evaluate`` seeds one generator and plans
waves of ``wave`` rollouts from it; :func:`select_examples` replays exactly that (seed, wave size, run
ids) and takes the first ``count`` rollouts whose plans DIFFER, looking at most ``window`` rollouts
ahead. A kind with fewer outcomes than ``count`` (Default: one; SB-NOUN: one per distractor; V-BG: four
rooms) is filled with the next rollouts in order, each marked as a repeat of the example it equals. So
every example is "rollout ``run_id`` of ``--seed S --num_envs 8``", and its hash is the hash of the
``env_spec`` the evaluation writes to ``plans/*.jsonl`` for that rollout.

:func:`describe_changes` is the "what changed" line: a field-by-field diff of the example's ``EnvSpec``
against the task's Default ``EnvSpec``. Nothing in it is written per kind; a field it has no wording for
is still printed as ``field: old -> new``.

No torch / pxr / isaaclab imports: the planner and this module run on a laptop.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from realm.config.shared import DRAWER_TASK_TYPES  # noqa: E402
from realm.environments.availability import accepted_task_types  # noqa: E402
from tooling.common import write_json as atomic_write_json  # noqa: E402

#: Task types DROID does not execute (its robot data, realm/config/robot_tasks.yaml), even with their assets installed.
PARKED_TASKS = tuple(t for t in DRAWER_TASK_TYPES if t not in accepted_task_types("DROID"))
EXAMPLES = 5
WAVE = 8          # the evaluation's wave size the examples are rollouts of
WINDOW = 32       # how many rollouts ahead to look for distinct plans
MANIFEST = "gallery.json"


def kinds() -> list:
    "Every perturbation kind, in id order; the eval table and the planner registry must agree."
    from realm.environments.perturbations.registry import PERTURBATION_FNS
    from realm.eval import SUPPORTED_PERTURBATIONS

    if set(SUPPORTED_PERTURBATIONS) != set(PERTURBATION_FNS) or len(set(SUPPORTED_PERTURBATIONS)) != len(SUPPORTED_PERTURBATIONS):
        raise RuntimeError(f"realm.eval.SUPPORTED_PERTURBATIONS {SUPPORTED_PERTURBATIONS} and the planner registry "
                           f"{list(PERTURBATION_FNS)} differ: the gallery would skip a kind")
    return list(SUPPORTED_PERTURBATIONS)


def tasks(parked=PARKED_TASKS) -> tuple:
    "(tasks to render, parked tasks), both in task-id order."
    from realm.eval import SUPPORTED_TASKS

    return [t for t in SUPPORTED_TASKS if t not in parked], [t for t in SUPPORTED_TASKS if t in parked]


def cell_name(task: str, kind: str) -> str:
    return f"{task}__{kind}"


# ------------------------------------------------------------------------------------------------
# examples
# ------------------------------------------------------------------------------------------------
def spec_dict(spec) -> dict:
    "The ``env_spec`` of a plans/*.jsonl line (``realm.realm_logging.droid_plan_line``), JSON round-tripped."
    return json.loads(json.dumps(dataclasses.asdict(spec), default=str))


def plan_hash(spec_d: dict) -> str:
    return hashlib.sha256(json.dumps(spec_d, sort_keys=True).encode()).hexdigest()[:16]


def _content_hash(spec_d: dict) -> str:
    "The plan without its rollout id: equal for two rollouts that drew the same scene."
    d = dict(spec_d, extras={k: v for k, v in spec_d.get("extras", {}).items() if k != "run_id"})
    return plan_hash(d)


def select_examples(task_cfg_path, kind: str, *, seed: int, catalog=None, count: int = EXAMPLES,
                    wave: int = WAVE, window: int = WINDOW, multi_view: bool = False, background=None) -> dict:
    """The Default spec and ``count`` example specs of one cell (see the module docstring).

    Returns ``dict(default=EnvSpec, examples=[dict(run_id, spec, repeat_of)], distinct=int, planned=int)``;
    ``repeat_of`` is the index of the earlier example with the same plan, or None. Raises whatever
    ``build_plan`` raises (a refusal is ``NotImplementedError``)."""
    import numpy as np

    from realm.environments.planner import build_plan, default_background

    if background is None:
        background = default_background(task_cfg_path)

    def plan(perturbation, n, rng, run_ids):
        p = build_plan(task_cfg_path, perturbation, n, rng, run_ids=run_ids, catalog=catalog, robot="DROID",
                       multi_view=multi_view, seed=seed)
        for spec in p.env_specs:   # as realm.eval: V-BG's room wins over the run's background
            spec.extras.setdefault("background", background)
        return p

    default = plan("Default", 1, np.random.default_rng(seed), [0]).env_specs[0]
    rng = np.random.default_rng(seed)
    rollouts, seen, picked = [], {}, []
    for start in range(0, max(window, wave), wave):
        for spec in plan(kind, wave, rng, list(range(start, start + wave))).env_specs:
            rollouts.append(spec)
            key = _content_hash(spec_dict(spec))
            if key not in seen:
                seen[key] = len(rollouts) - 1
                if len(picked) < count:
                    picked.append(len(rollouts) - 1)
        if len(picked) >= count:
            break
    distinct = len(seen)
    examples = [dict(run_id=r, spec=rollouts[r], repeat_of=None) for r in picked]
    for r in range(len(rollouts)):          # fewer outcomes than examples: the next rollouts, as repeats
        if len(examples) >= count:
            break
        if r in picked:
            continue
        first = seen[_content_hash(spec_dict(rollouts[r]))]
        examples.append(dict(run_id=r, spec=rollouts[r], repeat_of=picked.index(first)))
    return dict(default=default, examples=examples, distinct=distinct, planned=len(rollouts))


# ------------------------------------------------------------------------------------------------
# what changed
# ------------------------------------------------------------------------------------------------
def _fmt(v, digits=3):
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x, digits) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x, digits)}" for k, x in v.items()) + "}"
    return str(v)


def _short(text, limit=160):
    text = str(text)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _change(label: str, old, new, limit: int) -> str:
    return f"{label} {_short(_fmt(old), limit)} -> {_short(_fmt(new), limit)}"


def _quat_angle_deg(q0, q1) -> float:
    "Angle of the rotation between two xyzw quaternions."
    dot = abs(sum(a * b for a, b in zip(q0, q1)))
    n = math.sqrt(sum(a * a for a in q0) * sum(b * b for b in q1)) or 1.0
    return math.degrees(2 * math.acos(min(1.0, dot / n)))


def _yaw_deg(q) -> float:
    x, y, z, w = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _model(o: dict) -> str:
    "What an object is made from: the SimReady package, the USD's model directory or file, or the primitive."
    if o.get("asset"):
        return o["asset"]
    if o.get("usd_path"):
        p = Path(o["usd_path"])
        return p.parent.name if p.stem in ("model", "default") else p.stem
    prim = o.get("primitive") or {}
    return f"primitive {prim.get('shape')}"


def _extent(o: dict):
    return o.get("bounding_box") or o.get("native_extent")


def _size_cm(o: dict) -> str:
    e = _extent(o)
    return "x".join(f"{100 * v:.1f}" for v in e) + " cm" if e else "native size"


def _label(o: dict) -> str:
    noun = o.get("semantic_class")
    return f"{_model(o)} ({noun})" if noun and noun != _model(o) else _model(o)


_OBJECT_MODEL_FIELDS = ("kind", "asset", "usd_path", "primitive", "native_extent", "native_origin_offset",
                        "semantic_class", "mass_kg")
_SCALAR_FIELDS = ("task", "task_type", "stage", "init_joint_openness")
_MAPPING_FIELDS = ("robot", "spawn_bbox")
_CAMERA_POSES = (("position", "orientation"), ("offset_pos", "offset_rot"))
#: EnvSpec fields :func:`describe_changes` words itself or skips; any other field is diffed generically.
_DESCRIBED_FIELDS = {*_SCALAR_FIELDS, *_MAPPING_FIELDS, "objects", "cameras", "lights", "image_aug", "extras",
                     "instruction", "notes"}
MOVED_M = 5e-4        # an object moved by more than this, on any axis, is reported as moved
TURNED_DEG = 0.5      # an object turned by more than this is reported as turned


def _object_changes(name: str, a: dict, b: dict) -> list:
    out = []
    if a["role"] != b["role"]:
        out.append(f"{name}: role {a['role']} -> {b['role']}")
    swapped = _model(a) != _model(b)
    if swapped:
        out.append(f"{name}: model {_label(a)} -> {_label(b)}, {_size_cm(a)} -> {_size_cm(b)}")
    else:
        ea, eb = _extent(a), _extent(b)
        if ea and eb and any(abs(x - y) > 1e-6 for x, y in zip(ea, eb)):
            out.append(f"{name}: size x{eb[0] / ea[0]:.2f} y{eb[1] / ea[1]:.2f} z{eb[2] / ea[2]:.2f} "
                       f"({_size_cm(a)} -> {_size_cm(b)})")
        elif ea != eb:
            out.append(f"{name}: size {_size_cm(a)} -> {_size_cm(b)}")
        for key in _OBJECT_MODEL_FIELDS:
            if a.get(key) != b.get(key):
                out.append(_change(f"{name}: {key}", a.get(key), b.get(key), 60))
    d = [y - x for x, y in zip(a["position"], b["position"])]
    if max(abs(v) for v in d) > MOVED_M:
        out.append(f"{name}: moved dx={100 * d[0]:+.1f} dy={100 * d[1]:+.1f} dz={100 * d[2]:+.1f} cm")
    angle = _quat_angle_deg(a["orientation"], b["orientation"])
    if angle > TURNED_DEG:
        dyaw = (_yaw_deg(b["orientation"]) - _yaw_deg(a["orientation"]) + 180) % 360 - 180
        out.append(f"{name}: turned {angle:.0f} deg (yaw {dyaw:+.0f} deg)")
    if a.get("physics") != b.get("physics"):
        out.append(f"{name}: hidden physics " + (" ".join(f"{k}={_fmt(v)}" for k, v in (b.get("physics") or {}).items()) or "cleared"))
    for key in ("fixed_base", "articulation"):
        if a.get(key) != b.get(key):
            out.append(_change(f"{name}: {key}", a.get(key), b.get(key), 70))
    return out


def _named(items: list) -> dict:
    return {i["name"]: i for i in items}


def describe_changes(default: dict, spec: dict) -> list:
    """Lines saying how ``spec`` differs from ``default`` (both ``spec_dict``), the instruction aside.
    Empty when the scene, cameras, lights, image filter and scoring are the Default's."""
    out = []
    for key in _SCALAR_FIELDS:
        if default.get(key) != spec.get(key):
            out.append(f"{key.replace('_', ' ')}: {default.get(key)} -> {spec.get(key)}")

    a, b = _named(default["objects"]), _named(spec["objects"])
    removed = [n for n in a if n not in b]
    added = [n for n in b if n not in a]
    if removed:
        out.append("removed: " + ", ".join(f"{n} = {_label(a[n])}" for n in removed))
    if added:
        out.append(f"added {len(added)}: " + ", ".join(
            f"{n} = {_label(b[n])} [{b[n]['role']}, {_size_cm(b[n])}]" for n in added))
    for name in a:
        if name in b:
            out += _object_changes(name, a[name], b[name])

    a, b = _named(default["cameras"]), _named(spec["cameras"])
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            out.append(f"camera {name}: {'added' if name in b else 'removed'}")
            continue
        ca, cb = a[name], b[name]
        parts = []
        for pos, rot in _CAMERA_POSES:
            if ca.get(pos) != cb.get(pos) and ca.get(pos) and cb.get(pos):
                parts.append(f"moved {100 * math.dist(ca[pos], cb[pos]):.1f} cm")
            if ca.get(rot) != cb.get(rot) and ca.get(rot) and cb.get(rot):
                parts.append(f"turned {_quat_angle_deg(ca[rot], cb[rot]):.1f} deg")
        for key in ca:
            if not any(key in pose for pose in _CAMERA_POSES) and ca[key] != cb.get(key):
                parts.append(f"{key} {_fmt(ca[key])} -> {_fmt(cb.get(key))}")
        if parts:
            out.append(f"camera {name}: " + ", ".join(parts))

    a, b = _named(default["lights"]), _named(spec["lights"])
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            out.append(f"light {name}: {'added ' + _fmt(b[name]) if name in b else 'removed'}")
            continue
        la, lb = a[name], b[name]
        parts = []
        if la["intensity"] != lb["intensity"]:
            ratio = f" (x{lb['intensity'] / la['intensity']:.2f})" if la["intensity"] else ""
            parts.append(f"intensity {_fmt(la['intensity'], 6)} -> {_fmt(lb['intensity'], 6)}{ratio}")
        if la["color"] != lb["color"]:
            parts.append(f"colour {_fmt(la['color'])} -> {_fmt(lb['color'])}")
        for key in la:
            if key not in ("intensity", "color") and la[key] != lb.get(key):
                parts.append(f"{key} {_fmt(la[key])} -> {_fmt(lb.get(key))}")
        if parts:
            out.append(f"light {name} ({lb['kind']}): " + ", ".join(parts))

    if default.get("image_aug") != spec.get("image_aug"):
        aug = spec.get("image_aug")
        out.append("image filter: " + (" ".join(f"{k}={_fmt(v)}" for k, v in aug.items()) if aug else "none"))
    ea, eb = default.get("extras", {}), spec.get("extras", {})
    for key in sorted(set(ea) | set(eb)):
        if key != "run_id" and ea.get(key) != eb.get(key):
            out.append(f"{key}: {_short(_fmt(ea.get(key)), 80) if key in ea else '(unset)'} -> "
                       f"{_short(_fmt(eb.get(key)), 80) if key in eb else '(unset)'}")
    for key in _MAPPING_FIELDS:
        if default.get(key) != spec.get(key):
            da, db = default.get(key) or {}, spec.get(key) or {}
            out.append(f"{key}: " + ", ".join(f"{k} {_fmt(da.get(k))} -> {_fmt(db.get(k))}"
                                              for k in sorted(set(da) | set(db)) if da.get(k) != db.get(k)))
    for key in sorted(set(default) | set(spec)):   # a field added to EnvSpec later is still reported
        if key not in _DESCRIBED_FIELDS and default.get(key) != spec.get(key):
            out.append(_change(f"{key}:", default.get(key), spec.get(key), 80))
    return out


def example_record(index: int, example: dict, default_d: dict) -> dict:
    "The JSON record of one example: reproduction ids, instruction, the change lines and the plan's own notes."
    spec_d = spec_dict(example["spec"])
    changes = describe_changes(default_d, spec_d)
    language = spec_d["instruction"] != default_d["instruction"]
    if not changes:
        changes = ["instruction only: scene, cameras and lights are the Default's" if language
                   else "no change against Default (identical plan)"]
    return dict(index=index, run_id=example["run_id"], wave=example["run_id"] // WAVE, env=example["run_id"] % WAVE,
                plan_hash=plan_hash(spec_d), repeat_of=example["repeat_of"], instruction=spec_d["instruction"],
                instruction_changed=language, task_type=spec_d["task_type"], changes=changes,
                notes=[n for n in spec_d.get("notes", []) if n not in default_d.get("notes", [])])


def plan_cell(task_cfg_path, kind: str, *, seed: int, catalog=None, count: int = EXAMPLES,
              multi_view: bool = False) -> tuple:
    """(cell record without images, selection or None). A plan the planner refuses or cannot build gives
    ``status: refused`` with the reason; nothing is rendered for it."""
    try:
        sel = select_examples(task_cfg_path, kind, seed=seed, catalog=catalog, count=count, multi_view=multi_view)
    except Exception as exc:  # noqa: BLE001  (every plan-time failure is the cell's verdict)
        declared = isinstance(exc, NotImplementedError)
        return dict(status="refused", reason=f"{'' if declared else type(exc).__name__ + ': '}{exc}",
                    declared=declared), None
    default_d = spec_dict(sel["default"])
    record = dict(status="planned", distinct=sel["distinct"], planned=sel["planned"],
                  default=dict(instruction=default_d["instruction"], plan_hash=plan_hash(default_d),
                               task_type=default_d["task_type"]),
                  examples=[example_record(i, e, default_d) for i, e in enumerate(sel["examples"])])
    return record, sel


# ------------------------------------------------------------------------------------------------
# manifest / CLI
# ------------------------------------------------------------------------------------------------
def write_json(path: Path, data) -> None:
    "Atomic: two jobs may write the same file."
    atomic_write_json(path, data, indent=1)


def manifest(parked=PARKED_TASKS, **meta) -> dict:
    render, parked_tasks = tasks(parked)
    return dict(tasks=render, parked=parked_tasks, kinds=kinds(), examples=EXAMPLES, wave=WAVE, window=WINDOW, **meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("list", help="print task:KIND for every cell")
    ls.add_argument("--tasks", default="", help="space or comma separated; default: every task that is not parked")
    ls.add_argument("--kinds", default="", help="space or comma separated; default: every kind")
    mf = sub.add_parser("manifest", help="write <out>/gallery.json")
    mf.add_argument("--out", type=Path, required=True)
    mf.add_argument("--meta", default="{}", help="JSON object merged into the manifest (commit, seed, ...)")
    args = parser.parse_args()
    if args.command == "list":
        render, _ = tasks()
        every_kind = kinds()
        want_t = args.tasks.replace(",", " ").split() or render
        want_k = args.kinds.replace(",", " ").split() or every_kind
        unknown = [t for t in want_t if t not in render + list(PARKED_TASKS)] + [k for k in want_k if k not in every_kind]
        if unknown:
            raise SystemExit(f"unknown task / kind: {unknown}")
        for t in want_t:
            for k in want_k:
                print(f"{t}:{k}")
    else:
        write_json(args.out / MANIFEST, manifest(**json.loads(args.meta)))
        print(f"wrote {args.out / MANIFEST}")


if __name__ == "__main__":
    main()
