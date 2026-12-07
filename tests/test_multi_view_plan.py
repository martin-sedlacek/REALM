"""external_1 is opt-in (``--multi-view``). The rule for what a DROID twin plan built with ``multi_view=True`` may change
against the default plan of the same cell:

1. the added ``external_1`` camera spec;
2. the V-VIEW notes line naming it (``V-VIEW: external_1 <- ...``);
3. in V-VIEW only, the drawn episode, for both views at once, and only together with a ``redrawn V-VIEW`` note: a
   recorded camera pair whose second camera does not show the task is redrawn (both views must show it), so a
   multi-view V-VIEW cell may show another episode than the single-view one.

Everything else (objects, poses, RNG-drawn values, lights, instructions, external_0 and the wrist outside V-VIEW)
stays byte-equal. At seed 1234 exactly one twin redraws (pick_spoon), the count the docs state. The default path's
plan hashes are the pinned ones (``twin_matrix.plan_cell`` without ``multi_view``)."""
import copy
import json
import re

import pytest

from tooling.common import TWIN_TASKS
from tooling.physics.twin_matrix import digest, plan_cell

KINDS = ("Default", "V-VIEW", "V-AUG", "V-LIGHT")
SEED = 1234
EXTERNAL_1_NOTE = "V-VIEW: external_1 <- "
REDRAW_NOTE = "redrawn V-VIEW"
EPISODE = re.compile(r"^V-VIEW: external_(\d) <- (.+)_cam\d$")


def _redraw_line(note: str) -> bool:
    return note.startswith(REDRAW_NOTE) or note.startswith("V-VIEW: external_0 <- ")


def multi_view_differences(base: dict, multi: dict, kind: str) -> list:
    """What ``multi`` (a multi-view plan dict) changes against ``base`` (the default plan of the same cell) beyond the
    rule of this module; empty when it keeps to it."""
    base, multi = copy.deepcopy(base), copy.deepcopy(multi)
    (b,), (m,) = base.pop("env_specs"), multi.pop("env_specs")
    out = [f"plan field {k}" for k in sorted(set(base) | set(multi)) if base.get(k) != multi.get(k)]
    cams_b, cams_m = {c["name"]: c for c in b.pop("cameras")}, {c["name"]: c for c in m.pop("cameras")}
    notes_b, notes_m = b.pop("notes", []), m.pop("notes", [])
    out += [f"env field {k}" for k in sorted(set(b) | set(m)) if b.get(k) != m.get(k)]
    if list(cams_b) != ["external_0", "wrist"] or list(cams_m) != ["external_0", "external_1", "wrist"]:
        return out + [f"camera list {list(cams_b)} -> {list(cams_m)}"]
    if cams_b["wrist"] != cams_m["wrist"]:
        out.append("wrist camera")
    kept_m = [n for n in notes_m if not n.startswith(EXTERNAL_1_NOTE)]
    if kind != "V-VIEW":
        if cams_b["external_0"] != cams_m["external_0"]:
            out.append("external_0 camera")
        if notes_b != notes_m:
            out.append("notes")
        return out
    if len(kept_m) != len(notes_m) - 1:
        out.append("V-VIEW notes: not exactly one external_1 line")
    episodes = {EPISODE.match(n).group(1): EPISODE.match(n).group(2) for n in notes_m if EPISODE.match(n)}
    if episodes.get("0") != episodes.get("1"):
        out.append(f"external_0 / external_1 from different episodes {episodes}")
    if cams_b["external_0"] == cams_m["external_0"]:
        if notes_b != kept_m:
            out.append("notes")
    elif not any(n.startswith(REDRAW_NOTE) for n in kept_m) or \
            [n for n in notes_b if not _redraw_line(n)] != [n for n in kept_m if not _redraw_line(n)]:
        out.append("external_0 changed without a redraw note (or other notes changed)")
    return out


def _pair(task, kind):
    base, multi = plan_cell("DROID", task, kind, SEED), plan_cell("DROID", task, kind, SEED, multi_view=True)
    assert base["status"] == multi["status"] == "ready", (base.get("reason"), multi.get("reason"))
    return json.loads(json.dumps(base["plan"])), json.loads(json.dumps(multi["plan"]))


def _external_0(plan):
    return next(c for c in plan["env_specs"][0]["cameras"] if c["name"] == "external_0")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("task", TWIN_TASKS)
def test_multi_view_changes_only_what_the_rule_allows(task, kind):
    base, multi = _pair(task, kind)
    assert multi_view_differences(base, multi, kind) == []


def test_one_twin_redraws_under_v_view_at_seed_1234():
    redrawn = [task for task in TWIN_TASKS
               if _external_0(_pair(task, "V-VIEW")[0]) != _external_0(_pair(task, "V-VIEW")[1])]
    assert redrawn == ["pick_spoon"]           # the docs say: 1 of 10 twins at s1234


def test_the_rule_fails_on_any_other_difference():
    base, multi = _pair("put_banana_into_box", "Default")
    assert multi_view_differences(base, multi, "Default") == []
    moved = copy.deepcopy(multi)
    moved["env_specs"][0]["objects"][0]["position"][0] += 1e-9
    assert multi_view_differences(base, moved, "Default") == ["env field objects"]
    noted = copy.deepcopy(multi)
    noted["env_specs"][0].setdefault("notes", []).append("V-VIEW: external_1 <- x_cam2")
    assert multi_view_differences(base, noted, "Default") == ["notes"]       # only V-VIEW may add the line
    looked = copy.deepcopy(multi)
    _external_0(looked)["focal_length"] += 1.0
    assert multi_view_differences(base, looked, "Default") == ["external_0 camera"]
    vb, vm = _pair("pick_spoon", "V-VIEW")
    assert multi_view_differences(vb, vm, "V-VIEW") == []
    silent = copy.deepcopy(vm)                                                # a redraw with no redraw note
    silent["env_specs"][0]["notes"] = [n for n in silent["env_specs"][0]["notes"] if not n.startswith(REDRAW_NOTE)]
    assert multi_view_differences(vb, silent, "V-VIEW") == [
        "external_0 changed without a redraw note (or other notes changed)"]
    lit = copy.deepcopy(vm)                                                   # V-VIEW may not touch the lights
    lit["env_specs"][0]["lights"][0]["intensity"] = 1.0 + float(lit["env_specs"][0]["lights"][0].get("intensity", 0))
    assert multi_view_differences(vb, lit, "V-VIEW") == ["env field lights"]


def test_the_default_path_keeps_the_pinned_plan_hashes():
    "``plan_cell`` without ``multi_view`` is the pinned plan (the golden and the release cut's plans gate read it this way)."
    for task in TWIN_TASKS:
        base, explicit, multi = (plan_cell("DROID", task, "Default", SEED),
                                 plan_cell("DROID", task, "Default", SEED, multi_view=False),
                                 plan_cell("DROID", task, "Default", SEED, multi_view=True))
        assert base["plan_sha256"] == explicit["plan_sha256"] == digest(base["plan"]) != multi["plan_sha256"]
