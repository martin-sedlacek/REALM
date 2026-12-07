"""R4.1 settings read-back map (tooling/physics/settings_readback.py) on dummy twin-cell results: every setting
passes on its evidence and fails on one planted miss; compare and the R4.6 frame page. Host only."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from tooling.physics import settings_readback as S
from tooling.physics import twin_cell

KINDS = tuple(S.READBACK)


def _plan(kind):
    plan = dict(task_type="put", instruction="put the cube in the bowl", image_aug=None,
                extras=dict(background="hdri:twin__x"),
                cameras=[dict(name="external_0", position=[0.3, 0.5, 1.2], orientation=[0.0, 0.0, 0.0, 1.0])],
                objects=[dict(name="cube", role="main", physics=None, articulation=None),
                         dict(name="bowl", role="target"), dict(name="knife", role="distractor")])
    if kind == "V-AUG":
        plan["image_aug"] = dict(alpha=1.3, sigma=1.5)
    if kind == "V-LIGHT":
        plan["extras"]["light"] = dict(scale=0.5, color=[1.0, 0.9, 0.8])
    if kind == "V-BG":
        plan["extras"]["background"] = "room:office"
    if kind == "B-HOBJ":
        plan["objects"][0]["physics"] = dict(mass_scale=2.0, mass_clip_kg=1.0)
    if kind in S.SEMANTIC:
        plan["instruction"] = "carefully put the cube in the bowl"
    return plan


def _cell(kind):
    plan = _plan(kind)
    changed = {"Default": [], **{k: ["instruction"] for k in S.SEMANTIC}}.get(kind, ["x"])
    scene = [dict(name=o["name"], prim=True, identity_ok=True, authored_position_error_m=1e-8,
                  authored_orientation_error=0.0, scale_error=0.0) for o in plan["objects"]]
    result = dict(key=f"DROID/t/{kind}/seed_1", kind=kind, status="pass", complete=True, scene=scene,
                  checks={**{c: True for c in S.COMMON_CHECKS}, "plan_effect": True},
                  plan_effect=dict(applied=True, changed=changed, detail={}), prompt=plan["instruction"],
                  task_binding=dict(task_type="put", main="cube", target="bowl"),
                  cameras={"external_0": dict(position=[plan["cameras"][0]["position"]],
                                              orientation=[plan["cameras"][0]["orientation"]],
                                              intrinsics=[np.eye(3).tolist()])},
                  runtime=dict(renderer="isaacsim_rtx"))
    if kind == "V-AUG":
        result["checks"]["image_aug"] = plan["image_aug"]
    if kind == "V-VIEW":
        result["checks"]["view_pose"] = True
    if kind == "V-LIGHT":
        result["checks"]["light_draw"] = True
        result["lights"] = [dict(path="/World/dome", intensity=700.0, expected=700.0, color=[1.0, 0.9, 0.8])]
    if kind == "V-BG":
        result["checks"]["room"] = True
        result["room"] = dict(background="room:office")
    if kind == "B-HOBJ":
        result["checks"]["native_mass"] = True
        result["hidden_physics"] = dict(baseline_mass=[0.2, 0.7], native_mass=[0.4, 1.0])
    payload = dict(key=result["key"], task="t", kind=kind, seed=1, plan=dict(env_specs=[plan]), plan_sha256="a")
    return result, payload


def _plant(kind, result):
    "One miss of the evidence ``kind`` rests on."
    if kind == "Default":
        result["plan_effect"]["changed"] = ["main_pose"]
    elif kind == "V-AUG":
        result["checks"]["image_aug"] = None
    elif kind == "V-VIEW":
        result["cameras"]["external_0"]["position"][0][0] += 0.01
    elif kind == "V-LIGHT":
        result["lights"][0]["intensity"] = 1400.0
    elif kind == "V-BG":
        result["room"]["background"] = "room:warehouse"
    elif kind == "V-SC":
        result["scene"][2]["identity_ok"] = False
    elif kind == "B-HOBJ":
        result["hidden_physics"]["native_mass"] = [0.2, 0.7]
    elif kind in ("VB-POSE", "VB-MOBJ", "VSB-NOBJ", "SB-NOUN"):
        result["scene"][0].update({"VB-POSE": dict(authored_position_error_m=0.01),
                                   "VB-MOBJ": dict(scale_error=0.1)}.get(kind, dict(identity_ok=False)))
    elif kind == "SB-VRB":
        result["task_binding"]["target"] = "box"
    else:
        result["prompt"] = "put the cube in the bowl"


@pytest.mark.parametrize("kind", KINDS)
def test_each_setting_passes_on_its_evidence_and_fails_on_a_planted_miss(kind):
    result, payload = _cell(kind)
    good = S.cell_readback(result, payload)
    assert good["applied"], good["problems"]
    bad = copy.deepcopy(result)
    _plant(kind, bad)
    assert not S.cell_readback(bad, payload)["applied"]


def test_every_twin_setting_has_a_readback_and_common_failures_count():
    from tooling.gallery.cells import kinds

    assert set(kinds()) == set(KINDS)
    result, payload = _cell("V-VIEW")
    result["checks"]["task_binding"] = False
    assert "common check task_binding missing or false" in S.cell_readback(result, payload)["problems"]
    result, payload = _cell("Default")
    result.update(status="error", reason="boom")
    assert not S.cell_readback(result, payload)["applied"]


def _matrix(root, name, kinds, commit="abc12345", shift=0.0, frames=False):
    out = root / name
    for kind in kinds:
        result, payload = _cell(kind)
        payload.update(robot="DROID", task="put_banana_into_box")
        result["scene"][0].update(reset_lower=[0.0, 0.0, shift], reset_upper=[0.1, 0.1, 0.1 + shift])
        result["images"] = [dict(camera="external_0", path="images/external_0.jpg")]
        if frames:
            result["first_images"] = [dict(camera="external_0", path="images/first_external_0.jpg")]
        cell = out / "DROID" / "put_banana_into_box" / kind / "seed_1"
        cell.mkdir(parents=True)
        (cell / "result.json").write_text(json.dumps(result))
        (cell / "input.json").write_text(json.dumps(payload))
    (out / "manifest.json").write_text(json.dumps(dict(source=dict(commit=commit), preset="physx")))
    return out


def test_compare_flags_drift_and_the_frame_page_lists_missing(tmp_path):
    ref = _matrix(tmp_path, "ref", ["Default", "V-VIEW"], commit="a57b9893")
    same = _matrix(tmp_path, "same", ["Default", "V-VIEW"])
    moved = _matrix(tmp_path, "moved", ["Default"], shift=0.01, frames=True)
    assert all(r["same"] for r in S.compare(same, ref))
    (row,) = S.compare(moved, ref)
    assert not row["same"] and row["beyond"] == ["reset_centre_m"]
    page = S.frames_page(tmp_path / "page", [moved, ref])
    assert page["shown"] == 2 and "physx/put_banana_into_box:V-AUG" in page["missing"]
    text = (tmp_path / "page" / "index.html").read_text()
    assert "first_external_0.jpg" in text and "a57b9893" in text and "abc12345" in text
    assert S.main(["table", "--out", str(same)]) == 0


def test_droid_views_take_external_1_when_built():
    from types import SimpleNamespace

    a, b, w = (np.full((1, 2, 2, 3), v, np.uint8) for v in (1, 2, 3))
    assert list(twin_cell.droid_views(SimpleNamespace(base_im=a, base_im_second=None, wrist_im=w))) == \
        ["external_0", "wrist"]
    views = twin_cell.droid_views(SimpleNamespace(base_im=a, base_im_second=b, wrist_im=w))
    assert list(views) == ["external_0", "external_1", "wrist"] and views["external_1"][0, 0, 0] == 2
