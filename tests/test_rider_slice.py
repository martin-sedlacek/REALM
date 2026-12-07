"""A-R41.1 GPU slice summary (tooling.physics.rider_slice) on dummy probe waves: before / after pose differences,
off-support, ejections and tip flips (host)."""
from __future__ import annotations

import numpy as np
import pytest

from tooling.physics import rider_slice as R

UP = [0.0, 0.0, 0.0, 1.0]
ON_SIDE = [0.7071068, 0.0, 0.0, 0.7071068]     # 90 deg about x


def _wave(path, z_end, quat_end, x_end=0.5, fast=0.0):
    "One env, two objects (a cube resting, a ball), 3 recorded steps after the warm-up."
    steps = 3
    pos = np.zeros((steps, 2, 3))
    pos[:, 0] = [0.3, 0.0, 0.81]
    pos[:, 1] = [0.5, 0.1, 0.83]
    pos[-1, 1] = [x_end, 0.1, z_end]
    quat = np.tile(np.array(UP, np.float32), (steps, 2, 1))
    quat[-1, 1] = quat_end
    speed = np.zeros((steps, 2))
    speed[1, 1] = fast
    np.savez(path, obj_pos=pos, obj_quat=quat, obj_speed=speed, obj_env=np.array([0, 0]),
             obj_name=np.array(["cube", "ball"]), obj_role=np.array(["main", "distractor"]), run_ids=np.array([0]),
             settle_pos=pos[0].copy(), settle_quat=quat[0].copy())


def _run(root, name, **wave):
    d = root / name
    (d / "probe").mkdir(parents=True)
    (d / "OK").write_text("x")
    _wave(d / "probe" / "wave_0-0.npz", **wave)


def test_before_after_pairs_report_moves_flips_and_ejections(tmp_path):
    _run(tmp_path, "before_cellA", z_end=0.83, quat_end=ON_SIDE, x_end=0.9, fast=5.0)   # flung, tipped
    _run(tmp_path, "after_cellA", z_end=0.83, quat_end=UP)
    _run(tmp_path, "before_cellB", z_end=0.83, quat_end=UP)                              # after missing
    rows = {r["cell"]: r for r in R.summarise(tmp_path)}
    a = rows["cellA"]
    assert a["before"]["ejected"] == 1 and a["before"]["ejected_envs"] == [0] and a["after"]["ejected"] == 0
    assert a["before"]["tipped"] == 1 and a["after"]["tipped"] == 0
    p = a["poses"]
    assert p["objects"] == 2 and p["first"]["xy_max_m"] == 0.0
    assert p["last"]["xy_max_m"] == pytest.approx(0.4) and p["last"]["tilt_max_deg"] == pytest.approx(90.0, abs=1e-3)
    assert [m["name"] for m in p["moved"]] == ["ball"] and p["flips"] == [
        dict(env=0, name="ball", tipped_before=True, tipped_after=False)]
    assert "poses" not in rows["cellB"] and rows["cellB"]["after_ok"] is False
    text = R.markdown(R.summarise(tmp_path))
    assert "| cellA | 0 / 0 | 1 / 0 | 1 [0] / 0 [] |" in text and "cellB | missing" in text
