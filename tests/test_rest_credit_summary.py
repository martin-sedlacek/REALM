"R2.3 / R5.1 summary on a dummy cell: off support, tipping, ejection, credit and NOTE 88's push validity."
import csv
import json

import numpy as np

from tooling.physics import rest_credit_summary as R


def _cell(root, policy, disp_main, stages):
    cell = root / "physx" / policy / "Default" / "s1234" / "put_banana_into_box"
    (cell / "probe").mkdir(parents=True)
    (cell / "run/x/reports").mkdir(parents=True)
    (cell / "cmd.txt").write_text("x")
    (cell / "OK").write_text("")
    S, names = 5, ["banana", "box", "cup"]
    settle = np.array([[0.5, 0.0, 0.80], [0.6, 0.1, 0.80], [0.4, -0.1, 0.80]])
    pos = np.repeat(settle[None], S, 0).copy()
    pos[:, 0, 0] += np.linspace(0, disp_main, S)           # the main object moves along x
    pos[-1, 2, 2] -= 0.30                                   # the cup falls off the table
    quat = np.tile([0, 0, 0, 1.0], (S, 3, 1))
    quat[-1, 1] = [np.sin(np.pi / 4), 0, 0, np.cos(np.pi / 4)]   # the box ends on its side (90 deg)
    np.savez(cell / "probe/wave_0-0.npz", obj_pos=pos, obj_quat=quat, obj_speed=np.zeros((S, 3)),
             settle_pos=settle, settle_quat=np.tile([0, 0, 0, 1.0], (3, 1)), obj_env=np.zeros(3, int),
             obj_name=np.array(names), obj_role=np.array(["main", "target", "distractor"]), run_ids=np.array([0]))
    with open(cell / "run/x/reports/r.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run_id", "stage", "sim_fault_reason", "task_progression_timestamps", "binary_SR",
                               "main_out_of_scene", "main_tipped"])
        w.writeheader()
        w.writerow(dict(run_id=0, stage="REACH", sim_fault_reason="", binary_SR=0.0, main_out_of_scene="False",
                        main_tipped="False", task_progression_timestamps=json.dumps({s: 3 for s in stages})))


def test_rates_and_credit(tmp_path):
    _cell(tmp_path, "hold", 0.0, ["REACH"])
    (c,) = R.summarise(tmp_path)
    assert (c["objects"], c["off_support"], c["tipped"], c["ejected"]) == (3, 1, 1, 0)
    assert c["forbidden"] and c["credited"] == {"REACH": 1}


def test_push_that_does_not_move_the_main_is_invalid(tmp_path):
    _cell(tmp_path, "push", 0.005, ["GRASP"])
    (c,) = R.summarise(tmp_path)
    assert c["push_invalid"] == 1 and not c["forbidden"]


def test_push_that_moves_the_main_is_scored(tmp_path):
    _cell(tmp_path, "push", 0.10, ["GRASP"])
    (c,) = R.summarise(tmp_path)
    assert c["push_invalid"] == 0 and len(c["forbidden"]) == 1


def test_depenetration_cap_is_a_probe_argument_only(tmp_path, monkeypatch):
    """R2.7 / A-R7.2: the cap is the probe's own --probe_depen_cap, stripped before the eval sees argv; no library
    code, eval CLI or environment variable can set it."""
    import importlib
    import sys
    from pathlib import Path

    import pytest

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PROBE_OUT", str(tmp_path))
    monkeypatch.setenv("PROBE_DEPEN_CAP", "1.0")          # an env var is ignored
    sys.modules.pop("tooling.physics.rest_credit_probe", None)
    probe = importlib.import_module("tooling.physics.rest_credit_probe")
    assert probe.split_probe_args(["--robot", "DROID", "--seed", "1234"]) == (None, ["--robot", "DROID", "--seed", "1234"])
    assert probe.split_probe_args(["--probe_depen_cap", "1.0", "--robot", "DROID"]) == (1.0, ["--robot", "DROID"])
    assert probe.split_probe_args(["--probe_depen_cap=0.5"]) == (0.5, [])
    with pytest.raises(ValueError):
        probe.split_probe_args(["--probe_depen_cap", "0"])
    source = (root / "tooling/physics/rest_credit_probe.py").read_text()
    assert "PROBE_DEPEN_CAP" not in source
    for sub in ("realm", "examples", "packages"):
        for f in (root / sub).rglob("*.py"):
            text = f.read_text(errors="ignore")
            assert "probe_depen_cap" not in text and "PROBE_DEPEN_CAP" not in text, f
    from realm.evaluation_cli import FLAGS

    assert not any("depen" in name for names, _ in FLAGS for name in names)   # the eval CLI has no such flag


def test_light_split_marks_cells_with_a_body_under_2_g(tmp_path):
    "A-R7.1: a cell whose plan spawns an asset with a body under 2 g is 'light'; rates are split by it."
    _cell(tmp_path, "hold", 0.0, [])
    cell = tmp_path / "physx/hold/Default/s1234/put_banana_into_box"
    (cell / "run/x/plans").mkdir(parents=True)
    objects = [dict(name="banana", asset="registry/food_banana_a01", fixed_base=False, mass_kg=None),
               dict(name="d0", asset="registry/consumable_sugarPacket_a01", fixed_base=False, mass_kg=None),
               dict(name="table", asset="registry/table_a01", fixed_base=True, mass_kg=None)]
    (cell / "run/x/plans/p.jsonl").write_text(json.dumps(dict(env_spec=dict(objects=objects))) + "\n")
    census = tmp_path / "objects.json"
    census.write_text(json.dumps(dict(bodies=[
        dict(asset="consumable_sugarPacket_a01", mass_kg=0.00101, object_kg=0.00101),
        dict(asset="registry/food_banana_a01", mass_kg=0.12, object_kg=0.12)])))
    light = R.light_assets(census)
    assert light == {"consumable_sugarPacket_a01": 0.00101}
    (c,) = R.summarise(tmp_path)
    R.mark_light(cell, c, light, {"food_banana_a01": 0.12, "consumable_sugarPacket_a01": 0.00101}, finger_kg=0.02)
    assert c["light"] and c["lightest_kg"] == 0.00101 and round(c["heavy_to_light"]) == 119
    assert "| hold | 1 | yes |" in R.light_split([c])


def test_stage_timestamps_read_as_json_or_python_repr():
    "Fix 7 (A-R35.7): push / sweep / noise CSVs carry the Python dict repr; both forms give the credited stages."
    import pytest

    assert R.stage_names('{"REACH": 3, "GRASP": 9}') == ["REACH", "GRASP"]
    assert R.stage_names("{'REACH': 104, 'GRASP': 119}") == ["REACH", "GRASP"]
    assert R.stage_names("") == [] and R.stage_names(None) == [] and R.stage_names("{}") == []
    with pytest.raises(ValueError):
        R.stage_names("['REACH']")


def test_python_repr_cell_is_summarised(tmp_path):
    _cell(tmp_path, "push", 0.10, ["GRASP"])
    csv_path = tmp_path / "physx/push/Default/s1234/put_banana_into_box/run/x/reports/r.csv"
    csv_path.write_text(csv_path.read_text().replace('"{""GRASP"": 3}"', "\"{'GRASP': 3}\""))
    assert "{'GRASP': 3}" in csv_path.read_text()
    (c,) = R.summarise(tmp_path)
    assert c["credited"] == {"GRASP": 1} and len(c["forbidden"]) == 1


def _track(S=150, z0=0.80):
    "One object resting at z0 for S steps: (settle z, heights (S, 1), speeds (S, 1))."
    return np.array([z0]), np.full((S, 1), z0), np.zeros((S, 1))


def test_a_slow_roll_off_the_edge_is_a_fall_not_an_ejection():
    "A-R35.1: rolls at 0.1 m/s, leaves the support at step 135 and reaches 3.7 m/s in the 0.85 m fall."
    settle, z, v = _track()
    v[:135] = 0.1
    z[136:] = np.linspace(0.75, 0.05, 14)[:, None]
    v[136:] = np.linspace(1.1, 3.7, 14)[:, None]
    ej, fell = R.ejection_split(settle, z, v, end_dist=np.array([0.99]), finite=np.array([True]))
    assert not ej[0] and fell[0]


def test_a_launch_at_the_support_is_an_ejection():
    "Faster than EJECT_MPS while still at the support height: collision-driven, whatever happens after."
    settle, z, v = _track()
    v[10] = 4.2
    z[11:] = 0.0
    ej, fell = R.ejection_split(settle, z, v, end_dist=np.array([1.6]), finite=np.array([True]))
    assert ej[0] and not fell[0]


def test_already_moving_at_the_first_record_is_a_step_0_ejection():
    "The SB-VRB s2026 put_banana case: set moving in the reset settle / warm-up, first record already in flight."
    settle, z, v = _track()
    z[:] = np.linspace(0.99, 0.0, 150)[:, None]
    v[:] = np.linspace(1.65, 0.0, 150)[:, None]
    ej, fell = R.ejection_split(settle, z, v, end_dist=np.array([1.6]), finite=np.array([True]))
    assert ej[0] and not fell[0]


def test_knocked_along_the_desk_and_non_finite_are_ejections_resting_is_neither():
    settle, z, v = _track()
    ej, fell = R.ejection_split(settle, z, v, end_dist=np.array([0.7]), finite=np.array([True]))
    assert ej[0] and not fell[0]
    ej, fell = R.ejection_split(settle, z, v, end_dist=np.array([0.001]), finite=np.array([True]))
    assert not ej[0] and not fell[0]
    z[5] = np.nan
    ej, fell = R.ejection_split(settle, z, v, end_dist=np.array([0.0]), finite=np.array([False]))
    assert ej[0] and not fell[0]


def test_summary_counts_the_fall_and_the_envs_with_an_ejection(tmp_path):
    "The dummy cell's cup drops 0.30 m in its last step at speed 0: a fall, no ejection, 0 envs flagged."
    _cell(tmp_path, "hold", 0.0, [])
    (c,) = R.summarise(tmp_path)
    assert (c["off_support"], c["fell_off_support"], c["ejected"], c["ejected_envs"]) == (1, 1, 0, [])
    assert "| envs with an ejection |" in R.table([c])


def test_step0_option_is_a_probe_argument(tmp_path, monkeypatch):
    "A-R35.1: --probe_step0 E[,E] is consumed by the probe like the cap; nothing else changes the eval's argv."
    import importlib
    import sys

    import pytest

    monkeypatch.setenv("PROBE_OUT", str(tmp_path))
    sys.modules.pop("tooling.physics.rest_credit_probe", None)
    probe = importlib.import_module("tooling.physics.rest_credit_probe")
    assert probe.split_probe_options(["--probe_step0", "9", "--seed", "2026"]) == (None, ["--seed", "2026"], [9])
    assert probe.split_probe_options(["--probe_step0=1,9", "--probe_depen_cap", "1"]) == (1.0, [], [1, 9])
    assert probe.split_probe_options(["--seed", "1"]) == (None, ["--seed", "1"], None)
    with pytest.raises(ValueError):
        probe.split_probe_options(["--probe_step0", "-1"])


def test_box_overlap_depth_and_plan_offsets():
    assert R.aabb_overlap_depth([0, 0, 0], [1, 1, 1], [0.9, 0.5, 0.2], [2, 2, 2]) == pytest_approx(0.1)
    assert R.aabb_overlap_depth([0, 0, 0], [1, 1, 1], [0, 0, 1.009], [1, 1, 2]) == pytest_approx(-0.009)
    d = R.plan_vs_delivered([0, 0, 0], [1, 1, 1], [0.03, 0, 0], [1.03, 1, 1.004])
    assert d["centre_offset_m"] == [0.03, 0.0, 0.002] and d["size_change_m"] == [0.0, 0.0, 0.004]


def pytest_approx(x):
    import pytest

    return pytest.approx(x, abs=1e-9)


def test_step0_pairs_lists_overlaps_with_a_movable_member_deepest_first():
    "The SB-VRB case: planned 9 mm apart, delivered colliders overlapping (hull inflation or an offset pose)."
    objs = [dict(name="table", lower=[0, 0, 0], upper=[1, 1, 0.78], fixed=True),
            dict(name="tray", lower=[0.4, 0.1, 0.78], upper=[0.6, 0.3, 0.795], fixed=False),
            dict(name="orange", lower=[0.45, 0.12, 0.79], upper=[0.54, 0.21, 0.88], fixed=False),
            dict(name="wall", lower=[0, 0, 0.7], upper=[1, 0.01, 2], fixed=True)]
    pairs = R.step0_pairs(objs)
    assert [(p["a"], p["b"]) for p in pairs] == [("tray", "orange")]
    assert pairs[0]["depth_m"] == 0.005 and not pairs[0]["support"]


def test_step0_block_is_printed_from_the_cell(tmp_path):
    _cell(tmp_path, "hold", 0.0, [])
    cell = tmp_path / "physx/hold/Default/s1234/put_banana_into_box"
    rec = dict(env=9, run_id=9, phase="settle", pairs=[dict(a="tray", b="orange", depth_m=0.004, support=False)],
               objects=[dict(name="orange", delivered=dict(centre_offset_m=[0.03, 0, 0], centre_offset_norm_m=0.03,
                                                           size_change_m=[0, 0, 0.002]),
                             contact_offset=0.02, rest_offset=0.0, reference="[@orange.usd@]")])
    (cell / "probe/step0.json").write_text(json.dumps([rec, dict(env=1, phase="warm", error="RuntimeError: x")]))
    lines = R.step0_lines(cell)
    assert any("overlap tray x orange: 4.0 mm" in x for x in lines) and any("ERROR RuntimeError" in x for x in lines)


KIT_PREFIXES = ("pxr", "omni", "isaaclab", "isaacsim", "carb", "warp", "torch", "realm.sim.scene_builder")

def test_no_probe_flag_imports_a_kit_module_before_launch(tmp_path):
    """NOTE 115: --probe_depen_cap made Kit fail to load omni.usd (rc 127): the flag's patch imported
    realm.sim.scene_builder (pxr, isaaclab) before SimulationApp. With every flag the probe must reach the hand-over to
    examples/02_evaluate.py with no Kit module imported or even looked up."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    probe = root / "tooling/physics/rest_credit_probe.py"
    script = (
        "import importlib.abc, json, runpy, sys\n"
        f"KIT = {list(KIT_PREFIXES)!r}\n"
        "hits = []\n"
        "class Guard(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if any(name == k or name.startswith(k + '.') for k in KIT):\n"
        "            hits.append(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Guard())\n"
        "real = runpy.run_path\n"
        "def stop(path, run_name=None):\n"
        "    loaded = [m for m in sys.modules if any(m == k or m.startswith(k + '.') for k in KIT)]\n"
        "    print('KITCHECK ' + json.dumps(dict(hits=hits, loaded=loaded)))\n"
        "    raise SystemExit(0)\n"
        "runpy.run_path = stop\n"
        f"sys.argv = [{str(probe)!r}] + json.loads(sys.argv[1])\n"
        f"real({str(probe)!r}, run_name='__main__')\n")
    base = ["--robot", "DROID", "--seed", "2026"]
    for policy, flags in (("hold", []), ("hold", ["--probe_depen_cap", "1.0"]), ("hold", ["--probe_step0", "9"]),
                          ("push", ["--probe_step0", "9", "--probe_depen_cap", "1.0"])):
        env = dict(os.environ, PROBE_OUT=str(tmp_path / policy), PROBE_POLICY=policy, PYTHONPATH=str(root))
        out = subprocess.run([sys.executable, "-c", script, json.dumps(flags + base)], cwd=root, env=env,
                             capture_output=True, text=True, timeout=120)
        line = next((x for x in out.stdout.splitlines() if x.startswith("KITCHECK ")), None)
        assert line is not None, (flags, out.stdout[-2000:], out.stderr[-2000:])
        seen = json.loads(line[len("KITCHECK "):])
        assert seen == dict(hits=[], loaded=[]), (policy, flags, seen)


def test_push_keeps_the_gripper_open_throughout(monkeypatch, tmp_path):
    "R8 NP: the push never commands a close, whether the hand is on the object or past it (push may not earn GRASP)."
    import importlib

    monkeypatch.setenv("PROBE_OUT", str(tmp_path))
    monkeypatch.setenv("PROBE_POLICY", "push")
    from realm.inference import client as C
    from tooling.physics import rest_credit_probe

    P = importlib.reload(rest_credit_probe)
    monkeypatch.setattr(C._DebugAdapter, "__init__", C._DebugAdapter.__init__)
    monkeypatch.setattr(C._DebugAdapter, "infer", C._DebugAdapter.infer)
    monkeypatch.setattr(C.InferenceClient, "reset", C.InferenceClient.reset)
    P.patch_policy()
    target = np.array([0.5, 0.0, 0.05])
    P.MAIN.update({0: target, 1: target})

    def grips(offset):
        a, out = C._DebugAdapter("h", 0), []
        for _ in range(240 // P.ADVANCE):
            pose = np.r_[target + offset, 0.0, 0.0, 0.0, 1.0][:7]
            out.extend(a.infer("", None, None, None, None, None, ee_control=True, cartesian_position=pose)[:P.ADVANCE, -1])
        return np.array(out)

    stalled = grips([0.01, 0.0, 0.03])     # the hand jammed at the object (on the desk)
    clear = grips([0.12, 0.0, 0.05])       # the hand past the object
    assert (stalled > 0).all() and (clear > 0).all()
