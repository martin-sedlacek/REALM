"R8 release table on a fake output tree: refused, inherited (R4.2), failed and missing cells; missing is never pass."
import csv
import json

import numpy as np

from tooling.release import release_table as T

TASKS = ["put_banana_into_box", "push_switch"]
SETTINGS = ["Default", "V-AUG", "V-LIGHT", "SB-VRB"]


def _matrix():
    cells = []
    for t in TASKS:
        for s in SETTINGS:
            refused = (t, s) == ("push_switch", "SB-VRB")
            cells.append(dict(task=t, setting=s, status="refused" if refused else "ready",
                              reason="no compatible skill for push" if refused else ""))
    return dict(tasks=TASKS, settings=SETTINGS, cells=cells)


def _twin(root, preset, statuses):
    rows = [dict(robot="DROID", task=t, kind=s, seed=1234, key=f"DROID/{t}/{s}/seed_1234", status=st,
                 reason="" if st == "pass" else st, result=dict(wall_s=80.0))
            for (t, s), st in statuses.items()]
    d = root / f"tm_{preset}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(dict(cells=rows)))
    return d


def _hold(root, preset, task, kind, *, ok=True, off=0, objects=10, steps=150, late_m=0.0, envs=2, waves=True,
          policy="hold", credit="{}", main_moved=0.0):
    cell = root / preset / policy / kind / "s1234" / task
    (cell / "probe").mkdir(parents=True)
    (cell / "run/r15r8/debug/reports").mkdir(parents=True)
    (cell / "cmd.txt").write_text(f"python -u tooling/physics/rest_credit_probe.py --num_envs {envs} "
                                  f"--repeats {envs} --max_steps {steps}")
    if ok:
        (cell / "OK").write_text("1.a1")
    settle = np.zeros((objects, 3))
    settle[:, 2] = 0.8
    pos = np.repeat(settle[None], steps, 0).copy()
    for i in range(off):                                   # these fall 30 cm: off support, not ejected (slow)
        pos[-1, i, 2] -= 0.30
    if late_m:
        pos[160:, 0, 0] += late_m                          # one object creeps after step 150
    if main_moved:
        pos[steps // 2:, 0, 0] += main_moved               # env 0's main object pushed (a valid push row)
    if waves:
        np.savez(cell / "probe/wave_0-1.npz", obj_pos=pos, obj_quat=np.tile([0, 0, 0, 1.0], (steps, objects, 1)),
                 obj_speed=np.zeros((steps, objects)), settle_pos=settle,
                 settle_quat=np.tile([0, 0, 0, 1.0], (objects, 1)), obj_env=np.arange(objects) % envs,
                 obj_name=np.array([f"o{i}" for i in range(objects)]),
                 obj_role=np.array(["main"] + ["distractor"] * (objects - 1)), run_ids=np.arange(envs))
    with open(cell / "run/r15r8/debug/reports/r.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["run_id", "stage", "sim_fault_reason", "task_progression_timestamps", "binary_SR",
                               "main_out_of_scene", "main_tipped"])
        w.writeheader()
        for e in range(envs):
            w.writerow(dict(run_id=e, stage="REACH", sim_fault_reason="", binary_SR=0.0, main_out_of_scene="False",
                            main_tipped="False", task_progression_timestamps=credit if e == 0 else "{}"))
    (cell / "run/r15r8/debug/performance.json").write_text(json.dumps(
        dict(elapsed_s=44.0, phases=dict(build=dict(seconds=18.0), reset=dict(seconds=6.0)))))


def _ref(root, preset, task, kind, success, envs=16, faulted=0):
    run = dict(stage_names=["REACH", "GRASP"], envs=[
        dict(credited=["REACH", "GRASP"] if i < success else ["REACH"], within_horizon=i < success,
             faulted=i < faulted, final_hold_longest=10, final_hold_required=5) for i in range(envs)])
    d = root / "ref" / f"{preset}_{task}_{kind}" / "res"
    d.mkdir(parents=True)
    (d / f"reference__{task}__{kind}__{preset}__s1234__n{envs}.json").write_text(json.dumps(
        dict(mode="reference", task=task, kind=kind, seed=1234, preset=preset, num_envs=envs,
             runs=dict(reference=run))))


def _tree(tmp_path):
    ready = [(t, s) for t in TASKS for s in SETTINGS if (t, s) != ("push_switch", "SB-VRB")]
    st = {c: "pass" for c in ready}
    st[("push_switch", "SB-VRB")] = "refused"
    st[("push_switch", "V-LIGHT")] = "pending"             # never ran: missing
    st[("put_banana_into_box", "SB-VRB")] = "invalid"      # ran, failed its checks
    twins = {"physx": T.twin_rows(_twin(tmp_path, "physx", st)), "newton": None}   # Newton never reported
    hold = tmp_path / "ho"
    _hold(hold, "physx", "put_banana_into_box", "Default")
    _hold(hold, "physx", "put_banana_into_box", "V-AUG", off=1, objects=40)        # 2.5 %: flag
    _hold(hold, "physx", "put_banana_into_box", "SB-VRB", ok=False)                # run did not finish: fail
    _hold(hold, "physx", "push_switch", "Default", off=3, objects=200)             # 1.5 %, but worse than R2.3
    _hold(hold, "physx", "push_switch", "V-AUG", waves=False)                      # OK without records: missing
    _hold(hold, "physx", "put_banana_into_box", "V-LIGHT", envs=1)
    r23 = tmp_path / "r23"
    _hold(r23, "physx", "push_switch", "Default", off=0, objects=200)
    h800 = tmp_path / "ho800"
    _hold(h800, "physx", "put_banana_into_box", "Default", steps=800, late_m=0.03)
    refs = tmp_path / "refs"
    _ref(refs, "physx", "put_banana_into_box", "Default", 15)
    _ref(refs, "physx", "push_switch", "Default", 10)                             # under 14/16 on PhysX: fail
    _ref(refs, "physx", "put_banana_into_box", "SB-VRB", 5, faulted=1)
    return T.build(_matrix(), twins, T.hold_records(hold), T.hold_records(h800), T.ref_cells(refs),
                   T.hold_records(r23), {"V-AUG": "pass", "V-LIGHT": "fail"}, commit="f00")


def _row(table, preset, task, setting):
    (r,) = [r for r in table["rows"] if (r["preset"], r["task"], r["setting"]) == (preset, task, setting)]
    return r


def test_refused_cell_is_refused_in_every_family(tmp_path):
    t = _tree(tmp_path)
    r = _row(t, "physx", "push_switch", "SB-VRB")
    assert {r[f]["status"] for f in ("twin", "hold", "reference")} == {"refused"}
    assert _row(t, "newton", "push_switch", "SB-VRB")["hold"]["status"] == "refused"


def test_inherited_reference_only_with_r42_pass(tmp_path):
    t = _tree(tmp_path)
    r = _row(t, "physx", "put_banana_into_box", "V-AUG")["reference"]
    assert r["status"] == "inherited (R4.2)" and (r["success"], r["envs"]) == (15, 16)
    assert _row(t, "physx", "put_banana_into_box", "V-LIGHT")["reference"]["status"] == "missing"   # R4.2 fail


def test_failed_cells(tmp_path):
    t = _tree(tmp_path)
    assert _row(t, "physx", "put_banana_into_box", "SB-VRB")["twin"]["status"] == "fail"
    assert _row(t, "physx", "put_banana_into_box", "SB-VRB")["hold"]["status"] == "fail"
    assert _row(t, "physx", "put_banana_into_box", "SB-VRB")["reference"]["status"] == "fail"       # a fault
    assert _row(t, "physx", "push_switch", "Default")["reference"]["status"] == "fail"             # 10/16
    assert any("did not finish" in s for s in t["stops"])


def test_missing_is_missing_never_pass_or_blank(tmp_path):
    t = _tree(tmp_path)
    assert _row(t, "physx", "push_switch", "V-LIGHT")["twin"]["status"] == "missing"     # pending
    assert _row(t, "newton", "put_banana_into_box", "Default")["twin"]["status"] == "missing"   # no report
    assert _row(t, "newton", "put_banana_into_box", "Default")["hold"]["status"] == "missing"   # no cell
    assert _row(t, "physx", "push_switch", "V-AUG")["hold"]["status"] == "missing"       # OK, no records
    assert _row(t, "physx", "push_switch", "Default")["hold800"]["status"] == "missing"
    assert not t["complete"]
    text = T.markdown(t)
    for r in t["rows"]:
        for fam in ("twin", "hold", "hold800", "reference"):
            assert r[fam]["status"] in (*T.STATUSES, "-")
    assert "MISSING" in text and "complete: NO" in text
    line = [x for x in text.splitlines() if x.startswith("| newton | put_banana_into_box | Default |")][0]
    assert line.count("MISSING") >= 4 and "| pass" not in line


def test_hold_flags_and_benchmark_length_drift(tmp_path):
    t = _tree(tmp_path)
    assert _row(t, "physx", "put_banana_into_box", "Default")["hold"]["status"] == "pass"
    v_aug = _row(t, "physx", "put_banana_into_box", "V-AUG")["hold"]
    assert v_aug["status"] == "flag" and "2.5%" in v_aug["reason"]
    worse = _row(t, "physx", "push_switch", "Default")["hold"]
    assert worse["status"] == "flag" and "R2.3" in worse["reason"]
    late = _row(t, "physx", "put_banana_into_box", "Default")["hold800"]
    assert late["status"] == "flag" and abs(late["late_motion_m"] - 0.03) < 1e-9
    perf = _row(t, "physx", "put_banana_into_box", "Default")["hold"]["perf"]
    assert perf == dict(build_s=24.0, run_s=20.0, env_steps_per_s=15.0)                  # 2 envs x 150 / 20 s


def test_cli_writes_table_and_exits_nonzero_when_incomplete(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps(_matrix()))
    rc = T.main(["--matrix", str(tmp_path / "m.json"), "--md", str(tmp_path / "t.md"), "--json", str(tmp_path / "t.json")])
    assert rc == 1
    table = json.loads((tmp_path / "t.json").read_text())
    ready = [r for r in table["rows"] if r["matrix"] == "ready"]
    assert ready and all(r["hold"]["status"] == "missing" for r in ready)


def test_not_applicable_is_its_own_state_never_pass(tmp_path):
    """A draw that reproduces Default (A-R64): matrix ``not_applicable`` is that state in every family; so is a ready
    cell whose twin cell the matrix declares (A-R69.2: drawer SB-NOUN), and a twin pass there is a fail."""
    m = _matrix()
    for c in m["cells"]:
        if (c["task"], c["setting"]) == ("put_banana_into_box", "V-AUG"):
            c.update(status="not_applicable", reason="every one of 16 planned envs reproduces Default")
        if (c["task"], c["setting"]) == ("push_switch", "V-LIGHT"):
            c["twin_matrix"] = "not_applicable: the V-LIGHT draw reproduces Default's plan at seed 1234"
        if (c["task"], c["setting"]) == ("push_switch", "V-AUG"):
            c["twin_matrix"] = "not_applicable: the V-AUG draw reproduces Default's plan at seed 1234"
    st = {(t, s): "pass" for t in TASKS for s in SETTINGS}
    st[("put_banana_into_box", "V-AUG")] = "not_applicable"
    st[("push_switch", "V-LIGHT")] = "not_applicable"
    st[("push_switch", "SB-VRB")] = "refused"                  # push_switch V-AUG stays "pass": contradicts the matrix
    t = T.build(m, {"physx": T.twin_rows(_twin(tmp_path, "physx", st)), "newton": None}, {}, {}, {}, {}, {})
    whole = _row(t, "physx", "put_banana_into_box", "V-AUG")
    assert {whole[f]["status"] for f in ("twin", "hold", "reference")} == {"not_applicable"}
    assert _row(t, "newton", "put_banana_into_box", "V-AUG")["hold"]["status"] == "not_applicable"
    twin_only = _row(t, "physx", "push_switch", "V-LIGHT")
    assert {twin_only[f]["status"] for f in ("twin", "hold", "reference")} == {"not_applicable"}
    assert _row(t, "newton", "push_switch", "V-LIGHT")["twin"]["status"] == "not_applicable"   # no Newton report
    assert _row(t, "physx", "push_switch", "V-AUG")["twin"]["status"] == "fail"
    # 2 whole-cell + 2 push_switch V-LIGHT + Newton push_switch V-AUG (declared, no report to contradict it)
    assert t["counts"]["twin"]["not_applicable"] == 5 and "not_applicable" in T.STATUSES
    assert not any(r[f]["status"] == "pass" for r in t["rows"] for f in ("twin", "hold", "reference")
                   if (r["task"], r["setting"]) == ("put_banana_into_box", "V-AUG"))


def test_matrix_declares_a_whole_cell_only_when_every_planned_env_is_default():
    "close_drawer V-VIEW (its cameras are the pinned pair) is Default in every env; drawer SB-NOUN mixes both drawers."
    from realm.environments.planner import CONFIG_ROOT, build_plan
    from realm.validate import VALIDATION_SEED
    from tooling.release.droid_matrix import NO_EFFECT_ENVS, default_draws

    def plans(task, kind):
        path = CONFIG_ROOT / "tasks" / "REALM_DROID10_TWIN" / task / "default.yaml"
        return [build_plan(path, k, NO_EFFECT_ENVS, np.random.default_rng(VALIDATION_SEED)).to_dict()
                for k in (kind, "Default")]

    assert default_draws("V-VIEW", *plans("close_drawer", "V-VIEW"))
    assert not default_draws("V-VIEW", *plans("open_drawer", "V-VIEW"))
    assert not default_draws("SB-NOUN", *plans("open_drawer", "SB-NOUN"))
    default = plans("open_drawer", "Default")[0]
    assert not default_draws("Default", default, default)


def test_no_skill_probe_family(tmp_path):
    """A-R71: NP runs the physics / task kinds on PhysX (Newton: Default and SB-VRB), image / instruction kinds inherit
    Default through R4.2; a forbidden credit fails the cell, a missing probe is missing, three with one signature stop
    the NP family."""
    m = _matrix()
    root = tmp_path / "np"
    for probe in T.NP_PROBES:
        _hold(root, "physx", "put_banana_into_box", "Default", policy=probe, main_moved=0.05)
        _hold(root, "physx", "push_switch", "Default", policy=probe)     # push: env 0's main never moves
        _hold(root, "newton", "put_banana_into_box", "SB-VRB", policy=probe, main_moved=0.05)
    _hold(root, "physx", "put_banana_into_box", "SB-VRB", policy="noise")
    _hold(root, "physx", "put_banana_into_box", "SB-VRB", policy="sweep", credit='{"GRASP": 40}')   # forbidden
    t = T.build(m, {}, {}, {}, {}, {}, {"V-AUG": "pass"}, nps=T.np_records(root))
    assert _row(t, "physx", "put_banana_into_box", "Default")["np"]["status"] == "pass"
    # A-R72.2: an invalid push row (main moved < 2 cm) is never a pass; over a quarter of the rows invalid is listed
    unpushed = _row(t, "physx", "push_switch", "Default")["np"]
    assert unpushed["status"] == "flag" and "push: 1/2 rows invalid" in unpushed["reason"]
    assert unpushed["push_invalid"] == 1 and "push valid 1/2" in T._cell_text("np", unpushed)
    sbvrb = _row(t, "physx", "put_banana_into_box", "SB-VRB")["np"]
    assert sbvrb["status"] == "fail" and "sweep: 1 forbidden" in sbvrb["reason"]
    assert _row(t, "physx", "put_banana_into_box", "V-AUG")["np"]["status"] == "inherited (R4.2)"
    assert _row(t, "physx", "put_banana_into_box", "V-LIGHT")["np"]["status"] == "missing"        # R4.2 not read
    assert _row(t, "physx", "push_switch", "SB-VRB")["np"]["status"] == "refused"
    assert _row(t, "newton", "put_banana_into_box", "SB-VRB")["np"]["status"] == "pass"
    assert _row(t, "newton", "put_banana_into_box", "Default")["np"]["status"] == "missing"       # in scope, no cell
    assert not any("NP family" in s for s in t["stops"])
    assert "np" in T.FAMILIES and t["counts"]["np"]["fail"] == 1 and "no-skill probes" in T.markdown(t)


def test_reference_accepted_below_the_bar_is_a_known_issue_never_a_pass(tmp_path):
    """A-R72.3: a Default reference with an accepted rate under 14/16 (the banana's 6/16) reads against that rate and is
    marked with the Known-Issues link; under it, a fail (row and Q-R); the bar for every other task is unchanged."""
    refs = tmp_path / "refs"
    _ref(refs, "physx", "put_banana_into_box", "Default", 7)
    _ref(refs, "physx", "push_switch", "Default", 13)
    m = _matrix()
    t = T.build(m, {}, {}, {}, T.ref_cells(refs), {}, {"V-AUG": "pass"}, {"put_banana_into_box": 6 / 16})
    banana = _row(t, "physx", "put_banana_into_box", "Default")["reference"]
    assert banana["status"] == "known issue" and "below the 14/16 bar" in banana["reason"]
    assert T.KNOWN_ISSUES_LINK in banana["reason"] and "known issue" in T.STATUSES
    assert _row(t, "physx", "put_banana_into_box", "V-AUG")["reference"]["reason"].startswith("= Default (known issue)")
    assert _row(t, "physx", "push_switch", "Default")["reference"]["status"] == "fail"           # 13/16 under 14/16
    refs2 = tmp_path / "refs2"
    _ref(refs2, "physx", "put_banana_into_box", "Default", 5)
    under = _row(T.build(m, {}, {}, {}, T.ref_cells(refs2), {}, {}, {"put_banana_into_box": 6 / 16}),
                 "physx", "put_banana_into_box", "Default")["reference"]
    assert under["status"] == "fail" and "under its accepted rate" in under["reason"] and "Q-R" in under["reason"]
