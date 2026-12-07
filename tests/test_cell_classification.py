"""Pin the matrix harness's refusal-vs-breakage verdict, on the host, with no GPU.

WHY THIS EXISTS. `tests/test_vector_integrity.py` decides whether a cell CRASHED or deliberately
REFUSED by pattern-matching its log. Four cells of the 160-cell cross product are designed to raise
NotImplementedError (both drawer tasks under VB-MOBJ and under SB-VRB), and before
`EXPECTED_NOT_IMPLEMENTED` existed they were reported identically to a cell that broke -- the matrix
verdict shipped "41 PASS, 4 CRASH" with those refusals inside the 4.

The distinction is worth exactly as much as its false-negative rate: a classifier that calls a real
failure "expected" is worse than the conflation it replaced. So the case that matters most here is
`test_other_error_alongside_not_implemented_still_crashes` -- a genuine breakage in a declared-refusal
cell must NOT be laundered.

Every case runs against a synthetic log string. The real path needs an Isaac boot and ~7 min per
cell, which is why this logic was previously only ever exercised by the runs whose verdicts depend on
it.
"""

import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

# Safe at collection time: test_vector_integrity is a DRIVER. It reads SUPPORTED_TASKS /
# SUPPORTED_PERTURBATIONS out of realm/eval.py with ast.literal_eval precisely so it never imports
# the simulator. If that ever changes, this import starts failing on the host and the change is the
# bug, not this test. The driver itself is owned by the evaluation engine; when it is absent the
# classifier it carries cannot be pinned, so this module skips rather than errors.
tvi = pytest.importorskip("test_vector_integrity")

TRACEBACK = "Traceback (most recent call last):"
FRAME = '  File "/app/realm/environments/planner.py", line 330, in gate_perturbation'

# THE FORMAT ISAAC ACTUALLY EMITS, captured verbatim from
# logs/drawerpert_0819/_runlogs/t8_SBVRB.log lines 905-912 (2026-08-19). omni.kit routes Python's
# stderr through its own logger, so every traceback line arrives stamped with a timestamp, an uptime,
# a level and a channel.
#
# This is the whole reason the fixture looks like this. The first version of these tests hand-wrote
# the tracebacks in the shape *Python* produces, all 24 passed, and the classifier still called both
# refusal cells CRASH on the real run -- the anchored pattern was being applied to a line beginning
# "2026-08-19T11:08:58Z". A fixture invented to match the code proves the code matches the fixture and
# nothing else. Do NOT "simplify" these strings back into bare Python tracebacks.
PFX = "2026-08-19T11:08:58Z [524,717ms] [Error] [omni.kit.app._impl] [py stderr]: "


def isaac(*lines):

    return "\n".join(PFX + ln for ln in lines)


SB_VRB_REFUSAL = "\n".join([
    "[0m[00:02:18.326] [INFO] [realm.sim.launcher] -------- Isaac Lab 3.0.0 ready --------[0m",
    isaac(
        TRACEBACK,
        '  File "/app/realm/eval.py", line 130, in evaluate',
        "    plan = build_plan(task_cfg_path, perturbation, num_envs, rng, run_ids=run_ids)",
        "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^",
        '  File "/app/realm/environments/planner.py", line 350, in build_plan',
        "    gate_perturbation(perturbation, task_cfg[\"task_type\"])",
        FRAME,
        "    raise NotImplementedError(",
        "NotImplementedError: SB-VRB does not support task_type 'open_drawer' -- deliberate refusal "
        "listed in realm/config/shared.py UNSUPPORTED_BY_PERTURBATION (see the comment there for why).",
    ),
    "2026-08-19T11:08:59Z [524,977ms] [Warning] [omni.graph.core.plugin] Could not find category "
    "'Replicator:Annotators' for removal",
])

# The same refusal WITHOUT the Isaac prefix. Kept as its own case because the classifier has to handle
# both: a cell that dies before omni.kit takes over stderr writes a plain Python traceback.
SB_VRB_REFUSAL_UNPREFIXED = "\n".join([
    "[INFO] [realm.sim.scene_builder] Building scene",
    TRACEBACK,
    FRAME,
    "    raise NotImplementedError(",
    "NotImplementedError: SB-VRB does not support task_type 'close_drawer' -- deliberate refusal "
    "listed in realm/config/shared.py UNSUPPORTED_BY_PERTURBATION",
])

# A bare `raise NotImplementedError()` renders with NO colon and no message (1.x vb_mobj did this).
# The two spellings are why NOT_IMPL_LINE has to accept an end-of-line as well as a colon.
VB_MOBJ_REFUSAL = isaac(
    TRACEBACK,
    '  File "/app/realm/environments/perturbations/vb_mobj.py", line 60, in vb_mobj',
    "    raise NotImplementedError()",
    "NotImplementedError",
)

CLEAN = "\n".join([
    "[INFO] [realm.sim.scene_builder] Building scene",
    "Saved report to /logs/x/debug/t9_Default/reports/close_drawer_Default.csv",
    "[INFO] done",
])


def test_clean_log_has_no_crash_verdict():
    assert tvi.classify_log(CLEAN, "9:Default", 0) is None


def test_teardown_segfault_alone_is_not_a_crash():

    log = CLEAN + "\nFatal Python error: Segmentation fault\nsrun: error: node: Segmentation fault"
    assert tvi.classify_log(log, "9:Default", -11) is None


@pytest.mark.parametrize("cid,log", [
    ("8:SB-VRB", SB_VRB_REFUSAL),
    ("9:SB-VRB", SB_VRB_REFUSAL),
    ("8:SB-VRB", SB_VRB_REFUSAL_UNPREFIXED),
    ("8:VB-MOBJ", VB_MOBJ_REFUSAL),
    ("9:VB-MOBJ", VB_MOBJ_REFUSAL),
])
def test_declared_refusals_report_not_impl(cid, log):
    status, detail = tvi.classify_log(log, cid, 1)
    assert status == "NOT_IMPL", f"{cid} should read as an intentional refusal, got {status}: {detail}"
    assert detail.startswith("NotImplementedError"), (
        f"the detail must carry the exception line so a reader can see WHICH refusal fired: {detail!r}")


def test_omni_kit_prefixed_traceback_is_recognised():
    """REGRESSION, drawerpert_0819. The refusal was at line 912 of t8_SBVRB.log and the cell was
    reported CRASH, because NOT_IMPL_LINE was anchored against a line that starts with a timestamp.
    Asserted on the exact prefix rather than via the helper, so a change to LOG_PREFIX that stops
    covering the real format fails here."""
    line = PFX + "NotImplementedError: SB-VRB does not support task_type 'open_drawer'"
    assert tvi.LOG_PREFIX.sub("", line).startswith("NotImplementedError:"), (
        "LOG_PREFIX no longer strips the omni.kit stderr stamp, so the anchored NOT_IMPL_LINE will "
        "match nothing and every intentional refusal will report CRASH again")
    status, _ = tvi.classify_log("\n".join([TRACEBACK, line]), "8:SB-VRB", -11)
    assert status == "NOT_IMPL"


def test_raise_echo_alone_is_not_proof_the_exception_propagated():
    """A traceback echoes the source line that raised -- "    raise NotImplementedError(" -- and that
    echo must NOT satisfy the classifier on its own. This is what the ^ anchor buys, and why the fix
    for the prefix bug strips the prefix rather than switching match() for search()."""
    log = isaac(
        TRACEBACK,
        '  File "/app/realm/environments/perturbations/sb_vrb.py", line 40, in sb_vrb',
        "    raise NotImplementedError(",
        "KeyError: 'close_drawer'",     # what ACTUALLY ended the process
    )
    status, detail = tvi.classify_log(log, "9:SB-VRB", 1)
    assert status == "CRASH", (
        f"only the raise ECHO is present and a KeyError ended the run; calling that an intentional "
        f"refusal would hide a real failure: {status} {detail}")


def test_bare_not_implemented_is_recognised():
    """`raise NotImplementedError()` prints without a colon; matching only 'NotImplementedError:'
    would silently classify vb_mobj's refusal as a CRASH."""
    status, _ = tvi.classify_log(VB_MOBJ_REFUSAL, "8:VB-MOBJ", 1)
    assert status == "NOT_IMPL"


def test_undeclared_refusal_is_a_failure():

    status, detail = tvi.classify_log(SB_VRB_REFUSAL, "0:SB-VRB", 1)
    assert status == "UNDECLARED_NOT_IMPL", (
        f"an undeclared NotImplementedError must not be waved through as expected: {status} {detail}")


def test_other_error_alongside_not_implemented_still_crashes():
    """THE case this file exists for. If a declared-refusal cell breaks for a DIFFERENT reason, the
    verdict has to be CRASH -- otherwise the refusal declaration becomes a blanket amnesty for those
    four cells and a real regression in them can never be observed again."""
    log = SB_VRB_REFUSAL + "\n" + "\n".join([
        TRACEBACK,
        '  File "/app/realm/envs.py", line 12, in build',
        "KeyError: 'close_drawer'",
    ])
    status, detail = tvi.classify_log(log, "9:SB-VRB", 1)
    assert status == "CRASH", (
        f"a KeyError in a declared-refusal cell must still report CRASH, got {status}: {detail}")


@pytest.mark.parametrize("err", ["AssertionError: bad", "RuntimeError: CUDA error", "IndexError: pop"])
def test_ordinary_tracebacks_still_crash(err):
    log = "\n".join([TRACEBACK, '  File "/app/x.py", line 1, in f', err])
    status, _ = tvi.classify_log(log, "9:Default", 1)
    assert status == "CRASH"


def test_expected_not_implemented_keys_are_real_cells():
    """A typo'd or renamed key is a silent amnesty that applies to nothing -- and it would leave the
    cell it was meant to cover reporting UNDECLARED_NOT_IMPL, i.e. a failure, with no hint why."""
    for cid in tvi.EXPECTED_NOT_IMPLEMENTED:
        task_id, _, pert = cid.partition(":")
        assert task_id.isdigit() and int(task_id) < len(tvi.SUPPORTED_TASKS), (
            f"{cid!r} does not name a task index in SUPPORTED_TASKS")
        assert pert in tvi.SUPPORTED_PERTURBATIONS, (
            f"{cid!r} does not name a perturbation in SUPPORTED_PERTURBATIONS "
            f"(valid: {tvi.SUPPORTED_PERTURBATIONS})")
        assert cid == tvi.cell_id(int(task_id), pert), (
            f"{cid!r} is not spelled the way cell_id() spells it, so it can never match")


def test_every_declared_refusal_names_a_real_raise_site():
    """Each reason cites a file, e.g. 'vb_mobj.py:60' or 'planner.py:330'. The line number will
    drift; the requirement pinned here is that the named file exists (a perturbation module or the
    planner, which gates on UNSUPPORTED_BY_PERTURBATION) and really does raise NotImplementedError
    -- so the citation cannot point at a module that stopped refusing."""
    envs = PROJECT_ROOT / "realm/environments"
    perts = envs / "perturbations"
    for cid, reason in tvi.EXPECTED_NOT_IMPLEMENTED.items():
        m = re.search(r"(\w+\.py):(\d+)", reason)
        assert m, f"{cid}'s reason must cite its raise site as <file>.py:<line>, got: {reason!r}"
        src = perts / m.group(1) if (perts / m.group(1)).is_file() else envs / m.group(1)
        assert src.is_file(), f"{cid} cites {m.group(1)}, which does not exist under {perts} or {envs}"
        assert "NotImplementedError" in src.read_text(), (
            f"{cid} cites {m.group(1)}, but that file no longer raises NotImplementedError -- either "
            f"the refusal moved or the cell should not be declared any more")
