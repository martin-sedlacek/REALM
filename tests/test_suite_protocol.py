"""Exercise acceptance gates without Slurm, containers or a simulator."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests import run_suite as suite


@pytest.mark.parametrize("text,status,code", [
    ("PASSED -- checked", "PASS", 139),
    ("Traceback (most recent call last):", "NO_VERDICT", 0),
    ("FAILED -- 1 problem(s)\nPASSED -- checked", "FAIL", 0),
])
def test_verdict_comes_from_evidence_instead_of_exit_code(tmp_path, text, status, code):
    child = tmp_path / "child.py"
    child.write_text(f"print({text!r}, flush=True)\nraise SystemExit({code})\n")
    spec = suite._script_local(str(child), "synthetic child")
    record = suite.run_one("child", spec, SimpleNamespace(timeout=None, jobid=None), tmp_path)
    assert record["status"] == status and record["exit_code"] == code
    assert suite.verdict_status([record], True) == (0 if status == "PASS" else 1)


@pytest.mark.parametrize("state", ["PENDING", "COMPLETING", "", "RUNNING\nRUNNING"])
def test_only_a_single_running_allocation_is_admitted(monkeypatch, state):
    monkeypatch.setattr(suite.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=state))
    with pytest.raises(ValueError, match="not RUNNING"):
        suite.require_running_allocation("123")


def test_running_allocation_query_is_bounded_and_passes_argv_literally(monkeypatch):
    def query(argv, **kwargs):
        assert argv == ["squeue", "--noheader", "--jobs", "123", "--format=%T"]
        assert kwargs["timeout"] == 10 and kwargs["check"]
        return SimpleNamespace(stdout="RUNNING\n")

    monkeypatch.setattr(suite.subprocess, "run", query)
    suite.require_running_allocation("123")


def test_report_requires_current_complete_selected_evidence_and_junit(tmp_path):
    record = dict(name="a", status="PASS", suite_sha256="current", seconds=0., argv=[], log="a.log", note="a",
                  exit_code=0, timed_out=False)
    blob = dict(complete=True, selected=["a"], suite_sha256="current", results=[record])
    xml = tmp_path / "gate.xml"
    suite.write_junit([record], xml)
    assert not suite.report_problems(blob, ["a"], "current", xml)
    for changed in (dict(complete=False), dict(suite_sha256="old"), dict(selected=[]),
                    dict(results=[]), dict(results=[record, record]),
                    dict(results=[dict(record, suite_sha256="old")]), dict(results=[dict(record, status="FAIL")])):
        assert suite.report_problems(dict(blob, **changed), ["a"], "current", xml)
    xml.unlink()
    assert suite.report_problems(blob, ["a"], "current", xml)
    assert suite.report_problems(dict(blob, selected=[], results=[]), [], "current")


def test_verification_fingerprint_covers_runtime_tests_and_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("realm.common.version.source_sha256", lambda: "runtime-a")
    (tmp_path/"tests").mkdir()
    test = tmp_path/"tests/test_example.py"
    test.write_text("first")
    first = suite.suite_revision()
    test.write_text("second")
    second = suite.suite_revision()
    assert first != second
    diagnostic = tmp_path/"tooling/policies/check.py"
    diagnostic.parent.mkdir(parents=True)
    diagnostic.write_text("probe")
    third = suite.suite_revision()
    assert third != second
    viewer = tmp_path/"tooling/realm_viewer/dashboard.py"
    viewer.parent.mkdir(parents=True)
    viewer.write_text("viewer")
    fourth = suite.suite_revision()
    assert fourth != third
    viewer.with_name("analytics.md").write_text("help")
    fifth = suite.suite_revision()
    assert fifth != fourth
    monkeypatch.setattr("realm.common.version.source_sha256", lambda: "runtime-b")
    assert suite.suite_revision() != fifth


def test_new_invocation_invalidates_old_verdict_before_starting_children(tmp_path, monkeypatch):
    out, xml = tmp_path / "gate.json", tmp_path / "gate.xml"
    out.write_text(json.dumps(dict(results=[dict(name="test_metrics", status="PASS")])))
    xml.write_text("old success")
    monkeypatch.setattr(sys, "argv", ["run_suite.py", "--only", "test_metrics", "--strict",
                                     "--out", str(out), "--junit-xml", str(xml)])
    monkeypatch.setattr(suite, "suite_revision", lambda: "current")

    def interrupted(*args):
        assert not xml.exists()
        evidence = json.loads(out.read_text())
        assert not evidence["complete"] and evidence["results"] == []
        raise KeyboardInterrupt

    monkeypatch.setattr(suite, "run_one", interrupted)
    with pytest.raises(KeyboardInterrupt):
        suite.main()


def test_invalid_allocation_never_starts_a_test_or_touches_evidence(tmp_path, monkeypatch):
    out = tmp_path / "gate.json"
    out.write_text("previous evidence")
    monkeypatch.setattr(sys, "argv", ["run_suite.py", "--level", "controls", "--jobid", "123", "--out", str(out)])
    def expired(*args, **kwargs):
        raise subprocess.TimeoutExpired("squeue", 10)

    monkeypatch.setattr(suite.subprocess, "run", expired)
    monkeypatch.setattr(suite, "run_one", lambda *a: pytest.fail("a child was launched"))
    assert suite.main() == 2
    assert out.read_text() == "previous evidence"
