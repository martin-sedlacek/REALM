"""Viewer filtering, report ownership and dashboard reruns without a browser."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tooling.realm_viewer.dashboard_utils import (
    filter_dataframe,
    filter_videos,
    get_completed_experiments,
)


@pytest.fixture
def reports():
    return pd.DataFrame(dict(task=["task_alpha", "task_alpha", "task_beta", "task_alpha"],
                             perturbation=["['Default']", "['V-AUG']", "['Default']", "['Default']"]))


@pytest.mark.parametrize("tasks,perts,indices", [
    ([], [], [0, 1, 2, 3]), (["task_alpha"], [], [0, 1, 3]),
    ([], ["Default"], [0, 2, 3]), (["task_alpha"], ["Default"], [0, 3]), (["missing"], [], []),
])
def test_filters_preserve_order_original_columns_and_inputs(reports, tasks, perts, indices):
    original = reports.copy(deep=True)
    pd.testing.assert_frame_equal(filter_dataframe(reports, tasks, perts), reports.iloc[indices])
    pd.testing.assert_frame_equal(reports, original)
    paths = [f"/videos/rollout_{row.task}_{row.perturbation}_{i}.mp4" for i, row in reports.iterrows()]
    assert filter_videos(paths, tasks, perts) == [paths[i] for i in indices]
    if not tasks and not perts:
        assert filter_videos(paths, tasks, perts) is paths


@pytest.mark.parametrize("repeats,expected", [
    (1, [("task_alpha", "Default"), ("task_alpha", "V-AUG"), ("task_beta", "Default")]),
    (2, [("task_alpha", "Default")]),
])
def test_completed_cells_keep_repeat_thresholds_and_legacy_names(reports, repeats, expected):
    assert get_completed_experiments(reports, repeats) == expected
    assert get_completed_experiments(None) == []
    assert filter_dataframe(None) is None


@pytest.mark.slow
def test_dashboard_keeps_selected_runs_when_search_hides_their_checkboxes(tmp_path, monkeypatch, reports):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("REALM_LOGS", str(tmp_path))
    run = tmp_path / "run"
    (run / "reports").mkdir(parents=True)
    reports = reports.assign(model="model", binary_SR=[1, 0, 0, 1],
                             task_progression=[1., .5, .5, 1.], stage=["Success", "Reach", "Reach", "Success"],
                             task_progression_timestamps="[2, 5, 9]")
    reports.to_csv(run / "reports" / "sample.csv", index=False)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "tooling/realm_viewer/dashboard.py"),
                            default_timeout=30)
    app.session_state["selected_runs"] = [str(run)]
    app.run()
    assert not app.exception and not app.error
    assert any("Unified Merit Score" in element.value for element in app.markdown)
    app.session_state["search_query"] = "no-matching-folders"
    app.run()
    assert not app.exception and not app.error
    assert app.session_state["selected_runs"] == [str(run)]
    assert len(app.get("plotly_chart")) >= 6


def test_stage_timestamps_read_as_steps_in_stage_order():
    "Reports before P6s2b (i) hold DROID's rises as a list; since then both engines write ``{stage: first step}``."
    from tooling.realm_viewer.columns import parse_list

    assert parse_list("[2, 5, 9]") == [2, 5, 9]
    assert parse_list("{'REACH': 2, 'GRASP': 5, 'LIFT_LARGE': 5}") == [2, 5, 5]
