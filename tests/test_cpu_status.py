"""Completion checks avoid trajectory payloads and share the benchmark's cell identifiers."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from realm.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS
from scripts.clara.interactive.check_run import rows
from tooling.realm_viewer.dashboard_utils import check_experiment_status


def test_parquet_counts_do_not_read_video_payloads(tmp_path, monkeypatch):
    path = tmp_path / "video.parquet"
    pq.write_table(pa.table({"video": [b"x" * 1000000, b"y" * 1000000]}), path)

    def payload_read(*args, **kwargs):
        raise AssertionError("completion checks must not decode payloads")

    monkeypatch.setattr(pd, "read_parquet", payload_read)
    monkeypatch.setattr(pq.ParquetFile, "read", payload_read)
    assert rows(str(path)) == 2
    path.write_bytes(b"truncated parquet")
    assert rows(str(path)) == -1


@pytest.mark.parametrize("content, expected", [("", 0), ("id\n", 0), ("id\n0\n\n1\n", 2)])
def test_csv_counts_keep_empty_row_semantics(tmp_path, content, expected):
    path = tmp_path / "report.csv"
    path.write_text(content)
    assert rows(str(path)) == expected


def test_viewer_counts_all_cells_including_background_and_preserves_missing_order():
    task = SUPPORTED_TASKS[0]
    df = pd.DataFrame({"task": [task] * 4, "perturbation": ["Default", "Default", "V-BG", "V-BG"]})
    assert SUPPORTED_PERTURBATIONS[16] == "V-BG"
    assert check_experiment_status(df, [0], [0, 16], 2)[0]
    ok, message = check_experiment_status(df, [0, 1], [0, 16], 3)
    assert not ok
    assert message.splitlines()[1:] == [
        f"{SUPPORTED_TASKS[t]} | {SUPPORTED_PERTURBATIONS[p]}: Found {2 if t == 0 else 0}/3"
        for t in (0, 1) for p in (0, 16)
    ]
