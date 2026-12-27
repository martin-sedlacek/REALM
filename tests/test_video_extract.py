"""Host tests for tooling/realm_viewer/videos_parquet_to_mp4.py: MP4 blobs copied out of videos/*.parquet, named by report."""
from __future__ import annotations

import sys

import pandas as pd

from tooling.realm_viewer import videos_parquet_to_mp4 as tool

MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 16


def _run_dir(tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "reports").mkdir()
    pd.DataFrame({"task": ["stack_cubes"] * 3, "perturbation": ["Default"] * 3, "repeat": [0, 1, 2],
                  "video": [MP4, b"not an mp4 blob", MP4 + b"x"]}).to_parquet(tmp_path / "videos" / "cell.parquet")
    (tmp_path / "reports" / "stack_cubes_Default.csv").write_text(
        "run_id,task_progression,stage\n0,0.5,grasp\n2,not-a-number,lift\n")
    return tmp_path


def test_load_report_skips_unparsable_rows(tmp_path):
    assert tool.load_report(str(_run_dir(tmp_path))) == {0: (0.5, "grasp")}
    assert tool.load_report(str(tmp_path / "missing")) == {}


def test_extract_writes_mp4s_byte_for_byte(tmp_path, monkeypatch, capsys):
    run = _run_dir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["videos_parquet_to_mp4.py", str(run), "--prefix", "p_"])
    tool.main()
    out = run / "videos_mp4"
    assert sorted(p.name for p in out.iterdir()) == ["p_stack_cubes_Default_run000_TP0.50_grasp.mp4",
                                                     "p_stack_cubes_Default_run002.mp4"]
    assert (out / "p_stack_cubes_Default_run000_TP0.50_grasp.mp4").read_bytes() == MP4
    assert (out / "p_stack_cubes_Default_run002.mp4").read_bytes() == MP4 + b"x"
    assert "not an MP4 container" in capsys.readouterr().out
