"""The ladder files are read on first use, once, and give the values the module constants gave."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from realm.environments import env_logic
from realm.environments import ladder
from realm.environments.scoring import droid_ladders
from realm.environments.utils import TASK_PROGRESSIONS_PATH, load_task_progressions


def test_importing_the_scorers_reads_no_yaml():
    code = ("from realm.environments import env_logic as t\n"
            "from realm.environments import shared_scoring as rubric\n"
            "from realm.environments import ladder as r\n"
            "print(t.task_progressions.cache_info().currsize, r.stage_lists.cache_info().currsize)")
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    assert out.split() == ["0", "0"]


def test_loaders_return_the_files_once():
    assert env_logic.task_progressions() == droid_ladders(load_task_progressions())
    assert env_logic.task_progressions() is env_logic.task_progressions()
    assert ladder.stage_lists() == yaml.safe_load(Path(TASK_PROGRESSIONS_PATH).read_text())
    assert ladder.stage_lists() is ladder.stage_lists()


def test_a_ladder_copies_the_table():
    "A wave scorer's ladder is its own: marking a stage done leaves the cached table as read."
    from realm.environments.scoring import droid_scorer

    scorer = droid_scorer(["put"], env_logic.task_progressions(), [True])
    scorer.one.ladder.done[0, 0] = True
    assert not env_logic.task_progressions()["put"]["REACH"]
    assert not droid_scorer(["put"], env_logic.task_progressions(), [True]).one.ladder.done.any()
