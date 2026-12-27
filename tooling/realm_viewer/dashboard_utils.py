"""Load and filter experiment reports, metadata and videos."""

from __future__ import annotations

import glob
import json
import os
import re

import pandas as pd

from realm.run.eval import SUPPORTED_PERTURBATIONS, SUPPORTED_TASKS
from tooling.realm_viewer.columns import clean_perturbation

# metadata.json may abbreviate an index list as "[3-7]".
_INDEX_RANGE = re.compile(r'\[\s*(\d+)\s*-\s*(\d+)\s*\]')


def get_subdirectories(path):
    try:
        return sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
    except OSError:
        return []


def is_experiment_folder(path):
    if os.path.isdir(os.path.join(path, "reports")):
        return True
    videos = os.path.join(path, "videos")
    return os.path.isdir(videos) and bool(glob.glob(os.path.join(videos, "*.mp4"))
                                          or glob.glob(os.path.join(videos, "*.parquet")))


def load_reports(experiment_path):
    frames = []
    for path in glob.glob(os.path.join(experiment_path, "reports", "*.csv")):
        try:
            frames.append(pd.read_csv(path))
        except Exception as e:
            print(f"Error reading {path}: {e}")
    if not frames:
        return None
    try:
        return pd.concat(frames, axis=0, ignore_index=True)
    except Exception as e:
        print(f"Error aggregating CSVs: {e}")
        return None


def get_videos(experiment_path):
    return sorted(glob.glob(os.path.join(experiment_path, "videos", "*.mp4")))


def parquet_videos(experiment_path):
    """The run's video parquet files (unpacked on request into MP4s next to them)."""
    videos = os.path.join(experiment_path, "videos")
    if not os.path.isdir(videos):
        return []
    return [os.path.join(videos, name) for name in os.listdir(videos) if name.endswith(".parquet")]


def unpack_parquet_videos(parquet_path, output_dir):
    if not os.path.exists(parquet_path):
        return False, f"Parquet file not found: {parquet_path}"
    try:
        df = pd.read_parquet(parquet_path)
        if 'video' not in df.columns:
            return False, "Parquet file does not contain a 'video' column."
        os.makedirs(output_dir, exist_ok=True)
        for i, row in df.iterrows():
            perturbation = clean_perturbation(str(row.get('perturbation', 'unknown_pert'))).replace(" ", "_")
            # The "rollout_<task>_<perturbation>_" name is what filter_videos matches.
            filename = f"rollout_{row.get('task', 'unknown_task')}_{perturbation}_{row.get('repeat', i)}.mp4"
            with open(os.path.join(output_dir, filename), 'wb') as f:
                f.write(row['video'])
        return True, f"Successfully unpacked {len(df)} videos to {output_dir}"
    except Exception as e:
        return False, f"Error unpacking parquet: {e}"


def load_experiment_metadata(experiment_path):
    metadata_path = os.path.join(experiment_path, "metadata.json")
    if not os.path.exists(metadata_path):
        return None, f"Metadata file not found at {metadata_path}"
    try:
        with open(metadata_path) as f:
            content = _INDEX_RANGE.sub(
                lambda match: str(list(range(int(match.group(1)), int(match.group(2)) + 1))), f.read())
        return json.loads(content), None
    except Exception as e:
        return None, f"Error reading metadata: {e}"


def check_experiment_status(df, tasks_indices, perts_indices, required_repeats):
    if df is None:
        return False, "No data loaded."
    target_tasks = [SUPPORTED_TASKS[i] for i in tasks_indices if 0 <= i < len(SUPPORTED_TASKS)]
    target_perts = [SUPPORTED_PERTURBATIONS[i] for i in perts_indices if 0 <= i < len(SUPPORTED_PERTURBATIONS)]
    if not target_tasks or not target_perts:
        return False, "Invalid task or perturbation indices in experiment name."

    counts = df.groupby(['task', 'perturbation']).size()
    missing = [f"{t} | {p}: Found {counts.get((t, p), 0)}/{required_repeats}"
               for t in target_tasks for p in target_perts if counts.get((t, p), 0) < required_repeats]
    if missing:
        return False, "Missing evaluations:\n" + "\n".join(missing)
    return True, "All required tasks and perturbations evaluated with sufficient samples."


def get_completed_experiments(df, required_repeats=1):
    """Sorted ``(task, perturbation)`` cells with at least ``required_repeats`` rows."""
    if df is None or df.empty:
        return []
    counts = df.groupby(['task', 'perturbation']).size()
    return sorted((task, clean_perturbation(pert)) for (task, pert), count in counts.items()
                  if count >= required_repeats)


def filter_dataframe(df, selected_tasks=None, selected_perts=None):
    """Rows of the selected tasks and perturbations (all when a selection is empty), in order."""
    if df is None or df.empty:
        return df
    keep = pd.Series(True, index=df.index)
    if selected_tasks:
        keep &= df['task'].isin(selected_tasks)
    if selected_perts:
        keep &= df['perturbation'].apply(clean_perturbation).isin(selected_perts)
    return df[keep].copy()


def filter_videos(video_paths, selected_tasks=None, selected_perts=None):
    """Filter paths by task and perturbation substrings, retaining their order."""
    if not selected_tasks and not selected_perts:
        return video_paths

    def selected(path):
        filename = os.path.basename(path)
        return ((not selected_tasks or any(task in filename for task in selected_tasks))
                and (not selected_perts or any(pert in filename for pert in selected_perts)))

    return [path for path in video_paths if selected(path)]
