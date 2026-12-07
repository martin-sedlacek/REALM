"""Training curves of a fine-tuning campaign from its evaluation summaries.

Reads ``outputs/eval/<name>_{lr,bs}_<step>/*.json`` (complete, Default-perturbation runs only) and writes to
outputs/curves/: pooled success-rate curves per robot over the campaign tasks (and over ``--new`` tasks),
a per-task heatmap per robot and ``<name>_summary.json``. Task lists hold ``task robot`` lines.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tooling.campaign import plot_style as ps  # noqa: E402
from tooling.common import ROOT  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="camp1")
parser.add_argument("--tasks", default=str(ROOT / "tmp/campaign_tasks.txt"))
parser.add_argument("--new", default=None)
args = parser.parse_args()
OUT = ROOT / "outputs/curves"
OUT.mkdir(parents=True, exist_ok=True)
ROBOTS = ("G1D", "G1")
ROBOT_LABELS = {"G1D": "G1-D", "G1": "G1"}
# Campaign arm -> (legend label, colour, marker).
CONFIGS = {"lr": ("lr1e-4", "#1f6f8b", "o"), "bs": ("bs256", "#c4572a", "s")}


def read_pairs(path):
    """The ``(task, robot)`` pairs of a task list; empty if there is none."""
    if not path or not Path(path).exists():
        return set()
    return {tuple(line.split()[:2]) for line in Path(path).read_text().splitlines()
            if line.strip() and not line.startswith("#")}


def tasks_of(robot, pairs):
    return sorted(task for task, pair_robot in pairs if pair_robot == robot)


main_pairs, new_pairs = read_pairs(args.tasks), read_pairs(args.new)
runs = {}  # (config, step, task, robot) -> (successes, episodes)
for path in glob.glob(str(ROOT / f"outputs/eval/{args.name}_*/*.json")):
    summary = json.load(open(path))["summary"]
    match = re.match(rf"{args.name}_(lr|bs)_(\d+)$", summary["tag"])
    if not match or not summary.get("complete") or summary.get("perturbation", "Default") != "Default":
        continue
    runs[(match.group(1), int(match.group(2)), summary["task"], summary["robot"])] = (
        round(summary["success_rate"] * summary["episodes"]), summary["episodes"])


def config_steps(config):
    return sorted({step for run_config, step, _, _ in runs if run_config == config})


def pooled(config, robot, pairs):
    """``{step: (successes, episodes, tasks done, tasks wanted)}`` over this robot's tasks in ``pairs``."""
    wanted = tasks_of(robot, pairs)
    out = {}
    for step in config_steps(config):
        done = [runs[(config, step, task, robot)] for task in wanted if (config, step, task, robot) in runs]
        if done:
            out[step] = (sum(k for k, _ in done), sum(n for _, n in done), len(done), len(wanted))
    return out


def curve_panel(ax, robot, pairs, title):
    """Pooled success per config with its Wilson band; hollow markers where some tasks are still missing."""
    for config, (label, color, marker) in CONFIGS.items():
        points = pooled(config, robot, pairs)
        if not points:
            continue
        steps = sorted(points)
        x = np.array(steps) / 1000
        y = np.array([100 * points[step][0] / points[step][1] for step in steps])
        low, high = zip(*(ps.se_proportion(points[step][0], points[step][1]) for step in steps))
        ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, y, "-", color=color, lw=2.2, label=label)
        for xi, yi, step in zip(x, y, steps):
            complete = points[step][2] == points[step][3]
            ax.plot(xi, yi, marker, ms=8, color=color, mfc=color if complete else "white", mew=1.8)
    ps.style_axes(ax, ylabel="Success rate (%)", xlabel="Training step (k)")
    ax.set_ylim(0, 100)
    ax.set_title(title, fontsize=ps.TITLE_SIZE)


def heatmap(robot, pairs, stem):
    """Per-task success at every (config, step), best mean task on top; grey where not evaluated."""
    tasks = tasks_of(robot, pairs)
    columns = [(config, step) for config in ("lr", "bs") for step in config_steps(config)]
    if not tasks or not columns:
        return

    def rate(config, step, task):
        successes, episodes = runs[(config, step, task, robot)]
        return 100 * successes / episodes

    mean = {task: np.mean([rate(c, s, task) for c, s in columns if (c, s, task, robot) in runs] or [-1])
            for task in tasks}
    tasks.sort(key=lambda task: -mean[task])
    grid = np.full((len(tasks), len(columns)), np.nan)
    for i, task in enumerate(tasks):
        for j, (config, step) in enumerate(columns):
            if (config, step, task, robot) in runs:
                grid[i, j] = rate(config, step, task)
    fig, ax = plt.subplots(figsize=(1.0 + 0.55 * len(columns), 0.9 + 0.36 * len(tasks)))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e6e6e6")
    image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=100)
    ax.set_yticks(range(len(tasks)), tasks, fontsize=12)
    ax.set_xticks(range(len(columns)), [f"{config}{step // 1000}k" for config, step in columns],
                  fontsize=12, rotation=60)
    ax.set_title(f"{ROBOT_LABELS[robot]}: success rate per task (%), lr = lr1e-4, bs = bs256", fontsize=18)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01)
    ps.save_fig(fig, str(OUT / stem))
    plt.close(fig)


def curves_figure(pairs, title, stem):
    """Both robots side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, robot in zip(axes, ROBOTS):
        curve_panel(ax, robot, pairs, title(robot, len(tasks_of(robot, pairs))))
    ps.shared_legend(fig, max(axes, key=lambda ax: len(ax.get_lines())), ncol=2, y=-0.06)
    ps.save_fig(fig, str(OUT / stem))
    plt.close(fig)


curves_figure(main_pairs, lambda robot, count: f"{ROBOT_LABELS[robot]} ({count} tasks)", f"{args.name}_curves")
for robot in ROBOTS:
    heatmap(robot, main_pairs, f"{args.name}_heatmap_{robot}")
if new_pairs:
    curves_figure(new_pairs, lambda robot, count: f"{ROBOT_LABELS[robot]}: new tasks ({count})", f"{args.name}_new")

summary = {"name": args.name, "main": {}, "new": {}, "per_task": {}}
for group, pairs in (("main", main_pairs), ("new", new_pairs)):
    for robot in ROBOTS:
        for config in CONFIGS:
            summary[group][f"{robot}/{config}"] = {
                str(step): {"k": k, "n": n, "tasks_done": done, "tasks": wanted}
                for step, (k, n, done, wanted) in pooled(config, robot, pairs).items()}
for (config, step, task, robot), (k, n) in runs.items():
    summary["per_task"].setdefault(f"{task}/{robot}", {})[f"{config}{step}"] = round(100 * k / n)
(OUT / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=1))
print("CURVES", json.dumps({
    group: {key: {step: f"{100 * v['k'] / v['n']:.0f}% ({v['tasks_done']}/{v['tasks']})" for step, v in series.items()}
            for key, series in summary[group].items()}
    for group in ("main", "new")}))
