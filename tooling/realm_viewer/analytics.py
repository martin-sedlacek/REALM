"""Statistical findings over experiment reports; analytics.md documents the method and thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from tooling.realm_viewer.columns import clean_perturbation

# Category weight (CW) of each analytics pass in the merit score.
CATEGORY_WEIGHT = dict(stage_deviation=1.0, success_rate=0.9, metric_anomaly=0.7)
STAGE_MIN_DELTA = 0.10      # smallest stage-share deviation worth testing
STAGE_MAX_ADJUSTED_P = 0.15  # Benjamini-Hochberg FDR bound
SR_MIN_DELTA = 0.15         # posterior SR deviation from both the task and the perturbation mean
METRIC_MIN_SIGMA = 1.5      # failure-metric deviation above the global failure mean
RANKING_MIN_TRIALS = 5
SR_POSTERIOR_SAMPLES = 8000
# Metrics examined in failed trials, with their headline names.
FAILURE_METRICS = {
    "collisions_env": "env collisions",
    "object_drops": "object drops",
    "joint_vel_var": "joint velocity variance",
    "cart_jerk": "Cartesian jerk",
}


def _fmt_task(t: str) -> str:
    return t.replace("_", " ")


def _finding(headline: str, merit: float, category: str) -> dict:
    return {"headline": headline, "merit_score": merit, "category": category}


def _bh_adjusted_pvalues(p_values: list) -> list:
    n = len(p_values)
    if n == 0:
        return []
    arr = np.array(p_values, dtype=float)
    order = np.argsort(arr)
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    adj = np.minimum(1.0, arr * n / ranks)
    adj_sorted = adj[order]
    for i in range(n - 2, -1, -1):
        adj_sorted[i] = min(adj_sorted[i], adj_sorted[i + 1])
    adj[order] = adj_sorted
    return adj.tolist()


def _bayesian_sr_p_equiv(s_cell: int, n_cell: int, s_rest: int, n_rest: int,
                         n_samples: int = SR_POSTERIOR_SAMPLES) -> float:
    """Two-tailed p-equivalent of P(theta_cell > theta_rest) under Beta(1, 1) priors."""
    rng = np.random.default_rng(42)
    theta_cell = rng.beta(1 + s_cell, 1 + (n_cell - s_cell), n_samples)
    theta_rest = rng.beta(1 + s_rest, 1 + (n_rest - s_rest), n_samples)
    p_cell_greater = float(np.mean(theta_cell > theta_rest))
    evidence = max(p_cell_greater, 1.0 - p_cell_greater)
    return 2.0 * (1.0 - evidence)


def _wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 0.0)
    p_hat = successes / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _merit(effect: float, p: float, n: int, min_cell: int, category: str) -> float:
    """ES x SF x SW x CW, each in [0, 1]."""
    significance = min(1.0, -np.log10(max(p, 1e-12)) / 4.0)
    sample_weight = 0.6 + 0.4 * min(1.0, (n - min_cell) / 15.0)
    return effect * significance * sample_weight * CATEGORY_WEIGHT[category]


def _stage_deviation_findings(df: pd.DataFrame, min_cell_size: int) -> list:
    df = df.copy()
    df["_stage"] = df["stage"].astype(str).str.upper()
    candidates = []
    for task in df["task"].unique():
        task_df = df[df["task"] == task]
        task_stages = task_df["_stage"].value_counts()
        task_total = len(task_df)

        for pert in task_df["pert_clean"].unique():
            cell_df = task_df[task_df["pert_clean"] == pert]
            n_cell = len(cell_df)
            if n_cell < min_cell_size:
                continue

            cell_stages = cell_df["_stage"].value_counts()
            all_stages = task_stages.index.union(cell_stages.index)
            observed = np.array([cell_stages.get(s, 0) for s in all_stages])
            task_counts = np.array([task_stages.get(s, 0) for s in all_stages])
            task_props = task_counts / task_total
            valid = task_props * n_cell > 0
            if valid.sum() < 2:
                continue
            try:
                _, p, _, _ = stats.chi2_contingency(np.vstack([observed[valid], (task_counts - observed)[valid]]))
            except Exception:
                continue

            cell_pcts = observed / n_cell
            deltas = cell_pcts - task_props
            max_idx = np.argmax(np.abs(deltas))
            if abs(deltas[max_idx]) < STAGE_MIN_DELTA:
                continue
            candidates.append(dict(task=task, pert=pert, stage=list(all_stages)[max_idx], delta_pp=deltas[max_idx],
                                   cell_pct=cell_pcts[max_idx], task_pct=task_props[max_idx], p_raw=p, n_cell=n_cell))

    findings = []
    for d, p_adj in zip(candidates, _bh_adjusted_pvalues([d["p_raw"] for d in candidates])):
        if p_adj >= STAGE_MAX_ADJUSTED_P:
            continue
        direction = "spike" if d["delta_pp"] > 0 else "drop"
        stage_label = d["stage"].replace("_", " ").title()
        p_str = f"p={d['p_raw']:.3f}" if d["p_raw"] >= 0.001 else "p<0.001"
        headline = (
            f"**{d['pert']}** on *{_fmt_task(d['task'])}* "
            f"→ {stage_label} failures {direction} to "
            f"**{d['cell_pct']:.0%}** (task avg {d['task_pct']:.0%}, "
            f"Δ{d['delta_pp']:+.0%}, {p_str})"
        )
        merit = _merit(abs(d["delta_pp"]), p_adj, d["n_cell"], min_cell_size, "stage_deviation")
        findings.append(_finding(headline, merit, "stage_deviation"))
    return findings


def _beta_posterior_mean(successes: int, n: int) -> float:
    return (1 + successes) / (2 + n)


def _posterior_sr(df: pd.DataFrame, column: str) -> dict:
    """Beta(1, 1) posterior mean success rate of every value of ``column``."""
    return {key: _beta_posterior_mean(int(df[df[column] == key]["binary_SR"].sum()), len(df[df[column] == key]))
            for key in df[column].unique()}


def _success_rate_findings(df: pd.DataFrame, min_cell_size: int) -> list:
    findings = []
    perts = df["pert_clean"].unique()
    task_mean_sr = _posterior_sr(df, "task")
    pert_mean_sr = _posterior_sr(df, "pert_clean")

    for task in df["task"].unique():
        task_df = df[df["task"] == task]
        for pert in perts:
            cell = task_df[task_df["pert_clean"] == pert]
            n = len(cell)
            if n < min_cell_size:
                continue

            cell_succ = int(cell["binary_SR"].sum())
            sr_bayes = _beta_posterior_mean(cell_succ, n)
            delta_task = sr_bayes - task_mean_sr[task]
            delta_pert = sr_bayes - pert_mean_sr[pert]
            if abs(delta_task) < SR_MIN_DELTA or abs(delta_pert) < SR_MIN_DELTA:
                continue
            if np.sign(delta_task) != np.sign(delta_pert):
                continue

            rest = task_df[task_df["pert_clean"] != pert]
            if len(rest) == 0:
                continue
            p_bayes = _bayesian_sr_p_equiv(cell_succ, n, int(rest["binary_SR"].sum()), len(rest))
            cohens_h = 2 * np.arcsin(np.sqrt(sr_bayes)) - 2 * np.arcsin(np.sqrt(task_mean_sr[task]))

            direction = "above" if delta_task > 0 else "below"
            lo, hi = _wilson_ci(cell_succ, n)
            headline = (
                f"**{pert}** × *{_fmt_task(task)}*: "
                f"**{cell['binary_SR'].mean():.0%}** SR [{lo:.0%}–{hi:.0%}] — "
                f"{abs(delta_task):.0%} {direction} task avg ({task_mean_sr[task]:.0%}) "
                f"and {abs(delta_pert):.0%} {direction} {pert} avg ({pert_mean_sr[pert]:.0%})"
            )
            merit = _merit(min(1.0, abs(cohens_h) / np.pi), p_bayes, n, min_cell_size, "success_rate")
            findings.append(_finding(headline, merit, "success_rate"))
    return findings


def _metric_anomaly_findings(df: pd.DataFrame, min_cell_size: int) -> list:
    findings = []
    failures = df[df["binary_SR"] == 0].copy()
    if failures.empty:
        return findings
    global_stats = {col: (failures[col].mean(), failures[col].std())
                    for col in FAILURE_METRICS if col in failures.columns}

    for task in failures["task"].unique():
        for pert in failures["pert_clean"].unique():
            cell = failures[(failures["task"] == task) & (failures["pert_clean"] == pert)]
            n_cell = len(cell)
            if n_cell < min_cell_size:
                continue
            for col, label in FAILURE_METRICS.items():
                if col not in global_stats:
                    continue
                g_mean, g_std = global_stats[col]
                if g_std == 0:
                    continue
                cell_mean = cell[col].mean()
                sigma = (cell_mean - g_mean) / g_std
                if sigma < METRIC_MIN_SIGMA:
                    continue
                headline = (
                    f"**{pert}** × *{_fmt_task(task)}* (failures): "
                    f"**{cell_mean:.1f}** {label} — "
                    f"{sigma:.1f}σ above global failure avg ({g_mean:.1f})"
                )
                merit = _merit(min(1.0, sigma / 4.0), float(stats.norm.sf(sigma)), n_cell, min_cell_size,
                               "metric_anomaly")
                findings.append(_finding(headline, merit, "metric_anomaly"))
    return findings


def _ranking_findings(df: pd.DataFrame) -> list:
    """Context lines with fixed merits (0.10 down to 0.04), below any statistical finding."""
    cell_sr = df.groupby(["task", "pert_clean"])["binary_SR"].agg(["mean", "count"])
    cell_sr = cell_sr[cell_sr["count"] >= RANKING_MIN_TRIALS]
    if cell_sr.empty:
        return []

    best = cell_sr["mean"].idxmax()
    worst = cell_sr["mean"].idxmin()
    findings = [
        _finding(f"Best combo: **{best[1]}** × *{_fmt_task(best[0])}* ({cell_sr.loc[best, 'mean']:.0%} SR)",
                 0.10, "ranking"),
        _finding(f"Worst combo: **{worst[1]}** × *{_fmt_task(worst[0])}* ({cell_sr.loc[worst, 'mean']:.0%} SR)",
                 0.09, "ranking"),
    ]

    pert_sr = cell_sr.groupby("pert_clean")["mean"]
    pert_std = pert_sr.std().dropna()
    pert_avg = pert_sr.mean()
    if not pert_std.empty:
        for kind, pert, merit in (("Most consistent", pert_std.idxmin(), 0.08),
                                  ("Most variable", pert_std.idxmax(), 0.07)):
            findings.append(_finding(f"{kind} perturbation: **{pert}** (avg {pert_avg[pert]:.0%} SR, "
                                     f"±{pert_std[pert]:.0%} std across tasks)", merit, "ranking"))

    task_sr_range = cell_sr.groupby("task")["mean"].apply(lambda x: x.max() - x.min())
    if not task_sr_range.empty:
        most_sensitive = task_sr_range.idxmax()
        findings.append(_finding(f"Perturbation matters most for *{_fmt_task(most_sensitive)}* "
                                 f"(SR range {task_sr_range[most_sensitive]:.0%} across perturbations)",
                                 0.06, "ranking"))

    task_mean_sr = df.groupby("task")["binary_SR"].mean()
    for kind, task, merit in (("Hardest", task_mean_sr.idxmin(), 0.05), ("Easiest", task_mean_sr.idxmax(), 0.04)):
        findings.append(_finding(f"{kind} task: *{_fmt_task(task)}* "
                                 f"({task_mean_sr[task]:.0%} mean SR across all perturbations)", merit, "ranking"))
    return findings


def run_all_analytics(df: pd.DataFrame, min_cell_size: int = 10) -> list:
    if df is None or df.empty or not {"task", "perturbation", "binary_SR", "stage"}.issubset(df.columns):
        return []
    # rollouts the simulator ended carry no score (realm.results.stats.SIM_FAULT_STAGES) and count in no finding
    df = df[pd.to_numeric(df["binary_SR"], errors="coerce").notna()]
    if df.empty:
        return []
    df = df.assign(pert_clean=df["perturbation"].apply(clean_perturbation))
    findings = (_stage_deviation_findings(df, min_cell_size) + _success_rate_findings(df, min_cell_size)
                + _metric_anomaly_findings(df, min_cell_size) + _ranking_findings(df))
    findings.sort(key=lambda x: x["merit_score"], reverse=True)
    return findings
