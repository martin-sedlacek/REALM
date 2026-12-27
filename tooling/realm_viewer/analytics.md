
### Overview

Causal Insights (`analytics.py`) scans every **(task × perturbation) cell** of the selected runs. It
ignores the sidebar task/perturbation filters, so baselines always cover the whole experiment. Four
passes produce findings, merged and sorted by one **merit score**.

A cell needs **at least 10 trials** (Pass 3: 10 failed trials; Pass 4: 5 trials).

---

### Unified Merit Score

```
merit = ES × SF × SW × CW     (all components ∈ [0, 1])
```

| Component | Meaning | Formula |
|---|---|---|
| **ES** — effect size | How large is the deviation? | pass-specific (below) |
| **SF** — significance factor | How confident? | `min(1, −log₁₀(p) / 4)` |
| **SW** — sample weight | How many trials? | `0.6 + 0.4 × min(1, (n−10) / 15)` |
| **CW** — category weight | Value of the finding type | stage 1.0, SR 0.9, metric 0.7; rankings use fixed merits |

SF by p-value: ≤ 0.0001 → 1.00 (saturates), 0.001 → 0.75, 0.01 → 0.50, 0.05 → 0.33, 0.15 → 0.21.
SW by trials: 10 → 0.60, 17 → 0.79, ≥ 25 → 1.00.

Every component is in [0, 1], so findings from different passes are directly comparable.

---

### Pass 1 — Failure-stage deviation

The failure stage is a categorical label from the task's stage graph (e.g. GRASP, REACH, LIFT_LARGE),
so the test is a **chi-squared test**.

**Question:** does a cell shift the failure-stage distribution away from how that task normally fails?

1. Task baseline: stage shares pooled over all perturbations of the task.
2. **Pearson chi-squared** (`scipy.stats.chi2_contingency`) on a 2×k table: row 0 = cell stage
   counts, row 1 = (task − cell) counts, over stages with a non-zero task share.
3. Take the stage with the largest |cell share − task share|; keep the cell only if it is
   **≥ 10 percentage points**.
4. **Benjamini-Hochberg** over all candidates: `p_raw × m / rank`, made monotone in rank and capped
   at 1. Keep `p_adj < 0.15` (FDR ≤ 15%).

**Merit:** ES = `|Δ share|` of that stage; SF from `p_adj`; SW from the cell size; CW = 1.0 (shows
*which mechanism* changes).

---

### Pass 2 — Success-rate anomalies

`binary_SR` is 0/1 per trial (Binomial), analysed with a **Beta(1,1) prior** (posterior
Beta(S+1, F+1), as in the violin plots).

**Question:** is a cell an outlier against *both* its task and its perturbation average?

Admission (all must hold), on posterior means `(S+1)/(N+2)`:
- |cell − task| ≥ **15 percentage points**
- |cell − perturbation| ≥ **15 percentage points**
- both deltas in the **same direction**

Significance: **Monte Carlo posterior overlap.** 8000 draws (fixed seed) from the cell posterior and
from the "rest" posterior (all other perturbations of the task); P = P(θ_cell > θ_rest);
`p_equiv = 2 × (1 − max(P, 1−P))`. No normality assumption.

The headline shows the raw cell SR with a **Wilson 95% CI**.

**Merit:** ES = `min(1, |h| / π)` with Cohen's h on posterior means,
`h = 2·arcsin(√SR_cell) − 2·arcsin(√SR_task)`; SF from `p_equiv`; SW from `n`; CW = 0.9.

---

### Pass 3 — Metric anomalies in failures

**Question:** among failed trials, does a cell show unusually high safety or motion-quality values?

| Metric | Description |
|---|---|
| `collisions_env` | environment collisions per trial |
| `object_drops` | object drops per trial |
| `joint_vel_var` | joint velocity variance |
| `cart_jerk` | Cartesian jerk |

These are continuous, so a normal approximation is used.

1. Keep failed trials only (`binary_SR == 0`).
2. Global failure mean and std per metric, pooled over all cells.
3. Per cell with ≥ 10 failed trials: σ = (cell mean − global mean) / global std.
4. Keep **σ ≥ 1.5**; one-tailed `p = scipy.stats.norm.sf(σ)`.

**Merit:** ES = `min(1, σ / 4)`; SF from that p (σ=1.5 → 0.29, σ=3 → 0.72); SW from the failed-trial
count; CW = 0.7.

---

### Pass 4 — Rankings

Context lines with fixed merits:

| Finding | Merit | How computed |
|---|---|---|
| Best / worst combo | 0.10 / 0.09 | cell with the highest / lowest mean SR (≥ 5 trials) |
| Most consistent perturbation | 0.08 | lowest std of per-task SR |
| Most variable perturbation | 0.07 | highest std of per-task SR |
| Task most sensitive to perturbation | 0.06 | largest max − min cell SR |
| Hardest / easiest task | 0.05 / 0.04 | lowest / highest mean SR over all trials |

They usually sort below the statistical findings, but a weak finding (small effect, few trials) can
score lower.

---

### Sorting

All findings are sorted by merit, descending. A cell can appear in several passes; that
co-occurrence is informative (e.g. a stage spike together with elevated collisions).

### Not shown

- cells with **< 10 trials**
- stage deviations **< 10 pp**, or with BH-adjusted p ≥ 0.15
- SR outliers against only *one* baseline (task or perturbation)
- metric anomalies **< 1.5σ**
