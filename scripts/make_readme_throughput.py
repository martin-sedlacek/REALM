"""Render the README and comparison throughput figures (light and dark variants) into images/.

readme_table1*.png      REALM versions at stock settings (README: v0.1, v1.0, v1.5).
readme_table1_full*.png REALM versions at stock settings (full 5-bar breakdown).
readme_table2*.png      Three simulators at 32 envs with equalized cameras (README).
readme_table2_full*.png Four simulators at 32 envs with equalized cameras (full comparison).
readme_table3*.png      Best throughput of each simulator at stock settings.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "images"

# Tables I to III (2026-12-26): one L40S, Gaussian noise (0.05 rad) on the current arm joints, every camera rendered
# every step, simulation loop only (no loading). A 4th field marks a bar whose runs are not finished: it is drawn
# hollow at the best result so far. Drop the field and set the value once the runs are in.
# Table I (README): one bar per version — v0.1 (1 env), v1.0 (4 envs), v1.5 (max).
TABLE1 = [("v0.1", 4.98, "oldest"), ("v1.0", 23.3, "old"), ("v1.5", 391.3, "new")]
# Table I (full): detailed breakdown including 32-env and pending v1.1 max.
TABLE1_FULL = [("REALM v0.1 (1 env)", 4.98, "oldest"), ("REALM v1.1 (4 envs)", 23.3, "old"),
               ("REALM v1.1 (max)", 26.4, "old", "pending"), ("REALM v1.5 (32 envs)", 180.4, "new"),
               ("REALM v1.5 (max)", 391.3, "new")]
# Table II (README): three simulators at 32 envs with equalized cameras (YAMLab excluded).
TABLE2 = [("REALM v1.5", 159.7, "new"), ("RoboLab", 151.9, "other"), ("RoboDojo", 22.5, "other")]
# Table II (full): includes YAMLab at 8 physics ticks per step (15 Hz control); at its own 4 ticks it reaches 454.
TABLE2_FULL = [("REALM v1.5", 159.7, "new"), ("YAMLab", 300.6, "other"), ("RoboLab", 151.9, "other"),
               ("RoboDojo", 22.5, "other")]
# RoboDojo: 4 processes x 6 envs on the one GPU (one process peaks at 17.1 with 24 envs).
TABLE3 = [("REALM v1.5", 391.3, "new"), ("YAMLab", 413.9, "other"),
          ("RoboLab", 121.6, "other"), ("RoboDojo", 37.8, "other")]

THEMES = {
    "": dict(bg="#fcfcfb", fg="#444444", other="#b5b5b5", oldest="#d3e4f8", old="#9ec5f4", new="#0b3d91",
             inner="white"),
    "_dark": dict(bg="#0d1117", fg="#c9d1d9", other="#5a5f66", oldest="#26394f", old="#3b5f8f", new="#1f6feb",
                  inner="white"),
}


def render(name: str, data: list, suffix: str, c: dict, speedup: bool, sep_after: int | None) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 1.6 + 0.68 * len(data)), dpi=100)
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])

    labels = [d[0] for d in data]
    vals = [d[1] for d in data]
    step = 10 if max(vals) <= 100 else 20 if max(vals) <= 200 else 50
    xmax = (int(max(vals) // step) + 1) * step + step * 0.1
    pending = [len(d) > 3 for d in data]
    if any(pending):
        xmax += 2 * step  # room for the longer label
    ys = list(range(len(data) - 1, -1, -1))
    for y, d, wait in zip(ys, data, pending):
        style = dict(facecolor="none", edgecolor=c[d[2]], lw=2, ls=(0, (4, 3))) if wait else dict(color=c[d[2]])
        ax.barh(y, d[1], height=0.55, zorder=2, **style)

    for y, v, wait in zip(ys, vals, pending):
        ax.text(v + xmax * 0.012, y, f"pending ({v:.1f} so far)" if wait else f"{v:.1f}", va="center", ha="left", fontsize=14, color=c["fg"])
    if speedup:
        ax.text(vals[-1] - xmax * 0.015, ys[-1], f"{vals[-1] / vals[-2]:.1f}×", va="center", ha="right",
                fontsize=18, fontweight="bold", color=c["inner"])
    if sep_after is not None:
        ax.axhline(ys[sep_after] - 0.5, color=c["fg"], lw=1, ls=(0, (5, 4)), alpha=0.6, zorder=1)

    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(data) - 0.4)
    ax.set_yticks(ys, labels, fontsize=15, color=c["fg"])
    ax.tick_params(axis="x", colors=c["fg"], labelsize=12)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xticks(range(0, int(xmax) + 1, step))

    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(c["fg"])
    ax.spines["left"].set_linewidth(1.2)
    # x axis with arrow head; y axis plain line
    ax.annotate("", xy=(xmax, -0.6), xytext=(0, -0.6), xycoords="data",
                arrowprops=dict(arrowstyle="-|>", color=c["fg"], lw=1.2, mutation_scale=16),
                annotation_clip=False)
    ax.set_xlabel("env-steps/s", fontsize=14, color=c["fg"], labelpad=6)

    fig.tight_layout()
    fig.savefig(OUT / f"{name}{suffix}.png", facecolor=c["bg"])
    plt.close(fig)


if __name__ == "__main__":
    for s, t in THEMES.items():
        render("readme_table1", TABLE1, s, t, speedup=True, sep_after=None)
        render("readme_table1_full", TABLE1_FULL, s, t, speedup=False, sep_after=None)
        render("readme_table2", TABLE2, s, t, speedup=False, sep_after=0)
        render("readme_table2_full", TABLE2_FULL, s, t, speedup=False, sep_after=0)
        render("readme_table3", TABLE3, s, t, speedup=False, sep_after=0)
