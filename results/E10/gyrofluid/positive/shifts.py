"""Post hoc integer shifts of the full density fluctuation. No re-scoring."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#193147"
BLUE = "#006A80"
BROWN = "#AD4B18"


def shifts(src, dest):
    with (src / "shifts.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["run"] == "00194" and r["screen_pass"] == "1"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#98A4AE",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "font.family": "DejaVu Sans",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.2, top=0.72, wspace=0.065)
    fig.text(
        0.055, 0.923, "The best integer shift is −2 cells on both NT grids", weight="bold", size=19
    )
    fig.text(
        0.055,
        0.865,
        "Post hoc: compare density patterns after a rigid binormal shift, ignoring their overall amplitudes.",
        size=11.5,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=INK, ls="--", label="Unchanged start"),
            Line2D([], [], color=BLUE, marker="o", label="Four moments"),
            Line2D([], [], color=BROWN, marker="s", label="Six moments"),
            Patch(color="#D0DFE9", label="All passing NT runs (range)"),
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.834),
        ncol=4,
        handlelength=2.2,
        columnspacing=1.6,
        fontsize=10,
    )
    for ax, ny in zip(axes, (24, 48), strict=True):
        group = [r for r in rows if int(r["ny"]) == ny]
        curves = {}
        control = {}
        for row in group:
            key = row["arm"], int(row["moments"]), int(row["steps"])
            k = int(row["roll"])
            curves.setdefault(key, {})[k] = float(row["cosine"])
            control[k] = float(row["persistence"])
        assert len(curves) == 10 and all(max(y, key=y.get) == -2 for y in curves.values())
        x = np.arange(-6, 7)
        data = np.array([[curve[i] for i in x] for curve in curves.values()])
        ax.set_ylim(-1.04, 1.08)
        ax.set_xlim(-6.2, 6.2)
        ax.set_xticks(np.arange(-6, 7, 2))
        ax.set_xlabel("Roll of model or start (cells)", labelpad=7)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE4EB")
        ax.axvspan(-2.2, -1.8, color="#E3EFE6", zorder=0)
        ax.axhline(0, color="#98A4AE", lw=1)
        ax.axvline(0, color="#98A4AE", lw=0.8)
        ax.fill_between(x, data.min(0), data.max(0), color="#D0DFE9")
        ax.plot(x, [control[i] for i in x], ls="--", color=INK, lw=1.6)
        for d, c, m in ((4, BLUE, "o"), (6, BROWN, "s")):
            vals = [curves[("radial", d, 2000)][i] for i in x]
            ax.plot(x, vals, marker=m, color=c, lw=1.9, ms=5)
        ax.set_title(f"Ny = {ny}   ·   10 trajectories", weight="bold", size=11, pad=9)
    axes[0].set_ylabel("Cosine with kinetic endpoint")
    fig.text(
        0.055,
        0.044,
        "Lines: measured slopes, finer time step. All integer shifts tested; central 13 shown. These shifts do not change any score.",
        size=10,
    )
    fig.savefig(dest / "shifts.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    shifts(*map(Path, sys.argv[1:]))
