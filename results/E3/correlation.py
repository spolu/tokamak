"""Plot the aggregate, single-origin Gkeyll reference. No trajectory files needed."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, ScalarFormatter

HERE = Path(__file__).parent
SPECIES = ["Electron", "Ion"]
LABELS = {"M0": "density", "M1": "parallel M1", "M2par": "parallel M2", "M2perp": "perpendicular M2"}
COLORS = ("#087c7f", "#c05922")
INK = "#192f45"


def draw():
    with (HERE / "correlation.csv").open() as f:
        data = list(csv.DictReader(f))
    groups = sorted({r["group"] for r in data if r["group"] != "all"})
    titles = {
        f"{s}_{k}": f"{name} {v}"
        for k, v in LABELS.items()
        for s, name in zip(("elc", "ion"), SPECIES, strict=True)
    }
    titles["phi"] = "Potential"
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.077, right=0.982, top=0.828, bottom=0.112, wspace=0.10, hspace=0.41)
    for ax, (field, title) in zip(axes.flat, titles.items(), strict=True):
        ax.set_title(title, loc="left", size=11, color=INK, pad=6, weight="bold")
        ax.axhline(0.5, ls="--", lw=1, c="#8699a8")
        ax.axhline(0, lw=0.8, c="#aab8c2")
        ax.set_xscale("log", base=2)
        ax.set_xlim(2, 200)
        ax.set_ylim(-0.45, 1.04)
        ax.xaxis.set_major_locator(FixedLocator([2, 4, 8, 16, 32, 64, 128]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_yticks([-0.25, 0, 0.5, 1], ["−0.25", "0", "0.5", "1"])
        ax.grid(axis="x", color="#d9e1e7", lw=0.6)
        ax.tick_params(length=0, colors="#405669", labelsize=9, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for group, c in zip(groups, COLORS, strict=True):
            rows = [r for r in data if r["field"] == field and r["group"] == group]
            x = np.array([int(r["lead_us"]) for r in rows])
            y = np.array([float(r["median_correlation"] or "nan") for r in rows])
            if not np.array_equal(x, np.arange(2, 201, 2)) or np.any(y < ax.get_ylim()[0]):
                raise ValueError("Check support or plot range")
            ax.plot(x, y, color=c, lw=1.65)
    fig.text(
        0.044,
        0.952,
        "How long do Gkeyll fluctuations stay correlated?",
        weight="bold",
        size=18,
        color=INK,
    )
    fig.text(
        0.044,
        0.910,
        "Median within each validation group (8 runs). Dashed line: correlation 0.5.",
        size=11,
        color=INK,
    )
    legend = [
        Line2D([], [], c=c, lw=2.6, label=s)
        for c, s in zip(COLORS, ("κ 1.2   |δ| 0.15", "κ 1.8   |δ| 0.60"), strict=True)
    ]
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.981, 0.995),
        frameon=False,
        labelcolor=INK,
        fontsize=10,
    )
    fig.text(
        0.016,
        0.472,
        "Fluctuation correlation",
        rotation=90,
        ha="center",
        va="center",
        size=11,
        color=INK,
    )
    fig.text(
        0.53,
        0.052,
        "Time since the last frame of A (µs, logarithmic scale)",
        ha="center",
        size=11,
        color=INK,
    )
    fig.text(
        0.53,
        0.016,
        "One origin per run · Full grid, binormal means removed · Gkeyll only, no neural predictions",
        ha="center",
        size=9,
        color="#506679",
    )
    fig.savefig(HERE / "correlation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw()
