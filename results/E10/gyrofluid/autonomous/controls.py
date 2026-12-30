"""Paired thermal ablation. Plot dimensionless ratios, not unlike units on one axis."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


def plot(path):
    rows = list(csv.DictReader((path / "feltor-pulse.csv").open()))
    keys = ["e-n", "i-n", "e-u", "i-u", "phi", "aparallel"]
    names = [
        "Electron density",
        "Ion density",
        "Electron flow",
        "Ion flow",
        "Potential",
        "Vector potential",
    ]
    y = np.arange(len(keys))

    def scores(metric, grid, dt, region):
        selected = {
            r["field"]: r
            for r in rows
            if r["grid"] == grid
            and float(r["dt"]) == dt
            and r["time"] == "20"
            and r["region"] == region
        }
        return np.array([100 * float(selected[k][metric]) for k in keys])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.65))
    fig.subplots_adjust(left=0.178, right=0.96, bottom=0.22, top=0.75, wspace=0.27)
    fig.text(
        0.035,
        0.919,
        "FELTOR  /  How much does temperature evolution change a density pulse?",
        weight="bold",
        size=14.1,
        color="#132a44",
    )
    fig.text(
        0.035,
        0.848,
        "TCV equilibrium  ·  thermal vs isothermal flag  ·  matched zero-pulse controls  ·  t = 20 in code units",
        size=10.4,
        color="#4b6178",
    )
    grid = "24x40x8"
    for j, (ax, title, key) in enumerate(
        zip(
            axes,
            ["Gap left after background subtraction", "Gap relative to thermal pulse response"],
            ["gap_over_raw", "gap_over_signal"],
            strict=True,
        )
    ):
        ax.set_title(title, fontsize=11.2, loc="left", pad=11)
        ax.set_xscale("log")
        ax.set_xlim(0.002, 13)
        ax.set_xticks([0.01, 0.1, 1, 10])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
        ax.minorticks_off()
        ax.set_yticks(y, names if not j else [""] * len(keys))
        ax.set_ylim(len(y) - 0.45, -0.55)
        ax.grid(axis="x", color="#dce4ec", lw=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#344a62", labelsize=10)
        values = scores(key, grid, 0.03125, "all")
        interior = scores(key, grid, 0.03125, "interior")
        ax.hlines(
            y, np.minimum(values, interior), np.maximum(values, interior), color="#9dafbf", lw=1.5
        )
        ax.scatter(values, y, s=47, c="#086f83", zorder=3, label="All grid points")
        ax.scatter(
            interior,
            y,
            s=52,
            marker="|",
            linewidths=2.1,
            c="#df632b",
            zorder=4,
            label="Outside wall and sheath masks",
        )
        if any(r["grid"] == "48x80x16" for r in rows):
            ax.scatter(
                scores(key, "48x80x16", 0.03125, "all"),
                y - 0.18,
                s=25,
                marker="D",
                edgecolors="#543784",
                facecolors="none",
                zorder=4,
                label="Double resolution · all points",
            )
    axes[0].legend(loc="upper left", bbox_to_anchor=(-0.43, -0.22), ncol=3, frameon=False, fontsize=10)
    fig.savefig(path / "controls.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).parent)
