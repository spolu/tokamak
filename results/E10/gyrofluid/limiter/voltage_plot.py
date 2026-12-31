"""Signed zonal drop comparison from public aggregate tables."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(here):
    with (here / "voltage.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["subset"] == "additional" and r["geometry"] in ("executed", "periodic_both")
        ]
    with (here / "by_group.csv").open() as f:
        summary = [
            r
            for r in csv.DictReader(f)
            if r["variable"] == "drop" and r["region"] == "first" and r["subset"] == "additional"
        ]
    ink = "#172738"
    color = ["#bd5128", "#147d87"]
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 5.65))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.2, top=0.75, wspace=0.265)
    fig.text(
        0.028,
        0.923,
        "Geometry inside the cell controls the limiter voltage drop",
        weight="bold",
        fontsize=17,
        color=ink,
    )
    fig.text(
        0.03,
        0.862,
        "27 additional snapshots   ·   both shapes and grids   ·   first open cell   ·   no measured potential input",
        fontsize=11,
        color=ink,
    )
    for a, z, title in zip(ax, [0, 15], ["Lower end", "Upper end"], strict=True):
        a.set_title(title, loc="left", fontsize=12, weight="bold", color=ink, pad=10)
        values = np.array(
            [float(r[k]) for r in rows if int(r["z"]) == z for k in ("drop_V", "reference_drop_V")]
        )
        lo = 10 * np.floor(values.min() / 10) - 8
        hi = max(10 * np.ceil(values.max() / 10) + 8, 8)
        a.plot([lo, hi], [lo, hi], color="#758698", lw=1, ls="--", zorder=1)
        for i, k in enumerate(["executed", "periodic_both"]):
            sel = [r for r in rows if int(r["z"]) == z and r["geometry"] == k]
            assert len(sel) == 54
            x, y = np.array([[float(r[j]) for j in ("reference_drop_V", "drop_V")] for r in sel]).T
            flag = [
                float(r["relative_l2"]) * 100
                for r in summary
                if int(r["z"]) == z and r["geometry"] == k
            ]
            label = (
                "Cell constant" if i == 0 else "Reconstructed"
            ) + f"    {min(flag):.1f}–{max(flag):.1f}%"
            a.scatter(
                x,
                y,
                s=28,
                color=color[i],
                marker="o" if i == 0 else "D",
                facecolors="none" if i == 0 else color[i],
                alpha=0.85,
                lw=1.15 if not i else 0.25,
                label=label,
                zorder=3 - i,
            )
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.grid(color="#e0e5ea", lw=0.8)
        a.set_axisbelow(True)
        a.axhline(0, color="#8693a3", lw=0.75)
        a.axvline(0, color="#8693a3", lw=0.75)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=4, labelsize=9)
        a.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="none",
            fontsize=9,
            handletextpad=0.3,
        )
        a.set_xlabel("Gkeyll potential difference (V)", color=ink)
    ax[0].set_ylabel("Reconstructed difference (V)", color=ink)
    fig.text(
        0.03,
        0.046,
        "Oriented toward the wall, averaged over y. Each symbol is one radial Gauss point; many overlap. Ranges: relative L2 over four shape/grid groups.",
        color=ink,
        fontsize=9,
    )
    fig.savefig(here / "voltage.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).parent)
