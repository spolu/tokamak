"""Plot the signed recovery of one instantaneous electron density drive term."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(root):
    with (root / "edge.csv").open() as f:
        rows = list(csv.DictReader(f))
    colors = ["#949fa7", "#5b7a99", "#b87228", "#087961", "#182d43"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 5.25), gridspec_kw={"width_ratios": [1.0, 1.4]})
    fig.subplots_adjust(left=0.085, right=0.974, bottom=0.225, top=0.75, wspace=0.31)
    fig.text(
        0.054,
        0.915,
        "A radial density slope changes the initial E×B drive",
        fontsize=17,
        fontweight="bold",
        color="#132b42",
    )
    fig.text(
        0.054,
        0.853,
        "Same charge, same fluctuations. Only the binormally uniform background changes.",
        fontsize=11,
        color="#3e5466",
    )
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=9, colors="#425367")
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e2e8ec")
    primary = [r for r in rows if r["sample"] == "original" and r["design"] == "two_cell"]
    xs = np.arange(len(primary))
    for j, (k, color, label) in enumerate(
        [
            ("full", colors[4], "Native"),
            ("contrast", colors[0], "Modified"),
            ("estimate", colors[3], "Two-cell"),
        ]
    ):
        ax.bar(
            xs + (j - 1) * 0.25,
            [float(r[k]) for r in primary],
            width=0.246,
            color=color,
            label=label,
        )
    ax.set_xticks(
        xs,
        [("NT" if r["run"] == "00194" else "PT") + r["ny"] + "\n" + "k" + r["k"] for r in primary],
    )
    ax.set_ylabel("Contribution to d log |nₑ,k| / dt  (µs⁻¹)", fontsize=10)
    ax.set_title("Six growth-mode comparisons", fontsize=11, loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_ylim(0, 8.15)
    bx.axhline(100, lw=1, ls="--", color="#627286")
    bx.axhline(0, lw=1, color="#627286")
    designs = ("minmod", "central", "quadratic", "two_cell", "measured_x")
    for i, design in enumerate(designs):
        for j, sample in enumerate(("original", "other")):
            y = np.array(
                [
                    100 * float(r["recovery"])
                    for r in rows
                    if r["sample"] == sample and r["design"] == design
                ]
            )
            x = i + (0.12 if j else -0.12)
            bx.scatter(
                x + np.linspace(-0.055, 0.055, len(y)),
                y,
                edgecolors=colors[i],
                facecolors="none" if j else colors[i],
                marker="o",
                s=25,
                zorder=3,
                lw=0.9,
            )
    bx.set_ylim(-8, 126)
    bx.set_xticks(
        np.arange(5), ["Minmod", "Centered", "Quadratic", "Two-cell", "Measured\nradial slope"]
    )
    bx.set_yticks([0, 25, 50, 75, 100, 125])
    bx.set_ylabel("Missing drive recovered (%)", fontsize=10)
    bx.set_title(
        "Two-cell rule beats standard slopes in 18/18",
        fontsize=11,
        loc="left",
        fontweight="bold",
        pad=10,
    )
    bx.text(
        0.04,
        0.925,
        "●  Original six      ○  Twelve additional",
        transform=bx.transAxes,
        fontsize=9,
        color="#34485c",
    )
    fig.text(
        0.055,
        0.058,
        "Only the fluctuating-velocity × mean-density term. Two training shapes, correlated snapshots. Not a trajectory prediction.",
        fontsize=9.6,
        color="#40566c",
    )
    fig.savefig(root / "edge.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main(Path(__file__).parent)
