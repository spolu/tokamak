"""Same failed-stage pressure data, distinct marginal and third-moment tests."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK = "#15293d"
MUTED = "#425a70"
BEFORE = "#718699"
AFTER = "#087b83"
ORANGE = "#b94818"


def numbers(rows, col):
    return np.array([float(r[col]) for r in rows])


def draw():
    with (HERE / "support.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["operator"] == "coupled"]
    assert len(rows) == 104
    six = [r for r in rows if r["moments"] == "6"]
    assert len(six) == 72
    fig, (a, b) = plt.subplots(1, 2, figsize=(14.2, 6.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.963, top=0.74, bottom=0.235, wspace=0.50)
    fig.text(
        0.028,
        0.922,
        "Why a positive cell average is not enough",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.03,
        0.85,
        "First failed stage in each seeded run   ·   both shapes, grids and step sizes   ·   no corrected trajectories",
        fontsize=11.8,
        color=MUTED,
    )
    for axis in (a, b):
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=7, labelsize=10, colors=INK)
    a.set_title(
        "Parallel electron temperature (eV)",
        loc="left",
        color=INK,
        weight="bold",
        pad=13,
        fontsize=12.8,
    )
    a.axhline(0, color="#8696a3", lw=1, ls="--")
    a.yaxis.grid(True, lw=0.8, color="#e0e6ea")
    for j, (key, label, col) in enumerate(
        [
            ("point_eV", "Failed\nposition", ORANGE),
            ("avg_x_eV", "Average\nover x", BEFORE),
            ("avg_z_eV", "Average\nover z", BEFORE),
            ("cell_eV", "Cell\nmean", AFTER),
        ]
    ):
        y = np.sort(numbers(rows, key))
        a.vlines(j, y[0], y[-1], lw=1, color=col)
        a.scatter(j + np.linspace(-0.10, 0.10, len(y)), y, s=9, color=col, alpha=0.4)
        a.hlines(np.median(y), j - 0.19, j + 0.19, lw=3, color=col)
        a.text(
            j,
            y[-1] + 1.8,
            f"{np.median(y):.2f}",
            color=col,
            ha="center",
            fontsize=10.4,
            weight="bold",
        )
    a.set_xticks(range(4), ["Failed\nposition", "Average\nover x", "Average\nover z", "Cell\nmean"])
    a.set_xlim(-0.48, 3.48)
    a.set_ylim(-3.8, 53)
    a.set_yticks(range(0, 51, 10))
    b.set_title(
        "Fixed third moments · 72 runs", loc="left", color=INK, weight="bold", pad=13, fontsize=12.8
    )
    categories = [
        ("native", "Native PT"),
        ("wet", "Native · weighted"),
        ("ends", "End projection"),
        ("wend", "End · weighted"),
        ("flat", "Flat background"),
        ("radial", "Measured slopes"),
        ("rule", "Two-cell rule"),
        ("wrad", "Slopes · weighted"),
    ]
    for j, (arm, label) in enumerate(categories):
        group = [r for r in six if r["arm"] == arm]
        n = len(group)
        yes = sum(int(r["interval_witness"]) == int(r["planes"]) for r in group)
        no = sum(int(r["interval_impossible"]) == int(r["planes"]) for r in group)
        assert yes + no == n
        x = 7 - j
        b.barh(x, yes, height=0.61, color=AFTER)
        b.barh(x, no, left=yes, height=0.61, color=ORANGE)
        for t, offset in [(yes, 0), (no, yes)]:
            if t:
                b.text(
                    offset + t * 0.5,
                    x,
                    str(t),
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                    fontsize=10,
                )
    b.set_ylim(-0.5, 7.5)
    b.set_xlim(0, 10.05)
    b.set_yticks(range(8), [v[1] for v in categories[::-1]])
    b.set_xticks(range(0, 11, 2))
    b.xaxis.grid(True, lw=0.8, color="#e0e6ea")
    b.set_xlabel("Runs at their own stopping points", color=INK)
    fig.text(
        0.033,
        0.107,
        "Left: average conserved moments first. Bars show medians.",
        color=MUTED,
        fontsize=10,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker="s", ls="none", markersize=9, label=t)
            for c, t in [(AFTER, "Gram witness"), (ORANGE, "Gram impossible")]
        ],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.805, 0.082),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.6,
    )
    fig.text(
        0.033,
        0.044,
        "Low-order pressure is feasible in all 8,064 local x,z planes. Keeping the two raw third moments adds a necessary constraint from the closure.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(HERE / "pressure.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
