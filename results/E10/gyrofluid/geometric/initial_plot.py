"""Signed initial thermal tendencies and field estimates on the frozen packets."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK = "#15293d"
MUTED = "#4d6478"
BEFORE = "#708298"
AFTER = "#087b83"
BROWN = "#b84b22"
PURPLE = "#594295"


def rate(rows, kind, side=1, weighted=0):
    return [
        0.1 * float(r["rate_per_us"])
        for r in rows
        if r["component"] == "total"
        and r["variant"] == kind
        and r["moments"] == "6"
        and int(r["side"]) == side
        and int(r["weighted"]) == weighted
    ]


def draw():
    with (HERE / "initial.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (HERE / "gradient.csv").open() as f:
        grad = list(csv.DictReader(f))
    plt.rcParams.update(
        {
            "text.color": INK,
            "font.family": "DejaVu Sans",
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.9))
    fig.subplots_adjust(left=0.133, right=0.973, top=0.712, bottom=0.245, wspace=0.525)
    fig.text(
        0.028,
        0.904,
        "The field solve accounts for most of the change in initial cooling",
        fontsize=17.5,
        weight="bold",
    )
    fig.text(
        0.03,
        0.833,
        "Three native PT starts at the upper limiter   ·   equal penalty-work split   ·   fixed states, not trajectories",
        fontsize=11.4,
        color=MUTED,
    )
    a.set_title("Electron parallel temperature rate", fontsize=12, weight="bold", loc="left", pad=10)
    markers = ["o", "s", "^"]
    for i, kind in enumerate(("legacy", "transport", "field", "coupled")):
        y = 3 - i
        if not i % 2:
            a.axhspan(y - 0.5, y + 0.5, color="#f2f5f8")
        values = rate(rows, kind)
        for j, (marker, v) in enumerate(zip(markers, values, strict=True)):
            a.scatter(
                v,
                y + (1 - j) * 0.17,
                marker=marker,
                s=47,
                zorder=3,
                color=[BEFORE, BROWN, PURPLE, AFTER][i],
            )
        a.text(
            np.mean(values) - 0.085,
            y,
            f"{np.mean(values):+.2f}",
            va="center",
            ha="right",
            weight="bold",
            fontsize=10,
            color=INK,
        )
    a.axvline(0, color="#899cab", lw=1, ls="--")
    a.set_xlim(-1.54, 0.06)
    a.set_ylim(-0.5, 3.5)
    a.set_xticks([-1.5, -1, -0.5, 0])
    a.set_yticks(range(4), ["Both", "Field only", "Transport only", "Previous"])
    a.set_xlabel("eV/ns   ·   labels show three-start means")
    for axis in (a, b):
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=7, labelsize=10.4)
        axis.xaxis.grid(True, lw=0.8, color="#dce3e9")
    b.set_title("Initial binormal gradient error", fontsize=12, weight="bold", loc="left", pad=10)
    labels = []
    for i, r in enumerate(grad):
        shape = "NT" if r["run"] == "00194" else "PT"
        labels.append(f"{shape}   {r['ny']}   k{r['k']}")
        old, new = 100 * float(r["legacy_identity_error"]), 100 * float(r["relative_l2"])
        y = 5 - i
        if not i % 2:
            b.axhspan(y - 0.5, y + 0.5, color="#f2f5f8")
        b.plot([old, new], [y, y], color="#b4c4cf", lw=2, zorder=1)
        b.scatter(old, y, s=53, marker="o", color=BEFORE, zorder=2)
        b.scatter(new, y, s=48, marker="D", color=AFTER, zorder=3)
    b.set_xlim(4.8, 11.8)
    b.set_ylim(-0.5, 5.5)
    b.set_xticks(np.arange(5, 12))
    b.set_yticks(range(6), labels[::-1])
    b.set_xlabel("Relative L2 error (%)   ·   full domain")
    fig.legend(
        handles=[
            Line2D([], [], color=INK, marker=m, ls="none", label=lab)
            for m, lab in zip(markers, ["24 · f6", "48 · f5", "48 · f6"], strict=True)
        ],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.29, 0.055),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.8,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker=m, ls="none", color=c, label=label)
            for m, c, label in [("o", BEFORE, "Previous"), ("D", AFTER, "Coupled")]
        ],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.804, 0.055),
        frameon=False,
        handletextpad=0.3,
    )
    fig.text(
        0.03,
        0.023,
        "Upper end: x12, y0, z15, Gauss node 4. Both velocity orders agree at initialization. Right: NT and PT, both grids.",
        fontsize=9.6,
        color=MUTED,
    )
    fig.savefig(HERE / "initial.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
