"""Instantaneous projection of each number flux, holding both archived states fixed."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#142d39"
MUTED = "#455b62"
PALE = "#dfe6e2"
TEAL = "#006c64"
BLUE = "#6399bc"
ORANGE = "#c26222"
BRICK = "#99354e"


def draw(src, dest):
    with (src / "tendency.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["factor"] == "1" and r["sub"] == "1000" and r["k"] == "4"
        ]
    assert len(rows) == 14
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )
    fig = plt.figure(figsize=(11.8, 7.15))
    fig.text(
        0.055,
        0.923,
        "The potential jump drives k4 on the archived fluid states",
        size=18,
        weight="bold",
    )
    fig.text(
        0.055,
        0.869,
        "Instantaneous change in log amplitude per µs at 2 µs  ·  Same two signed states for every row in each panel",
        size=11,
        color=MUTED,
    )
    styles = [
        (TEAL, "Electric: jump part"),
        (BLUE, "Electric: remainder"),
        (ORANGE, "Streaming + magnetic"),
        (BRICK, "Flux penalty"),
    ]
    legend = [Patch(facecolor=c, label=s) for c, s in styles] + [
        Line2D([], [], marker="D", ms=7, ls="none", color=INK, label="Net rate")
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.046, 0.826),
        frameon=False,
        ncol=5,
        columnspacing=1.85,
        handlelength=1.5,
    )
    names = [
        "C   Original",
        "N   Shared nodes",
        "O   Free ends",
        "F   Straight field",
        "T   Straight flux",
        "Z   Both straight",
        "R   Reverse field",
    ]
    for i, (sid, name) in enumerate(
        [("00194", "Negative triangularity"), ("00222", "Positive triangularity")]
    ):
        ax = fig.add_axes((0.20 + i * 0.398, 0.218, 0.36, 0.48))
        ax.set_title(name, loc="left", size=12, pad=14)
        ax.set_xlim(-16.2, 24)
        ax.set_xticks(range(-15, 25, 5))
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_yticks(range(len(names)), names if i == 0 else [])
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=PALE, lw=0.8)
        ax.axvline(0, color=INK, lw=1.2, zorder=1)
        for y, label in enumerate(names):
            (record,) = [r for r in rows if r["run"] == sid and r["scheme"] == label[0]]
            net, jump, elec, transport, penalty, loss, source = [
                float(record[k])
                for k in (
                    "total",
                    "jump",
                    "electric",
                    "magnetic_stream",
                    "penalty",
                    "loss",
                    "source",
                )
            ]
            assert abs(loss) + abs(source) < 0.005
            left = right = 0.0
            for (color, _), amount in zip(
                styles, [jump, elec - jump, transport, penalty], strict=True
            ):
                ax.barh(
                    y,
                    amount,
                    left=left if amount < 0 else right,
                    color=color,
                    height=0.57,
                    zorder=2,
                )
                if amount < 0:
                    left += amount
                else:
                    right += amount
            ax.plot(net, y, "D", mfc=INK, mec="white", mew=1.2, ms=8, zorder=3)
            if y in [0, 1, 6]:
                ax.annotate(
                    f"{net:+.2f}",
                    (net, y),
                    xytext=(0, 14),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_xlabel("Decay    ←     0     →    Growth", labelpad=9)
    fig.text(
        0.055,
        0.080,
        "The jump part is the electric drift from the difference between adjacent radial traces. The remainder uses their shared mean.",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.055,
        0.039,
        "Primary seed and timestep. The diamond includes losses and sources. These are frozen-state projections, not gains over time.",
        size=10,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
