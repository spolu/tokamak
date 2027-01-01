"""Where is the cold wave? Fractional power, not amplitude or absolute phase."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

INK = "#172e39"
MUTED = "#455d64"
GREEN = "#006b61"
ORANGE = "#b04d08"
PALE = "#dfe6e2"


def draw(src, dest):
    with (src / "signature.csv").open() as f:
        samples = [r for r in csv.DictReader(f) if r["factor"] == "1" and r["sub"] == "1000"]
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
    fig = plt.figure(figsize=(11.5, 7.9))
    fig.text(
        0.073,
        0.93,
        "The cold fluid and the seeded k4 wave peak in the same cells",
        weight="bold",
        size=18,
    )
    fig.text(
        0.073,
        0.883,
        "Share of each mode’s own density power at 6 µs · primary seed and step · before any correction",
        size=11,
    )
    styles = [
        ("probe_k4", GREEN, "o", "Direct k4 response"),
        ("cold_k4", INK, "x", "Unforced k4"),
        ("ref_target", ORANGE, "s", "Gkeyll peak mode"),
    ]
    legend = [
        Line2D([], [], color=c, marker=m, label=s, lw=2 if m != "x" else 0, ms=7, mfc="white", mew=1.6)
        for _, c, m, s in styles
    ]
    fig.legend(
        handles=legend,
        loc="upper left",
        bbox_to_anchor=(0.064, 0.864),
        frameon=False,
        ncol=3,
        columnspacing=2.0,
    )
    for i, (sid, label) in enumerate(
        [("00194", "NT   /   Gkeyll k11"), ("00222", "PT   /   Gkeyll k7")]
    ):
        for j, (axis, title) in enumerate([("x", "Radial cell"), ("z", "Parallel cell")]):
            ax = fig.add_axes((0.11 + j * 0.465, 0.556 - i * 0.357, 0.365, 0.202))
            selected = [row for row in samples if row["run"] == sid and row["axis"] == axis]
            cells = np.array([int(r["cell"]) for r in selected])
            assert len(cells) == (36 if axis == "x" else 16)
            for key, color, mark, _ in styles:
                y = np.array([float(v[key]) for v in selected])
                ax.plot(
                    cells,
                    y,
                    color=color,
                    lw=0 if mark == "x" else 2,
                    marker=mark,
                    mfc="white",
                    mew=1.55,
                    ms=7 if mark == "o" else 4.5 if mark == "x" else 4,
                    zorder={"o": 3, "x": 4, "s": 2}[mark],
                )
            ax.set_title(label, loc="left", pad=8, size=11.4)
            ax.set_xlim(-0.7, len(cells) - 0.3)
            ax.set_xticks([0, 3, 7, 11, 16, 24, 30, 35] if not j else [0, 2, 4, 6, 8, 10, 12, 15])
            ax.set_xticklabels([str(int(x)) for x in ax.get_xticks()])
            ax.set_ylim(-0.04, 1.02 if not j else 0.74)
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=PALE)
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_xlabel(title)
    fig.text(
        0.073,
        0.075,
        "The crosses lie on the circles. Matching power distributions do not require the same phase.",
        size=10.4,
        color=MUTED,
    )
    fig.text(
        0.073,
        0.038,
        "Each panel sums over the other axis. x0 is the inner edge. The first 11 radial cells use the spatial DG scheme.",
        size=10.4,
        color=MUTED,
    )
    fig.savefig(dest, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    draw(*map(Path, sys.argv[1:]))
