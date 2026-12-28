"""E10-SEP-B figures from the public window summaries. No raw fields or cloud access."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
INK = "#102d44"
NOTE = "#496277"
GRID = "#d8e3ea"
CONTROL = "#415d9d"
OFFSET = "#c44817"
LABEL = {"phi": "Potential coherence", "ni": "Ion density coherence", "rate": "Turbulent ion rate"}
SPLITS = {"D": "Modes 1–2 minus 3–5", "lag": "Two points, 20 mm", "smooth": "Smooth split, 80 mm"}


def load(src, stem, keys, size):
    with (src / (stem + ".csv")).open() as f:
        lines = list(csv.DictReader(f))
    data = {tuple(line[k] for k in keys.split()): line for line in lines}
    if len(data) != len(lines) or len(data) != size:
        raise ValueError(f"Check {stem} support")
    return data


def layout(title, subtitle):
    fig = plt.figure(figsize=(13.5, 8.2))
    fig.text(0.045, 0.941, title, size=19, color=INK, weight="bold")
    fig.text(0.045, 0.899, subtitle, size=11, color=NOTE)
    handles = [
        Line2D([], [], color=CONTROL, lw=2, marker="o", label="A · original connection"),
        Line2D([], [], color=OFFSET, lw=2, marker="D", label="B · half-period offset"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
        ncols=2,
        loc="upper left",
        bbox_to_anchor=(0.036, 0.885),
    )
    return fig


def axis(fig, pos, title):
    a = fig.add_axes(pos)
    a.set_title(title, pad=12, weight="bold", size=12.5, color=INK, loc="left")
    a.spines[:].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.tick_params(axis="both", length=0, pad=6, colors=NOTE, labelsize=10)
    a.axhline(0, color=NOTE, lw=0.9)
    return a


def comparison(a, x, y):
    lo, mean, hi, b = y
    a.plot([x - 0.1, x + 0.1], [mean, b], color=NOTE, lw=1.2, zorder=2)
    a.vlines(x - 0.1, lo, hi, color=CONTROL, lw=2, zorder=2)
    a.plot([x - 0.1, x - 0.1], [lo, hi], marker="_", ms=10, lw=0, color=CONTROL, zorder=3)
    a.plot(x - 0.1, mean, "o", color=CONTROL, ms=7, zorder=4)
    a.plot(x + 0.1, b, "D", color=OFFSET, ms=7, zorder=4)


def save(fig, path, footer):
    fig.text(0.045, 0.023, footer, size=10, color=NOTE)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def preference(src, dest):
    rows = load(src, "contrasts", "side window metric region term", 240)
    fig = layout(
        "The mean coherence preference of modes 3 and 5 reverses",
        "Closed lines   /   Middle 12 poloidal cells   /   +18 to +32 µs   /   Positive mode scores favor even windings; negative scores favor odd.",
    )
    fig.text(
        0.52,
        0.847,
        "Bars span two unchanged restarts. Coherence in percentage points.",
        color=NOTE,
        size=10,
    )
    for i, (metric, title) in enumerate(LABEL.items()):
        axs = []
        for j, (side, desc) in enumerate([("nt", "NT"), ("pt", "PT")]):
            ax = axis(
                fig, [0.072 + 0.315 * i, 0.541 - 0.39 * j, 0.259, 0.215], desc + "  ·  " + title
            )
            axs.append(ax)
            ax.axvspan(2.5, 3.5, color="#edf5f5", zorder=-5)
            for k, term in enumerate(("k3", "k4", "k5", "odd", "U")):
                rec = rows[side, "late", metric, "closed", term]
                a, b, c, d = map(float, (rec["d0"], rec["d1"], rec["control"], rec["phase"]))
                comparison(ax, k, np.array([min(a, b), c, max(a, b), d]) * (1 if i == 2 else 100))
            ax.set(
                xlim=(-0.48, 4.52),
                xticks=np.arange(5),
                xticklabels=["k = 3", "k = 4", "k = 5", "Odd", "U"],
            )
            ax.set_ylabel("10²⁰ ions/s" if i == 2 else "Percentage points", color=NOTE)
        lim = np.array([a.get_ylim() for a in axs])
        low = lim[:, 0].min()
        high = lim[:, 1].max()
        for ax in axs:
            ax.set_ylim(low - 0.05 * (high - low), high + 0.05 * (high - low))
    save(
        fig,
        dest / "preference.png",
        "Odd = mean of k = 3 and 5.   U = Odd minus k = 4.   NT and PT: negative and positive triangularity.   One starting state per shape, not an equilibrium test.",
    )


def crossover(src, dest):
    rows = load(src, "radial", "arm window support metric x", 9792)
    stats = load(src, "shaping", "window support metric region", 192)
    fig = layout(
        "The regional crossover survives, but its strength changes",
        "Negative minus positive triangularity    /    Entire shell    /    +18 to +32 µs    /    Rates in 10²⁰ ions/s    /    Matched 0.5 MW restarts",
    )
    fig.text(
        0.52,
        0.847,
        "Band and bars span four pairings of the unchanged restarts.",
        color=NOTE,
        size=10,
    )
    ax = axis(
        fig,
        [0.076, 0.542, 0.883, 0.214],
        "Contribution of modes 1–2 minus modes 3–5 to the transport difference",
    )

    def profile(side, arm):
        return np.array(
            [
                float(rows[side + "-" + arm, "late", "shell", "D", str(x)]["rate"])
                for x in range(1, 35)
            ]
        )

    radius = (np.arange(1, 35) - 11.5) * 10 / 3
    controls = np.stack(
        [profile("nt", k) - profile("pt", j) for k in ("d0", "d1") for j in ("d0", "d1")]
    )
    ax.axvspan(0, 77, color="#edf5f5", zorder=-5)
    ax.axvline(0, color=NOTE, lw=1, ls="--")
    ax.text(0.13, 0.83, "Closed lines", transform=ax.transAxes, weight="bold", color=NOTE)
    ax.text(0.68, 0.83, "Open lines", transform=ax.transAxes, weight="bold", color=NOTE)
    ax.fill_between(radius, controls.min(0), controls.max(0), color=CONTROL, alpha=0.19)
    ax.plot(radius, controls.mean(0), "-o", color=CONTROL, ms=4, lw=1.8)
    ax.plot(
        radius, profile("nt", "phase") - profile("pt", "phase"), "-D", color=OFFSET, ms=4, lw=1.8
    )
    ax.set(
        xlim=(-36.67, 76.67),
        xticks=np.arange(-30, 78, 10),
        ylabel="10²⁰ ions/s",
        xlabel="Distance from separatrix in the radial coordinate (mm)",
    )
    for i, (t, title) in enumerate(SPLITS.items()):
        ax = axis(fig, [0.071 + 0.316 * i, 0.129, 0.256, 0.215], title)
        for j, z in enumerate(("closed", "open")):
            record = stats["late", "shell", t, z]
            comparison(ax, j, [float(record[k]) for k in ("A_min", "A_mean", "A_max", "B")])
        ax.set(xlim=(-0.46, 1.46), xticks=[0, 1], xticklabels=["Closed", "Open"])
        if i == 0:
            ax.set_ylabel("10²⁰ ions/s")
    save(
        fig,
        dest / "crossover.png",
        "Regional test: negative inside, positive outside. The exact sign at the last closed cell changes in all three measurements. One pair, not a steady-state result.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--src", type=Path, default=HERE)
    cli.add_argument("--out", type=Path, default=HERE)
    opt = cli.parse_args()
    preference(opt.src, opt.out)
    crossover(opt.src, opt.out)
