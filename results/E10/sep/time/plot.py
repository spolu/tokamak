"""E10-SEP-T: time-window frequencies from public pair counts only."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent
INK = "#102d44"
NOTE = "#486176"
GRID = "#d8e3ea"
BLUE = "#415d9d"
RUST = "#bd481d"
TEAL = "#00786a"
LABEL = ["8", "16", "32", "64", "100", "200", "400"]


def rows(src, stem, **picks):
    with (src / (stem + ".csv")).open() as f:
        return [
            r
            for r in csv.DictReader(f)
            if r["support"] == "shell" and all(r[k] == v for k, v in picks.items())
        ]


def axis(fig, box, title, note):
    x, y, _, h = box
    fig.text(x, y + h + 0.063, title, color=INK, weight="bold", size=13)
    fig.text(x, y + h + 0.027, note, color=NOTE, size=10)
    ax = fig.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.tick_params(pad=6, colors=NOTE, length=0, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    return ax


def plot(src, out):
    tbl = {(r["panel"], r["metric"], r["us"]): r for r in rows(src, "summary")}
    guide = rows(src, "aligned", metric="joint")
    if not all(r["hit"] == r["starts"] for r in guide) or len(guide) != 7:
        raise ValueError("Check pooled-window result")
    fig = plt.figure(figsize=(13.25, 8.35))
    fig.text(
        0.037,
        0.947,
        "The crossover is steady in the average, intermittent in individual pairs",
        color=INK,
        weight="bold",
        size=18,
    )
    fig.text(
        0.037,
        0.900,
        "116 matched Gkeyll pairs   /   Original boundary   /   A hit means modes 3–5 lead the NT − PT difference inside and modes 1–2 outside.",
        color=NOTE,
        size=11,
    )
    ax = axis(
        fig,
        [0.078, 0.55, 0.879, 0.23],
        "A    How often do we see the crossover?",
        "Every possible start in 400 µs. The 116-pair mean passes at every aligned start for all three measures.",
    )
    x = np.arange(len(LABEL))
    for label, metric, field, color, marker in [
        ("Original modes", "D", "hit", TEAL, "o"),
        ("All three measures together", "joint", "hit", BLUE, "s"),
        ("Original modes at adjacent cells only", "D", "adjacent", RUST, "D"),
    ]:
        v = [tbl["pooled116", metric, t] for t in LABEL]
        y = [int(a[field]) / int(a["windows"]) for a in v]
        ax.plot(x, y, label=label, color=color, marker=marker, lw=2.3, ms=6)
        if field == "hit" and metric == "D":
            for j in (1, 2, 5, 6):
                ax.annotate(
                    f"{y[j]:.1%}",
                    (x[j], y[j]),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    color=color,
                    size=10,
                    weight="bold",
                )
    ax.set(
        ylim=(0, 1.08),
        xticks=x,
        xticklabels=LABEL,
        xlabel="Window duration (µs)",
        ylabel="Share of pair windows",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", ncols=3, frameon=False, labelcolor=INK, fontsize=9.6)
    ax = axis(
        fig,
        [0.078, 0.155, 0.39, 0.214],
        "B    What happens in the next window?",
        "Consecutive windows share no samples within a comparison.",
    )
    for j, (label, a, b, color) in enumerate(
        [("Hit → hit", "HH", "HM", TEAL), ("Miss → hit", "MH", "MM", RUST)]
    ):
        prob = []
        for t in ("16", "32", "64", "100"):
            line = tbl["pooled116", "D", t]
            prob.append(int(line[a]) / (int(line[a]) + int(line[b])))
        bars = ax.bar(np.arange(4) + 0.18 * (2 * j - 1), prob, width=0.34, label=label, color=color)
        ax.bar_label(bars, labels=[f"{y:.0%}" for y in prob], padding=4, color=NOTE, size=9)
    ax.set(
        ylim=(0, 1.0),
        xticks=np.arange(4),
        xticklabels=["16", "32", "64", "100"],
        xlabel="Duration of each window (µs)",
        ylabel="Conditional share",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.28),
        ncols=2,
        frameon=False,
        fontsize=10,
        labelcolor=INK,
    )
    ax = axis(
        fig,
        [0.56, 0.155, 0.397, 0.214],
        "C    Our restart pair is unusually consistent",
        "One point per pair. The diamond marks 00225 / 00253.",
    )
    for t, col in [("16", BLUE), ("32", TEAL)]:
        n = 201 - int(t) // 2
        data = rows(src, "windows", metric="D", us=t)
        curve = sorted(data, key=lambda a: int(a["hit"]))
        y = [int(v["hit"]) / n for v in curve]
        (j,) = [k for k, r in enumerate(curve) if r["nt"] == "00225"]
        ax.scatter(np.arange(1, 117), y, s=9, color=col, label=t + " µs")
        ax.scatter(j + 1, y[j], marker="D", color=col, s=58, zorder=4, edgecolor=INK)
        ax.annotate(
            f"{y[j]:.1%}",
            (j + 1, y[j]),
            xytext=(-40, 4 if t == "32" else -2),
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.9},
            textcoords="offset points",
            ha="right",
            color=col,
            size=10,
            weight="bold",
        )
    ax.set(
        ylim=(0, 1.06),
        xlim=(0, 119),
        xlabel="Pairs ranked separately for each duration",
        ylabel="Hit frequency",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", markerscale=2, frameon=False, fontsize=10, labelcolor=INK)
    fig.text(
        0.037,
        0.015,
        "Starts overlap. These are descriptive frequencies, not independent trials. A hit does not require the sign to change at the last closed cell.",
        color=NOTE,
        size=10,
    )
    fig.savefig(out / "windows.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--src", type=Path, default=HERE)
    cli.add_argument("--out", type=Path, default=HERE)
    args = cli.parse_args()
    plot(args.src, args.out)
